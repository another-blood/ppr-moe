#include "ppr/pass_planner.hpp"
#include "ppr/action_contracts.hpp"
#include "ppr/aos_sidecar.hpp"
#include "ppr/kv_streaming_pool.hpp"
#include "ppr/pass_composition.hpp"
#include "ppr/pass_joint_solver.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/runtime_coordinator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <unistd.h>
#include <utility>

namespace ppr {
namespace {

constexpr std::uint64_t kGiB = 1ULL << 30u;
constexpr std::uint64_t kMiB = 1ULL << 20u;

bool equals_ci_local(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0u; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool checked_add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t & out) noexcept {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > std::numeric_limits<std::uint64_t>::max() - b)
        ? std::numeric_limits<std::uint64_t>::max()
        : (a + b);
}

bool parse_f64_classic_local(std::string_view text, double & out_val) {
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

bool parse_u32_strict_local(std::string_view text, std::uint32_t & out_val) noexcept {
    if (text.empty()) {
        return false;
    }
    std::uint64_t acc = 0ULL;
    for (const char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        const std::uint64_t d = static_cast<std::uint64_t>(c - '0');
        if (acc > (static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) - d) / 10ULL) {
            return false;
        }
        acc = acc * 10ULL + d;
    }
    out_val = static_cast<std::uint32_t>(acc);
    return true;
}

bool contains_pass(const std::vector<PassId> & vec, PassId id) noexcept {
    return std::find(vec.begin(), vec.end(), id) != vec.end();
}

void sort_unique_passes(std::vector<PassId> & vec) {
    std::sort(vec.begin(), vec.end(), [](PassId a, PassId b) {
        return static_cast<std::uint8_t>(a) < static_cast<std::uint8_t>(b);
    });
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

void sort_unique_strings(std::vector<std::string> & vec) {
    std::sort(vec.begin(), vec.end());
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

bool is_user_explicit_source(ValueSource src) noexcept {
    return src == ValueSource::Cli ||
           src == ValueSource::ConfigFile ||
           src == ValueSource::ConfigDir ||
           src == ValueSource::Env ||
           src == ValueSource::RuleLoad ||
           src == ValueSource::HotSwitchOperator;
}

bool is_exact_kv_cache_type(std::string_view ct) noexcept {
    if (ct.empty()) {
        return true;
    }
    return equals_ci_local(ct, "f16") || equals_ci_local(ct, "fp16") ||
           equals_ci_local(ct, "bf16") || equals_ci_local(ct, "f32") ||
           equals_ci_local(ct, "fp32");
}

bool has_unpack8_sensitive_quant(std::uint64_t quant_mask) noexcept {
    return quant_mask_contains(quant_mask, GGML_TYPE_Q4_K) ||
           quant_mask_contains(quant_mask, GGML_TYPE_Q5_K) ||
           quant_mask_contains(quant_mask, GGML_TYPE_Q6_K) ||
           quant_mask_contains(quant_mask, GGML_TYPE_Q3_K) ||
           quant_mask_contains(quant_mask, GGML_TYPE_Q2_K);
}

std::string env_class_match_token(PolicyEnvClass cls) noexcept {
    switch (cls) {
        case PolicyEnvClass::TypeA:           return "type_a";
        case PolicyEnvClass::TypeB_StrongUMA: return "type_b";
        case PolicyEnvClass::TypeB_MobileUMA: return "type_b";
        case PolicyEnvClass::TypeC:           return "type_c";
        case PolicyEnvClass::CpuFallback:     return "cpu_fallback";
    }
    return "cpu_fallback";
}

void push_hard(std::vector<ConflictDiagnostic> & diags,
               std::string code,
               std::string rule_id,
               std::string lhs,
               std::string rhs,
               std::string reason,
               std::string remediation) {
    diags.push_back(ConflictDiagnostic{
        ConflictDiagnostic::Severity::HardConflict,
        std::move(code),
        std::move(rule_id),
        std::move(lhs),
        std::move(rhs),
        std::move(reason),
        std::move(remediation),
    });
}

void push_advisory(std::vector<ConflictDiagnostic> & diags,
                   std::string code,
                   std::string rule_id,
                   std::string lhs,
                   std::string rhs,
                   std::string reason,
                   std::string remediation) {
    diags.push_back(ConflictDiagnostic{
        ConflictDiagnostic::Severity::AdvisoryWarn,
        std::move(code),
        std::move(rule_id),
        std::move(lhs),
        std::move(rhs),
        std::move(reason),
        std::move(remediation),
    });
}

std::string provenance_tag(const FieldProvenance & p) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << p.qualified_key << "=\"" << p.resolved_literal << "\" (source="
        << value_source_name(p.source);
    if (!p.source_file.empty()) {
        oss << ":" << p.source_file;
    }
    if (p.line > 0u) {
        oss << ":" << p.line;
    }
    oss << ")";
    return oss.str();
}

bool is_ngram_spec_kind(std::string_view spec_kind) noexcept {
    return spec_kind == "ngram-mod" ||
           spec_kind == "ngram-simple" ||
           spec_kind == "ngram-cache" ||
           spec_kind == "ngram-map-k" ||
           spec_kind == "ngram-map-k4v";
}

bool is_builtin_mtp_spec_kind(std::string_view spec_kind) noexcept {
    return spec_kind == "draft-mtp" || spec_kind == "chained(ngram+draft-mtp)";
}

bool is_eagle3_spec_kind(std::string_view spec_kind) noexcept {
    return spec_kind == "draft-eagle3" || spec_kind.find("eagle3") != std::string_view::npos;
}

std::string trim_ascii_local(std::string_view s) {
    std::size_t b = 0u;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    std::size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) {
        --e;
    }
    return std::string(s.substr(b, e - b));
}

const char * draft_source_kind_key_token(DraftSourceKind k) noexcept {
    switch (k) {
        case DraftSourceKind::None:                   return "none";
        case DraftSourceKind::ExplicitExternalPath:   return "explicit_external";
        case DraftSourceKind::AutoDiscoveredExternal: return "auto_external";
        case DraftSourceKind::BuiltinMtp:             return "builtin_mtp";
        case DraftSourceKind::ZeroCostNgram:          return "zero_cost_ngram";
    }
    return "unknown";
}

bool is_param_auto_enumerable(std::string_view section, std::string_view key) noexcept {
    const auto * schema = find_section_param_schema(section, key);
    return (schema != nullptr) && schema->auto_enumerable;
}

bool is_spec_disable_strictly_lower_than_cli(const RequestedConfig & req) noexcept {
    bool saw_disable = false;
    if (contains_pass(req.explicit_disable_passes, PassId::SpecAutoSelect)) {
        saw_disable = true;
        const auto it = req.pass_directive_provenance.find(PassId::SpecAutoSelect);
        if (it == req.pass_directive_provenance.end()) {
            return false;
        }
        if (it->second.source == ValueSource::Cli || it->second.source == ValueSource::Default) {
            return false;
        }
    }
    if (const auto it = req.field_intents.find("pass.spec.auto_select.mode");
        it != req.field_intents.end() &&
        it->second.intent_state == ValueIntentState::ExplicitValue &&
        it->second.resolved_literal == "off") {
        saw_disable = true;
        if (it->second.source == ValueSource::Cli || it->second.source == ValueSource::Default) {
            return false;
        }
    }
    return saw_disable;
}

struct ReceiptFailureClassification {
    bool            has_explicit_failure = false;
    bool            is_unrecoverable     = false;
    bool            is_contradictory     = false;
    PlanFailureKind effective_kind       = PlanFailureKind::None;
    FailureScope    effective_scope      = FailureScope::None;
    std::string     contradiction_detail;
};

ReceiptFailureClassification classify_receipt_failure(const PostLoadLedger & ledger) {
    ReceiptFailureClassification out{};
    const PlanFailureKind fk = ledger.failure_kind;
    const FailureScope fs = ledger.failure_scope;
    out.has_explicit_failure = (fk != PlanFailureKind::None) || (fs != FailureScope::None);
    out.is_unrecoverable =
        (fk == PlanFailureKind::UnrecoverableLoadError) ||
        (fs == FailureScope::UnrecoverableLoadError);
    if (fk == PlanFailureKind::UnrecoverableLoadError &&
        fs != FailureScope::None && fs != FailureScope::UnrecoverableLoadError) {
        out.is_contradictory = true;
        out.contradiction_detail =
            "failure_kind=unrecoverable_load_error conflicts with retryable failure_scope=" +
            std::string(failure_scope_name(fs));
    } else if (fs == FailureScope::UnrecoverableLoadError &&
               fk != PlanFailureKind::None && fk != PlanFailureKind::UnrecoverableLoadError) {
        out.is_contradictory = true;
        out.contradiction_detail =
            "failure_scope=unrecoverable_load_error conflicts with failure_kind=" +
            std::string(plan_failure_kind_name(fk));
    } else if (fk == PlanFailureKind::CandidateIncompatible &&
               fs == FailureScope::SharedPoolCapacity) {
        out.is_contradictory = true;
        out.contradiction_detail =
            "failure_kind=candidate_incompatible conflicts with failure_scope=shared_pool_capacity";
    } else if (fk == PlanFailureKind::CapacityInsufficient &&
               fs == FailureScope::DeviceOp) {
        out.is_contradictory = true;
        out.contradiction_detail =
            "failure_kind=capacity_insufficient conflicts with failure_scope=device_op";
    }

    if (out.is_unrecoverable) {
        out.effective_kind = PlanFailureKind::UnrecoverableLoadError;
        out.effective_scope = FailureScope::UnrecoverableLoadError;
    } else if (out.has_explicit_failure) {
        if (fk != PlanFailureKind::None) {
            out.effective_kind = fk;
        } else {
            out.effective_kind = (fs == FailureScope::SharedPoolCapacity)
                ? PlanFailureKind::CapacityInsufficient
                : PlanFailureKind::CandidateIncompatible;
        }
        out.effective_scope = fs;
    }
    return out;
}

std::uint64_t compute_host_usable_budget_bytes(const HostEnvFacts & host) noexcept;

struct PlePlacementBreakdown {
    bool          table_on_host                = false;
    bool          hist_on_host                 = false;
    bool          table_working_set_bounded    = false;
    std::uint64_t host_table_bytes             = 0ULL;
    std::uint64_t host_hist_bytes              = 0ULL;
    std::uint64_t host_total_bytes             = 0ULL;
    std::uint64_t gpu_non_exp_table_deduct     = 0ULL;
    std::uint64_t gpu_non_exp_table_add        = 0ULL;
    std::uint64_t gpu_hist_bytes               = 0ULL;

    std::uint64_t effective_gpu_non_expert_bytes(std::uint64_t raw_non_expert_bytes) const noexcept {
        const std::uint64_t after_deduct =
            (raw_non_expert_bytes > gpu_non_exp_table_deduct)
                ? (raw_non_expert_bytes - gpu_non_exp_table_deduct)
                : 0ULL;
        return sat_add_u64(after_deduct, gpu_non_exp_table_add);
    }
};

PlePlacementBreakdown compute_ple_placement(const ExecutionFacts & facts,
                                            std::int64_t eff_ngl) noexcept {
    PlePlacementBreakdown out{};
    const bool cpu_only =
        facts.topology.devices.empty() ||
        facts.topology.backend == BackendKind::Cpu ||
        (eff_ngl == 0);
    out.table_on_host = facts.model.has_lazy_ple_table || cpu_only;
    out.hist_on_host = cpu_only || !facts.workload.kv_offload_gpu;
    const bool is_uma =
        (facts.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
         facts.topology.physical_topology == PhysicalTopology::WeakIgpu);
    std::uint64_t ple_ref_usable = compute_host_usable_budget_bytes(facts.host);
    if (ple_ref_usable == 0ULL && is_uma && !facts.topology.devices.empty()) {
        ple_ref_usable = facts.topology.devices[0].vram_free_bytes;
    }
    if (out.table_on_host) {
        const PleEffectiveHostTableBudget eff_tbl = compute_effective_ple_host_table_bytes(
            facts.model.ple_static_table_bytes, facts.model.has_lazy_ple_table,
            facts.model.n_vocab, facts.workload.n_ctx_total, ple_ref_usable);
        out.host_table_bytes = eff_tbl.effective_bytes;
        out.table_working_set_bounded = eff_tbl.working_set_bounded;
    }
    out.host_hist_bytes = out.hist_on_host ? facts.model.estimated_ple_history_bytes : 0ULL;
    out.host_total_bytes = sat_add_u64(out.host_table_bytes, out.host_hist_bytes);
    out.gpu_non_exp_table_deduct =
        (out.table_on_host && facts.model.ple_table_included_in_non_expert_bytes)
            ? facts.model.ple_static_table_bytes
            : 0ULL;
    out.gpu_non_exp_table_add =
        (!out.table_on_host && !facts.model.ple_table_included_in_non_expert_bytes)
            ? facts.model.ple_static_table_bytes
            : 0ULL;
    out.gpu_hist_bytes = out.hist_on_host ? 0ULL : facts.model.estimated_ple_history_bytes;
    return out;
}

std::uint64_t allocate_plan_session_id() noexcept {
    return allocate_process_session_id();
}

std::uint64_t sat_sub_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

struct AggregatedPhysicalPool {
    std::uint32_t mem_pool_id                 = 0u;
    std::uint64_t conservative_vram_free_bytes = 0ULL;
    std::uint64_t max_vram_free_bytes         = 0ULL;
    std::uint64_t conservative_vram_total_bytes = 0ULL;
    std::uint64_t max_vram_total_bytes        = 0ULL;
    bool          is_unified_memory           = false;
    bool          any_uma                     = false;
    bool          any_discrete                = false;
    bool          has_topology_conflict       = false;
    bool          requires_display_protection = false;
    bool          any_unknown_free            = false;
    bool          has_free_sample_conflict    = false;
    bool          has_total_sample_conflict   = false;
    std::uint32_t device_count                = 0u;
};

// Order-independent physical memory pool aggregation keyed strictly by mem_pool_id.
// Swapping logical device indices never changes conservative pool free/total capacity,
// UMA/discrete conflict handling, or display-protection obligations.
std::map<std::uint32_t, AggregatedPhysicalPool> aggregate_physical_pools(
    const std::vector<DeviceFacts> & devices) {
    std::map<std::uint32_t, AggregatedPhysicalPool> pools;
    for (const auto & d : devices) {
        auto it = pools.find(d.mem_pool_id);
        const bool dev_needs_display =
            (effective_device_display_state(d) != DisplayProbeState::ConfirmedHeadless);
        if (it == pools.end()) {
            AggregatedPhysicalPool p{};
            p.mem_pool_id = d.mem_pool_id;
            p.conservative_vram_free_bytes = d.vram_free_bytes;
            p.max_vram_free_bytes = d.vram_free_bytes;
            p.conservative_vram_total_bytes = d.vram_total_bytes;
            p.max_vram_total_bytes = d.vram_total_bytes;
            p.is_unified_memory = d.is_unified_memory;
            p.any_uma = d.is_unified_memory;
            p.any_discrete = !d.is_unified_memory;
            p.requires_display_protection = dev_needs_display;
            p.any_unknown_free = (d.vram_free_bytes == 0ULL && !d.vram_free_known);
            p.device_count = 1u;
            pools.emplace(d.mem_pool_id, p);
        } else {
            auto & p = it->second;
            ++p.device_count;
            if (d.vram_free_bytes != p.conservative_vram_free_bytes ||
                d.vram_free_bytes != p.max_vram_free_bytes) {
                p.has_free_sample_conflict = true;
            }
            p.conservative_vram_free_bytes = std::min(p.conservative_vram_free_bytes, d.vram_free_bytes);
            p.max_vram_free_bytes = std::max(p.max_vram_free_bytes, d.vram_free_bytes);
            if (d.vram_free_bytes == 0ULL && !d.vram_free_known) {
                p.any_unknown_free = true;
            }
            if (d.vram_total_bytes > 0ULL) {
                if (p.conservative_vram_total_bytes == 0ULL) {
                    p.conservative_vram_total_bytes = d.vram_total_bytes;
                    p.max_vram_total_bytes = d.vram_total_bytes;
                } else {
                    if (d.vram_total_bytes != p.conservative_vram_total_bytes ||
                        d.vram_total_bytes != p.max_vram_total_bytes) {
                        p.has_total_sample_conflict = true;
                    }
                    p.conservative_vram_total_bytes = std::min(p.conservative_vram_total_bytes, d.vram_total_bytes);
                    p.max_vram_total_bytes = std::max(p.max_vram_total_bytes, d.vram_total_bytes);
                }
            }
            p.any_uma = p.any_uma || d.is_unified_memory;
            p.any_discrete = p.any_discrete || !d.is_unified_memory;
            p.has_topology_conflict = p.any_uma && p.any_discrete;
            p.is_unified_memory = p.any_uma;
            p.requires_display_protection = p.requires_display_protection || dev_needs_display;
        }
    }
    return pools;
}

std::uint32_t effective_host_pool_id(const ExecutionFacts & facts) noexcept {
    if (!facts.topology.pool_map.devices.empty()) {
        return facts.topology.pool_map.host_mem_pool_id;
    }
    for (const auto & d : facts.topology.devices) {
        if (d.is_unified_memory) {
            return d.mem_pool_id;
        }
    }
    return facts.topology.host_mem_pool_id;
}

std::set<std::uint32_t> build_known_pool_ids(const ExecutionFacts & facts) {
    std::set<std::uint32_t> known;
    known.insert(effective_host_pool_id(facts));
    known.insert(facts.topology.host_mem_pool_id);
    for (const auto & d : facts.topology.devices) {
        known.insert(d.mem_pool_id);
    }
    for (const auto & pm : facts.topology.pool_map.devices) {
        known.insert(pm.mem_pool_id);
    }
    if (facts.topology.devices.empty() && facts.topology.pool_map.devices.empty()) {
        // Legacy CPU-only synthetic views frequently tag host pool as 0u.
        known.insert(0u);
    }
    return known;
}

// Strictly mutually-exclusive resource bucket classification for AllocViewTag.
// Prefers structured (resource_role, resource_kind); legacy string fallback is strictly
// mutually exclusive so compound labels (e.g. "draft_kv_cache", "host_kv_cache") NEVER
// double-credit two subquota buckets.
SubquotaBucket classify_alloc_view_bucket(const AllocViewTag & v) noexcept {
    if (v.resource_role == AllocResourceRole::Draft) {
        return SubquotaBucket::Draft;
    }
    if (v.resource_kind != AllocResourceKind::Unspecified) {
        switch (v.resource_kind) {
            case AllocResourceKind::Weights:              return SubquotaBucket::Weights;
            case AllocResourceKind::KvCache:              return SubquotaBucket::KvCache;
            case AllocResourceKind::NonFullState:         return SubquotaBucket::NonFullState;
            case AllocResourceKind::GraphWorkspace:       return SubquotaBucket::Workspace;
            case AllocResourceKind::HostQuota:            return SubquotaBucket::HostQuota;
            case AllocResourceKind::StreamingHostBacking: return SubquotaBucket::StreamingHostBacking;
            case AllocResourceKind::Other:
            case AllocResourceKind::Unspecified:          return SubquotaBucket::None;
        }
    }
    const std::string_view sq = v.owner_subquota;
    if (sq.empty()) {
        return SubquotaBucket::None;
    }
    if (sq.find("draft") != std::string_view::npos) {
        return SubquotaBucket::Draft;
    }
    if (sq.find("workspace") != std::string_view::npos ||
        sq.find("scratch") != std::string_view::npos) {
        return SubquotaBucket::Workspace;
    }
    if (sq.find("streaming_host") != std::string_view::npos) {
        return SubquotaBucket::StreamingHostBacking;
    }
    if (sq.find("host") != std::string_view::npos ||
        sq.find("hs") != std::string_view::npos ||
        sq.find("kv_ram") != std::string_view::npos) {
        return SubquotaBucket::HostQuota;
    }
    if (sq.find("non_full") != std::string_view::npos ||
        sq.find("recurrent") != std::string_view::npos ||
        sq.find("swa") != std::string_view::npos ||
        sq.find("indexer") != std::string_view::npos) {
        return SubquotaBucket::NonFullState;
    }
    if (sq.find("kv") != std::string_view::npos) {
        return SubquotaBucket::KvCache;
    }
    if (sq.find("weight") != std::string_view::npos ||
        sq.find("model") != std::string_view::npos ||
        sq.find("expert") != std::string_view::npos) {
        return SubquotaBucket::Weights;
    }
    return SubquotaBucket::None;
}

std::string make_device_placement_hash(const ExecutionFacts & facts,
                                       std::int64_t eff_ngl,
                                       const std::vector<double> & explicit_split) {
    std::vector<DeviceFacts> devs = facts.topology.devices;
    std::sort(devs.begin(), devs.end(), [](const DeviceFacts & a, const DeviceFacts & b) {
        return a.device_idx < b.device_idx;
    });
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << backend_kind_name(facts.topology.backend) << ":ngl=" << eff_ngl << ":devs=[";
    for (std::size_t i = 0u; i < devs.size(); ++i) {
        if (i > 0u) oss << ",";
        oss << devs[i].device_idx << "@p" << devs[i].mem_pool_id;
    }
    oss << "]";
    if (!explicit_split.empty()) {
        oss << ":split=";
        for (std::size_t i = 0u; i < explicit_split.size(); ++i) {
            if (i > 0u) oss << "/";
            oss << static_cast<std::int64_t>(std::llround(explicit_split[i] * 100.0));
        }
    }
    return oss.str();
}

std::string compute_hs_quota_bucket(std::uint64_t hs_bytes,
                                    std::uint64_t overflow_exp_bytes,
                                    bool paged_active) {
    if (!paged_active || hs_bytes == 0ULL) {
        return "hs_0";
    }
    if (overflow_exp_bytes == 0ULL) {
        return "hs_100pct";
    }
    const double pct = (static_cast<double>(hs_bytes) * 100.0) / static_cast<double>(overflow_exp_bytes);
    if (pct >= 99.0) return "hs_100pct";
    if (pct >= 75.0) return "hs_75pct";
    if (pct >= 50.0) return "hs_50pct";
    if (pct >= 25.0) return "hs_25pct";
    return "hs_low";
}

std::string make_canonical_candidate_id(const CandidatePlan & cand) {
    return "a" + std::to_string(cand.attempt_id) + "|" + make_attempt_free_execution_key(cand);
}

std::optional<std::uint32_t> find_device_mem_pool_id(const ExecutionFacts & facts,
                                                     std::int32_t device_idx) noexcept {
    const std::int32_t eff_idx = (device_idx >= 0) ? device_idx : facts.topology.primary_device_idx;
    for (const auto & d : facts.topology.devices) {
        if (d.device_idx == eff_idx) {
            return d.mem_pool_id;
        }
    }
    return std::nullopt;
}

// Helper: build lookup maps from single-source PoolBudgetResult vector.
struct PoolBudgetLookup {
    std::vector<PoolBudgetResult> pools;
    std::map<std::uint32_t, std::size_t> pool_idx_by_id;
    std::map<std::int32_t, const DeviceBudgetResult *> dev_by_idx;

    const PoolBudgetResult * find_pool(std::uint32_t pid) const noexcept {
        const auto it = pool_idx_by_id.find(pid);
        return (it != pool_idx_by_id.end()) ? &pools[it->second] : nullptr;
    }

    const DeviceBudgetResult * find_device(std::int32_t dev_idx) const noexcept {
        const auto it = dev_by_idx.find(dev_idx);
        return (it != dev_by_idx.end()) ? it->second : nullptr;
    }
};

PoolBudgetLookup build_pool_budget_lookup(const RequestedConfig & request,
                                          const ExecutionFacts & facts,
                                          const PoolReservationLedger * ledger,
                                          std::vector<ConflictDiagnostic> & out_diags) {
    PoolBudgetLookup lu{};
    lu.pools = resolve_all_pool_budgets(request, facts, ledger, out_diags);
    for (std::size_t i = 0u; i < lu.pools.size(); ++i) {
        lu.pool_idx_by_id[lu.pools[i].mem_pool_id] = i;
        for (const auto & dr : lu.pools[i].per_device) {
            lu.dev_by_idx[dr.device_idx] = &dr;
        }
    }
    return lu;
}

std::uint64_t compute_effective_cpu_only_host_cap_bytes(
    const RequestedConfig & /*request*/,
    const ExecutionFacts & facts,
    const PoolBudgetLookup & budget_lu,
    std::uint32_t host_pool_id,
    std::uint64_t host_usable) noexcept {
    if (!facts.topology.devices.empty()) {
        return host_usable;
    }
    const PoolBudgetResult * hpb = budget_lu.find_pool(host_pool_id);
    if (hpb != nullptr && hpb->capacity_known) {
        return std::min(host_usable, hpb->pool_cap_d_bytes);
    }
    return host_usable;
}

std::optional<std::uint64_t> effective_host_avail_bytes(const HostEnvFacts & host) noexcept {
    std::optional<std::uint64_t> avail;
    if (host.host_ram_avail_known || host.host_ram_avail_bytes > 0ULL) {
        avail = host.host_ram_avail_bytes;
    }
    if (host.cgroup_v2_missing_current) {
        return 0ULL;
    }
    if (host.cgroup_v2_avail_known) {
        avail = avail.has_value()
            ? std::min(*avail, host.cgroup_v2_avail_bytes)
            : host.cgroup_v2_avail_bytes;
    } else if (host.cgroup_v2_mem_limit_bytes > 0ULL) {
        const std::uint64_t cg_cap = sat_sub_u64(
            host.cgroup_v2_mem_limit_bytes, host.cgroup_v2_mem_current_bytes);
        avail = avail.has_value() ? std::min(*avail, cg_cap) : cg_cap;
    }
    return avail;
}

bool host_avail_is_known(const HostEnvFacts & host) noexcept {
    return host.host_ram_avail_known || host.host_ram_avail_bytes > 0ULL ||
           host.cgroup_v2_avail_known || host.cgroup_v2_missing_current;
}

std::uint64_t compute_host_os_reserve_bytes(const HostEnvFacts & host) noexcept {
    const auto avail_opt = effective_host_avail_bytes(host);
    if (!avail_opt.has_value() || *avail_opt == 0ULL) {
        return 0ULL;
    }
    const std::uint64_t avail = *avail_opt;
    if (host.has_settled_host_budget) {
        return host.settled_os_safety_reserve_bytes;
    }
    if (host.os_safety_reserve_bytes > 0ULL) {
        return host.os_safety_reserve_bytes;
    }
    return compute_os_safety_reserve_bytes(avail, host.desktop_reserve_active);
}

std::uint64_t compute_host_usable_budget_bytes(const HostEnvFacts & host) noexcept {
    const auto avail_opt = effective_host_avail_bytes(host);
    if (!avail_opt.has_value() || *avail_opt == 0ULL) {
        return 0ULL;
    }
    const std::uint64_t avail = *avail_opt;
    const std::uint64_t reserve = compute_host_os_reserve_bytes(host);
    return (avail > reserve) ? (avail - reserve) : 0ULL;
}

std::uint64_t compute_effective_host_quota_bytes(const CandidatePlan & candidate,
                                                 const HostEnvFacts & host) noexcept {
    if (candidate.joint_solver_invoked) {
        return sat_sub_u64(candidate.host_budget_reserved_bytes,
                           compute_host_os_reserve_bytes(host));
    }
    return candidate.host_budget_reserved_bytes;
}

std::uint64_t compute_total_fixed_non_full_state_bytes(const ModelTraits & model) noexcept {
    return sat_add_u64(
        sat_add_u64(model.estimated_recurrent_state_bytes, model.estimated_swa_kv_bytes),
        sat_add_u64(model.estimated_ple_history_bytes,
                    sat_add_u64(model.estimated_replay_scratch_bytes,
                                model.estimated_indexer_kv_bytes)));
}

// Deterministic sorted table of resolved fields (never iterates unordered_map directly).
struct ResolvedFieldTable {
    std::map<std::string, FieldProvenance> fields;
    bool auto_opt_effective = true;
    PrecisionTier precision_tier = PrecisionTier::Balanced;
    PolicyEnvClass derived_env = PolicyEnvClass::CpuFallback;
    bool host_hs_usable = false;
    double vram_coverage_ratio = 1.0;
    std::uint64_t net_expert_vram_bytes = 0ULL;

    std::string get_str(const std::string & key, std::string_view fallback = "") const {
        const auto it = fields.find(key);
        if (it != fields.end()) {
            return it->second.resolved_literal;
        }
        return std::string(fallback);
    }

    bool get_bool(const std::string & key, bool fallback = false) const {
        const auto it = fields.find(key);
        if (it != fields.end()) {
            return it->second.resolved_literal == "true";
        }
        return fallback;
    }

    std::int64_t get_i64(const std::string & key, std::int64_t fallback = 0) const {
        const auto it = fields.find(key);
        if (it != fields.end() && !it->second.resolved_literal.empty()) {
            try {
                std::size_t pos = 0u;
                const long long v = std::stoll(it->second.resolved_literal, &pos, 10);
                if (pos == it->second.resolved_literal.size()) {
                    return static_cast<std::int64_t>(v);
                }
            } catch (...) {
                return fallback;
            }
        }
        return fallback;
    }

    double get_f64(const std::string & key, double fallback = 0.0) const {
        const auto it = fields.find(key);
        if (it != fields.end() && !it->second.resolved_literal.empty()) {
            double v = 0.0;
            if (parse_f64_classic_local(it->second.resolved_literal, v)) {
                return v;
            }
        }
        return fallback;
    }

    std::uint64_t get_u64_bytes(const std::string & key, std::uint64_t fallback = 0ULL) const {
        const auto it = fields.find(key);
        if (it != fields.end() && !it->second.resolved_literal.empty()) {
            std::uint64_t bytes = 0ULL;
            std::string err;
            if (parse_byte_size_strict(it->second.resolved_literal, bytes, err)) {
                return bytes;
            }
        }
        return fallback;
    }

    const FieldProvenance * find(const std::string & key) const noexcept {
        const auto it = fields.find(key);
        return (it != fields.end()) ? &it->second : nullptr;
    }

    bool is_explicit_value(const std::string & key) const noexcept {
        const auto * p = find(key);
        return p != nullptr && is_user_explicit_source(p->source) &&
               p->intent_state == ValueIntentState::ExplicitValue;
    }

    bool is_user_set(const std::string & key) const noexcept {
        const auto * p = find(key);
        return p != nullptr && is_user_explicit_source(p->source);
    }
};

// Derive PolicyEnvClass and host_hs_usable deterministically from ExecutionFacts + explicit budgets,
// using full total_expert_bytes and all legacy deduction terms (never active_weight_bytes_b1).
void derive_env_classification(const RequestedConfig & request,
                               const ExecutionFacts & facts,
                               PolicyEnvClass & out_env,
                               bool & out_host_hs_usable,
                               double & out_vram_coverage,
                               std::uint64_t & out_net_expert_vram) {
    out_host_hs_usable = false;
    out_vram_coverage = 1.0;
    out_net_expert_vram = 0ULL;

    const PhysicalTopology topo = facts.topology.physical_topology;
    if (topo == PhysicalTopology::StrongUmaGpu || topo == PhysicalTopology::WeakIgpu) {
        bool any_mobile = false;
        for (const auto & d : facts.topology.devices) {
            if (d.is_mobile_gpu) any_mobile = true;
        }
        out_env = (topo == PhysicalTopology::StrongUmaGpu)
            ? (any_mobile ? PolicyEnvClass::TypeB_MobileUMA : PolicyEnvClass::TypeB_StrongUMA)
            : PolicyEnvClass::CpuFallback;
        out_host_hs_usable = false;

        // Single-source UMA budget ceiling D across unique physical pools (already accounts for
        // hard_floor + active gui_delta + uma_reserve once; never double-deduct safety_headroom_bytes).
        std::vector<ConflictDiagnostic> env_bdiags;
        const auto pbudgets = resolve_all_pool_budgets(request, facts, nullptr, env_bdiags);
        std::uint64_t uma_ceiling_sum = 0ULL;
        bool any_uma_known = false;
        for (const auto & pb : pbudgets) {
            if (pb.capacity_known) {
                any_uma_known = true;
                uma_ceiling_sum = sat_add_u64(uma_ceiling_sum, pb.pool_cap_d_bytes);
            }
        }
        if (!any_uma_known) {
            out_net_expert_vram = 0ULL;
            out_vram_coverage = 0.0;
            return;
        }
        const PlePlacementBreakdown ple_uma = compute_ple_placement(facts, -1);
        const std::uint64_t uma_gpu_non_exp =
            ple_uma.effective_gpu_non_expert_bytes(facts.model.total_non_expert_bytes);
        const std::uint64_t uma_ple_host_bytes = ple_uma.table_on_host ? ple_uma.host_table_bytes : 0ULL;
        std::uint64_t deductions = sat_add_u64(
            sat_add_u64(uma_gpu_non_exp, uma_ple_host_bytes), facts.estimated_kv_bytes);
        deductions = sat_add_u64(deductions, facts.compute_workspace_bytes);
        std::uint64_t v_net = (uma_ceiling_sum > deductions) ? (uma_ceiling_sum - deductions) : 0ULL;
        if (const auto it = request.field_intents.find("pass.cap.joint_solver.cs_budget");
            it != request.field_intents.end() && !it->second.resolved_literal.empty()) {
            std::uint64_t b = 0ULL;
            std::string err;
            if (parse_byte_size_strict(it->second.resolved_literal, b, err) && b > 0ULL) {
                v_net = std::min(v_net, b);
            }
        }
        out_net_expert_vram = v_net;
        out_vram_coverage = (facts.model.total_expert_bytes > 0ULL)
            ? (static_cast<double>(v_net) / static_cast<double>(facts.model.total_expert_bytes))
            : 1.0;
        return;
    }
    if (topo == PhysicalTopology::CpuOnly || facts.topology.backend == BackendKind::Cpu ||
        facts.topology.devices.empty()) {
        out_env = PolicyEnvClass::CpuFallback;
        out_host_hs_usable = false;
        out_vram_coverage = 0.0;
        return;
    }

    // Discrete GPU: aggregate conservatively across unique physical mem_pool_ids (order-independent).
    const auto agg_pools_dgpu = aggregate_physical_pools(facts.topology.devices);
    std::uint64_t total_free_vram = 0ULL;
    for (const auto & kv : agg_pools_dgpu) {
        if (!kv.second.any_unknown_free) {
            total_free_vram = sat_add_u64(total_free_vram, kv.second.conservative_vram_free_bytes);
        }
    }

    EnvClassificationInput ein{};
    ein.topology = DeviceTopologyClass::discrete_gpu;
    ein.total_free_vram_bytes = total_free_vram;
    ein.model_expert_bytes = facts.model.total_expert_bytes;
    const PlePlacementBreakdown ple_dgpu = compute_ple_placement(facts, -1);
    ein.non_expert_bytes = ple_dgpu.effective_gpu_non_expert_bytes(facts.model.total_non_expert_bytes);
    ein.estimated_kv_bytes = facts.estimated_kv_bytes;
    ein.compute_workspace_bytes = facts.compute_workspace_bytes;
    ein.driver_misc_reserve_bytes = facts.driver_misc_reserve_bytes;
    ein.safety_headroom_bytes = facts.safety_headroom_bytes;
    ein.host_mem_available_bytes = facts.host.host_ram_avail_bytes;

    if (const auto it = request.field_intents.find("pass.guard.desktop_vram.driver_reserve");
        it != request.field_intents.end() && !it->second.resolved_literal.empty()) {
        std::uint64_t b = 0ULL;
        std::string err;
        if (parse_byte_size_strict(it->second.resolved_literal, b, err) && b > 0ULL) {
            ein.driver_misc_reserve_bytes = b;
        }
    }
    if (const auto it = request.field_intents.find("pass.cap.joint_solver.cs_budget");
        it != request.field_intents.end() && !it->second.resolved_literal.empty()) {
        std::uint64_t b = 0ULL;
        std::string err;
        if (parse_byte_size_strict(it->second.resolved_literal, b, err)) {
            ein.explicit_cs_budget_bytes = b;
        }
    }
    if (const auto it = request.field_intents.find("pass.cap.joint_solver.hs_budget");
        it != request.field_intents.end() && !it->second.resolved_literal.empty()) {
        std::uint64_t b = 0ULL;
        std::string err;
        if (parse_byte_size_strict(it->second.resolved_literal, b, err)) {
            ein.explicit_hs_budget_bytes = b;
        }
    }

    const EnvClassificationResult cres = classify_runtime_env(ein);
    out_host_hs_usable = cres.host_hs_usable;
    out_vram_coverage = cres.vram_coverage_ratio;
    out_net_expert_vram = cres.net_expert_vram_bytes;
    out_env = derive_policy_env_class(cres.env_class, topo);
}

// Phase 0 resolution: Default -> AutoOptLayer -> MetaPresetLayer -> User explicit layers.
ResolvedFieldTable resolve_effective_fields(const RequestedConfig & request,
                                            const ExecutionFacts & facts) {
    ResolvedFieldTable tbl{};
    derive_env_classification(request, facts, tbl.derived_env, tbl.host_hs_usable,
                              tbl.vram_coverage_ratio, tbl.net_expert_vram_bytes);
    tbl.auto_opt_effective = (request.entry_mode == EntryMode::Manual)
        ? false
        : request.auto_opt_explicit.value_or(true);

    // 1. Populate Schema defaults deterministically across all registered atomic passes & telemetry.
    for (const auto & desc : pass_registry()) {
        if (desc.is_meta_pass) {
            continue;
        }
        const std::string prefix = "pass." + std::string(desc.canonical_name) + ".";
        for (const auto & p : desc.params) {
            if (p.internal_only) {
                continue;
            }
            FieldProvenance prov{};
            prov.qualified_key = prefix + std::string(p.canonical_key);
            prov.intent_state = ValueIntentState::Unset;
            prov.source = ValueSource::Default;
            prov.resolved_literal = std::string(p.default_literal);
            prov.reason = "schema_default";
            tbl.fields[prov.qualified_key] = std::move(prov);
        }
    }
    for (const auto & p : telemetry_section_schema()) {
        FieldProvenance prov{};
        prov.qualified_key = "obs.telemetry." + std::string(p.canonical_key);
        prov.intent_state = ValueIntentState::Unset;
        prov.source = ValueSource::Default;
        prov.resolved_literal = std::string(p.default_literal);
        prov.reason = "schema_default";
        tbl.fields[prov.qualified_key] = std::move(prov);
    }

    auto set_layer = [&](const std::string & qk,
                         std::string val,
                         ValueSource src,
                         std::string reason) {
        auto & dst = tbl.fields[qk];
        dst.qualified_key = qk;
        dst.source = src;
        dst.intent_state = ValueIntentState::Unset;
        dst.resolved_literal = std::move(val);
        dst.reason = std::move(reason);
    };

    // 2. Apply independent Hardware AutoOptLayer (only when auto_opt == on and topology is known).
    // Preserves zero default drift for empty configuration baselines.
    const bool auto_opt_hw_active =
        tbl.auto_opt_effective && (facts.topology.physical_topology != PhysicalTopology::Unknown);
    if (auto_opt_hw_active) {
        set_layer("pass.io.storage_engine.io_engine", "auto", ValueSource::AutoOptLayer,
                  "auto_opt: probe io_uring with pread fallback");

        const std::uint64_t model_footprint_bytes =
            (facts.model.total_expert_bytes > 0ULL)
                ? facts.model.total_expert_bytes
                : facts.model.total_non_expert_bytes;
        const bool over_ram =
            model_footprint_bytes > 0ULL &&
            facts.host.host_ram_avail_bytes > 0ULL &&
            model_footprint_bytes > facts.host.host_ram_avail_bytes;
        if (over_ram) {
            set_layer("pass.io.storage_engine.direct_io", "auto", ValueSource::AutoOptLayer,
                      "auto_opt: model footprint exceeds host RAM, probe direct I/O");
        }

        if (facts.topology.physical_topology != PhysicalTopology::CpuOnly &&
            facts.topology.backend != BackendKind::Cpu) {
            if (facts.topology.adreno_auto_fa_guard_active) {
                set_layer("pass.guard.device_placement.flash_attn", "off", ValueSource::AutoOptLayer,
                          "auto_opt: Adreno Vulkan F16 FA guard disables auto FlashAttention");
            } else {
                set_layer("pass.guard.device_placement.flash_attn", "on", ValueSource::AutoOptLayer,
                          "auto_opt: GPU FlashAttention enabled");
            }
            set_layer("pass.moe.vram_policy.policy", "auto", ValueSource::AutoOptLayer,
                      "auto_opt: frequency-protected 2Q or LRU by residency");

            if (facts.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
                tbl.derived_env == PolicyEnvClass::TypeB_StrongUMA) {
                set_layer("pass.moe.cold_cpu.mode", "off", ValueSource::AutoOptLayer,
                          "auto_opt: strong UMA unified pool disables Cold-CPU");
                set_layer("pass.moe.paged_pool.hs_tiering", "off", ValueSource::AutoOptLayer,
                          "auto_opt: strong UMA disables Host HS tiering");
            } else if (tbl.derived_env == PolicyEnvClass::TypeA) {
                set_layer("pass.moe.cold_cpu.mode", "off", ValueSource::AutoOptLayer,
                          "auto_opt: Type A disables Cold-CPU");
                set_layer("pass.moe.paged_pool.hs_tiering", "off", ValueSource::AutoOptLayer,
                          "auto_opt: Type A disables Host HS tiering");
            } else {
                set_layer("pass.moe.cold_cpu.mode", "auto", ValueSource::AutoOptLayer,
                          "auto_opt: discrete/non-UMA GPU enables auto Cold-CPU threshold");
                set_layer("pass.moe.paged_pool.hs_tiering", "auto", ValueSource::AutoOptLayer,
                          "auto_opt: enable HS tiering when Cold-CPU active");
            }
        } else {
            const bool tight_ram =
                (facts.host.host_ram_avail_bytes > 0ULL && facts.host.host_ram_avail_bytes <= 8ULL * kGiB) ||
                over_ram;
            if (tight_ram) {
                set_layer("pass.io.storage_engine.p0_io_threads", "2", ValueSource::AutoOptLayer,
                          "auto_opt: cpu_fallback tight RAM p0_io_threads=2");
                set_layer("pass.moe.paged_pool.cs_pretouch", "false", ValueSource::AutoOptLayer,
                          "auto_opt: cpu_fallback tight RAM keeps cs_pretouch=false");
            } else if (facts.host.host_ram_avail_bytes > 8ULL * kGiB) {
                set_layer("pass.moe.paged_pool.cs_pretouch", "true", ValueSource::AutoOptLayer,
                          "auto_opt: cpu_fallback ample RAM pretouch");
            }
            if (facts.model.is_moe && facts.topology.ppr_experts_enabled) {
                set_layer("pass.moe.paged_pool.slot_pool", "on", ValueSource::AutoOptLayer,
                          "auto_opt: cpu_fallback unified SlotPool");
            }
            set_layer("pass.moe.async_pipeline.prefill_cs_retain", "last_token", ValueSource::AutoOptLayer,
                      "auto_opt: retain last_token on CPU prefill");
            set_layer("pass.moe.async_pipeline.prefill_coalesce_read", "true", ValueSource::AutoOptLayer,
                      "auto_opt: coalesce adjacent prefill expert reads");
        }
    }

    // 3. Apply Meta-Pass base expansion (exact / balanced / throughput; "auto" and "none" add no preset overrides).
    const std::string & base = request.meta_preset_base;
    if (base == "exact") {
        tbl.precision_tier = PrecisionTier::Exact;
        for (const auto & e : preset_preference_table("exact")) {
            set_layer(std::string(e.qualified_key), std::string(e.literal),
                      ValueSource::MetaPresetLayer, "meta.exact");
        }
    } else if (request.entry_mode != EntryMode::Manual && (base == "balanced" || base == "throughput")) {
        tbl.precision_tier = (base == "throughput") ? PrecisionTier::Throughput : PrecisionTier::Balanced;
        const std::string tag = (base == "throughput") ? "meta.throughput" : "meta.balanced";
        for (const auto & e : preset_preference_table(base)) {
            set_layer(std::string(e.qualified_key), std::string(e.literal),
                      ValueSource::MetaPresetLayer, tag);
        }
    }
    if (request.strict_exact) {
        tbl.precision_tier = PrecisionTier::Exact;
    }

    // 4. Overlay explicit user intents (Env / ConfigDir / ConfigFile / Cli) in sorted key order.
    std::vector<std::string> req_keys;
    req_keys.reserve(request.field_intents.size());
    for (const auto & kv : request.field_intents) {
        req_keys.push_back(kv.first);
    }
    std::sort(req_keys.begin(), req_keys.end());
    for (const auto & k : req_keys) {
        const auto & prov = request.field_intents.at(k);
        if (prov.intent_state == ValueIntentState::Unset) {
            continue;
        }
        tbl.fields[k] = prov;
    }

    // 4b. Apply upstream CLI parameters projected onto RequestedConfig when not already overridden at Cli+.
    if (request.explicit_ngl.has_value()) {
        const auto * cur = tbl.find("pass.guard.device_placement.ngl");
        if (!cur || static_cast<int>(cur->source) < static_cast<int>(ValueSource::Cli)) {
            set_layer("pass.guard.device_placement.ngl",
                      std::to_string(*request.explicit_ngl),
                      ValueSource::Cli, "cli_explicit_ngl");
        }
    }
    if (request.explicit_flash_attn.has_value() && !request.explicit_flash_attn->empty()) {
        const auto * cur = tbl.find("pass.guard.device_placement.flash_attn");
        if (!cur || static_cast<int>(cur->source) < static_cast<int>(ValueSource::Cli)) {
            const std::string & fa = *request.explicit_flash_attn;
            FieldProvenance fp{};
            fp.qualified_key = "pass.guard.device_placement.flash_attn";
            fp.intent_state = (fa == "auto") ? ValueIntentState::ExplicitAuto : ValueIntentState::ExplicitValue;
            fp.source = ValueSource::Cli;
            fp.source_file = "<cli>";
            fp.resolved_literal = fa;
            fp.reason = "cli_explicit_flash_attn";
            tbl.fields[fp.qualified_key] = std::move(fp);
        }
    }
    // 4c. Post-merge strict_exact projection: enforce exact KV auto planning over non-user presets
    //     (e.g. balanced + strict_exact = true) while preserving explicit user conflict diagnostics.
    if (request.strict_exact) {
        auto & kae = tbl.fields["pass.cap.joint_solver.kv_auto_exact"];
        if (!is_user_explicit_source(kae.source)) {
            kae.qualified_key = "pass.cap.joint_solver.kv_auto_exact";
            kae.intent_state = ValueIntentState::ExplicitValue;
            kae.source = ValueSource::MetaPresetLayer;
            kae.resolved_literal = "true";
            kae.reason = "enforced_by_strict_exact";
        }
    }

    // 5. Cross-field normalization invariants matching legacy runtime_config resolution:
    if (tbl.get_str("pass.moe.async_pipeline.overlap") == "off") {
        auto & h2d = tbl.fields["pass.moe.async_pipeline.h2d"];
        h2d.resolved_literal = "off";
        h2d.reason = "forced_off_by_async_overlap_off";
    }
    {
        const auto * kv_mode_p = tbl.find("pass.cap.joint_solver.kv_offload_mode");
        if (kv_mode_p && kv_mode_p->resolved_literal != "auto") {
            const ValueSource km_src = kv_mode_p->source;
            const std::string km_lit = kv_mode_p->resolved_literal;
            constexpr std::string_view kQsaPrefix = "pass.kv.streaming_qsa.";
            for (auto & kv : tbl.fields) {
                if (kv.first.size() > kQsaPrefix.size() &&
                    kv.first.compare(0u, kQsaPrefix.size(), kQsaPrefix) == 0 &&
                    static_cast<int>(km_src) > static_cast<int>(kv.second.source)) {
                    if (kv.first == "pass.kv.streaming_qsa.mode" && kv.second.resolved_literal != "off") {
                        kv.second.resolved_literal = "off";
                    }
                    kv.second.reason = "suppressed_by_higher_precedence_kv_offload_mode";
                }
            }
            if (km_lit == "tier_a" || km_lit == "off" || km_lit == "b1_hybrid") {
                constexpr std::string_view kWarmPrefix = "pass.kv.warm_cache.";
                constexpr std::string_view kTierPrefix = "pass.kv.tiered_m3.";
                for (auto & kv : tbl.fields) {
                    if (kv.first.size() > kWarmPrefix.size() &&
                        kv.first.compare(0u, kWarmPrefix.size(), kWarmPrefix) == 0 &&
                        static_cast<int>(km_src) > static_cast<int>(kv.second.source)) {
                        if (kv.first == "pass.kv.warm_cache.pages") {
                            kv.second.resolved_literal = "0";
                        }
                        kv.second.reason = "suppressed_by_higher_precedence_kv_offload_mode";
                    } else if (kv.first.size() > kTierPrefix.size() &&
                               kv.first.compare(0u, kTierPrefix.size(), kTierPrefix) == 0 &&
                               static_cast<int>(km_src) > static_cast<int>(kv.second.source)) {
                        if (kv.first == "pass.kv.tiered_m3.cold_dtype") {
                            kv.second.resolved_literal = "off";
                        } else if (kv.first == "pass.kv.tiered_m3.sparse") {
                            kv.second.resolved_literal = "false";
                        }
                        kv.second.reason = "suppressed_by_higher_precedence_kv_offload_mode";
                    }
                }
            }
        }
    }
    {
        const auto * eng_p = tbl.find("pass.io.storage_engine.io_engine");
        const auto * dio_p = tbl.find("pass.io.storage_engine.direct_io");
        const auto * slots_p = tbl.find("pass.io.storage_engine.io_uring_direct_slots");
        if (slots_p && tbl.get_i64("pass.io.storage_engine.io_uring_direct_slots", 0) > 0) {
            const bool eng_off = (eng_p && eng_p->resolved_literal == "pread");
            const bool dio_off = (dio_p && dio_p->resolved_literal == "off");
            if (eng_off || dio_off) {
                ValueSource parent_src = ValueSource::Default;
                if (eng_off && dio_off) {
                    parent_src = static_cast<int>(eng_p->source) >= static_cast<int>(dio_p->source)
                        ? eng_p->source : dio_p->source;
                } else {
                    parent_src = eng_off ? eng_p->source : dio_p->source;
                }
                if (static_cast<int>(parent_src) > static_cast<int>(slots_p->source)) {
                    auto & sl = tbl.fields["pass.io.storage_engine.io_uring_direct_slots"];
                    sl.resolved_literal = "0";
                    sl.reason = "suppressed_by_higher_precedence_io_parent";
                }
            }
        }
    }
    if (auto_opt_hw_active && tbl.get_str("pass.io.storage_engine.direct_io") == "off") {
        auto & fr = tbl.fields["pass.io.storage_engine.expert_fadv_random"];
        if (!is_user_explicit_source(fr.source)) {
            fr.resolved_literal = "true";
            fr.source = ValueSource::AutoOptLayer;
            fr.reason = "auto_opt: buffered random expert reads";
        }
    }

    return tbl;
}

// Compute aggregated operator capability across participating devices (sorted deterministically).
DeviceOpCaps compute_effective_op_caps(const ExecutionFacts & facts,
                                       const std::vector<DeviceOpCaps> * post_load_caps = nullptr) {
    const auto & src = (post_load_caps != nullptr && !post_load_caps->empty())
        ? *post_load_caps
        : facts.topology.per_device_op_caps;
    if (src.empty()) {
        return DeviceOpCaps{};
    }

    std::vector<std::int32_t> dev_ids;
    if (!facts.topology.devices.empty()) {
        for (const auto & d : facts.topology.devices) dev_ids.push_back(d.device_idx);
    } else {
        for (const auto & c : src) dev_ids.push_back(c.device_idx);
    }
    std::sort(dev_ids.begin(), dev_ids.end());
    dev_ids.erase(std::unique(dev_ids.begin(), dev_ids.end()), dev_ids.end());

    DeviceOpCaps combined{};
    bool init = false;
    auto fold_cap = [](TriStateCap & dst, TriStateCap val, bool first) {
        dst = first ? val : combine_tri_state_cap(dst, val);
    };
    for (std::int32_t did : dev_ids) {
        const DeviceOpCaps per_dev = aggregate_device_op_caps(did, src);
        fold_cap(combined.supports_fa_q8_0, per_dev.supports_fa_q8_0, !init);
        fold_cap(combined.supports_fa_q4_0, per_dev.supports_fa_q4_0, !init);
        fold_cap(combined.supports_fa_kv_rows, per_dev.supports_fa_kv_rows, !init);
        fold_cap(combined.supports_top_k_rows, per_dev.supports_top_k_rows, !init);
        fold_cap(combined.supports_fa_scan_mask_bias_indexed, per_dev.supports_fa_scan_mask_bias_indexed, !init);
        fold_cap(combined.supports_conv_2d_dw_direct, per_dev.supports_conv_2d_dw_direct, !init);
        fold_cap(combined.supports_bf16_mmid_down, per_dev.supports_bf16_mmid_down, !init);
        init = true;
    }
    return combined;
}

bool backend_has_kv_quant_warm_ext(BackendKind backend, const ExtCaps & ec) noexcept {
    switch (backend) {
        case BackendKind::Hip:    return ec.hip_kv_quant_warm;
        case BackendKind::Cuda:   return ec.cuda_kv_quant_warm;
        case BackendKind::Vulkan: return ec.vulkan_kv_quant_warm;
        case BackendKind::Metal:
        case BackendKind::Cpu:    return false;
    }
    return false;
}

std::uint8_t cold_dtype_to_tier_code(std::string_view cold_dtype) noexcept {
    if (cold_dtype == "q4_0" || cold_dtype == "q3_k") return 2u;
    if (cold_dtype == "q3_ppr") return 3u;
    if (cold_dtype == "q2_ppr") return 4u;
    return 0u;
}

bool cold_cpu_model_traits_compatible(const ModelTraits & m) noexcept {
    if (!m.is_moe) {
        return false;
    }
    if (m.ffn_activation != FfnActivation::StandardSilu) {
        return false;
    }
    if (m.expert_layout == ExpertLayout::ungated_2role || m.has_any_ungated_moe_layer) {
        return false;
    }
    if (m.has_expert_bias || m.has_mmid_down_bf16) {
        return false;
    }
    return true;
}

// Determine whether a tuning key on an inactive pass is a disable/control switch.
bool is_benign_off_control_key(std::string_view pass_name,
                               std::string_view param_key,
                               std::string_view literal) noexcept {
    if (literal == "off" || literal == "false") {
        if (param_key == "mode" || param_key == "borrow" || param_key == "slot_pool" ||
            param_key == "overlap" || param_key == "h2d" || param_key == "dual_branch" ||
            param_key == "expert_aware" || param_key == "mixed_prefill_cap" ||
            param_key == "concurrency_gate" || param_key == "adaptive_d") {
            return true;
        }
        if (pass_name == "kv.tiered_m3" && (param_key == "cold_dtype" || param_key == "sparse")) {
            return true;
        }
    }
    if (pass_name == "kv.warm_cache" && param_key == "pages" && (literal == "0" || literal == "off")) {
        return true;
    }
    if (pass_name == "kv.disk_spill" && param_key == "dir" && literal.empty()) {
        return true;
    }
    if (pass_name == "backend.kernel_tuning") {
        if (param_key == "hip_rdna3_mmvq_mode" && literal == "standard") {
            return true;
        }
        if ((param_key == "vk_inkling2_fusion" || param_key == "vk_mmid_small_batch") &&
            literal == "off") {
            return true;
        }
    }
    return false;
}

// Primary control keys whose explicit "auto" intent actively participates in pruning / yield decisions.
bool is_planning_auto_control_key(std::string_view pass_name,
                                  std::string_view param_key,
                                  std::string_view literal) noexcept {
    if (literal != "auto") {
        return false;
    }
    if (pass_name == "spec.auto_select" && param_key == "mode") return true;
    if (pass_name == "moe.cold_cpu" && param_key == "mode") return true;
    if (pass_name == "kv.streaming_qsa" && param_key == "mode") return true;
    if (pass_name == "kv.elastic_tail" && param_key == "borrow") return true;
    if (pass_name == "moe.async_pipeline" && (param_key == "overlap" || param_key == "h2d" || param_key == "dual_branch")) return true;
    if (pass_name == "sched.slot_batching" && (param_key == "expert_aware" || param_key == "mixed_prefill_cap")) return true;
    if (pass_name == "spec.runtime_control" && (param_key == "concurrency_gate" || param_key == "adaptive_d" || param_key == "sleep_mode")) return true;
    if (pass_name == "kv.warm_cache" && param_key == "pages") return true;
    if (pass_name == "backend.kernel_tuning" &&
        (param_key == "hip_rdna3_mmvq_mode" ||
         param_key == "vk_inkling2_fusion" ||
         param_key == "vk_mmid_small_batch")) {
        return true;
    }
    return false;
}

// GPU-only FlashAttention readiness used by GPU-only KV passes (kv.tiered_m3, kv.streaming_qsa).
bool compute_effective_gpu_flash_attn(const ResolvedFieldTable & tbl,
                                      const ExecutionFacts & facts,
                                      const CandidatePlan & candidate) noexcept {
    if (facts.topology.backend == BackendKind::Cpu) {
        return false;
    }
    if (!candidate.per_device_slices.empty()) {
        for (const auto & s : candidate.per_device_slices) {
            if (!s.flash_attn_active) {
                return false;
            }
        }
        return true;
    }
    const std::string fa = tbl.get_str("pass.guard.device_placement.flash_attn", "auto");
    if (fa == "off") {
        return false;
    }
    if (fa == "auto" && facts.topology.adreno_auto_fa_guard_active) {
        return false;
    }
    return true;
}

// Planned runtime FlashAttention state matching llama_context initialization across BOTH CPU and GPU
// (CPU enables FlashAttention under "auto"/"on" and disables under "off").
bool compute_planned_runtime_flash_attn(const ResolvedFieldTable & tbl,
                                        const ExecutionFacts & facts,
                                        const CandidatePlan & candidate) noexcept {
    if (facts.topology.backend == BackendKind::Cpu) {
        return tbl.get_str("pass.guard.device_placement.flash_attn", "auto") != "off";
    }
    return compute_effective_gpu_flash_attn(tbl, facts, candidate);
}

// Unified Streaming QSA admission predicate shared by planner, validator, and engine:
// requires single non-UMA discrete GPU, effective FlashAttention, GPU KV offload, valid QSA
// indexer/kv_rows, no non-QSA dense/SWA attention layers, and single effective KV stream
// (n_parallel <= 1 in unified or non-unified mode, OR n_parallel > 1 with kv_unified = true;
// multi-slot non-unified strictly rejects Streaming). Recurrent layers and built-in MTP are
// admitted when joint budgeting and rollback constraints are satisfied.
bool is_streaming_qsa_scope_admitted(const ExecutionFacts & facts,
                                     bool eff_fa_active) noexcept {
    const bool legal_stream_count =
        (facts.workload.n_parallel <= 1u) || facts.workload.kv_unified_requested;
    return kv_streaming_qsa_activation_predicate(facts) &&
           eff_fa_active &&
           legal_stream_count &&
           !facts.topology.is_multi_gpu &&
           facts.topology.backend != BackendKind::Cpu &&
           facts.topology.physical_topology != PhysicalTopology::StrongUmaGpu &&
           facts.topology.physical_topology != PhysicalTopology::WeakIgpu &&
           facts.workload.kv_offload_gpu &&
           facts.model.n_layer_kv_swa == 0u &&
           !facts.model.has_hybrid_dense_kv;
}

struct StreamingCsLayoutOption {
    std::uint32_t cs_tokens = 0u;
    double        cs_ratio  = 0.0;
    std::string   granularity = "low";
    std::uint32_t eff_kv_size = 0u;
    bool          fits_in_cs_bypass = false;
};

struct StreamingCsEvaluation {
    bool          fits_in_cs_bypass = false;
    std::uint32_t eff_kv_size       = 0u;
    bool          cs_tokens_explicit = false;
    bool          cs_ratio_explicit  = false;
    std::vector<StreamingCsLayoutOption> layouts;
};

StreamingCsEvaluation evaluate_streaming_cs_layouts(const ResolvedFieldTable & tbl,
                                                    const ExecutionFacts & facts,
                                                    bool allow_step_down) {
    StreamingCsEvaluation out{};
    const FieldProvenance * cs_tok_fp = tbl.find("pass.kv.streaming_qsa.cs_tokens");
    const FieldProvenance * cs_rat_fp = tbl.find("pass.kv.streaming_qsa.cs_ratio");
    out.cs_tokens_explicit = tbl.is_explicit_value("pass.kv.streaming_qsa.cs_tokens");
    out.cs_ratio_explicit  = tbl.is_explicit_value("pass.kv.streaming_qsa.cs_ratio");

    KvStreamingEnvConfig env_cfg{};
    env_cfg.enabled = true;
    const std::int64_t raw_cs_tok = tbl.get_i64("pass.kv.streaming_qsa.cs_tokens", 0);
    const double qsa_eff_cs_ratio = tbl.get_f64("pass.kv.streaming_qsa.cs_ratio", 0.0);
    const std::string base_gran = tbl.get_str("pass.kv.streaming_qsa.granularity", "low");
    const int tok_prio = (out.cs_tokens_explicit && cs_tok_fp) ? static_cast<int>(cs_tok_fp->source) : -1;
    const int rat_prio = (out.cs_ratio_explicit && cs_rat_fp) ? static_cast<int>(cs_rat_fp->source) : -1;
    env_cfg.cs_tokens = (raw_cs_tok > 0)
        ? static_cast<std::uint32_t>(std::min<std::int64_t>(
              raw_cs_tok, std::numeric_limits<std::uint32_t>::max()))
        : 32768u;
    env_cfg.cs_ratio = static_cast<float>(qsa_eff_cs_ratio);
    if (out.cs_tokens_explicit && raw_cs_tok == 0) {
        env_cfg.cs_tokens_explicit = false;
        env_cfg.cs_ratio_explicit  = out.cs_ratio_explicit && (qsa_eff_cs_ratio > 0.0);
    } else if (out.cs_tokens_explicit && out.cs_ratio_explicit) {
        if (rat_prio > tok_prio) {
            env_cfg.cs_tokens_explicit = false;
            env_cfg.cs_ratio_explicit  = (qsa_eff_cs_ratio > 0.0);
        } else if (tok_prio > rat_prio) {
            env_cfg.cs_tokens_explicit = true;
            env_cfg.cs_ratio_explicit  = false;
        } else {
            env_cfg.cs_tokens_explicit = true;
            env_cfg.cs_ratio_explicit  = (qsa_eff_cs_ratio > 0.0);
        }
    } else {
        env_cfg.cs_tokens_explicit = out.cs_tokens_explicit;
        env_cfg.cs_ratio_explicit  = out.cs_ratio_explicit && (qsa_eff_cs_ratio > 0.0);
    }
    env_cfg.granularity = parse_kv_streaming_granularity(base_gran.c_str());

    std::uint32_t raw_ctx = facts.workload.n_ctx_total;
    if (raw_ctx == 0u && facts.workload.n_ctx_per_slot > 0u) {
        const std::uint32_t np = std::max<std::uint32_t>(1u, facts.workload.n_parallel);
        raw_ctx = facts.workload.kv_unified_requested
            ? facts.workload.n_ctx_per_slot
            : static_cast<std::uint32_t>(std::min<std::uint64_t>(
                  static_cast<std::uint64_t>(facts.workload.n_ctx_per_slot) * static_cast<std::uint64_t>(np),
                  static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())));
    }
    const std::uint32_t kpool = (facts.model.qsa_compress_ratio > 0u) ? facts.model.qsa_compress_ratio : 4u;
    const std::uint32_t top_k = (facts.model.indexer_top_k > 0u) ? facts.model.indexer_top_k : 2048u;

    if (raw_ctx > 0u) {
        const NormalizedContextDims ncd = normalize_context_dims(
            raw_ctx,
            raw_ctx,
            std::max<std::uint32_t>(1u, facts.workload.n_parallel),
            facts.workload.n_batch,
            facts.workload.n_ubatch,
            facts.workload.kv_unified_requested);
        out.eff_kv_size = (ncd.n_ctx_seq > 0u) ? ncd.n_ctx_seq : raw_ctx;
        KvStreamingGranularity resolved_gran = env_cfg.granularity;
        const std::uint32_t aligned = compute_streaming_cs_size(
            out.eff_kv_size, env_cfg, kpool, top_k, &resolved_gran, nullptr);
        if (aligned >= out.eff_kv_size) {
            out.fits_in_cs_bypass = true;
            return out;
        }
        StreamingCsLayoutOption primary{};
        primary.cs_tokens = aligned;
        primary.cs_ratio = qsa_eff_cs_ratio;
        primary.granularity = kv_streaming_granularity_name(resolved_gran);
        primary.eff_kv_size = out.eff_kv_size;
        out.layouts.push_back(primary);

        const bool cs_locked = env_cfg.cs_tokens_explicit || env_cfg.cs_ratio_explicit;
        if (allow_step_down && !cs_locked && aligned > 4096u) {
            const std::uint32_t step_targets[2] = { aligned / 2u, aligned / 4u };
            for (std::uint32_t target_tok : step_targets) {
                if (target_tok == 0u || target_tok >= out.layouts.back().cs_tokens) {
                    continue;
                }
                KvStreamingEnvConfig step_cfg = env_cfg;
                step_cfg.cs_tokens = target_tok;
                step_cfg.cs_tokens_explicit = true;
                step_cfg.cs_ratio_explicit = false;
                KvStreamingGranularity step_gran = env_cfg.granularity;
                const std::uint32_t step_aligned = compute_streaming_cs_size(
                    out.eff_kv_size, step_cfg, kpool, top_k, &step_gran, nullptr);
                if (step_aligned > 0u && step_aligned < out.layouts.back().cs_tokens &&
                    step_aligned < out.eff_kv_size) {
                    StreamingCsLayoutOption opt{};
                    opt.cs_tokens = step_aligned;
                    opt.cs_ratio = 0.0;
                    opt.granularity = kv_streaming_granularity_name(step_gran);
                    opt.eff_kv_size = out.eff_kv_size;
                    out.layouts.push_back(std::move(opt));
                }
            }
        }
        return out;
    }

    StreamingCsLayoutOption fallback_opt{};
    if (env_cfg.cs_tokens_explicit && env_cfg.cs_tokens > 0u) {
        fallback_opt.cs_tokens = ((env_cfg.cs_tokens + 255u) / 256u) * 256u;
    }
    fallback_opt.cs_ratio = qsa_eff_cs_ratio;
    fallback_opt.granularity = kv_streaming_granularity_name(env_cfg.granularity);
    out.layouts.push_back(std::move(fallback_opt));
    return out;
}

// Build canonical deterministic fallback identity (includes target_device_idx; unifies caller & auto MTP/ngram).
std::string make_canonical_fallback_id(DraftSourceKind source_kind,
                                       std::string_view spec_kind,
                                       std::string_view model_path,
                                       std::int32_t eff_device_idx) {
    if (source_kind == DraftSourceKind::BuiltinMtp) {
        if (spec_kind == "draft-mtp") {
            return "builtin_mtp:draft-mtp:dev=" + std::to_string(eff_device_idx);
        }
        return "builtin_mtp:dev=" + std::to_string(eff_device_idx);
    }
    if (source_kind == DraftSourceKind::ZeroCostNgram) {
        const std::string_view norm_kind = spec_kind.empty() ? std::string_view("ngram-mod") : spec_kind;
        return "zero_cost:" + std::string(norm_kind) + ":dev=" + std::to_string(eff_device_idx);
    }
    if (source_kind == DraftSourceKind::None) {
        return "none";
    }
    const std::string_view norm_kind = spec_kind.empty() ? std::string_view("draft") : spec_kind;
    return "ext:" + std::to_string(static_cast<unsigned>(source_kind)) + ":" +
           std::string(norm_kind) + ":" + std::string(model_path) +
           ":dev=" + std::to_string(eff_device_idx);
}

bool validate_pool_summary_integrity(const PoolAccountingSummary & pool_sum,
                                     std::string_view stage_prefix,
                                     std::vector<ConflictDiagnostic> & out_diags) {
    bool ok = true;
    const std::string rule = (stage_prefix == "post_load")
        ? "post_load_pool_accounting_error"
        : "pool_accounting_integrity_error";
    if (pool_sum.cross_pool_alloc_id_conflict) {
        push_hard(out_diags, "hard_conflict", rule,
                  "alloc_views", "cross_pool_alloc_id_conflict=true",
                  "duplicate non-zero alloc_id appeared across distinct physical memory pools",
                  "assign independent alloc_id per physical memory pool copy");
        ok = false;
    }
    if (pool_sum.has_invalid_interval_overflow) {
        push_hard(out_diags, "hard_conflict", rule,
                  "alloc_views", "has_invalid_interval_overflow=true",
                  "allocation view offset + size overflowed uint64_t",
                  "fix invalid allocation view interval");
        ok = false;
    }
    if (pool_sum.has_total_bytes_saturated || pool_sum.has_counter_saturated) {
        push_hard(out_diags, "hard_conflict", rule,
                  "alloc_views", "pool_accounting_saturated=true",
                  "allocation byte or view counter saturated uint64_t/uint32_t limits",
                  "reduce allocation sizes to valid finite bounds");
        ok = false;
    }
    if (pool_sum.has_alloc_real_size_conflict) {
        push_hard(out_diags, "hard_conflict", rule,
                  "alloc_views", "has_alloc_real_size_conflict=true",
                  "conflicting backing allocation root real sizes reported for the same non-zero alloc_id",
                  "report a single authoritative alloc_real_size_bytes per backing allocation root");
        ok = false;
    }
    if (pool_sum.has_view_exceeds_alloc_real_size) {
        push_hard(out_diags, "hard_conflict", rule,
                  "alloc_views", "has_view_exceeds_alloc_real_size=true",
                  "allocation view interval [offset, offset + size) exceeds backing alloc_real_size_bytes",
                  "report valid sub-view offsets and sizes within the backing allocation root bounds");
        ok = false;
    }
    if (pool_sum.has_alignment_violation) {
        push_hard(out_diags, "hard_conflict", rule,
                  "alloc_views", "has_alignment_violation=true",
                  "allocation view offset violated declared root alignment",
                  "align sub-view offsets to backing allocation root alignment");
        ok = false;
    }
    if (pool_sum.has_illegal_overlap) {
        push_hard(out_diags, "hard_conflict", rule,
                  "alloc_views", "has_illegal_overlap=true",
                  "overlapping sub-views reported on a disjoint-required allocation root",
                  "ensure exclusive or disjoint-required sub-views do not overlap");
        ok = false;
    }
    if (pool_sum.has_root_scope_conflict || pool_sum.has_root_generation_conflict || pool_sum.has_root_owner_conflict) {
        push_hard(out_diags, "hard_conflict", rule,
                  "alloc_views", "root_metadata_conflict=true",
                  "views referencing the same allocation root reported conflicting scope, owner, or generation",
                  "stamp consistent root scope, owner, and generation across all views of a backing root");
        ok = false;
    }
    return ok;
}

bool is_capacity_failure_rule(std::string_view rule_id) noexcept {
    return rule_id == "post_load_capacity_insufficient" ||
           rule_id == "post_load_uma_ceiling_exceeded" ||
           rule_id == "post_load_dgpu_vram_exceeded" ||
           rule_id == "post_load_graph_workspace_exceeded" ||
           rule_id == "post_load_host_quota_exceeded" ||
           rule_id == "post_load_pool_accounting_error" ||
           rule_id == "post_load_os_watermark_dropped" ||
           rule_id == "guard_uma_pool_ceiling_exceeded" ||
           rule_id == "guard_dgpu_pool_ceiling_exceeded" ||
           rule_id == "guard_host_ram_ceiling_exceeded" ||
           rule_id == "pool_reservation_exceeded" ||
           rule_id == "budget_arithmetic_overflow";
}

} // namespace

std::map<std::uint32_t, std::uint64_t> account_bucket_incremental_views_by_pool(
    const std::vector<AllocViewTag> & views,
    SubquotaBucket target_bucket) {
    struct RootMeta {
        bool has_match = false;
        bool has_non_match = false;
        bool any_incremental = false;
    };
    std::map<std::pair<std::uint32_t, std::uint64_t>, RootMeta> root_meta;
    for (const auto & v : views) {
        if (v.alloc_id == 0ULL) {
            continue;
        }
        auto & rm = root_meta[{v.mem_pool_id, v.alloc_id}];
        if (classify_alloc_view_bucket(v) == target_bucket) {
            rm.has_match = true;
        } else {
            rm.has_non_match = true;
        }
        if (!v.reflected_in_baseline) {
            rm.any_incremental = true;
        }
    }

    std::vector<AllocViewTag> dedicated;
    std::vector<AllocViewTag> shared;
    for (const auto & v : views) {
        if (classify_alloc_view_bucket(v) != target_bucket) {
            continue;
        }
        if (v.alloc_id == 0ULL) {
            if (!v.reflected_in_baseline) {
                dedicated.push_back(v);
            }
            continue;
        }
        const auto it = root_meta.find({v.mem_pool_id, v.alloc_id});
        if (it == root_meta.end() || !it->second.any_incremental) {
            continue;
        }
        if (it->second.has_non_match) {
            AllocViewTag sv = v;
            sv.alloc_real_size_bytes = 0ULL;
            sv.reflected_in_baseline = false;
            shared.push_back(std::move(sv));
        } else {
            AllocViewTag dv = v;
            dv.reflected_in_baseline = false;
            dedicated.push_back(std::move(dv));
        }
    }

    std::map<std::uint32_t, std::uint64_t> out;
    if (!dedicated.empty()) {
        const auto dsum = account_alloc_views_by_pool(dedicated);
        for (const auto & pb : dsum.per_pool) {
            out[pb.mem_pool_id] = sat_add_u64(out[pb.mem_pool_id], pb.incremental_new_bytes);
        }
    }
    if (!shared.empty()) {
        const auto ssum = account_alloc_views_by_pool(shared);
        for (const auto & pb : ssum.per_pool) {
            out[pb.mem_pool_id] = sat_add_u64(out[pb.mem_pool_id], pb.covered_view_union_bytes);
        }
    }
    return out;
}

const char * value_source_name(ValueSource source) noexcept {
    switch (source) {
        case ValueSource::Default:           return "default";
        case ValueSource::AutoOptLayer:      return "auto_opt";
        case ValueSource::MetaPresetLayer:   return "meta_pass";
        case ValueSource::RuleLoad:          return "rule_load";
        case ValueSource::Env:               return "env";
        case ValueSource::ConfigDir:         return "config_dir";
        case ValueSource::ConfigFile:        return "config_file";
        case ValueSource::Cli:               return "cli";
        case ValueSource::HotSwitchOperator: return "hot_switch_operator";
    }
    return "unknown";
}

const char * entry_mode_name(EntryMode mode) noexcept {
    switch (mode) {
        case EntryMode::Auto:   return "auto";
        case EntryMode::Manual: return "manual";
    }
    return "auto";
}

const char * plan_base_intent_name(PlanBaseIntent intent) noexcept {
    switch (intent) {
        case PlanBaseIntent::NoBaseDefault:      return "no_base_default";
        case PlanBaseIntent::ExplicitAuto:       return "explicit_auto";
        case PlanBaseIntent::LegacyNone:         return "legacy_none";
        case PlanBaseIntent::ExplicitMetaPreset: return "explicit_meta_preset";
        case PlanBaseIntent::ManualEntry:        return "manual_entry";
        case PlanBaseIntent::CustomEntryPass:    return "custom_entry_pass";
    }
    return "no_base_default";
}

const char * failure_scope_name(FailureScope scope) noexcept {
    switch (scope) {
        case FailureScope::None:                   return "none";
        case FailureScope::DraftIdentity:          return "draft_identity";
        case FailureScope::SingleCsLayout:         return "single_cs_layout";
        case FailureScope::KvPath:                 return "kv_path";
        case FailureScope::SpecificCombo:          return "specific_combo";
        case FailureScope::DeviceOp:               return "device_op";
        case FailureScope::SharedPoolCapacity:     return "shared_pool_capacity";
        case FailureScope::UnrecoverableLoadError: return "unrecoverable_load_error";
    }
    return "none";
}

const char * value_intent_state_name(ValueIntentState state) noexcept {
    switch (state) {
        case ValueIntentState::Unset:         return "unset";
        case ValueIntentState::ExplicitAuto:  return "explicit_auto";
        case ValueIntentState::ExplicitValue: return "explicit_value";
    }
    return "unknown";
}

const char * precision_tier_name(PrecisionTier tier) noexcept {
    switch (tier) {
        case PrecisionTier::Exact:      return "exact";
        case PrecisionTier::Balanced:   return "balanced";
        case PrecisionTier::Throughput: return "throughput";
    }
    return "unknown";
}

const char * plan_failure_kind_name(PlanFailureKind kind) noexcept {
    switch (kind) {
        case PlanFailureKind::None:                   return "none";
        case PlanFailureKind::CapacityInsufficient:   return "capacity_insufficient";
        case PlanFailureKind::CandidateIncompatible:  return "candidate_incompatible";
        case PlanFailureKind::UnrecoverableLoadError: return "unrecoverable_load_error";
    }
    return "unknown";
}

std::string format_conflict_diagnostic(const ConflictDiagnostic & diag) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "[ppr-plan] "
        << (diag.severity == ConflictDiagnostic::Severity::HardConflict ? "ERROR " : "WARN ")
        << "code=" << diag.code << " rule_id=" << diag.rule_id << ":\n"
        << "  lhs: " << diag.lhs << "\n"
        << "  rhs: " << diag.rhs << "\n"
        << "  reason: " << diag.reason;
    if (!diag.remediation.empty()) {
        oss << "\n  remediation: " << diag.remediation;
    }
    return oss.str();
}

const FieldProvenance * find_field_provenance(const std::vector<FieldProvenance> & provs,
                                              std::string_view qualified_key) noexcept {
    for (const auto & p : provs) {
        if (p.qualified_key == qualified_key) {
            return &p;
        }
    }
    return nullptr;
}

bool is_pass_active(const CandidatePlan & candidate, PassId id) noexcept {
    return contains_pass(candidate.active_passes, id);
}

std::string canonicalize_spec_type_token(std::string_view raw) {
    const std::string trimmed = trim_ascii_local(raw);
    if (trimmed.empty()) {
        return {};
    }
    if (trimmed == "none" || trimmed == "off") {
        return trimmed;
    }
    if (trimmed == "chained_mtp" || trimmed == "chained(ngram+draft-mtp)" ||
        trimmed == "chained(ngram-mod+draft-mtp)") {
        return "chained(ngram+draft-mtp)";
    }

    // Expand chained(A+B+...) or comma-separated token lists into ordered atomic kinds.
    std::vector<std::string> parts;
    auto push_atom = [&](std::string tok) {
        tok = trim_ascii_local(tok);
        if (tok.empty() || tok == "none" || tok == "off") {
            return;
        }
        if (tok == "ngram") {
            tok = "ngram-mod";
        }
        if (std::find(parts.begin(), parts.end(), tok) == parts.end()) {
            parts.push_back(std::move(tok));
        }
    };

    if (trimmed.size() > 9u && trimmed.rfind("chained(", 0u) == 0u && trimmed.back() == ')') {
        const std::string inner = trimmed.substr(8u, trimmed.size() - 9u);
        std::size_t pos = 0u;
        while (pos < inner.size()) {
            std::size_t sep = inner.find_first_of("+,", pos);
            if (sep == std::string::npos) {
                push_atom(inner.substr(pos));
                break;
            }
            push_atom(inner.substr(pos, sep - pos));
            pos = sep + 1u;
        }
    } else {
        std::size_t pos = 0u;
        while (pos < trimmed.size()) {
            const std::size_t comma = trimmed.find(',', pos);
            const std::string sub = (comma == std::string::npos)
                ? trimmed.substr(pos)
                : trimmed.substr(pos, comma - pos);
            const std::string tsub = trim_ascii_local(sub);
            if (tsub == "chained_mtp" || tsub == "chained(ngram+draft-mtp)" ||
                tsub == "chained(ngram-mod+draft-mtp)") {
                push_atom("ngram-mod");
                push_atom("draft-mtp");
            } else {
                push_atom(tsub);
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1u;
        }
    }

    if (parts.empty()) {
        return trimmed;
    }
    if (parts.size() == 2u) {
        const bool has_ng = (parts[0] == "ngram-mod" || parts[1] == "ngram-mod");
        const bool has_mtp = (parts[0] == "draft-mtp" || parts[1] == "draft-mtp");
        if (has_ng && has_mtp) {
            return "chained(ngram+draft-mtp)";
        }
    }
    std::string out;
    for (std::size_t i = 0u; i < parts.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        out += parts[i];
    }
    return out;
}

std::string make_canonical_draft_identity_key(DraftSourceKind source_kind,
                                              std::string_view spec_strategy,
                                              std::string_view spec_kind,
                                              std::string_view model_path,
                                              std::int32_t target_device_idx) {
    const std::string norm_kind = canonicalize_spec_type_token(spec_kind);
    const std::string norm_strat = spec_strategy.empty()
        ? (source_kind == DraftSourceKind::None ? std::string("none") : std::string("external"))
        : std::string(spec_strategy);
    const std::int32_t eff_dev =
        (source_kind == DraftSourceKind::None || source_kind == DraftSourceKind::ZeroCostNgram)
            ? -1
            : target_device_idx;
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "src=" << draft_source_kind_key_token(source_kind)
        << "|strat=" << norm_strat
        << "|kind=" << (norm_kind.empty() ? std::string("none") : norm_kind)
        << "|path=" << model_path
        << "|dev=" << eff_dev;
    return oss.str();
}

std::string make_attempt_free_execution_key(const CandidatePlan & cand) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "kv=" << (cand.planned_kv_path.empty() ? std::string("dense_l0") : cand.planned_kv_path);
    if (cand.planned_kv_streaming_enabled) {
        oss << "(cs=" << cand.planned_streaming_cs_tokens
            << ",gran=" << (cand.planned_streaming_granularity.empty()
                                ? std::string("auto")
                                : cand.planned_streaming_granularity)
            << ")";
    } else if (cand.planned_kv_path == "tiered_m3") {
        oss << "(cold=" << kv_b3_cold_dtype_name(cand.planned_kv_b3_cold_dtype)
            << ",sparse=" << (cand.planned_kv_b2_sparse ? 1u : 0u)
            << ")";
    }
    oss << "|nseq=" << cand.planned_n_seq_eff
        << "|fa=" << (cand.planned_flash_attn_active ? 1u : 0u)
        << "|prec=" << (cand.planned_kv_weight_precision.empty()
                            ? std::string(precision_tier_name(cand.precision_tier))
                            : cand.planned_kv_weight_precision)
        << "|paging=" << (cand.planned_paging_mode.empty()
                              ? (cand.paged_layers > 0u ? std::string("paged_moe") : std::string("resident"))
                              : cand.planned_paging_mode)
        << "(" << cand.paged_layers << ")"
        << "|cold_cpu=" << (cand.planned_cold_cpu_mode.empty() ? std::string("off") : cand.planned_cold_cpu_mode)
        << "|ah2d=" << (cand.planned_async_h2d_mode.empty() ? std::string("auto") : cand.planned_async_h2d_mode)
        << "|db=" << (cand.planned_async_dual_branch_mode.empty() ? std::string("off") : cand.planned_async_dual_branch_mode)
        << "|hs=" << (cand.planned_hs_quota_bucket.empty() ? std::string("hs_0") : cand.planned_hs_quota_bucket)
        << "|hsw=" << (cand.planned_hs_warmer_mode.empty() ? std::string("auto") : cand.planned_hs_warmer_mode)
        << "|spec=" << (cand.chosen_spec_kind.empty() ? std::string("none") : cand.chosen_spec_kind)
        << "|strat=" << (cand.planned_spec_strategy.empty() ? std::string("none") : cand.planned_spec_strategy)
        << "|draft_src=" << static_cast<unsigned>(cand.chosen_draft_source);
    if (!cand.chosen_draft_model_path.empty()) {
        oss << "|draft_path=" << cand.chosen_draft_model_path;
    }
    if (cand.chosen_draft_device_idx >= 0) {
        oss << "|draft_dev=" << cand.chosen_draft_device_idx;
    }
    if (!cand.planned_device_placement_hash.empty()) {
        oss << "|dev=" << cand.planned_device_placement_hash;
    }
    if (cand.planned_paged_floor_pct > 0u || cand.planned_resident_layers > 0u || cand.paged_layers > 0u) {
        const std::uint32_t floor_bucket = (cand.planned_paged_floor_pct == 0u)
            ? 0u
            : (((cand.planned_paged_floor_pct + 2u) / 5u) * 5u);
        oss << "|pfloor=" << floor_bucket;
        if (!cand.per_device_slices.empty()) {
            std::vector<const PerDevicePlanSlice *> ordered_slices;
            ordered_slices.reserve(cand.per_device_slices.size());
            for (const auto & s : cand.per_device_slices) {
                ordered_slices.push_back(&s);
            }
            std::sort(ordered_slices.begin(), ordered_slices.end(),
                      [](const PerDevicePlanSlice * a, const PerDevicePlanSlice * b) {
                          if (a->stable_device_id != b->stable_device_id) {
                              return a->stable_device_id < b->stable_device_id;
                          }
                          return a->device_idx < b->device_idx;
                      });
            oss << "|devlocks=";
            for (std::size_t i = 0u; i < ordered_slices.size(); ++i) {
                if (i > 0u) oss << ",";
                const auto * s = ordered_slices[i];
                if (!s->stable_device_id.empty()) {
                    oss << s->stable_device_id;
                } else {
                    oss << "d" << s->device_idx;
                }
                oss << ":r" << s->planned_resident_layers
                    << "p" << s->planned_paged_layers;
            }
        }
    }
    if (cand.declared_instance_dispatch.kernel_tuning_flags_enforced ||
        cand.declared_instance_dispatch.kernel_tuning_flags != kKernelTuneDefaultZero) {
        oss << "|ktune=" << cand.declared_instance_dispatch.kernel_tuning_flags;
    }
    {
        std::vector<std::pair<std::uint32_t, UmaHeadroomTier>> non_default_htiers;
        for (const auto & pb : cand.pool_budgets) {
            if (pb.platform != UmaBudgetPlatform::DiscreteGpu &&
                pb.headroom_tier_effective != UmaHeadroomTier::Medium) {
                non_default_htiers.emplace_back(pb.mem_pool_id, pb.headroom_tier_effective);
            }
        }
        if (!non_default_htiers.empty()) {
            std::sort(non_default_htiers.begin(), non_default_htiers.end(),
                      [](const auto & a, const auto & b) { return a.first < b.first; });
            oss << "|htier=";
            for (std::size_t i = 0u; i < non_default_htiers.size(); ++i) {
                if (i > 0u) oss << ",";
                oss << "p" << non_default_htiers[i].first << ":"
                    << uma_headroom_tier_name(non_default_htiers[i].second);
            }
        }
    }
    return oss.str();
}

std::string make_scoped_device_op_key(std::string_view op_name,
                                      std::int32_t device_idx,
                                      std::string_view stable_device_id) {
    if (!stable_device_id.empty()) {
        return "sid=" + std::string(stable_device_id) + "|op=" + std::string(op_name);
    }
    if (device_idx >= 0) {
        return "dev=" + std::to_string(device_idx) + "|op=" + std::string(op_name);
    }
    return "op=" + std::string(op_name);
}

PostLoadLedger make_post_load_ledger_for_candidate(const CandidatePlan & candidate) {
    PostLoadLedger ledger{};
    ledger.session_id = candidate.session_id;
    ledger.attempt_id = candidate.attempt_id;
    ledger.candidate_id = candidate.candidate_id;
    return ledger;
}

void apply_candidate_plan_to_runtime_config(const CandidatePlan & candidate,
                                            ResolvedRuntimeConfig & rt_cfg) {
    if (candidate.planned_kv_streaming_enabled || candidate.planned_kv_path == "streaming_qsa") {
        rt_cfg.kv_streaming = true;
        rt_cfg.sources.kv_streaming = ConfigSource::cli;
        rt_cfg.kv_offload_mode = KvOffloadMode::off;
        rt_cfg.sources.kv_offload_mode = ConfigSource::cli;
        if (candidate.planned_streaming_cs_tokens > 0u) {
            rt_cfg.kv_streaming_cs_tokens = candidate.planned_streaming_cs_tokens;
            rt_cfg.sources.kv_streaming_cs_tokens = ConfigSource::cli;
            // Freeze exact planned CS token count so runtime alignment does not diverge on ratio.
            rt_cfg.kv_streaming_cs_ratio = 0.0;
            rt_cfg.sources.kv_streaming_cs_ratio = ConfigSource::default_value;
        } else if (candidate.planned_streaming_cs_ratio > 0.0) {
            rt_cfg.kv_streaming_cs_ratio = candidate.planned_streaming_cs_ratio;
            rt_cfg.sources.kv_streaming_cs_ratio = ConfigSource::cli;
        }
        if (!candidate.planned_streaming_granularity.empty() &&
            candidate.planned_streaming_granularity != "auto") {
            bool ok = false;
            const auto gran = parse_kv_streaming_granularity(
                candidate.planned_streaming_granularity.c_str(), &ok);
            if (ok) {
                rt_cfg.kv_streaming_granularity = gran;
                rt_cfg.sources.kv_streaming_granularity = ConfigSource::cli;
            }
        }
    } else if (!candidate.planned_kv_path.empty()) {
        rt_cfg.kv_streaming = false;
        rt_cfg.sources.kv_streaming = ConfigSource::cli;
        if (candidate.planned_kv_path == "tiered_m3") {
            rt_cfg.kv_offload_mode = KvOffloadMode::b2_paged;
            rt_cfg.sources.kv_offload_mode = ConfigSource::cli;
            rt_cfg.kv_b2_sparse = candidate.planned_kv_b2_sparse;
            rt_cfg.sources.kv_b2_sparse = ConfigSource::cli;
            if (candidate.planned_kv_b3_cold_dtype != KvB3ColdDtype::off) {
                rt_cfg.kv_b3_cold_dtype = candidate.planned_kv_b3_cold_dtype;
                rt_cfg.sources.kv_b3_cold_dtype = ConfigSource::cli;
            }
        } else if (candidate.planned_kv_path == "b1_hybrid") {
            rt_cfg.kv_offload_mode = KvOffloadMode::b1_hybrid;
            rt_cfg.sources.kv_offload_mode = ConfigSource::cli;
        } else if (candidate.planned_kv_path == "dense_l0") {
            // Freeze non-auto dense L0 mode so engine init never runs secondary auto_select drift.
            const KvOffloadMode resolved_l0_mode =
                (!candidate.planned_streaming_fits_in_cs_bypass &&
                 candidate.planned_kv_offload_mode == KvOffloadMode::off)
                    ? KvOffloadMode::off
                    : KvOffloadMode::tier_a;
            rt_cfg.kv_offload_mode = resolved_l0_mode;
            rt_cfg.sources.kv_offload_mode = ConfigSource::cli;
            rt_cfg.kv_b2_sparse = false;
            rt_cfg.kv_b3_cold_dtype = KvB3ColdDtype::off;
        }
    }
    if (!candidate.planned_spec_strategy.empty()) {
        rt_cfg.spec_strategy = candidate.planned_spec_strategy;
    }
    if (candidate.planned_cold_cpu_mode == "off" &&
        rt_cfg.hetero_cold_cpu == HeteroColdCpuMode::auto_select) {
        rt_cfg.hetero_cold_cpu = HeteroColdCpuMode::off;
        rt_cfg.sources.hetero_cold_cpu = ConfigSource::cli;
    }
    if (candidate.planned_async_h2d_mode == "off" &&
        rt_cfg.async_h2d == AsyncOverlapMode::auto_select) {
        rt_cfg.async_h2d = AsyncOverlapMode::off;
        rt_cfg.sources.async_h2d = ConfigSource::cli;
    }
    if (!candidate.planned_async_dual_branch_mode.empty() &&
        (rt_cfg.scattered.async_dual_branch.is_unset() ||
         rt_cfg.scattered.async_dual_branch.is_auto())) {
        if (candidate.planned_async_dual_branch_mode == "off") {
            rt_cfg.scattered.async_dual_branch.set_value(AsyncOverlapMode::off);
        } else if (candidate.planned_async_dual_branch_mode == "on") {
            rt_cfg.scattered.async_dual_branch.set_value(AsyncOverlapMode::on);
        }
    }

    if (candidate.planned_paged_floor_explicit &&
        candidate.planned_paged_floor_pct >= 20u &&
        candidate.planned_paged_floor_pct <= 95u) {
        rt_cfg.hetero_paged_floor_pct = candidate.planned_paged_floor_pct;
        rt_cfg.sources.hetero_paged_floor_pct = ConfigSource::cli;
        rt_cfg.reasons["hetero-paged-floor-pct"] = "explicit_paged_floor_pct";
    }

    // Unidirectional projection of resolved expert cache policy onto ResolvedRuntimeConfig so
    // exclusions (-moe.vram_policy), auto delegation, explicit values, and manual base LRU stay
    // synchronized across candidate plan, construction config, and device execution.
    if (!candidate.planned_vram_policy.empty()) {
        if (candidate.planned_vram_policy == "freq" || candidate.planned_vram_policy == "2q") {
            rt_cfg.hetero_vram_policy = HeteroVramPolicy::freq_2q;
        } else if (candidate.planned_vram_policy == "auto") {
            rt_cfg.hetero_vram_policy = HeteroVramPolicy::auto_select;
        } else {
            rt_cfg.hetero_vram_policy = HeteroVramPolicy::lru;
        }
        if (candidate.planned_vram_policy_origin == "explicit_user" ||
            candidate.planned_vram_policy_origin == "explicit_user_auto_delegation" ||
            candidate.planned_vram_policy_origin == "excluded_fallback_base_lru" ||
            candidate.planned_vram_policy_origin == "manual_base_paged_pool_lru") {
            rt_cfg.sources.hetero_vram_policy = ConfigSource::cli;
        } else if (candidate.planned_vram_policy_origin == "meta_preset" ||
                   candidate.planned_vram_policy_origin == "auto_opt_delegation") {
            rt_cfg.sources.hetero_vram_policy = ConfigSource::auto_preset;
        }
        rt_cfg.reasons["hetero-vram-policy"] = candidate.planned_vram_policy_origin;
        if (candidate.planned_vram_policy_origin == "excluded_fallback_base_lru" ||
            candidate.planned_vram_policy_origin == "manual_base_paged_pool_lru") {
            rt_cfg.l1l2_antipingpong = false;
            rt_cfg.sources.l1l2_antipingpong = ConfigSource::cli;
            rt_cfg.reasons["l1l2-antipingpong"] = candidate.planned_vram_policy_origin;
        } else if (candidate.planned_vram_policy_l1l2_antipingpong) {
            rt_cfg.l1l2_antipingpong = true;
        }
    }

    // Project single-source policy-authorized per-device desktop guard state & unified physical-pool
    // balance (mem_pool_id, D, committed, remaining, sample_epoch, per-GPU explicit max_pct) into
    // ResolvedRuntimeConfig so live engine / HeteroExperts paths NEVER bypass policy locks or double-deduct.
    rt_cfg.authorized_device_guards.clear();
    rt_cfg.has_authorized_desktop_policy = false;
    bool any_device_gui_active = false;
    bool has_uma_effective_tier = false;
    UmaHeadroomTier uma_effective_tier = UmaHeadroomTier::Medium;
    for (const auto & pb : candidate.pool_budgets) {
        const bool is_uma_pool = (pb.platform != UmaBudgetPlatform::DiscreteGpu);
        if (is_uma_pool) {
            if (!has_uma_effective_tier ||
                (pb.headroom_tier_effective == UmaHeadroomTier::High) ||
                (pb.headroom_tier_effective == UmaHeadroomTier::Medium &&
                 uma_effective_tier == UmaHeadroomTier::Low)) {
                uma_effective_tier = pb.headroom_tier_effective;
                has_uma_effective_tier = true;
            }
        }
        for (const auto & dr : pb.per_device) {
            if (dr.device_idx < 0 && dr.stable_device_id == "host:ram") {
                continue;
            }
            ResolvedRuntimeConfig::AuthorizedDeviceGuard ag{};
            ag.stable_device_id = dr.stable_device_id;
            ag.device_idx = dr.device_idx;
            ag.mem_pool_id = pb.mem_pool_id;
            ag.gui_delta_active = dr.gui_delta_active;
            ag.guard_forced_on = dr.guard_forced_on;
            ag.gui_delta_bytes = dr.gui_delta_bytes;
            ag.authorized_pool_cap_d_bytes = pb.pool_cap_d_bytes;
            ag.authorized_device_cap_d_bytes = dr.authorized_d_bytes;
            ag.pool_committed_bytes = pb.committed_bytes;
            ag.pool_remaining_bytes = pb.remaining_bytes;
            ag.uma_reserved_floor_bytes = (pb.host_reserved_floor_bytes > 0ULL)
                ? pb.host_reserved_floor_bytes
                : sat_sub_u64(pb.base_avail_bytes, pb.pool_cap_d_bytes);
            ag.cgroup_reserved_floor_bytes = pb.cgroup_reserved_floor_bytes;
            ag.sample_epoch = pb.sample_epoch;
            ag.explicit_max_pct = dr.effective_explicit_max_pct;
            ag.has_authorized_pool_cap_d = pb.capacity_known;
            ag.is_unified_memory = is_uma_pool;
            ag.model_weights_already_in_baseline = candidate.model_weights_already_in_baseline;
            if (ag.gui_delta_active) {
                any_device_gui_active = true;
            }
            rt_cfg.authorized_device_guards.push_back(std::move(ag));
        }
    }
    if (!rt_cfg.authorized_device_guards.empty()) {
        rt_cfg.has_authorized_desktop_policy = true;
        if (any_device_gui_active && rt_cfg.desktop_vram_guard == DesktopVramGuardMode::off) {
            rt_cfg.desktop_vram_guard = DesktopVramGuardMode::auto_detect;
            rt_cfg.sources.desktop_vram_guard = ConfigSource::cli;
        }
        if (rt_cfg.desktop_vram_max_pct > kHardPoolPctCeiling) {
            rt_cfg.desktop_vram_max_pct = kHardPoolPctCeiling;
        }
    }
    if (has_uma_effective_tier) {
        rt_cfg.desktop_vram_headroom_tier = uma_headroom_tier_name(uma_effective_tier);
    }

    // Project per-instance frozen backend kernel tuning flags onto ResolvedRuntimeConfig.
    rt_cfg.kernel_tuning_flags = candidate.declared_instance_dispatch.kernel_tuning_flags;
    rt_cfg.kernel_tuning_flags_set = candidate.declared_instance_dispatch.kernel_tuning_flags_enforced;
}

std::vector<PoolBudgetResult> resolve_all_pool_budgets(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    const PoolReservationLedger * reservation_ledger,
    std::vector<ConflictDiagnostic> & out_diags) {
    std::vector<PoolBudgetResult> results;
    if (facts.topology.devices.empty() && !host_avail_is_known(facts.host)) {
        return results;
    }

    auto parse_guard_lit = [](std::string_view lit) noexcept -> DesktopVramGuardMode {
        if (lit == "on") return DesktopVramGuardMode::always_on;
        if (lit == "off") return DesktopVramGuardMode::off;
        return DesktopVramGuardMode::auto_detect;
    };

    // 1. Resolve global [pass.guard.desktop_vram] user request & sequences.
    DeviceGuardUserRequest global_req{};
    std::uint64_t global_guard_seq = 0u;
    if (const auto sit = request.desktop_vram_global_seqs.find("guard");
        sit != request.desktop_vram_global_seqs.end()) {
        global_guard_seq = sit->second;
    }
    std::uint64_t global_htier_seq = 0u;
    if (const auto sit = request.desktop_vram_global_seqs.find("headroom_tier");
        sit != request.desktop_vram_global_seqs.end()) {
        global_htier_seq = sit->second;
    }
    if (const auto it = request.field_intents.find("pass.guard.desktop_vram.guard");
        it != request.field_intents.end() && it->second.intent_state != ValueIntentState::Unset) {
        global_req.guard_mode = parse_guard_lit(it->second.resolved_literal);
        global_req.guard_explicit = (it->second.intent_state == ValueIntentState::ExplicitValue);
        global_req.guard_from_legacy_entrypoint = request.desktop_guard_off_via_legacy_entrypoint;
    } else if (request.desktop_guard_off_via_minus_pass ||
               contains_pass(request.explicit_disable_passes, PassId::GuardDesktopVram)) {
        global_req.guard_mode = DesktopVramGuardMode::off;
        global_req.guard_explicit = true;
        global_req.guard_from_legacy_entrypoint = false;
    } else if (contains_pass(request.explicit_enable_passes, PassId::GuardDesktopVram)) {
        global_req.guard_mode = DesktopVramGuardMode::always_on;
        global_req.guard_explicit = true;
        global_req.guard_from_legacy_entrypoint = false;
    }
    if (const auto it = request.field_intents.find("pass.guard.desktop_vram.headroom_tier");
        it != request.field_intents.end() && it->second.intent_state != ValueIntentState::Unset) {
        UmaHeadroomTier parsed_tier = UmaHeadroomTier::Auto;
        if (parse_uma_headroom_tier(it->second.resolved_literal, parsed_tier)) {
            global_req.headroom_tier_req = parsed_tier;
            global_req.headroom_tier_explicit = (it->second.intent_state == ValueIntentState::ExplicitValue);
        }
    }
    if (const auto it = request.field_intents.find("pass.guard.desktop_vram.max_pct");
        it != request.field_intents.end() && it->second.intent_state == ValueIntentState::ExplicitValue) {
        double v = 0.0;
        if (parse_f64_classic_local(it->second.resolved_literal, v) && v >= 50.0) {
            global_req.max_pct_req = v;
        }
    }
    if (const auto it = request.field_intents.find("pass.guard.desktop_vram.uma_reserve");
        it != request.field_intents.end() && it->second.intent_state == ValueIntentState::ExplicitValue &&
        !it->second.resolved_literal.empty()) {
        std::uint64_t b = 0ULL;
        std::string err;
        if (parse_byte_size_strict(it->second.resolved_literal, b, err)) {
            global_req.uma_reserve_req_bytes = b;
        }
    }
    if (const auto it = request.field_intents.find("pass.guard.desktop_vram.driver_reserve");
        it != request.field_intents.end() && it->second.intent_state == ValueIntentState::ExplicitValue &&
        !it->second.resolved_literal.empty()) {
        std::uint64_t b = 0ULL;
        std::string err;
        if (parse_byte_size_strict(it->second.resolved_literal, b, err) && b > 0ULL) {
            global_req.driver_reserve_req_bytes = b;
        }
    }

    // 2. Detect duplicate canonical stable_device_ids across topology devices and unmatched overrides.
    std::set<std::string> present_canon_ids;
    std::set<std::string> duplicate_canon_ids;
    for (const auto & d : facts.topology.devices) {
        const std::string cid = canonicalize_stable_device_id(d.stable_device_id);
        if (!cid.empty()) {
            if (!present_canon_ids.insert(cid).second) {
                duplicate_canon_ids.insert(cid);
            }
        }
    }
    for (const auto & dup_id : duplicate_canon_ids) {
        push_advisory(out_diags, "advisory_warn", "duplicate_stable_device_id",
                      "stable_device_id=" + dup_id, "topology.devices",
                      "multiple logical devices reported the same canonical stable_device_id",
                      "verify platform device bus/LUID enumeration stability");
    }
    for (const auto & dkv : request.desktop_vram_device_intents) {
        if (present_canon_ids.count(dkv.first) == 0u) {
            push_advisory(out_diags, "advisory_warn", "unmatched_desktop_vram_device_override",
                          "device=\"" + dkv.first + "\"", "topology.devices",
                          "per-device [pass.guard.desktop_vram.device] override did not match any active device",
                          "check stable device IDs in --ppr-dump-plan-json");
        }
    }
    {
        std::set<std::string> pol_dev_ids;
        for (const auto & kv : request.desktop_policy_locks.per_device_allow_headless_override) {
            pol_dev_ids.insert(kv.first);
        }
        for (const auto & kv : request.desktop_policy_locks.per_device_allow_uma_relax) {
            pol_dev_ids.insert(kv.first);
        }
        for (const auto & pid_str : pol_dev_ids) {
            if (present_canon_ids.count(pid_str) == 0u) {
                push_advisory(out_diags, "advisory_warn", "unmatched_desktop_vram_policy_device",
                              "device=\"" + pid_str + "\"", "topology.devices",
                              "per-device policy lock entry did not match any active device",
                              "check stable device IDs in system policy");
            }
        }
    }

    // 3. Build DeviceBudgetInput per device, grouped by physical mem_pool_id.
    std::map<std::uint32_t, std::vector<DeviceBudgetInput>> inputs_by_pool;
    for (const auto & d : facts.topology.devices) {
        const std::string cid = canonicalize_stable_device_id(d.stable_device_id);
        DeviceBudgetInput in{};
        in.device_idx = d.device_idx;
        in.mem_pool_id = d.mem_pool_id;
        in.stable_device_id = !cid.empty() ? cid : ("idx:" + std::to_string(d.device_idx));
        in.sample_epoch = d.sample_epoch;
        in.platform = classify_device_uma_budget_platform(d, &facts.host);
        in.display_state = effective_device_display_state(d);
        in.lmkd_pressure_reserve_bytes =
            std::max<std::uint64_t>(d.lmkd_pressure_reserve_bytes, facts.host.android_lmkd_pressure_reserve_bytes);
        if (d.os_api_avail_cap_bytes.has_value()) {
            in.os_api_avail_cap_bytes = *d.os_api_avail_cap_bytes;
        }
        if (d.is_unified_memory) {
            // UMA pools MUST compute capacity tier and T / U / base_avail from physical host memory
            // whenever host RAM availability is known, intersecting GPU-reported vram_free_bytes
            // (Metal working set, AMDGPU GTT) and cgroup v2 avail as independent caps and paired
            // container-scoped floor bounds.
            const bool phys_host_known = facts.host.host_ram_physical_avail_known;
            const bool eff_host_known = facts.host.host_ram_avail_known || facts.host.host_ram_avail_bytes > 0ULL;
            const bool host_base_known = phys_host_known || eff_host_known;
            const std::uint64_t host_base_avail = phys_host_known
                ? facts.host.host_ram_physical_avail_bytes
                : facts.host.host_ram_avail_bytes;
            const bool dev_avail_known = (d.vram_free_bytes > 0ULL) || d.vram_free_known;
            const bool dev_free_unreadable =
                !d.vram_free_known && d.vram_free_bytes == 0ULL && d.vram_total_bytes > 0ULL &&
                !d.os_api_avail_cap_bytes.has_value();

            in.total_bytes = (facts.host.host_ram_total_bytes > 0ULL)
                ? facts.host.host_ram_total_bytes
                : d.vram_total_bytes;
            if (facts.host.cgroup_v2_limit_active && facts.host.cgroup_v2_mem_limit_bytes > 0ULL) {
                in.tier_capacity_bytes = (in.total_bytes > 0ULL)
                    ? std::min(in.total_bytes, facts.host.cgroup_v2_mem_limit_bytes)
                    : facts.host.cgroup_v2_mem_limit_bytes;
            }
            if (dev_free_unreadable) {
                // GPU backend reported non-zero pool capacity with 0/unknown free bytes: fail closed
                // rather than bypassing GPU/GTT/Metal limits via host RAM alone.
                in.base_avail_bytes = 0ULL;
                in.base_avail_known = false;
            } else if (host_base_known) {
                in.base_avail_bytes = host_base_avail;
                in.base_avail_known = true;
                if (dev_avail_known) {
                    in.os_api_avail_cap_bytes = in.os_api_avail_cap_bytes.has_value()
                        ? std::min(*in.os_api_avail_cap_bytes, d.vram_free_bytes)
                        : d.vram_free_bytes;
                }
            } else {
                in.base_avail_bytes = d.vram_free_bytes;
                in.base_avail_known = dev_avail_known;
            }
            if (facts.host.cgroup_v2_missing_current) {
                in.os_api_avail_cap_bytes = 0ULL;
                in.cgroup_avail_bytes = 0ULL;
            } else if (facts.host.cgroup_v2_avail_known) {
                in.os_api_avail_cap_bytes = in.os_api_avail_cap_bytes.has_value()
                    ? std::min(*in.os_api_avail_cap_bytes, facts.host.cgroup_v2_avail_bytes)
                    : facts.host.cgroup_v2_avail_bytes;
                in.cgroup_avail_bytes = facts.host.cgroup_v2_avail_bytes;
            } else if (facts.host.cgroup_v2_mem_limit_bytes > 0ULL) {
                const std::uint64_t cg_lim_cap =
                    sat_sub_u64(facts.host.cgroup_v2_mem_limit_bytes, facts.host.cgroup_v2_mem_current_bytes);
                in.os_api_avail_cap_bytes = in.os_api_avail_cap_bytes.has_value()
                    ? std::min(*in.os_api_avail_cap_bytes, cg_lim_cap)
                    : cg_lim_cap;
                in.cgroup_avail_bytes = cg_lim_cap;
            }
            if (!facts.host.cgroup_v2_levels.empty()) {
                in.cgroup_v2_levels = facts.host.cgroup_v2_levels;
            }
        } else {
            in.total_bytes = d.vram_total_bytes;
            in.base_avail_bytes = d.vram_free_bytes;
            in.base_avail_known = (d.vram_free_bytes > 0ULL) || d.vram_free_known;
        }
        in.dgpu_driver_floor_bytes = facts.driver_misc_reserve_bytes;
        if (facts.safety_headroom_bytes > 0ULL) {
            in.dgpu_gui_delta_bytes = facts.safety_headroom_bytes;
        } else if (d.display_state_probed || in.display_state != DisplayProbeState::ConfirmedHeadless) {
            in.dgpu_gui_delta_bytes = kDefaultVramSafetyHeadroomBytes;
        } else {
            in.dgpu_gui_delta_bytes = 0ULL;
        }
        in.device_vram_cap_bytes = d.device_vram_cap_bytes;

        // Apply global user request, then per-device TOML overrides with cross-layer global hard-lock rule.
        DeviceGuardUserRequest dev_req = global_req;
        if (!cid.empty()) {
            if (const auto dit = request.desktop_vram_device_intents.find(cid);
                dit != request.desktop_vram_device_intents.end()) {
                const auto seq_it = request.desktop_vram_device_seqs.find(cid);
                auto lookup_dev_seq = [&](const std::string & k) noexcept -> std::uint64_t {
                    if (seq_it == request.desktop_vram_device_seqs.end()) return 0u;
                    const auto kit = seq_it->second.find(k);
                    return (kit != seq_it->second.end()) ? kit->second : 0u;
                };
                if (const auto git = dit->second.find("guard");
                    git != dit->second.end() && git->second.intent_state != ValueIntentState::Unset) {
                    const DesktopVramGuardMode dev_g = parse_guard_lit(git->second.resolved_literal);
                    const std::uint64_t dev_g_seq = lookup_dev_seq("guard");
                    const bool higher_global_hard_lock =
                        (global_req.guard_explicit &&
                         global_req.guard_mode == DesktopVramGuardMode::always_on &&
                         global_guard_seq > dev_g_seq);
                    if (higher_global_hard_lock && dev_g != DesktopVramGuardMode::always_on) {
                        dev_req.global_hard_lock_overrode_device_relax = true;
                        push_advisory(out_diags, "advisory_warn",
                                      "per_device_guard_relax_overridden_by_higher_global_lock",
                                      "device=\"" + cid + "\" guard=\"" + git->second.resolved_literal + "\"",
                                      "higher_layer_global_guard=\"on\"",
                                      "higher-priority global guard=\"on\" hard lock overrode lower-layer per-device relax",
                                      "remove higher-priority global guard=\"on\" or apply per-device override at the higher layer");
                    } else {
                        dev_req.guard_mode = dev_g;
                        dev_req.guard_explicit = (git->second.intent_state == ValueIntentState::ExplicitValue);
                        dev_req.guard_from_legacy_entrypoint = false;
                    }
                }
                if (const auto htit = dit->second.find("headroom_tier");
                    htit != dit->second.end() && htit->second.intent_state != ValueIntentState::Unset) {
                    UmaHeadroomTier dev_tier = UmaHeadroomTier::Auto;
                    if (parse_uma_headroom_tier(htit->second.resolved_literal, dev_tier)) {
                        const std::uint64_t dev_ht_seq = lookup_dev_seq("headroom_tier");
                        const bool higher_global_ht_lock =
                            (global_req.headroom_tier_explicit &&
                             global_req.headroom_tier_req == UmaHeadroomTier::High &&
                             global_htier_seq > dev_ht_seq);
                        if (higher_global_ht_lock && dev_tier != UmaHeadroomTier::High) {
                            dev_req.global_headroom_tier_lock_overrode_device_relax = true;
                            push_advisory(out_diags, "advisory_warn",
                                          "per_device_headroom_tier_relax_overridden_by_higher_global_lock",
                                          "device=\"" + cid + "\" headroom_tier=\"" + htit->second.resolved_literal + "\"",
                                          "higher_layer_global_headroom_tier=\"high\"",
                                          "higher-priority global headroom_tier=\"high\" hard lock overrode lower-layer per-device relax",
                                          "remove higher-priority global headroom_tier=\"high\" or apply per-device override at the higher layer");
                        } else {
                            dev_req.headroom_tier_req = dev_tier;
                            dev_req.headroom_tier_explicit =
                                (htit->second.intent_state == ValueIntentState::ExplicitValue);
                        }
                    }
                }
                if (const auto pit = dit->second.find("max_pct");
                    pit != dit->second.end() && pit->second.intent_state == ValueIntentState::ExplicitValue) {
                    double v = 0.0;
                    if (parse_f64_classic_local(pit->second.resolved_literal, v) && v >= 50.0) {
                        dev_req.max_pct_req = v;
                    }
                }
                if (const auto uit = dit->second.find("uma_reserve");
                    uit != dit->second.end() && uit->second.intent_state == ValueIntentState::ExplicitValue &&
                    !uit->second.resolved_literal.empty()) {
                    std::uint64_t b = 0ULL;
                    std::string err;
                    if (parse_byte_size_strict(uit->second.resolved_literal, b, err)) {
                        dev_req.uma_reserve_req_bytes = b;
                    }
                }
                if (const auto rit = dit->second.find("driver_reserve");
                    rit != dit->second.end() && rit->second.intent_state == ValueIntentState::ExplicitValue &&
                    !rit->second.resolved_literal.empty()) {
                    std::uint64_t b = 0ULL;
                    std::string err;
                    if (parse_byte_size_strict(rit->second.resolved_literal, b, err) && b > 0ULL) {
                        dev_req.driver_reserve_req_bytes = b;
                    }
                }
            }
        }
        in.user_req = dev_req;
        in.allow_headless_override =
            request.desktop_policy_locks.effective_allow_headless_override(in.stable_device_id);
        in.allow_uma_relax =
            request.desktop_policy_locks.effective_allow_uma_relax(in.stable_device_id);

        inputs_by_pool[d.mem_pool_id].push_back(std::move(in));
    }

    // 3b. CPU-only host RAM pool visibility: when no GPU devices are present, still evaluate
    //     the single-source H_raw/H_eff/R/C/Q/D contract on the host RAM pool (including cgroup v2).
    if (inputs_by_pool.empty() && host_avail_is_known(facts.host)) {
        const std::uint32_t host_pid = effective_host_pool_id(facts);
        DeviceBudgetInput hin{};
        hin.device_idx = -1;
        hin.mem_pool_id = host_pid;
        hin.stable_device_id = "host:ram";
        hin.sample_epoch = 0u;
        hin.platform = classify_host_uma_budget_platform(facts.host);
        hin.lmkd_pressure_reserve_bytes = facts.host.android_lmkd_pressure_reserve_bytes;
        hin.display_state = facts.host.has_desktop_compositor
            ? DisplayProbeState::Active
            : (facts.host.desktop_reserve_active ? DisplayProbeState::Unknown
                                                 : DisplayProbeState::ConfirmedHeadless);
        hin.total_bytes = facts.host.host_ram_total_bytes;
        if (facts.host.cgroup_v2_limit_active && facts.host.cgroup_v2_mem_limit_bytes > 0ULL) {
            hin.tier_capacity_bytes = (hin.total_bytes > 0ULL)
                ? std::min(hin.total_bytes, facts.host.cgroup_v2_mem_limit_bytes)
                : facts.host.cgroup_v2_mem_limit_bytes;
        }
        const bool phys_known = facts.host.host_ram_physical_avail_known;
        hin.base_avail_bytes = phys_known ? facts.host.host_ram_physical_avail_bytes : facts.host.host_ram_avail_bytes;
        hin.base_avail_known = phys_known || facts.host.host_ram_avail_known || facts.host.host_ram_avail_bytes > 0ULL;
        if (facts.host.cgroup_v2_missing_current) {
            hin.os_api_avail_cap_bytes = 0ULL;
            hin.cgroup_avail_bytes = 0ULL;
            if (!hin.base_avail_known) {
                hin.base_avail_bytes = 0ULL;
                hin.base_avail_known = true;
            }
        } else if (facts.host.cgroup_v2_avail_known) {
            hin.os_api_avail_cap_bytes = facts.host.cgroup_v2_avail_bytes;
            hin.cgroup_avail_bytes = facts.host.cgroup_v2_avail_bytes;
            if (!hin.base_avail_known) {
                hin.base_avail_bytes = facts.host.cgroup_v2_avail_bytes;
                hin.base_avail_known = true;
            }
        } else if (facts.host.cgroup_v2_mem_limit_bytes > 0ULL) {
            const std::uint64_t cg_lim_cap =
                sat_sub_u64(facts.host.cgroup_v2_mem_limit_bytes, facts.host.cgroup_v2_mem_current_bytes);
            hin.os_api_avail_cap_bytes = cg_lim_cap;
            hin.cgroup_avail_bytes = cg_lim_cap;
        }
        if (!facts.host.cgroup_v2_levels.empty()) {
            hin.cgroup_v2_levels = facts.host.cgroup_v2_levels;
        }
        hin.user_req = global_req;
        hin.allow_headless_override =
            request.desktop_policy_locks.effective_allow_headless_override(hin.stable_device_id);
        hin.allow_uma_relax =
            request.desktop_policy_locks.effective_allow_uma_relax(hin.stable_device_id);
        inputs_by_pool[host_pid].push_back(std::move(hin));
    }

    // 4. Compute shared physical pool budget ONCE per mem_pool_id.
    results.reserve(inputs_by_pool.size());
    for (const auto & [pid, pool_devs] : inputs_by_pool) {
        std::uint64_t min_ep = pool_devs.front().sample_epoch;
        for (const auto & pd : pool_devs) {
            min_ep = std::min(min_ep, pd.sample_epoch);
        }
        const std::uint64_t committed = (reservation_ledger != nullptr)
            ? reservation_ledger->effective_pool_committed(pid, facts.alloc_views, min_ep)
            : 0ULL;
        PoolBudgetResult pb = compute_shared_pool_budget(pool_devs, committed);
        std::set<std::string> emitted_dev_warnings;
        for (const auto & dr : pb.per_device) {
            for (const auto & wcode : dr.warning_codes) {
                emitted_dev_warnings.insert(wcode);
                push_advisory(out_diags, "advisory_warn", wcode,
                              "mem_pool_id=" + std::to_string(pid) +
                              " stable_device_id=" + dr.stable_device_id +
                              " device_idx=" + std::to_string(dr.device_idx),
                              "authorized_d_bytes=" + std::to_string(dr.authorized_d_bytes) +
                              " pool_cap_d_bytes=" + std::to_string(pb.pool_cap_d_bytes),
                              "desktop/UMA per-device budget decision (" + dr.guard_decision_reason +
                              "): " + wcode,
                              "inspect pool_budgets[].per_device and policy_diagnostics in --ppr-dump-plan-json");
            }
        }
        for (const auto & wcode : pb.warning_codes) {
            if (emitted_dev_warnings.count(wcode) > 0u) {
                continue;
            }
            push_advisory(out_diags, "advisory_warn", wcode,
                          "mem_pool_id=" + std::to_string(pid),
                          "pool_cap_d_bytes=" + std::to_string(pb.pool_cap_d_bytes),
                          "desktop/UMA pool budget policy decision: " + wcode,
                          "inspect pool_budgets and policy_diagnostics in --ppr-dump-plan-json");
        }
        results.push_back(std::move(pb));
    }
    return results;
}

AsyncStreamingArbitrationResult arbitrate_async_pipeline_and_streaming_qsa_staging(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    const CandidatePlan & candidate,
    const std::vector<PoolBudgetResult> & pool_budgets) {
    AsyncStreamingArbitrationResult out{};
    const bool qsa_active = is_pass_active(candidate, PassId::KvStreamingQsa);
    const bool async_active =
        is_pass_active(candidate, PassId::MoeAsyncPipeline) && (candidate.planned_async_h2d_mode != "off");
    if (!qsa_active) {
        return out;
    }

    // Estimate shared-pool staging footprints for Streaming QSA vs MoE async H2D.
    constexpr std::uint64_t kMinQsaStaging = 8ULL * kMiB;
    constexpr std::uint64_t kMaxQsaStaging = 64ULL * kMiB;
    constexpr std::uint64_t kMinAsyncH2dStaging = 16ULL * kMiB;
    constexpr std::uint64_t kMaxAsyncH2dStaging = 256ULL * kMiB;
    const std::uint64_t qsa_raw = facts.estimated_kv_bytes / 16ULL;
    const std::uint64_t async_raw = facts.model.total_expert_bytes / 32ULL;
    out.streaming_staging_bytes = std::clamp<std::uint64_t>(qsa_raw, kMinQsaStaging, kMaxQsaStaging);
    out.async_h2d_staging_bytes = async_active
        ? std::clamp<std::uint64_t>(async_raw, kMinAsyncH2dStaging, kMaxAsyncH2dStaging)
        : 0ULL;

    // Find primary pool capacity D and planned demand on that pool.
    std::optional<std::uint32_t> primary_pid = find_device_mem_pool_id(facts, facts.topology.primary_device_idx);
    if (!primary_pid.has_value() && !pool_budgets.empty()) {
        primary_pid = pool_budgets.front().mem_pool_id;
    }
    if (!primary_pid.has_value()) {
        return out;
    }
    const PoolBudgetResult * primary_pb = nullptr;
    for (const auto & pb : pool_budgets) {
        if (pb.mem_pool_id == *primary_pid) {
            primary_pb = &pb;
            break;
        }
    }
    if (!primary_pb || !primary_pb->capacity_known) {
        return out;
    }

    const auto existing_sum = account_alloc_views_by_pool(facts.alloc_views);
    std::uint64_t base_views_on_pool = 0ULL;
    for (const auto & pb_v : existing_sum.per_pool) {
        if (pb_v.mem_pool_id == *primary_pid) {
            base_views_on_pool = pb_v.incremental_new_bytes;
            break;
        }
    }
    auto lookup_billed = [&](SubquotaBucket bk) -> std::uint64_t {
        const auto m = account_bucket_incremental_views_by_pool(facts.alloc_views, bk);
        const auto it = m.find(*primary_pid);
        return (it != m.end()) ? it->second : 0ULL;
    };
    std::uint64_t sw = 0ULL, skv = 0ULL, sst = 0ULL, sdr = 0ULL;
    for (const auto & sl : candidate.per_device_slices) {
        if (sl.mem_pool_id == *primary_pid) {
            const std::uint64_t ew = facts.model_weights_already_in_baseline ? 0ULL : sl.weight_cs_bytes;
            sw = sat_add_u64(sw, ew);
            skv = sat_add_u64(skv, sl.kv_gpu_bytes);
            sst = sat_add_u64(sst, sl.fixed_non_full_state_bytes);
            sdr = sat_add_u64(sdr, sl.draft_vram_bytes);
        }
    }
    const std::uint64_t rw = sat_sub_u64(sw, lookup_billed(SubquotaBucket::Weights));
    const std::uint64_t rkv = sat_sub_u64(skv, lookup_billed(SubquotaBucket::KvCache));
    const std::uint64_t rst = sat_sub_u64(sst, lookup_billed(SubquotaBucket::NonFullState));
    const std::uint64_t rdr = sat_sub_u64(sdr, lookup_billed(SubquotaBucket::Draft));
    const std::uint64_t rws = sat_sub_u64(candidate.graph_workspace_upper_bytes, lookup_billed(SubquotaBucket::Workspace));
    const std::uint32_t host_pid = effective_host_pool_id(facts);
    const std::uint64_t eff_hq =
        (primary_pb->platform != UmaBudgetPlatform::DiscreteGpu && *primary_pid == host_pid)
            ? compute_effective_host_quota_bytes(candidate, facts.host)
            : 0ULL;
    const std::uint64_t rhost = sat_sub_u64(eff_hq, lookup_billed(SubquotaBucket::HostQuota));
    const std::uint64_t planned_on_pool = sat_add_u64(
        base_views_on_pool,
        sat_add_u64(sat_add_u64(sat_add_u64(rw, rkv), sat_add_u64(rst, rdr)),
                    sat_add_u64(rws, rhost)));

    out.available_pool_headroom_bytes = sat_sub_u64(primary_pb->remaining_bytes, planned_on_pool);

    // Step 1: Verify Streaming QSA's OWN minimum staging fits remaining pool headroom first!
    // Never pass a Streaming candidate when remaining headroom cannot even fit Streaming's own scratch.
    if (out.streaming_staging_bytes > out.available_pool_headroom_bytes) {
        out.allowed = false;
        out.yield_async_h2d = false;
        out.streaming_minimum_exceeded = true;
        out.diagnostic_code = "conflict_streaming_qsa_staging_exceeds_headroom";
        out.reason = "kv.streaming_qsa minimum staging (" + std::to_string(out.streaming_staging_bytes) +
                     " B) exceeds remaining shared pool headroom (" +
                     std::to_string(out.available_pool_headroom_bytes) + " B)";
        return out;
    }

    if (!async_active) {
        return out;
    }

    const std::uint64_t combined_staging = sat_add_u64(out.streaming_staging_bytes, out.async_h2d_staging_bytes);
    if (combined_staging <= out.available_pool_headroom_bytes) {
        return out;
    }

    // Step 2: Streaming fits on its own, but combined staging contends with MoE async H2D.
    // Streaming QSA staging has priority over optional MoE async H2D unless h2d="on" is explicitly locked.
    bool h2d_explicitly_locked_on = false;
    if (const auto it = request.field_intents.find("pass.moe.async_pipeline.h2d");
        it != request.field_intents.end() &&
        it->second.intent_state == ValueIntentState::ExplicitValue &&
        it->second.resolved_literal == "on") {
        h2d_explicitly_locked_on = true;
    }
    if (h2d_explicitly_locked_on) {
        out.allowed = false;
        out.yield_async_h2d = false;
        out.diagnostic_code = "conflict_async_pipeline_streaming_qsa_staging_exceeded";
        out.reason = "explicit moe.async_pipeline.h2d=\"on\" and kv.streaming_qsa combined staging exceeds shared pool headroom";
    } else {
        out.allowed = true;
        out.yield_async_h2d = true;
        out.diagnostic_code = "async_pipeline_yielded_staging_to_streaming_qsa";
        out.reason = "moe.async_pipeline yielded optional H2D staging to kv.streaming_qsa under shared pool headroom pressure";
    }
    return out;
}

WatermarkRecheckDecision apply_runtime_watermark_event_to_ledger(
    const WatermarkRecheckInput & in,
    PoolReservationLedger & ledger) {
    const WatermarkRecheckDecision dec = evaluate_os_watermark_recheck(in);
    if (dec.pause_new_reservations) {
        ledger.pause_pool(in.mem_pool_id, dec.reason);
    }
    return dec;
}

// ============================================================================
// ConflictValidator
// ============================================================================

bool ConflictValidator::validate_candidate(const RequestedConfig & request,
                                           const ExecutionFacts & facts,
                                           const CandidatePlan & candidate,
                                           std::vector<ConflictDiagnostic> & out_diags) {
    const std::size_t initial_size = out_diags.size();
    const ResolvedFieldTable tbl = resolve_effective_fields(request, facts);
    const DeviceOpCaps op_caps = compute_effective_op_caps(facts);

    std::vector<PassId> req_en = request.explicit_enable_passes;
    std::vector<PassId> req_dis = request.explicit_disable_passes;
    sort_unique_passes(req_en);
    sort_unique_passes(req_dis);

    // ------------------------------------------------------------------------
    // P1: Non-bypassable safety guards & unconditional universal correctness
    // ------------------------------------------------------------------------
    for (PassId pid : req_dis) {
        const auto * desc = find_pass_descriptor(pid);
        if (desc && desc->is_non_bypassable_core && pid != PassId::GuardDesktopVram) {
            push_hard(out_diags, "guard_cannot_disable", "guard_cannot_disable",
                      std::string("-") + pass_id_name(pid), "foundation_core",
                      "non-bypassable core guard/solver pass cannot be disabled",
                      "remove -" + std::string(pass_id_name(pid)) + " from passes");
        }
    }

    // Unconditional Phase 1 explicit [match] predicate verification (fail-closed if snapshot was omitted).
    if (!request.explicit_match_specs.empty()) {
        const MatchSnapshot runtime_snap = freeze_match_snapshot(facts);
        const std::string actual_env_tok = env_class_match_token(candidate.derived_env_class);
        for (const auto & spec : request.explicit_match_specs) {
            TomlDocument mdoc{};
            mdoc.source_path = spec.source_file;
            for (const auto & kv : spec.predicates) {
                if (kv.first == "env") {
                    if (std::holds_alternative<std::string>(kv.second)) {
                        const auto & want_env = std::get<std::string>(kv.second);
                        if (!want_env.empty() && want_env != actual_env_tok) {
                            push_hard(out_diags, "hard_conflict", "match_env_post_assertion_mismatch",
                                      "[match].env=\"" + want_env + "\" (" + spec.source_file + ")",
                                      "derived_env_class=\"" + actual_env_tok + "\"",
                                      "post-budget derived environment class does not satisfy [match].env assertion",
                                      "select a matching hardware profile or remove mismatched [match].env");
                        }
                    }
                    continue;
                }
                if (kv.first != "arch" && kv.first != "backend" && kv.first != "topology" &&
                    kv.first != "os" && kv.first != "layers" && kv.first != "experts" && kv.first != "topk") {
                    push_hard(out_diags, "hard_conflict", "match_predicate_failed",
                              "[match]." + kv.first + " (" + spec.source_file + ")",
                              "unknown_match_predicate",
                              "unrecognized [match] predicate fails closed",
                              "remove unsupported [match] key");
                    continue;
                }
                TomlEntry e{};
                e.value = kv.second;
                mdoc.tables["match"][kv.first] = std::move(e);
            }
            if (!mdoc.tables.empty()) {
                const auto mres = evaluate_document_match(mdoc, runtime_snap);
                if (!mres.matched) {
                    push_hard(out_diags, "hard_conflict", "match_predicate_failed",
                              "[match] (" + spec.source_file + ")", mres.reason,
                              "explicit configuration [match] predicate failed against execution facts",
                              "select a matching configuration file or supply matching hardware/model facts");
                }
            }
        }
    }

    // Post-budget [match].env assertions (for assertions attached without explicit_match_specs).
    {
        const std::string actual_env_tok = env_class_match_token(candidate.derived_env_class);
        std::set<std::pair<std::string, std::string>> seen_env_checks;
        for (const auto & spec : request.explicit_match_specs) {
            if (const auto it = spec.predicates.find("env");
                it != spec.predicates.end() && std::holds_alternative<std::string>(it->second)) {
                seen_env_checks.emplace(spec.source_file, std::get<std::string>(it->second));
            }
        }
        for (const auto & assertion : request.post_budget_env_assertions) {
            if (seen_env_checks.count(assertion) > 0u) {
                continue;
            }
            if (!assertion.second.empty() && assertion.second != actual_env_tok) {
                push_hard(out_diags, "hard_conflict", "match_env_post_assertion_mismatch",
                          "[match].env=\"" + assertion.second + "\" (" + assertion.first + ")",
                          "derived_env_class=\"" + actual_env_tok + "\"",
                          "post-budget derived environment class does not satisfy [match].env assertion",
                          "select a matching hardware profile or remove mismatched [match].env");
            }
        }
    }

    // Unconditional Phase 1 universal group_identity_check guard (independent of Class 3 predicate).
    if (tbl.get_bool("pass.guard.hw_compat.group_identity_check", false) &&
        facts.model.group_identity_verified == TriStateCap::Unsupported) {
        push_hard(out_diags, "hard_conflict", "guard_group_identity_check_failed",
                  "pass.guard.hw_compat.group_identity_check=true",
                  "model.group_identity_verified=unsupported",
                  "unconditional group identity verification failed",
                  "verify expert group routing consistency or model weights");
    }

    // Unconditional Phase 1 universal KV row alignment guard across BOTH requested cold_dtype
    // AND every per-device slice (ALWAYS runs regardless of Class 3 predicate or tiered_active).
    const std::string cold_dtype = tbl.get_str("pass.kv.tiered_m3.cold_dtype", "off");
    const bool tiered_cold_requested = (cold_dtype != "off");
    const bool tiered_sparse = tbl.get_bool("pass.kv.tiered_m3.sparse", false);
    const std::string kv_mode = tbl.get_str("pass.cap.joint_solver.kv_offload_mode", "tier_a");
    const bool tiered_active = is_pass_active(candidate, PassId::KvTieredM3);
    const bool tiered_explicit = contains_pass(req_en, PassId::KvTieredM3) ||
                                 (tbl.is_explicit_value("pass.kv.tiered_m3.cold_dtype") && tiered_cold_requested) ||
                                 (tbl.is_explicit_value("pass.kv.tiered_m3.sparse") && tiered_sparse) ||
                                 (tbl.is_explicit_value("pass.cap.joint_solver.kv_offload_mode") && kv_mode == "b2_paged");

    {
        std::vector<std::pair<std::int32_t, std::string>> cold_checks;
        if (!candidate.per_device_slices.empty()) {
            std::vector<PerDevicePlanSlice> sorted_slices = candidate.per_device_slices;
            std::sort(sorted_slices.begin(), sorted_slices.end(),
                      [](const PerDevicePlanSlice & a, const PerDevicePlanSlice & b) {
                          return a.device_idx < b.device_idx;
                      });
            for (const auto & s : sorted_slices) {
                if (!s.kv_cold_dtype.empty() && s.kv_cold_dtype != "off") {
                    cold_checks.emplace_back(s.device_idx, s.kv_cold_dtype);
                }
            }
        }
        if (cold_dtype != "off") {
            cold_checks.emplace_back(-1, cold_dtype);
        }
        const std::uint32_t align_gcd = facts.model.kv_row_align_gcd;
        std::set<std::string> emitted_align_rules;
        for (const auto & item : cold_checks) {
            const std::string & eff_cold = item.second;
            const std::string dev_suffix = (item.first >= 0)
                ? (" (device=" + std::to_string(item.first) + ")")
                : std::string{};
            if (eff_cold == "q3_k") {
                if (align_gcd == 0u || (align_gcd % 256u) != 0u) {
                    if (emitted_align_rules.insert("256:" + eff_cold + dev_suffix).second) {
                        push_hard(out_diags, "hard_conflict", "kv_row_align_mismatch_256",
                                  "pass.kv.tiered_m3.cold_dtype=\"q3_k\"" + dev_suffix,
                                  "model.kv_row_align_gcd=" + std::to_string(align_gcd),
                                  "Q3_K cold KV requires kv_row_align_gcd divisible by 256",
                                  "select q4_0/q3_ppr (32-aligned) or L0 exact KV");
                    }
                }
            } else if (eff_cold == "q4_0" || eff_cold == "q3_ppr" || eff_cold == "q2_ppr") {
                if (align_gcd == 0u || (align_gcd % 32u) != 0u) {
                    if (emitted_align_rules.insert("32:" + eff_cold + dev_suffix).second) {
                        push_hard(out_diags, "hard_conflict", "kv_row_align_mismatch_32",
                                  "pass.kv.tiered_m3.cold_dtype=\"" + eff_cold + "\"" + dev_suffix,
                                  "model.kv_row_align_gcd=" + std::to_string(align_gcd),
                                  "quantized cold KV requires kv_row_align_gcd divisible by 32",
                                  "disable cold KV pool and keep L0 exact KV");
                    }
                }
            }
        }
    }

    // Class 3 hardware specialized checks inside guard.hw_compat.
    if (guard_hw_compat_adreno_active(facts)) {
        const std::uint64_t all_q = facts.model.non_expert_quant_mask | facts.model.expert_quant_mask;
        if (has_unpack8_sensitive_quant(all_q) && !facts.topology.ext_caps.vulkan_adreno_q4k) {
            const std::int64_t req_adreno_ub = tbl.get_i64("pass.guard.hw_compat.adreno_max_ubatch", 8);
            if (tbl.is_explicit_value("pass.guard.hw_compat.adreno_max_ubatch") &&
                (req_adreno_ub == 0 || req_adreno_ub > 8)) {
                push_hard(out_diags, "hard_conflict", "guard_adreno_unpack8_unsafe_ubatch",
                          "pass.guard.hw_compat.adreno_max_ubatch=" + std::to_string(req_adreno_ub),
                          "ext_caps.vulkan_adreno_q4k=false",
                          "Adreno Vulkan without unpack8 fix forbids disabling clamp or raising ubatch above 8",
                          "build with vulkan:adreno_q4k extension or set adreno_max_ubatch <= 8");
            } else if (candidate.effective_max_ubatch == 0u || candidate.effective_max_ubatch > 8u) {
                push_hard(out_diags, "hard_conflict", "guard_adreno_unpack8_unsafe_ubatch",
                          "candidate.effective_max_ubatch=" + std::to_string(candidate.effective_max_ubatch),
                          "ext_caps.vulkan_adreno_q4k=false",
                          "Adreno Vulkan without unpack8 fix requires effective_max_ubatch <= 8",
                          "clamp effective_max_ubatch <= 8 or enable vulkan:adreno_q4k");
            } else {
                push_advisory(out_diags, "advisory_warn", "guard_adreno_unpack8_ubatch_clamp",
                              "guard.hw_compat(adreno)", "ext_caps.vulkan_adreno_q4k=false",
                              "Adreno Vulkan without unpack8 fix clamps effective_max_ubatch <= " +
                              std::to_string(candidate.effective_max_ubatch) + " to prevent corruption",
                              "build with vulkan:adreno_q4k extension or keep ubatch <= 8");
            }
        }
    }
    {
        const std::string mds = tbl.get_str("pass.guard.hw_compat.metal_direct_shared", "auto");
        if (mds == "on" && tbl.is_explicit_value("pass.guard.hw_compat.metal_direct_shared")) {
            bool any_metal_shared = false;
            if (guard_hw_compat_metal_active(facts)) {
                for (const auto & d : facts.topology.devices) {
                    if (d.has_metal_direct_shared) any_metal_shared = true;
                }
            }
            if (!any_metal_shared) {
                push_hard(out_diags, "hard_conflict", "guard_metal_direct_shared_unsupported",
                          "pass.guard.hw_compat.metal_direct_shared=\"on\"",
                          guard_hw_compat_metal_active(facts)
                              ? "device.has_metal_direct_shared=false"
                              : ("backend=" + std::string(backend_kind_name(facts.topology.backend))),
                          "explicit Metal direct shared memory requested but platform/probe reports unavailable",
                          "set metal_direct_shared = \"auto\" or \"off\"");
            }
        }
    }

    // Fail-closed on corrupt or malformed model KV geometry (never allow silent fallthrough to L0).
    if (facts.model.has_corrupt_kv_shape ||
        facts.model.kv_full_layers_certainty == CountCertainty::Malformed) {
        push_hard(out_diags, "hard_conflict", "model_kv_geometry_malformed",
                  facts.model.has_corrupt_kv_shape ? "has_corrupt_kv_shape=true" : "kv_full_layers_certainty=malformed",
                  "valid_kv_geometry_required",
                  "corrupt or malformed model KV geometry cannot be admitted into execution planning",
                  "repair or re-export the GGUF model metadata");
    }

    // Physical pool accounting integrity + unknown-pool/ownership validation + logical-index-invariant
    // pool aggregation + separate per-device and shared-pool ceiling validation (additive unproven roots).
    {
        const auto pool_sum = account_alloc_views_by_pool(facts.alloc_views);
        (void) validate_pool_summary_integrity(pool_sum, "pre_load", out_diags);

        const auto known_pools = build_known_pool_ids(facts);
        auto find_owner_device = [&](const AllocViewTag & v) -> const DeviceFacts * {
            if (!v.owner_stable_device_id.empty()) {
                for (const auto & d : facts.topology.devices) {
                    if (!d.stable_device_id.empty() && d.stable_device_id == v.owner_stable_device_id) {
                        return &d;
                    }
                }
                return nullptr;
            }
            if (v.owner_device_idx >= 0) {
                for (const auto & d : facts.topology.devices) {
                    if (d.device_idx == v.owner_device_idx) {
                        return &d;
                    }
                }
                return nullptr;
            }
            return nullptr;
        };

        std::map<std::int32_t, std::vector<AllocViewTag>> preload_views_by_dev;
        for (const auto & v : facts.alloc_views) {
            if (known_pools.count(v.mem_pool_id) == 0u) {
                push_hard(out_diags, "hard_conflict", "unknown_mem_pool_id",
                          "alloc_view.mem_pool_id=" + std::to_string(v.mem_pool_id),
                          "known_pools",
                          "pre-load allocation view references an unknown physical memory pool",
                          "map all allocation views through the frozen PhysicalPoolMap");
                break;
            }
            if (v.owner_device_idx >= 0 || !v.owner_stable_device_id.empty()) {
                const DeviceFacts * owner = find_owner_device(v);
                if (!owner || owner->mem_pool_id != v.mem_pool_id) {
                    push_hard(out_diags, "hard_conflict", "alloc_view_device_pool_mismatch",
                              "alloc_view.mem_pool_id=" + std::to_string(v.mem_pool_id),
                              "owner_device_idx=" + std::to_string(v.owner_device_idx),
                              "pre-load allocation view owner device does not match its reported mem_pool_id",
                              "stamp matching owner_device_idx/owner_stable_device_id and mem_pool_id from PhysicalPoolMap");
                    break;
                }
                preload_views_by_dev[owner->device_idx].push_back(v);
            }
        }

        // Single-source H_raw / H_eff / R / C / Q / D pool budget lookup (computed once per pool).
        const PoolBudgetLookup budget_lu = build_pool_budget_lookup(request, facts, nullptr, out_diags);

        // Track exact incremental physical bytes already billed per pool and per mutually-exclusive bucket.
        std::map<std::uint32_t, std::uint64_t> view_bytes_by_pool;
        for (const auto & pb : pool_sum.per_pool) {
            view_bytes_by_pool[pb.mem_pool_id] = pb.incremental_new_bytes;
        }
        const auto billed_weights_by_pool =
            account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::Weights);
        const auto billed_draft_by_pool =
            account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::Draft);
        const auto billed_kv_by_pool =
            account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::KvCache);
        const auto billed_state_by_pool =
            account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::NonFullState);
        const auto billed_ws_by_pool =
            account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::Workspace);
        const auto billed_host_by_pool =
            account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::HostQuota);

        // Accumulate planned slice usage per physical memory pool AND per individual device.
        std::map<std::uint32_t, std::uint64_t> slice_weights_by_pool;
        std::map<std::uint32_t, std::uint64_t> slice_draft_by_pool;
        std::map<std::uint32_t, std::uint64_t> slice_kv_by_pool;
        std::map<std::uint32_t, std::uint64_t> slice_state_by_pool;
        std::map<std::int32_t, std::uint64_t>  slice_weights_by_dev;
        std::map<std::int32_t, std::uint64_t>  slice_kv_by_dev;
        std::map<std::int32_t, std::uint64_t>  slice_state_by_dev;
        std::map<std::int32_t, std::uint64_t>  slice_draft_by_dev;
        std::map<std::int32_t, std::uint64_t>  slice_total_by_dev;
        std::optional<std::uint32_t> primary_pool_id =
            find_device_mem_pool_id(facts, facts.topology.primary_device_idx);
        const std::uint32_t host_pool_id = effective_host_pool_id(facts);

        bool budget_overflow = false;
        for (const auto & s : candidate.per_device_slices) {
            const std::uint64_t eff_weights =
                facts.model_weights_already_in_baseline ? 0ULL : s.weight_cs_bytes;
            std::uint64_t stot = 0ULL;
            if (!checked_add_u64(eff_weights, s.kv_gpu_bytes, stot) ||
                !checked_add_u64(stot, s.fixed_non_full_state_bytes, stot) ||
                !checked_add_u64(stot, s.draft_vram_bytes, stot) ||
                !checked_add_u64(slice_weights_by_dev[s.device_idx], eff_weights, slice_weights_by_dev[s.device_idx]) ||
                !checked_add_u64(slice_kv_by_dev[s.device_idx], s.kv_gpu_bytes, slice_kv_by_dev[s.device_idx]) ||
                !checked_add_u64(slice_state_by_dev[s.device_idx], s.fixed_non_full_state_bytes, slice_state_by_dev[s.device_idx]) ||
                !checked_add_u64(slice_draft_by_dev[s.device_idx], s.draft_vram_bytes, slice_draft_by_dev[s.device_idx]) ||
                !checked_add_u64(slice_total_by_dev[s.device_idx], stot, slice_total_by_dev[s.device_idx]) ||
                !checked_add_u64(slice_weights_by_pool[s.mem_pool_id], eff_weights, slice_weights_by_pool[s.mem_pool_id]) ||
                !checked_add_u64(slice_draft_by_pool[s.mem_pool_id], s.draft_vram_bytes, slice_draft_by_pool[s.mem_pool_id]) ||
                !checked_add_u64(slice_kv_by_pool[s.mem_pool_id], s.kv_gpu_bytes, slice_kv_by_pool[s.mem_pool_id]) ||
                !checked_add_u64(slice_state_by_pool[s.mem_pool_id], s.fixed_non_full_state_bytes, slice_state_by_pool[s.mem_pool_id])) {
                budget_overflow = true;
            }
        }
        if (primary_pool_id.has_value() && facts.topology.primary_device_idx >= 0) {
            if (candidate.graph_workspace_upper_bytes > 0ULL &&
                !checked_add_u64(slice_total_by_dev[facts.topology.primary_device_idx],
                                 candidate.graph_workspace_upper_bytes,
                                 slice_total_by_dev[facts.topology.primary_device_idx])) {
                budget_overflow = true;
            }
            if (candidate.planned_staging_reserved_bytes > 0ULL &&
                !checked_add_u64(slice_total_by_dev[facts.topology.primary_device_idx],
                                 candidate.planned_staging_reserved_bytes,
                                 slice_total_by_dev[facts.topology.primary_device_idx])) {
                budget_overflow = true;
            }
        }
        if (budget_overflow) {
            push_hard(out_diags, "hard_conflict", "budget_arithmetic_overflow",
                      "candidate_pool_budget", "uint64_overflow",
                      "overflow detected while summing per-pool weight, KV, fixed state, draft, and workspace bytes",
                      "reduce draft/context sizes to valid finite byte budgets");
        }

        // Order-independent aggregation per physical mem_pool_id (never depends on logical device_idx).
        const auto agg_pools = aggregate_physical_pools(facts.topology.devices);

        // 1. Independent per-device ceiling check (enforces individual device_vram_cap_bytes,
        //    per-device headroom, and additive unproven device-owned incremental views).
        std::vector<DeviceFacts> det_devs = facts.topology.devices;
        std::sort(det_devs.begin(), det_devs.end(), [](const DeviceFacts & a, const DeviceFacts & b) {
            if (a.mem_pool_id != b.mem_pool_id) return a.mem_pool_id < b.mem_pool_id;
            if (a.stable_device_id != b.stable_device_id) return a.stable_device_id < b.stable_device_id;
            return a.device_idx < b.device_idx;
        });
        for (const auto & d : det_devs) {
            std::uint64_t dev_demand = 0ULL;
            bool dev_ov = false;
            const auto it_dv = preload_views_by_dev.find(d.device_idx);
            if (it_dv != preload_views_by_dev.end() && !it_dv->second.empty()) {
                const auto dsum = account_alloc_views_by_pool(it_dv->second);
                std::uint64_t dev_base_views = 0ULL;
                for (const auto & pb : dsum.per_pool) {
                    if (!checked_add_u64(dev_base_views, pb.incremental_new_bytes, dev_base_views)) {
                        dev_ov = true;
                    }
                }
                auto sum_dev_bucket = [&](SubquotaBucket bk) -> std::uint64_t {
                    const auto m = account_bucket_incremental_views_by_pool(it_dv->second, bk);
                    std::uint64_t tot = 0ULL;
                    for (const auto & kvb : m) {
                        tot = sat_add_u64(tot, kvb.second);
                    }
                    return tot;
                };
                const std::uint64_t rem_dw = sat_sub_u64(slice_weights_by_dev[d.device_idx], sum_dev_bucket(SubquotaBucket::Weights));
                const std::uint64_t rem_dkv = sat_sub_u64(slice_kv_by_dev[d.device_idx], sum_dev_bucket(SubquotaBucket::KvCache));
                const std::uint64_t rem_dst = sat_sub_u64(slice_state_by_dev[d.device_idx], sum_dev_bucket(SubquotaBucket::NonFullState));
                const std::uint64_t rem_ddr = sat_sub_u64(slice_draft_by_dev[d.device_idx], sum_dev_bucket(SubquotaBucket::Draft));
                const std::uint64_t planned_dws =
                    (primary_pool_id.has_value() && d.device_idx == facts.topology.primary_device_idx)
                        ? candidate.graph_workspace_upper_bytes
                        : 0ULL;
                const std::uint64_t rem_dws = sat_sub_u64(planned_dws, sum_dev_bucket(SubquotaBucket::Workspace));
                const std::uint64_t rem_dstg =
                    (primary_pool_id.has_value() && d.device_idx == facts.topology.primary_device_idx)
                        ? candidate.planned_staging_reserved_bytes
                        : 0ULL;
                dev_demand = dev_base_views;
                if (!checked_add_u64(dev_demand, rem_dw, dev_demand) ||
                    !checked_add_u64(dev_demand, rem_dkv, dev_demand) ||
                    !checked_add_u64(dev_demand, rem_dst, dev_demand) ||
                    !checked_add_u64(dev_demand, rem_ddr, dev_demand) ||
                    !checked_add_u64(dev_demand, rem_dws, dev_demand) ||
                    !checked_add_u64(dev_demand, rem_dstg, dev_demand)) {
                    dev_ov = true;
                }
            } else {
                const auto it_dev = slice_total_by_dev.find(d.device_idx);
                dev_demand = (it_dev != slice_total_by_dev.end()) ? it_dev->second : 0ULL;
            }
            if (!dev_ov && dev_demand == 0ULL) {
                continue;
            }
            const DeviceBudgetResult * dev_br = budget_lu.find_device(d.device_idx);
            const bool dev_known = (dev_br != nullptr) && dev_br->capacity_known;
            const std::uint64_t dev_ceil = (dev_br != nullptr) ? dev_br->authorized_d_bytes : 0ULL;
            if (dev_ov || !dev_known || dev_demand > dev_ceil) {
                push_hard(out_diags, "hard_conflict",
                          dev_ov ? "budget_arithmetic_overflow"
                                 : (d.is_unified_memory ? "guard_uma_pool_ceiling_exceeded"
                                                        : "guard_dgpu_pool_ceiling_exceeded"),
                          "device_idx=" + std::to_string(d.device_idx) +
                          " mem_pool_id=" + std::to_string(d.mem_pool_id) +
                          " device_demand_bytes=" + (dev_ov ? std::string("overflow") : std::to_string(dev_demand)),
                          dev_known ? ("device_ceiling_bytes=" + std::to_string(dev_ceil))
                                    : "vram_free_bytes=0(unknown)",
                          "per-device planned allocation exceeds individual device authorized budget ceiling D",
                          "reduce context/draft footprint or adjust tensor split");
            }
        }

        // 2. Shared physical pool aggregate ceiling check (strictly keyed by mem_pool_id).
        //    Unproven existing incremental roots are ALWAYS added to uncovered planned components
        //    (never absorbed via max(views, planned)!).
        for (const auto & kv : agg_pools) {
            const std::uint32_t pid = kv.first;
            const AggregatedPhysicalPool & pool = kv.second;
            if (pool.has_free_sample_conflict || pool.has_total_sample_conflict) {
                push_advisory(out_diags, "advisory_warn", "physical_pool_sample_conflict",
                              "mem_pool_id=" + std::to_string(pid) +
                              " min_free=" + std::to_string(pool.conservative_vram_free_bytes),
                              "max_free=" + std::to_string(pool.max_vram_free_bytes),
                              "devices sharing the same physical memory pool reported conflicting VRAM samples; applying conservative intersection",
                              "resample devices atomically or verify physical memory pool topology");
            }
            if (pool.has_topology_conflict) {
                push_advisory(out_diags, "advisory_warn", "physical_pool_topology_conflict",
                              "mem_pool_id=" + std::to_string(pid),
                              "mixed_uma_and_discrete",
                              "devices sharing the same physical memory pool reported conflicting UMA/discrete topology; applying strict ceiling intersection",
                              "verify physical memory pool topology consistency");
            }

            const std::uint64_t base_views = view_bytes_by_pool.count(pid) ? view_bytes_by_pool[pid] : 0ULL;
            const std::uint64_t billed_weights = billed_weights_by_pool.count(pid) ? billed_weights_by_pool.at(pid) : 0ULL;
            const std::uint64_t billed_kv = billed_kv_by_pool.count(pid) ? billed_kv_by_pool.at(pid) : 0ULL;
            const std::uint64_t billed_state = billed_state_by_pool.count(pid) ? billed_state_by_pool.at(pid) : 0ULL;
            const std::uint64_t billed_draft = billed_draft_by_pool.count(pid) ? billed_draft_by_pool.at(pid) : 0ULL;
            const std::uint64_t billed_ws = billed_ws_by_pool.count(pid) ? billed_ws_by_pool.at(pid) : 0ULL;
            const std::uint64_t billed_host = billed_host_by_pool.count(pid) ? billed_host_by_pool.at(pid) : 0ULL;

            const std::uint64_t rem_weights = sat_sub_u64(slice_weights_by_pool[pid], billed_weights);
            const std::uint64_t rem_kv = sat_sub_u64(slice_kv_by_pool[pid], billed_kv);
            const std::uint64_t rem_state = sat_sub_u64(slice_state_by_pool[pid], billed_state);
            const std::uint64_t rem_draft = sat_sub_u64(slice_draft_by_pool[pid], billed_draft);
            const std::uint64_t rem_ws =
                (primary_pool_id.has_value() && *primary_pool_id == pid && candidate.graph_workspace_upper_bytes > 0ULL)
                    ? sat_sub_u64(candidate.graph_workspace_upper_bytes, billed_ws)
                    : 0ULL;
            const std::uint64_t rem_stg =
                (primary_pool_id.has_value() && *primary_pool_id == pid)
                    ? candidate.planned_staging_reserved_bytes
                    : 0ULL;
            const std::uint64_t eff_host_quota = compute_effective_host_quota_bytes(candidate, facts.host);
            const std::uint64_t rem_host =
                (pool.is_unified_memory && pid == host_pool_id && eff_host_quota > 0ULL)
                    ? sat_sub_u64(eff_host_quota, billed_host)
                    : 0ULL;

            std::uint64_t demand = base_views;
            bool view_add_ov = false;
            if (!checked_add_u64(demand, rem_weights, demand) ||
                !checked_add_u64(demand, rem_kv, demand) ||
                !checked_add_u64(demand, rem_state, demand) ||
                !checked_add_u64(demand, rem_draft, demand) ||
                !checked_add_u64(demand, rem_ws, demand) ||
                !checked_add_u64(demand, rem_stg, demand) ||
                !checked_add_u64(demand, rem_host, demand)) {
                view_add_ov = true;
            }
            if (view_add_ov) {
                push_hard(out_diags, "hard_conflict", "budget_arithmetic_overflow",
                          "mem_pool_id=" + std::to_string(pid), "uint64_overflow",
                          "overflow adding candidate weights/KV/fixed_state/draft/workspace/host residuals onto pool allocations",
                          "reduce context, host quota, or draft footprint");
                continue;
            }
            if (demand == 0ULL) {
                continue;
            }

            // Single-source authorized pool cap D (headless peer never waives display peer protection).
            const PoolBudgetResult * pb = budget_lu.find_pool(pid);
            const bool known = (pb != nullptr) && pb->capacity_known;
            const std::uint64_t ceiling = (pb != nullptr) ? pb->pool_cap_d_bytes : 0ULL;
            if (!known || demand > ceiling) {
                const bool report_uma = pool.is_unified_memory && !pool.has_topology_conflict;
                push_hard(out_diags, "hard_conflict",
                          report_uma ? "guard_uma_pool_ceiling_exceeded" : "guard_dgpu_pool_ceiling_exceeded",
                          "mem_pool_id=" + std::to_string(pid) +
                          " demand_bytes=" + std::to_string(demand),
                          known ? ((report_uma ? "uma_ceiling_bytes=" : "dgpu_ceiling_bytes=") + std::to_string(ceiling))
                                : "vram_free_bytes=0(unknown)",
                          known ? (report_uma
                                       ? "unified memory pool allocation exceeds authorized UMA budget ceiling D"
                                       : "physical memory pool allocation exceeds conservative shared-pool ceiling D")
                                : "device free memory is unknown (0); refusing to fall back to total memory",
                          "reduce context/draft/fixed-state footprint or supply measured vram_free_bytes");
            }
        }

        // 3. Non-UMA / CPU-only host-RAM pool ceiling check (enforces weights + KV + fixed state
        //    + workspace + host quota + additive unproven host roots <= usable host RAM).
        const std::uint64_t host_usable = compute_host_usable_budget_bytes(facts.host);
        const bool host_is_uma_pool =
            (agg_pools.count(host_pool_id) > 0u && agg_pools.at(host_pool_id).is_unified_memory);
        if (!host_is_uma_pool && (host_usable > 0ULL || host_avail_is_known(facts.host))) {
            std::uint64_t host_base_views = 0ULL;
            std::uint64_t host_billed_w = 0ULL;
            std::uint64_t host_billed_kv = 0ULL;
            std::uint64_t host_billed_st = 0ULL;
            std::uint64_t host_billed_ws = 0ULL;
            std::uint64_t host_billed_q = 0ULL;
            bool host_ov = false;
            for (const auto & [pid, bytes] : view_bytes_by_pool) {
                if (agg_pools.count(pid) > 0u) {
                    continue;
                }
                if (!checked_add_u64(host_base_views, bytes, host_base_views)) {
                    host_ov = true;
                }
                if (const auto it = billed_weights_by_pool.find(pid); it != billed_weights_by_pool.end()) {
                    host_billed_w = sat_add_u64(host_billed_w, it->second);
                }
                if (const auto it = billed_kv_by_pool.find(pid); it != billed_kv_by_pool.end()) {
                    host_billed_kv = sat_add_u64(host_billed_kv, it->second);
                }
                if (const auto it = billed_state_by_pool.find(pid); it != billed_state_by_pool.end()) {
                    host_billed_st = sat_add_u64(host_billed_st, it->second);
                }
                if (const auto it = billed_ws_by_pool.find(pid); it != billed_ws_by_pool.end()) {
                    host_billed_ws = sat_add_u64(host_billed_ws, it->second);
                }
                if (const auto it = billed_host_by_pool.find(pid); it != billed_host_by_pool.end()) {
                    host_billed_q = sat_add_u64(host_billed_q, it->second);
                }
            }
            const bool cpu_only_mode =
                facts.topology.devices.empty() || facts.topology.backend == BackendKind::Cpu;
            const std::int64_t eff_ngl_h = tbl.get_i64("pass.guard.device_placement.ngl", -1);
            const PlePlacementBreakdown ple_pl_h = compute_ple_placement(facts, eff_ngl_h);
            const bool paged_moe_on_disk =
                is_pass_active(candidate, PassId::MoePagedPool) && candidate.paged_layers > 0u;
            const bool weights_on_host = cpu_only_mode || (eff_ngl_h == 0);
            const std::uint64_t host_non_exp_excl_ple =
                (candidate.ple_host_reserved_bytes > 0ULL && ple_pl_h.gpu_non_exp_table_deduct > 0ULL)
                    ? sat_sub_u64(facts.model.total_non_expert_bytes, ple_pl_h.gpu_non_exp_table_deduct)
                    : facts.model.total_non_expert_bytes;
            const std::uint64_t planned_hw =
                (weights_on_host && !facts.model_weights_already_in_baseline)
                    ? (paged_moe_on_disk
                           ? host_non_exp_excl_ple
                           : sat_add_u64(host_non_exp_excl_ple, facts.model.total_expert_bytes))
                    : 0ULL;
            const bool kv_on_host = cpu_only_mode || !facts.workload.kv_offload_gpu;
            const std::uint64_t planned_hkv = kv_on_host ? facts.estimated_kv_bytes : 0ULL;
            const std::uint64_t raw_hst = compute_total_fixed_non_full_state_bytes(facts.model);
            const std::uint64_t planned_hst = kv_on_host
                ? ((candidate.ple_host_reserved_bytes > 0ULL && ple_pl_h.host_hist_bytes > 0ULL)
                       ? sat_sub_u64(raw_hst, ple_pl_h.host_hist_bytes)
                       : raw_hst)
                : 0ULL;
            const std::uint64_t planned_hws = cpu_only_mode ? candidate.graph_workspace_upper_bytes : 0ULL;
            const std::uint64_t planned_hq = compute_effective_host_quota_bytes(candidate, facts.host);

            std::uint64_t host_demand = host_base_views;
            if (!checked_add_u64(host_demand, sat_sub_u64(planned_hw, host_billed_w), host_demand) ||
                !checked_add_u64(host_demand, sat_sub_u64(planned_hkv, host_billed_kv), host_demand) ||
                !checked_add_u64(host_demand, sat_sub_u64(planned_hst, host_billed_st), host_demand) ||
                !checked_add_u64(host_demand, sat_sub_u64(planned_hws, host_billed_ws), host_demand) ||
                !checked_add_u64(host_demand, sat_sub_u64(planned_hq, host_billed_q), host_demand)) {
                host_ov = true;
            }
            const std::uint64_t eff_host_cap =
                compute_effective_cpu_only_host_cap_bytes(request, facts, budget_lu, host_pool_id, host_usable);
            if (host_ov || host_demand > eff_host_cap) {
                push_hard(out_diags, "hard_conflict",
                          host_ov ? "budget_arithmetic_overflow" : "guard_host_ram_ceiling_exceeded",
                          "mem_pool_id=" + std::to_string(host_pool_id) +
                          " host_demand_bytes=" + (host_ov ? std::string("overflow") : std::to_string(host_demand)),
                          "host_usable_budget_bytes=" + std::to_string(eff_host_cap),
                          "planned host allocations (weights, KV, fixed state, workspace, host quota, and incremental host roots) exceed usable host RAM",
                          "reduce context length, host KV/HS quota, or CPU-resident weights");
            }
        }
    }

    // ------------------------------------------------------------------------
    // P2: Strict-exact final effective check (independent of Meta-Pass base)
    // ------------------------------------------------------------------------
    if (request.strict_exact) {
        const bool any_cold_kv = tiered_cold_requested ||
            std::any_of(candidate.per_device_slices.begin(), candidate.per_device_slices.end(),
                        [](const PerDevicePlanSlice & s) {
                            return is_lossy_cold_kv_tier_code(s.kv_tier_code) ||
                                   (!s.kv_cold_dtype.empty() && s.kv_cold_dtype != "off") ||
                                   s.kv_sparse_enabled;
                        });
        if (any_cold_kv || tiered_sparse) {
            push_hard(out_diags, "hard_conflict", "strict_exact_forbids_approx_kv",
                      "[plan].strict_exact=true", "kv.tiered_m3(cold/sparse)",
                      "strict_exact forbids quantized cold KV pools and sparse KV retrieval",
                      "set cold_dtype=\"off\", sparse=false, and kv_offload_mode=\"tier_a\"");
        }
        if (!is_exact_kv_cache_type(request.explicit_cache_type_k) ||
            !is_exact_kv_cache_type(request.explicit_cache_type_v)) {
            push_hard(out_diags, "hard_conflict", "strict_exact_forbids_quant_kv",
                      "[plan].strict_exact=true",
                      "cache_type_k=" + request.explicit_cache_type_k + ",cache_type_v=" + request.explicit_cache_type_v,
                      "strict_exact forbids quantized L0 KV cache types",
                      "use f16/bf16/f32 KV cache types or set strict_exact = false");
        }
        const std::string cold_mode_se = tbl.get_str("pass.moe.cold_cpu.mode", "off");
        const bool cold_explicit_se =
            contains_pass(req_en, PassId::MoeColdCpu) ||
            (cold_mode_se == "on" && tbl.is_explicit_value("pass.moe.cold_cpu.mode"));
        if (is_pass_active(candidate, PassId::MoeColdCpu) || cold_explicit_se) {
            push_hard(out_diags, "hard_conflict", "strict_exact_forbids_cold_cpu",
                      "[plan].strict_exact=true", "moe.cold_cpu=active",
                      "strict_exact forbids Cold-CPU cooperative decode due to FP accumulation differences",
                      "disable moe.cold_cpu or set strict_exact = false");
        }
        const std::string elastic_mode_se = tbl.get_str("pass.kv.elastic_tail.borrow", "off");
        const bool elastic_explicit_se =
            contains_pass(req_en, PassId::KvElasticTail) ||
            (elastic_mode_se == "on" && tbl.is_explicit_value("pass.kv.elastic_tail.borrow"));
        if (is_pass_active(candidate, PassId::KvElasticTail) || elastic_explicit_se) {
            push_hard(out_diags, "hard_conflict", "strict_exact_forbids_elastic_tail",
                      "[plan].strict_exact=true", "kv.elastic_tail=active",
                      "strict_exact forbids elastic KV tail borrowing",
                      "set kv.elastic_tail.borrow=\"off\" or strict_exact = false");
        }
        if (facts.topology.backend == BackendKind::Vulkan &&
            facts.topology.ext_caps.vulkan_fused_ops &&
            tbl.get_str("pass.moe.async_pipeline.dual_branch") == "on" &&
            (is_pass_active(candidate, PassId::MoeAsyncPipeline) ||
             tbl.is_explicit_value("pass.moe.async_pipeline.dual_branch"))) {
            push_hard(out_diags, "hard_conflict", "strict_exact_forbids_vulkan_dual_branch",
                      "[plan].strict_exact=true", "moe.async_pipeline(vulkan_fused_dual_branch)",
                      "strict_exact forbids Vulkan fused dual-branch async H2D",
                      "set moe.async_pipeline.dual_branch=\"off\" or strict_exact = false");
        }
    }

    // ------------------------------------------------------------------------
    // P2/P3: Pass x Pass and Pass x Facts conflict matrix
    // ------------------------------------------------------------------------

    const bool has_fail_closed_kv_slice = std::any_of(
        candidate.per_device_slices.begin(), candidate.per_device_slices.end(),
        [](const PerDevicePlanSlice & s) { return is_fail_closed_kv_tier_code(s.kv_tier_code); });
    if (has_fail_closed_kv_slice) {
        push_hard(out_diags, "hard_conflict", "joint_capacity_infeasible",
                  "cap.joint_solver", "kv_tier_code=fail_closed",
                  "joint capacity solver marked KV placement infeasible for current VRAM/RAM budget",
                  "reduce context length, enable KV disk spill, or release draft VRAM");
    }

    // 1. Cold/sparse tiered KV vs speculative decoding (explicit lock fail-closed vs Option-A yield
    //    vs narrowly scoped legacy entrypoint auto-spec block).
    const bool cold_or_sparse_kv = tiered_cold_requested || tiered_sparse ||
        std::any_of(candidate.per_device_slices.begin(), candidate.per_device_slices.end(),
                    [](const PerDevicePlanSlice & s) {
                        return is_lossy_cold_kv_tier_code(s.kv_tier_code) ||
                               (!s.kv_cold_dtype.empty() && s.kv_cold_dtype != "off") ||
                               s.kv_sparse_enabled;
                    });
    const std::string spec_mode = tbl.get_str("pass.spec.auto_select.mode", "off");
    const bool explicit_spec_none =
        (request.explicit_spec_type == "none" || request.explicit_spec_type == "off");
    const bool explicit_spec_active = !request.explicit_spec_type.empty() && !explicit_spec_none;
    const bool spec_locked_on = !explicit_spec_none &&
        ((spec_mode == "on" && tbl.is_explicit_value("pass.spec.auto_select.mode")) ||
         explicit_spec_active);
    const bool spec_unyielded_in_cand = is_pass_active(candidate, PassId::SpecAutoSelect);
    const bool legacy_spec_block_applicable =
        request.legacy_entrypoint_compat &&
        !explicit_spec_active &&
        !spec_unyielded_in_cand &&
        (request.meta_preset_base == "exact" ||
         tbl.get_bool("pass.cap.joint_solver.kv_auto_exact", false) ||
         kv_mode == "b2_paged" || cold_dtype != "off" || tiered_sparse);
    if (cold_or_sparse_kv && (spec_unyielded_in_cand || (spec_locked_on && !legacy_spec_block_applicable))) {
        const auto * lhs_p = tiered_cold_requested
            ? tbl.find("pass.kv.tiered_m3.cold_dtype")
            : (tiered_sparse ? tbl.find("pass.kv.tiered_m3.sparse") : tbl.find("pass.kv.tiered_m3.cold_dtype"));
        const auto * rhs_p = tbl.find("pass.spec.auto_select.mode");
        const std::string lhs_str = lhs_p ? provenance_tag(*lhs_p) : "pass.kv.tiered_m3(cold/sparse)";
        const std::string rhs_str = rhs_p
            ? (provenance_tag(*rhs_p) + (spec_locked_on ? ", yield_allowed=false" : ", unyielded_candidate"))
            : ("explicit_spec_type=\"" + request.explicit_spec_type + "\", yield_allowed=false");
        push_hard(out_diags, "hard_conflict", "conflict_kv_tiered_with_spec",
                  lhs_str, rhs_str,
                  "cold/sparse tiered KV pool cannot coexist with non-yielding speculative decoding",
                  "set [pass.spec.auto_select].mode = \"auto\" (retaining +spec.auto_select with yield_allowed=true allows Option-A yield), or disable cold KV pool");
    }
    // In non-legacy configurations, explicit speculative lock (mode="on", explicit concrete strategy,
    // or explicit --spec-type) conflicts with exact preset / strict_exact / explicit kv_auto_exact.
    const std::string spec_strategy_val = tbl.get_str("pass.spec.auto_select.strategy", "auto");
    const bool spec_strategy_explicit_concrete =
        !explicit_spec_none &&
        tbl.is_explicit_value("pass.spec.auto_select.strategy") &&
        (spec_strategy_val != "auto");
    const bool spec_auto_explicit_on =
        !explicit_spec_none &&
        ((spec_mode == "on" && tbl.is_explicit_value("pass.spec.auto_select.mode")) ||
         spec_strategy_explicit_concrete ||
         explicit_spec_active);
    const bool exact_spec_conflict_lhs =
        (request.meta_preset_base == "exact") ||
        request.strict_exact ||
        (tbl.get_bool("pass.cap.joint_solver.kv_auto_exact", false) &&
         tbl.is_explicit_value("pass.cap.joint_solver.kv_auto_exact"));
    const bool exact_blocks_explicit_spec =
        spec_auto_explicit_on && exact_spec_conflict_lhs &&
        (!request.legacy_entrypoint_compat || explicit_spec_active || spec_strategy_explicit_concrete);
    if (exact_blocks_explicit_spec) {
        const auto * rhs_p = tbl.find("pass.spec.auto_select.mode");
        const std::string lhs_str = (request.meta_preset_base == "exact")
            ? "[plan].passes=\"exact\""
            : (request.strict_exact ? "[plan].strict_exact=true" : "pass.cap.joint_solver.kv_auto_exact=true");
        std::string rhs_str;
        if (explicit_spec_active) {
            rhs_str = "explicit_spec_type=\"" + canonicalize_spec_type_token(request.explicit_spec_type) + "\"";
        } else if (spec_strategy_explicit_concrete) {
            const auto * sp = tbl.find("pass.spec.auto_select.strategy");
            rhs_str = sp ? provenance_tag(*sp) : ("pass.spec.auto_select.strategy=\"" + spec_strategy_val + "\"");
        } else {
            rhs_str = rhs_p ? provenance_tag(*rhs_p) : "pass.spec.auto_select.mode=\"on\"";
        }
        push_hard(out_diags, "hard_conflict", "conflict_exact_with_spec_auto_on",
                  lhs_str, rhs_str,
                  "explicit speculative decoding lock conflicts with exact/strict_exact precision mode",
                  "disable speculative decoding (mode=\"off\" / --spec-type none) or disable exact mode");
    }

    // 2. kv.tiered_m3 requires effective GPU flash_attn_active == true, multi-GPU layer-split + kv_unified,
    //    and scratch_gather when cold pool is active.
    const bool eff_fa_active = compute_effective_gpu_flash_attn(tbl, facts, candidate);
    if ((tiered_active || tiered_explicit) && !eff_fa_active) {
        push_hard(out_diags, "hard_conflict", "kv_tiered_requires_flash_attn",
                  "pass.kv.tiered_m3",
                  "flash_attn_active=false (backend=" + std::string(backend_kind_name(facts.topology.backend)) +
                  ", requested=" + tbl.get_str("pass.guard.device_placement.flash_attn", "auto") + ")",
                  "tiered paged KV requires effective GPU FlashAttention active",
                  "use a GPU backend with flash_attn = \"on\" or \"auto\"");
    }
    if ((tiered_active || tiered_explicit) && facts.topology.is_multi_gpu) {
        if (!facts.workload.kv_unified_requested) {
            push_hard(out_diags, "hard_conflict", "kv_tiered_multigpu_requires_kv_unified",
                      "pass.kv.tiered_m3", "workload.kv_unified_requested=false",
                      "multi-GPU tiered paged KV requires unified KV layout (--kv-unified)",
                      "enable --kv-unified or use single-GPU/L0 exact KV");
        }
        if (!facts.topology.multi_gpu_layer_split) {
            push_hard(out_diags, "hard_conflict", "kv_tiered_multigpu_requires_layer_split",
                      "pass.kv.tiered_m3", "topology.multi_gpu_layer_split=false",
                      "multi-GPU tiered paged KV requires layer-split mode",
                      "use layer split mode or disable tiered paged KV");
        }
    }
    if (tiered_cold_requested &&
        tbl.get_str("pass.kv.tiered_m3.exec", "auto") == "ext_rows" &&
        tbl.is_explicit_value("pass.kv.tiered_m3.exec")) {
        push_hard(out_diags, "hard_conflict", "kv_tiered_cold_requires_scratch_gather",
                  "pass.kv.tiered_m3.cold_dtype=\"" + cold_dtype + "\"",
                  "pass.kv.tiered_m3.exec=\"ext_rows\"",
                  "mixed cold KV pool requires scratch_gather execution path (incompatible with ext_rows)",
                  "set [pass.kv.tiered_m3].exec = \"auto\" or \"scratch_gather\"");
    }
    if ((tiered_active || tiered_explicit) &&
        tbl.get_str("pass.kv.tiered_m3.summary_dtype", "f16") == "q8_0" &&
        tbl.is_explicit_value("pass.kv.tiered_m3.summary_dtype") &&
        op_caps.supports_fa_q8_0 == TriStateCap::Unsupported) {
        push_hard(out_diags, "hard_conflict", "kv_tiered_summary_q8_unsupported",
                  "pass.kv.tiered_m3.summary_dtype=\"q8_0\"",
                  "op_caps.supports_fa_q8_0=unsupported",
                  "explicit q8_0 summary dtype requested on device without Q8_0 FlashAttention support",
                  "set summary_dtype = \"f16\"");
    }

    // 3. kv.streaming_qsa (Class 3 specialized pass)
    if (!request.entry_pass.empty() && !is_registered_entry_pass(request.entry_pass)) {
        push_hard(out_diags, "hard_conflict", "unknown_entry_pass",
                  "[plan].entry_pass=\"" + request.entry_pass + "\"",
                  "builtin_entry_passes=[entry.auto,entry.manual]",
                  "unrecognized [plan].entry_pass value; custom entry pass implementations are not registered",
                  "use \"entry.auto\" or \"entry.manual\"");
    }

    const std::string qsa_mode = tbl.get_str("pass.kv.streaming_qsa.mode", "off");
    const bool qsa_explicit = contains_pass(req_en, PassId::KvStreamingQsa) ||
                              (qsa_mode == "on" && tbl.is_explicit_value("pass.kv.streaming_qsa.mode"));
    const bool qsa_active = is_pass_active(candidate, PassId::KvStreamingQsa);
    const bool qsa_pred_ok = kv_streaming_qsa_activation_predicate(facts);

    if ((qsa_explicit || qsa_active) && !qsa_pred_ok) {
        push_hard(out_diags, "hard_conflict", "class3_predicate_unmet_kv_streaming_qsa",
                  "pass.kv.streaming_qsa",
                  "model.attn_topology!=native_sparse_qsa || !has_kv_rows_native",
                  "Class 3 specialized pass kv.streaming_qsa requires a native sparse QSA architecture with kv_rows support",
                  "remove +kv.streaming_qsa / set mode = \"off\" for non-QSA models");
    } else if (qsa_explicit || qsa_active) {
        if (!is_streaming_qsa_scope_admitted(facts, eff_fa_active)) {
            push_hard(out_diags, "hard_conflict", "kv_streaming_qsa_scope_unmet",
                      "pass.kv.streaming_qsa", "topology/workload/kv_offload/stream_layout",
                      "kv.streaming_qsa requires single non-UMA GPU, GPU KV offload, effective flash_attn=on, no hybrid dense/SWA layers, and single KV stream (n_parallel<=1 or kv_unified=true)",
                      "disable kv.streaming_qsa, enable --kv-unified for multi-slot, or adjust topology/flash_attn");
        }
    }

    // 3a. Multi-slot & cross-ubatch recurrent speculative rollback boundary verification.
    if (candidate.chosen_draft_source != DraftSourceKind::None &&
        facts.model.recurrent_rollback_caps.has_recurrent_layers) {
        const std::uint32_t strat_def_max =
            (candidate.planned_spec_strategy == "draft-mtp") ? 2u :
            ((candidate.planned_spec_strategy == "chained_mtp" || candidate.planned_spec_strategy == "ngram-mod") ? 8u : 15u);
        const std::uint32_t raw_req_max = (facts.workload.requested_spec_draft_max > 0u)
            ? facts.workload.requested_spec_draft_max
            : strat_def_max;
        const std::uint32_t eff_draft_max = (candidate.planned_recurrent_max_draft > 0u)
            ? std::min(raw_req_max, candidate.planned_recurrent_max_draft)
            : raw_req_max;
        const bool requires_cross_ub =
            (facts.workload.n_ubatch > 0u) && ((1u + eff_draft_max) > facts.workload.n_ubatch);
        auto eff_rcaps = facts.model.recurrent_rollback_caps;
        if (!facts.model.has_explicit_recurrent_rollback_caps &&
            eff_rcaps.has_recurrent_layers && eff_rcaps.max_reject_depth == 0u &&
            (candidate.chosen_draft_source == DraftSourceKind::BuiltinMtp ||
             candidate.chosen_spec_kind.find("draft-mtp") != std::string::npos ||
             candidate.chosen_spec_kind.find("draft-eagle3") != std::string::npos)) {
            const std::string & arch = facts.gguf_arch_tag;
            const bool arch_uses_replay =
                (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" ||
                 arch == "clovermoe" || arch == "kimi-k3" || arch == "kimi-k31" ||
                 arch == "glm5-next" || arch == "bailingmoe3" || arch == "raon1-mini");
            if (arch_uses_replay) {
                eff_rcaps.supports_replay_rollback = true;
                eff_rcaps.max_reject_depth = (facts.workload.requested_spec_draft_max > 0u)
                    ? facts.workload.requested_spec_draft_max
                    : 2u;
            }
        }
        const auto rb_dec = evaluate_recurrent_spec_rollback_boundary(
            eff_rcaps, eff_draft_max, requires_cross_ub, facts.workload.n_parallel > 1u);
        if (rb_dec.action == RecurrentRollbackAction::DisableSpec) {
            push_hard(out_diags, "hard_conflict", "recurrent_rollback_boundary_exceeded",
                      "spec=" + candidate.chosen_spec_kind, rb_dec.reason,
                      "recurrent state rollback capabilities cannot safely support speculative rejection for this configuration",
                      "enable recurrent snapshot/replay rollback (n_rs_seq > 0) or disable speculative decoding");
        }
    }

    // 3b. Direct C API entrypoint does not orchestrate external/MTP/ngram speculative contexts.
    if (facts.workload.entrypoint == EntrypointKind::DirectCApi &&
        (candidate.chosen_draft_source != DraftSourceKind::None ||
         (spec_locked_on && !legacy_spec_block_applicable))) {
        push_hard(out_diags, "hard_conflict", "direct_capi_spec_unsupported",
                  "entrypoint=direct_c_api",
                  candidate.chosen_spec_kind.empty() ? "spec_locked_on" : candidate.chosen_spec_kind,
                  "Direct C API context initialization does not orchestrate speculative draft contexts",
                  "disable speculative decoding or use llama-server / llama-cli entrypoint");
    }

    // 4. kv.streaming_qsa mutual exclusions
    if ((qsa_active || qsa_explicit) && (tiered_active || tiered_explicit)) {
        push_hard(out_diags, "hard_conflict", "conflict_kv_tiered_with_streaming_qsa",
                  "pass.kv.tiered_m3", "pass.kv.streaming_qsa",
                  "kv.tiered_m3 and kv.streaming_qsa are mutually exclusive paged KV systems",
                  "enable at most one paged KV subsystem");
    }

    // 5. kv.warm_cache requires active L3 (q3_ppr) or L4 (q2_ppr) host cold pool; conflicts with L0/L2/streaming_qsa
    const std::string warm_pages_lit = tbl.get_str("pass.kv.warm_cache.pages", "0");
    const bool warm_explicit = contains_pass(req_en, PassId::KvWarmCache) ||
                               (tbl.is_explicit_value("pass.kv.warm_cache.pages") &&
                                warm_pages_lit != "0" && warm_pages_lit != "off");
    const bool warm_active = is_pass_active(candidate, PassId::KvWarmCache);
    const bool has_l3_or_l4 = (cold_dtype == "q3_ppr" || cold_dtype == "q2_ppr") ||
        std::any_of(candidate.per_device_slices.begin(), candidate.per_device_slices.end(),
                    [](const PerDevicePlanSlice & s) { return is_host_cold_kv_tier_code(s.kv_tier_code); });
    if (warm_explicit || warm_active) {
        if (qsa_active || qsa_explicit) {
            push_hard(out_diags, "hard_conflict", "conflict_kv_streaming_qsa_exclusive",
                      "pass.kv.warm_cache", "pass.kv.streaming_qsa",
                      "kv.warm_cache cannot coexist with kv.streaming_qsa",
                      "disable kv.warm_cache when using kv.streaming_qsa");
        } else if (!tiered_active || !has_l3_or_l4) {
            push_hard(out_diags, "hard_conflict", "kv_warm_cache_requires_l3_l4",
                      "pass.kv.warm_cache", "kv_tier=" + (tiered_active ? cold_dtype : std::string("L0")),
                      "kv.warm_cache requires active kv.tiered_m3 in L3 (q3_ppr) or L4 (q2_ppr)",
                      "set kv.tiered_m3.cold_dtype = \"q3_ppr\" or disable kv.warm_cache");
        }
        const std::string wd = tbl.get_str("pass.kv.warm_cache.dtype", "auto");
        if (wd == "quant_ext" && tbl.is_explicit_value("pass.kv.warm_cache.dtype") &&
            !backend_has_kv_quant_warm_ext(facts.topology.backend, facts.topology.ext_caps)) {
            push_hard(out_diags, "hard_conflict", "kv_warm_quant_ext_missing",
                      "pass.kv.warm_cache.dtype=\"quant_ext\"", "ext_caps.kv_quant_warm=false",
                      "quant_ext warm cache requires compile-time backend kv_quant_warm extension",
                      "use dtype=\"auto\" or \"f16\" or rebuild with backend kv_quant_warm extension");
        }
    }

    // 6. kv.disk_spill
    const std::string spill_dir = tbl.get_str("pass.kv.disk_spill.dir", "");
    const std::uint64_t spill_budget = tbl.get_u64_bytes("pass.kv.disk_spill.budget", 4ULL * kGiB);
    const bool spill_explicit = contains_pass(req_en, PassId::KvDiskSpill);
    if (spill_explicit && spill_dir.empty()) {
        push_hard(out_diags, "hard_conflict", "kv_disk_spill_missing_dir",
                  "+kv.disk_spill", "pass.kv.disk_spill.dir=\"\"",
                  "explicitly activating kv.disk_spill requires a non-empty directory path",
                  "set [pass.kv.disk_spill].dir = '/path/to/spill'");
    }
    if (!spill_dir.empty() && spill_budget < 16ULL * kMiB) {
        push_hard(out_diags, "hard_conflict", "kv_disk_spill_budget_too_small",
                  "pass.kv.disk_spill.budget=" + std::to_string(spill_budget), "min_budget=16MiB",
                  "kv.disk_spill budget must be at least 16 MiB",
                  "increase [pass.kv.disk_spill].budget to at least \"16MiB\"");
    }
    const std::uint64_t kv_ram_budget = tbl.get_u64_bytes("pass.cap.joint_solver.kv_ram_budget", 0ULL);
    const bool tier3_spill = !spill_dir.empty() && tiered_active && has_l3_or_l4 && kv_ram_budget > 0ULL;
    if (tier3_spill && (qsa_active || qsa_explicit)) {
        push_hard(out_diags, "hard_conflict", "conflict_kv_disk_spill_tier3_with_streaming_qsa",
                  "pass.kv.disk_spill(tier3)", "pass.kv.streaming_qsa",
                  "Tier 3 cold KV disk swap cannot coexist with kv.streaming_qsa",
                  "disable Tier 3 swap or kv.streaming_qsa");
    }
    if (is_pass_active(candidate, PassId::KvDiskSpill) &&
        tbl.get_str("pass.kv.disk_spill.direct_io", "off") == "on" &&
        tbl.is_explicit_value("pass.kv.disk_spill.direct_io") &&
        facts.host.kv_o_direct_cap == TriStateCap::Unsupported) {
        push_hard(out_diags, "hard_conflict", "kv_direct_io_unsupported",
                  "pass.kv.disk_spill.direct_io=\"on\"", "host.kv_o_direct_cap=unsupported",
                  "explicit KV disk spill direct I/O requested where O_DIRECT is unsupported",
                  "set [pass.kv.disk_spill].direct_io = \"off\" or \"auto\"");
    }

    // 7. kv.elastic_tail requires active moe.paged_pool (paged_layers > 0) + exact L0 KV,
    //    and preserves SWA, v_trans (!flash_attn), and non-unified multi-stream restrictions.
    const std::string elastic_borrow = tbl.get_str("pass.kv.elastic_tail.borrow", "off");
    const bool elastic_explicit = contains_pass(req_en, PassId::KvElasticTail) ||
                                  (elastic_borrow == "on" && tbl.is_explicit_value("pass.kv.elastic_tail.borrow"));
    const bool elastic_active = is_pass_active(candidate, PassId::KvElasticTail);
    const bool elastic_fa_active =
        (tbl.get_str("pass.guard.device_placement.flash_attn", "auto") != "off") &&
        (facts.topology.backend != BackendKind::Cpu);
    if (elastic_explicit || elastic_active) {
        if (cold_or_sparse_kv || qsa_active || qsa_explicit) {
            push_hard(out_diags, "hard_conflict", "conflict_kv_elastic_tail_requires_l0_paged",
                      "pass.kv.elastic_tail", "non-L0/streaming KV",
                      "kv.elastic_tail requires exact L0 KV and conflicts with tiered cold/sparse or streaming QSA KV",
                      "set kv.elastic_tail.borrow = \"off\" or keep exact L0 KV");
        } else if (candidate.paged_layers == 0u || !is_pass_active(candidate, PassId::MoePagedPool)) {
            push_hard(out_diags, "hard_conflict", "conflict_kv_elastic_tail_requires_l0_paged",
                      "pass.kv.elastic_tail", "paged_layers=0",
                      "kv.elastic_tail requires active MoE paged layers (paged_layers > 0)",
                      "set kv.elastic_tail.borrow = \"auto\" or \"off\" for non-paged models");
        } else if (facts.model.n_layer_kv_swa > 0u) {
            push_hard(out_diags, "hard_conflict", "conflict_kv_elastic_tail_incompatible_swa",
                      "pass.kv.elastic_tail", "n_layer_kv_swa=" + std::to_string(facts.model.n_layer_kv_swa),
                      "kv.elastic_tail is incompatible with sliding-window attention (SWA) KV layouts",
                      "set kv.elastic_tail.borrow = \"off\" for SWA models");
        } else if (!elastic_fa_active) {
            push_hard(out_diags, "hard_conflict", "conflict_kv_elastic_tail_incompatible_v_trans",
                      "pass.kv.elastic_tail", "v_trans=true(flash_attn=off)",
                      "kv.elastic_tail requires non-transposed V cache (FlashAttention active)",
                      "enable FlashAttention or set kv.elastic_tail.borrow = \"off\"");
        } else if (facts.workload.n_parallel > 1u && !facts.workload.kv_unified_requested) {
            push_hard(out_diags, "hard_conflict", "conflict_kv_elastic_tail_incompatible_multi_stream",
                      "pass.kv.elastic_tail", "n_parallel=" + std::to_string(facts.workload.n_parallel) + ",kv_unified=false",
                      "kv.elastic_tail is incompatible with non-unified multi-stream KV layouts",
                      "enable kv_unified or set kv.elastic_tail.borrow = \"off\"");
        }
    }

    // 7b. Cross-resource shared-pool staging arbitration between moe.async_pipeline and kv.streaming_qsa.
    {
        std::vector<ConflictDiagnostic> arb_bdiags;
        const std::vector<PoolBudgetResult> arb_pbudgets = !candidate.pool_budgets.empty()
            ? candidate.pool_budgets
            : resolve_all_pool_budgets(request, facts, nullptr, arb_bdiags);
        const auto arb = arbitrate_async_pipeline_and_streaming_qsa_staging(
            request, facts, candidate, arb_pbudgets);
        if (!arb.allowed) {
            push_hard(out_diags, "hard_conflict", arb.diagnostic_code,
                      arb.streaming_minimum_exceeded ? "pass.kv.streaming_qsa"
                                                     : "pass.moe.async_pipeline(h2d=on)",
                      "shared_pool_headroom",
                      arb.reason,
                      arb.streaming_minimum_exceeded
                          ? "reduce context/CS size or disable kv.streaming_qsa so minimum staging fits in shared pool"
                          : "set moe.async_pipeline.h2d = \"auto\" or \"off\" so kv.streaming_qsa staging fits in shared pool");
        } else if (arb.yield_async_h2d) {
            push_advisory(out_diags, "advisory_warn", arb.diagnostic_code,
                          "pass.moe.async_pipeline", "pass.kv.streaming_qsa",
                          arb.reason,
                          "moe.async_pipeline H2D staging yielded automatically");
        }
    }

    // 8. moe.paged_pool, moe.vram_policy, moe.async_pipeline prerequisite enforcement
    const bool paged_active = is_pass_active(candidate, PassId::MoePagedPool);
    if (contains_pass(req_en, PassId::MoePagedPool) && (!facts.model.is_moe || !facts.topology.ppr_experts_enabled)) {
        push_hard(out_diags, "hard_conflict", "moe_paged_pool_requires_moe",
                  "+moe.paged_pool", "model.is_moe/ppr_experts_enabled=false",
                  "moe.paged_pool requires a MoE model with on-demand expert paging enabled",
                  "remove +moe.paged_pool for dense or non-paged workloads");
    }
    if (contains_pass(req_en, PassId::MoeVramPolicy) && !paged_active) {
        push_hard(out_diags, "hard_conflict", "moe_vram_policy_requires_paged_pool",
                  "+moe.vram_policy", "moe.paged_pool=inactive",
                  "explicit +moe.vram_policy requires active moe.paged_pool",
                  "enable moe.paged_pool or remove +moe.vram_policy");
    }
    if (contains_pass(req_en, PassId::MoeAsyncPipeline) && !paged_active) {
        push_hard(out_diags, "hard_conflict", "moe_async_pipeline_requires_paged_pool",
                  "+moe.async_pipeline", "moe.paged_pool=inactive",
                  "explicit +moe.async_pipeline requires active moe.paged_pool",
                  "enable moe.paged_pool or remove +moe.async_pipeline");
    }

    // 9. moe.cold_cpu (explicit always_on allowed on Type A w/ paged + HS + supported expert types;
    //    auto requires Type C + residency threshold + supported expert types)
    const std::string cold_mode = tbl.get_str("pass.moe.cold_cpu.mode", "off");
    const bool cold_explicit = contains_pass(req_en, PassId::MoeColdCpu) ||
                               (cold_mode == "on" && tbl.is_explicit_value("pass.moe.cold_cpu.mode"));
    const bool cold_active = is_pass_active(candidate, PassId::MoeColdCpu);
    if (cold_explicit || cold_active) {
        const bool is_uma_or_cpu =
            (candidate.derived_env_class == PolicyEnvClass::TypeB_StrongUMA ||
             candidate.derived_env_class == PolicyEnvClass::TypeB_MobileUMA ||
             candidate.derived_env_class == PolicyEnvClass::CpuFallback ||
             facts.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
             facts.topology.physical_topology == PhysicalTopology::WeakIgpu ||
             facts.topology.physical_topology == PhysicalTopology::CpuOnly);
        if (is_uma_or_cpu) {
            push_hard(out_diags, "hard_conflict", "conflict_cold_cpu_on_uma_or_cpu",
                      "pass.moe.cold_cpu", "topology=" + std::string(physical_topology_name(facts.topology.physical_topology)),
                      "moe.cold_cpu is forbidden on UMA, weak iGPU, and CPU-only topologies",
                      "set [pass.moe.cold_cpu].mode = \"off\" or remove +moe.cold_cpu");
        } else if (!paged_active || candidate.paged_layers == 0u || !tbl.host_hs_usable) {
            push_hard(out_diags, "hard_conflict", "cold_cpu_requires_paged_layers",
                      "pass.moe.cold_cpu",
                      "paged_layers=" + std::to_string(candidate.paged_layers) +
                      ", host_hs_usable=" + (tbl.host_hs_usable ? "true" : "false"),
                      "moe.cold_cpu requires active moe.paged_pool (paged_layers > 0) and usable Host HS memory",
                      "set [pass.moe.cold_cpu].mode = \"auto\" or \"off\"");
        } else if (!cold_cpu_model_traits_compatible(facts.model)) {
            push_hard(out_diags, "hard_conflict", "cold_cpu_incompatible_model_traits",
                      "pass.moe.cold_cpu", "model.traits(non_silu/ungated/bias/bf16_mmid)",
                      "moe.cold_cpu requires standard SiLU, gated layout, no expert bias, and no BF16 mmid down",
                      "set [pass.moe.cold_cpu].mode = \"off\" for this model architecture");
        } else if (!cold_cpu_expert_types_supported(facts.model.expert_quant_mask)) {
            push_hard(out_diags, "hard_conflict", "cold_cpu_unsupported_expert_type",
                      "pass.moe.cold_cpu", "model.expert_quant_mask",
                      "moe.cold_cpu CPU executor does not support one or more paged expert quantization types",
                      "set [pass.moe.cold_cpu].mode = \"off\" or use CPU-supported expert block types");
        }
    }

    // 10. moe.async_pipeline(h2d / dual_branch) hard-lock capability enforcement
    {
        const std::string h2d_req = tbl.get_str("pass.moe.async_pipeline.h2d", "auto");
        const bool h2d_explicit_on =
            (h2d_req == "on" && tbl.is_explicit_value("pass.moe.async_pipeline.h2d"));
        const std::string dual_branch = tbl.get_str("pass.moe.async_pipeline.dual_branch", "auto");
        const bool dual_explicit =
            (dual_branch == "on" && tbl.is_explicit_value("pass.moe.async_pipeline.dual_branch"));
        const bool traits_ok = !facts.model.has_expert_bias && !facts.model.has_mmid_down_bf16;
        const bool is_type_c_paged =
            paged_active && (candidate.paged_layers > 0u) &&
            (candidate.derived_env_class == PolicyEnvClass::TypeC ||
             (candidate.derived_env_class == PolicyEnvClass::TypeA &&
              facts.topology.physical_topology == PhysicalTopology::DiscreteGpu));
        const AsyncTransferCapabilitySplit val_split = evaluate_async_transfer_capability_split(
            facts.topology.backend, facts.topology.ext_caps, is_type_c_paged, traits_ok);
        if (h2d_explicit_on && !val_split.async_h2d_eligible) {
            const bool backend_has_ext_provider =
                (facts.topology.backend == BackendKind::Hip ||
                 facts.topology.backend == BackendKind::Cuda ||
                 facts.topology.backend == BackendKind::Vulkan);
            const bool rebuild_can_fix = is_type_c_paged && backend_has_ext_provider && !val_split.has_backend_async_h2d;
            push_hard(out_diags, "hard_conflict",
                      rebuild_can_fix ? "capability_missing_g6_rebuild_required" : "capability_device_inapplicable",
                      "pass.moe.async_pipeline.h2d=\"on\"",
                      val_split.reason,
                      "explicit async H2D transfer is unavailable (" + val_split.reason + ")",
                      rebuild_can_fix
                          ? "rebuild with backend async_h2d extension or set h2d = \"auto\" / \"off\""
                          : "set pass.moe.async_pipeline.h2d = \"auto\" or \"off\" for this device/workload");
        }
        if (dual_explicit && !val_split.dual_branch_eligible) {
            push_hard(out_diags, "hard_conflict", "async_dual_branch_unsupported",
                      "pass.moe.async_pipeline.dual_branch=\"on\"",
                      "ext_caps.async_h2d/type_c/model_traits",
                      "dual-branch async H2D requires Type C paged MoE, backend async_h2d extension, and compatible traits",
                      "set dual_branch = \"auto\" or \"off\"");
        }
    }

    // 10b. backend.kernel_tuning (manual-only, G4) capability validation
    {
        const auto & ec = facts.topology.ext_caps;
        const BackendKind be = facts.topology.backend;

        const std::string hip_mode = tbl.get_str("pass.backend.kernel_tuning.hip_rdna3_mmvq_mode", "auto");
        if (hip_mode == "tuned" && tbl.is_explicit_value("pass.backend.kernel_tuning.hip_rdna3_mmvq_mode")) {
            if (be != BackendKind::Hip) {
                push_hard(out_diags, "hard_conflict", "capability_device_inapplicable",
                          "pass.backend.kernel_tuning.hip_rdna3_mmvq_mode=\"tuned\"",
                          std::string("topology.backend=") + backend_kind_name(be),
                          "explicit hip_rdna3_mmvq_mode=\"tuned\" requires the ROCm HIP backend",
                          "remove hip_rdna3_mmvq_mode=\"tuned\" or set it to \"auto\" on non-HIP targets");
            } else if (!ec.hip_rdna3_mmvq || ec.hip_rdna3_mmvq_abi < 2u) {
                push_hard(out_diags, "hard_conflict", "capability_missing_g6_rebuild_required",
                          "pass.backend.kernel_tuning.hip_rdna3_mmvq_mode=\"tuned\"",
                          "ext_caps.hip_rdna3_mmvq(abi>=2)",
                          "explicit hip_rdna3_mmvq_mode=\"tuned\" requires hip:rdna3_mmvq ABI >= 2 compiled into binary",
                          "rebuild with PPR_GGML_EXT=default (or include hip:rdna3_mmvq) or set hip_rdna3_mmvq_mode = \"auto\"");
            } else {
                bool any_known_arch = false;
                bool any_rdna3 = false;
                for (const auto & d : facts.topology.devices) {
                    if (!d.gpu_arch.empty()) {
                        any_known_arch = true;
                        if (d.gpu_arch.rfind("gfx11", 0u) == 0u) {
                            any_rdna3 = true;
                        }
                    }
                }
                if (any_known_arch && !any_rdna3) {
                    push_hard(out_diags, "hard_conflict", "capability_device_inapplicable",
                              "pass.backend.kernel_tuning.hip_rdna3_mmvq_mode=\"tuned\"",
                              "topology.devices.gpu_arch!=gfx11*",
                              "explicit hip_rdna3_mmvq_mode=\"tuned\" is inapplicable to non-RDNA3 HIP devices",
                              "set hip_rdna3_mmvq_mode = \"auto\" or \"standard\" on non-RDNA3 HIP devices");
                }
            }
        }

        const std::string vk_ink = tbl.get_str("pass.backend.kernel_tuning.vk_inkling2_fusion", "auto");
        if (vk_ink == "on" && tbl.is_explicit_value("pass.backend.kernel_tuning.vk_inkling2_fusion")) {
            if (be != BackendKind::Vulkan) {
                push_hard(out_diags, "hard_conflict", "capability_device_inapplicable",
                          "pass.backend.kernel_tuning.vk_inkling2_fusion=\"on\"",
                          std::string("topology.backend=") + backend_kind_name(be),
                          "explicit vk_inkling2_fusion=\"on\" requires the Vulkan backend",
                          "remove vk_inkling2_fusion=\"on\" or set it to \"auto\" on non-Vulkan targets");
            } else if (!ec.vulkan_fused_ops || ec.vulkan_fused_ops_abi < 2u) {
                push_hard(out_diags, "hard_conflict", "capability_missing_g6_rebuild_required",
                          "pass.backend.kernel_tuning.vk_inkling2_fusion=\"on\"",
                          "ext_caps.vulkan_fused_ops(abi>=2)",
                          "explicit vk_inkling2_fusion=\"on\" requires vulkan:inkling2_fusion ABI >= 2 compiled into binary",
                          "rebuild with PPR_GGML_EXT=default (or include vulkan:inkling2_fusion) or set vk_inkling2_fusion = \"auto\"");
            }
        }

        const std::string vk_mmid = tbl.get_str("pass.backend.kernel_tuning.vk_mmid_small_batch", "auto");
        if (vk_mmid == "on" && tbl.is_explicit_value("pass.backend.kernel_tuning.vk_mmid_small_batch")) {
            if (be != BackendKind::Vulkan) {
                push_hard(out_diags, "hard_conflict", "capability_device_inapplicable",
                          "pass.backend.kernel_tuning.vk_mmid_small_batch=\"on\"",
                          std::string("topology.backend=") + backend_kind_name(be),
                          "explicit vk_mmid_small_batch=\"on\" requires the Vulkan backend",
                          "remove vk_mmid_small_batch=\"on\" or set it to \"auto\" on non-Vulkan targets");
            } else if (!ec.vulkan_mmid_small_batch || ec.vulkan_mmid_small_batch_abi < 2u) {
                push_hard(out_diags, "hard_conflict", "capability_missing_g6_rebuild_required",
                          "pass.backend.kernel_tuning.vk_mmid_small_batch=\"on\"",
                          "ext_caps.vulkan_mmid_small_batch(abi>=2)",
                          "explicit vk_mmid_small_batch=\"on\" requires vulkan:mmid_small_batch ABI >= 2 compiled into binary",
                          "rebuild with PPR_GGML_EXT=default (or include vulkan:mmid_small_batch) or set vk_mmid_small_batch = \"auto\"");
            }
        }
    }

    // 11. io.storage_engine checks (io_uring, direct_io, direct_slots)
    const std::string io_eng = tbl.get_str("pass.io.storage_engine.io_engine", "pread");
    const std::string dio = tbl.get_str("pass.io.storage_engine.direct_io", "off");
    const std::int64_t direct_slots = tbl.get_i64("pass.io.storage_engine.io_uring_direct_slots", 0);
    if (io_eng == "io_uring" && tbl.is_explicit_value("pass.io.storage_engine.io_engine")) {
        if (facts.host.io_uring_cap == TriStateCap::Unsupported) {
            push_hard(out_diags, "hard_conflict", "io_uring_unsupported",
                      "pass.io.storage_engine.io_engine=\"io_uring\"", "host.io_uring_cap=unsupported",
                      "explicit io_uring requested on a host where io_uring is unsupported",
                      "set io_engine = \"auto\" or \"pread\"");
        } else if (facts.host.io_uring_cap == TriStateCap::Unknown && facts.stage == ProbeStage::PostLoad) {
            push_hard(out_diags, "hard_conflict", "io_uring_unverified",
                      "pass.io.storage_engine.io_engine=\"io_uring\"", "host.io_uring_cap=unknown",
                      "explicit io_uring cannot be enabled without verified Supported host capability",
                      "set io_engine = \"auto\" or \"pread\"");
        }
    }
    if ((dio == "on" || dio == "prefill") && tbl.is_explicit_value("pass.io.storage_engine.direct_io")) {
        if (facts.host.model_o_direct_cap == TriStateCap::Unsupported) {
            push_hard(out_diags, "hard_conflict", "direct_io_unsupported",
                      "pass.io.storage_engine.direct_io=\"" + dio + "\"", "host.model_o_direct_cap=unsupported",
                      "explicit direct I/O requested on storage where O_DIRECT is unsupported",
                      "set direct_io = \"off\" or \"auto\"");
        } else if (facts.host.model_o_direct_cap == TriStateCap::Unknown && facts.stage == ProbeStage::PostLoad) {
            push_hard(out_diags, "hard_conflict", "direct_io_unverified",
                      "pass.io.storage_engine.direct_io=\"" + dio + "\"", "host.model_o_direct_cap=unknown",
                      "explicit direct I/O cannot be enabled without verified Supported O_DIRECT capability",
                      "set direct_io = \"off\" or \"auto\"");
        }
    }
    if (direct_slots > 0 && (io_eng == "pread" || dio == "off")) {
        push_hard(out_diags, "hard_conflict", "direct_slots_requires_io_uring_and_direct_io",
                  "pass.io.storage_engine.io_uring_direct_slots=" + std::to_string(direct_slots),
                  "io_engine=" + io_eng + ", direct_io=" + dio,
                  "io_uring_direct_slots requires io_uring/auto and direct_io enabled",
                  "enable io_uring + direct_io or omit io_uring_direct_slots");
    }

    // 12. spec.runtime_control requires active speculation
    const bool has_active_spec = !candidate.chosen_spec_kind.empty();
    if (contains_pass(req_en, PassId::SpecRuntimeControl) && !has_active_spec) {
        push_hard(out_diags, "hard_conflict", "spec_runtime_control_requires_active_spec",
                  "+spec.runtime_control", "chosen_spec_kind=\"\"",
                  "explicit +spec.runtime_control requires active speculative decoding",
                  "enable spec.auto_select / --spec-type or remove +spec.runtime_control");
    }

    // 13. sched.slot_batching requires n_parallel > 1
    if (contains_pass(req_en, PassId::SchedSlotBatching) && facts.workload.n_parallel <= 1u) {
        push_hard(out_diags, "hard_conflict", "sched_slot_batching_requires_multi_slot",
                  "+sched.slot_batching", "workload.n_parallel=" + std::to_string(facts.workload.n_parallel),
                  "explicit +sched.slot_batching requires n_parallel > 1",
                  "increase --parallel > 1 or remove +sched.slot_batching");
    }

    // 14. kv_unified layout advisor (AdvisoryWarn only; NEVER mutates user -kvu setting!)
    if (facts.model.has_bias_indexed &&
        op_caps.supports_fa_scan_mask_bias_indexed == TriStateCap::Unsupported &&
        facts.workload.n_parallel > 1u &&
        facts.workload.kv_unified_requested) {
        push_advisory(out_diags, "advisory_warn", "advisory_kv_unified_bias_indexed_scan_amplification",
                      "workload.kv_unified_requested=true",
                      "model.has_bias_indexed && supports_fa_scan_mask_bias_indexed=unsupported",
                      "unified KV with multi-slot bias-indexed attention without scan_mask support causes N-way KV scan bandwidth amplification",
                      "consider disabling --kv-unified for multi-slot serving or enabling backend fattn_bias_scan_mask extension");
    }
    if (facts.model.has_kv_rows_native &&
        op_caps.supports_fa_kv_rows == TriStateCap::Supported &&
        !facts.workload.kv_unified_requested) {
        push_advisory(out_diags, "advisory_warn", "advisory_recommend_kv_unified_for_kv_rows",
                      "workload.kv_unified_requested=false",
                      "model.has_kv_rows_native && supports_fa_kv_rows=supported",
                      "native kv_rows FlashAttention is supported on this device; --kv-unified is recommended",
                      "consider enabling --kv-unified");
    }

    // ------------------------------------------------------------------------
    // P5: Orphan [pass.<id>] tuning check (only truly unconsumed fields)
    // ------------------------------------------------------------------------
    std::set<std::string> consumed_set(candidate.consumed_planning_keys.begin(),
                                       candidate.consumed_planning_keys.end());
    std::vector<std::string> sorted_req_keys;
    sorted_req_keys.reserve(request.field_intents.size());
    for (const auto & kv : request.field_intents) {
        sorted_req_keys.push_back(kv.first);
    }
    std::sort(sorted_req_keys.begin(), sorted_req_keys.end());

    constexpr std::string_view kPassPrefix = "pass.";
    for (const auto & qk : sorted_req_keys) {
        const auto & prov = request.field_intents.at(qk);
        if (prov.intent_state == ValueIntentState::Unset || !is_user_explicit_source(prov.source)) {
            continue;
        }
        if (qk.size() <= kPassPrefix.size() || qk.compare(0u, kPassPrefix.size(), kPassPrefix) != 0) {
            continue;
        }
        const std::size_t last_dot = qk.rfind('.');
        if (last_dot == std::string::npos || last_dot <= kPassPrefix.size()) {
            continue;
        }
        const std::string_view pname(qk.data() + kPassPrefix.size(), last_dot - kPassPrefix.size());
        const std::string_view pkey(qk.data() + last_dot + 1u, qk.size() - last_dot - 1u);
        const auto pid = parse_pass_id(pname);
        if (!pid.has_value()) {
            continue;
        }
        if (is_pass_active(candidate, *pid)) {
            continue;
        }
        if (consumed_set.count(qk) > 0u) {
            continue;
        }
        const PassParamSchema * schema = find_pass_param_schema(*pid, pkey);
        if (schema && schema->deprecated_warn_ignore) {
            continue;
        }
        if (is_benign_off_control_key(pname, pkey, prov.resolved_literal)) {
            continue;
        }
        if (!contains_pass(req_dis, *pid) &&
            is_planning_auto_control_key(pname, pkey, prov.resolved_literal)) {
            // Auto-mode control keys actively participate in pruning/Option-A yield decisions.
            continue;
        }
        if (const auto * eff_p = tbl.find(qk)) {
            if (eff_p->reason.rfind("suppressed_by_", 0u) == 0u ||
                eff_p->reason.rfind("forced_off_by_", 0u) == 0u) {
                continue;
            }
        }
        if (request.strict_tuning) {
            push_hard(out_diags, "orphan_tuning_error", "orphan_tuning_error",
                      provenance_tag(prov),
                      "pass." + std::string(pname) + "=inactive",
                      "tuning parameter configured for inactive pass under strict_tuning=true",
                      "activate +" + std::string(pname) + ", remove the unused parameter, or set strict_tuning = false");
        } else {
            push_advisory(out_diags, "orphan_tuning_warn", "orphan_tuning_warn",
                          provenance_tag(prov),
                          "pass." + std::string(pname) + "=inactive",
                          "tuning parameter configured for inactive pass (ignored)",
                          "remove unused parameter or activate +" + std::string(pname));
        }
    }

    // Final hard-lock satisfaction verification: ensure no solver or bypass step silently
    // violated an explicit user hard lock on Streaming KV or speculative decoding.
    if (qsa_explicit && !contains_pass(req_dis, PassId::KvStreamingQsa) &&
        (!qsa_active || !candidate.planned_kv_streaming_enabled || candidate.planned_kv_path != "streaming_qsa")) {
        push_hard(out_diags, "hard_conflict",
                  candidate.planned_streaming_fits_in_cs_bypass
                      ? "locked_streaming_fits_in_cs_bypass"
                      : "locked_streaming_not_satisfied",
                  "pass.kv.streaming_qsa(explicit_on)",
                  "planned_kv_path=" + (candidate.planned_kv_path.empty() ? std::string("dense_l0") : candidate.planned_kv_path),
                  "explicitly locked kv.streaming_qsa was not active in the resolved candidate",
                  "adjust cs_tokens/cs_ratio or context length, or set mode = \"auto\" to allow fits_in_cs bypass");
    }
    const bool spec_disabled_by_same_or_higher =
        contains_pass(req_dis, PassId::SpecAutoSelect) &&
        !(explicit_spec_active && is_spec_disable_strictly_lower_than_cli(request));
    if ((spec_locked_on || spec_strategy_explicit_concrete) &&
        !legacy_spec_block_applicable && !spec_disabled_by_same_or_higher) {
        if (!spec_unyielded_in_cand || candidate.chosen_draft_source == DraftSourceKind::None) {
            push_hard(out_diags, "hard_conflict", "locked_spec_not_satisfied",
                      "pass.spec.auto_select(explicit_lock)",
                      "chosen_draft_source=none",
                      "explicitly locked speculative decoding was silently disabled in the resolved candidate",
                      "use mode = \"auto\" to permit yielding, or satisfy speculative prerequisites");
        } else if (spec_strategy_explicit_concrete &&
                   !candidate.planned_spec_strategy.empty() &&
                   candidate.planned_spec_strategy != spec_strategy_val) {
            push_hard(out_diags, "hard_conflict", "locked_spec_strategy_not_satisfied",
                      "pass.spec.auto_select.strategy=\"" + spec_strategy_val + "\"",
                      "planned_spec_strategy=\"" + candidate.planned_spec_strategy + "\"",
                      "explicitly locked speculative strategy was altered in the resolved candidate",
                      "set strategy = \"auto\" or satisfy the locked speculative strategy");
        }
    }

    for (std::size_t i = initial_size; i < out_diags.size(); ++i) {
        if (out_diags[i].severity == ConflictDiagnostic::Severity::HardConflict) {
            return false;
        }
    }
    return true;
}

bool ConflictValidator::validate_post_load(const RequestedConfig & request,
                                           const ExecutionFacts & facts,
                                           const CandidatePlan & candidate,
                                           const PostLoadLedger & ledger,
                                           std::vector<ConflictDiagnostic> & out_diags) {
    const std::size_t initial_size = out_diags.size();

    if ((candidate.session_id != 0u || ledger.session_id != 0u) &&
        ledger.session_id != candidate.session_id) {
        push_hard(out_diags, "hard_conflict", "stale_or_mismatched_receipt",
                  "ledger.session_id=" + std::to_string(ledger.session_id),
                  "candidate.session_id=" + std::to_string(candidate.session_id),
                  "post-load receipt session_id does not match active session",
                  "submit receipt generated by the active PlanSession");
        return false;
    }

    if (ledger.attempt_id != candidate.attempt_id) {
        push_hard(out_diags, "hard_conflict", "post_load_attempt_id_mismatch",
                  "ledger.attempt_id=" + std::to_string(ledger.attempt_id),
                  "candidate.attempt_id=" + std::to_string(candidate.attempt_id),
                  "post-load ledger attempt_id does not match active candidate",
                  "submit ledger matching current attempt_id");
        return false;
    }

    if ((!candidate.candidate_id.empty() || !ledger.candidate_id.empty()) &&
        ledger.candidate_id != candidate.candidate_id) {
        push_hard(out_diags, "hard_conflict", "stale_or_mismatched_receipt",
                  "ledger.candidate_id=" + ledger.candidate_id,
                  "candidate.candidate_id=" + candidate.candidate_id,
                  "post-load receipt candidate_id does not match active candidate",
                  "submit receipt matching the active candidate_id");
        return false;
    }

    const ReceiptFailureClassification rfc = classify_receipt_failure(ledger);
    if (rfc.is_contradictory) {
        push_hard(out_diags, "hard_conflict", "post_load_contradictory_failure_receipt",
                  "failure_kind=" + std::string(plan_failure_kind_name(ledger.failure_kind)),
                  "failure_scope=" + std::string(failure_scope_name(ledger.failure_scope)),
                  rfc.contradiction_detail,
                  "emit mutually consistent failure_kind and failure_scope on PostLoadLedger");
    }
    if (rfc.is_unrecoverable) {
        push_hard(out_diags, "hard_conflict", "unrecoverable_load_error",
                  "attempt_id=" + std::to_string(ledger.attempt_id),
                  "failure_kind=" + std::string(plan_failure_kind_name(ledger.failure_kind)) +
                  ", failure_scope=" + std::string(failure_scope_name(ledger.failure_scope)),
                  ledger.failure_detail.empty() ? "unrecoverable load error during model/context load" : ledger.failure_detail,
                  "verify model file integrity and runtime environment; automatic fallback will not mask fatal load errors");
        return false;
    }
    if (rfc.is_contradictory) {
        return false;
    }
    if (rfc.has_explicit_failure) {
        if (rfc.effective_kind == PlanFailureKind::CapacityInsufficient) {
            push_hard(out_diags, "hard_conflict", "post_load_capacity_insufficient",
                      "attempt_id=" + std::to_string(ledger.attempt_id),
                      "failure_kind=" + std::string(plan_failure_kind_name(rfc.effective_kind)) +
                      ", failure_scope=" + std::string(failure_scope_name(rfc.effective_scope)),
                      ledger.failure_detail.empty() ? "post-load capacity check exceeded device/host memory" : ledger.failure_detail,
                      "release reservations and retry next unvisited fallback candidate");
            return false;
        }
        push_hard(out_diags, "hard_conflict", "post_load_candidate_incompatible",
                  "attempt_id=" + std::to_string(ledger.attempt_id),
                  "failure_kind=" + std::string(plan_failure_kind_name(rfc.effective_kind)) +
                  ", failure_scope=" + std::string(failure_scope_name(rfc.effective_scope)),
                  ledger.failure_detail.empty() ? "post-load draft/operator compatibility verification failed" : ledger.failure_detail,
                  "release reservations and retry next unvisited fallback candidate");
        return false;
    }

    const ResolvedFieldTable tbl = resolve_effective_fields(request, facts);

    // 1. Unconditionally verify draft identity & loaded-draft binding/view completeness.
    const bool expects_external_draft =
        candidate.chosen_draft_source == DraftSourceKind::ExplicitExternalPath ||
        candidate.chosen_draft_source == DraftSourceKind::AutoDiscoveredExternal;
    const bool expects_builtin_mtp =
        candidate.chosen_draft_source == DraftSourceKind::BuiltinMtp;
    const bool expects_bound_draft = expects_external_draft || expects_builtin_mtp;

    if (expects_bound_draft && !ledger.draft_loaded_and_verified) {
        push_hard(out_diags, "hard_conflict", "post_load_draft_unverified",
                  "chosen_spec_kind=" + candidate.chosen_spec_kind,
                  "ledger.draft_loaded_and_verified=false",
                  "selected draft model was not verified by post-load compatibility check",
                  "release reservations and fall back to next candidate");
    }
    if (!ledger.has_actual_draft_identity) {
        push_hard(out_diags, "hard_conflict", "post_load_draft_identity_missing",
                  "chosen_spec_kind=" + candidate.chosen_spec_kind,
                  "has_actual_draft_identity=false",
                  "post-load receipt omitted mandatory actual draft identity evidence",
                  "record actual_draft_source, actual_spec_kind, and actual_draft_model_path before publish");
    } else {
        const bool source_mismatch = (ledger.actual_draft_source != candidate.chosen_draft_source);
        const bool kind_mismatch = (ledger.actual_spec_kind != candidate.chosen_spec_kind);
        const bool path_mismatch = (ledger.actual_draft_model_path != candidate.chosen_draft_model_path);
        if (source_mismatch || kind_mismatch || path_mismatch) {
            push_hard(out_diags, "hard_conflict", "post_load_draft_identity_mismatch",
                      "candidate=" + candidate.chosen_spec_kind + "(" + candidate.chosen_draft_model_path + ")",
                      "actual=" + ledger.actual_spec_kind + "(" + ledger.actual_draft_model_path + ")",
                      "actual loaded speculative draft identity does not match the active planned candidate",
                      "advance PlanSession to the candidate matching actual runtime draft state");
        }
    }
    if (expects_bound_draft && (!ledger.draft_views_append_attempted || !ledger.draft_views_appended_ok)) {
        push_hard(out_diags, "hard_conflict", "post_load_draft_views_append_failed",
                  expects_builtin_mtp ? "chosen_draft_source=builtin_mtp" : "chosen_draft_source=external",
                  "draft_views_append_attempted=" + std::string(ledger.draft_views_append_attempted ? "true" : "false") +
                  ", draft_views_appended_ok=" + std::string(ledger.draft_views_appended_ok ? "true" : "false"),
                  "bound speculative draft candidate requires verified draft allocation view collection",
                  "collect complete draft allocation roots (KV/indexer/workspace) from the active draft context");
    } else if (expects_bound_draft) {
        const bool expects_draft_views =
            expects_builtin_mtp ||
            std::any_of(candidate.per_device_slices.begin(), candidate.per_device_slices.end(),
                        [](const PerDevicePlanSlice & s) { return s.draft_vram_bytes > 0ULL; });
        if (expects_draft_views) {
            bool has_draft_view = false;
            for (const auto & v : ledger.actual_alloc_views) {
                if (v.resource_role == AllocResourceRole::Draft ||
                    v.owner_subquota.find("draft") != std::string::npos ||
                    v.owner_subquota.find("mtp") != std::string::npos) {
                    has_draft_view = true;
                    break;
                }
            }
            if (!has_draft_view) {
                push_hard(out_diags, "hard_conflict", "post_load_draft_views_append_failed",
                          expects_builtin_mtp ? "chosen_draft_source=builtin_mtp" : "chosen_draft_source=external",
                          "draft_alloc_views=missing",
                          "bound speculative draft candidate omitted draft allocation views from actual_alloc_views",
                          "append draft context KV/indexer/workspace allocation views before Phase 5 publish");
            }
        }
    }

    // 2. Distinguish missing ledger evidence vs explicit zero/measured usage.
    const bool expects_device_alloc =
        !facts.topology.devices.empty() &&
        (!facts.alloc_views.empty() ||
         facts.model.total_expert_bytes > 0ULL ||
         facts.model.total_non_expert_bytes > 0ULL ||
         std::any_of(candidate.per_device_slices.begin(), candidate.per_device_slices.end(),
                     [](const PerDevicePlanSlice & s) {
                         return s.weight_cs_bytes > 0ULL || s.kv_gpu_bytes > 0ULL ||
                                s.fixed_non_full_state_bytes > 0ULL || s.draft_vram_bytes > 0ULL;
                     }));
    const bool expects_any_alloc =
        expects_device_alloc ||
        facts.model.total_expert_bytes > 0ULL ||
        facts.model.total_non_expert_bytes > 0ULL ||
        facts.estimated_kv_bytes > 0ULL;
    const bool ledger_empty =
        ledger.actual_alloc_views.empty() &&
        ledger.actual_graph_workspace_bytes == 0ULL &&
        ledger.actual_graph_workspace_by_pool.empty() &&
        ledger.actual_host_quota_bytes == 0ULL;
    if (expects_any_alloc && ledger_empty && !ledger.has_actual_usage_report) {
        push_hard(out_diags, "hard_conflict", "post_load_missing_ledger_evidence",
                  "ledger.actual_alloc_views=empty",
                  "has_actual_usage_report=false",
                  "post-load ledger omitted actual device/host usage evidence for a non-empty plan",
                  "populate actual_alloc_views or set has_actual_usage_report=true for explicit zero usage");
    }

    // 2b. Unconditionally verify post-load strict_exact runtime invariants when strict_exact is active.
    if (request.strict_exact) {
        if (!ledger.has_actual_runtime_state) {
            push_hard(out_diags, "hard_conflict", "post_load_strict_exact_runtime_unverified",
                      "[plan].strict_exact=true", "has_actual_runtime_state=false",
                      "strict_exact requires explicit post-load runtime state verification before publish",
                      "populate actual KV dtypes and runtime feature flags in PostLoadLedger");
        } else {
            if (!is_exact_kv_cache_type(ledger.actual_kv_type_k) ||
                !is_exact_kv_cache_type(ledger.actual_kv_type_v)) {
                push_hard(out_diags, "hard_conflict", "post_load_strict_exact_kv_dtype_violation",
                          "[plan].strict_exact=true",
                          "actual_kv_type_k=" + ledger.actual_kv_type_k + ",actual_kv_type_v=" + ledger.actual_kv_type_v,
                          "post-load KV cache dtypes are not exact (f16/bf16/f32) under strict_exact=true",
                          "use exact KV cache types or set strict_exact = false");
            }
            if (ledger.actual_cold_cpu_active) {
                push_hard(out_diags, "hard_conflict", "post_load_strict_exact_cold_cpu_active",
                          "[plan].strict_exact=true", "actual_cold_cpu_active=true",
                          "post-load Cold-CPU cooperative decode is active under strict_exact=true",
                          "disable moe.cold_cpu or set strict_exact = false");
            }
            if (ledger.actual_elastic_kv_active) {
                push_hard(out_diags, "hard_conflict", "post_load_strict_exact_elastic_active",
                          "[plan].strict_exact=true", "actual_elastic_kv_active=true",
                          "post-load elastic KV borrowing is active under strict_exact=true",
                          "disable kv.elastic_tail or set strict_exact = false");
            }
            if (ledger.actual_b2_or_cold_kv_active) {
                push_hard(out_diags, "hard_conflict", "post_load_strict_exact_approx_kv_active",
                          "[plan].strict_exact=true", "actual_b2_or_cold_kv_active=true",
                          "post-load quantized/sparse cold KV pool is active under strict_exact=true",
                          "keep exact L0/B1 KV or set strict_exact = false");
            }
        }
    }

    // 2c. Unconditional mandatory Phase 5 actual-binding evidence & completeness verification
    //     for ALL execution paths (dense_l0, b1_hybrid, tiered_m3, streaming_qsa).
    {
        if (ledger.draft_views_append_attempted && !ledger.draft_views_appended_ok) {
            push_hard(out_diags, "hard_conflict", "post_load_draft_views_append_failed",
                      "draft_views_append_attempted=true", "draft_views_appended_ok=false",
                      "failed to collect allocation views from loaded draft context",
                      "collect complete draft allocation roots or fall back to next candidate");
        }
        if (!ledger.alloc_roots_complete) {
            push_hard(out_diags, "hard_conflict", "post_load_alloc_roots_incomplete",
                      "alloc_roots_complete=false", "required=true",
                      "post-load allocation root ledger is incomplete",
                      "report all backing allocation roots before Phase 5 publish");
        }
        if (ledger.runtime_draft_paused_by_gate && !ledger.actual_draft_bound) {
            push_hard(out_diags, "hard_conflict", "post_load_draft_not_bound",
                      "runtime_draft_paused_by_gate=true", "actual_draft_bound=false",
                      "runtime concurrency-gate pause requires a load-time bound draft (cannot mask unbound draft)",
                      "bind the planned draft context or advance PlanSession to the next candidate");
        }
        if (ledger.context_reused &&
            (!ledger.context_reuse_compat_verified || ledger.reused_from_attempt_id >= ledger.attempt_id)) {
            push_hard(out_diags, "hard_conflict", "post_load_context_reuse_unverified",
                      "context_reused=true",
                      "compat_verified=" + std::string(ledger.context_reuse_compat_verified ? "true" : "false"),
                      "reused runtime context lacked verified compatibility proof or valid prior attempt_id",
                      "recreate context for the new candidate or provide explicit compatibility verification");
        }
        if (ledger.reuse_kind == ReceiptReuseKind::SameSessionContextRetry) {
            if (ledger.source_context_was_published) {
                push_hard(out_diags, "hard_conflict", "post_load_context_reuse_from_published_rejected",
                          "source_context_was_published=true", "required=false",
                          "same-session context retry cannot reuse an already published context instance",
                          "recreate context or supply an independent model reuse proof");
            }
            if (!ledger.context_reuse_compat_verified ||
                ledger.reused_from_attempt_id >= ledger.attempt_id) {
                push_hard(out_diags, "hard_conflict", "post_load_context_reuse_unverified",
                          "reuse_kind=same_session_context_retry",
                          "compat_verified=" + std::string(ledger.context_reuse_compat_verified ? "true" : "false"),
                          "same-session context retry requires verified compatibility and strictly increasing attempt_id",
                          "recreate context for the new candidate or provide explicit compatibility verification");
            }
        }
        if (ledger.reuse_kind == ReceiptReuseKind::CrossSessionModelReuseG4 ||
            ledger.model_reuse_compat_verified ||
            ledger.model_reuse_proof.proof_populated) {
            if (ledger.context_reused) {
                push_hard(out_diags, "reload_required", "post_load_g4_misused_context_reuse_proof",
                          "reuse_kind=cross_session_model_reuse_g4", "context_reused=true",
                          "cross-session context rebuild cannot reuse an old context receipt as model compatibility proof",
                          "supply an independent object-bound ModelReuseProof or perform full model reload");
            } else {
                std::vector<std::string> exp_stable_ids;
                for (const auto & d : facts.topology.devices) {
                    if (!d.stable_device_id.empty()) {
                        exp_stable_ids.push_back(d.stable_device_id);
                    }
                }
                std::vector<DeviceLayerPlacement> exp_placement;
                for (const auto & c : candidate.exact_layout_commitments) {
                    DeviceLayerPlacement p{};
                    p.device_idx = c.device_idx;
                    p.stable_device_id = c.stable_device_id;
                    p.resident_layer_ids = c.expected_resident_layer_ids;
                    p.paged_layer_ids = c.expected_paged_layer_ids;
                    exp_placement.push_back(std::move(p));
                }
                std::map<std::uint32_t, std::uint64_t> rem_caps;
                for (const auto & pb : candidate.pool_budgets) {
                    if (pb.capacity_known) {
                        rem_caps[pb.mem_pool_id] = pb.remaining_bytes;
                    }
                }
                std::vector<LedgerFinding> g4_findings;
                if (!verify_model_reuse_proof(
                        ledger.model_reuse_proof,
                        ledger.model_reuse_compat_verified,
                        ledger.session_id,
                        ledger.attempt_id,
                        compute_expected_trunk_identity(facts),
                        exp_stable_ids,
                        exp_placement,
                        nullptr,
                        rem_caps.empty() ? nullptr : &rem_caps,
                        g4_findings)) {
                    for (const auto & gf : g4_findings) {
                        if (gf.severity == LedgerFindingSeverity::Error) {
                            push_hard(out_diags, gf.code, gf.rule_id, gf.subject + "=" + gf.actual,
                                      gf.expected, gf.detail,
                                      "provide a complete object-bound ModelReuseProof or perform full model reload");
                        }
                    }
                }
            }
        }
        if (ledger.reuse_kind == ReceiptReuseKind::ModelReloadG5) {
            const std::uint64_t eff_prior_gen = (ledger.prior_model_generation > 0ULL)
                ? ledger.prior_model_generation
                : candidate.expected_prior_model_generation;
            std::vector<LedgerFinding> g5_findings;
            if (!verify_g5_reload_generation(
                    ledger.model_receipt,
                    eff_prior_gen,
                    ledger.prior_model_root_alloc_ids,
                    ledger.actual_alloc_views,
                    ledger.actual_alloc_roots,
                    ledger.model_reuse_proof.proof_populated ? &ledger.model_reuse_proof : nullptr,
                    nullptr,
                    nullptr,
                    g5_findings)) {
                for (const auto & gf : g5_findings) {
                    if (gf.severity == LedgerFindingSeverity::Error) {
                        push_hard(out_diags, gf.code, gf.rule_id, gf.subject + "=" + gf.actual,
                                  gf.expected, gf.detail,
                                  "open a fresh model generation with distinct physical ModelRoot allocations");
                    }
                }
            }
        }
        if (ledger.actual_usage_forged_from_prediction) {
            push_hard(out_diags, "hard_conflict", "post_load_prediction_forged_as_actual",
                      "actual_usage_forged_from_prediction=true", "required=false",
                      "pre-load prediction cannot be submitted as verified post-load allocation evidence",
                      "collect measured post-load allocation roots from live contexts");
        }
        for (const auto & v : ledger.actual_alloc_views) {
            if (v.accounting_kind == AllocAccountingKind::VirtualMapping && v.view_size_bytes > 0ULL) {
                push_hard(out_diags, "hard_conflict", "post_load_virtual_mapping_as_actual",
                          "alloc_id=" + std::to_string(v.alloc_id), "accounting_kind!=virtual_mapping",
                          "virtual address mapping size cannot be billed as actual allocated memory",
                          "report actual allocated or bounded working-set bytes separately from virtual_mapping_bytes");
                break;
            }
        }
        if (!ledger.actual_alloc_roots.empty() || !ledger.actual_alloc_sub_views.empty()) {
            const RootViewAuditResult rv = verify_alloc_roots_and_views(
                ledger.actual_alloc_roots, ledger.actual_alloc_sub_views);
            if (!rv.ok) {
                for (const auto & rf : rv.findings) {
                    if (rf.severity == LedgerFindingSeverity::Error) {
                        push_hard(out_diags, rf.code, rf.rule_id, rf.subject + "=" + rf.actual,
                                  rf.expected, rf.detail,
                                  "fix backing root metadata, bounds, alignment, overlap, or lifetime generation");
                    }
                }
            }
        }
        if (!candidate.exact_layout_commitments.empty() ||
            !candidate.authorized_range_commitments.empty() ||
            !candidate.authorized_set_commitments.empty() ||
            !candidate.reserved_dynamic_paths.empty() ||
            !ledger.observation_records.empty()) {
            std::vector<LedgerFinding> bc_findings;
            if (!verify_binding_contracts(
                    candidate.exact_layout_commitments,
                    ledger.device_moe_receipts,
                    candidate.authorized_range_commitments,
                    ledger.actual_range_values,
                    candidate.authorized_set_commitments,
                    ledger.actual_set_values,
                    candidate.reserved_dynamic_paths,
                    ledger.actual_dynamic_paths,
                    ledger.observation_records,
                    bc_findings)) {
                for (const auto & bf : bc_findings) {
                    if (bf.severity == LedgerFindingSeverity::Error) {
                        push_hard(out_diags, bf.code, bf.rule_id, bf.subject + "=" + bf.actual,
                                  bf.expected, bf.detail,
                                  "satisfy exact layout, authorized range/set, reserved dynamic path, and receipt contracts");
                    }
                }
            }
        }
        if (!ledger.capability_receipts.empty()) {
            std::vector<LedgerFinding> cap_findings;
            if (!verify_capability_receipts(ledger.capability_receipts, cap_findings)) {
                for (const auto & cf : cap_findings) {
                    if (cf.severity == LedgerFindingSeverity::Error) {
                        push_hard(out_diags, cf.code, cf.rule_id, cf.subject + "=" + cf.actual,
                                  cf.expected, cf.detail,
                                  "verify required critical capabilities and ABI bounds prior to publish");
                    }
                }
            }
        }
        if (ledger.instance_dispatch_receipt.populated) {
            std::vector<LedgerFinding> disp_findings;
            if (!verify_instance_dispatch_receipt(
                    candidate.declared_instance_dispatch,
                    ledger.instance_dispatch_receipt,
                    &ledger.device_moe_receipts,
                    disp_findings)) {
                for (const auto & df : disp_findings) {
                    if (df.severity == LedgerFindingSeverity::Error) {
                        push_hard(out_diags, df.code, df.rule_id, df.subject + "=" + df.actual,
                                  df.expected, df.detail,
                                  "bind and freeze matching per-instance OpsTable handlers prior to context publication");
                    }
                }
            }
        }
        if (ledger.actual_kv_path == "streaming_qsa" &&
            ledger.actual_n_ctx_seq > 0u &&
            ledger.actual_streaming_cs_tokens > 0u &&
            (compute_fits_in_cs(ledger.actual_n_ctx_seq, ledger.actual_streaming_cs_tokens) ||
             ledger.actual_fits_in_cs)) {
            push_hard(out_diags, "hard_conflict", "post_load_streaming_fits_in_cs_inconsistent",
                      "actual_streaming_cs_tokens=" + std::to_string(ledger.actual_streaming_cs_tokens),
                      "actual_n_ctx_seq=" + std::to_string(ledger.actual_n_ctx_seq),
                      "streaming KV cannot remain active when aligned CS covers the effective per-sequence context",
                      "bypass streaming KV on fits_in_cs or align CS below effective n_ctx_seq");
        }

        const bool streaming_selected =
            candidate.planned_kv_streaming_enabled ||
            is_pass_active(candidate, PassId::KvStreamingQsa) ||
            (candidate.planned_kv_path == "streaming_qsa");
        const std::string expected_kv_path =
            candidate.planned_kv_path.empty() ? std::string("dense_l0") : candidate.planned_kv_path;

        if (!ledger.has_actual_binding_evidence) {
            push_hard(out_diags, "hard_conflict", "post_load_missing_binding_evidence",
                      "planned_kv_path=" + expected_kv_path,
                      "ledger.has_actual_binding_evidence=false",
                      "post-load receipt omitted mandatory actual-binding evidence",
                      "collect actual KV path, n_seq_eff, flash_attn, trunk identity, draft binding, and alloc root completeness from live context");
        } else {
            if (ledger.actual_kv_path.empty() || ledger.actual_kv_path != expected_kv_path) {
                push_hard(out_diags, "hard_conflict", "post_load_kv_path_mismatch",
                          "planned_kv_path=" + expected_kv_path,
                          "actual_kv_path=" + (ledger.actual_kv_path.empty() ? std::string("<empty>") : ledger.actual_kv_path),
                          "actual runtime KV cache path does not match planned candidate KV path",
                          "propagate candidate KV parameters into context creation or advance fallback");
            }
            if (streaming_selected) {
                if (ledger.actual_kv_path != "streaming_qsa") {
                    push_hard(out_diags, "hard_conflict", "post_load_streaming_binding_mismatch",
                              "planned_kv_path=streaming_qsa",
                              "actual_kv_path=" + ledger.actual_kv_path,
                              "candidate selected streaming_qsa but runtime instantiated a different KV path",
                              "ensure candidate streaming parameters are propagated into context init");
                }
                if (ledger.actual_streaming_cs_tokens == 0u ||
                    (candidate.planned_streaming_cs_tokens > 0u &&
                     ledger.actual_streaming_cs_tokens != candidate.planned_streaming_cs_tokens)) {
                    push_hard(out_diags, "hard_conflict", "post_load_streaming_binding_mismatch",
                              "planned_cs_tokens=" + std::to_string(candidate.planned_streaming_cs_tokens),
                              "actual_cs_tokens=" + std::to_string(ledger.actual_streaming_cs_tokens),
                              "actual streaming CS token budget is missing or does not match planned candidate",
                              "propagate exact aligned cs_tokens into streaming pool initialization");
                }
                if (ledger.actual_streaming_granularity.empty() ||
                    (!candidate.planned_streaming_granularity.empty() &&
                     candidate.planned_streaming_granularity != "auto" &&
                     ledger.actual_streaming_granularity != candidate.planned_streaming_granularity)) {
                    push_hard(out_diags, "hard_conflict", "post_load_streaming_binding_mismatch",
                              "planned_granularity=" + candidate.planned_streaming_granularity,
                              "actual_granularity=" + (ledger.actual_streaming_granularity.empty()
                                                           ? std::string("<empty>")
                                                           : ledger.actual_streaming_granularity),
                              "actual streaming granularity is missing or does not match planned candidate",
                              "propagate exact streaming granularity into context init");
                }
            } else if (ledger.actual_streaming_cs_tokens > 0u || !ledger.actual_streaming_granularity.empty()) {
                push_hard(out_diags, "hard_conflict", "post_load_streaming_binding_mismatch",
                          "planned_kv_path=" + expected_kv_path,
                          "actual_streaming_cs_tokens=" + std::to_string(ledger.actual_streaming_cs_tokens),
                          "non-streaming candidate receipt carried stale streaming binding fields",
                          "clear streaming binding metadata whenever StreamingKvPool is inactive");
            }
            if (ledger.actual_n_seq_eff == 0u ||
                ledger.actual_n_seq_eff != candidate.planned_n_seq_eff) {
                push_hard(out_diags, "hard_conflict", "post_load_n_seq_eff_mismatch",
                          "planned_n_seq_eff=" + std::to_string(candidate.planned_n_seq_eff),
                          "actual_n_seq_eff=" + std::to_string(ledger.actual_n_seq_eff),
                          "actual effective sequence slot count does not match planned candidate",
                          "keep runtime n_seq_max aligned with the planned candidate");
            }
            // Bidirectional FlashAttention parity check (catches BOTH plan-on/actual-off AND plan-off/actual-on).
            if (ledger.actual_flash_attn_active != candidate.planned_flash_attn_active) {
                push_hard(out_diags, "hard_conflict", "post_load_flash_attn_mismatch",
                          std::string("planned_flash_attn_active=") + (candidate.planned_flash_attn_active ? "true" : "false"),
                          std::string("actual_flash_attn_active=") + (ledger.actual_flash_attn_active ? "true" : "false"),
                          "actual runtime FlashAttention state diverged from planned candidate state",
                          "align runtime FlashAttention configuration with the planned candidate");
            }
            const std::string expected_trunk_id = compute_expected_trunk_identity(facts);
            if (!ledger.actual_trunk_model_verified ||
                ledger.actual_trunk_model_identity.empty() ||
                ledger.actual_trunk_model_identity != expected_trunk_id) {
                push_hard(out_diags, "hard_conflict", "post_load_trunk_model_unverified",
                          "expected_trunk_identity=" + expected_trunk_id,
                          "actual_trunk_verified=" + std::string(ledger.actual_trunk_model_verified ? "true" : "false") +
                          ", actual_trunk_identity=" + (ledger.actual_trunk_model_identity.empty()
                                                            ? std::string("<empty>")
                                                            : ledger.actual_trunk_model_identity),
                          "live context trunk model identity is missing or does not match pre-load facts",
                          "verify loaded trunk model architecture, layer count, and dimensions before publish");
            }
            if (expects_bound_draft && !ledger.actual_draft_bound && !ledger.runtime_draft_paused_by_gate) {
                push_hard(out_diags, "hard_conflict", "post_load_draft_not_bound",
                          "chosen_spec_kind=" + candidate.chosen_spec_kind,
                          "actual_draft_bound=false, runtime_draft_paused_by_gate=false",
                          "planned speculative draft was not bound at load time",
                          "bind the planned draft context or advance PlanSession to the next candidate");
            } else if (!expects_bound_draft && ledger.actual_draft_bound) {
                push_hard(out_diags, "hard_conflict", "post_load_draft_identity_mismatch",
                          "chosen_spec_kind=" + (candidate.chosen_spec_kind.empty()
                                                     ? std::string("none")
                                                     : candidate.chosen_spec_kind),
                          "actual_draft_bound=true",
                          "live runtime bound an unexpected speculative draft when candidate planned no draft",
                          "unbind unexpected draft context or align candidate speculative plan");
            }
        }
    }

    // 3. Unconditionally validate actual physical pool allocations, unknown pool rejection,
    //    device ownership + per-device cap enforcement, and shared-pool ceilings.
    const auto pool_sum = account_alloc_views_by_pool(ledger.actual_alloc_views);
    (void) validate_pool_summary_integrity(pool_sum, "post_load", out_diags);

    const auto known_pools = build_known_pool_ids(facts);
    std::map<std::int32_t, std::vector<AllocViewTag>> actual_views_by_dev;
    for (const auto & v : ledger.actual_alloc_views) {
        if (known_pools.count(v.mem_pool_id) == 0u) {
            push_hard(out_diags, "hard_conflict", "post_load_unknown_mem_pool_id",
                      "actual_alloc_view.mem_pool_id=" + std::to_string(v.mem_pool_id),
                      "known_pools",
                      "post-load allocation view references an unknown physical memory pool",
                      "map all post-load allocation roots through the frozen PhysicalPoolMap");
            break;
        }
        if (v.owner_device_idx >= 0 || !v.owner_stable_device_id.empty()) {
            const DeviceFacts * owner = nullptr;
            if (!v.owner_stable_device_id.empty()) {
                for (const auto & d : facts.topology.devices) {
                    if (!d.stable_device_id.empty() && d.stable_device_id == v.owner_stable_device_id) {
                        owner = &d;
                        break;
                    }
                }
            } else if (v.owner_device_idx >= 0) {
                for (const auto & d : facts.topology.devices) {
                    if (d.device_idx == v.owner_device_idx) {
                        owner = &d;
                        break;
                    }
                }
            }
            if (!owner || owner->mem_pool_id != v.mem_pool_id) {
                push_hard(out_diags, "hard_conflict", "post_load_alloc_view_device_pool_mismatch",
                          "actual_alloc_view.mem_pool_id=" + std::to_string(v.mem_pool_id),
                          "owner_device_idx=" + std::to_string(v.owner_device_idx),
                          "post-load allocation view owner device does not match its reported mem_pool_id",
                          "stamp consistent owner device and mem_pool_id from frozen PhysicalPoolMap");
                break;
            }
            actual_views_by_dev[owner->device_idx].push_back(v);
        }
    }

    // Single-source H_raw / H_eff / R / C / Q / D pool budgets (baseline).
    const PoolBudgetLookup post_budget_lu = build_pool_budget_lookup(request, facts, nullptr, out_diags);

    // Independent per-device actual usage enforcement when views carry device ownership.
    std::map<std::uint32_t, std::size_t> pool_device_count;
    for (const auto & d : facts.topology.devices) {
        pool_device_count[d.mem_pool_id]++;
    }
    for (const auto & d : facts.topology.devices) {
        const auto it_dv = actual_views_by_dev.find(d.device_idx);
        const bool has_dev_views = (it_dv != actual_views_by_dev.end() && !it_dv->second.empty());
        std::uint64_t dev_used = 0ULL;
        std::uint64_t dev_billed_ws = 0ULL;
        bool dev_ws_ov = false;
        if (has_dev_views) {
            const auto dev_sum = account_alloc_views_by_pool(it_dv->second);
            for (const auto & pb : dev_sum.per_pool) {
                if (!checked_add_u64(dev_used, pb.incremental_new_bytes, dev_used)) {
                    dev_ws_ov = true;
                }
            }
            const auto d_ws_map = account_bucket_incremental_views_by_pool(it_dv->second, SubquotaBucket::Workspace);
            for (const auto & kvb : d_ws_map) {
                dev_billed_ws = sat_add_u64(dev_billed_ws, kvb.second);
            }
        }
        // If this device is the sole owner of its pool (or the primary device on scalar workspace),
        // include its unbilled workspace residual in its individual device ceiling check.
        std::uint64_t dev_ws_reported = 0ULL;
        if (!ledger.actual_graph_workspace_by_pool.empty()) {
            if (pool_device_count[d.mem_pool_id] == 1u) {
                const auto it_w = ledger.actual_graph_workspace_by_pool.find(d.mem_pool_id);
                if (it_w != ledger.actual_graph_workspace_by_pool.end()) {
                    dev_ws_reported = it_w->second;
                }
            }
        } else if (ledger.actual_graph_workspace_bytes > 0ULL &&
                   d.device_idx == facts.topology.primary_device_idx) {
            dev_ws_reported = ledger.actual_graph_workspace_bytes;
        }
        const std::uint64_t dev_ws_res = sat_sub_u64(dev_ws_reported, dev_billed_ws);
        if (dev_ws_res > 0ULL && !checked_add_u64(dev_used, dev_ws_res, dev_used)) {
            dev_ws_ov = true;
        }
        if (!dev_ws_ov && dev_used == 0ULL) {
            continue;
        }
        const DeviceBudgetResult * dev_br = post_budget_lu.find_device(d.device_idx);
        const bool dev_known = (dev_br != nullptr) && dev_br->capacity_known;
        const std::uint64_t dev_ceil = (dev_br != nullptr) ? dev_br->authorized_d_bytes : 0ULL;
        if (dev_ws_ov || !dev_known || dev_used > dev_ceil) {
            push_hard(out_diags, "hard_conflict",
                      dev_ws_ov ? "budget_arithmetic_overflow"
                                : (d.is_unified_memory ? "post_load_uma_ceiling_exceeded"
                                                       : "post_load_dgpu_vram_exceeded"),
                      "device_idx=" + std::to_string(d.device_idx) +
                      " actual_device_bytes=" + (dev_ws_ov ? std::string("overflow") : std::to_string(dev_used)),
                      dev_known ? ("device_ceiling_bytes=" + std::to_string(dev_ceil))
                                : "vram_free_bytes=0(unknown)",
                      "actual post-load allocations on individual device exceed its per-device authorized budget D",
                      "release reservations and retry lower-memory candidate");
        }
    }

    std::map<std::uint32_t, std::uint64_t> actual_bytes_by_pool;
    for (const auto & pb : pool_sum.per_pool) {
        actual_bytes_by_pool[pb.mem_pool_id] = pb.incremental_new_bytes;
    }
    const auto billed_ws_views_by_pool =
        account_bucket_incremental_views_by_pool(ledger.actual_alloc_views, SubquotaBucket::Workspace);
    const auto billed_host_views_by_pool =
        account_bucket_incremental_views_by_pool(ledger.actual_alloc_views, SubquotaBucket::HostQuota);

    const std::optional<std::uint32_t> primary_pool_id =
        find_device_mem_pool_id(facts, facts.topology.primary_device_idx);
    const std::uint32_t host_pool_id = effective_host_pool_id(facts);
    const auto agg_pools = aggregate_physical_pools(facts.topology.devices);
    std::map<std::uint32_t, std::uint64_t> pool_ceiling_map;
    std::map<std::uint32_t, bool> pool_cap_known_map;
    std::map<std::uint32_t, bool> pool_is_uma_map;
    std::set<std::uint32_t> checked_pools;

    for (const auto & kv : agg_pools) {
        const std::uint32_t pid = kv.first;
        const AggregatedPhysicalPool & pool = kv.second;
        checked_pools.insert(pid);
        if (pool.has_free_sample_conflict || pool.has_total_sample_conflict) {
            push_advisory(out_diags, "advisory_warn", "physical_pool_sample_conflict",
                          "mem_pool_id=" + std::to_string(pid) +
                          " min_free=" + std::to_string(pool.conservative_vram_free_bytes),
                          "max_free=" + std::to_string(pool.max_vram_free_bytes),
                          "devices sharing physical memory pool reported conflicting VRAM samples during post-load check; using conservative intersection",
                          "resample devices atomically or verify physical memory pool topology");
        }
        if (pool.has_topology_conflict) {
            push_advisory(out_diags, "advisory_warn", "physical_pool_topology_conflict",
                          "mem_pool_id=" + std::to_string(pid),
                          "mixed_uma_and_discrete",
                          "devices sharing physical memory pool reported conflicting UMA/discrete topology during post-load check; using strict ceiling intersection",
                          "verify physical memory pool topology consistency");
        }
        const PoolBudgetResult * pb = post_budget_lu.find_pool(pid);
        const bool cap_known = (pb != nullptr) && pb->capacity_known;
        const std::uint64_t ceiling = (pb != nullptr) ? pb->pool_cap_d_bytes : 0ULL;
        pool_ceiling_map[pid] = ceiling;
        pool_cap_known_map[pid] = cap_known;
        pool_is_uma_map[pid] = pool.is_unified_memory;

        const std::uint64_t used = actual_bytes_by_pool.count(pid) ? actual_bytes_by_pool[pid] : 0ULL;
        if (used > 0ULL && (!cap_known || used > ceiling)) {
            const bool report_uma = pool.is_unified_memory && !pool.has_topology_conflict;
            push_hard(out_diags, "hard_conflict",
                      report_uma ? "post_load_uma_ceiling_exceeded" : "post_load_dgpu_vram_exceeded",
                      "mem_pool_id=" + std::to_string(pid) +
                      " actual_unique_bytes=" + std::to_string(used),
                      cap_known ? ((report_uma ? "uma_ceiling_bytes=" : "dgpu_ceiling_bytes=") + std::to_string(ceiling))
                                : "vram_free_bytes=0(unknown)",
                      report_uma ? "actual post-load allocations exceed authorized UMA safety ceiling D"
                                 : "actual post-load allocations exceed conservative shared-pool ceiling D",
                      "release reservations and retry lower-memory candidate");
        }
    }

    // 4. Per-pool scoped graph workspace validation (secondary GPU workspace stays on its owning pool;
    //    never piles onto primary pool!).
    const std::uint64_t host_usable = compute_host_usable_budget_bytes(facts.host);
    std::map<std::uint32_t, std::uint64_t> effective_pool_used = actual_bytes_by_pool;
    bool host_ws_ov = false;
    std::uint64_t total_reported_ws = ledger.actual_graph_workspace_bytes;
    if (!ledger.actual_graph_workspace_by_pool.empty()) {
        std::uint64_t sum_map_ws = 0ULL;
        bool ws_sum_ov = false;
        for (const auto & [ws_pid, ws_bytes] : ledger.actual_graph_workspace_by_pool) {
            if (!checked_add_u64(sum_map_ws, ws_bytes, sum_map_ws)) {
                ws_sum_ov = true;
            }
            if (ws_bytes == 0ULL) {
                continue;
            }
            if (known_pools.count(ws_pid) == 0u) {
                push_hard(out_diags, "hard_conflict", "post_load_unknown_mem_pool_id",
                          "actual_graph_workspace_by_pool.mem_pool_id=" + std::to_string(ws_pid),
                          "known_pools",
                          "per-pool graph workspace entry references an unknown physical memory pool",
                          "map per-pool workspace reports through frozen PhysicalPoolMap");
                continue;
            }
            const std::uint64_t billed_ws = billed_ws_views_by_pool.count(ws_pid) ? billed_ws_views_by_pool.at(ws_pid) : 0ULL;
            const std::uint64_t ws_residual = sat_sub_u64(ws_bytes, billed_ws);
            if (checked_pools.count(ws_pid) > 0u) {
                const bool p_known = pool_cap_known_map[ws_pid];
                const std::uint64_t p_ceil = pool_ceiling_map[ws_pid];
                const bool p_uma = pool_is_uma_map[ws_pid];
                if (!p_known || ws_bytes > p_ceil) {
                    push_hard(out_diags, "hard_conflict", "post_load_graph_workspace_exceeded",
                              "mem_pool_id=" + std::to_string(ws_pid) + " actual_graph_workspace_bytes=" + std::to_string(ws_bytes),
                              p_known ? ("pool_ceiling_bytes=" + std::to_string(p_ceil))
                                      : "pool_free_bytes=0(unknown)",
                              "per-pool actual graph workspace exceeds owning memory pool ceiling",
                              "release reservations and retry lower-memory candidate");
                } else if (ws_residual > 0ULL) {
                    std::uint64_t combined = 0ULL;
                    const bool ov = !checked_add_u64(effective_pool_used[ws_pid], ws_residual, combined);
                    if (ov || combined > p_ceil) {
                        push_hard(out_diags, "hard_conflict",
                                  p_uma ? "post_load_uma_ceiling_exceeded" : "post_load_graph_workspace_exceeded",
                                  "mem_pool_id=" + std::to_string(ws_pid) +
                                  " views_plus_workspace=" + (ov ? std::string("overflow") : std::to_string(combined)),
                                  "pool_ceiling_bytes=" + std::to_string(p_ceil),
                                  "combined post-load allocations and unbilled graph workspace residual exceed physical memory pool ceiling",
                                  "release reservations and retry lower-memory candidate");
                    } else {
                        effective_pool_used[ws_pid] = combined;
                    }
                }
            } else if (ws_residual > 0ULL) {
                std::uint64_t combined = 0ULL;
                if (checked_add_u64(effective_pool_used[ws_pid], ws_residual, combined)) {
                    effective_pool_used[ws_pid] = combined;
                } else {
                    host_ws_ov = true;
                }
            }
        }
        total_reported_ws = std::max(total_reported_ws, sum_map_ws);
        if (ws_sum_ov || (candidate.graph_workspace_upper_bytes > 0ULL && total_reported_ws > candidate.graph_workspace_upper_bytes)) {
            push_hard(out_diags, "hard_conflict", "post_load_graph_workspace_exceeded",
                      "actual_graph_workspace_bytes=" + std::to_string(total_reported_ws),
                      "graph_workspace_upper_bytes=" + std::to_string(candidate.graph_workspace_upper_bytes),
                      "actual graph workspace exceeds candidate upper bound",
                      "release reservations and retry lower-memory candidate");
        }
    } else if (ledger.actual_graph_workspace_bytes > 0ULL) {
        if (candidate.graph_workspace_upper_bytes > 0ULL &&
            ledger.actual_graph_workspace_bytes > candidate.graph_workspace_upper_bytes) {
            push_hard(out_diags, "hard_conflict", "post_load_graph_workspace_exceeded",
                      "actual_graph_workspace_bytes=" + std::to_string(ledger.actual_graph_workspace_bytes),
                      "graph_workspace_upper_bytes=" + std::to_string(candidate.graph_workspace_upper_bytes),
                      "actual graph workspace exceeds candidate upper bound",
                      "release reservations and retry lower-memory candidate");
        }
        if (primary_pool_id.has_value()) {
            const std::uint32_t pp = *primary_pool_id;
            const bool p_known = pool_cap_known_map[pp];
            const std::uint64_t p_ceil = pool_ceiling_map[pp];
            const bool p_uma = pool_is_uma_map[pp];
            const std::uint64_t billed_ws = billed_ws_views_by_pool.count(pp) ? billed_ws_views_by_pool.at(pp) : 0ULL;
            const std::uint64_t ws_residual = sat_sub_u64(ledger.actual_graph_workspace_bytes, billed_ws);
            if (!p_known || ledger.actual_graph_workspace_bytes > p_ceil) {
                push_hard(out_diags, "hard_conflict", "post_load_graph_workspace_exceeded",
                          "actual_graph_workspace_bytes=" + std::to_string(ledger.actual_graph_workspace_bytes),
                          p_known ? ("primary_pool_ceiling_bytes=" + std::to_string(p_ceil))
                                  : "primary_pool_free_bytes=0(unknown)",
                          "actual graph workspace exceeds primary device memory pool ceiling",
                          "release reservations and retry lower-memory candidate");
            } else if (ws_residual > 0ULL) {
                std::uint64_t combined = 0ULL;
                const bool ov = !checked_add_u64(effective_pool_used[pp], ws_residual, combined);
                if (ov || combined > p_ceil) {
                    push_hard(out_diags, "hard_conflict",
                              p_uma ? "post_load_uma_ceiling_exceeded" : "post_load_graph_workspace_exceeded",
                              "mem_pool_id=" + std::to_string(pp) +
                              " views_plus_workspace=" + (ov ? std::string("overflow") : std::to_string(combined)),
                              "pool_ceiling_bytes=" + std::to_string(p_ceil),
                              "combined post-load allocations and unbilled graph workspace residual exceed physical memory pool ceiling",
                              "release reservations and retry lower-memory candidate");
                } else {
                    effective_pool_used[pp] = combined;
                }
            }
        } else {
            const std::uint64_t billed_ws = billed_ws_views_by_pool.count(host_pool_id)
                ? billed_ws_views_by_pool.at(host_pool_id)
                : (billed_ws_views_by_pool.count(0u) ? billed_ws_views_by_pool.at(0u) : 0ULL);
            const std::uint64_t ws_residual = sat_sub_u64(ledger.actual_graph_workspace_bytes, billed_ws);
            if (ws_residual > 0ULL) {
                std::uint64_t combined = 0ULL;
                if (checked_add_u64(effective_pool_used[host_pool_id], ws_residual, combined)) {
                    effective_pool_used[host_pool_id] = combined;
                } else {
                    host_ws_ov = true;
                }
            }
            const std::uint64_t eff_ws_host_cap =
                compute_effective_cpu_only_host_cap_bytes(request, facts, post_budget_lu, host_pool_id, host_usable);
            if (eff_ws_host_cap == 0ULL || ledger.actual_graph_workspace_bytes > eff_ws_host_cap) {
                push_hard(out_diags, "hard_conflict", "post_load_graph_workspace_exceeded",
                          "actual_graph_workspace_bytes=" + std::to_string(ledger.actual_graph_workspace_bytes),
                          "host_usable_budget_bytes=" + std::to_string(eff_ws_host_cap),
                          "actual graph workspace exceeds available host memory ceiling",
                          "release reservations and retry lower-memory candidate");
            }
        }
    }

    // 5. Unconditionally validate actual_host_quota_bytes AND unified non-UMA/CPU-only host-pool peak!
    //    Partial host views NEVER skip remaining host quota; CPU-only checks total weights+KV+state+workspace+quota <= host_usable!
    if (ledger.actual_host_quota_pool_id.has_value() &&
        known_pools.count(*ledger.actual_host_quota_pool_id) == 0u) {
        push_hard(out_diags, "hard_conflict", "post_load_unknown_mem_pool_id",
                  "actual_host_quota_pool_id=" + std::to_string(*ledger.actual_host_quota_pool_id),
                  "known_pools",
                  "actual_host_quota_pool_id references an unknown physical memory pool",
                  "map host quota through frozen PhysicalPoolMap");
    }
    const std::uint64_t eff_base_host_cap =
        compute_effective_cpu_only_host_cap_bytes(request, facts, post_budget_lu, host_pool_id, host_usable);
    if (ledger.actual_host_quota_bytes > 0ULL) {
        if (eff_base_host_cap == 0ULL || ledger.actual_host_quota_bytes > eff_base_host_cap) {
            push_hard(out_diags, "hard_conflict", "post_load_host_quota_exceeded",
                      "actual_host_quota_bytes=" + std::to_string(ledger.actual_host_quota_bytes),
                      "host_usable_budget_bytes=" + std::to_string(eff_base_host_cap),
                      "actual host memory quota exceeds usable host RAM budget",
                      "release reservations and reduce host KV/HS quota");
        }
        // Scope host quota residual strictly to its owning UMA pool (or all UMA pools when unspecified).
        for (const std::uint32_t pid : checked_pools) {
            if (!pool_is_uma_map[pid]) {
                continue;
            }
            if (ledger.actual_host_quota_pool_id.has_value() && *ledger.actual_host_quota_pool_id != pid) {
                continue;
            }
            const std::uint64_t billed_host = billed_host_views_by_pool.count(pid)
                ? billed_host_views_by_pool.at(pid)
                : 0ULL;
            const std::uint64_t host_residual = sat_sub_u64(ledger.actual_host_quota_bytes, billed_host);
            if (host_residual == 0ULL) {
                continue;
            }
            const bool u_known = pool_cap_known_map[pid];
            const std::uint64_t u_ceil = pool_ceiling_map[pid];
            std::uint64_t combined = 0ULL;
            const bool ov = !checked_add_u64(effective_pool_used[pid], host_residual, combined);
            if (!u_known || ov || combined > u_ceil) {
                push_hard(out_diags, "hard_conflict", "post_load_uma_ceiling_exceeded",
                          "mem_pool_id=" + std::to_string(pid) +
                          " uma_gpu_plus_host=" + (ov ? std::string("overflow") : std::to_string(combined)),
                          u_known ? ("uma_ceiling_bytes=" + std::to_string(u_ceil))
                                  : "vram_free_bytes=0(unknown)",
                          "combined UMA GPU allocations and unbilled host quota residual exceed authorized UMA safety ceiling D",
                          "release reservations and reduce UMA GPU/host allocations");
            } else {
                effective_pool_used[pid] = combined;
            }
        }
    }

    // 5b. Pre-commit OS watermark re-check without self-allocation double-counting!
    //     Uses pre_commit_* fields when provided (normal success path resample taken after allocations),
    //     or falls back to refreshed_* fields for legacy synthetic callers.
    //     For allocations already reflected in the pre-commit sample (sample_epoch < pre_commit_sample_epoch),
    //     reconstructs avail_before_self = min(T, avail_now + self_reflected) so a normal 40 GiB load on a
    //     64 GiB pool (leaving 24 GiB free with 0 external pressure) PASSES, while external pressure that
    //     drops post-load reserve below authorized D FAILS with post_load_os_watermark_dropped!
    {
        const bool has_pre_commit =
            !ledger.pre_commit_pool_free_bytes.empty() ||
            !ledger.pre_commit_os_api_avail_cap_bytes.empty() ||
            ledger.pre_commit_host_avail_bytes.has_value() ||
            ledger.pre_commit_host_cgroup_avail_bytes.has_value() ||
            ledger.pre_commit_host_cgroup_limit_bytes.has_value() ||
            ledger.pre_commit_android_lmkd_pressure_reserve_bytes.has_value() ||
            ledger.pre_commit_sample_epoch > 0u;
        const auto & wm_pool_free = has_pre_commit
            ? ledger.pre_commit_pool_free_bytes
            : ledger.refreshed_pool_free_bytes;
        const std::optional<std::uint64_t> wm_host_avail = has_pre_commit
            ? ledger.pre_commit_host_avail_bytes
            : ledger.refreshed_host_avail_bytes;
        const std::uint64_t wm_epoch = has_pre_commit
            ? ledger.pre_commit_sample_epoch
            : 0u; // Legacy refreshed_* without pre_commit_sample_epoch assumes unreflected baseline drop.

        // Compute per-pool bytes from THIS attempt already reflected in the pre-commit resample.
        std::map<std::uint32_t, std::uint64_t> self_reflected_by_pool;
        if (wm_epoch > 0u) {
            std::vector<AllocViewTag> reflected_views;
            reflected_views.reserve(ledger.actual_alloc_views.size());
            for (const auto & v : ledger.actual_alloc_views) {
                if (!v.reflected_in_baseline && (v.sample_epoch == 0u || v.sample_epoch < wm_epoch)) {
                    reflected_views.push_back(v);
                }
            }
            const auto ref_sum = account_alloc_views_by_pool(reflected_views);
            for (const auto & pb : ref_sum.per_pool) {
                self_reflected_by_pool[pb.mem_pool_id] = pb.incremental_new_bytes;
            }
            // Include realized unbilled workspace / host quota already allocated before pre-commit resample.
            for (const auto & [pid, tot] : effective_pool_used) {
                if (tot > self_reflected_by_pool[pid]) {
                    const std::uint64_t billed_tot = actual_bytes_by_pool.count(pid) ? actual_bytes_by_pool[pid] : 0ULL;
                    const std::uint64_t unbilled_realized = sat_sub_u64(tot, billed_tot);
                    if (unbilled_realized > 0ULL && ledger.commit_sample_epoch <= wm_epoch) {
                        self_reflected_by_pool[pid] = sat_add_u64(self_reflected_by_pool[pid], unbilled_realized);
                    }
                }
                if (self_reflected_by_pool[pid] > tot) {
                    self_reflected_by_pool[pid] = tot;
                }
            }
        }

        if (!wm_pool_free.empty() || wm_host_avail.has_value() ||
            ledger.pre_commit_host_cgroup_avail_bytes.has_value() ||
            ledger.pre_commit_host_cgroup_limit_bytes.has_value() ||
            ledger.pre_commit_android_lmkd_pressure_reserve_bytes.has_value() ||
            !ledger.pre_commit_os_api_avail_cap_bytes.empty()) {
            // Evaluate per-pool refreshed budgets:
            //   (1) before_self: reconstructs pre-attempt avail + external pressure -> total_used <= D_before_self
            //   (2) remaining:   raw current free -> unreflected_remaining <= D_remaining
            ExecutionFacts rf_before = facts;
            ExecutionFacts rf_rem = facts;
            bool any_pool_updated = false;
            for (std::size_t di = 0u; di < facts.topology.devices.size(); ++di) {
                const auto pid = facts.topology.devices[di].mem_pool_id;
                const std::uint64_t self_ref = self_reflected_by_pool.count(pid) ? self_reflected_by_pool[pid] : 0ULL;
                if (const auto it = wm_pool_free.find(pid); it != wm_pool_free.end()) {
                    any_pool_updated = true;
                    rf_rem.topology.devices[di].vram_free_bytes = it->second;
                    rf_rem.topology.devices[di].vram_free_known = true;
                    const std::uint64_t dev_tot = rf_before.topology.devices[di].vram_total_bytes;
                    std::uint64_t before_free = sat_add_u64(it->second, self_ref);
                    if (dev_tot > 0ULL && before_free > dev_tot) {
                        before_free = dev_tot;
                    }
                    rf_before.topology.devices[di].vram_free_bytes = before_free;
                    rf_before.topology.devices[di].vram_free_known = true;
                }
                if (has_pre_commit) {
                    if (const auto it_api = ledger.pre_commit_os_api_avail_cap_bytes.find(pid);
                        it_api != ledger.pre_commit_os_api_avail_cap_bytes.end()) {
                        any_pool_updated = true;
                        rf_rem.topology.devices[di].os_api_avail_cap_bytes = it_api->second;
                        rf_before.topology.devices[di].os_api_avail_cap_bytes =
                            sat_add_u64(it_api->second, self_ref);
                    }
                }
            }
            std::uint64_t host_self_ref = 0ULL;
            if (checked_pools.count(host_pool_id) > 0u) {
                host_self_ref = self_reflected_by_pool.count(host_pool_id)
                    ? self_reflected_by_pool[host_pool_id]
                    : 0ULL;
            } else {
                for (const auto & [pid, bytes] : self_reflected_by_pool) {
                    if (checked_pools.count(pid) == 0u) {
                        host_self_ref = sat_add_u64(host_self_ref, bytes);
                    }
                }
            }
            if (wm_host_avail.has_value()) {
                any_pool_updated = true;
                rf_rem.host.host_ram_avail_bytes = *wm_host_avail;
                rf_rem.host.host_ram_avail_known = true;
                rf_rem.host.host_ram_physical_avail_bytes = *wm_host_avail;
                rf_rem.host.host_ram_physical_avail_known = true;
                std::uint64_t before_host = sat_add_u64(*wm_host_avail, host_self_ref);
                if (rf_before.host.host_ram_total_bytes > 0ULL && before_host > rf_before.host.host_ram_total_bytes) {
                    before_host = rf_before.host.host_ram_total_bytes;
                }
                rf_before.host.host_ram_avail_bytes = before_host;
                rf_before.host.host_ram_avail_known = true;
                rf_before.host.host_ram_physical_avail_bytes = before_host;
                rf_before.host.host_ram_physical_avail_known = true;
            }
            if (has_pre_commit &&
                (ledger.pre_commit_host_cgroup_avail_bytes.has_value() ||
                 ledger.pre_commit_host_cgroup_limit_bytes.has_value())) {
                any_pool_updated = true;
                rf_rem.host.cgroup_v2_levels.clear();
                rf_before.host.cgroup_v2_levels.clear();
                if (ledger.pre_commit_host_cgroup_limit_bytes.has_value()) {
                    const std::uint64_t lim = *ledger.pre_commit_host_cgroup_limit_bytes;
                    rf_rem.host.cgroup_v2_mem_limit_bytes = lim;
                    rf_before.host.cgroup_v2_mem_limit_bytes = lim;
                    rf_rem.host.cgroup_v2_limit_active = (lim > 0ULL);
                    rf_before.host.cgroup_v2_limit_active = (lim > 0ULL);
                    if (lim == 0ULL) {
                        rf_rem.host.cgroup_v2_avail_known = false;
                        rf_rem.host.cgroup_v2_avail_bytes = 0ULL;
                        rf_rem.host.cgroup_v2_missing_current = false;
                        rf_before.host.cgroup_v2_avail_known = false;
                        rf_before.host.cgroup_v2_avail_bytes = 0ULL;
                        rf_before.host.cgroup_v2_missing_current = false;
                    }
                }
                if (ledger.pre_commit_host_cgroup_avail_bytes.has_value()) {
                    rf_rem.host.cgroup_v2_avail_bytes = *ledger.pre_commit_host_cgroup_avail_bytes;
                    rf_rem.host.cgroup_v2_avail_known = true;
                    rf_rem.host.cgroup_v2_missing_current = false;
                    std::uint64_t before_cg = sat_add_u64(*ledger.pre_commit_host_cgroup_avail_bytes, host_self_ref);
                    if (rf_before.host.cgroup_v2_mem_limit_bytes > 0ULL &&
                        before_cg > rf_before.host.cgroup_v2_mem_limit_bytes) {
                        before_cg = rf_before.host.cgroup_v2_mem_limit_bytes;
                    }
                    rf_before.host.cgroup_v2_avail_bytes = before_cg;
                    rf_before.host.cgroup_v2_avail_known = true;
                    rf_before.host.cgroup_v2_missing_current = false;
                }
            }
            {
                const bool is_android_host =
                    (classify_host_uma_budget_platform(facts.host) == UmaBudgetPlatform::AndroidMobileUma);
                std::optional<std::uint64_t> refreshed_lmkd_rem;
                std::optional<std::uint64_t> refreshed_lmkd_before;
                if (ledger.pre_commit_android_lmkd_pressure_reserve_bytes.has_value()) {
                    any_pool_updated = true;
                    refreshed_lmkd_rem = *ledger.pre_commit_android_lmkd_pressure_reserve_bytes;
                    refreshed_lmkd_before = *ledger.pre_commit_android_lmkd_pressure_reserve_bytes;
                } else if (is_android_host && any_pool_updated) {
                    const std::uint64_t live_psi_res = probe_live_android_lmkd_pressure_reserve_bytes();
                    const std::uint64_t ratio_rem = wm_host_avail.has_value()
                        ? compute_android_lmkd_pressure_reserve(rf_rem.host.host_ram_total_bytes, *wm_host_avail)
                        : 0ULL;
                    const std::uint64_t ratio_before = wm_host_avail.has_value()
                        ? compute_android_lmkd_pressure_reserve(
                              rf_before.host.host_ram_total_bytes, rf_before.host.host_ram_avail_bytes)
                        : 0ULL;
                    refreshed_lmkd_rem = std::max(live_psi_res, ratio_rem);
                    refreshed_lmkd_before = std::max(live_psi_res, ratio_before);
                }
                if (refreshed_lmkd_rem.has_value()) {
                    rf_rem.host.android_lmkd_pressure_reserve_bytes =
                        std::max(rf_rem.host.android_lmkd_pressure_reserve_bytes, *refreshed_lmkd_rem);
                    rf_before.host.android_lmkd_pressure_reserve_bytes =
                        std::max(rf_before.host.android_lmkd_pressure_reserve_bytes, *refreshed_lmkd_before);
                    for (std::size_t di = 0u; di < rf_rem.topology.devices.size(); ++di) {
                        if (classify_device_uma_budget_platform(rf_rem.topology.devices[di], &rf_rem.host) ==
                            UmaBudgetPlatform::AndroidMobileUma) {
                            rf_rem.topology.devices[di].lmkd_pressure_reserve_bytes = std::max(
                                rf_rem.topology.devices[di].lmkd_pressure_reserve_bytes, *refreshed_lmkd_rem);
                            rf_before.topology.devices[di].lmkd_pressure_reserve_bytes = std::max(
                                rf_before.topology.devices[di].lmkd_pressure_reserve_bytes, *refreshed_lmkd_before);
                        }
                    }
                }
            }

            if (any_pool_updated) {
                std::vector<ConflictDiagnostic> rf_diags_before;
                std::vector<ConflictDiagnostic> rf_diags_rem;
                const PoolBudgetLookup before_lu = build_pool_budget_lookup(request, rf_before, nullptr, rf_diags_before);
                const PoolBudgetLookup rem_lu = build_pool_budget_lookup(request, rf_rem, nullptr, rf_diags_rem);

                for (const std::uint32_t pid : checked_pools) {
                    const bool cap_known = pool_cap_known_map[pid];
                    const std::uint64_t ceiling = pool_ceiling_map[pid];
                    const std::uint64_t total_used = effective_pool_used.count(pid) ? effective_pool_used[pid] : 0ULL;
                    if (!cap_known || total_used == 0ULL || total_used > ceiling) {
                        continue;
                    }
                    const std::uint64_t self_ref = self_reflected_by_pool.count(pid) ? self_reflected_by_pool[pid] : 0ULL;
                    const std::uint64_t self_unref = sat_sub_u64(total_used, self_ref);

                    const PoolBudgetResult * bpb = before_lu.find_pool(pid);
                    const PoolBudgetResult * rpb = rem_lu.find_pool(pid);

                    bool watermark_violated = false;
                    std::string vio_reason;
                    std::uint64_t vio_cap = 0ULL;
                    std::uint64_t vio_demand = total_used;

                    if (bpb != nullptr && bpb->capacity_known && bpb->pool_cap_d_bytes < total_used) {
                        WatermarkRecheckInput wri{};
                        wri.mem_pool_id = pid;
                        wri.baseline_cap_d_bytes = ceiling;
                        wri.current_cap_d_bytes = bpb->pool_cap_d_bytes;
                        wri.committed_bytes = total_used;
                        const WatermarkRecheckDecision wdec = evaluate_os_watermark_recheck(wri);
                        if (wdec.action != WatermarkRecoveryAction::Continue) {
                            watermark_violated = true;
                            vio_reason = wdec.reason;
                            vio_cap = bpb->pool_cap_d_bytes;
                            vio_demand = total_used;
                        }
                    }
                    if (!watermark_violated && self_unref > 0ULL &&
                        rpb != nullptr && rpb->capacity_known && rpb->pool_cap_d_bytes < self_unref) {
                        WatermarkRecheckInput wri{};
                        wri.mem_pool_id = pid;
                        wri.baseline_cap_d_bytes = ceiling;
                        wri.current_cap_d_bytes = rpb->pool_cap_d_bytes;
                        wri.pending_new_request_bytes = self_unref;
                        const WatermarkRecheckDecision wdec = evaluate_os_watermark_recheck(wri);
                        if (wdec.action != WatermarkRecoveryAction::Continue) {
                            watermark_violated = true;
                            vio_reason = wdec.reason;
                            vio_cap = rpb->pool_cap_d_bytes;
                            vio_demand = self_unref;
                        }
                    }
                    if (watermark_violated) {
                        push_hard(out_diags, "hard_conflict", "post_load_os_watermark_dropped",
                                  "mem_pool_id=" + std::to_string(pid) +
                                  " actual_effective_bytes=" + std::to_string(vio_demand),
                                  "refreshed_pool_cap_d_bytes=" + std::to_string(vio_cap),
                                  "OS memory watermark dropped below required post-load headroom prior to commit (" + vio_reason + ")",
                                  "pause new reservations, release attempt, and retry lower-memory candidate");
                    }
                }

                // Also enforce pre-commit OS watermark check on non-UMA / CPU-only host RAM pool!
                if (checked_pools.count(host_pool_id) == 0u &&
                    (wm_host_avail.has_value() || ledger.pre_commit_host_cgroup_avail_bytes.has_value())) {
                    std::uint64_t host_eff_used = 0ULL;
                    for (const auto & [pid, bytes] : effective_pool_used) {
                        if (checked_pools.count(pid) == 0u) {
                            host_eff_used = sat_add_u64(host_eff_used, bytes);
                        }
                    }
                    const bool hq_on_host =
                        !ledger.actual_host_quota_pool_id.has_value() ||
                        checked_pools.count(*ledger.actual_host_quota_pool_id) == 0u;
                    if (hq_on_host && ledger.actual_host_quota_bytes > 0ULL) {
                        std::uint64_t h_billed_q = 0ULL;
                        for (const auto & [pid, bytes] : billed_host_views_by_pool) {
                            if (checked_pools.count(pid) == 0u) {
                                h_billed_q = sat_add_u64(h_billed_q, bytes);
                            }
                        }
                        host_eff_used = sat_add_u64(host_eff_used, sat_sub_u64(ledger.actual_host_quota_bytes, h_billed_q));
                    }
                    if (host_eff_used > 0ULL) {
                        const std::uint64_t h_self_unref = sat_sub_u64(host_eff_used, host_self_ref);
                        const std::uint64_t before_host_usable = compute_host_usable_budget_bytes(rf_before.host);
                        const std::uint64_t rem_host_usable = compute_host_usable_budget_bytes(rf_rem.host);
                        const std::uint64_t eff_before_cap = compute_effective_cpu_only_host_cap_bytes(
                            request, rf_before, before_lu, host_pool_id, before_host_usable);
                        const std::uint64_t eff_rem_cap = compute_effective_cpu_only_host_cap_bytes(
                            request, rf_rem, rem_lu, host_pool_id, rem_host_usable);
                        if (host_eff_used > eff_before_cap || (h_self_unref > 0ULL && h_self_unref > eff_rem_cap)) {
                            push_hard(out_diags, "hard_conflict", "post_load_os_watermark_dropped",
                                      "mem_pool_id=" + std::to_string(host_pool_id) +
                                      " actual_host_bytes=" + std::to_string(host_eff_used),
                                      "refreshed_host_cap_bytes=" + std::to_string(eff_before_cap),
                                      "host OS/cgroup memory watermark dropped below post-load allocations prior to commit",
                                      "pause new reservations, release attempt, and retry lower-memory candidate");
                        }
                    }
                }
            }
        }
    }

    // Unified host-RAM peak check for CPU-only and discrete-GPU host-pool allocations
    // (sums all non-GPU-pool actual views: CPU weights/KV/state/Streaming host backing + host workspace + unbilled host quota).
    {
        std::uint64_t host_views_total = 0ULL;
        std::uint64_t host_billed_quota = 0ULL;
        bool host_peak_ov = host_ws_ov;
        for (const auto & [pid, bytes] : effective_pool_used) {
            if (checked_pools.count(pid) > 0u) {
                continue; // GPU / UMA pool already checked above.
            }
            if (!checked_add_u64(host_views_total, bytes, host_views_total)) {
                host_peak_ov = true;
            }
            if (const auto it_bh = billed_host_views_by_pool.find(pid); it_bh != billed_host_views_by_pool.end()) {
                host_billed_quota = sat_add_u64(host_billed_quota, it_bh->second);
            }
        }
        const bool host_quota_on_host_pool =
            (checked_pools.count(host_pool_id) == 0u) &&
            (!ledger.actual_host_quota_pool_id.has_value() ||
             checked_pools.count(*ledger.actual_host_quota_pool_id) == 0u);
        const std::uint64_t host_quota_rem = host_quota_on_host_pool
            ? sat_sub_u64(ledger.actual_host_quota_bytes, host_billed_quota)
            : 0ULL;
        std::uint64_t total_host_peak = host_views_total;
        if (!checked_add_u64(total_host_peak, host_quota_rem, total_host_peak)) {
            host_peak_ov = true;
        }
        const std::uint64_t eff_post_host_usable = eff_base_host_cap;
        if ((host_peak_ov || total_host_peak > 0ULL) &&
            (eff_post_host_usable > 0ULL || host_avail_is_known(facts.host) || facts.topology.devices.empty())) {
            if (host_peak_ov || eff_post_host_usable == 0ULL || total_host_peak > eff_post_host_usable) {
                push_hard(out_diags, "hard_conflict", "post_load_host_quota_exceeded",
                          "total_host_peak_bytes=" + (host_peak_ov ? std::string("overflow") : std::to_string(total_host_peak)),
                          "host_usable_budget_bytes=" + std::to_string(eff_post_host_usable),
                          "combined host allocations (weights, KV, state, streaming backing, workspace, and host quota) exceed usable host RAM",
                          "reduce context length, host KV/HS quota, or CPU-offloaded weights");
            }
        }
    }

    // 6. Unconditionally verify TriStateCap post-load operator probes:
    //    empty verified_op_caps MUST NOT skip Q8_0 verification!
    if (tbl.get_str("pass.kv.tiered_m3.summary_dtype") == "q8_0" &&
        is_pass_active(candidate, PassId::KvTieredM3)) {
        const DeviceOpCaps verified = compute_effective_op_caps(facts, &ledger.verified_op_caps);
        if (verified.supports_fa_q8_0 != TriStateCap::Supported) {
            push_hard(out_diags, "hard_conflict", "post_load_op_cap_unsupported",
                      "pass.kv.tiered_m3.summary_dtype=\"q8_0\"",
                      "verified_op_caps.supports_fa_q8_0=" + std::string(tri_state_cap_name(verified.supports_fa_q8_0)),
                      "post-load operator probe did not confirm Q8_0 FlashAttention support across all devices",
                      "fall back to f16 summaries or L0 exact KV");
        }
    }

    // 7. Verify pending host I/O and group_identity post-load obligations.
    if (tbl.get_str("pass.io.storage_engine.io_engine", "pread") == "io_uring" &&
        tbl.is_explicit_value("pass.io.storage_engine.io_engine")) {
        const TriStateCap eff_io = (ledger.verified_io_uring_cap != TriStateCap::Unknown)
            ? ledger.verified_io_uring_cap : facts.host.io_uring_cap;
        if (eff_io != TriStateCap::Supported) {
            push_hard(out_diags, "hard_conflict", "post_load_io_uring_unverified",
                      "pass.io.storage_engine.io_engine=\"io_uring\"",
                      "io_uring_cap=" + std::string(tri_state_cap_name(eff_io)),
                      "explicit io_uring was not verified Supported before publication",
                      "set io_engine = \"auto\" or \"pread\"");
        }
    }
    {
        const std::string dio = tbl.get_str("pass.io.storage_engine.direct_io", "off");
        if ((dio == "on" || dio == "prefill") && tbl.is_explicit_value("pass.io.storage_engine.direct_io")) {
            const TriStateCap eff_dio = (ledger.verified_model_o_direct_cap != TriStateCap::Unknown)
                ? ledger.verified_model_o_direct_cap : facts.host.model_o_direct_cap;
            if (eff_dio != TriStateCap::Supported) {
                push_hard(out_diags, "hard_conflict", "post_load_direct_io_unverified",
                          "pass.io.storage_engine.direct_io=\"" + dio + "\"",
                          "model_o_direct_cap=" + std::string(tri_state_cap_name(eff_dio)),
                          "explicit direct I/O was not verified Supported before publication",
                          "set direct_io = \"off\" or \"auto\"");
            }
        }
    }
    if (is_pass_active(candidate, PassId::KvDiskSpill) &&
        tbl.get_str("pass.kv.disk_spill.direct_io", "off") == "on" &&
        tbl.is_explicit_value("pass.kv.disk_spill.direct_io")) {
        const TriStateCap eff_kvdio = (ledger.verified_kv_o_direct_cap != TriStateCap::Unknown)
            ? ledger.verified_kv_o_direct_cap : facts.host.kv_o_direct_cap;
        if (eff_kvdio != TriStateCap::Supported) {
            push_hard(out_diags, "hard_conflict", "post_load_kv_direct_io_unverified",
                      "pass.kv.disk_spill.direct_io=\"on\"",
                      "kv_o_direct_cap=" + std::string(tri_state_cap_name(eff_kvdio)),
                      "explicit KV disk spill direct I/O was not verified Supported before publication",
                      "set [pass.kv.disk_spill].direct_io = \"off\" or \"auto\"");
        }
    }
    if (ledger.verified_group_identity == TriStateCap::Unsupported ||
        tbl.get_bool("pass.guard.hw_compat.group_identity_check", false) ||
        candidate.requires_group_identity_verification) {
        const TriStateCap eff_gid = (ledger.verified_group_identity != TriStateCap::Unknown)
            ? ledger.verified_group_identity : facts.model.group_identity_verified;
        if (eff_gid != TriStateCap::Supported) {
            push_hard(out_diags, "hard_conflict", "post_load_group_identity_check_failed",
                      "pass.guard.hw_compat.group_identity_check=true",
                      "group_identity_verified=" + std::string(tri_state_cap_name(eff_gid)),
                      "unconditional group identity verification did not confirm Supported",
                      "verify expert group routing consistency");
        }
    }

    for (std::size_t i = initial_size; i < out_diags.size(); ++i) {
        if (out_diags[i].severity == ConflictDiagnostic::Severity::HardConflict) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// PlanSession
// ============================================================================

static std::uint32_t compute_max_single_pool_ratio_bps(
    const ExecutionFacts & facts,
    const RequestedConfig & req,
    const ResolvedFieldTable & tbl,
    bool use_streaming_qsa,
    std::uint32_t cs_tokens,
    std::uint64_t draft_resident_bytes,
    std::uint64_t draft_slack_bytes,
    std::int32_t draft_device_idx) {
    if (facts.topology.devices.empty() || facts.topology.backend == BackendKind::Cpu) {
        return 0u;
    }
    std::vector<DeviceFacts> sorted_devs = facts.topology.devices;
    std::sort(sorted_devs.begin(), sorted_devs.end(), [](const DeviceFacts & a, const DeviceFacts & b) {
        return a.device_idx < b.device_idx;
    });
    const std::size_t n_devs = sorted_devs.size();
    std::vector<double> split_weights(n_devs, 0.0);
    bool used_explicit_split = false;
    if (req.explicit_tensor_split.size() == n_devs) {
        double ssum = 0.0;
        for (double w : req.explicit_tensor_split) ssum += w;
        if (ssum > 0.0) {
            for (std::size_t i = 0u; i < n_devs; ++i) {
                split_weights[i] = req.explicit_tensor_split[i] / ssum;
            }
            used_explicit_split = true;
        }
    }
    if (!used_explicit_split) {
        std::uint64_t total_free = 0ULL;
        for (const auto & d : sorted_devs) total_free = sat_add_u64(total_free, d.vram_free_bytes);
        if (total_free > 0ULL) {
            for (std::size_t i = 0u; i < n_devs; ++i) {
                split_weights[i] = static_cast<double>(sorted_devs[i].vram_free_bytes) /
                                   static_cast<double>(total_free);
            }
        } else {
            for (std::size_t i = 0u; i < n_devs; ++i) {
                split_weights[i] = 1.0 / static_cast<double>(n_devs);
            }
        }
    }

    const std::int64_t eff_ngl = tbl.get_i64("pass.guard.device_placement.ngl", -1);
    const PlePlacementBreakdown ple = compute_ple_placement(facts, eff_ngl);
    const bool gpu_weights_active = (eff_ngl != 0);
    const std::uint64_t total_non_exp_gpu =
        (gpu_weights_active && !facts.model_weights_already_in_baseline)
            ? ple.effective_gpu_non_expert_bytes(facts.model.total_non_expert_bytes)
            : 0ULL;
    std::uint64_t total_gpu_kv = facts.workload.kv_offload_gpu ? facts.estimated_kv_bytes : 0ULL;
    if (use_streaming_qsa && total_gpu_kv > 0ULL && cs_tokens > 0u &&
        facts.workload.n_ctx_total > 0u && cs_tokens < facts.workload.n_ctx_total) {
        total_gpu_kv = static_cast<std::uint64_t>(std::ceil(
            static_cast<double>(total_gpu_kv) *
            (static_cast<double>(cs_tokens) / static_cast<double>(facts.workload.n_ctx_total))));
    }
    const std::uint64_t total_gpu_state = facts.workload.kv_offload_gpu
        ? sat_add_u64(
              sat_add_u64(facts.model.estimated_recurrent_state_bytes, facts.model.estimated_swa_kv_bytes),
              sat_add_u64(ple.gpu_hist_bytes,
                          sat_add_u64(facts.model.estimated_replay_scratch_bytes,
                                      facts.model.estimated_indexer_kv_bytes)))
        : 0ULL;

    std::int32_t eff_primary_dev = facts.topology.primary_device_idx;
    if (std::none_of(sorted_devs.begin(), sorted_devs.end(),
                     [eff_primary_dev](const DeviceFacts & d) { return d.device_idx == eff_primary_dev; })) {
        eff_primary_dev = sorted_devs[0].device_idx;
    }
    std::map<std::uint32_t, std::uint64_t> demand_by_pool;
    for (std::size_t i = 0u; i < n_devs; ++i) {
        const auto & d = sorted_devs[i];
        const std::uint64_t ne_i = static_cast<std::uint64_t>(std::floor(static_cast<double>(total_non_exp_gpu) * split_weights[i]));
        const std::uint64_t kv_i = static_cast<std::uint64_t>(std::floor(static_cast<double>(total_gpu_kv) * split_weights[i]));
        const std::uint64_t st_i = static_cast<std::uint64_t>(std::floor(static_cast<double>(total_gpu_state) * split_weights[i]));
        demand_by_pool[d.mem_pool_id] = sat_add_u64(
            demand_by_pool[d.mem_pool_id], sat_add_u64(sat_add_u64(ne_i, kv_i), st_i));
        if (draft_resident_bytes > 0ULL &&
            (draft_device_idx == d.device_idx ||
             (draft_device_idx < 0 && d.device_idx == eff_primary_dev))) {
            demand_by_pool[d.mem_pool_id] = sat_add_u64(demand_by_pool[d.mem_pool_id], draft_resident_bytes);
        }
        if (d.device_idx == eff_primary_dev) {
            demand_by_pool[d.mem_pool_id] = sat_add_u64(
                demand_by_pool[d.mem_pool_id], sat_add_u64(facts.compute_workspace_bytes, draft_slack_bytes));
        }
    }

    const std::uint32_t host_pid = effective_host_pool_id(facts);
    const auto pools = aggregate_physical_pools(sorted_devs);
    std::vector<ConflictDiagnostic> ratio_bdiags;
    const PoolBudgetLookup ratio_lu = build_pool_budget_lookup(req, facts, nullptr, ratio_bdiags);

    std::uint32_t max_ratio_bps = 0u;
    for (const auto & [pid, pool] : pools) {
        std::uint64_t dem = demand_by_pool.count(pid) ? demand_by_pool[pid] : 0ULL;
        if (pool.is_unified_memory && pid == host_pid) {
            dem = sat_add_u64(dem, ple.host_total_bytes);
            if (use_streaming_qsa) {
                dem = sat_add_u64(dem, facts.estimated_kv_bytes);
            }
        }
        if (dem == 0ULL) {
            continue;
        }
        const PoolBudgetResult * pb = ratio_lu.find_pool(pid);
        const bool ck = (pb != nullptr) && pb->capacity_known;
        const std::uint64_t cap = (pb != nullptr) ? pb->pool_cap_d_bytes : 0ULL;
        if (!ck || cap == 0ULL) {
            return std::numeric_limits<std::uint32_t>::max();
        }
        const double ratio_bps = (static_cast<double>(dem) * 10000.0) / static_cast<double>(cap);
        const std::uint32_t clamped = static_cast<std::uint32_t>(
            std::min<double>(ratio_bps, static_cast<double>(std::numeric_limits<std::uint32_t>::max())));
        if (clamped > max_ratio_bps) {
            max_ratio_bps = clamped;
        }
    }
    return max_ratio_bps;
}

static std::uint64_t compute_baseline_sample_epoch(const ExecutionFacts & facts) noexcept {
    std::uint64_t ep = 0u;
    for (const auto & d : facts.topology.devices) {
        if (d.sample_epoch > ep) {
            ep = d.sample_epoch;
        }
    }
    return ep;
}

PlanSession::PlanSession(RequestedConfig request,
                         ExecutionFacts pre_load_facts,
                         std::uint64_t model_load_epoch,
                         PoolReservationLedger * reservation_ledger)
    : request_(std::move(request)),
      effective_request_(request_),
      pre_rule_facts_(pre_load_facts),
      facts_(std::move(pre_load_facts)),
      session_id_(allocate_plan_session_id()),
      model_load_epoch_(model_load_epoch),
      reservation_ledger_(reservation_ledger ? reservation_ledger : &default_pool_reservation_ledger()),
      baseline_sample_epoch_(compute_baseline_sample_epoch(facts_)) {}

PlanSession::~PlanSession() {
    if (!published_ && reservation_ledger_ != nullptr && session_id_ != 0u) {
        reservation_ledger_->release_session(session_id_);
    }
}

PlanSession::PlanSession(PlanSession && other) noexcept
    : request_(std::move(other.request_)),
      effective_request_(std::move(other.effective_request_)),
      pre_rule_facts_(std::move(other.pre_rule_facts_)),
      facts_(std::move(other.facts_)),
      session_id_(other.session_id_),
      model_load_epoch_(other.model_load_epoch_),
      published_model_load_epoch_(other.published_model_load_epoch_),
      state_(other.state_),
      load_rules_evaluated_(other.load_rules_evaluated_),
      initialized_(other.initialized_),
      published_(other.published_),
      aborted_(other.aborted_),
      has_active_candidate_(other.has_active_candidate_),
      max_attempts_(other.max_attempts_),
      next_attempt_id_(other.next_attempt_id_),
      next_fallback_idx_(other.next_fallback_idx_),
      active_choice_idx_(other.active_choice_idx_),
      fallback_queue_(std::move(other.fallback_queue_)),
      has_preferred_choice_(other.has_preferred_choice_),
      preferred_kv_path_(std::move(other.preferred_kv_path_)),
      preferred_spec_strategy_(std::move(other.preferred_spec_strategy_)),
      preferred_draft_identity_key_(std::move(other.preferred_draft_identity_key_)),
      preferred_cs_tokens_(other.preferred_cs_tokens_),
      preferred_cs_granularity_(std::move(other.preferred_cs_granularity_)),
      preferred_cold_cpu_mode_(std::move(other.preferred_cold_cpu_mode_)),
      preferred_async_h2d_mode_(std::move(other.preferred_async_h2d_mode_)),
      preferred_async_dual_branch_mode_(std::move(other.preferred_async_dual_branch_mode_)),
      preferred_candidate_id_(std::move(other.preferred_candidate_id_)),
      spec_cliff_demoted_detail_(std::move(other.spec_cliff_demoted_detail_)),
      precheck_pruned_reasons_(std::move(other.precheck_pruned_reasons_)),
      rule_init_diags_(std::move(other.rule_init_diags_)),
      queue_init_diags_(std::move(other.queue_init_diags_)),
      load_rule_audit_(std::move(other.load_rule_audit_)),
      visited_fallback_ids_(std::move(other.visited_fallback_ids_)),
      visited_execution_dedup_keys_(std::move(other.visited_execution_dedup_keys_)),
      retry_history_(std::move(other.retry_history_)),
      current_candidate_(std::move(other.current_candidate_)),
      joint_kv_auto_input_(std::move(other.joint_kv_auto_input_)),
      joint_pre_kv_devices_(std::move(other.joint_pre_kv_devices_)),
      joint_post_kv_devices_(std::move(other.joint_post_kv_devices_)),
      joint_host_budget_input_(std::move(other.joint_host_budget_input_)),
      reservation_ledger_(other.reservation_ledger_),
      active_reservation_ids_(std::move(other.active_reservation_ids_)),
      baseline_sample_epoch_(other.baseline_sample_epoch_),
      dry_run_mode_(other.dry_run_mode_),
      consumed_receipt_keys_(std::move(other.consumed_receipt_keys_)),
      resolved_entry_pass_id_(std::move(other.resolved_entry_pass_id_)),
      resolved_entry_origin_(std::move(other.resolved_entry_origin_)),
      resolved_entry_is_custom_(other.resolved_entry_is_custom_),
      resolved_entry_strict_manual_(other.resolved_entry_strict_manual_) {
    other.session_id_ = 0u;
    other.reservation_ledger_ = nullptr;
    other.has_active_candidate_ = false;
    other.published_ = false;
    other.aborted_ = true;
    other.state_ = SessionState::Aborted;
    other.active_reservation_ids_.clear();
    other.dry_run_mode_ = false;
    other.consumed_receipt_keys_.clear();
}

PlanSession & PlanSession::operator=(PlanSession && other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (!published_ && reservation_ledger_ != nullptr && session_id_ != 0u) {
        reservation_ledger_->release_session(session_id_);
    }
    request_ = std::move(other.request_);
    effective_request_ = std::move(other.effective_request_);
    pre_rule_facts_ = std::move(other.pre_rule_facts_);
    facts_ = std::move(other.facts_);
    session_id_ = other.session_id_;
    model_load_epoch_ = other.model_load_epoch_;
    published_model_load_epoch_ = other.published_model_load_epoch_;
    state_ = other.state_;
    load_rules_evaluated_ = other.load_rules_evaluated_;
    initialized_ = other.initialized_;
    published_ = other.published_;
    aborted_ = other.aborted_;
    has_active_candidate_ = other.has_active_candidate_;
    max_attempts_ = other.max_attempts_;
    next_attempt_id_ = other.next_attempt_id_;
    next_fallback_idx_ = other.next_fallback_idx_;
    active_choice_idx_ = other.active_choice_idx_;
    fallback_queue_ = std::move(other.fallback_queue_);
    has_preferred_choice_ = other.has_preferred_choice_;
    preferred_kv_path_ = std::move(other.preferred_kv_path_);
    preferred_spec_strategy_ = std::move(other.preferred_spec_strategy_);
    preferred_draft_identity_key_ = std::move(other.preferred_draft_identity_key_);
    preferred_cs_tokens_ = other.preferred_cs_tokens_;
    preferred_cs_granularity_ = std::move(other.preferred_cs_granularity_);
    preferred_cold_cpu_mode_ = std::move(other.preferred_cold_cpu_mode_);
    preferred_async_h2d_mode_ = std::move(other.preferred_async_h2d_mode_);
    preferred_async_dual_branch_mode_ = std::move(other.preferred_async_dual_branch_mode_);
    preferred_candidate_id_ = std::move(other.preferred_candidate_id_);
    spec_cliff_demoted_detail_ = std::move(other.spec_cliff_demoted_detail_);
    precheck_pruned_reasons_ = std::move(other.precheck_pruned_reasons_);
    rule_init_diags_ = std::move(other.rule_init_diags_);
    queue_init_diags_ = std::move(other.queue_init_diags_);
    load_rule_audit_ = std::move(other.load_rule_audit_);
    visited_fallback_ids_ = std::move(other.visited_fallback_ids_);
    visited_execution_dedup_keys_ = std::move(other.visited_execution_dedup_keys_);
    retry_history_ = std::move(other.retry_history_);
    current_candidate_ = std::move(other.current_candidate_);
    joint_kv_auto_input_ = std::move(other.joint_kv_auto_input_);
    joint_pre_kv_devices_ = std::move(other.joint_pre_kv_devices_);
    joint_post_kv_devices_ = std::move(other.joint_post_kv_devices_);
    joint_host_budget_input_ = std::move(other.joint_host_budget_input_);
    reservation_ledger_ = other.reservation_ledger_;
    active_reservation_ids_ = std::move(other.active_reservation_ids_);
    baseline_sample_epoch_ = other.baseline_sample_epoch_;
    dry_run_mode_ = other.dry_run_mode_;
    consumed_receipt_keys_ = std::move(other.consumed_receipt_keys_);
    resolved_entry_pass_id_ = std::move(other.resolved_entry_pass_id_);
    resolved_entry_origin_ = std::move(other.resolved_entry_origin_);
    resolved_entry_is_custom_ = other.resolved_entry_is_custom_;
    resolved_entry_strict_manual_ = other.resolved_entry_strict_manual_;

    other.session_id_ = 0u;
    other.reservation_ledger_ = nullptr;
    other.has_active_candidate_ = false;
    other.published_ = false;
    other.aborted_ = true;
    other.state_ = SessionState::Aborted;
    other.active_reservation_ids_.clear();
    other.dry_run_mode_ = false;
    other.consumed_receipt_keys_.clear();
    return *this;
}

void PlanSession::initialize_load_rules_once() {
    if (load_rules_evaluated_) {
        return;
    }
    load_rules_evaluated_ = true;
    rule_init_diags_.clear();
    load_rule_audit_.clear();
    effective_request_ = request_;
    facts_ = pre_rule_facts_;

    if (request_.rules.empty()) {
        return;
    }
    if (request_.rules.size() > kMaxDeclarativeRules) {
        push_hard(rule_init_diags_, "config_limit_exceeded", "rule_count_limit_exceeded",
                  "rules.size=" + std::to_string(request_.rules.size()),
                  "max=" + std::to_string(kMaxDeclarativeRules),
                  "declarative [[rule]] count exceeds maximum limit",
                  "reduce the number of [[rule]] entries to at most " + std::to_string(kMaxDeclarativeRules));
        return;
    }

    std::set<std::string> seen_names;
    for (auto & r : effective_request_.rules) {
        std::vector<ParseDiagnostic> pdiags;
        if (!validate_compiled_rule_static(r, pdiags)) {
            for (const auto & d : pdiags) {
                if (!d.is_warning) {
                    push_hard(rule_init_diags_, d.code, "declarative_rule_validation_failed",
                              "rule:" + r.name, d.code, d.message,
                              "fix the declarative [[rule]] definition");
                    return;
                }
            }
            push_hard(rule_init_diags_, "invalid_rule", "declarative_rule_validation_failed",
                      "rule:" + r.name, "invalid_rule",
                      "declarative [[rule]] failed static validation",
                      "fix the declarative [[rule]] definition");
            return;
        }
        if (!r.compiled_expr.valid()) {
            pdiags.clear();
            if (!compile_rule_expression(r.when_expr, r.stage, r.source_file, r.line, r.col,
                                         r.compiled_expr, pdiags)) {
                const auto & d = pdiags.front();
                push_hard(rule_init_diags_, d.code, "declarative_rule_validation_failed",
                          "rule:" + r.name, d.code, d.message,
                          "fix the rule expression or stage configuration");
                return;
            }
        }
        // Normalize programmatic RuleParamSetting fields using canonical registry metadata.
        for (auto & sp : r.set_params) {
            if (const auto * desc = find_pass_descriptor(sp.pass_id)) {
                if (sp.pass_name.empty()) {
                    sp.pass_name = std::string(desc->canonical_name);
                }
                const std::string tname = "pass." + std::string(desc->canonical_name);
                std::vector<ParseDiagnostic> vdiags;
                (void) validate_toml_param_value(tname, sp.key, sp.value, r.source_file, sp.line, sp.col, vdiags);
            }
            if (sp.canonical_literal.empty()) {
                sp.canonical_literal = format_toml_value_literal(sp.value);
            }
        }
        if (!seen_names.insert(r.name).second) {
            push_hard(rule_init_diags_, "duplicate_rule_name", "declarative_rule_duplicate_name",
                      "rule:" + r.name, "duplicate_rule_name",
                      "duplicate [[rule]] name '" + r.name + "'",
                      "assign unique names to all [[rule]] blocks");
            return;
        }
    }

    // Derive pre-rule environment class once against frozen pre_rule_facts_ so stage="load" rules
    // evaluate deterministically against pre-rule facts.
    PolicyEnvClass pre_rule_env = PolicyEnvClass::CpuFallback;
    bool pre_hs = false;
    double pre_cov = 0.0;
    std::uint64_t pre_vram = 0ULL;
    derive_env_classification(request_, pre_rule_facts_, pre_rule_env, pre_hs, pre_cov, pre_vram);

    // Sync normalized & compiled rules back to base copy before evaluating load-stage rules once.
    RequestedConfig base_with_compiled = request_;
    base_with_compiled.rules = effective_request_.rules;
    evaluate_load_stage_rules(base_with_compiled, pre_rule_facts_, pre_rule_env,
                              effective_request_, load_rule_audit_);

    // Synchronize effective planning facts_ with load-stage rule transitions that affect
    // topology/paging facts (pre_rule_facts_ remains frozen for audit/reproducibility).
    if (has_applied_load_rules()) {
        if (contains_pass(effective_request_.explicit_disable_passes, PassId::MoePagedPool) &&
            !contains_pass(request_.explicit_disable_passes, PassId::MoePagedPool)) {
            facts_.topology.ppr_experts_enabled = false;
        } else if (contains_pass(effective_request_.explicit_enable_passes, PassId::MoePagedPool) &&
                   !contains_pass(request_.explicit_enable_passes, PassId::MoePagedPool)) {
            facts_.topology.ppr_experts_enabled = true;
        }
        if (const auto it = effective_request_.field_intents.find("pass.guard.device_placement.ngl");
            it != effective_request_.field_intents.end() &&
            it->second.source == ValueSource::RuleLoad &&
            it->second.resolved_literal == "0") {
            facts_.topology.devices.clear();
            facts_.topology.physical_topology = PhysicalTopology::CpuOnly;
            facts_.topology.backend = BackendKind::Cpu;
            facts_.topology.primary_device_idx = -1;
            facts_.workload.kv_offload_gpu = false;
        }
    }
}

bool PlanSession::prepare_load_rules(std::vector<ConflictDiagnostic> & out_diags) {
    initialize_load_rules_once();
    if (!rule_init_diags_.empty()) {
        out_diags.insert(out_diags.end(), rule_init_diags_.begin(), rule_init_diags_.end());
        state_ = SessionState::Aborted;
        aborted_ = true;
        return false;
    }
    return true;
}

bool PlanSession::refresh_facts_after_load_rules(const ExecutionFacts & updated_facts) {
    if (!load_rules_evaluated_ || initialized_ || published_ || aborted_) {
        return false;
    }
    facts_ = updated_facts;
    baseline_sample_epoch_ = compute_baseline_sample_epoch(facts_);
    return true;
}

bool PlanSession::has_applied_load_rules() const noexcept {
    for (const auto & rec : load_rule_audit_) {
        if (!rec.applied_actions.empty()) {
            return true;
        }
    }
    return false;
}

void PlanSession::set_joint_capacity_inputs(const KvAutoPlanInput & kv_auto_in,
                                            std::vector<VramDeviceSamplePoint1> pre_kv_devices,
                                            std::vector<VramDeviceSamplePoint2> post_kv_devices,
                                            std::optional<HostBudgetPlanInput> host_budget_in) {
    joint_kv_auto_input_ = kv_auto_in;
    joint_pre_kv_devices_ = std::move(pre_kv_devices);
    joint_post_kv_devices_ = std::move(post_kv_devices);
    joint_host_budget_input_ = std::move(host_budget_in);
}

void PlanSession::initialize_fallback_queue() {
    if (initialized_) {
        return;
    }
    initialized_ = true;
    fallback_queue_.clear();
    queue_init_diags_.clear();
    has_preferred_choice_ = false;
    preferred_kv_path_.clear();
    preferred_spec_strategy_.clear();
    preferred_draft_identity_key_.clear();
    preferred_cs_tokens_ = 0u;
    preferred_cs_granularity_.clear();
    preferred_cold_cpu_mode_.clear();
    preferred_async_h2d_mode_.clear();
    preferred_async_dual_branch_mode_.clear();
    preferred_candidate_id_.clear();
    spec_cliff_demoted_detail_.clear();
    visited_execution_dedup_keys_.clear();
    precheck_pruned_reasons_.clear();

    // Normalize single-instance entry selection and invoke registered entry orchestration.
    NormalizedEntrySelection norm_entry{};
    if (!normalize_entry_selection(effective_request_, norm_entry, queue_init_diags_)) {
        return;
    }
    EntryPassOutput entry_out{};
    if (!invoke_entry_pass(norm_entry, effective_request_, facts_, entry_out, queue_init_diags_)) {
        return;
    }
    resolved_entry_pass_id_ = norm_entry.entry_pass_id;
    resolved_entry_origin_ = norm_entry.origin;
    resolved_entry_is_custom_ = norm_entry.is_custom_entry;
    resolved_entry_strict_manual_ = entry_out.strict_manual;

    if (norm_entry.is_custom_entry) {
        // Apply bounded declarative outputs from the custom entry pass into effective_request_
        // while preserving all safety guards, policy locks, and user explicit exclusions.
        for (PassId pid : entry_out.excluded_passes) {
            if (!contains_pass(effective_request_.explicit_disable_passes, pid)) {
                effective_request_.explicit_disable_passes.push_back(pid);
            }
        }
        for (PassId pid : entry_out.required_passes) {
            if (!contains_pass(effective_request_.explicit_disable_passes, pid) &&
                !contains_pass(effective_request_.explicit_enable_passes, pid)) {
                effective_request_.explicit_enable_passes.push_back(pid);
            }
        }
        for (const auto & [qk, lit] : entry_out.soft_preferences) {
            if (effective_request_.field_intents.find(qk) == effective_request_.field_intents.end()) {
                FieldProvenance fp{};
                fp.qualified_key = qk;
                fp.intent_state = (lit == "auto") ? ValueIntentState::ExplicitAuto : ValueIntentState::ExplicitValue;
                fp.source = ValueSource::MetaPresetLayer;
                fp.resolved_literal = lit;
                fp.reason = "custom_entry_soft_preference:" + norm_entry.entry_pass_id;
                effective_request_.field_intents[qk] = std::move(fp);
            }
        }
        if (entry_out.strict_manual) {
            effective_request_.entry_mode = EntryMode::Manual;
        }
        effective_request_.plan_base_intent = PlanBaseIntent::CustomEntryPass;
    }

    const ResolvedFieldTable tbl = resolve_effective_fields(effective_request_, facts_);
    const bool is_manual_mode = resolved_entry_strict_manual_ || (effective_request_.entry_mode == EntryMode::Manual);
    const bool is_auto_mode = !is_manual_mode;
    const std::string spec_mode = tbl.get_str("pass.spec.auto_select.mode", "off");
    const std::string spec_strategy = tbl.get_str("pass.spec.auto_select.strategy", "auto");
    const bool spec_strategy_locked =
        tbl.is_explicit_value("pass.spec.auto_select.strategy") && (spec_strategy != "auto");
    const std::string cold_dtype = tbl.get_str("pass.kv.tiered_m3.cold_dtype", "off");
    const bool sparse_kv = tbl.get_bool("pass.kv.tiered_m3.sparse", false);
    const bool kv_auto_exact = tbl.get_bool("pass.cap.joint_solver.kv_auto_exact", false);
    const std::string kv_mode = tbl.get_str("pass.cap.joint_solver.kv_offload_mode", "tier_a");
    const bool has_cold_or_sparse = (cold_dtype != "off" || sparse_kv);
    const std::string canonical_explicit_spec =
        canonicalize_spec_type_token(effective_request_.explicit_spec_type);
    const bool explicit_spec_none =
        (canonical_explicit_spec == "none" || canonical_explicit_spec == "off");
    const bool explicit_spec_active = !canonical_explicit_spec.empty() && !explicit_spec_none;
    const bool has_explicit_external_draft =
        effective_request_.has_explicit_draft_model ||
        std::any_of(
            facts_.draft_candidates.begin(), facts_.draft_candidates.end(),
            [](const DraftCandidateInfo & dc) {
                return dc.source_kind == DraftSourceKind::ExplicitExternalPath;
            });

    // PassRegistry self-declaration discovery for entry.auto (zero hardcoded model lists;
    // sorted by (preferred_rank, canonical_name) so PassRegistry declaration order never matters).
    std::vector<const PassDescriptor *> auto_candidates_reg;
    for (const auto & desc : pass_registry()) {
        if (!desc.is_meta_pass && desc.participates_in_auto) {
            auto_candidates_reg.push_back(&desc);
        }
    }
    std::sort(auto_candidates_reg.begin(), auto_candidates_reg.end(),
              [](const PassDescriptor * a, const PassDescriptor * b) {
                  if (a->preferred_rank != b->preferred_rank) {
                      return a->preferred_rank < b->preferred_rank;
                  }
                  return a->canonical_name < b->canonical_name;
              });

    bool registry_qsa_matched = false;
    bool registry_spec_participates = false;
    for (const PassDescriptor * desc : auto_candidates_reg) {
        const bool pred_ok = (desc->activation_predicate == nullptr) || desc->activation_predicate(facts_);
        if (desc->id == PassId::KvStreamingQsa && pred_ok) {
            registry_qsa_matched = true;
        }
        if (desc->id == PassId::SpecAutoSelect && pred_ok) {
            registry_spec_participates = true;
        }
    }

    const bool base_is_auto_entry =
        effective_request_.meta_preset_base.empty() ||
        effective_request_.meta_preset_base == "auto";
    const bool intent_allows_auto_entry =
        (effective_request_.plan_base_intent == PlanBaseIntent::NoBaseDefault) ||
        (effective_request_.plan_base_intent == PlanBaseIntent::ExplicitAuto);
    const bool allow_auto_discovery =
        is_auto_mode &&
        base_is_auto_entry &&
        intent_allows_auto_entry &&
        !effective_request_.strict_exact;

    // Validate strict manual mode fail-closed rules on unresolved fallback switches.
    const std::string qsa_mode = tbl.get_str("pass.kv.streaming_qsa.mode", "off");
    const bool qsa_explicit_on =
        contains_pass(effective_request_.explicit_enable_passes, PassId::KvStreamingQsa) ||
        (qsa_mode == "on" && tbl.is_explicit_value("pass.kv.streaming_qsa.mode"));
    const bool qsa_explicit_off =
        contains_pass(effective_request_.explicit_disable_passes, PassId::KvStreamingQsa) ||
        (qsa_mode == "off" && tbl.is_explicit_value("pass.kv.streaming_qsa.mode"));
    const bool qsa_explicit_auto =
        !qsa_explicit_on && !qsa_explicit_off &&
        (qsa_mode == "auto" && tbl.is_user_set("pass.kv.streaming_qsa.mode"));

    const bool cli_spec_overrides_lower_off =
        explicit_spec_active && is_spec_disable_strictly_lower_than_cli(effective_request_);
    const bool spec_pass_disabled = explicit_spec_none ||
        (!cli_spec_overrides_lower_off &&
         contains_pass(effective_request_.explicit_disable_passes, PassId::SpecAutoSelect));
    const bool spec_explicitly_off = spec_pass_disabled ||
        (!cli_spec_overrides_lower_off &&
         !has_explicit_external_draft &&
         (spec_mode == "off" && tbl.is_explicit_value("pass.spec.auto_select.mode")));
    const bool spec_user_requested = !spec_explicitly_off &&
        (explicit_spec_active || spec_strategy_locked ||
         spec_mode == "on" || spec_mode == "auto" ||
         contains_pass(effective_request_.explicit_enable_passes, PassId::SpecAutoSelect));

    if (is_manual_mode) {
        if (qsa_explicit_auto) {
            push_hard(queue_init_diags_, "hard_conflict", "manual_mode_unresolved_fallback",
                      "[plan].entry_mode=\"manual\"", "pass.kv.streaming_qsa.mode=\"auto\"",
                      "strict manual mode forbids unresolved automatic KV streaming selection",
                      "lock [pass.kv.streaming_qsa].mode = \"on\" or \"off\", or switch to entry_mode = \"auto\"");
            return;
        }
        if (kv_mode == "auto" && tbl.is_user_set("pass.cap.joint_solver.kv_offload_mode")) {
            push_hard(queue_init_diags_, "hard_conflict", "manual_mode_unresolved_fallback",
                      "[plan].entry_mode=\"manual\"", "pass.cap.joint_solver.kv_offload_mode=\"auto\"",
                      "strict manual mode forbids automatic KV tier fallback selection",
                      "lock a concrete kv_offload_mode (\"tier_a\"/\"b1_hybrid\"/\"b2_paged\"/\"off\") or switch to entry_mode = \"auto\"");
            return;
        }
        const bool has_concrete_manual_spec =
            explicit_spec_active || spec_strategy_locked ||
            (has_explicit_external_draft && spec_mode != "auto");
        if (spec_user_requested && !has_concrete_manual_spec) {
            push_hard(queue_init_diags_, "hard_conflict", "manual_mode_unresolved_fallback",
                      "[plan].entry_mode=\"manual\"", "pass.spec.auto_select(strategy=\"auto\")",
                      "strict manual mode forbids automatic speculative draft selection/fallback without a locked strategy",
                      "lock [pass.spec.auto_select].strategy (e.g. \"draft-mtp\", \"chained_mtp\", \"ngram-mod\", \"external\") or switch to entry_mode = \"auto\"");
            return;
        }
        if (tbl.get_str("pass.moe.cold_cpu.mode", "off") == "auto" &&
            tbl.is_user_set("pass.moe.cold_cpu.mode")) {
            push_hard(queue_init_diags_, "hard_conflict", "manual_mode_unresolved_fallback",
                      "[plan].entry_mode=\"manual\"", "pass.moe.cold_cpu.mode=\"auto\"",
                      "strict manual mode forbids automatic Cold-CPU fallback selection",
                      "lock [pass.moe.cold_cpu].mode = \"on\" or \"off\", or switch to entry_mode = \"auto\"");
            return;
        }
        if (tbl.get_str("pass.kv.elastic_tail.borrow", "off") == "auto" &&
            tbl.is_user_set("pass.kv.elastic_tail.borrow")) {
            push_hard(queue_init_diags_, "hard_conflict", "manual_mode_unresolved_fallback",
                      "[plan].entry_mode=\"manual\"", "pass.kv.elastic_tail.borrow=\"auto\"",
                      "strict manual mode forbids automatic elastic KV tail fallback selection",
                      "lock [pass.kv.elastic_tail].borrow = \"on\" or \"off\", or switch to entry_mode = \"auto\"");
            return;
        }
    }

    // Validate consistency between explicit --spec-type and explicit [pass.spec.auto_select].strategy.
    if (explicit_spec_active && spec_strategy_locked) {
        const std::string & st = canonical_explicit_spec;
        bool compatible = false;
        if (spec_strategy == "draft-mtp") {
            compatible = (st == "draft-mtp");
        } else if (spec_strategy == "chained_mtp") {
            compatible = (st == "chained(ngram+draft-mtp)");
        } else if (spec_strategy == "ngram-mod") {
            compatible = is_ngram_spec_kind(st);
        } else if (spec_strategy == "external") {
            compatible = !is_builtin_mtp_spec_kind(st) && !is_ngram_spec_kind(st);
        }
        if (!compatible) {
            push_hard(queue_init_diags_, "hard_conflict", "spec_strategy_conflicts_with_spec_type",
                      "pass.spec.auto_select.strategy=\"" + spec_strategy + "\"",
                      "explicit_spec_type=\"" + st + "\"",
                      "explicit [pass.spec.auto_select].strategy conflicts with explicit --spec-type",
                      "align strategy and --spec-type or leave one set to \"auto\"");
            return;
        }
    }

    const bool auto_discovered_spec =
        allow_auto_discovery &&
        is_param_auto_enumerable("pass.spec.auto_select", "mode") &&
        registry_qsa_matched &&
        registry_spec_participates &&
        !spec_explicitly_off &&
        !has_cold_or_sparse &&
        (facts_.workload.entrypoint != EntrypointKind::DirectCApi);

    const bool explicit_md_without_spec_auto =
        !explicit_spec_active && !explicit_spec_none &&
        has_explicit_external_draft &&
        (spec_mode == "off") &&
        !auto_discovered_spec &&
        !contains_pass(effective_request_.explicit_disable_passes, PassId::SpecAutoSelect);
    const bool legacy_blocked_spec =
        effective_request_.legacy_entrypoint_compat &&
        !explicit_spec_active &&
        !explicit_md_without_spec_auto &&
        (effective_request_.meta_preset_base == "exact" || kv_auto_exact || kv_mode == "b2_paged" ||
         cold_dtype != "off" || sparse_kv);

    const bool spec_enabled = !spec_explicitly_off &&
        (explicit_spec_active || spec_strategy_locked || explicit_md_without_spec_auto ||
         spec_mode == "on" || spec_mode == "auto" ||
         contains_pass(effective_request_.explicit_enable_passes, PassId::SpecAutoSelect) ||
         auto_discovered_spec);

    // Separate forbidding speculation disable (spec_forbids_none) from locking a single draft identity:
    // - Explicit mode="on" with -md and NO explicit strategy="auto" locks that single external draft;
    // - Explicit mode="on" + explicit strategy="auto" with -md prefers the explicit draft first,
    //   permits switching among legal drafts on failure, and forbids falling back to DraftSourceKind::None.
    const bool spec_strategy_explicit_auto =
        tbl.is_user_set("pass.spec.auto_select.strategy") && (spec_strategy == "auto");
    const bool spec_locked_single_identity =
        explicit_spec_active || spec_strategy_locked || explicit_md_without_spec_auto ||
        is_manual_mode ||
        (spec_mode == "on" && has_explicit_external_draft && !spec_strategy_explicit_auto);
    const bool spec_forbids_none =
        spec_locked_single_identity || (spec_mode == "on");
    const bool yield_allowed = !spec_forbids_none && !explicit_spec_none;
    spec_locked_single_identity_ = spec_locked_single_identity;
    spec_forbids_none_ = spec_forbids_none;
    spec_pass_disabled_ = spec_pass_disabled;

    // Evaluate KV-path choices (Streaming QSA layouts vs Resident KV).
    const bool fa_active = (tbl.get_str("pass.guard.device_placement.flash_attn", "auto") != "off") &&
                           (facts_.topology.backend != BackendKind::Cpu);
    const bool tiered_dis = contains_pass(effective_request_.explicit_disable_passes, PassId::KvTieredM3);
    const bool tiered_requested = !tiered_dis &&
        (kv_mode == "b2_paged" || cold_dtype != "off" || sparse_kv ||
         contains_pass(effective_request_.explicit_enable_passes, PassId::KvTieredM3));
    const bool kv_mode_explicit_non_auto =
        tbl.is_explicit_value("pass.cap.joint_solver.kv_offload_mode") && (kv_mode != "auto");

    const bool qsa_admitted = is_streaming_qsa_scope_admitted(facts_, fa_active);
    const bool prefill_first_bypass_qsa = facts_.workload.prefer_prefill && !qsa_explicit_on;
    const bool qsa_auto_discovered =
        allow_auto_discovery &&
        is_param_auto_enumerable("pass.kv.streaming_qsa", "mode") &&
        registry_qsa_matched &&
        qsa_admitted &&
        !prefill_first_bypass_qsa &&
        !qsa_explicit_off &&
        !tiered_requested &&
        !kv_mode_explicit_non_auto;
    const bool qsa_auto_requested =
        !is_manual_mode && !prefill_first_bypass_qsa && !qsa_explicit_off &&
        !tiered_requested && !kv_mode_explicit_non_auto &&
        ((qsa_mode == "auto") || qsa_auto_discovered);

    const std::string resident_kv_path = tiered_requested
        ? std::string("tiered_m3")
        : ((kv_mode == "b1_hybrid") ? std::string("b1_hybrid") : std::string("dense_l0"));

    struct KvPathOption {
        std::string   kv_path;
        bool          use_streaming_qsa = false;
        std::uint32_t cs_tokens         = 0u;
        double        cs_ratio          = 0.0;
        std::string   cs_granularity    = "low";
        bool          fits_in_cs_bypass = false;
        std::uint32_t cs_step_index     = 0u;
        std::string   kv_yield_reason;
    };
    std::vector<KvPathOption> kv_options;
    bool any_streaming_long_ctx = false;

    std::vector<ConflictDiagnostic> init_pb_diags;
    const std::vector<PoolBudgetResult> init_pool_budgets =
        resolve_all_pool_budgets(effective_request_, facts_, reservation_ledger_, init_pb_diags);

    std::uint32_t init_eff_ubatch = (facts_.workload.n_ubatch > 0u) ? facts_.workload.n_ubatch : 512u;
    if (guard_hw_compat_adreno_active(facts_)) {
        const std::int64_t req_ub = tbl.get_i64("pass.guard.hw_compat.adreno_max_ubatch", 8);
        if (tbl.is_explicit_value("pass.guard.hw_compat.adreno_max_ubatch")) {
            if (req_ub > 0) {
                init_eff_ubatch = std::min<std::uint32_t>(
                    init_eff_ubatch, static_cast<std::uint32_t>(std::min<std::int64_t>(req_ub, 512)));
            }
        } else {
            init_eff_ubatch = std::min<std::uint32_t>(init_eff_ubatch, 8u);
        }
    }

    if (qsa_explicit_on) {
        if (!qsa_admitted) {
            // Keep locked Streaming option so ConflictValidator emits exact hard diagnostic
            // (class3_predicate_unmet_kv_streaming_qsa / kv_streaming_qsa_scope_unmet).
            KvPathOption opt{};
            opt.kv_path = "streaming_qsa";
            opt.use_streaming_qsa = true;
            opt.cs_granularity = tbl.get_str("pass.kv.streaming_qsa.granularity", "low");
            kv_options.push_back(std::move(opt));
        } else {
            const bool allow_cs_step_down =
                !is_manual_mode && is_param_auto_enumerable("pass.kv.streaming_qsa", "cs_tokens");
            const auto cs_eval = evaluate_streaming_cs_layouts(tbl, facts_, allow_cs_step_down);
            if (cs_eval.fits_in_cs_bypass) {
                push_hard(queue_init_diags_, "hard_conflict",
                          is_manual_mode
                              ? "manual_mode_streaming_fits_in_cs_bypass"
                              : "locked_streaming_fits_in_cs_bypass",
                          is_manual_mode
                              ? "[plan].entry_mode=\"manual\" + pass.kv.streaming_qsa(mode=\"on\")"
                              : "pass.kv.streaming_qsa(explicit_on)",
                          "eff_kv_size=" + std::to_string(cs_eval.eff_kv_size) + " (fits_in_cs_bypass=true)",
                          "explicitly locked kv.streaming_qsa cannot activate because resolved CS size covers the full context (fits_in_cs)",
                          "lower [pass.kv.streaming_qsa].cs_ratio / cs_tokens, increase context size, or set mode = \"auto\"");
                return;
            }
            any_streaming_long_ctx = true;
            for (std::size_t li = 0u; li < cs_eval.layouts.size(); ++li) {
                KvPathOption opt{};
                opt.kv_path = "streaming_qsa";
                opt.use_streaming_qsa = true;
                opt.cs_tokens = cs_eval.layouts[li].cs_tokens;
                opt.cs_ratio = cs_eval.layouts[li].cs_ratio;
                opt.cs_granularity = cs_eval.layouts[li].granularity;
                opt.cs_step_index = static_cast<std::uint32_t>(li);
                opt.kv_yield_reason = "explicit_streaming_qsa_on";
                kv_options.push_back(std::move(opt));
            }
        }
    } else if (qsa_auto_requested && qsa_admitted) {
        const bool allow_cs_step_down = is_param_auto_enumerable("pass.kv.streaming_qsa", "cs_tokens");
        const auto cs_eval = evaluate_streaming_cs_layouts(tbl, facts_, allow_cs_step_down);
        if (cs_eval.fits_in_cs_bypass) {
            KvPathOption opt{};
            opt.kv_path = resident_kv_path;
            opt.use_streaming_qsa = false;
            opt.fits_in_cs_bypass = true;
            opt.kv_yield_reason = "streaming_fits_in_cs_bypass";
            kv_options.push_back(std::move(opt));
        } else if (cs_eval.eff_kv_size > 0u) {
            // Evaluate KV-yield cliff and select largest legal CS ratio that crosses a positive cliff.
            StreamingCsSelectionInput ssel_in{};
            ssel_in.facts = facts_;
            ssel_in.request = effective_request_;
            ssel_in.precomputed_pool_budgets = init_pool_budgets;
            ssel_in.eff_kv_size = cs_eval.eff_kv_size;
            ssel_in.requested_granularity = tbl.get_str("pass.kv.streaming_qsa.granularity", "low");
            ssel_in.effective_ubatch = init_eff_ubatch;
            ssel_in.has_explicit_cs_lock = cs_eval.cs_tokens_explicit || cs_eval.cs_ratio_explicit;
            if (ssel_in.has_explicit_cs_lock && !cs_eval.layouts.empty()) {
                ssel_in.locked_cs_tokens = cs_eval.layouts.front().cs_tokens;
                ssel_in.locked_cs_ratio = cs_eval.layouts.front().cs_ratio;
            }
            ssel_in.allow_step_down = allow_cs_step_down;
            const StreamingCsSelectionResult ssel = select_optimal_streaming_cs_ratio(ssel_in);
            if (ssel.fits_in_cs_bypass) {
                KvPathOption opt{};
                opt.kv_path = resident_kv_path;
                opt.use_streaming_qsa = false;
                opt.fits_in_cs_bypass = true;
                opt.kv_yield_reason = ssel.reason;
                kv_options.push_back(std::move(opt));
            } else if (ssel.activate_streaming && !ssel.candidate_layouts.empty()) {
                any_streaming_long_ctx = true;
                for (std::size_t li = 0u; li < ssel.candidate_layouts.size(); ++li) {
                    KvPathOption opt{};
                    opt.kv_path = "streaming_qsa";
                    opt.use_streaming_qsa = true;
                    opt.cs_tokens = ssel.candidate_layouts[li].cs_tokens;
                    opt.cs_ratio = ssel.candidate_layouts[li].cs_ratio;
                    opt.cs_granularity = ssel.candidate_layouts[li].granularity;
                    opt.cs_step_index = static_cast<std::uint32_t>(li);
                    opt.kv_yield_reason = ssel.candidate_layouts[li].yield_reason;
                    kv_options.push_back(std::move(opt));
                }
                KvPathOption res_opt{};
                res_opt.kv_path = resident_kv_path;
                res_opt.use_streaming_qsa = false;
                res_opt.kv_yield_reason = "fallback_resident_kv";
                kv_options.push_back(std::move(res_opt));
            } else {
                KvPathOption res_opt{};
                res_opt.kv_path = resident_kv_path;
                res_opt.use_streaming_qsa = false;
                res_opt.kv_yield_reason = ssel.reason;
                kv_options.push_back(std::move(res_opt));
            }
        } else {
            any_streaming_long_ctx = true;
            for (std::size_t li = 0u; li < cs_eval.layouts.size(); ++li) {
                KvPathOption opt{};
                opt.kv_path = "streaming_qsa";
                opt.use_streaming_qsa = true;
                opt.cs_tokens = cs_eval.layouts[li].cs_tokens;
                opt.cs_ratio = cs_eval.layouts[li].cs_ratio;
                opt.cs_granularity = cs_eval.layouts[li].granularity;
                opt.cs_step_index = static_cast<std::uint32_t>(li);
                kv_options.push_back(std::move(opt));
            }
            KvPathOption res_opt{};
            res_opt.kv_path = resident_kv_path;
            res_opt.use_streaming_qsa = false;
            kv_options.push_back(std::move(res_opt));
        }
    } else {
        KvPathOption res_opt{};
        res_opt.kv_path = resident_kv_path;
        res_opt.use_streaming_qsa = false;
        kv_options.push_back(std::move(res_opt));
    }

    // Build authorized draft options.
    struct DraftOption {
        std::string     fallback_id;
        std::string     spec_strategy; // "none" | "chained_mtp" | "draft-mtp" | "ngram-mod" | "external"
        std::string     spec_kind;
        std::string     model_path;
        DraftSourceKind source_kind = DraftSourceKind::None;
        std::uint64_t   draft_vram_bytes = 0ULL;
        std::uint64_t   draft_compute_slack_bytes = 0ULL;
        std::int32_t    target_device_idx = -1;
        bool            shares_target_lm_head = false;
    };
    std::vector<DraftOption> draft_options;
    const bool mtp_hw_eligible =
        (facts_.model.n_layer_nextn > 0u) && facts_.model.arch_supports_mtp_graph;

    // Direct C API entrypoint does not orchestrate speculative draft contexts.
    if (facts_.workload.entrypoint == EntrypointKind::DirectCApi) {
        if (spec_enabled && !yield_allowed && !legacy_blocked_spec) {
            push_hard(queue_init_diags_, "hard_conflict", "direct_capi_spec_unsupported",
                      "entrypoint=direct_c_api",
                      explicit_spec_active ? effective_request_.explicit_spec_type : "spec_mode=on",
                      "Direct C API context initialization does not orchestrate speculative draft contexts",
                      "disable speculative decoding or use llama-server / llama-cli entrypoint");
            return;
        }
        draft_options.push_back(DraftOption{"none", "none", "", "", DraftSourceKind::None, 0ULL, 0ULL, -1, false});
    } else if (!spec_enabled || (has_cold_or_sparse && yield_allowed) || legacy_blocked_spec) {
        draft_options.push_back(DraftOption{"none", "none", "", "", DraftSourceKind::None, 0ULL, 0ULL, -1, false});
    } else {
        // Per-option recurrent rollback admission runs after building draft_options below
        // (evaluating replay-capable built-in MTP vs non-replay external/ngram drafts accurately).
        {
            auto source_rank = [](DraftSourceKind k) noexcept -> int {
                switch (k) {
                    case DraftSourceKind::ExplicitExternalPath:   return 0;
                    case DraftSourceKind::BuiltinMtp:             return 1;
                    case DraftSourceKind::AutoDiscoveredExternal: return 2;
                    case DraftSourceKind::ZeroCostNgram:          return 3;
                    case DraftSourceKind::None:                   return 4;
                }
                return 5;
            };

            std::vector<DraftCandidateInfo> sorted_drafts = facts_.draft_candidates;
            std::sort(sorted_drafts.begin(), sorted_drafts.end(),
                      [&](const DraftCandidateInfo & a, const DraftCandidateInfo & b) {
                          const int ra = source_rank(a.source_kind);
                          const int rb = source_rank(b.source_kind);
                          if (ra != rb) return ra < rb;
                          if (a.spec_kind != b.spec_kind) return a.spec_kind < b.spec_kind;
                          if (a.model_path != b.model_path) return a.model_path < b.model_path;
                          if (a.target_device_idx != b.target_device_idx) return a.target_device_idx < b.target_device_idx;
                          if (a.weight_vram_bytes != b.weight_vram_bytes) return a.weight_vram_bytes < b.weight_vram_bytes;
                          if (a.kv_vram_bytes != b.kv_vram_bytes) return a.kv_vram_bytes < b.kv_vram_bytes;
                          if (a.compute_slack_bytes != b.compute_slack_bytes) return a.compute_slack_bytes < b.compute_slack_bytes;
                          if (a.shared_lm_head_bytes != b.shared_lm_head_bytes) return a.shared_lm_head_bytes < b.shared_lm_head_bytes;
                          if (a.shares_target_lm_head != b.shares_target_lm_head) return a.shares_target_lm_head < b.shares_target_lm_head;
                          return a.pre_load_compat_checked < b.pre_load_compat_checked;
                      });

            const std::optional<std::uint32_t> target_pool =
                find_device_mem_pool_id(facts_, facts_.topology.primary_device_idx);

            std::map<std::string, DraftCandidateInfo> seen_draft_identity;
            std::vector<DraftOption> eligible_choices;
            const DraftCandidateInfo * supplied_mtp_dc = nullptr;

            auto compute_draft_option = [&](const DraftCandidateInfo & dc, DraftOption & out_opt) -> bool {
                const std::int32_t eff_dev =
                    (dc.source_kind == DraftSourceKind::ZeroCostNgram)
                        ? -1
                        : ((dc.target_device_idx >= 0) ? dc.target_device_idx : facts_.topology.primary_device_idx);
                // Keep resident draft bytes (weights + KV + indexer - shared_deduct) strictly separate
                // from compute_slack_bytes so workspace slack is billed ONCE in graph_workspace_upper_bytes.
                std::uint64_t resident_gross = 0ULL;
                std::uint64_t total_check = 0ULL;
                if (!checked_add_u64(dc.weight_vram_bytes, dc.kv_vram_bytes, resident_gross) ||
                    !checked_add_u64(resident_gross, dc.compute_slack_bytes, total_check)) {
                    push_hard(queue_init_diags_, "hard_conflict", "budget_arithmetic_overflow",
                              "draft_candidate(" + dc.spec_kind + ":" + dc.model_path + ")", "uint64_overflow",
                              "draft candidate VRAM/KV/slack bytes overflowed uint64_t",
                              "supply valid finite draft memory estimates");
                    return false;
                }
                std::uint64_t shared_deduct = 0ULL;
                if (dc.shares_target_lm_head && dc.shared_lm_head_bytes > 0ULL) {
                    const auto draft_pool = find_device_mem_pool_id(facts_, eff_dev);
                    if (target_pool.has_value() && draft_pool.has_value() && *target_pool == *draft_pool) {
                        shared_deduct = std::min(dc.weight_vram_bytes, dc.shared_lm_head_bytes);
                    }
                }
                std::uint64_t eff_resident = (resident_gross >= shared_deduct) ? (resident_gross - shared_deduct) : 0ULL;
                std::uint64_t eff_slack = dc.compute_slack_bytes;

                std::string norm_kind = canonicalize_spec_type_token(dc.spec_kind);
                std::string strat = "external";
                if (dc.source_kind == DraftSourceKind::BuiltinMtp) {
                    const BuiltinMtpVramEstimate mtp_est = estimate_builtin_mtp_vram(facts_, &dc);
                    eff_resident = std::max(eff_resident, mtp_est.resident_bytes);
                    eff_slack = std::max(eff_slack, mtp_est.compute_slack_bytes);
                    if (norm_kind == "draft-mtp") {
                        strat = "draft-mtp";
                    } else {
                        norm_kind = "chained(ngram+draft-mtp)";
                        strat = "chained_mtp";
                    }
                } else if (dc.source_kind == DraftSourceKind::ZeroCostNgram) {
                    if (norm_kind.empty()) norm_kind = "ngram-mod";
                    strat = "ngram-mod";
                } else if (norm_kind.empty()) {
                    norm_kind = "draft";
                }

                out_opt = DraftOption{
                    make_canonical_fallback_id(dc.source_kind, norm_kind, dc.model_path, eff_dev),
                    std::move(strat),
                    std::move(norm_kind),
                    dc.model_path,
                    dc.source_kind,
                    eff_resident,
                    eff_slack,
                    eff_dev,
                    dc.shares_target_lm_head && (shared_deduct > 0ULL),
                };
                return true;
            };

            for (const auto & dc : sorted_drafts) {
                if (dc.source_kind == DraftSourceKind::None) {
                    continue;
                }
                const std::int32_t eff_dev =
                    (dc.source_kind == DraftSourceKind::ZeroCostNgram)
                        ? -1
                        : ((dc.target_device_idx >= 0) ? dc.target_device_idx : facts_.topology.primary_device_idx);
                const std::string cid = make_canonical_fallback_id(dc.source_kind, dc.spec_kind, dc.model_path, eff_dev);

                if (const auto prev = seen_draft_identity.find(cid); prev != seen_draft_identity.end()) {
                    const auto & p = prev->second;
                    if (p.weight_vram_bytes != dc.weight_vram_bytes ||
                        p.kv_vram_bytes != dc.kv_vram_bytes ||
                        p.compute_slack_bytes != dc.compute_slack_bytes ||
                        p.shared_lm_head_bytes != dc.shared_lm_head_bytes ||
                        p.shares_target_lm_head != dc.shares_target_lm_head ||
                        p.pre_load_compat_checked != dc.pre_load_compat_checked) {
                        push_hard(queue_init_diags_, "hard_conflict", "conflicting_duplicate_draft_candidate",
                                  "fallback_id=" + cid, "conflicting_budget_or_compat_facts",
                                  "duplicate draft candidate identity carries conflicting budget or compatibility facts",
                                  "deduplicate draft_candidates with consistent pre-load facts");
                        return;
                    }
                    continue;
                }
                seen_draft_identity.emplace(cid, dc);

                if (dc.source_kind == DraftSourceKind::BuiltinMtp) {
                    if (!mtp_hw_eligible) {
                        continue;
                    }
                    if (!supplied_mtp_dc) {
                        supplied_mtp_dc = &dc;
                    }
                }
                if (is_eagle3_spec_kind(dc.spec_kind) && !dc.pre_load_compat_checked) {
                    if (!yield_allowed && dc.source_kind == DraftSourceKind::ExplicitExternalPath) {
                        push_hard(queue_init_diags_, "hard_conflict", "spec_eagle3_pre_load_unverified",
                                  "draft_candidate(" + dc.model_path + ")", "pre_load_compat_checked=false",
                                  "strict speculative mode requires pre-load EAGLE-3 compatibility verification",
                                  "verify draft compatibility before loading or use mode = \"auto\"");
                        return;
                    }
                    continue;
                }

                DraftOption opt{};
                if (!compute_draft_option(dc, opt)) {
                    return;
                }
                eligible_choices.push_back(std::move(opt));
            }

            const BuiltinMtpVramEstimate synth_mtp_est = mtp_hw_eligible
                ? estimate_builtin_mtp_vram(facts_, supplied_mtp_dc)
                : BuiltinMtpVramEstimate{};

            std::set<std::string> seen_ids;
            std::vector<DraftOption> full_ranked_pool;
            auto push_ranked = [&](DraftOption c) {
                if (seen_ids.insert(c.fallback_id).second) {
                    full_ranked_pool.push_back(std::move(c));
                }
            };

            // Rank 0: ExplicitExternalPath
            for (const auto & c : eligible_choices) {
                if (c.source_kind == DraftSourceKind::ExplicitExternalPath) push_ranked(c);
            }
            // Rank 1: BuiltinMtp (chained_mtp first, then pure draft-mtp, both with real non-zero VRAM)
            for (const auto & c : eligible_choices) {
                if (c.source_kind == DraftSourceKind::BuiltinMtp && c.spec_strategy == "chained_mtp") {
                    push_ranked(c);
                }
            }
            if (mtp_hw_eligible) {
                const std::int32_t pdev = facts_.topology.primary_device_idx;
                push_ranked(DraftOption{
                    make_canonical_fallback_id(DraftSourceKind::BuiltinMtp, "chained(ngram+draft-mtp)", "", pdev),
                    "chained_mtp",
                    "chained(ngram+draft-mtp)",
                    "",
                    DraftSourceKind::BuiltinMtp,
                    synth_mtp_est.resident_bytes,
                    synth_mtp_est.compute_slack_bytes,
                    pdev,
                    true,
                });
                push_ranked(DraftOption{
                    make_canonical_fallback_id(DraftSourceKind::BuiltinMtp, "draft-mtp", "", pdev),
                    "draft-mtp",
                    "draft-mtp",
                    "",
                    DraftSourceKind::BuiltinMtp,
                    synth_mtp_est.resident_bytes,
                    synth_mtp_est.compute_slack_bytes,
                    pdev,
                    true,
                });
            }
            // Rank 2: AutoDiscoveredExternal
            for (const auto & c : eligible_choices) {
                if (c.source_kind == DraftSourceKind::AutoDiscoveredExternal) push_ranked(c);
            }
            // Rank 3: ZeroCostNgram
            for (const auto & c : eligible_choices) {
                if (c.source_kind == DraftSourceKind::ZeroCostNgram) push_ranked(c);
            }
            push_ranked(DraftOption{
                make_canonical_fallback_id(DraftSourceKind::ZeroCostNgram, "ngram-mod", "", -1),
                "ngram-mod",
                "ngram-mod",
                "",
                DraftSourceKind::ZeroCostNgram,
                0ULL,
                0ULL,
                -1,
                false,
            });

            // Case A1: Explicit --spec-type lock -> exact single locked draft (preserves pure "draft-mtp"!).
            if (explicit_spec_active) {
                std::vector<std::string> req_types;
                if (!effective_request_.explicit_spec_types.empty()) {
                    for (const auto & st : effective_request_.explicit_spec_types) {
                        if (!st.empty() && st != "none" && st != "off") req_types.push_back(st);
                    }
                }
                if (req_types.empty()) {
                    const std::string & raw = canonical_explicit_spec;
                    if (raw == "chained(ngram+draft-mtp)") {
                        req_types.push_back("ngram-mod");
                        req_types.push_back("draft-mtp");
                    } else {
                        std::size_t pos = 0u;
                        while (pos < raw.size()) {
                            const std::size_t comma = raw.find(',', pos);
                            const std::string tok = (comma == std::string::npos)
                                ? raw.substr(pos) : raw.substr(pos, comma - pos);
                            if (!tok.empty() && tok != "none" && tok != "off") req_types.push_back(tok);
                            if (comma == std::string::npos) break;
                            pos = comma + 1u;
                        }
                    }
                }
                if (req_types.empty()) req_types.push_back(canonical_explicit_spec);

                std::string joined_kind;
                bool has_ext = false, has_mtp = false, has_eagle3 = false;
                std::string primary_ext_type;
                for (std::size_t i = 0u; i < req_types.size(); ++i) {
                    if (i > 0u) joined_kind.push_back(',');
                    joined_kind += req_types[i];
                    if (is_eagle3_spec_kind(req_types[i])) has_eagle3 = true;
                    if (is_builtin_mtp_spec_kind(req_types[i])) {
                        has_mtp = true;
                    } else if (!is_ngram_spec_kind(req_types[i])) {
                        has_ext = true;
                        if (primary_ext_type.empty()) primary_ext_type = req_types[i];
                    }
                }
                joined_kind = canonicalize_spec_type_token(joined_kind);
                if (has_mtp && !mtp_hw_eligible) {
                    push_hard(queue_init_diags_, "hard_conflict", "spec_explicit_target_incompatible",
                              "explicit_spec_type=\"" + joined_kind + "\"",
                              "n_layer_nextn=" + std::to_string(facts_.model.n_layer_nextn) +
                              ", arch_supports_mtp_graph=" + (facts_.model.arch_supports_mtp_graph ? "true" : "false"),
                              "explicit built-in MTP requested on model without supported NextN MTP graph",
                              "omit explicit MTP spec type or load a model with NextN MTP support");
                    return;
                }
                if (has_eagle3) {
                    for (const auto & dc : sorted_drafts) {
                        if (is_eagle3_spec_kind(dc.spec_kind) && !dc.pre_load_compat_checked) {
                            push_hard(queue_init_diags_, "hard_conflict", "spec_eagle3_pre_load_unverified",
                                      "explicit_spec_type=\"" + joined_kind + "\"", "pre_load_compat_checked=false",
                                      "explicit EAGLE-3 target failed or skipped pre-load compatibility check",
                                      "verify draft compatibility before loading");
                            return;
                        }
                    }
                }

                if (has_ext) {
                    const DraftOption * matched = nullptr;
                    for (const auto & c : full_ranked_pool) {
                        if (c.source_kind == DraftSourceKind::ExplicitExternalPath && c.spec_kind == primary_ext_type) {
                            matched = &c;
                            break;
                        }
                    }
                    if (!matched) {
                        for (const auto & c : full_ranked_pool) {
                            if (c.source_kind == DraftSourceKind::ExplicitExternalPath) {
                                matched = &c;
                                break;
                            }
                        }
                    }
                    if (!matched) {
                        for (const auto & c : full_ranked_pool) {
                            if (c.spec_kind == primary_ext_type) {
                                matched = &c;
                                break;
                            }
                        }
                    }
                    if (matched) {
                        DraftOption explicit_c = *matched;
                        explicit_c.source_kind = DraftSourceKind::ExplicitExternalPath;
                        explicit_c.spec_strategy = "external";
                        explicit_c.spec_kind = joined_kind;
                        explicit_c.fallback_id = make_canonical_fallback_id(
                            DraftSourceKind::ExplicitExternalPath, explicit_c.spec_kind,
                            explicit_c.model_path, explicit_c.target_device_idx);
                        draft_options.push_back(std::move(explicit_c));
                    } else {
                        const std::int32_t ddev = (facts_.topology.draft_device_idx >= 0)
                            ? facts_.topology.draft_device_idx : facts_.topology.primary_device_idx;
                        draft_options.push_back(DraftOption{
                            make_canonical_fallback_id(DraftSourceKind::ExplicitExternalPath, joined_kind, "", ddev),
                            "external", joined_kind, "", DraftSourceKind::ExplicitExternalPath,
                            0ULL, 0ULL, ddev, false,
                        });
                    }
                } else if (has_mtp) {
                    const std::int32_t pdev = facts_.topology.primary_device_idx;
                    const std::string strat = (joined_kind == "draft-mtp") ? "draft-mtp" : "chained_mtp";
                    const DraftOption * matched_mtp = nullptr;
                    for (const auto & c : eligible_choices) {
                        if (c.source_kind == DraftSourceKind::BuiltinMtp) {
                            matched_mtp = &c;
                            break;
                        }
                    }
                    DraftOption mtp_c = matched_mtp
                        ? *matched_mtp
                        : DraftOption{"", strat, joined_kind, "", DraftSourceKind::BuiltinMtp,
                                      synth_mtp_est.resident_bytes, synth_mtp_est.compute_slack_bytes, pdev, true};
                    mtp_c.spec_strategy = strat;
                    mtp_c.spec_kind = joined_kind;
                    mtp_c.draft_vram_bytes = std::max(mtp_c.draft_vram_bytes, synth_mtp_est.resident_bytes);
                    mtp_c.draft_compute_slack_bytes = std::max(mtp_c.draft_compute_slack_bytes, synth_mtp_est.compute_slack_bytes);
                    mtp_c.fallback_id = make_canonical_fallback_id(
                        DraftSourceKind::BuiltinMtp, mtp_c.spec_kind, mtp_c.model_path, mtp_c.target_device_idx);
                    draft_options.push_back(std::move(mtp_c));
                } else {
                    draft_options.push_back(DraftOption{
                        make_canonical_fallback_id(DraftSourceKind::ZeroCostNgram, joined_kind, "", -1),
                        "ngram-mod", joined_kind, "", DraftSourceKind::ZeroCostNgram,
                        0ULL, 0ULL, -1, false,
                    });
                }
            }
            // Case A2: Explicit [pass.spec.auto_select].strategy lock (no silent draft switching!).
            else if (spec_strategy_locked) {
                if (spec_strategy == "draft-mtp" || spec_strategy == "chained_mtp") {
                    if (!mtp_hw_eligible) {
                        push_hard(queue_init_diags_, "hard_conflict", "spec_explicit_target_incompatible",
                                  "pass.spec.auto_select.strategy=\"" + spec_strategy + "\"",
                                  "n_layer_nextn=" + std::to_string(facts_.model.n_layer_nextn) +
                                  ", arch_supports_mtp_graph=" + (facts_.model.arch_supports_mtp_graph ? "true" : "false"),
                                  "explicit built-in MTP strategy requested on model without supported NextN MTP graph",
                                  "use strategy = \"ngram-mod\" or \"auto\", or load a model with NextN MTP support");
                        return;
                    }
                    const std::string kind = (spec_strategy == "draft-mtp")
                        ? std::string("draft-mtp")
                        : std::string("chained(ngram+draft-mtp)");
                    const std::int32_t pdev = facts_.topology.primary_device_idx;
                    draft_options.push_back(DraftOption{
                        make_canonical_fallback_id(DraftSourceKind::BuiltinMtp, kind, "", pdev),
                        spec_strategy,
                        kind,
                        "",
                        DraftSourceKind::BuiltinMtp,
                        synth_mtp_est.resident_bytes,
                        synth_mtp_est.compute_slack_bytes,
                        pdev,
                        true,
                    });
                } else if (spec_strategy == "ngram-mod") {
                    draft_options.push_back(DraftOption{
                        make_canonical_fallback_id(DraftSourceKind::ZeroCostNgram, "ngram-mod", "", -1),
                        "ngram-mod",
                        "ngram-mod",
                        "",
                        DraftSourceKind::ZeroCostNgram,
                        0ULL,
                        0ULL,
                        -1,
                        false,
                    });
                } else if (spec_strategy == "external") {
                    const DraftOption * matched_ext = nullptr;
                    for (const auto & c : full_ranked_pool) {
                        if (c.source_kind == DraftSourceKind::ExplicitExternalPath ||
                            c.source_kind == DraftSourceKind::AutoDiscoveredExternal) {
                            matched_ext = &c;
                            break;
                        }
                    }
                    if (!matched_ext) {
                        push_hard(queue_init_diags_, "hard_conflict", "spec_explicit_target_incompatible",
                                  "pass.spec.auto_select.strategy=\"external\"",
                                  "draft_candidates=none",
                                  "explicit external speculative strategy requested with no eligible external draft model",
                                  "supply a compatible external draft model (-md) or switch strategy");
                        return;
                    }
                    draft_options.push_back(*matched_ext);
                }
            }
            // Case B: Locked explicit external draft (-md with mode="on" or explicit_md_without_spec_auto).
            else if (spec_locked_single_identity) {
                if (!full_ranked_pool.empty()) {
                    draft_options.push_back(full_ranked_pool.front());
                }
            }
            // Case C: mode="on" + strategy="auto" (forbids None; allows switching among legal drafts!).
            else if (spec_forbids_none) {
                draft_options = std::move(full_ranked_pool);
            }
            // Case D: Auto mode -> full legal draft chain ending in None.
            else {
                draft_options = std::move(full_ranked_pool);
                draft_options.push_back(DraftOption{
                    "none", "none", "", "", DraftSourceKind::None, 0ULL, 0ULL, -1, false,
                });
            }
        }
    }

    // Filter out speculative draft options whose recurrent rollback capabilities require DisableSpec
    // when speculation is allowed to yield; locked speculative options remain so ConflictValidator
    // emits the explicit hard conflict diagnostic.
    if (facts_.model.recurrent_rollback_caps.has_recurrent_layers && yield_allowed) {
        std::vector<DraftOption> safe_draft_options;
        safe_draft_options.reserve(draft_options.size() + 1u);
        bool has_none_opt = false;
        for (auto & opt : draft_options) {
            if (opt.source_kind == DraftSourceKind::None) {
                has_none_opt = true;
                safe_draft_options.push_back(std::move(opt));
                continue;
            }
            const std::uint32_t strat_def_max =
                (opt.spec_strategy == "draft-mtp") ? 2u :
                ((opt.spec_strategy == "chained_mtp" || opt.spec_strategy == "ngram-mod") ? 8u : 15u);
            const std::uint32_t req_depth =
                (facts_.workload.requested_spec_draft_max > 0u)
                    ? facts_.workload.requested_spec_draft_max
                    : strat_def_max;
            const bool req_cross =
                (facts_.workload.n_ubatch > 0u) && ((1u + req_depth) > facts_.workload.n_ubatch);
            auto eff_rcaps = facts_.model.recurrent_rollback_caps;
            if (!facts_.model.has_explicit_recurrent_rollback_caps &&
                eff_rcaps.has_recurrent_layers && eff_rcaps.max_reject_depth == 0u &&
                (opt.source_kind == DraftSourceKind::BuiltinMtp ||
                 opt.spec_kind.find("draft-mtp") != std::string::npos ||
                 opt.spec_kind.find("draft-eagle3") != std::string::npos)) {
                const std::string & arch = facts_.gguf_arch_tag;
                const bool arch_uses_replay =
                    (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" ||
                     arch == "clovermoe" || arch == "kimi-k3" || arch == "kimi-k31" ||
                     arch == "glm5-next" || arch == "bailingmoe3" || arch == "raon1-mini");
                if (arch_uses_replay) {
                    eff_rcaps.supports_replay_rollback = true;
                    eff_rcaps.max_reject_depth = (facts_.workload.requested_spec_draft_max > 0u)
                        ? facts_.workload.requested_spec_draft_max
                        : 2u;
                }
            }
            const auto rb = evaluate_recurrent_spec_rollback_boundary(
                eff_rcaps, req_depth, req_cross, facts_.workload.n_parallel > 1u);
            if (rb.action != RecurrentRollbackAction::DisableSpec) {
                safe_draft_options.push_back(std::move(opt));
            }
        }
        if (safe_draft_options.empty() || !has_none_opt) {
            if (safe_draft_options.empty()) {
                safe_draft_options.push_back(DraftOption{
                    "none", "none", "", "", DraftSourceKind::None, 0ULL, 0ULL, -1, false,
                });
            }
        }
        draft_options = std::move(safe_draft_options);
    }

    // Derive shared execution-difference dimensions for canonical multi-dimensional deduplication.
    const std::uint32_t phys_moe_layers =
        (facts_.model.n_physical_moe_layers > 0u)
            ? facts_.model.n_physical_moe_layers
            : ((facts_.model.n_layer_physical > 0u) ? facts_.model.n_layer_physical : facts_.model.n_layer_logical);
    const bool base_paged_moe =
        facts_.model.is_moe && facts_.topology.ppr_experts_enabled &&
        !contains_pass(effective_request_.explicit_disable_passes, PassId::MoePagedPool) &&
        (tbl.derived_env == PolicyEnvClass::TypeC ||
         tbl.derived_env == PolicyEnvClass::CpuFallback ||
         tbl.vram_coverage_ratio < 1.0);
    const std::string paging_mode_str = base_paged_moe ? "paged_moe" : "resident";
    const std::string cold_cpu_mode_str =
        contains_pass(effective_request_.explicit_disable_passes, PassId::MoeColdCpu)
            ? std::string("off")
            : tbl.get_str("pass.moe.cold_cpu.mode", "off");
    const std::string async_h2d_mode_str =
        contains_pass(effective_request_.explicit_disable_passes, PassId::MoeAsyncPipeline)
            ? std::string("off")
            : tbl.get_str("pass.moe.async_pipeline.h2d", "auto");
    // hs_warmer is manual_only (never auto-enumerated as a fallback dimension).
    const std::string hs_warmer_mode_str = tbl.get_str("pass.moe.vram_policy.hs_warmer", "auto");
    const std::int64_t eff_ngl_for_hash = tbl.get_i64("pass.guard.device_placement.ngl", -1);
    const std::string dev_place_hash = make_device_placement_hash(
        facts_, eff_ngl_for_hash, effective_request_.explicit_tensor_split);
    const std::string kv_prec_str =
        std::string(precision_tier_name(tbl.precision_tier)) +
        ",k=" + (effective_request_.explicit_cache_type_k.empty() ? std::string("f16") : effective_request_.explicit_cache_type_k) +
        ",v=" + (effective_request_.explicit_cache_type_v.empty() ? std::string("f16") : effective_request_.explicit_cache_type_v) +
        ",cold=" + cold_dtype;
    const std::uint64_t overflow_exp =
        (facts_.model.total_expert_bytes > tbl.net_expert_vram_bytes)
            ? (facts_.model.total_expert_bytes - tbl.net_expert_vram_bytes)
            : 0ULL;
    const std::uint64_t explicit_hs = tbl.get_u64_bytes("pass.cap.joint_solver.hs_budget", 0ULL);
    const std::uint64_t host_usable = compute_host_usable_budget_bytes(facts_.host);
    const PlePlacementBreakdown ple_init = compute_ple_placement(facts_, eff_ngl_for_hash);
    const std::uint64_t ple_req = ple_init.host_total_bytes;
    const std::uint64_t est_hs_for_bkt = (explicit_hs > 0ULL)
        ? explicit_hs
        : (base_paged_moe && tbl.host_hs_usable
               ? std::min(overflow_exp, host_usable > 0ULL ? sat_sub_u64(host_usable, ple_req) : overflow_exp)
               : 0ULL);
    const std::string hs_bkt_str = compute_hs_quota_bucket(est_hs_for_bkt, overflow_exp, base_paged_moe);
    (void) phys_moe_layers;

    // Enumerate regime- and capability-aware Cold-CPU / Async-H2D / Dual-Branch fallback variants.
    struct MoeOpVariant {
        std::string   cold_cpu_mode;
        std::string   async_h2d_mode;
        std::string   async_dual_branch_mode;
        std::uint32_t score_penalty = 0u;
    };
    const std::string overlap_mode_init = tbl.get_str("pass.moe.async_pipeline.overlap", "auto");
    const std::string dual_branch_mode_init = tbl.get_str("pass.moe.async_pipeline.dual_branch", "auto");
    const bool traits_ok_init = !facts_.model.has_expert_bias && !facts_.model.has_mmid_down_bf16;
    const bool is_discrete_paged_init =
        base_paged_moe &&
        (tbl.derived_env == PolicyEnvClass::TypeC ||
         (tbl.derived_env == PolicyEnvClass::TypeA &&
          facts_.topology.physical_topology == PhysicalTopology::DiscreteGpu));
    const AsyncTransferCapabilitySplit init_async_split = evaluate_async_transfer_capability_split(
        facts_.topology.backend, facts_.topology.ext_caps,
        is_discrete_paged_init, traits_ok_init);

    MemoryRegime init_regime = MemoryRegime::Q1FullRes;
    if (base_paged_moe) {
        const bool is_uma_init =
            (tbl.derived_env == PolicyEnvClass::TypeB_StrongUMA ||
             tbl.derived_env == PolicyEnvClass::TypeB_MobileUMA ||
             facts_.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
             facts_.topology.physical_topology == PhysicalTopology::WeakIgpu);
        if (is_uma_init) {
            init_regime = (tbl.vram_coverage_ratio < 0.20) ? MemoryRegime::Q4bUmaLow : MemoryRegime::Q4aUmaMid;
        } else if (is_discrete_paged_init) {
            std::uint64_t init_hs_usable = 0ULL;
            if (tbl.host_hs_usable) {
                if (explicit_hs > 0ULL && tbl.is_explicit_value("pass.cap.joint_solver.hs_budget")) {
                    init_hs_usable = explicit_hs;
                } else {
                    std::uint64_t avail_h = facts_.host.host_ram_avail_bytes;
                    if (facts_.host.cgroup_v2_avail_known) {
                        avail_h = (avail_h > 0ULL) ? std::min(avail_h, facts_.host.cgroup_v2_avail_bytes) : facts_.host.cgroup_v2_avail_bytes;
                    }
                    const std::uint64_t min_res = std::min<std::uint64_t>(
                        facts_.host.desktop_reserve_active ? (4ULL << 30u) : (2ULL << 30u), avail_h / 4ULL);
                    const std::uint64_t frac_res = avail_h / 7ULL;
                    const std::uint64_t total_res = sat_add_u64(std::max(min_res, frac_res), (128ULL + 512ULL) * kMiB);
                    init_hs_usable = (sat_sub_u64(avail_h, total_res) / (16ULL * kMiB)) * (16ULL * kMiB);
                }
            }
            const std::uint64_t net_hs_init = sat_sub_u64(init_hs_usable, ple_req);
            init_regime = (tbl.host_hs_usable && overflow_exp <= net_hs_init)
                ? MemoryRegime::Q2TypeCUpload
                : MemoryRegime::Q3TypeCDisk;
        }
    }

    const std::uint64_t avg_expert_bytes_init =
        (phys_moe_layers > 0u && facts_.model.n_expert > 0u && facts_.model.total_expert_bytes > 0ULL)
            ? (facts_.model.total_expert_bytes / (static_cast<std::uint64_t>(phys_moe_layers) * facts_.model.n_expert))
            : 0ULL;

    MoeAsyncColdPreferenceInput pref_in{};
    pref_in.regime = init_regime;
    pref_in.async_capability_split = init_async_split;
    pref_in.is_paged_moe = base_paged_moe;
    pref_in.host_hs_usable = tbl.host_hs_usable;
    pref_in.strict_exact = effective_request_.strict_exact;
    pref_in.is_manual_mode = is_manual_mode;
    pref_in.cold_traits_ok = cold_cpu_model_traits_compatible(facts_.model);
    pref_in.cold_types_ok = cold_cpu_expert_types_supported(facts_.model.expert_quant_mask);
    pref_in.vram_coverage_ratio = tbl.vram_coverage_ratio;
    pref_in.n_parallel = std::max<std::uint32_t>(1u, facts_.workload.n_parallel);
    pref_in.avg_expert_bytes = avg_expert_bytes_init;
    pref_in.req_cold_cpu_mode = cold_cpu_mode_str;
    pref_in.cold_cpu_explicit =
        tbl.is_explicit_value("pass.moe.cold_cpu.mode") ||
        contains_pass(effective_request_.explicit_enable_passes, PassId::MoeColdCpu);
    if (contains_pass(effective_request_.explicit_enable_passes, PassId::MoeColdCpu) &&
        !tbl.is_explicit_value("pass.moe.cold_cpu.mode")) {
        pref_in.req_cold_cpu_mode = "on";
    }
    pref_in.cold_cpu_disabled = contains_pass(effective_request_.explicit_disable_passes, PassId::MoeColdCpu);
    pref_in.req_async_overlap_mode = overlap_mode_init;
    pref_in.async_overlap_explicit = tbl.is_explicit_value("pass.moe.async_pipeline.overlap");
    pref_in.req_async_h2d_mode = async_h2d_mode_str;
    pref_in.async_h2d_explicit = tbl.is_explicit_value("pass.moe.async_pipeline.h2d");
    pref_in.async_pipeline_disabled = contains_pass(effective_request_.explicit_disable_passes, PassId::MoeAsyncPipeline);
    pref_in.req_dual_branch_mode = dual_branch_mode_init;
    pref_in.dual_branch_explicit = tbl.is_explicit_value("pass.moe.async_pipeline.dual_branch");

    const MoeAsyncColdPreferenceResult init_pref = evaluate_moe_async_and_cold_preference(pref_in);
    const bool cold_auto_would_activate =
        init_pref.cold_cpu_auto_eligible && is_param_auto_enumerable("pass.moe.cold_cpu", "mode");
    const bool async_auto_would_activate =
        init_pref.async_h2d_auto_eligible && is_param_auto_enumerable("pass.moe.async_pipeline", "h2d");

    const std::string init_cold_mode = init_pref.preferred_cold_cpu_mode;
    const std::string init_async_mode = init_pref.preferred_async_h2d_mode;
    const std::string init_dual_mode = init_pref.preferred_dual_branch_mode;

    std::vector<MoeOpVariant> moe_op_variants;
    moe_op_variants.push_back(MoeOpVariant{init_cold_mode, init_async_mode, init_dual_mode, 0u});
    if (cold_auto_would_activate) {
        moe_op_variants.push_back(MoeOpVariant{"off", init_async_mode, init_dual_mode, 100u});
    }
    if (async_auto_would_activate) {
        moe_op_variants.push_back(MoeOpVariant{init_cold_mode, "off", "off", 200u});
        if (cold_auto_would_activate) {
            moe_op_variants.push_back(MoeOpVariant{"off", "off", "off", 300u});
        }
    }

    auto find_stable_id_for_dev = [&](std::int32_t dev_idx) -> std::string {
        for (const auto & d : facts_.topology.devices) {
            if (d.device_idx == dev_idx) {
                return d.stable_device_id;
            }
        }
        return {};
    };
    const std::int32_t pdev_for_ops = facts_.topology.primary_device_idx;
    const std::string pdev_stable_id = find_stable_id_for_dev(pdev_for_ops);

    // Pre-evaluate speculative draft residency cliffs per (kv_opt, heavy_draft) for unlocked auto mode.
    const std::uint32_t raw_ctx_cliff = (facts_.workload.n_ctx_total > 0u)
        ? facts_.workload.n_ctx_total : facts_.workload.n_ctx_per_slot;
    std::uint32_t eff_kv_size_cliff = raw_ctx_cliff;
    if (raw_ctx_cliff > 0u) {
        const NormalizedContextDims ncd_c = normalize_context_dims(
            raw_ctx_cliff, raw_ctx_cliff,
            std::max<std::uint32_t>(1u, facts_.workload.n_parallel),
            facts_.workload.n_batch, facts_.workload.n_ubatch,
            facts_.workload.kv_unified_requested);
        if (ncd_c.n_ctx_seq > 0u) {
            eff_kv_size_cliff = ncd_c.n_ctx_seq;
        }
    }
    const bool spec_cliff_pruning_allowed =
        !is_manual_mode && !spec_locked_single_identity && spec_enabled;
    std::map<std::pair<std::size_t, std::size_t>, SpecDraftCliffResult> spec_cliff_results;
    std::map<std::size_t, std::string> kv_demoted_cliff_summary;
    if (spec_cliff_pruning_allowed) {
        const std::uint64_t full_gpu_kv_c = facts_.workload.kv_offload_gpu ? facts_.estimated_kv_bytes : 0ULL;
        const std::uint64_t qsa_staging_c = std::clamp<std::uint64_t>(
            facts_.estimated_kv_bytes / 16ULL, 8ULL * kMiB, 64ULL * kMiB);
        for (std::size_t ki = 0u; ki < kv_options.size(); ++ki) {
            const auto & kv_opt = kv_options[ki];
            std::uint64_t active_gpu_kv = full_gpu_kv_c;
            std::uint64_t active_host_backing = 0ULL;
            std::uint64_t active_staging = 0ULL;
            if (kv_opt.use_streaming_qsa) {
                active_host_backing = facts_.estimated_kv_bytes;
                active_staging = qsa_staging_c;
                if (active_gpu_kv > 0ULL && kv_opt.cs_tokens > 0u && eff_kv_size_cliff > 0u &&
                    kv_opt.cs_tokens < eff_kv_size_cliff) {
                    const double sc = static_cast<double>(kv_opt.cs_tokens) / static_cast<double>(eff_kv_size_cliff);
                    active_gpu_kv = static_cast<std::uint64_t>(std::ceil(static_cast<double>(active_gpu_kv) * sc));
                }
            }
            for (std::size_t di = 0u; di < draft_options.size(); ++di) {
                const auto & dr_opt = draft_options[di];
                if (dr_opt.source_kind == DraftSourceKind::ExplicitExternalPath) {
                    continue;
                }
                if (dr_opt.draft_vram_bytes == 0ULL && dr_opt.draft_compute_slack_bytes == 0ULL) {
                    continue;
                }
                SpecDraftCliffInput cin{};
                cin.facts = facts_;
                cin.request = effective_request_;
                cin.precomputed_pool_budgets = init_pool_budgets;
                cin.active_gpu_kv_bytes = active_gpu_kv;
                cin.active_host_backing_bytes = active_host_backing;
                cin.active_staging_bytes = active_staging;
                cin.draft_vram_bytes = dr_opt.draft_vram_bytes;
                cin.draft_compute_slack_bytes = dr_opt.draft_compute_slack_bytes;
                cin.draft_device_idx = dr_opt.target_device_idx;
                cin.effective_ubatch = init_eff_ubatch;
                const SpecDraftCliffResult cres = evaluate_spec_draft_residency_cliff(cin);
                if (cres.demote) {
                    spec_cliff_results[{ki, di}] = cres;
                    if (kv_demoted_cliff_summary.find(ki) == kv_demoted_cliff_summary.end()) {
                        kv_demoted_cliff_summary[ki] = cres.reason_code + "(" + cres.detail + ")";
                    }
                }
            }
        }
    }

    // Cartesian product of KV-path options x Draft options x auto-eligible MoE op fallbacks,
    // deduplicated by full multi-dimensional canonical execution-difference ID and deterministically ranked.
    std::set<std::string> seen_canonical_choices;
    for (std::size_t ki = 0u; ki < kv_options.size(); ++ki) {
        const auto & kv_opt = kv_options[ki];
        for (std::size_t di = 0u; di < draft_options.size(); ++di) {
            const auto & dr_opt = draft_options[di];
            const auto cliff_it = spec_cliff_results.find({ki, di});
            const bool is_demoted_heavy = (cliff_it != spec_cliff_results.end() && cliff_it->second.demote);
            const auto kv_dem_it = kv_demoted_cliff_summary.find(ki);
            const bool is_zero_vram_draft =
                (dr_opt.draft_vram_bytes == 0ULL && dr_opt.draft_compute_slack_bytes == 0ULL);
            for (const auto & op_var : moe_op_variants) {
            PlanCandidateChoice ch{};
            ch.fallback_id = dr_opt.fallback_id;
            ch.kv_path = kv_opt.kv_path;
            ch.use_streaming_qsa = kv_opt.use_streaming_qsa;
            ch.cs_tokens = kv_opt.cs_tokens;
            ch.cs_ratio = kv_opt.cs_ratio;
            ch.cs_granularity = kv_opt.cs_granularity;
            ch.fits_in_cs_bypass = kv_opt.fits_in_cs_bypass;
            ch.kv_yield_reason = kv_opt.kv_yield_reason;
            ch.spec_strategy = dr_opt.spec_strategy;
            ch.spec_kind = dr_opt.spec_kind;
            ch.model_path = dr_opt.model_path;
            ch.source_kind = dr_opt.source_kind;
            ch.draft_vram_bytes = dr_opt.draft_vram_bytes;
            ch.draft_compute_slack_bytes = dr_opt.draft_compute_slack_bytes;
            ch.target_device_idx = dr_opt.target_device_idx;
            ch.shares_target_lm_head = dr_opt.shares_target_lm_head;
            ch.draft_identity_key = make_canonical_draft_identity_key(
                ch.source_kind, ch.spec_strategy, ch.spec_kind, ch.model_path, ch.target_device_idx);
            ch.paging_mode = paging_mode_str;
            ch.cold_cpu_mode = op_var.cold_cpu_mode;
            ch.async_h2d_mode = op_var.async_h2d_mode;
            ch.async_dual_branch_mode = op_var.async_dual_branch_mode;
            ch.spec_demoted_by_cliff = is_demoted_heavy;
            if (is_demoted_heavy) {
                ch.spec_cliff_reason = cliff_it->second.reason_code + "(" + cliff_it->second.detail + ")";
            } else if (is_zero_vram_draft && kv_dem_it != kv_demoted_cliff_summary.end()) {
                ch.spec_cliff_reason = kv_dem_it->second;
            }
            ch.hs_quota_bucket = hs_bkt_str;
            ch.hs_warmer_mode = hs_warmer_mode_str;
            ch.device_placement_hash = dev_place_hash;
            ch.kv_weight_precision = kv_prec_str;

            auto add_req_op = [&](const std::string & op_name, std::int32_t dev_idx) {
                ch.required_device_ops.push_back(op_name);
                ch.required_device_op_keys.push_back(
                    make_scoped_device_op_key(op_name, dev_idx, find_stable_id_for_dev(dev_idx)));
                if (dev_idx >= 0) {
                    ch.required_device_op_keys.push_back(make_scoped_device_op_key(op_name, dev_idx, {}));
                }
            };
            if (ch.use_streaming_qsa) {
                add_req_op("kv_rows", pdev_for_ops);
                add_req_op("flash_attn", pdev_for_ops);
                add_req_op("streaming_qsa", pdev_for_ops);
            }
            if (ch.source_kind == DraftSourceKind::BuiltinMtp) {
                const std::int32_t ddev = (ch.target_device_idx >= 0) ? ch.target_device_idx : pdev_for_ops;
                add_req_op("mtp_graph", ddev);
            }
            if (ch.source_kind == DraftSourceKind::ExplicitExternalPath ||
                ch.source_kind == DraftSourceKind::AutoDiscoveredExternal) {
                const std::int32_t ddev = (ch.target_device_idx >= 0) ? ch.target_device_idx : pdev_for_ops;
                add_req_op("external_draft", ddev);
            }
            if (ch.cold_cpu_mode == "on" || (ch.cold_cpu_mode == "auto" && cold_auto_would_activate)) {
                for (const auto & d : facts_.topology.devices) {
                    add_req_op("cold_cpu", d.device_idx);
                }
                if (facts_.topology.devices.empty()) {
                    add_req_op("cold_cpu", pdev_for_ops);
                }
            }
            if (ch.async_h2d_mode == "on" || (ch.async_h2d_mode == "auto" && async_auto_would_activate)) {
                for (const auto & d : facts_.topology.devices) {
                    add_req_op("async_h2d", d.device_idx);
                }
                if (facts_.topology.devices.empty()) {
                    add_req_op("async_h2d", pdev_for_ops);
                }
            }
            sort_unique_strings(ch.required_device_ops);
            sort_unique_strings(ch.required_device_op_keys);
            (void) pdev_stable_id;

            // Full multi-dimensional canonical execution-difference ID (attempt-independent for deduplication).
            {
                std::ostringstream coss;
                coss.imbue(std::locale::classic());
                coss << "kv=" << ch.kv_path;
                if (ch.use_streaming_qsa) {
                    coss << "(cs=" << ch.cs_tokens << ",gran=" << ch.cs_granularity << ")";
                }
                coss << "|draft=" << ch.draft_identity_key
                     << "|paging=" << ch.paging_mode
                     << "|cold=" << ch.cold_cpu_mode
                     << "|ah2d=" << ch.async_h2d_mode
                     << "|db=" << ch.async_dual_branch_mode
                     << "|hs=" << ch.hs_quota_bucket
                     << "|hsw=" << ch.hs_warmer_mode
                     << "|dev=" << ch.device_placement_hash
                     << "|prec=" << ch.kv_weight_precision;
                ch.canonical_candidate_id = coss.str();
            }
            if (!seen_canonical_choices.insert(ch.canonical_candidate_id).second) {
                continue;
            }

            if (any_streaming_long_ctx) {
                if (ch.use_streaming_qsa) {
                    if (is_demoted_heavy) {
                        if (ch.source_kind == DraftSourceKind::ExplicitExternalPath) ch.combo_tier_rank = 12u;
                        else if (ch.source_kind == DraftSourceKind::BuiltinMtp && ch.spec_strategy == "chained_mtp") ch.combo_tier_rank = 13u;
                        else if (ch.source_kind == DraftSourceKind::BuiltinMtp) ch.combo_tier_rank = 14u;
                        else ch.combo_tier_rank = 15u;
                    } else if (ch.source_kind == DraftSourceKind::ExplicitExternalPath) ch.combo_tier_rank = 0u;
                    else if (ch.source_kind == DraftSourceKind::BuiltinMtp && ch.spec_strategy == "chained_mtp") ch.combo_tier_rank = 1u;
                    else if (ch.source_kind == DraftSourceKind::BuiltinMtp) ch.combo_tier_rank = 2u;
                    else if (ch.source_kind == DraftSourceKind::AutoDiscoveredExternal) ch.combo_tier_rank = 3u;
                    else if (ch.source_kind == DraftSourceKind::ZeroCostNgram) ch.combo_tier_rank = 4u;
                    else ch.combo_tier_rank = 8u;
                } else {
                    if (is_demoted_heavy) {
                        if (ch.source_kind == DraftSourceKind::ExplicitExternalPath) ch.combo_tier_rank = 16u;
                        else if (ch.source_kind == DraftSourceKind::BuiltinMtp && ch.spec_strategy == "chained_mtp") ch.combo_tier_rank = 17u;
                        else if (ch.source_kind == DraftSourceKind::BuiltinMtp) ch.combo_tier_rank = 18u;
                        else ch.combo_tier_rank = 19u;
                    } else if (ch.source_kind == DraftSourceKind::ExplicitExternalPath) ch.combo_tier_rank = 5u;
                    else if (ch.source_kind == DraftSourceKind::BuiltinMtp && ch.spec_strategy == "chained_mtp") ch.combo_tier_rank = 6u;
                    else if (ch.source_kind == DraftSourceKind::BuiltinMtp) ch.combo_tier_rank = 7u;
                    else if (ch.source_kind == DraftSourceKind::AutoDiscoveredExternal) ch.combo_tier_rank = 9u;
                    else if (ch.source_kind == DraftSourceKind::ZeroCostNgram) ch.combo_tier_rank = 10u;
                    else ch.combo_tier_rank = 11u;
                }
            } else {
                if (is_demoted_heavy) {
                    if (ch.source_kind == DraftSourceKind::ExplicitExternalPath) ch.combo_tier_rank = 12u;
                    else if (ch.source_kind == DraftSourceKind::BuiltinMtp && ch.spec_strategy == "chained_mtp") ch.combo_tier_rank = 13u;
                    else if (ch.source_kind == DraftSourceKind::BuiltinMtp) ch.combo_tier_rank = 14u;
                    else ch.combo_tier_rank = 15u;
                } else if (ch.source_kind == DraftSourceKind::ExplicitExternalPath) ch.combo_tier_rank = 0u;
                else if (ch.source_kind == DraftSourceKind::BuiltinMtp && ch.spec_strategy == "chained_mtp") ch.combo_tier_rank = 1u;
                else if (ch.source_kind == DraftSourceKind::BuiltinMtp) ch.combo_tier_rank = 2u;
                else if (ch.source_kind == DraftSourceKind::AutoDiscoveredExternal) ch.combo_tier_rank = 3u;
                else if (ch.source_kind == DraftSourceKind::ZeroCostNgram) ch.combo_tier_rank = 4u;
                else ch.combo_tier_rank = 5u;
            }
            ch.workload_score_bucket = kv_opt.cs_step_index + op_var.score_penalty;

            // Max single-pool peak utilization ratio (basis points) for deterministic tie-breaking.
            ch.peak_pool_ratio_bps = compute_max_single_pool_ratio_bps(
                facts_, effective_request_, tbl,
                ch.use_streaming_qsa, ch.cs_tokens,
                ch.draft_vram_bytes, ch.draft_compute_slack_bytes, ch.target_device_idx);

            fallback_queue_.push_back(std::move(ch));
            }
        }
    }

    // Strict deterministic ranking tuple independent of PassRegistry / input vector order:
    //   (combo_tier_rank, workload_score_bucket, lower_max_single_pool_ratio, canonical_candidate_id).
    std::sort(fallback_queue_.begin(), fallback_queue_.end(),
              [](const PlanCandidateChoice & a, const PlanCandidateChoice & b) {
                  if (a.combo_tier_rank != b.combo_tier_rank) return a.combo_tier_rank < b.combo_tier_rank;
                  if (a.workload_score_bucket != b.workload_score_bucket) return a.workload_score_bucket < b.workload_score_bucket;
                  if (a.peak_pool_ratio_bps != b.peak_pool_ratio_bps) return a.peak_pool_ratio_bps < b.peak_pool_ratio_bps;
                  return a.canonical_candidate_id < b.canonical_candidate_id;
              });

    if (!fallback_queue_.empty()) {
        fallback_queue_.front().is_preferred_candidate = true;
        has_preferred_choice_ = true;
        preferred_kv_path_ = fallback_queue_.front().kv_path;
        preferred_spec_strategy_ = fallback_queue_.front().spec_strategy;
        preferred_draft_identity_key_ = fallback_queue_.front().draft_identity_key;
        preferred_cs_tokens_ = fallback_queue_.front().cs_tokens;
        preferred_cs_granularity_ = fallback_queue_.front().cs_granularity;
        preferred_cold_cpu_mode_ = fallback_queue_.front().cold_cpu_mode;
        preferred_async_h2d_mode_ = fallback_queue_.front().async_h2d_mode;
        preferred_async_dual_branch_mode_ = fallback_queue_.front().async_dual_branch_mode;
        preferred_candidate_id_ = fallback_queue_.front().canonical_candidate_id;
        spec_cliff_demoted_detail_ = fallback_queue_.front().spec_cliff_reason;
    }
}

bool PlanSession::next_candidate(CandidatePlan & out_candidate,
                                 std::vector<ConflictDiagnostic> & out_diags) {
    // Strict state machine: Ready -> AwaitingLedger -> RetryReady / Published / Aborted.
    if (state_ == SessionState::AwaitingLedger || has_active_candidate_) {
        push_hard(out_diags, "hard_conflict", "invalid_plan_session_state",
                  "PlanSession::next_candidate", "state=AwaitingLedger",
                  "next_candidate called while an active candidate is awaiting finalize_attempt",
                  "call finalize_attempt() for the current candidate before requesting the next candidate");
        return false;
    }
    if (state_ == SessionState::Published || state_ == SessionState::Aborted || published_ || aborted_) {
        push_hard(out_diags, "hard_conflict", "invalid_plan_session_state",
                  "PlanSession::next_candidate",
                  published_ ? "state=Published" : "state=Aborted",
                  "next_candidate called on a finalized or aborted PlanSession",
                  "create a new PlanSession for a fresh load");
        return false;
    }

    initialize_load_rules_once();
    if (!rule_init_diags_.empty()) {
        out_diags.insert(out_diags.end(), rule_init_diags_.begin(), rule_init_diags_.end());
        state_ = SessionState::Aborted;
        aborted_ = true;
        return false;
    }

    initialize_fallback_queue();
    if (!queue_init_diags_.empty()) {
        out_diags.insert(out_diags.end(), queue_init_diags_.begin(), queue_init_diags_.end());
        state_ = SessionState::Aborted;
        aborted_ = true;
        return false;
    }

    if (next_attempt_id_ >= max_attempts_) {
        push_hard(out_diags, "hard_conflict", "max_attempts_exceeded",
                  "PlanSession", "attempts=" + std::to_string(next_attempt_id_) +
                                 ", max_attempts=" + std::to_string(max_attempts_),
                  "planning session reached its configured max_attempts limit",
                  "inspect failure history, relax constraints, or increase session attempt budget");
        state_ = SessionState::Aborted;
        aborted_ = true;
        return false;
    }

    auto has_uneliminated_after = [&](std::size_t idx) noexcept -> bool {
        for (std::size_t k = idx + 1u; k < fallback_queue_.size(); ++k) {
            if (!fallback_queue_[k].eliminated) {
                return true;
            }
        }
        return false;
    };

    while (next_fallback_idx_ < fallback_queue_.size()) {
    if (fallback_queue_[next_fallback_idx_].eliminated) {
        ++next_fallback_idx_;
        continue;
    }
    const PlanCandidateChoice & choice = fallback_queue_[next_fallback_idx_];
    const bool is_manual_mode = (effective_request_.entry_mode == EntryMode::Manual);

    ResolvedFieldTable tbl = resolve_effective_fields(effective_request_, facts_);
    const DeviceOpCaps op_caps = compute_effective_op_caps(facts_);

    // Capture requested I/O values before TriStateCap conservative resolution.
    const std::string io_engine_req = tbl.get_str("pass.io.storage_engine.io_engine", "pread");
    std::string io_engine_eff = io_engine_req;
    if (io_engine_req == "auto") {
        if (facts_.host.io_uring_cap == TriStateCap::Supported) {
            io_engine_eff = "io_uring";
            tbl.fields["pass.io.storage_engine.io_engine"].resolved_literal = "io_uring";
            tbl.fields["pass.io.storage_engine.io_engine"].reason = "io_uring_cap_supported";
        } else {
            io_engine_eff = "pread";
            tbl.fields["pass.io.storage_engine.io_engine"].resolved_literal = "pread";
            tbl.fields["pass.io.storage_engine.io_engine"].reason =
                (facts_.host.io_uring_cap == TriStateCap::Unknown)
                    ? "io_uring_cap_unknown_conservative_pread"
                    : "io_uring_cap_unsupported_fallback_pread";
        }
    }

    const std::string direct_io_req = tbl.get_str("pass.io.storage_engine.direct_io", "off");
    std::string direct_io_eff = direct_io_req;
    if (direct_io_req == "auto") {
        if (facts_.host.model_o_direct_cap == TriStateCap::Supported) {
            direct_io_eff = "on";
            tbl.fields["pass.io.storage_engine.direct_io"].reason = "model_o_direct_cap_supported";
        } else {
            direct_io_eff = "off";
            tbl.fields["pass.io.storage_engine.direct_io"].resolved_literal = "off";
            tbl.fields["pass.io.storage_engine.direct_io"].reason =
                (facts_.host.model_o_direct_cap == TriStateCap::Unknown)
                    ? "model_o_direct_cap_unknown_conservative_off"
                    : "model_o_direct_cap_unsupported_fallback_off";
        }
    }

    if (tbl.get_str("pass.kv.disk_spill.direct_io", "off") == "auto" &&
        facts_.host.kv_o_direct_cap != TriStateCap::Supported) {
        tbl.fields["pass.kv.disk_spill.direct_io"].resolved_literal = "off";
        tbl.fields["pass.kv.disk_spill.direct_io"].reason =
            (facts_.host.kv_o_direct_cap == TriStateCap::Unknown)
                ? "kv_o_direct_cap_unknown_conservative_off"
                : "kv_o_direct_cap_unsupported_fallback_off";
    }

    CandidatePlan cand{};
    cand.session_id = session_id_;
    cand.attempt_id = next_attempt_id_;
    cand.model_weights_already_in_baseline = facts_.model_weights_already_in_baseline;
    cand.precision_tier = tbl.precision_tier;
    cand.derived_env_class = tbl.derived_env;
    cand.visited_fallback_ids = visited_fallback_ids_;
    cand.visited_fallback_ids.push_back(choice.fallback_id);
    cand.pending_post_load = true;
    cand.io_engine_requested = io_engine_req;
    cand.io_engine_effective = io_engine_eff;
    cand.direct_io_requested = direct_io_req;
    cand.direct_io_effective = direct_io_eff;
    cand.requires_group_identity_verification =
        tbl.get_bool("pass.guard.hw_compat.group_identity_check", false);

    // Adreno Vulkan ubatch limit semantics: default 8 on Adreno; explicit 0 disables, 1..512 caps.
    // ConflictValidator fails closed when !vulkan_adreno_q4k && unpack8-sensitive quant sees explicit 0 or > 8.
    if (guard_hw_compat_adreno_active(facts_)) {
        const std::int64_t req_ub = tbl.get_i64("pass.guard.hw_compat.adreno_max_ubatch", 8);
        const bool explicit_ub = tbl.is_explicit_value("pass.guard.hw_compat.adreno_max_ubatch");
        if (explicit_ub) {
            if (req_ub <= 0) {
                cand.effective_max_ubatch = 0u;
            } else {
                const std::uint32_t limit = static_cast<std::uint32_t>(std::min<std::int64_t>(req_ub, 512));
                cand.effective_max_ubatch =
                    (facts_.workload.n_ubatch > 0u) ? std::min(facts_.workload.n_ubatch, limit) : limit;
            }
        } else {
            const std::uint32_t limit = 8u;
            cand.effective_max_ubatch =
                (facts_.workload.n_ubatch > 0u) ? std::min(facts_.workload.n_ubatch, limit) : limit;
        }
    }

    // Determine initial paged_layers & weight residency tier.
    std::vector<PassId> req_en = effective_request_.explicit_enable_passes;
    std::vector<PassId> req_dis = effective_request_.explicit_disable_passes;
    sort_unique_passes(req_en);
    sort_unique_passes(req_dis);

    const std::uint32_t phys_layers =
        (facts_.model.n_physical_moe_layers > 0u)
            ? facts_.model.n_physical_moe_layers
            : ((facts_.model.n_layer_physical > 0u) ? facts_.model.n_layer_physical : facts_.model.n_layer_logical);
    if (facts_.model.is_moe && facts_.topology.ppr_experts_enabled) {
        if (cand.derived_env_class == PolicyEnvClass::TypeC ||
            cand.derived_env_class == PolicyEnvClass::CpuFallback ||
            tbl.vram_coverage_ratio < 1.0) {
            cand.paged_layers = phys_layers;
            cand.weight_tier = tbl.host_hs_usable
                ? WeightResidencyTier::CsPlusHsPlusSs
                : WeightResidencyTier::CsPlusHs;
        } else {
            cand.paged_layers = 0u;
            cand.weight_tier = WeightResidencyTier::CsAll;
        }
    } else {
        cand.paged_layers = 0u;
        cand.weight_tier = WeightResidencyTier::CsAll;
    }

    // Speculation choice & yield permission.
    const std::string spec_mode = tbl.get_str("pass.spec.auto_select.mode", "off");
    const std::string spec_strategy_req = tbl.get_str("pass.spec.auto_select.strategy", "auto");
    const bool spec_strategy_locked =
        tbl.is_explicit_value("pass.spec.auto_select.strategy") && (spec_strategy_req != "auto");
    const bool has_explicit_ext_draft_now =
        effective_request_.has_explicit_draft_model ||
        std::any_of(facts_.draft_candidates.begin(), facts_.draft_candidates.end(),
                    [](const DraftCandidateInfo & dc) {
                        return dc.source_kind == DraftSourceKind::ExplicitExternalPath;
                    });
    cand.chosen_spec_kind = choice.spec_kind;
    cand.chosen_draft_model_path = choice.model_path;
    cand.chosen_draft_source = choice.source_kind;
    cand.chosen_draft_device_idx = choice.target_device_idx;
    cand.chosen_draft_identity_key = choice.draft_identity_key;
    cand.planned_spec_strategy = choice.spec_strategy.empty() ? std::string("none") : choice.spec_strategy;
    cand.estimated_builtin_mtp_vram_bytes =
        (choice.source_kind == DraftSourceKind::BuiltinMtp)
            ? sat_add_u64(choice.draft_vram_bytes, choice.draft_compute_slack_bytes)
            : 0ULL;
    const std::string canon_explicit_spec_now =
        canonicalize_spec_type_token(effective_request_.explicit_spec_type);
    const bool explicit_spec_none_now =
        (canon_explicit_spec_now == "none" || canon_explicit_spec_now == "off");
    const bool explicit_spec_is_active_now =
        !canon_explicit_spec_now.empty() && !explicit_spec_none_now;
    (void) has_explicit_ext_draft_now;
    cand.spec_draft_switch_allowed = !spec_locked_single_identity_;
    cand.spec_yield_allowed = !spec_forbids_none_ && !explicit_spec_none_now;
    if (choice.source_kind != DraftSourceKind::None &&
        facts_.model.recurrent_rollback_caps.has_recurrent_layers) {
        const std::uint32_t strat_def_draft =
            (choice.spec_strategy == "draft-mtp") ? 2u :
            ((choice.spec_strategy == "chained_mtp" || choice.spec_strategy == "ngram-mod") ? 8u : 15u);
        const std::uint32_t req_draft_max =
            (facts_.workload.requested_spec_draft_max > 0u)
                ? facts_.workload.requested_spec_draft_max
                : strat_def_draft;
        const bool req_cross_ubatch =
            (facts_.workload.n_ubatch > 0u) && ((1u + req_draft_max) > facts_.workload.n_ubatch);
        auto eff_rcaps = facts_.model.recurrent_rollback_caps;
        if (!facts_.model.has_explicit_recurrent_rollback_caps &&
            eff_rcaps.has_recurrent_layers && eff_rcaps.max_reject_depth == 0u &&
            (choice.source_kind == DraftSourceKind::BuiltinMtp ||
             choice.spec_kind.find("draft-mtp") != std::string::npos ||
             choice.spec_kind.find("draft-eagle3") != std::string::npos)) {
            const std::string & arch = facts_.gguf_arch_tag;
            const bool arch_uses_replay =
                (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" ||
                 arch == "clovermoe" || arch == "kimi-k3" || arch == "kimi-k31" ||
                 arch == "glm5-next" || arch == "bailingmoe3" || arch == "raon1-mini");
            if (arch_uses_replay) {
                eff_rcaps.supports_replay_rollback = true;
                eff_rcaps.max_reject_depth = (facts_.workload.requested_spec_draft_max > 0u)
                    ? facts_.workload.requested_spec_draft_max
                    : 2u;
            }
        }
        const auto rb_dec = evaluate_recurrent_spec_rollback_boundary(
            eff_rcaps, req_draft_max, req_cross_ubatch,
            facts_.workload.n_parallel > 1u);
        if (rb_dec.action == RecurrentRollbackAction::ShrinkDepth) {
            cand.planned_recurrent_max_draft = rb_dec.allowed_max_draft;
        } else if (rb_dec.action == RecurrentRollbackAction::Allow ||
                   rb_dec.action == RecurrentRollbackAction::RequireReplay) {
            if (eff_rcaps.max_reject_depth > 0u) {
                cand.planned_recurrent_max_draft = std::min(
                    rb_dec.allowed_max_draft, eff_rcaps.max_reject_depth);
            } else {
                cand.planned_recurrent_max_draft = rb_dec.allowed_max_draft;
            }
        }
        cand.planned_recurrent_requires_replay = rb_dec.uses_replay;
    }

    auto user_touched_pass = [&](PassId pid) noexcept -> bool {
        if (contains_pass(req_en, pid)) {
            return true;
        }
        const std::string pfx = "pass." + std::string(pass_id_name(pid)) + ".";
        for (const auto & kv : effective_request_.field_intents) {
            if (kv.second.intent_state != ValueIntentState::Unset &&
                kv.first.rfind(pfx, 0u) == 0u) {
                return true;
            }
        }
        return false;
    };

    // Determine effective FlashAttention state upfront so Phase 3 & P3 pruning use effective FA.
    const bool fa_active = (tbl.get_str("pass.guard.device_placement.flash_attn", "auto") != "off") &&
                           (facts_.topology.backend != BackendKind::Cpu);

    // Phase 3: moe.paged_pool (explicit disable zeros paged_layers immediately for P5 closure!).
    bool paged_active = (cand.paged_layers > 0u) && !contains_pass(req_dis, PassId::MoePagedPool);
    std::string paged_reason = paged_active ? "paged_moe_active"
        : (contains_pass(req_dis, PassId::MoePagedPool) ? "explicitly_disabled" : "pruned_non_paged_or_dense");
    if (!paged_active) {
        cand.paged_layers = 0u;
        cand.weight_tier = WeightResidencyTier::CsAll;
    }

    // Phase 3: moe.vram_policy (single-source expert cache policy decision)
    const ExpertCachePolicyDecision vram_pol_dec = resolve_expert_cache_policy_decision(
        effective_request_,
        is_manual_mode,
        paged_active,
        user_touched_pass(PassId::MoeVramPolicy),
        tbl.find("pass.moe.vram_policy.policy"),
        tbl.find("pass.moe.vram_policy.l1l2_antipingpong"));
    bool vram_pol_active = vram_pol_dec.pass_active;
    const std::string vram_pol_reason = vram_pol_dec.audit_reason;
    cand.planned_vram_policy = vram_pol_dec.planned_policy;
    cand.planned_vram_policy_origin = vram_pol_dec.origin;
    cand.planned_vram_policy_locked = vram_pol_dec.locked;
    cand.planned_vram_policy_l1l2_antipingpong = vram_pol_dec.l1l2_antipingpong;

    // Phase 3: moe.cold_cpu
    // Separate explicit always_on (allowed on Type A w/ paged + usable HS + supported expert types)
    // vs auto threshold (Type C AND vram_coverage_ratio < (n_parallel > 1 ? 0.55 : 0.25) AND supported expert types).
    const std::string cold_mode = tbl.get_str("pass.moe.cold_cpu.mode", "off");
    const bool cold_user_off = (cold_mode == "off" && tbl.is_explicit_value("pass.moe.cold_cpu.mode"));
    const bool cold_user_on = (cold_mode == "on" && tbl.is_explicit_value("pass.moe.cold_cpu.mode")) ||
                              contains_pass(req_en, PassId::MoeColdCpu);
    const bool is_uma_or_cpu =
        (cand.derived_env_class == PolicyEnvClass::TypeB_StrongUMA ||
         cand.derived_env_class == PolicyEnvClass::TypeB_MobileUMA ||
         cand.derived_env_class == PolicyEnvClass::CpuFallback ||
         facts_.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
         facts_.topology.physical_topology == PhysicalTopology::WeakIgpu ||
         facts_.topology.physical_topology == PhysicalTopology::CpuOnly);
    const bool cold_traits_ok = cold_cpu_model_traits_compatible(facts_.model);
    const bool cold_types_ok = cold_cpu_expert_types_supported(facts_.model.expert_quant_mask);
    const double cold_auto_threshold = (facts_.workload.n_parallel > 1u) ? 0.55 : 0.25;
    bool cold_active = false;
    std::string cold_reason = "disabled";
    if (contains_pass(req_dis, PassId::MoeColdCpu) || cold_user_off) {
        cold_active = false;
        cold_reason = "explicitly_disabled";
    } else if (choice.cold_cpu_mode == "off" && cold_mode == "auto" && !cold_user_on) {
        cold_active = false;
        cold_reason = "fallback_cold_cpu_off";
    } else if (!paged_active) {
        cold_active = false;
        cold_reason = "pruned_dependency_moe_paged_pool_inactive";
    } else if (cold_user_on) {
        cold_active = !is_uma_or_cpu && cand.paged_layers > 0u && tbl.host_hs_usable &&
                      cold_traits_ok && cold_types_ok;
        cold_reason = cold_active ? "explicit_always_on" : "pruned_precondition_unmet";
    } else if (cold_mode == "auto") {
        cand.consumed_planning_keys.push_back("pass.moe.cold_cpu.mode");
        if (effective_request_.strict_exact) {
            cold_active = false;
            cold_reason = "pruned_by_strict_exact";
        } else if (!cold_types_ok) {
            cold_active = false;
            cold_reason = "pruned_unsupported_expert_type";
        } else if (cand.derived_env_class != PolicyEnvClass::TypeC) {
            cold_active = false;
            cold_reason = "pruned_auto_requires_type_c";
        } else if (!(tbl.vram_coverage_ratio < cold_auto_threshold)) {
            cold_active = false;
            cold_reason = "pruned_vram_residency_above_threshold";
        } else {
            cold_active = cand.paged_layers > 0u && tbl.host_hs_usable && cold_traits_ok;
            cold_reason = cold_active ? "auto_type_c_low_residency" : "pruned_precondition_unmet";
        }
    }

    // Phase 3: moe.async_pipeline (in strict manual mode, schema "auto" default must NOT silently activate)
    const std::string overlap_mode = tbl.get_str("pass.moe.async_pipeline.overlap", "auto");
    const bool async_dis = contains_pass(req_dis, PassId::MoeAsyncPipeline) || overlap_mode == "off";
    const bool async_manual_allowed = !is_manual_mode || user_touched_pass(PassId::MoeAsyncPipeline);
    const bool async_discrete_paged =
        paged_active &&
        (cand.derived_env_class == PolicyEnvClass::TypeC ||
         (cand.derived_env_class == PolicyEnvClass::TypeA &&
          facts_.topology.physical_topology == PhysicalTopology::DiscreteGpu));
    bool async_active = !async_dis && paged_active && async_manual_allowed &&
        (async_discrete_paged ||
         (overlap_mode == "on" && tbl.is_explicit_value("pass.moe.async_pipeline.overlap")) ||
         (is_manual_mode && user_touched_pass(PassId::MoeAsyncPipeline)));
    std::string async_reason = async_active
        ? "active_type_c_paged"
        : (is_manual_mode && !async_manual_allowed
               ? "pruned_manual_mode_unnamed"
               : "pruned_non_paged_or_disabled");

    // Phase 3: io.storage_engine
    const bool io_active = !contains_pass(req_dis, PassId::IoStorageEngine);
    const std::string io_reason = io_active ? "storage_engine_active" : "explicitly_disabled";

    // Memory-tier planning: kv.tiered_m3
    const std::string kv_mode = tbl.get_str("pass.cap.joint_solver.kv_offload_mode", "tier_a");
    const std::string cold_dtype = tbl.get_str("pass.kv.tiered_m3.cold_dtype", "off");
    const bool kv_sparse = tbl.get_bool("pass.kv.tiered_m3.sparse", false);
    const bool tiered_dis = contains_pass(req_dis, PassId::KvTieredM3);
    const bool tiered_requested =
        (kv_mode == "b2_paged" || cold_dtype != "off" || kv_sparse || contains_pass(req_en, PassId::KvTieredM3));
    const bool tiered_active = !tiered_dis && tiered_requested;
    const std::string tiered_reason = tiered_active ? "tiered_kv_active" : "pruned_l0_exact_tier_a";

    // Warm-cache planning: kv.warm_cache (strictly requires L3 q3_ppr or L4 q2_ppr host cold pool; NOT L2 q3_k)
    const std::string warm_pages_lit = tbl.get_str("pass.kv.warm_cache.pages", "0");
    const bool warm_req = (warm_pages_lit != "0" && warm_pages_lit != "off") ||
                          contains_pass(req_en, PassId::KvWarmCache);
    const bool has_l3_l4 = (cold_dtype == "q3_ppr" || cold_dtype == "q2_ppr");
    bool warm_active = !contains_pass(req_dis, PassId::KvWarmCache) && tiered_active && has_l3_l4 && warm_req;
    std::string warm_reason = warm_active
        ? "warm_cache_active_l3_l4"
        : (warm_req && !has_l3_l4 ? "pruned_requires_l3_l4_cold_pool" : "pruned_inactive");

    // Disk-spill planning: kv.disk_spill
    const std::string spill_dir = tbl.get_str("pass.kv.disk_spill.dir", "");
    const std::uint64_t spill_budget = tbl.get_u64_bytes("pass.kv.disk_spill.budget", 4ULL * kGiB);
    const std::uint64_t kv_ram_budget = tbl.get_u64_bytes("pass.cap.joint_solver.kv_ram_budget", 0ULL);
    const bool spill_active = !contains_pass(req_dis, PassId::KvDiskSpill) && !spill_dir.empty();
    const bool tier3_spill_active = spill_active && tiered_active && has_l3_l4 &&
                                    kv_ram_budget > 0ULL && spill_budget >= 16ULL * kMiB;
    const std::string spill_reason = spill_active
        ? (tier3_spill_active ? "tier2_and_tier3_spill_active" : "tier2_prefix_disk_cache_active")
        : "pruned_no_disk_dir";

    // Streaming QSA planning: kv.streaming_qsa (driven by the active multi-dimensional PlanCandidateChoice)
    const std::string qsa_mode = tbl.get_str("pass.kv.streaming_qsa.mode", "off");
    const bool qsa_explicit =
        contains_pass(req_en, PassId::KvStreamingQsa) ||
        (qsa_mode == "on" && tbl.is_explicit_value("pass.kv.streaming_qsa.mode"));
    const bool qsa_pred = kv_streaming_qsa_activation_predicate(facts_);
    const bool qsa_scope_ok = is_streaming_qsa_scope_admitted(facts_, fa_active);
    if (qsa_mode == "auto" && !contains_pass(req_dis, PassId::KvStreamingQsa)) {
        cand.consumed_planning_keys.push_back("pass.kv.streaming_qsa.mode");
    }
    const bool qsa_cs_tokens_explicit = tbl.is_explicit_value("pass.kv.streaming_qsa.cs_tokens");
    const bool qsa_cs_ratio_explicit  = tbl.is_explicit_value("pass.kv.streaming_qsa.cs_ratio");
    std::uint32_t qsa_aligned_cs = choice.use_streaming_qsa ? choice.cs_tokens : 0u;
    std::uint32_t qsa_eff_kv_size = 0u;
    const double qsa_eff_cs_ratio = (choice.use_streaming_qsa && choice.cs_ratio > 0.0)
        ? choice.cs_ratio
        : tbl.get_f64("pass.kv.streaming_qsa.cs_ratio", 0.0);
    std::string qsa_eff_gran = !choice.cs_granularity.empty()
        ? choice.cs_granularity
        : tbl.get_str("pass.kv.streaming_qsa.granularity", "low");
    bool qsa_fits_in_cs_bypass = choice.fits_in_cs_bypass;
    std::uint64_t streaming_host_backing_bytes = 0ULL;

    bool qsa_active = choice.use_streaming_qsa &&
                      !contains_pass(req_dis, PassId::KvStreamingQsa) &&
                      qsa_pred &&
                      qsa_scope_ok &&
                      !tiered_active;
    std::string qsa_reason = qsa_active
        ? "class3_qsa_streaming_active"
        : (qsa_fits_in_cs_bypass
               ? "pruned_streaming_fits_in_cs_bypass"
               : (!choice.kv_yield_reason.empty() && qsa_pred && qsa_scope_ok
                      ? ("pruned_" + choice.kv_yield_reason)
                      : (qsa_pred ? "pruned_scope_or_off" : "pruned_class3_predicate_unmet")));
    if (qsa_fits_in_cs_bypass) {
        cand.consumed_planning_keys.push_back("pass.kv.streaming_qsa.mode");
        if (qsa_cs_tokens_explicit) cand.consumed_planning_keys.push_back("pass.kv.streaming_qsa.cs_tokens");
        if (qsa_cs_ratio_explicit)  cand.consumed_planning_keys.push_back("pass.kv.streaming_qsa.cs_ratio");
        if (tbl.is_explicit_value("pass.kv.streaming_qsa.granularity")) {
            cand.consumed_planning_keys.push_back("pass.kv.streaming_qsa.granularity");
        }
    }
    if (qsa_active) {
        const std::uint32_t raw_ctx = (facts_.workload.n_ctx_total > 0u)
            ? facts_.workload.n_ctx_total
            : facts_.workload.n_ctx_per_slot;
        if (raw_ctx > 0u) {
            const NormalizedContextDims ncd = normalize_context_dims(
                raw_ctx, raw_ctx,
                std::max<std::uint32_t>(1u, facts_.workload.n_parallel),
                facts_.workload.n_batch,
                facts_.workload.n_ubatch,
                facts_.workload.kv_unified_requested);
            qsa_eff_kv_size = (ncd.n_ctx_seq > 0u) ? ncd.n_ctx_seq : raw_ctx;
        }
        streaming_host_backing_bytes = facts_.estimated_kv_bytes;
    }

    // Elastic-tail KV planning: kv.elastic_tail (preserves SWA, v_trans=!fa_active, and non-unified multi-stream restrictions)
    const std::string elastic_mode = tbl.get_str("pass.kv.elastic_tail.borrow", "off");
    const bool elastic_user_on =
        (elastic_mode == "on" && tbl.is_explicit_value("pass.kv.elastic_tail.borrow")) ||
        contains_pass(req_en, PassId::KvElasticTail);
    const bool elastic_auto_pruned_exact = effective_request_.strict_exact && !elastic_user_on;
    const bool elastic_layout_blocked =
        (facts_.model.n_layer_kv_swa > 0u) ||
        (!fa_active) ||
        (facts_.workload.n_parallel > 1u && !facts_.workload.kv_unified_requested);
    if (elastic_mode == "auto" && !contains_pass(req_dis, PassId::KvElasticTail)) {
        cand.consumed_planning_keys.push_back("pass.kv.elastic_tail.borrow");
    }
    bool elastic_active = !contains_pass(req_dis, PassId::KvElasticTail) &&
                          (elastic_user_on || elastic_mode == "auto") &&
                          paged_active && cand.paged_layers > 0u && !tiered_active && !qsa_active &&
                          !elastic_auto_pruned_exact && !elastic_layout_blocked;
    std::string elastic_reason = elastic_active
        ? "elastic_tail_l0_paged_active"
        : (!paged_active ? "pruned_dependency_moe_paged_pool_inactive"
                         : (elastic_layout_blocked ? "pruned_incompatible_swa_vtrans_or_multistream"
                                                   : (elastic_auto_pruned_exact ? "pruned_by_strict_exact" : "pruned_inactive")));

    // Phase 4: spec.auto_select
    const bool cli_spec_won_over_lower_dis =
        explicit_spec_is_active_now && is_spec_disable_strictly_lower_than_cli(effective_request_);
    const bool spec_active = !cand.chosen_spec_kind.empty() &&
                             (cli_spec_won_over_lower_dis || !contains_pass(req_dis, PassId::SpecAutoSelect));
    std::string spec_reason = "disabled";
    if (spec_active) {
        spec_reason = "selected:" + cand.chosen_spec_kind;
        if (!choice.spec_demoted_by_cliff && !choice.spec_cliff_reason.empty()) {
            spec_reason += ";spec_draft_demoted_expert_residency_cliff";
        }
    } else if ((cold_dtype != "off" || kv_sparse) && cand.spec_yield_allowed) {
        spec_reason = "option_a_yield_for_cold_or_sparse_kv";
        if (spec_mode == "auto" && !contains_pass(req_dis, PassId::SpecAutoSelect)) {
            cand.consumed_planning_keys.push_back("pass.spec.auto_select.mode");
        }
    } else if (effective_request_.legacy_entrypoint_compat &&
               effective_request_.explicit_spec_type.empty() &&
               (effective_request_.meta_preset_base == "exact" ||
                tbl.get_bool("pass.cap.joint_solver.kv_auto_exact", false) ||
                kv_mode == "b2_paged" || cold_dtype != "off" || kv_sparse)) {
        spec_reason = "blocked_exact_or_explicit_b2";
    } else if (!choice.spec_demoted_by_cliff && !choice.spec_cliff_reason.empty()) {
        spec_reason = "spec_draft_demoted_expert_residency_cliff";
        if (spec_mode == "auto" && !contains_pass(req_dis, PassId::SpecAutoSelect)) {
            cand.consumed_planning_keys.push_back("pass.spec.auto_select.mode");
        }
    } else if (spec_mode == "auto" && !contains_pass(req_dis, PassId::SpecAutoSelect)) {
        cand.consumed_planning_keys.push_back("pass.spec.auto_select.mode");
    }

    // Phase 4: spec.runtime_control
    const std::string gate_mode = tbl.get_str("pass.spec.runtime_control.concurrency_gate", "auto");
    const std::string adap_d = tbl.get_str("pass.spec.runtime_control.adaptive_d", "auto");
    if (!contains_pass(req_dis, PassId::SpecRuntimeControl)) {
        if (gate_mode == "auto") cand.consumed_planning_keys.push_back("pass.spec.runtime_control.concurrency_gate");
        if (adap_d == "auto") cand.consumed_planning_keys.push_back("pass.spec.runtime_control.adaptive_d");
    }
    auto has_runtime_rule_for_pass = [&](PassId pid) noexcept -> bool {
        for (const auto & r : effective_request_.rules) {
            if (r.stage != RuleStage::Runtime) continue;
            if (contains_pass(r.enable_passes, pid) || contains_pass(r.disable_passes, pid)) {
                return true;
            }
            for (const auto & sp : r.set_params) {
                if (sp.pass_id == pid) {
                    return true;
                }
            }
        }
        return false;
    };
    const bool has_runtime_rule_for_spec_ctrl = has_runtime_rule_for_pass(PassId::SpecRuntimeControl);
    const bool spec_ctrl_manual_allowed =
        !is_manual_mode || user_touched_pass(PassId::SpecRuntimeControl) || has_runtime_rule_for_spec_ctrl;
    bool spec_ctrl_active = !contains_pass(req_dis, PassId::SpecRuntimeControl) &&
                            spec_active &&
                            spec_ctrl_manual_allowed &&
                            (gate_mode != "off" || adap_d != "off" ||
                             contains_pass(req_en, PassId::SpecRuntimeControl) ||
                             has_runtime_rule_for_spec_ctrl);
    std::string spec_ctrl_reason = spec_ctrl_active
        ? "active_with_speculation"
        : (is_manual_mode && !spec_ctrl_manual_allowed
               ? "pruned_manual_mode_unnamed"
               : "pruned_no_active_spec");

    // Phase 4: sched.slot_batching
    const std::string exp_aware = tbl.get_str("pass.sched.slot_batching.expert_aware", "off");
    const std::string mixed_cap = tbl.get_str("pass.sched.slot_batching.mixed_prefill_cap", "auto");
    if (!contains_pass(req_dis, PassId::SchedSlotBatching)) {
        if (exp_aware == "auto") cand.consumed_planning_keys.push_back("pass.sched.slot_batching.expert_aware");
        if (mixed_cap == "auto") cand.consumed_planning_keys.push_back("pass.sched.slot_batching.mixed_prefill_cap");
    }
    const bool expert_aware_effective =
        (exp_aware == "on") || (exp_aware == "auto" && paged_active && cand.paged_layers > 0u);
    const bool has_runtime_rule_for_sched = has_runtime_rule_for_pass(PassId::SchedSlotBatching);
    const bool sched_manual_allowed =
        !is_manual_mode || user_touched_pass(PassId::SchedSlotBatching) || has_runtime_rule_for_sched;
    bool sched_active = !contains_pass(req_dis, PassId::SchedSlotBatching) &&
                        sched_manual_allowed &&
                        facts_.workload.n_parallel > 1u &&
                        !facts_.workload.has_multimodal &&
                        (expert_aware_effective ||
                         contains_pass(req_en, PassId::SchedSlotBatching) ||
                         has_runtime_rule_for_sched ||
                         (mixed_cap != "off" &&
                          (tbl.is_explicit_value("pass.sched.slot_batching.mixed_prefill_cap") ||
                           tbl.is_explicit_value("pass.sched.slot_batching.mixed_prefill_cap_tighten_only") ||
                           (!is_manual_mode && effective_request_.hot_switch_api))));
    std::string sched_reason = sched_active ? "multi_slot_batching_active" : "pruned_single_slot_or_off";
    if (sched_active && tiered_active) {
        sched_reason += "+single_seq_per_ubatch_from_kv_tiered_m3";
    }

    // ------------------------------------------------------------------------
    // P5 Final Dependency Closure
    // ------------------------------------------------------------------------
    if (!paged_active) {
        cand.paged_layers = 0u;
        cand.weight_tier = WeightResidencyTier::CsAll;
        vram_pol_active = false;
        cold_active = false;
        async_active = false;
        elastic_active = false;
    }
    if (!tiered_active) {
        warm_active = false;
    }
    if (!spec_active) {
        spec_ctrl_active = false;
    }

    auto record_pass = [&](PassId pid, bool active, std::string reason) {
        if (active) {
            cand.active_passes.push_back(pid);
        }
        cand.pass_audit.push_back(PassAuditRecord{pid, active, std::move(reason)});
    };

    // Mark desktop_vram guard & policy parameters as consumed so strict_tuning never flags them as orphaned.
    for (const char * dv_key : {
             "pass.guard.desktop_vram.guard",
             "pass.guard.desktop_vram.headroom_tier",
             "pass.guard.desktop_vram.max_pct",
             "pass.guard.desktop_vram.driver_reserve",
             "pass.guard.desktop_vram.uma_reserve",
             "pass.guard.desktop_vram.allow_headless_override",
             "pass.guard.desktop_vram.allow_uma_relax"}) {
        if (effective_request_.field_intents.count(dv_key) > 0u) {
            cand.consumed_planning_keys.push_back(dv_key);
        }
    }
    record_pass(PassId::GuardDesktopVram, true,
                contains_pass(req_dis, PassId::GuardDesktopVram)
                    ? "non_bypassable_core_gui_delta_off_requested"
                    : "non_bypassable_core");
    record_pass(PassId::GuardHwCompat, true,
                guard_hw_compat_activation_predicate(facts_)
                    ? "universal_checks_plus_class3_hw_subrules"
                    : "universal_checks_only_class3_pruned");
    record_pass(PassId::GuardDevicePlacement, true, "non_bypassable_core");
    record_pass(PassId::CapJointSolver, true, "non_bypassable_core");
    record_pass(PassId::MoePagedPool, paged_active, paged_reason);
    record_pass(PassId::MoeVramPolicy, vram_pol_active, vram_pol_reason);
    record_pass(PassId::MoeColdCpu, cold_active, cold_reason);
    record_pass(PassId::MoeAsyncPipeline, async_active, async_reason);
    record_pass(PassId::IoStorageEngine, io_active, io_reason);
    record_pass(PassId::KvTieredM3, tiered_active, tiered_reason);
    record_pass(PassId::KvWarmCache, warm_active, warm_reason);
    record_pass(PassId::KvDiskSpill, spill_active, spill_reason);
    record_pass(PassId::KvStreamingQsa, qsa_active, qsa_reason);
    record_pass(PassId::KvElasticTail, elastic_active, elastic_reason);
    record_pass(PassId::SpecAutoSelect, spec_active, spec_reason);
    record_pass(PassId::SpecRuntimeControl, spec_ctrl_active, spec_ctrl_reason);
    record_pass(PassId::SchedSlotBatching, sched_active, sched_reason);

    // Phase 3 Specialized Backend Kernel Tuning (manual-only, G4 context-frozen)
    {
        const auto & ec = facts_.topology.ext_caps;
        const BackendKind be = facts_.topology.backend;
        const bool kt_disabled = contains_pass(req_dis, PassId::BackendKernelTuning);
        const bool hip_ready =
            (be == BackendKind::Hip) && ec.hip_rdna3_mmvq && (ec.hip_rdna3_mmvq_abi >= 2u);
        const bool vk_ink_ready =
            (be == BackendKind::Vulkan) && ec.vulkan_fused_ops && (ec.vulkan_fused_ops_abi >= 2u);
        const bool vk_mmid_ready =
            (be == BackendKind::Vulkan) && ec.vulkan_mmid_small_batch && (ec.vulkan_mmid_small_batch_abi >= 2u);
        const bool any_kt_ready = hip_ready || vk_ink_ready || vk_mmid_ready;
        const bool kt_active = !kt_disabled && any_kt_ready;
        std::string kt_reason = kt_disabled
            ? "explicitly_disabled_standard_tuning_fix_intact"
            : (any_kt_ready
                   ? "per_instance_kernel_tuning_abi2_active"
                   : "no_compiled_abi2_kernel_tuning_for_backend");
        if (kt_active) {
            for (const char * kt_key : {
                     "pass.backend.kernel_tuning.hip_rdna3_mmvq_mode",
                     "pass.backend.kernel_tuning.vk_inkling2_fusion",
                     "pass.backend.kernel_tuning.vk_mmid_small_batch"}) {
                if (effective_request_.field_intents.count(kt_key) > 0u) {
                    cand.consumed_planning_keys.push_back(kt_key);
                }
            }
        }
        record_pass(PassId::BackendKernelTuning, kt_active, std::move(kt_reason));
    }

    sort_unique_passes(cand.active_passes);
    sort_unique_strings(cand.consumed_planning_keys);

    // Populate CandidatePlan effective_hot_snapshot DIRECTLY from closed effective values
    // (finalize_attempt copies this snapshot verbatim; zero raw-string re-derivation!).
    cand.effective_hot_snapshot.policy_version = 1u;
    if (!spec_ctrl_active) {
        cand.effective_hot_snapshot.spec_concurrency_gate_mode = HotSwitchTriMode::Off;
        cand.effective_hot_snapshot.spec_concurrency_gate_enabled = false;
        cand.effective_hot_snapshot.spec_adaptive_d_enabled = false;
        cand.effective_hot_snapshot.spec_adaptive_cap_d = 0u;
    } else {
        if (gate_mode == "on") {
            cand.effective_hot_snapshot.spec_concurrency_gate_mode = HotSwitchTriMode::On;
        } else if (gate_mode == "off") {
            cand.effective_hot_snapshot.spec_concurrency_gate_mode = HotSwitchTriMode::Off;
        } else {
            cand.effective_hot_snapshot.spec_concurrency_gate_mode = HotSwitchTriMode::Auto;
        }
        cand.effective_hot_snapshot.spec_concurrency_gate_enabled =
            (gate_mode == "on" || (gate_mode == "auto" && facts_.model.sparsity_class == SparsityClass::SparseMoe));
        cand.effective_hot_snapshot.spec_adaptive_d_enabled = (adap_d != "off");
        cand.effective_hot_snapshot.spec_adaptive_cap_d =
            static_cast<std::uint32_t>(std::max<std::int64_t>(0, tbl.get_i64("pass.spec.runtime_control.adaptive_cap_d", 0)));
    }
    if (!sched_active) {
        cand.effective_hot_snapshot.mixed_prefill_cap_mode = MixedPrefillCapMode::Off;
        cand.effective_hot_snapshot.mixed_prefill_cap_tokens = 0u;
    } else if (mixed_cap == "off") {
        cand.effective_hot_snapshot.mixed_prefill_cap_mode = MixedPrefillCapMode::Off;
        cand.effective_hot_snapshot.mixed_prefill_cap_tokens = 0u;
    } else if (mixed_cap == "auto") {
        std::uint32_t auto_cap =
            (facts_.workload.n_parallel > 1u && facts_.workload.n_ubatch > 0u)
                ? facts_.workload.n_ubatch
                : 0u;
        if (cand.effective_max_ubatch > 0u && auto_cap > cand.effective_max_ubatch) {
            auto_cap = cand.effective_max_ubatch;
        }
        cand.effective_hot_snapshot.mixed_prefill_cap_mode = MixedPrefillCapMode::Auto;
        cand.effective_hot_snapshot.mixed_prefill_cap_tokens = auto_cap;
    } else {
        std::uint32_t parsed_cap = 0u;
        if (parse_u32_strict_local(mixed_cap, parsed_cap)) {
            if (parsed_cap > 0u && cand.effective_max_ubatch > 0u && parsed_cap > cand.effective_max_ubatch) {
                parsed_cap = cand.effective_max_ubatch;
            }
            cand.effective_hot_snapshot.mixed_prefill_cap_mode =
                (parsed_cap == 0u) ? MixedPrefillCapMode::Off : MixedPrefillCapMode::Explicit;
            cand.effective_hot_snapshot.mixed_prefill_cap_tokens = parsed_cap;
        } else {
            cand.effective_hot_snapshot.mixed_prefill_cap_mode = MixedPrefillCapMode::Off;
            cand.effective_hot_snapshot.mixed_prefill_cap_tokens = 0u;
        }
    }
    cand.effective_hot_snapshot.slot_sched_expert_aware = sched_active && expert_aware_effective;
    cand.effective_hot_snapshot.mixed_prefill_cap_tighten_only =
        tbl.get_bool("pass.sched.slot_batching.mixed_prefill_cap_tighten_only", false);
    cand.effective_hot_snapshot.vram_policy_mode = vram_pol_dec.hot_snapshot_code;

    // Evaluate decoupled 4-way async transfer capability split and per-capability arbitration audit.
    {
        AsyncTransferCapabilitySplit async_split{};
        std::vector<ConflictDiagnostic> cap_audit_diags;
        cand.capability_resolutions = evaluate_candidate_capabilities(
            effective_request_, facts_, cand, async_split, cap_audit_diags);
        cand.async_capability_split = std::move(async_split);
    }

    // Never select auto Q8_0 summary when supports_fa_q8_0 != Supported (Unknown != Supported).
    if (tiered_active &&
        tbl.get_str("pass.kv.tiered_m3.summary_dtype") == "q8_0" &&
        !tbl.is_explicit_value("pass.kv.tiered_m3.summary_dtype") &&
        op_caps.supports_fa_q8_0 != TriStateCap::Supported) {
        auto & sum_p = tbl.fields["pass.kv.tiered_m3.summary_dtype"];
        sum_p.resolved_literal = "f16";
        sum_p.reason = "fa_q8_0_not_supported_keep_f16";
    }

    // Populate realistic per-device budget slices deterministically sorted by device_idx.
    std::vector<DeviceFacts> sorted_devs = facts_.topology.devices;
    std::sort(sorted_devs.begin(), sorted_devs.end(), [](const DeviceFacts & a, const DeviceFacts & b) {
        return a.device_idx < b.device_idx;
    });

    // Compute overflow-checked workspace upper bound & host budget reservation.
    std::uint64_t ws_upper = 0ULL;
    if (!checked_add_u64(facts_.compute_workspace_bytes, choice.draft_compute_slack_bytes, ws_upper)) {
        push_hard(out_diags, "hard_conflict", "budget_arithmetic_overflow",
                  "graph_workspace_upper_bytes", "uint64_overflow",
                  "compute_workspace_bytes + draft_compute_slack_bytes overflowed uint64_t",
                  "provide valid finite workspace estimates");
        state_ = SessionState::Aborted;
        aborted_ = true;
        return false;
    }
    cand.graph_workspace_upper_bytes = ws_upper;

    const std::uint64_t explicit_hs = tbl.get_u64_bytes("pass.cap.joint_solver.hs_budget", 0ULL);
    const std::uint64_t explicit_kv_ram = tbl.get_u64_bytes("pass.cap.joint_solver.kv_ram_budget", 0ULL);
    const std::int64_t eff_ngl_ple = tbl.get_i64("pass.guard.device_placement.ngl", -1);
    const PlePlacementBreakdown ple_pl = compute_ple_placement(facts_, eff_ngl_ple);
    const std::uint64_t ple_host_req = ple_pl.host_total_bytes;
    std::uint64_t est_host_hs = explicit_hs;
    bool ple_preempted_hs_local = false;
    if (est_host_hs == 0ULL && paged_active && tbl.host_hs_usable &&
        facts_.model.total_expert_bytes > tbl.net_expert_vram_bytes) {
        const std::uint64_t overflow_exp = facts_.model.total_expert_bytes - tbl.net_expert_vram_bytes;
        const std::uint64_t host_usable = compute_host_usable_budget_bytes(facts_.host);
        if (host_usable > 0ULL) {
            const bool cpu_only_hs =
                sorted_devs.empty() || facts_.topology.backend == BackendKind::Cpu;
            const std::int64_t eff_ngl_hs = eff_ngl_ple;
            const bool weights_on_host_hs = cpu_only_hs || (eff_ngl_hs == 0);
            const std::uint64_t host_non_exp_excl_ple =
                sat_sub_u64(facts_.model.total_non_expert_bytes, ple_pl.gpu_non_exp_table_deduct);
            const std::uint64_t host_fixed_w =
                (weights_on_host_hs && !facts_.model_weights_already_in_baseline)
                    ? ((cand.paged_layers > 0u)
                           ? host_non_exp_excl_ple
                           : sat_add_u64(host_non_exp_excl_ple, facts_.model.total_expert_bytes))
                    : 0ULL;
            const bool kv_on_host_hs = cpu_only_hs || !facts_.workload.kv_offload_gpu;
            const std::uint64_t host_fixed_kv = kv_on_host_hs ? facts_.estimated_kv_bytes : 0ULL;
            const std::uint64_t host_fixed_st =
                kv_on_host_hs
                    ? sat_sub_u64(compute_total_fixed_non_full_state_bytes(facts_.model), ple_pl.host_hist_bytes)
                    : 0ULL;
            const std::uint64_t host_fixed_ws = cpu_only_hs ? cand.graph_workspace_upper_bytes : 0ULL;
            const std::uint64_t host_fixed_other_no_ple = sat_add_u64(
                sat_add_u64(host_fixed_w, host_fixed_kv),
                sat_add_u64(sat_add_u64(host_fixed_st, host_fixed_ws),
                            sat_add_u64(explicit_kv_ram, streaming_host_backing_bytes)));
            const std::uint64_t host_fixed_other = sat_add_u64(host_fixed_other_no_ple, ple_host_req);
            const std::uint64_t rem_without_ple = sat_sub_u64(host_usable, host_fixed_other_no_ple);
            const std::uint64_t rem_host_for_hs = sat_sub_u64(host_usable, host_fixed_other);
            est_host_hs = std::min(overflow_exp, rem_host_for_hs);
            if (ple_host_req > 0ULL && est_host_hs < std::min(overflow_exp, rem_without_ple)) {
                ple_preempted_hs_local = true;
            }
        } else {
            est_host_hs = overflow_exp;
        }
    }
    cand.expert_hs_budget_bytes = est_host_hs;
    cand.ple_host_reserved_bytes = ple_host_req;
    cand.ple_host_table_reserved_bytes = ple_pl.host_table_bytes;
    cand.ple_preempted_hs = ple_preempted_hs_local;
    cand.ple_lazy_mmap_bounded = ple_pl.table_working_set_bounded;
    if (ple_pl.table_working_set_bounded) {
        push_advisory(out_diags, "advisory_warn", "ple_lazy_mmap_working_set_bounded",
                      "ple_static_table_bytes=" + std::to_string(facts_.model.ple_static_table_bytes),
                      "effective_working_set_bytes=" + std::to_string(ple_pl.host_table_bytes),
                      "lazy-mmap PLE embedding table (>4 GiB) exceeds half of usable host RAM; "
                      "billing active demand-paged working set rather than 100% locked virtual size",
                      "no action needed unless zero-page-fault residency of the entire PLE table is desired");
    }
    cand.host_budget_reserved_bytes = sat_add_u64(
        sat_add_u64(est_host_hs, explicit_kv_ram),
        sat_add_u64(streaming_host_backing_bytes, ple_host_req));

    // Compute per-device weight CS & KV GPU distribution weights.
    const std::size_t n_devs = sorted_devs.size();
    std::vector<double> split_weights(n_devs, 0.0);
    if (n_devs > 0u) {
        bool used_explicit_split = false;
        if (effective_request_.explicit_tensor_split.size() == n_devs) {
            double ssum = 0.0;
            for (double w : effective_request_.explicit_tensor_split) ssum += w;
            if (ssum > 0.0) {
                for (std::size_t i = 0u; i < n_devs; ++i) {
                    split_weights[i] = effective_request_.explicit_tensor_split[i] / ssum;
                }
                used_explicit_split = true;
            }
        }
        if (!used_explicit_split) {
            std::uint64_t total_free = 0ULL;
            for (const auto & d : sorted_devs) total_free = sat_add_u64(total_free, d.vram_free_bytes);
            if (total_free > 0ULL) {
                for (std::size_t i = 0u; i < n_devs; ++i) {
                    split_weights[i] = static_cast<double>(sorted_devs[i].vram_free_bytes) /
                                       static_cast<double>(total_free);
                }
            } else {
                for (std::size_t i = 0u; i < n_devs; ++i) {
                    split_weights[i] = 1.0 / static_cast<double>(n_devs);
                }
            }
        }
    }

    // Pre-compute single-source per-pool authorized budget D (H_raw / H_eff / R / C / Q / D)
    // and check whether any GPU pool has known free capacity.
    std::vector<ConflictDiagnostic> slice_bdiags;
    const PoolBudgetLookup slice_budget_lu =
        build_pool_budget_lookup(effective_request_, facts_, reservation_ledger_, slice_bdiags);
    cand.pool_budgets = slice_budget_lu.pools;

    std::map<std::uint32_t, std::uint64_t> pool_ceiling_for_slice;
    std::map<std::uint32_t, bool> pool_is_uma_for_slice;
    std::map<std::uint32_t, std::uint64_t> pool_headroom_remaining;
    std::map<std::uint32_t, bool> pool_cap_known_for_slice;
    bool any_slice_cap_known = false;
    {
        const std::uint32_t slice_host_pid = effective_host_pool_id(facts_);
        const auto slice_pools = aggregate_physical_pools(sorted_devs);
        for (const auto & kv : slice_pools) {
            const std::uint32_t pid = kv.first;
            const AggregatedPhysicalPool & pool = kv.second;
            const PoolBudgetResult * pb = slice_budget_lu.find_pool(pid);
            const bool ck = (pb != nullptr) && pb->capacity_known;
            const std::uint64_t ceil_b = (pb != nullptr) ? pb->pool_cap_d_bytes : 0ULL;
            pool_cap_known_for_slice[pid] = ck;
            pool_ceiling_for_slice[pid] = ceil_b;
            pool_is_uma_for_slice[pid] = pool.is_unified_memory;
            pool_headroom_remaining[pid] = (pool.is_unified_memory && pid == slice_host_pid && ck)
                ? sat_sub_u64(ceil_b, cand.host_budget_reserved_bytes)
                : ceil_b;
            if (ck) any_slice_cap_known = true;
        }
    }

    const std::int64_t eff_ngl = tbl.get_i64("pass.guard.device_placement.ngl", -1);
    const bool gpu_weights_active =
        (facts_.topology.backend != BackendKind::Cpu && !sorted_devs.empty() && eff_ngl != 0);
    // Never zero total_cs_experts when free capacity is unknown (vram_free_bytes == 0),
    // so validate_candidate() always observes demand > 0 and fails closed!
    const std::uint64_t total_cs_experts = paged_active
        ? (any_slice_cap_known
               ? std::min(facts_.model.total_expert_bytes, tbl.net_expert_vram_bytes)
               : (gpu_weights_active ? facts_.model.total_expert_bytes : 0ULL))
        : (gpu_weights_active ? facts_.model.total_expert_bytes : 0ULL);
    const std::uint64_t total_non_exp_gpu = gpu_weights_active
        ? ple_pl.effective_gpu_non_expert_bytes(facts_.model.total_non_expert_bytes)
        : 0ULL;
    std::uint64_t total_gpu_kv =
        (facts_.topology.backend != BackendKind::Cpu && !sorted_devs.empty() && facts_.workload.kv_offload_gpu)
            ? facts_.estimated_kv_bytes
            : 0ULL;
    if (qsa_active && total_gpu_kv > 0ULL && qsa_aligned_cs > 0u && qsa_eff_kv_size > 0u &&
        qsa_aligned_cs < qsa_eff_kv_size) {
        // Streaming QSA keeps only aligned CS tokens on GPU while host backing holds full KV.
        const double scale = static_cast<double>(qsa_aligned_cs) / static_cast<double>(qsa_eff_kv_size);
        total_gpu_kv = static_cast<std::uint64_t>(std::ceil(static_cast<double>(total_gpu_kv) * scale));
    }
    const std::uint64_t total_fixed_non_full_state = sat_add_u64(
        sat_add_u64(facts_.model.estimated_recurrent_state_bytes, facts_.model.estimated_swa_kv_bytes),
        sat_add_u64(ple_pl.gpu_hist_bytes,
                    sat_add_u64(facts_.model.estimated_replay_scratch_bytes,
                                facts_.model.estimated_indexer_kv_bytes)));
    const std::uint64_t total_gpu_fixed_state =
        (facts_.topology.backend != BackendKind::Cpu && !sorted_devs.empty() && facts_.workload.kv_offload_gpu)
            ? total_fixed_non_full_state
            : 0ULL;

    // Pass 1 over devices: compute per-device fixed demands and solve exact paged expert headroom
    // per physical pool (accounting for existing incremental alloc_views consistently with validate_candidate).
    std::vector<std::uint64_t> non_exp_per_dev(n_devs, 0ULL);
    std::vector<std::uint64_t> exp_per_dev(n_devs, 0ULL);
    std::vector<std::uint64_t> kv_per_dev(n_devs, 0ULL);
    std::vector<std::uint64_t> state_per_dev(n_devs, 0ULL);
    std::vector<std::uint64_t> draft_per_dev(n_devs, 0ULL);
    std::map<std::uint32_t, std::uint64_t> non_exp_by_pool;
    std::map<std::uint32_t, std::uint64_t> kv_by_pool;
    std::map<std::uint32_t, std::uint64_t> state_by_pool;
    std::map<std::uint32_t, std::uint64_t> draft_by_pool;
    std::map<std::uint32_t, std::uint64_t> ws_by_pool;
    for (std::size_t i = 0u; i < n_devs; ++i) {
        const auto & dev = sorted_devs[i];
        non_exp_per_dev[i] = static_cast<std::uint64_t>(
            std::floor(static_cast<double>(total_non_exp_gpu) * split_weights[i]));
        exp_per_dev[i] = static_cast<std::uint64_t>(
            std::floor(static_cast<double>(total_cs_experts) * split_weights[i]));
        kv_per_dev[i] = static_cast<std::uint64_t>(
            std::floor(static_cast<double>(total_gpu_kv) * split_weights[i]));
        state_per_dev[i] = static_cast<std::uint64_t>(
            std::floor(static_cast<double>(total_gpu_fixed_state) * split_weights[i]));
        if (choice.target_device_idx == dev.device_idx ||
            (choice.target_device_idx < 0 && dev.device_idx == facts_.topology.primary_device_idx)) {
            draft_per_dev[i] = choice.draft_vram_bytes;
        }
        const std::uint64_t eff_non_exp_i = facts_.model_weights_already_in_baseline ? 0ULL : non_exp_per_dev[i];
        non_exp_by_pool[dev.mem_pool_id] = sat_add_u64(non_exp_by_pool[dev.mem_pool_id], eff_non_exp_i);
        kv_by_pool[dev.mem_pool_id]      = sat_add_u64(kv_by_pool[dev.mem_pool_id], kv_per_dev[i]);
        state_by_pool[dev.mem_pool_id]   = sat_add_u64(state_by_pool[dev.mem_pool_id], state_per_dev[i]);
        draft_by_pool[dev.mem_pool_id]   = sat_add_u64(draft_by_pool[dev.mem_pool_id], draft_per_dev[i]);
        if (dev.device_idx == facts_.topology.primary_device_idx) {
            ws_by_pool[dev.mem_pool_id] = sat_add_u64(ws_by_pool[dev.mem_pool_id], cand.graph_workspace_upper_bytes);
        }
    }
    if (paged_active && !sorted_devs.empty()) {
        const auto ex_sum = account_alloc_views_by_pool(facts_.alloc_views);
        std::map<std::uint32_t, std::uint64_t> ex_views_by_pool;
        for (const auto & pb : ex_sum.per_pool) {
            ex_views_by_pool[pb.mem_pool_id] = pb.incremental_new_bytes;
        }
        const auto ex_w   = account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::Weights);
        const auto ex_kv  = account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::KvCache);
        const auto ex_st  = account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::NonFullState);
        const auto ex_dr  = account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::Draft);
        const auto ex_ws  = account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::Workspace);
        const auto ex_hst = account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::HostQuota);

        const std::uint32_t slice_host_pid = effective_host_pool_id(facts_);
        for (const auto & [pid, ck] : pool_cap_known_for_slice) {
            if (!ck) {
                continue;
            }
            const std::uint64_t ceil_b = pool_ceiling_for_slice[pid];
            const std::uint64_t base_v = ex_views_by_pool.count(pid) ? ex_views_by_pool[pid] : 0ULL;
            const std::uint64_t bw  = ex_w.count(pid)   ? ex_w.at(pid)   : 0ULL;
            const std::uint64_t bkv = ex_kv.count(pid)  ? ex_kv.at(pid)  : 0ULL;
            const std::uint64_t bst = ex_st.count(pid)  ? ex_st.at(pid)  : 0ULL;
            const std::uint64_t bdr = ex_dr.count(pid)  ? ex_dr.at(pid)  : 0ULL;
            const std::uint64_t bws = ex_ws.count(pid)  ? ex_ws.at(pid)  : 0ULL;
            const std::uint64_t bh  = ex_hst.count(pid) ? ex_hst.at(pid) : 0ULL;
            const std::uint64_t host_req =
                (pool_is_uma_for_slice[pid] && pid == slice_host_pid) ? cand.host_budget_reserved_bytes : 0ULL;
            const std::uint64_t fixed_non_weight = sat_add_u64(
                base_v,
                sat_add_u64(
                    sat_add_u64(sat_sub_u64(kv_by_pool[pid], bkv), sat_sub_u64(state_by_pool[pid], bst)),
                    sat_add_u64(sat_sub_u64(draft_by_pool[pid], bdr),
                                sat_add_u64(sat_sub_u64(ws_by_pool[pid], bws), sat_sub_u64(host_req, bh)))));
            const std::uint64_t rem_after_fixed = sat_sub_u64(ceil_b, fixed_non_weight);
            const std::uint64_t max_total_weights = sat_add_u64(bw, rem_after_fixed);
            std::uint64_t exp_room = sat_sub_u64(max_total_weights, non_exp_by_pool[pid]);
            if (paged_active && qsa_active) {
                const auto prim_pid = find_device_mem_pool_id(facts_, facts_.topology.primary_device_idx);
                if (prim_pid.has_value() && *prim_pid == pid) {
                    const std::uint64_t qsa_st = std::clamp<std::uint64_t>(
                        facts_.estimated_kv_bytes / 16ULL, 8ULL * kMiB, 64ULL * kMiB);
                    const std::uint64_t async_st =
                        (async_active && choice.async_h2d_mode != "off")
                            ? std::clamp<std::uint64_t>(facts_.model.total_expert_bytes / 32ULL, 16ULL * kMiB, 256ULL * kMiB)
                            : 0ULL;
                    const std::uint64_t combined_st = sat_add_u64(qsa_st, async_st);
                    // Carve out Streaming QSA staging (plus optional Async H2D staging when healthy expert room exists)
                    // so flexible paged expert cache slots never starve required staging headroom.
                    if (exp_room >= sat_add_u64(combined_st, 512ULL * kMiB)) {
                        exp_room -= combined_st;
                    } else if (exp_room >= qsa_st) {
                        exp_room -= qsa_st;
                    } else {
                        exp_room = 0ULL;
                    }
                }
            }
            pool_headroom_remaining[pid] = exp_room;
        }
    }

    const std::uint8_t tier_code = tiered_active ? cold_dtype_to_tier_code(cold_dtype) : 0u;
    std::vector<std::uint64_t> slice_exp_budgets(n_devs, 0ULL);
    for (std::size_t i = 0u; i < n_devs; ++i) {
        const auto & dev = sorted_devs[i];
        PerDevicePlanSlice slice{};
        slice.device_idx = dev.device_idx;
        slice.mem_pool_id = dev.mem_pool_id;
        slice.stable_device_id = dev.stable_device_id;
        slice.kv_gpu_bytes = kv_per_dev[i];
        slice.fixed_non_full_state_bytes = state_per_dev[i];
        slice.draft_vram_bytes = draft_per_dev[i];
        std::uint64_t exp_i = exp_per_dev[i];
        if (paged_active && !facts_.model_weights_already_in_baseline &&
            pool_cap_known_for_slice[dev.mem_pool_id]) {
            auto & rem = pool_headroom_remaining[dev.mem_pool_id];
            exp_i = std::min(exp_i, rem);
            rem -= exp_i;
        }
        slice_exp_budgets[i] = any_slice_cap_known ? exp_i : 0ULL;
        slice.weight_cs_bytes = sat_add_u64(non_exp_per_dev[i], exp_i);
        slice.kv_tier_code = tier_code;
        slice.kv_cold_dtype = tiered_active ? cold_dtype : "off";
        slice.kv_sparse_enabled = tiered_active && kv_sparse;
        // Preserve user kv_unified setting unmodified (advisor warns, never mutates).
        slice.kv_unified = facts_.workload.kv_unified_requested;
        slice.flash_attn_active = fa_active;
        cand.per_device_slices.push_back(std::move(slice));
    }

    if (facts_.model.n_layer_logical > 0u) {
        cand.per_layer_kv_tier.assign(facts_.model.n_layer_logical, tier_code);
    }

    // KvResidencyTier summary
    if (tier3_spill_active) {
        cand.kv_tier = KvResidencyTier::CsPlusHsPlusSs;
    } else if (tiered_active && has_l3_l4) {
        cand.kv_tier = KvResidencyTier::CsPlusHs;
    } else {
        cand.kv_tier = KvResidencyTier::CsAll;
    }

    // Apply atomic cap.joint_solver when pre-sampled capacity inputs were bound to this session.
    bool joint_infeasible = false;
    std::string joint_infeasible_err;
    if (joint_kv_auto_input_.has_value() || !joint_pre_kv_devices_.empty() ||
        !joint_post_kv_devices_.empty() || joint_host_budget_input_.has_value()) {
        JointCapacityInput jci{};
        jci.facts = facts_;
        jci.request = effective_request_;
        jci.kv_auto_input = joint_kv_auto_input_;
        jci.pre_kv_devices = joint_pre_kv_devices_;
        jci.post_kv_devices = joint_post_kv_devices_;
        jci.host_budget_input = joint_host_budget_input_;
        if (qsa_active && jci.kv_auto_input.has_value()) {
            // Streaming QSA manages its own hot GPU KV window + host backing; keep plan_kv_auto
            // out of mutually exclusive B2/M3 tiered KV and B1 hybrid paths.
            jci.kv_auto_input->b2_eligible = false;
            jci.kv_auto_input->b1_eligible = false;
        }
        if (qsa_active && qsa_aligned_cs > 0u && qsa_eff_kv_size > 0u &&
            qsa_aligned_cs < qsa_eff_kv_size) {
            // Streaming QSA keeps only aligned CS tokens on GPU while host backing holds full KV
            // (already accounted in jci.streaming_host_backing_bytes). Scale GPU KV inputs to CS size
            // so cap.joint_solver / plan_kv_auto does not falsely reject Streaming QSA on long contexts!
            const double qsa_scale =
                static_cast<double>(qsa_aligned_cs) / static_cast<double>(qsa_eff_kv_size);
            auto scale_kv = [qsa_scale](std::uint64_t b) noexcept -> std::uint64_t {
                return (b == 0ULL)
                    ? 0ULL
                    : static_cast<std::uint64_t>(std::ceil(static_cast<double>(b) * qsa_scale));
            };
            jci.facts.estimated_kv_bytes = scale_kv(jci.facts.estimated_kv_bytes);
            jci.facts.f16_equiv_kv_bytes = scale_kv(jci.facts.f16_equiv_kv_bytes);
            if (jci.kv_auto_input.has_value()) {
                jci.kv_auto_input->full_kv_bytes       = scale_kv(jci.kv_auto_input->full_kv_bytes);
                jci.kv_auto_input->f16_equiv_kv_bytes  = scale_kv(jci.kv_auto_input->f16_equiv_kv_bytes);
                jci.kv_auto_input->f16_equiv_k_bytes   = scale_kv(jci.kv_auto_input->f16_equiv_k_bytes);
                jci.kv_auto_input->q8_0_equiv_kv_bytes = scale_kv(jci.kv_auto_input->q8_0_equiv_kv_bytes);
            }
            for (auto & p1_dev : jci.pre_kv_devices) {
                for (auto & lb : p1_dev.per_layer_kv_est_bytes) {
                    lb = scale_kv(lb);
                }
            }
        }
        jci.is_paged_moe = paged_active && cand.paged_layers > 0u;
        jci.is_all_resident = paged_active && (cand.paged_layers == 0u);
        jci.n_slots = std::max<std::size_t>(1u, facts_.workload.n_parallel);
        jci.draft_vram_reserve_bytes = choice.draft_vram_bytes;
        jci.draft_device_idx = choice.target_device_idx;
        jci.streaming_host_backing_bytes = streaming_host_backing_bytes;
        if (paged_active && qsa_active) {
            const std::uint64_t qsa_st = std::clamp<std::uint64_t>(
                facts_.estimated_kv_bytes / 16ULL, 8ULL * kMiB, 64ULL * kMiB);
            const std::uint64_t async_st =
                (async_active && choice.async_h2d_mode != "off")
                    ? std::clamp<std::uint64_t>(facts_.model.total_expert_bytes / 32ULL, 16ULL * kMiB, 256ULL * kMiB)
                    : 0ULL;
            const auto prim_pid = find_device_mem_pool_id(facts_, facts_.topology.primary_device_idx);
            const std::uint64_t prim_rem =
                (prim_pid.has_value() && pool_headroom_remaining.count(*prim_pid))
                    ? pool_headroom_remaining.at(*prim_pid)
                    : 0ULL;
            jci.primary_pool_staging_carveout_bytes =
                (prim_rem >= 512ULL * kMiB) ? sat_add_u64(qsa_st, async_st) : qsa_st;
        }
        ActiveDraftSpec ads{};
        ads.source_kind = choice.source_kind;
        ads.spec_kind = choice.spec_kind;
        ads.model_path = choice.model_path;
        ads.draft_vram_bytes = choice.draft_vram_bytes;
        ads.draft_compute_slack_bytes = choice.draft_compute_slack_bytes;
        ads.target_device_idx = choice.target_device_idx;
        jci.active_draft = std::move(ads);
        jci.precomputed_pool_budgets = cand.pool_budgets;
        const JointCapacityPlan jplan = solve_joint_capacity_plan(jci);
        apply_joint_capacity_to_candidate(jplan, cand);
        cand.joint_solver_invoked = true;
        if (!jplan.feasible) {
            joint_infeasible = true;
            joint_infeasible_err = !jplan.error.empty() ? jplan.error : jplan.reason;
        }
    } else {
        // Record compact elastic / fallback summary even when only Pre-Load facts were provided.
        cand.elastic_kv_eligible = elastic_active;
        std::set<std::string> seen_fb_ids;
        cand.spec_fallback_chain_ids.reserve(fallback_queue_.size());
        for (const auto & fc : fallback_queue_) {
            if (seen_fb_ids.insert(fc.fallback_id).second) {
                cand.spec_fallback_chain_ids.push_back(fc.fallback_id);
            }
        }
        const std::uint32_t plan_ub =
            (cand.effective_max_ubatch > 0u)
                ? cand.effective_max_ubatch
                : (facts_.workload.n_ubatch > 0u ? facts_.workload.n_ubatch : 512u);
        std::uint64_t pre_hs_usable = 0ULL;
        if (tbl.host_hs_usable) {
            const std::string hs_s = tbl.get_str("pass.cap.joint_solver.hs_budget", "");
            std::uint64_t exp_hs_b = 0ULL;
            std::string hs_err;
            if (tbl.is_explicit_value("pass.cap.joint_solver.hs_budget") &&
                parse_byte_size_strict(hs_s, exp_hs_b, hs_err)) {
                pre_hs_usable = exp_hs_b;
            } else {
                std::uint64_t avail_h = facts_.host.host_ram_avail_bytes;
                if (facts_.host.cgroup_v2_avail_known) {
                    avail_h = (avail_h > 0ULL)
                        ? std::min(avail_h, facts_.host.cgroup_v2_avail_bytes)
                        : facts_.host.cgroup_v2_avail_bytes;
                }
                const std::uint64_t min_res = std::min<std::uint64_t>(
                    facts_.host.desktop_reserve_active ? (4ULL << 30u) : (2ULL << 30u), avail_h / 4ULL);
                const std::uint64_t frac_res = avail_h / 7ULL;
                const std::uint64_t total_res = sat_add_u64(std::max(min_res, frac_res), (128ULL + 512ULL) * kMiB);
                const std::uint64_t raw_usable = sat_sub_u64(avail_h, total_res);
                pre_hs_usable = (raw_usable / (16ULL * kMiB)) * (16ULL * kMiB);
            }
        }
        const MoeResidentPagedSummary moe_sum = plan_moe_resident_paged_for_slices(
            facts_, effective_request_, cand.per_device_slices, slice_exp_budgets,
            pre_hs_usable, plan_ub, nullptr);
        if (moe_sum.evaluated) {
            cand.planned_memory_regime = moe_sum.planned_memory_regime;
            cand.planned_paged_floor_pct = moe_sum.planned_paged_floor_pct;
            cand.planned_paged_floor_explicit = moe_sum.planned_paged_floor_explicit;
            cand.planned_resident_layers = moe_sum.planned_resident_layers;
            cand.planned_paged_residency_ratio = moe_sum.planned_paged_residency_ratio;
            if (paged_active) {
                cand.paged_layers = moe_sum.planned_paged_layers;
            }
        }
    }

    // Read-only AoS sidecar auto-pack plan evaluation (never creates dirs, locks, or files).
    {
        CandidatePlan::AosAutoPackPlan ap{};
        auto lookup_str_field = [&](const char * qk, const std::string & def_val) -> std::string {
            if (const auto it = effective_request_.field_intents.find(qk);
                it != effective_request_.field_intents.end() &&
                it->second.intent_state != ValueIntentState::Unset) {
                return it->second.resolved_literal;
            }
            return def_val;
        };
        std::string raw_mode = lookup_str_field("pass.io.storage_engine.aos_cache", "auto");
        std::string mode_lc;
        mode_lc.reserve(raw_mode.size());
        for (unsigned char c : raw_mode) {
            if (!std::isspace(c)) {
                mode_lc.push_back(static_cast<char>(std::tolower(c)));
            }
        }
        if (mode_lc.empty() || mode_lc == "auto") {
            ap.mode = "auto";
        } else if (mode_lc == "auto_pack" || mode_lc == "auto-pack") {
            ap.mode = "auto_pack";
        } else if (mode_lc == "off" || mode_lc == "0" || mode_lc == "none" || mode_lc == "false") {
            ap.mode = "off";
        } else {
            ap.mode = "explicit";
        }

        const std::string raw_scope = lookup_str_field("pass.io.storage_engine.aos_pack_scope", "all_moe");
        ap.scope = (equals_ci_local(raw_scope, "paged_only") || equals_ci_local(raw_scope, "paged-only"))
            ? "paged_only"
            : "all_moe";

        const std::string raw_dir = lookup_str_field("pass.io.storage_engine.aos_cache_dir", "");
        ap.min_free_bytes = 2ULL * kGiB;
        {
            const std::string raw_mf = lookup_str_field("pass.io.storage_engine.aos_pack_min_free_bytes", "");
            if (!raw_mf.empty()) {
                std::uint64_t parsed_mf = 0ULL;
                std::string perr;
                if (parse_byte_size_strict(raw_mf, parsed_mf, perr)) {
                    ap.min_free_bytes = parsed_mf;
                }
            }
        }

        const std::uint64_t est_bytes = (facts_.model.aos_est_all_moe_bytes > 0ULL)
            ? facts_.model.aos_est_all_moe_bytes
            : (facts_.model.is_moe && !facts_.model.has_scaled_quant_experts
                   ? facts_.model.total_expert_bytes
                   : 0ULL);
        ap.estimated_bytes = est_bytes;

        const bool regime_is_disk_paged =
            (cand.planned_memory_regime == "q3_typec_disk" ||
             cand.planned_memory_regime == "q4a_uma_mid" ||
             cand.planned_memory_regime == "q4b_uma_low");
        const std::string resolved_dir = resolve_default_aos_cache_dir(raw_dir);
        if (!resolved_dir.empty() && !facts_.model_path.empty() && !facts_.model.aos_model_fingerprint_hex16.empty()) {
            ap.target_path = build_aos_cache_target_path(
                resolved_dir, facts_.model_path, facts_.model.aos_model_fingerprint_hex16,
                ap.scope == "paged_only" ? "paged_only" : "");
        }

        if (ap.mode == "off") {
            ap.eligible = false;
            ap.action = "skip_disabled";
            ap.reason = "aos_cache_disabled";
        } else if (facts_.model.aos_sidecar_valid) {
            ap.eligible = false;
            ap.action = "reuse_existing";
            if (!facts_.model.aos_active_sidecar_path.empty()) {
                ap.target_path = facts_.model.aos_active_sidecar_path;
            }
            ap.reason = facts_.model.aos_active_sidecar_origin.empty()
                ? "existing_sidecar_valid"
                : facts_.model.aos_active_sidecar_origin;
        } else if (ap.mode != "auto_pack") {
            ap.eligible = false;
            ap.action = "skip_disabled";
            ap.reason = (ap.mode == "auto") ? "auto_mode_readonly_no_sidecar" : "explicit_sidecar_path";
        } else if (!facts_.model.is_moe || (facts_.model.aos_est_all_moe_bytes == 0ULL && facts_.model.has_scaled_quant_experts) ||
                   est_bytes == 0ULL) {
            ap.eligible = false;
            ap.action = "skip_no_packable";
            ap.reason = "no_packable_unscaled_moe_experts";
        } else if (!regime_is_disk_paged || cand.paged_layers == 0u) {
            ap.eligible = false;
            ap.action = "skip_regime";
            ap.reason = "regime_not_disk_paged_or_zero_paged_layers";
        } else if (!ap.target_path.empty() && ::access(ap.target_path.c_str(), R_OK) == 0) {
            ap.eligible = false;
            ap.action = "reuse_existing";
            ap.reason = "existing_cache_dir_file_present";
        } else if (resolved_dir.empty()) {
            ap.eligible = false;
            ap.action = "fallback_space_or_perm";
            ap.reason = "cache_dir_unresolved";
        } else {
            std::uint64_t avail_b = 0ULL;
            std::string serr;
            ap.space_checked = probe_aos_cache_dir_space(resolved_dir, avail_b, serr);
            ap.available_bytes = avail_b;
            std::uint64_t req_b = 0ULL;
            const bool sum_ok = checked_add_u64(ap.estimated_bytes, ap.min_free_bytes, req_b);
            if (!ap.space_checked) {
                ap.eligible = false;
                ap.action = "fallback_space_or_perm";
                ap.reason = "space_probe_failed:" + serr;
            } else if (!sum_ok || avail_b < req_b) {
                ap.eligible = false;
                ap.action = "fallback_space_or_perm";
                ap.reason = "insufficient_disk_space";
            } else {
                ap.eligible = true;
                ap.action = "pack_on_load";
                ap.reason = "disk_paged_regime_missing_sidecar";
            }
        }
        cand.aos_autopack_plan = std::move(ap);
    }

    // Sorted field provenance snapshot for this candidate.
    cand.field_provenance.reserve(tbl.fields.size());
    for (const auto & kv : tbl.fields) {
        cand.field_provenance.push_back(kv.second);
    }

    const bool has_smaller_streaming_cs = choice.use_streaming_qsa &&
        !qsa_cs_tokens_explicit && !qsa_cs_ratio_explicit &&
        std::any_of(fallback_queue_.begin() + static_cast<std::ptrdiff_t>(next_fallback_idx_ + 1u),
                    fallback_queue_.end(),
                    [&](const PlanCandidateChoice & c) {
                        return !c.eliminated && c.use_streaming_qsa &&
                               c.cs_tokens > 0u && c.cs_tokens < choice.cs_tokens;
                    });

    if (joint_infeasible) {
        const bool can_preload_yield_joint =
            !is_manual_mode &&
            ((cand.spec_draft_switch_allowed &&
              choice.source_kind != DraftSourceKind::None &&
              (choice.draft_vram_bytes > 0ULL || choice.draft_compute_slack_bytes > 0ULL)) ||
             (choice.use_streaming_qsa && !qsa_explicit) ||
             has_smaller_streaming_cs) &&
            has_uneliminated_after(next_fallback_idx_);
        if (can_preload_yield_joint) {
            fallback_queue_[next_fallback_idx_].eliminated = true;
            fallback_queue_[next_fallback_idx_].elimination_reason = "pre_load_prune:joint_capacity_infeasible";
            if (choice.source_kind == DraftSourceKind::BuiltinMtp) {
                for (std::size_t k = next_fallback_idx_ + 1u; k < fallback_queue_.size(); ++k) {
                    if (fallback_queue_[k].kv_path == choice.kv_path &&
                        fallback_queue_[k].cs_tokens == choice.cs_tokens &&
                        fallback_queue_[k].source_kind == DraftSourceKind::BuiltinMtp) {
                        fallback_queue_[k].eliminated = true;
                        fallback_queue_[k].elimination_reason = "pre_load_prune:builtin_mtp_capacity";
                    }
                }
            }
            visited_fallback_ids_.push_back(choice.fallback_id);
            precheck_pruned_reasons_.push_back(
                "joint_infeasible:" + choice.kv_path + ":" + choice.spec_strategy);
            retry_history_.push_back(
                "pre_load_prune kv=" + choice.kv_path + " spec=" + choice.spec_kind +
                " failure=capacity_insufficient:joint_capacity_infeasible");
            ++next_fallback_idx_;
            continue;
        }
        push_hard(out_diags, "hard_conflict", "joint_capacity_infeasible",
                  "cap.joint_solver", "feasible=false",
                  joint_infeasible_err.empty()
                      ? "joint capacity solver determined current configuration cannot fit in VRAM/RAM"
                      : joint_infeasible_err,
                  "reduce context length, enable KV disk spill, or relax memory constraints");
        state_ = SessionState::Aborted;
        aborted_ = true;
        return false;
    }

        // Post-joint re-normalization: if cap.joint_solver yielded speculation (e.g. cold/sparse KV),
        // release draft compute slack from workspace upper bound and keep strategy/MTP/rollback fields consistent.
        if (cand.chosen_draft_source == DraftSourceKind::None && choice.source_kind != DraftSourceKind::None) {
            cand.graph_workspace_upper_bytes = facts_.compute_workspace_bytes;
            cand.planned_spec_strategy = "none";
            cand.chosen_draft_device_idx = -1;
            cand.chosen_draft_identity_key = make_canonical_draft_identity_key(
                DraftSourceKind::None, "none", "", "", -1);
            cand.estimated_builtin_mtp_vram_bytes = 0ULL;
            cand.planned_recurrent_max_draft = 0u;
            cand.planned_recurrent_requires_replay = false;
        }
        cand.load_rule_audit = load_rule_audit_;

    // Stamp canonical KV execution path, engine-aligned Streaming QSA parameters, full 10-dimension
    // execution-difference attributes, structured selection audit fields, and enriched candidate_id.
    {
        const bool eff_qsa_active = is_pass_active(cand, PassId::KvStreamingQsa);
        const bool eff_tiered_active = is_pass_active(cand, PassId::KvTieredM3);
        const bool eff_b1_active =
            (!eff_qsa_active && !eff_tiered_active) &&
            (kv_mode == "b1_hybrid" ||
             std::any_of(cand.per_device_slices.begin(), cand.per_device_slices.end(),
                         [](const PerDevicePlanSlice & s) { return s.kv_tier_code == 5u; }));
        cand.planned_streaming_fits_in_cs_bypass = qsa_fits_in_cs_bypass;
        cand.planned_streaming_cs_tokens_explicit = qsa_cs_tokens_explicit;
        cand.planned_streaming_cs_ratio_explicit = qsa_cs_ratio_explicit;
        cand.planned_streaming_host_backing_bytes = eff_qsa_active ? streaming_host_backing_bytes : 0ULL;
        auto parse_cold_dtype_local = [](const std::string & s) noexcept -> KvB3ColdDtype {
            if (s == "q3_ppr") return KvB3ColdDtype::q3_ppr;
            if (s == "q2_ppr") return KvB3ColdDtype::q2_ppr;
            if (s == "q3_k")   return KvB3ColdDtype::q3_k;
            if (s == "q4_0")   return KvB3ColdDtype::q4_0;
            return KvB3ColdDtype::off;
        };
        if (eff_qsa_active) {
            cand.planned_kv_path = "streaming_qsa";
            cand.planned_kv_streaming_enabled = true;
            cand.planned_streaming_cs_tokens = qsa_aligned_cs;
            cand.planned_streaming_cs_ratio = qsa_eff_cs_ratio;
            cand.planned_streaming_granularity = qsa_eff_gran;
            if (cand.planned_kv_offload_mode == KvOffloadMode::auto_select) {
                cand.planned_kv_offload_mode = KvOffloadMode::off;
            }
        } else if (eff_tiered_active) {
            cand.planned_kv_path = "tiered_m3";
            cand.planned_kv_streaming_enabled = false;
            cand.planned_streaming_cs_tokens = 0u;
            if (cand.planned_kv_offload_mode == KvOffloadMode::auto_select) {
                cand.planned_kv_offload_mode = (kv_mode == "b2_paged") ? KvOffloadMode::b2_paged : KvOffloadMode::off;
            }
            if (cand.planned_kv_b3_cold_dtype == KvB3ColdDtype::off) {
                cand.planned_kv_b3_cold_dtype = parse_cold_dtype_local(cold_dtype);
            }
            cand.planned_kv_b2_sparse = cand.planned_kv_b2_sparse || kv_sparse;
        } else if (eff_b1_active) {
            cand.planned_kv_path = "b1_hybrid";
            cand.planned_kv_streaming_enabled = false;
            cand.planned_streaming_cs_tokens = 0u;
            if (cand.planned_kv_offload_mode == KvOffloadMode::auto_select) {
                cand.planned_kv_offload_mode = KvOffloadMode::b1_hybrid;
            }
        } else {
            cand.planned_kv_path = "dense_l0";
            cand.planned_kv_streaming_enabled = false;
            cand.planned_streaming_cs_tokens = 0u;
            if (cand.planned_kv_offload_mode == KvOffloadMode::auto_select) {
                cand.planned_kv_offload_mode = (kv_mode == "off") ? KvOffloadMode::off : KvOffloadMode::tier_a;
            }
        }
        cand.planned_n_seq_eff = std::max<std::uint32_t>(1u, facts_.workload.n_parallel);
        cand.planned_flash_attn_active = compute_planned_runtime_flash_attn(tbl, facts_, cand);
        cand.baseline_sample_epoch = baseline_sample_epoch_;

        // Multi-dimensional execution-difference attributes (refined by post-joint regime & capability preference).
        cand.planned_paging_mode = (cand.paged_layers > 0u) ? "paged_moe" : "resident";
        cand.planned_kv_yield_reason = choice.kv_yield_reason;
        cand.planned_spec_cliff_reason = choice.spec_cliff_reason;
        {
            const std::uint32_t phys_moe_c =
                (facts_.model.n_physical_moe_layers > 0u)
                    ? facts_.model.n_physical_moe_layers
                    : ((facts_.model.n_layer_physical > 0u) ? facts_.model.n_layer_physical : facts_.model.n_layer_logical);
            const std::uint64_t avg_exp_c =
                (phys_moe_c > 0u && facts_.model.n_expert > 0u && facts_.model.total_expert_bytes > 0ULL)
                    ? (facts_.model.total_expert_bytes / (static_cast<std::uint64_t>(phys_moe_c) * facts_.model.n_expert))
                    : 0ULL;
            MemoryRegime cand_regime = MemoryRegime::Q1FullRes;
            if (cand.planned_memory_regime == "q2_typec_upload") cand_regime = MemoryRegime::Q2TypeCUpload;
            else if (cand.planned_memory_regime == "q3_typec_disk") cand_regime = MemoryRegime::Q3TypeCDisk;
            else if (cand.planned_memory_regime == "q4a_uma_mid") cand_regime = MemoryRegime::Q4aUmaMid;
            else if (cand.planned_memory_regime == "q4b_uma_low") cand_regime = MemoryRegime::Q4bUmaLow;
            else if (paged_active && cand.paged_layers > 0u) {
                cand_regime = (cand.derived_env_class == PolicyEnvClass::TypeC)
                    ? MemoryRegime::Q2TypeCUpload
                    : ((tbl.vram_coverage_ratio < 0.20) ? MemoryRegime::Q4bUmaLow : MemoryRegime::Q4aUmaMid);
            }
            const bool cand_paged_moe = paged_active && (cand.paged_layers > 0u);
            {
                const bool explicit_pfprot =
                    tbl.is_explicit_value("pass.moe.vram_policy.prefill_protect_decode_hot");
                const bool explicit_pfprot_val =
                    tbl.get_bool("pass.moe.vram_policy.prefill_protect_decode_hot", false);
                const bool policy_is_freq =
                    (cand.planned_vram_policy == "freq" || cand.planned_vram_policy == "2q");
                const bool effective_pfprot = resolve_auto_prefill_protect_decode_hot(
                    cand_regime,
                    cand_paged_moe ? static_cast<std::size_t>(cand.paged_layers) : 0u,
                    policy_is_freq,
                    explicit_pfprot || is_manual_mode,
                    explicit_pfprot_val);
                cand.planned_prefill_protect_decode_hot = effective_pfprot;
                if (explicit_pfprot) {
                    cand.planned_prefill_protect_origin = "explicit_user";
                } else if (effective_pfprot) {
                    cand.planned_prefill_protect_origin = "auto_disk_paged_regime";
                } else {
                    cand.planned_prefill_protect_origin = "default_off";
                }
            }
            const bool cand_traits_ok = !facts_.model.has_expert_bias && !facts_.model.has_mmid_down_bf16;
            const bool cand_discrete_paged =
                cand_paged_moe &&
                (cand.derived_env_class == PolicyEnvClass::TypeC ||
                 (cand.derived_env_class == PolicyEnvClass::TypeA &&
                  facts_.topology.physical_topology == PhysicalTopology::DiscreteGpu));
            const AsyncTransferCapabilitySplit cand_asplit = evaluate_async_transfer_capability_split(
                facts_.topology.backend, facts_.topology.ext_caps,
                cand_discrete_paged, cand_traits_ok);
            cand.async_capability_split = cand_asplit;

            MoeAsyncColdPreferenceInput cpref_in{};
            cpref_in.regime = cand_regime;
            cpref_in.async_capability_split = cand_asplit;
            cpref_in.is_paged_moe = cand_paged_moe;
            cpref_in.host_hs_usable = tbl.host_hs_usable;
            cpref_in.strict_exact = effective_request_.strict_exact;
            cpref_in.is_manual_mode = is_manual_mode;
            cpref_in.cold_traits_ok = cold_traits_ok;
            cpref_in.cold_types_ok = cold_types_ok;
            cpref_in.vram_coverage_ratio = tbl.vram_coverage_ratio;
            cpref_in.n_parallel = std::max<std::uint32_t>(1u, facts_.workload.n_parallel);
            cpref_in.avg_expert_bytes = avg_exp_c;
            cpref_in.req_cold_cpu_mode = (choice.cold_cpu_mode == "off" && !cold_user_on) ? std::string("off") : cold_mode;
            cpref_in.cold_cpu_explicit = cold_user_on || cold_user_off;
            if (cold_user_on && !tbl.is_explicit_value("pass.moe.cold_cpu.mode")) {
                cpref_in.req_cold_cpu_mode = "on";
            }
            cpref_in.cold_cpu_disabled = contains_pass(req_dis, PassId::MoeColdCpu);
            cpref_in.req_async_overlap_mode = overlap_mode;
            cpref_in.async_overlap_explicit = tbl.is_explicit_value("pass.moe.async_pipeline.overlap");
            const std::string req_h2d_c = tbl.get_str("pass.moe.async_pipeline.h2d", "auto");
            const bool h2d_expl_c = tbl.is_explicit_value("pass.moe.async_pipeline.h2d");
            cpref_in.req_async_h2d_mode = (choice.async_h2d_mode == "off" && !h2d_expl_c) ? std::string("off") : req_h2d_c;
            cpref_in.async_h2d_explicit = h2d_expl_c;
            cpref_in.async_pipeline_disabled = async_dis;
            cpref_in.req_dual_branch_mode = tbl.get_str("pass.moe.async_pipeline.dual_branch", "auto");
            cpref_in.dual_branch_explicit = tbl.is_explicit_value("pass.moe.async_pipeline.dual_branch");

            const MoeAsyncColdPreferenceResult cpref = evaluate_moe_async_and_cold_preference(cpref_in);
            cand.planned_cold_cpu_mode = cold_active ? cpref.preferred_cold_cpu_mode : std::string("off");
            if (cold_active && cand.planned_cold_cpu_mode == "off" && !cold_user_on) {
                cand.active_passes.erase(
                    std::remove(cand.active_passes.begin(), cand.active_passes.end(), PassId::MoeColdCpu),
                    cand.active_passes.end());
                for (auto & pa : cand.pass_audit) {
                    if (pa.pass == PassId::MoeColdCpu) {
                        pa.active = false;
                        pa.reason = "pruned_regime_preference:" + cpref.reason;
                        break;
                    }
                }
            }
            cand.planned_async_h2d_mode = async_active ? cpref.preferred_async_h2d_mode : std::string("off");
            cand.planned_async_dual_branch_mode = async_active ? cpref.preferred_dual_branch_mode : std::string("off");
            if (async_active) {
                for (auto & pa : cand.pass_audit) {
                    if (pa.pass == PassId::MoeAsyncPipeline && !cpref.reason.empty()) {
                        pa.reason += "+" + cpref.reason;
                        break;
                    }
                }
            }
        }

        // Post-joint-solve cross-resource staging arbitration: Streaming QSA staging vs optional
        // MoE async H2D staging runs AFTER joint solve & attribute normalization so its locked
        // outcome flows directly into candidate_id, ResolvedRuntimeConfig, and pool reservations!
        {
            const auto arb = arbitrate_async_pipeline_and_streaming_qsa_staging(
                effective_request_, facts_, cand, cand.pool_budgets);
            if (arb.allowed && arb.yield_async_h2d) {
                cand.planned_async_h2d_mode = "off";
                cand.planned_async_dual_branch_mode = "off";
                cand.planned_staging_reserved_bytes = arb.streaming_staging_bytes;
                for (auto & pa : cand.pass_audit) {
                    if (pa.pass == PassId::MoeAsyncPipeline) {
                        pa.reason += "+h2d_yielded_to_streaming_qsa";
                    }
                }
                push_advisory(out_diags, "advisory_warn", arb.diagnostic_code,
                              "pass.moe.async_pipeline", "pass.kv.streaming_qsa",
                              arb.reason,
                              "moe.async_pipeline yielded optional H2D staging automatically");
            } else if (arb.allowed && is_pass_active(cand, PassId::KvStreamingQsa)) {
                cand.planned_staging_reserved_bytes =
                    sat_add_u64(arb.streaming_staging_bytes, arb.async_h2d_staging_bytes);
            }
        }
        const std::uint64_t overflow_exp_c =
            (facts_.model.total_expert_bytes > tbl.net_expert_vram_bytes)
                ? (facts_.model.total_expert_bytes - tbl.net_expert_vram_bytes)
                : 0ULL;
        cand.planned_hs_quota_bucket = compute_hs_quota_bucket(
            cand.expert_hs_budget_bytes, overflow_exp_c, cand.paged_layers > 0u);
        cand.planned_hs_warmer_mode = tbl.get_str("pass.moe.vram_policy.hs_warmer", "auto");
        cand.planned_device_placement_hash = choice.device_placement_hash;
        cand.planned_kv_weight_precision = choice.kv_weight_precision;

        // Unified structured selection audit fields
        cand.entry_pass_id = !resolved_entry_pass_id_.empty()
            ? resolved_entry_pass_id_
            : (!effective_request_.entry_pass.empty()
                   ? effective_request_.entry_pass
                   : (is_manual_mode ? std::string("entry.manual") : std::string("entry.auto")));
        cand.entry_selection_origin = resolved_entry_origin_;
        cand.entry_is_custom = resolved_entry_is_custom_;
        cand.locked_scope.clear();
        if (qsa_explicit) {
            cand.locked_scope.push_back("kv.streaming_qsa");
        } else if (contains_pass(req_dis, PassId::KvStreamingQsa) ||
                   (qsa_mode == "off" && tbl.is_explicit_value("pass.kv.streaming_qsa.mode"))) {
            cand.locked_scope.push_back("kv.streaming_qsa:off");
        }
        if (tbl.is_explicit_value("pass.cap.joint_solver.kv_offload_mode") && kv_mode != "auto") {
            cand.locked_scope.push_back("kv.offload:" + kv_mode);
        }
        if (!spec_pass_disabled_ && !canon_explicit_spec_now.empty() && !explicit_spec_none_now) {
            cand.locked_scope.push_back("spec.auto_select:" + canon_explicit_spec_now);
        } else if (!spec_pass_disabled_ && spec_strategy_locked) {
            cand.locked_scope.push_back("spec.auto_select:" + spec_strategy_req);
        } else if (spec_pass_disabled_ ||
                   (spec_mode == "off" && tbl.is_explicit_value("pass.spec.auto_select.mode"))) {
            cand.locked_scope.push_back("spec.auto_select:off");
        } else if (spec_mode == "on" && tbl.is_explicit_value("pass.spec.auto_select.mode")) {
            cand.locked_scope.push_back("spec.auto_select:on");
        }
        if (tbl.is_explicit_value("pass.moe.vram_policy.hs_warmer") &&
            cand.planned_hs_warmer_mode == "off") {
            cand.locked_scope.push_back("moe.vram_policy:hs_warmer=off");
        }
        std::sort(cand.locked_scope.begin(), cand.locked_scope.end());
        cand.locked_scope.erase(
            std::unique(cand.locked_scope.begin(), cand.locked_scope.end()),
            cand.locked_scope.end());

        cand.changed_items.clear();
        if (is_manual_mode || resolved_entry_is_custom_) {
            cand.selection_origin =
                (resolved_entry_is_custom_ || effective_request_.plan_base_intent == PlanBaseIntent::CustomEntryPass)
                    ? "manual_custom_entry"
                    : "manual_override";
            cand.fallback_occurred = false;
            cand.selection_reason = resolved_entry_is_custom_ ? ("custom_entry:" + cand.entry_pass_id) : "strict_manual_route";
        } else {
            const bool kv_changed = has_preferred_choice_ && (cand.planned_kv_path != preferred_kv_path_);
            const bool cs_changed = has_preferred_choice_ &&
                cand.planned_kv_streaming_enabled && preferred_kv_path_ == "streaming_qsa" &&
                (cand.planned_streaming_cs_tokens != preferred_cs_tokens_ ||
                 cand.planned_streaming_granularity != preferred_cs_granularity_);
            const bool spec_strat_changed = has_preferred_choice_ &&
                (cand.planned_spec_strategy != preferred_spec_strategy_);
            const bool draft_id_changed = has_preferred_choice_ &&
                !preferred_draft_identity_key_.empty() &&
                (cand.chosen_draft_identity_key != preferred_draft_identity_key_);
            const bool cold_changed = has_preferred_choice_ &&
                !preferred_cold_cpu_mode_.empty() && (cand.planned_cold_cpu_mode != preferred_cold_cpu_mode_);
            const bool ah2d_changed = has_preferred_choice_ &&
                !preferred_async_h2d_mode_.empty() && (cand.planned_async_h2d_mode != preferred_async_h2d_mode_);
            if (kv_changed) {
                cand.changed_items.push_back("kv_path:" + preferred_kv_path_ + "->" + cand.planned_kv_path);
            }
            if (cs_changed) {
                cand.changed_items.push_back(
                    "cs_layout:" + std::to_string(preferred_cs_tokens_) + ":" + preferred_cs_granularity_ +
                    "->" + std::to_string(cand.planned_streaming_cs_tokens) + ":" + cand.planned_streaming_granularity);
            }
            if (spec_strat_changed) {
                cand.changed_items.push_back(
                    "spec.auto_select:" + preferred_spec_strategy_ + "->" + cand.planned_spec_strategy);
            } else if (draft_id_changed) {
                cand.changed_items.push_back(
                    "spec.draft_identity:" + preferred_draft_identity_key_ + "->" + cand.chosen_draft_identity_key);
            }
            if (cold_changed) {
                cand.changed_items.push_back(
                    "moe.cold_cpu:" + preferred_cold_cpu_mode_ + "->" + cand.planned_cold_cpu_mode);
            }
            if (ah2d_changed) {
                cand.changed_items.push_back(
                    "moe.async_pipeline.h2d:" + preferred_async_h2d_mode_ + "->" + cand.planned_async_h2d_mode);
            }
            if (!choice.spec_demoted_by_cliff && !choice.spec_cliff_reason.empty()) {
                cand.changed_items.push_back("spec_draft_demoted_expert_residency_cliff");
            }
            cand.fallback_occurred =
                kv_changed || cs_changed || spec_strat_changed || draft_id_changed ||
                cold_changed || ah2d_changed || !retry_history_.empty();
            if (!cand.locked_scope.empty()) {
                cand.selection_origin = "manual_partial_lock";
                cand.selection_reason = cand.fallback_occurred
                    ? "manual_partial_lock_with_unlocked_fallback"
                    : "manual_partial_lock_preferred";
            } else if (cand.fallback_occurred) {
                cand.selection_origin = "auto_fallback";
                cand.selection_reason = !precheck_pruned_reasons_.empty()
                    ? "auto_fallback_after_precheck_prune"
                    : "auto_fallback_after_post_load_failure";
            } else {
                cand.selection_origin = "auto_preferred";
                cand.selection_reason = qsa_fits_in_cs_bypass
                    ? "auto_preferred_fits_in_cs_bypass"
                    : "auto_preferred_combo";
            }
        }

        // Populate planner-declared per-instance dispatch strategy expectations for Phase 5 verification.
        {
            DeclaredInstanceDispatch decl{};
            const bool has_paged_moe =
                facts_.topology.ppr_experts_enabled && facts_.model.is_moe && (cand.paged_layers > 0u);
            decl.moe_evict_policy = has_paged_moe
                ? canonical_moe_evict_ops_id(cand.planned_vram_policy)
                : std::string("none");

            if (!has_paged_moe || !cand.async_capability_split.async_h2d_eligible ||
                cand.planned_async_h2d_mode == "off") {
                decl.moe_transfer_mode = "sync_ordinary";
            } else if (cand.planned_async_dual_branch_mode == "off" ||
                       !cand.async_capability_split.dual_branch_eligible) {
                decl.moe_transfer_mode = "single_stream_async_h2d";
            } else if (cand.planned_async_dual_branch_mode == "on" ||
                       cand.planned_async_h2d_mode == "on") {
                decl.moe_transfer_mode = cand.async_capability_split.dynamic_empty_branch_skip_eligible
                    ? "dual_branch_sched_skip"
                    : "dual_branch_ordinary_add";
            } else {
                decl.moe_transfer_mode = "auto_async_h2d";
            }

            if (cand.planned_kv_path == "streaming_qsa") {
                decl.kv_stream_move_mode = "auto_streaming";
            } else {
                decl.kv_stream_move_mode = "disabled";
            }

            if (cand.planned_kv_path != "tiered_m3") {
                decl.kv_warm_gather_mode = "warm_none";
            } else if (!cand.joint_solver_invoked) {
                decl.kv_warm_gather_mode = "auto";
            } else if (cand.warm_pages == 0u) {
                decl.kv_warm_gather_mode = "warm_none";
            } else if (!cand.warm_lag1) {
                decl.kv_warm_gather_mode = "warm_host_s2a";
            } else if (cand.warm_dtype == KvB3WarmDtype::quant_ext) {
                decl.kv_warm_gather_mode = "warm_gpu_quant_ext_fused";
            } else if (cand.warm_dtype == KvB3WarmDtype::f16 || cand.warm_dtype == KvB3WarmDtype::q8_0) {
                decl.kv_warm_gather_mode = "warm_gpu_f16_q8_lag1";
            } else {
                decl.kv_warm_gather_mode = "auto";
            }

            // Resolve per-instance frozen backend kernel tuning flags (manual-only, G4).
            // Correctness fixes remain unconditional once compiled in and are never cleared here.
            const auto & ec = facts_.topology.ext_caps;
            const BackendKind be = facts_.topology.backend;
            const bool kt_disabled = contains_pass(effective_request_.explicit_disable_passes, PassId::BackendKernelTuning);
            const std::string hip_req = tbl.get_str("pass.backend.kernel_tuning.hip_rdna3_mmvq_mode", "auto");
            const std::string vk_ink_req = tbl.get_str("pass.backend.kernel_tuning.vk_inkling2_fusion", "auto");
            const std::string vk_mmid_req = tbl.get_str("pass.backend.kernel_tuning.vk_mmid_small_batch", "auto");

            std::uint32_t kt_flags = kKernelTuneDefaultZero;
            bool kt_enforced = false;

            const bool hip_ext_ready =
                (be == BackendKind::Hip) && ec.hip_rdna3_mmvq && (ec.hip_rdna3_mmvq_abi >= 2u);
            if (hip_ext_ready) {
                kt_enforced = true;
                if (kt_disabled || hip_req == "standard") {
                    cand.planned_hip_rdna3_mmvq_mode = "standard";
                } else {
                    cand.planned_hip_rdna3_mmvq_mode = "tuned";
                    kt_flags |= kKernelTuneHipRdna3MmvqMaxBatch | kKernelTuneHipRdna3MmvqRowsPerBlk;
                }
            } else {
                cand.planned_hip_rdna3_mmvq_mode =
                    (be == BackendKind::Hip) ? std::string("uncompiled") : std::string("not_applicable");
            }

            const bool vk_ink_ready =
                (be == BackendKind::Vulkan) && ec.vulkan_fused_ops && (ec.vulkan_fused_ops_abi >= 2u);
            if (vk_ink_ready) {
                kt_enforced = true;
                if (kt_disabled || vk_ink_req == "off") {
                    cand.planned_vk_inkling2_fusion = "off";
                } else if (vk_ink_req == "on") {
                    cand.planned_vk_inkling2_fusion = "on";
                    kt_flags |= kKernelTuneVkInkling2Fusion;
                } else if (is_vk_inkling2_fusion_disabled_by_env()) {
                    cand.planned_vk_inkling2_fusion = "off";
                } else {
                    cand.planned_vk_inkling2_fusion = "on";
                    kt_flags |= kKernelTuneVkInkling2Fusion;
                }
            } else {
                cand.planned_vk_inkling2_fusion =
                    (be == BackendKind::Vulkan) ? std::string("uncompiled") : std::string("not_applicable");
            }

            const bool vk_mmid_ready =
                (be == BackendKind::Vulkan) && ec.vulkan_mmid_small_batch && (ec.vulkan_mmid_small_batch_abi >= 2u);
            if (vk_mmid_ready) {
                kt_enforced = true;
                if (kt_disabled || vk_mmid_req == "off") {
                    cand.planned_vk_mmid_small_batch = "off";
                } else {
                    cand.planned_vk_mmid_small_batch = "on";
                    kt_flags |= kKernelTuneVkMmidSmallBatch;
                }
            } else {
                cand.planned_vk_mmid_small_batch =
                    (be == BackendKind::Vulkan) ? std::string("uncompiled") : std::string("not_applicable");
            }

            decl.kernel_tuning_flags = kt_flags;
            decl.kernel_tuning_flags_enforced = kt_enforced;
            cand.declared_instance_dispatch = std::move(decl);
        }

        cand.execution_dedup_key = make_attempt_free_execution_key(cand);
        cand.candidate_id = make_canonical_candidate_id(cand);
    }

    // Post-joint attempt-free deduplication: if cap.joint_solver collapsed this candidate into an
    // identical execution identity already attempted earlier in this session, skip it cleanly.
    if (std::find(visited_execution_dedup_keys_.begin(),
                  visited_execution_dedup_keys_.end(),
                  cand.execution_dedup_key) != visited_execution_dedup_keys_.end()) {
        fallback_queue_[next_fallback_idx_].eliminated = true;
        fallback_queue_[next_fallback_idx_].elimination_reason = "post_joint_duplicate_execution_key";
        ++next_fallback_idx_;
        continue;
    }

    // Run Phase 2 ConflictValidator BEFORE reserving or advancing session state (zero allocation on fail).
    std::vector<ConflictDiagnostic> cand_diags;
    if (!ConflictValidator::validate_candidate(effective_request_, facts_, cand, cand_diags)) {
        // Pre-load budget pruning for candidates with authorized fallbacks: if an auto/yielding
        // candidate fails ONLY because its draft/slack or unlocked Streaming/CS footprint pushed a
        // pool over ceiling and another authorized fallback exists, prune with 0 load side effects.
        bool only_pool_ceiling_err = true;
        bool has_hard = false;
        std::string first_pool_rule;
        for (const auto & d : cand_diags) {
            if (d.severity == ConflictDiagnostic::Severity::HardConflict) {
                has_hard = true;
                if (first_pool_rule.empty()) first_pool_rule = d.rule_id;
                if (d.rule_id != "guard_uma_pool_ceiling_exceeded" &&
                    d.rule_id != "guard_dgpu_pool_ceiling_exceeded" &&
                    d.rule_id != "guard_host_ram_ceiling_exceeded" &&
                    d.rule_id != "conflict_streaming_qsa_staging_exceeds_headroom") {
                    only_pool_ceiling_err = false;
                    break;
                }
            }
        }
        const bool can_yield_draft =
            cand.spec_draft_switch_allowed &&
            choice.source_kind != DraftSourceKind::None &&
            (choice.draft_vram_bytes > 0ULL || choice.draft_compute_slack_bytes > 0ULL);
        const bool can_yield_streaming =
            choice.use_streaming_qsa && !qsa_explicit;
        const bool can_preload_yield =
            !is_manual_mode &&
            has_hard && only_pool_ceiling_err &&
            (can_yield_draft || can_yield_streaming || has_smaller_streaming_cs) &&
            has_uneliminated_after(next_fallback_idx_);
        if (can_preload_yield) {
            fallback_queue_[next_fallback_idx_].eliminated = true;
            fallback_queue_[next_fallback_idx_].elimination_reason = "pre_load_prune:" + first_pool_rule;
            if (can_yield_draft && choice.source_kind == DraftSourceKind::BuiltinMtp) {
                for (std::size_t k = next_fallback_idx_ + 1u; k < fallback_queue_.size(); ++k) {
                    if (fallback_queue_[k].kv_path == choice.kv_path &&
                        fallback_queue_[k].cs_tokens == choice.cs_tokens &&
                        fallback_queue_[k].source_kind == DraftSourceKind::BuiltinMtp) {
                        fallback_queue_[k].eliminated = true;
                        fallback_queue_[k].elimination_reason = "pre_load_prune:builtin_mtp_capacity";
                    }
                }
            }
            visited_fallback_ids_.push_back(choice.fallback_id);
            precheck_pruned_reasons_.push_back(
                first_pool_rule + ":" + choice.kv_path + ":" + choice.spec_strategy);
            retry_history_.push_back(
                "pre_load_prune kv=" + choice.kv_path + " spec=" + choice.spec_kind +
                " failure=capacity_insufficient:" + first_pool_rule);
            ++next_fallback_idx_;
            continue;
        }
        out_diags.insert(out_diags.end(), cand_diags.begin(), cand_diags.end());
        state_ = SessionState::Aborted;
        aborted_ = true;
        return false;
    }

    // Phase 2b: Atomically reserve per-pool candidate budget in shared PoolReservationLedger
    // BEFORE releasing candidate to caller so concurrent sessions sharing the same baseline cannot oversell!
    std::vector<std::uint64_t> acquired_res_ids;
    if (reservation_ledger_ != nullptr) {
        const auto res_pools = aggregate_physical_pools(sorted_devs);
        const auto existing_sum = account_alloc_views_by_pool(facts_.alloc_views);
        std::map<std::uint32_t, std::uint64_t> existing_new_by_pool;
        for (const auto & pb : existing_sum.per_pool) {
            existing_new_by_pool[pb.mem_pool_id] = pb.incremental_new_bytes;
        }
        const auto billed_weights =
            account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::Weights);
        const auto billed_kv =
            account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::KvCache);
        const auto billed_state =
            account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::NonFullState);
        const auto billed_draft =
            account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::Draft);
        const auto billed_ws =
            account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::Workspace);
        const auto billed_host =
            account_bucket_incremental_views_by_pool(facts_.alloc_views, SubquotaBucket::HostQuota);

        std::map<std::uint32_t, std::uint64_t> sw_by_pool;
        std::map<std::uint32_t, std::uint64_t> skv_by_pool;
        std::map<std::uint32_t, std::uint64_t> sst_by_pool;
        std::map<std::uint32_t, std::uint64_t> sdr_by_pool;
        for (const auto & s : cand.per_device_slices) {
            const std::uint64_t ew = facts_.model_weights_already_in_baseline ? 0ULL : s.weight_cs_bytes;
            sw_by_pool[s.mem_pool_id] = sat_add_u64(sw_by_pool[s.mem_pool_id], ew);
            skv_by_pool[s.mem_pool_id] = sat_add_u64(skv_by_pool[s.mem_pool_id], s.kv_gpu_bytes);
            sst_by_pool[s.mem_pool_id] = sat_add_u64(sst_by_pool[s.mem_pool_id], s.fixed_non_full_state_bytes);
            sdr_by_pool[s.mem_pool_id] = sat_add_u64(sdr_by_pool[s.mem_pool_id], s.draft_vram_bytes);
        }
        const std::optional<std::uint32_t> primary_pid =
            find_device_mem_pool_id(facts_, facts_.topology.primary_device_idx);
        const std::uint32_t host_pid = effective_host_pool_id(facts_);

        bool res_ok = true;
        std::uint32_t failed_pid = 0u;
        std::uint64_t failed_req = 0ULL;
        std::uint64_t failed_cap = 0ULL;
        for (const auto & [pid, pool] : res_pools) {
            const std::uint64_t base_v = existing_new_by_pool.count(pid) ? existing_new_by_pool[pid] : 0ULL;
            const std::uint64_t rw = sat_sub_u64(sw_by_pool[pid], billed_weights.count(pid) ? billed_weights.at(pid) : 0ULL);
            const std::uint64_t rkv = sat_sub_u64(skv_by_pool[pid], billed_kv.count(pid) ? billed_kv.at(pid) : 0ULL);
            const std::uint64_t rst = sat_sub_u64(sst_by_pool[pid], billed_state.count(pid) ? billed_state.at(pid) : 0ULL);
            const std::uint64_t rdr = sat_sub_u64(sdr_by_pool[pid], billed_draft.count(pid) ? billed_draft.at(pid) : 0ULL);
            const std::uint64_t rws =
                (primary_pid.has_value() && *primary_pid == pid && cand.graph_workspace_upper_bytes > 0ULL)
                    ? sat_sub_u64(cand.graph_workspace_upper_bytes, billed_ws.count(pid) ? billed_ws.at(pid) : 0ULL)
                    : 0ULL;
            const std::uint64_t rstg =
                (primary_pid.has_value() && *primary_pid == pid) ? cand.planned_staging_reserved_bytes : 0ULL;
            const std::uint64_t eff_host_quota = compute_effective_host_quota_bytes(cand, facts_.host);
            const std::uint64_t rhost =
                (pool.is_unified_memory && pid == host_pid && eff_host_quota > 0ULL)
                    ? sat_sub_u64(eff_host_quota, billed_host.count(pid) ? billed_host.at(pid) : 0ULL)
                    : 0ULL;
            const std::uint64_t planned_res_bytes =
                sat_add_u64(sat_add_u64(sat_add_u64(rw, rkv), sat_add_u64(rst, rdr)),
                            sat_add_u64(sat_add_u64(rws, rstg), rhost));
            if (planned_res_bytes == 0ULL) {
                continue;
            }
            const PoolBudgetResult * pb = slice_budget_lu.find_pool(pid);
            const bool ck = (pb != nullptr) && pb->capacity_known;
            const std::uint64_t pool_cap = (pb != nullptr) ? pb->pool_cap_d_bytes : 0ULL;
            if (dry_run_mode_) {
                if (!ck || !reservation_ledger_->can_reserve_readonly(
                        pid, planned_res_bytes, pool_cap, base_v, baseline_sample_epoch_)) {
                    res_ok = false;
                    failed_pid = pid;
                    failed_req = sat_add_u64(planned_res_bytes, base_v);
                    failed_cap = pool_cap;
                    break;
                }
                continue;
            }
            const std::uint64_t rid = ck
                ? reservation_ledger_->reserve(
                      pid, planned_res_bytes, pool_cap, session_id_,
                      "plan_session_attempt_" + std::to_string(cand.attempt_id),
                      base_v, baseline_sample_epoch_, cand.attempt_id)
                : 0ULL;
            if (rid == 0ULL) {
                res_ok = false;
                failed_pid = pid;
                failed_req = sat_add_u64(planned_res_bytes, base_v);
                failed_cap = pool_cap;
                break;
            }
            acquired_res_ids.push_back(rid);
        }

        // Also reserve non-UMA / CPU-only host-RAM pool budget so concurrent CPU-only or
        // host-backing sessions sharing the same baseline cannot oversell host RAM.
        // Never skip reservation when host availability is KNOWN 0!
        const std::uint64_t host_usable = compute_host_usable_budget_bytes(facts_.host);
        const bool host_is_uma_pool =
            (res_pools.count(host_pid) > 0u && res_pools.at(host_pid).is_unified_memory);
        if (res_ok && !host_is_uma_pool && (host_usable > 0ULL || host_avail_is_known(facts_.host))) {
            std::uint64_t host_base_v = 0ULL;
            std::uint64_t hb_w = 0ULL, hb_kv = 0ULL, hb_st = 0ULL, hb_ws = 0ULL, hb_q = 0ULL;
            for (const auto & [pid, bytes] : existing_new_by_pool) {
                if (res_pools.count(pid) > 0u) continue;
                host_base_v = sat_add_u64(host_base_v, bytes);
                if (const auto it = billed_weights.find(pid); it != billed_weights.end()) hb_w = sat_add_u64(hb_w, it->second);
                if (const auto it = billed_kv.find(pid); it != billed_kv.end()) hb_kv = sat_add_u64(hb_kv, it->second);
                if (const auto it = billed_state.find(pid); it != billed_state.end()) hb_st = sat_add_u64(hb_st, it->second);
                if (const auto it = billed_ws.find(pid); it != billed_ws.end()) hb_ws = sat_add_u64(hb_ws, it->second);
                if (const auto it = billed_host.find(pid); it != billed_host.end()) hb_q = sat_add_u64(hb_q, it->second);
            }
            const bool cpu_only_res =
                sorted_devs.empty() || facts_.topology.backend == BackendKind::Cpu;
            const bool paged_moe_disk_res =
                is_pass_active(cand, PassId::MoePagedPool) && cand.paged_layers > 0u;
            const bool weights_on_host_res = cpu_only_res || (eff_ngl == 0);
            const std::uint64_t phw =
                (weights_on_host_res && !facts_.model_weights_already_in_baseline)
                    ? (paged_moe_disk_res
                           ? facts_.model.total_non_expert_bytes
                           : sat_add_u64(facts_.model.total_non_expert_bytes, facts_.model.total_expert_bytes))
                    : 0ULL;
            const bool kv_on_host_res = cpu_only_res || !facts_.workload.kv_offload_gpu;
            const std::uint64_t phkv = kv_on_host_res ? facts_.estimated_kv_bytes : 0ULL;
            const std::uint64_t phst =
                kv_on_host_res ? compute_total_fixed_non_full_state_bytes(facts_.model) : 0ULL;
            const std::uint64_t phws = cpu_only_res ? cand.graph_workspace_upper_bytes : 0ULL;
            const std::uint64_t phq = compute_effective_host_quota_bytes(cand, facts_.host);
            const std::uint64_t host_res_bytes = sat_add_u64(
                sat_add_u64(sat_sub_u64(phw, hb_w), sat_sub_u64(phkv, hb_kv)),
                sat_add_u64(sat_add_u64(sat_sub_u64(phst, hb_st), sat_sub_u64(phws, hb_ws)),
                            sat_sub_u64(phq, hb_q)));
            if (host_res_bytes > 0ULL) {
                const std::uint64_t eff_host_res_cap =
                    compute_effective_cpu_only_host_cap_bytes(effective_request_, facts_, slice_budget_lu, host_pid, host_usable);
                if (dry_run_mode_) {
                    if (!reservation_ledger_->can_reserve_readonly(
                            host_pid, host_res_bytes, eff_host_res_cap, host_base_v, baseline_sample_epoch_)) {
                        res_ok = false;
                        failed_pid = host_pid;
                        failed_req = sat_add_u64(host_res_bytes, host_base_v);
                        failed_cap = eff_host_res_cap;
                    }
                } else {
                    const std::uint64_t rid = reservation_ledger_->reserve(
                        host_pid, host_res_bytes, eff_host_res_cap, session_id_,
                        "plan_session_host_attempt_" + std::to_string(cand.attempt_id),
                        host_base_v, baseline_sample_epoch_, cand.attempt_id);
                    if (rid == 0ULL) {
                        res_ok = false;
                        failed_pid = host_pid;
                        failed_req = sat_add_u64(host_res_bytes, host_base_v);
                        failed_cap = eff_host_res_cap;
                    } else {
                        acquired_res_ids.push_back(rid);
                    }
                }
            }
        }
        if (!res_ok) {
            reservation_ledger_->release_attempt(session_id_, cand.attempt_id);
            acquired_res_ids.clear();
            const bool can_preload_yield_res =
                !is_manual_mode &&
                ((cand.spec_draft_switch_allowed &&
                  choice.source_kind != DraftSourceKind::None &&
                  (choice.draft_vram_bytes > 0ULL || choice.draft_compute_slack_bytes > 0ULL)) ||
                 (choice.use_streaming_qsa && !qsa_explicit) ||
                 has_smaller_streaming_cs) &&
                has_uneliminated_after(next_fallback_idx_);
            if (can_preload_yield_res) {
                fallback_queue_[next_fallback_idx_].eliminated = true;
                fallback_queue_[next_fallback_idx_].elimination_reason = "pre_load_prune:pool_reservation_exceeded";
                if (choice.source_kind == DraftSourceKind::BuiltinMtp) {
                    for (std::size_t k = next_fallback_idx_ + 1u; k < fallback_queue_.size(); ++k) {
                        if (fallback_queue_[k].kv_path == choice.kv_path &&
                            fallback_queue_[k].cs_tokens == choice.cs_tokens &&
                            fallback_queue_[k].source_kind == DraftSourceKind::BuiltinMtp) {
                            fallback_queue_[k].eliminated = true;
                            fallback_queue_[k].elimination_reason = "pre_load_prune:builtin_mtp_reservation";
                        }
                    }
                }
                visited_fallback_ids_.push_back(choice.fallback_id);
                precheck_pruned_reasons_.push_back(
                    "pool_reservation_exceeded:" + choice.kv_path + ":" + choice.spec_strategy);
                retry_history_.push_back(
                    "pre_load_prune kv=" + choice.kv_path + " spec=" + choice.spec_kind +
                    " failure=capacity_insufficient:pool_reservation_exceeded");
                ++next_fallback_idx_;
                continue;
            }
            push_hard(out_diags, "hard_conflict", "pool_reservation_exceeded",
                      "mem_pool_id=" + std::to_string(failed_pid) +
                      " requested_bytes=" + std::to_string(failed_req),
                      "pool_cap_bytes=" + std::to_string(failed_cap),
                      "shared PoolReservationLedger rejected candidate reservation due to concurrent or realized allocations on the same baseline",
                      "wait for concurrent load to complete, resample device memory, or reduce context/draft footprint");
            state_ = SessionState::Aborted;
            aborted_ = true;
            return false;
        }
    }
    cand.reservation_ids = acquired_res_ids;
    active_reservation_ids_ = std::move(acquired_res_ids);

    out_diags.insert(out_diags.end(), cand_diags.begin(), cand_diags.end());
    active_choice_idx_ = next_fallback_idx_;
    ++next_fallback_idx_;
    ++next_attempt_id_;
    visited_fallback_ids_.push_back(choice.fallback_id);
    visited_execution_dedup_keys_.push_back(cand.execution_dedup_key);
    current_candidate_ = cand;
    has_active_candidate_ = true;
    state_ = SessionState::AwaitingLedger;
    out_candidate = std::move(cand);
    return true;
    } // end while

    push_hard(out_diags, "hard_conflict", "fallback_candidates_exhausted",
              "PlanSession", "visited=" + std::to_string(visited_fallback_ids_.size()),
              "all authorized fallback candidates failed or were exhausted",
              "relax constraints or reduce context / draft footprint");
    state_ = SessionState::Aborted;
    aborted_ = true;
    return false;
}

bool PlanSession::verify_post_load_readonly(
    const PostLoadLedger & ledger,
    std::vector<ConflictDiagnostic> & out_diags) const {
    if (dry_run_mode_) {
        push_hard(out_diags, "hard_conflict", "dry_run_cannot_publish",
                  "PlanSession::verify_post_load_readonly", "dry_run_mode=true",
                  "dry-run PlanSession only reports pending_post_load_verification and cannot verify or publish",
                  "construct a non-dry-run PlanSession for live execution");
        return false;
    }
    const std::string receipt_key =
        std::to_string(ledger.session_id) + ":" + std::to_string(ledger.attempt_id) + ":" + ledger.candidate_id;
    if (consumed_receipt_keys_.count(receipt_key) > 0u) {
        push_hard(out_diags, "hard_conflict", "post_load_duplicate_receipt",
                  "receipt=" + receipt_key, "unique_unconsumed_receipt",
                  "duplicate post-load receipt was already consumed by this PlanSession",
                  "submit each attempt receipt at most once");
        if (state_ != SessionState::AwaitingLedger || published_ || aborted_ || !has_active_candidate_) {
            push_hard(out_diags, "hard_conflict", "invalid_plan_session_state",
                      "PlanSession::verify_post_load_readonly", "no_active_candidate",
                      "verify_post_load_readonly called without an active unpublished candidate",
                      "call next_candidate() first");
        }
        return false;
    }
    if (state_ != SessionState::AwaitingLedger || published_ || aborted_ || !has_active_candidate_) {
        push_hard(out_diags, "hard_conflict", "invalid_plan_session_state",
                  "PlanSession::verify_post_load_readonly", "no_active_candidate",
                  "verify_post_load_readonly called without an active unpublished candidate",
                  "call next_candidate() first");
        return false;
    }
    if (ledger.session_id == 0u || ledger.session_id != session_id_) {
        push_hard(out_diags, "hard_conflict", "stale_or_mismatched_receipt",
                  "ledger.session_id=" + std::to_string(ledger.session_id),
                  "session_id=" + std::to_string(session_id_),
                  "post-load receipt session_id is missing or does not match active PlanSession",
                  "submit receipt stamped with the active PlanSession session_id");
        return false;
    }
    if (ledger.attempt_id != current_candidate_.attempt_id) {
        push_hard(out_diags, "hard_conflict", "post_load_attempt_id_mismatch",
                  "ledger.attempt_id=" + std::to_string(ledger.attempt_id),
                  "candidate.attempt_id=" + std::to_string(current_candidate_.attempt_id),
                  "post-load ledger attempt_id does not match active candidate",
                  "submit ledger matching current attempt_id");
        return false;
    }
    if (ledger.candidate_id.empty() || ledger.candidate_id != current_candidate_.candidate_id) {
        push_hard(out_diags, "hard_conflict", "stale_or_mismatched_receipt",
                  "ledger.candidate_id=" + ledger.candidate_id,
                  "candidate.candidate_id=" + current_candidate_.candidate_id,
                  "post-load receipt candidate_id is missing or does not match active candidate",
                  "submit receipt stamped with the active candidate_id");
        return false;
    }
    const ReceiptFailureClassification rfc_ro = classify_receipt_failure(ledger);
    if (!rfc_ro.has_explicit_failure &&
        (!ledger.has_actual_binding_evidence ||
         ledger.actual_kv_path.empty() ||
         ledger.actual_n_seq_eff == 0u)) {
        push_hard(out_diags, "hard_conflict", "post_load_missing_binding_evidence",
                  "candidate_id=" + current_candidate_.candidate_id,
                  "incomplete_success_receipt",
                  "success receipt lacks mandatory post-load binding evidence; rejected without mutating session state",
                  "populate actual_kv_path, actual_n_seq_eff, and binding evidence before finalizing");
        return false;
    }
    return ConflictValidator::validate_post_load(
        effective_request_, facts_, current_candidate_, ledger, out_diags);
}

bool PlanSession::finalize_attempt(const PostLoadLedger & ledger,
                                   ExecutionPlan & out_published_plan,
                                   std::vector<ConflictDiagnostic> & out_diags) {
    return finalize_attempt_with_epoch_supplier(ledger, nullptr, out_published_plan, out_diags, nullptr);
}

bool PlanSession::finalize_attempt_with_epoch_supplier(
    const PostLoadLedger & ledger,
    const std::function<std::uint64_t()> & epoch_supplier,
    ExecutionPlan & out_published_plan,
    std::vector<ConflictDiagnostic> & out_diags,
    const std::function<void()> & pre_release_on_invalid_epoch) {
    if (dry_run_mode_) {
        push_hard(out_diags, "hard_conflict", "dry_run_cannot_publish",
                  "PlanSession::finalize_attempt", "dry_run_mode=true",
                  "dry-run PlanSession cannot reserve resources, advance model_load_epoch, or publish",
                  "use a live PlanSession to execute and publish");
        return false;
    }
    const std::string receipt_key =
        std::to_string(ledger.session_id) + ":" + std::to_string(ledger.attempt_id) + ":" + ledger.candidate_id;
    if (consumed_receipt_keys_.count(receipt_key) > 0u) {
        push_hard(out_diags, "hard_conflict", "post_load_duplicate_receipt",
                  "receipt=" + receipt_key, "unique_unconsumed_receipt",
                  "duplicate post-load receipt was already consumed; refused without double-billing or republishing",
                  "submit each attempt receipt at most once");
        if (state_ != SessionState::AwaitingLedger || published_ || aborted_ || !has_active_candidate_) {
            push_hard(out_diags, "hard_conflict", "invalid_plan_session_state",
                      "PlanSession::finalize_attempt", "no_active_candidate",
                      "finalize_attempt called without an active unpublished candidate",
                      "call next_candidate() first");
        }
        return false;
    }
    if (state_ != SessionState::AwaitingLedger || published_ || aborted_ || !has_active_candidate_) {
        push_hard(out_diags, "hard_conflict", "invalid_plan_session_state",
                  "PlanSession::finalize_attempt", "no_active_candidate",
                  "finalize_attempt called without an active unpublished candidate",
                  "call next_candidate() first");
        return false;
    }

    // Strict triple receipt identity check (session_id, attempt_id, candidate_id) with ZERO side effects.
    if (ledger.session_id == 0u || ledger.session_id != session_id_) {
        push_hard(out_diags, "hard_conflict", "stale_or_mismatched_receipt",
                  "ledger.session_id=" + std::to_string(ledger.session_id),
                  "session_id=" + std::to_string(session_id_),
                  "post-load receipt session_id is missing or does not match active PlanSession",
                  "submit receipt stamped with the active PlanSession session_id");
        return false;
    }

    if (ledger.attempt_id != current_candidate_.attempt_id) {
        // Stale or mismatched ledger must NOT destroy the active candidate or corrupt retry history.
        push_hard(out_diags, "hard_conflict", "post_load_attempt_id_mismatch",
                  "ledger.attempt_id=" + std::to_string(ledger.attempt_id),
                  "candidate.attempt_id=" + std::to_string(current_candidate_.attempt_id),
                  "post-load ledger attempt_id does not match active candidate",
                  "submit ledger matching current attempt_id");
        return false;
    }

    if (ledger.candidate_id.empty() || ledger.candidate_id != current_candidate_.candidate_id) {
        push_hard(out_diags, "hard_conflict", "stale_or_mismatched_receipt",
                  "ledger.candidate_id=" + ledger.candidate_id,
                  "candidate.candidate_id=" + current_candidate_.candidate_id,
                  "post-load receipt candidate_id is missing or does not match active candidate",
                  "submit receipt stamped with the active candidate_id");
        return false;
    }

    // Normalize explicit failure status from BOTH failure_kind and failure_scope BEFORE any
    // incomplete-success shortcut so explicit UnrecoverableLoadError / non-None failure_scope
    // can NEVER bypass abort/pruning or enter the success publish path.
    const ReceiptFailureClassification rfc = classify_receipt_failure(ledger);

    // Zero-side-effect structural check for empty/malformed success receipts ONLY when both
    // failure_kind and failure_scope are None.
    if (!rfc.has_explicit_failure &&
        (!ledger.has_actual_binding_evidence ||
         ledger.actual_kv_path.empty() ||
         ledger.actual_n_seq_eff == 0u)) {
        push_hard(out_diags, "hard_conflict", "post_load_missing_binding_evidence",
                  "candidate_id=" + current_candidate_.candidate_id,
                  "incomplete_success_receipt",
                  "success receipt lacks mandatory post-load binding evidence; rejected without mutating session state",
                  "populate actual_kv_path, actual_n_seq_eff, and binding evidence before finalizing");
        return false;
    }

    std::vector<ConflictDiagnostic> post_diags;
    const bool ok = ConflictValidator::validate_post_load(
        effective_request_, facts_, current_candidate_, ledger, post_diags);
    out_diags.insert(out_diags.end(), post_diags.begin(), post_diags.end());

    if (!ok) {
        consumed_receipt_keys_.insert(receipt_key);
        if (reservation_ledger_ != nullptr) {
            reservation_ledger_->release_attempt(session_id_, current_candidate_.attempt_id);
        }
        active_reservation_ids_.clear();

        // Derive real effective failure kind & triggering rule from normalized receipt or validator diags.
        PlanFailureKind eff_failure = rfc.has_explicit_failure ? rfc.effective_kind : PlanFailureKind::None;
        std::string eff_detail = ledger.failure_detail;
        if (rfc.is_contradictory && eff_detail.empty()) {
            eff_detail = rfc.contradiction_detail;
        }
        if (eff_failure == PlanFailureKind::None) {
            bool is_cap = false;
            std::string first_rule;
            for (const auto & d : post_diags) {
                if (d.severity == ConflictDiagnostic::Severity::HardConflict) {
                    if (first_rule.empty()) first_rule = d.rule_id;
                    if (is_capacity_failure_rule(d.rule_id)) {
                        is_cap = true;
                    }
                }
            }
            eff_failure = is_cap ? PlanFailureKind::CapacityInsufficient
                                 : PlanFailureKind::CandidateIncompatible;
            if (eff_detail.empty() && !first_rule.empty()) {
                eff_detail = first_rule;
            }
        }

        FailureScope eff_scope = rfc.is_unrecoverable
            ? FailureScope::UnrecoverableLoadError
            : (rfc.has_explicit_failure ? rfc.effective_scope : ledger.failure_scope);
        std::string eff_target_handle = ledger.failure_target_handle;

        // When Phase 5 validation caught a binding, draft, op, or capacity mismatch without an
        // explicit caller-stamped FailureScope, infer the exact scope from post_diags so the
        // failed dimension (e.g. KvPath vs DraftIdentity vs SingleCsLayout) is pruned accurately.
        if (eff_scope == FailureScope::None && !rfc.is_unrecoverable && !rfc.is_contradictory) {
            bool saw_kv_path_mismatch = false;
            bool saw_cs_mismatch = false;
            bool saw_draft_mismatch = false;
            bool saw_cap_err = false;
            bool saw_op_err = false;
            std::string inferred_op;
            for (const auto & d : post_diags) {
                if (d.severity != ConflictDiagnostic::Severity::HardConflict) {
                    continue;
                }
                if (d.rule_id == "post_load_kv_path_mismatch") {
                    saw_kv_path_mismatch = true;
                } else if (d.rule_id == "post_load_streaming_binding_mismatch") {
                    if (current_candidate_.planned_kv_path == "streaming_qsa" &&
                        ledger.actual_kv_path != "streaming_qsa") {
                        saw_kv_path_mismatch = true;
                    } else {
                        saw_cs_mismatch = true;
                    }
                } else if (d.rule_id == "post_load_draft_unverified" ||
                           d.rule_id == "post_load_draft_identity_mismatch" ||
                           d.rule_id == "post_load_draft_identity_missing" ||
                           d.rule_id == "post_load_draft_not_bound" ||
                           d.rule_id == "post_load_draft_views_append_failed") {
                    saw_draft_mismatch = true;
                } else if (is_capacity_failure_rule(d.rule_id)) {
                    saw_cap_err = true;
                } else if (d.rule_id == "post_load_strict_exact_cold_cpu_active") {
                    saw_op_err = true;
                    inferred_op = "cold_cpu";
                } else if (d.rule_id == "post_load_op_cap_unsupported" ||
                           d.rule_id == "post_load_group_identity_check_failed") {
                    saw_op_err = true;
                }
            }
            if (saw_kv_path_mismatch) {
                eff_scope = FailureScope::KvPath;
                if (eff_target_handle.empty()) {
                    eff_target_handle = current_candidate_.planned_kv_path;
                }
            } else if (saw_cs_mismatch) {
                eff_scope = FailureScope::SingleCsLayout;
            } else if (saw_draft_mismatch) {
                eff_scope = FailureScope::DraftIdentity;
                if (eff_target_handle.empty()) {
                    eff_target_handle = current_candidate_.chosen_draft_identity_key;
                }
            } else if (saw_op_err) {
                eff_scope = FailureScope::DeviceOp;
                if (eff_target_handle.empty()) {
                    eff_target_handle = inferred_op;
                }
            } else if (saw_cap_err && !rfc.has_explicit_failure) {
                eff_scope = FailureScope::SharedPoolCapacity;
            }
        }

        const std::string hist = "attempt#" + std::to_string(current_candidate_.attempt_id) +
                                 " kv=" + (current_candidate_.planned_kv_path.empty()
                                               ? std::string("dense_l0")
                                               : current_candidate_.planned_kv_path) +
                                 " spec=" + (current_candidate_.chosen_spec_kind.empty()
                                                 ? std::string("none")
                                                 : current_candidate_.chosen_spec_kind) +
                                 " scope=" + failure_scope_name(eff_scope) +
                                 " failure=" + plan_failure_kind_name(eff_failure) +
                                 (eff_detail.empty() ? "" : (":" + eff_detail));
        retry_history_.push_back(hist);
        has_active_candidate_ = false;

        if (rfc.is_unrecoverable || rfc.is_contradictory ||
            eff_failure == PlanFailureKind::UnrecoverableLoadError ||
            eff_scope == FailureScope::UnrecoverableLoadError) {
            state_ = SessionState::Aborted;
            aborted_ = true;
            return false;
        }

        // Structured FailureScope pruning on remaining fallback candidates (preserving frozen
        // [match] & load-stage rules while eliminating only candidates sharing the failed scope).
        if (active_choice_idx_ < fallback_queue_.size()) {
            const PlanCandidateChoice failed_ch = fallback_queue_[active_choice_idx_];
            fallback_queue_[active_choice_idx_].eliminated = true;
            fallback_queue_[active_choice_idx_].elimination_reason = hist;

            auto match_draft_handle = [](const PlanCandidateChoice & ch,
                                         const PlanCandidateChoice & failed,
                                         std::string_view handle) noexcept -> bool {
                if (handle.empty()) {
                    return ch.draft_identity_key == failed.draft_identity_key;
                }
                if (handle.rfind("src=", 0u) == 0u) {
                    return ch.draft_identity_key == handle;
                }
                if (handle == "builtin_mtp") {
                    return ch.source_kind == DraftSourceKind::BuiltinMtp &&
                           ch.target_device_idx == failed.target_device_idx;
                }
                if (handle == "chained_mtp" || handle == "chained(ngram+draft-mtp)") {
                    return (ch.spec_strategy == "chained_mtp" ||
                            ch.spec_kind == "chained(ngram+draft-mtp)") &&
                           ch.target_device_idx == failed.target_device_idx;
                }
                if (ch.fallback_id == handle || ch.draft_identity_key == handle) {
                    return true;
                }
                if (!ch.model_path.empty() && ch.model_path == handle) {
                    return ch.target_device_idx == failed.target_device_idx;
                }
                // Bare strategy/kind handle: when failed candidate is an external draft with a
                // concrete path or device, scope to matching (model_path, target_device_idx) so
                // distinct draft models sharing the same spec_kind never cross-eliminate each other.
                const bool kind_or_strat_match =
                    (ch.spec_strategy == handle || ch.spec_kind == handle);
                if (!kind_or_strat_match) {
                    return false;
                }
                if (failed.source_kind == DraftSourceKind::ExplicitExternalPath ||
                    failed.source_kind == DraftSourceKind::AutoDiscoveredExternal) {
                    return ch.source_kind == failed.source_kind &&
                           ch.model_path == failed.model_path &&
                           ch.target_device_idx == failed.target_device_idx;
                }
                return ch.target_device_idx == failed.target_device_idx;
            };

            switch (eff_scope) {
                case FailureScope::DraftIdentity: {
                    const std::string_view h(eff_target_handle);
                    for (auto & ch : fallback_queue_) {
                        if (!ch.eliminated && match_draft_handle(ch, failed_ch, h)) {
                            ch.eliminated = true;
                            ch.elimination_reason = "pruned_by_failure_scope:draft_identity";
                        }
                    }
                    break;
                }
                case FailureScope::SingleCsLayout: {
                    for (auto & ch : fallback_queue_) {
                        if (!ch.eliminated && ch.use_streaming_qsa &&
                            ch.cs_tokens == failed_ch.cs_tokens &&
                            ch.cs_granularity == failed_ch.cs_granularity) {
                            ch.eliminated = true;
                            ch.elimination_reason = "pruned_by_failure_scope:single_cs_layout";
                        }
                    }
                    break;
                }
                case FailureScope::KvPath: {
                    const std::string target_kv = !eff_target_handle.empty()
                        ? eff_target_handle
                        : failed_ch.kv_path;
                    for (auto & ch : fallback_queue_) {
                        if (!ch.eliminated && ch.kv_path == target_kv) {
                            ch.eliminated = true;
                            ch.elimination_reason = "pruned_by_failure_scope:kv_path";
                        }
                    }
                    break;
                }
                case FailureScope::SpecificCombo: {
                    for (auto & ch : fallback_queue_) {
                        if (!ch.eliminated &&
                            ch.kv_path == failed_ch.kv_path &&
                            ch.draft_identity_key == failed_ch.draft_identity_key) {
                            ch.eliminated = true;
                            ch.elimination_reason = "pruned_by_failure_scope:specific_combo";
                        }
                    }
                    break;
                }
                case FailureScope::DeviceOp: {
                    // Support device-scoped DeviceOp matching via ledger.failure_device_idx /
                    // failure_stable_device_id OR encoded "dev=<N>|op=<name>" / "sid=<id>|op=<name>".
                    std::string op_name = eff_target_handle;
                    std::int32_t op_dev = ledger.failure_device_idx;
                    std::string op_sid = ledger.failure_stable_device_id;
                    if (const std::size_t sep = op_name.find("|op="); sep != std::string::npos) {
                        const std::string pfx = op_name.substr(0u, sep);
                        op_name = op_name.substr(sep + 4u);
                        if (pfx.rfind("sid=", 0u) == 0u && op_sid.empty()) {
                            op_sid = pfx.substr(4u);
                        } else if (pfx.rfind("dev=", 0u) == 0u && op_dev < 0) {
                            std::uint32_t parsed_d = 0u;
                            if (parse_u32_strict_local(pfx.substr(4u), parsed_d)) {
                                op_dev = static_cast<std::int32_t>(parsed_d);
                            }
                        }
                    }
                    const bool has_dev_scope = (op_dev >= 0 || !op_sid.empty());
                    const std::string scoped_key_sid = !op_sid.empty()
                        ? make_scoped_device_op_key(op_name, op_dev, op_sid)
                        : std::string();
                    const std::string scoped_key_idx = (op_dev >= 0)
                        ? make_scoped_device_op_key(op_name, op_dev, {})
                        : std::string();

                    for (auto & ch : fallback_queue_) {
                        if (ch.eliminated) continue;
                        if (!op_name.empty()) {
                            bool matched = false;
                            if (has_dev_scope) {
                                if (!scoped_key_sid.empty() &&
                                    std::find(ch.required_device_op_keys.begin(),
                                              ch.required_device_op_keys.end(),
                                              scoped_key_sid) != ch.required_device_op_keys.end()) {
                                    matched = true;
                                }
                                if (!matched && !scoped_key_idx.empty() &&
                                    std::find(ch.required_device_op_keys.begin(),
                                              ch.required_device_op_keys.end(),
                                              scoped_key_idx) != ch.required_device_op_keys.end()) {
                                    matched = true;
                                }
                            } else {
                                matched = (std::find(ch.required_device_ops.begin(),
                                                     ch.required_device_ops.end(),
                                                     op_name) != ch.required_device_ops.end());
                            }
                            if (matched) {
                                ch.eliminated = true;
                                ch.elimination_reason = "pruned_by_failure_scope:device_op:" +
                                    (has_dev_scope ? (!scoped_key_sid.empty() ? scoped_key_sid : scoped_key_idx) : op_name);
                            }
                        } else {
                            // Empty handle: eliminate any candidate overlapping ANY failed op key
                            // (respecting failure_device_idx / failure_stable_device_id scope if supplied).
                            auto key_matches_dev_scope = [&](const std::string & k) -> bool {
                                if (!has_dev_scope) {
                                    return true;
                                }
                                if (!op_sid.empty() && k.rfind("sid=" + op_sid + "|op=", 0u) == 0u) {
                                    return true;
                                }
                                if (op_dev >= 0 && k.rfind("dev=" + std::to_string(op_dev) + "|op=", 0u) == 0u) {
                                    return true;
                                }
                                return false;
                            };
                            bool overlaps = false;
                            if (!failed_ch.required_device_op_keys.empty() && !ch.required_device_op_keys.empty()) {
                                for (const auto & fk : failed_ch.required_device_op_keys) {
                                    if (!key_matches_dev_scope(fk)) {
                                        continue;
                                    }
                                    if (std::find(ch.required_device_op_keys.begin(),
                                                  ch.required_device_op_keys.end(), fk) != ch.required_device_op_keys.end()) {
                                        overlaps = true;
                                        break;
                                    }
                                }
                            } else if (!has_dev_scope && !failed_ch.required_device_ops.empty()) {
                                for (const auto & fo : failed_ch.required_device_ops) {
                                    if (std::find(ch.required_device_ops.begin(),
                                                  ch.required_device_ops.end(), fo) != ch.required_device_ops.end()) {
                                        overlaps = true;
                                        break;
                                    }
                                }
                            }
                            if (overlaps) {
                                ch.eliminated = true;
                                ch.elimination_reason = "pruned_by_failure_scope:device_op";
                            }
                        }
                    }
                    break;
                }
                case FailureScope::SharedPoolCapacity: {
                    // Refresh live pool/host availability ONLY when refreshed_sample_epoch is strictly
                    // newer than baseline_sample_epoch_ (reject stale samples without overwriting!).
                    const bool has_refresh_payload =
                        !ledger.refreshed_pool_free_bytes.empty() ||
                        ledger.refreshed_host_avail_bytes.has_value();
                    const bool sample_is_fresh =
                        (ledger.refreshed_sample_epoch > baseline_sample_epoch_);
                    if (has_refresh_payload && !sample_is_fresh) {
                        push_advisory(out_diags, "advisory_warn", "stale_refreshed_sample_epoch_ignored",
                                      "refreshed_sample_epoch=" + std::to_string(ledger.refreshed_sample_epoch),
                                      "baseline_sample_epoch=" + std::to_string(baseline_sample_epoch_),
                                      "ignored stale post-cleanup memory resample whose epoch did not advance",
                                      "resample live free device/host memory after cleanup with a strictly newer epoch");
                    }
                    std::map<std::uint32_t, std::uint64_t> prev_pool_free;
                    for (const auto & [pid, pool] : aggregate_physical_pools(facts_.topology.devices)) {
                        if (!pool.any_unknown_free) {
                            prev_pool_free[pid] = pool.conservative_vram_free_bytes;
                        }
                    }
                    const std::uint64_t prev_host_avail = facts_.host.host_ram_avail_bytes;
                    bool any_pool_free_increased = false;
                    if (sample_is_fresh) {
                        baseline_sample_epoch_ = ledger.refreshed_sample_epoch;
                        if (!ledger.refreshed_pool_free_bytes.empty()) {
                            for (const auto & [pid, new_free] : ledger.refreshed_pool_free_bytes) {
                                if (const auto it_prev = prev_pool_free.find(pid);
                                    it_prev != prev_pool_free.end() && new_free > it_prev->second) {
                                    any_pool_free_increased = true;
                                }
                            }
                            for (auto & d : facts_.topology.devices) {
                                if (const auto it = ledger.refreshed_pool_free_bytes.find(d.mem_pool_id);
                                    it != ledger.refreshed_pool_free_bytes.end()) {
                                    d.vram_free_bytes = it->second;
                                    d.vram_free_known = true;
                                    d.sample_epoch = baseline_sample_epoch_;
                                }
                            }
                            for (auto & p1 : joint_pre_kv_devices_) {
                                const auto pid = find_device_mem_pool_id(facts_, p1.device_index);
                                if (pid.has_value()) {
                                    if (const auto it = ledger.refreshed_pool_free_bytes.find(*pid);
                                        it != ledger.refreshed_pool_free_bytes.end()) {
                                        p1.live_free_pre_kv_bytes = it->second;
                                    }
                                }
                            }
                            for (auto & p2 : joint_post_kv_devices_) {
                                const auto pid = find_device_mem_pool_id(facts_, p2.device_index);
                                if (pid.has_value()) {
                                    if (const auto it = ledger.refreshed_pool_free_bytes.find(*pid);
                                        it != ledger.refreshed_pool_free_bytes.end()) {
                                        p2.live_free_post_kv_bytes = it->second;
                                    }
                                }
                            }
                            if (joint_kv_auto_input_.has_value()) {
                                // Deduplicate by physical mem_pool_id and honor exact 0 free bytes.
                                const auto dedup_pools = aggregate_physical_pools(facts_.topology.devices);
                                std::uint64_t dedup_total_free = 0ULL;
                                for (const auto & [pid, pool] : dedup_pools) {
                                    dedup_total_free = sat_add_u64(dedup_total_free, pool.conservative_vram_free_bytes);
                                }
                                joint_kv_auto_input_->live_free_pre_kv_bytes = dedup_total_free;
                                for (auto & pg : joint_kv_auto_input_->per_gpu) {
                                    const auto pid = find_device_mem_pool_id(facts_, pg.device_index);
                                    if (pid.has_value()) {
                                        if (const auto it = ledger.refreshed_pool_free_bytes.find(*pid);
                                            it != ledger.refreshed_pool_free_bytes.end()) {
                                            pg.live_free_pre_kv_bytes = it->second;
                                        }
                                    }
                                }
                            }
                        }
                        if (ledger.refreshed_host_avail_bytes.has_value()) {
                            if (*ledger.refreshed_host_avail_bytes > prev_host_avail) {
                                any_pool_free_increased = true;
                            }
                            facts_.host.host_ram_avail_bytes = *ledger.refreshed_host_avail_bytes;
                            facts_.host.host_ram_avail_known = true;
                            facts_.host.host_ram_physical_avail_bytes = *ledger.refreshed_host_avail_bytes;
                            facts_.host.host_ram_physical_avail_known = true;
                            if (joint_host_budget_input_.has_value()) {
                                joint_host_budget_input_->initial_avail_host_bytes = *ledger.refreshed_host_avail_bytes;
                            }
                            if (joint_kv_auto_input_.has_value()) {
                                joint_kv_auto_input_->host_avail_bytes = compute_host_usable_budget_bytes(facts_.host);
                            }
                        }
                    }
                    if (next_fallback_idx_ < fallback_queue_.size()) {
                        // Prune identical-footprint candidates on the same KV layout and pool when
                        // refreshed free capacity did not increase (preserving distinct MoE/HS
                        // variants that change staging or host footprint).
                        const auto failed_draft_pool =
                            find_device_mem_pool_id(facts_, failed_ch.target_device_idx);
                        if (!any_pool_free_increased) {
                            for (std::size_t k = next_fallback_idx_; k < fallback_queue_.size(); ++k) {
                                auto & ch = fallback_queue_[k];
                                if (ch.eliminated) {
                                    continue;
                                }
                                const bool same_kv_layout =
                                    (ch.kv_path == failed_ch.kv_path) &&
                                    (ch.cs_tokens == failed_ch.cs_tokens) &&
                                    (ch.cs_granularity == failed_ch.cs_granularity);
                                if (!same_kv_layout) {
                                    continue;
                                }
                                const bool same_op_profile =
                                    (ch.paging_mode == failed_ch.paging_mode) &&
                                    (ch.cold_cpu_mode == failed_ch.cold_cpu_mode) &&
                                    (ch.async_h2d_mode == failed_ch.async_h2d_mode) &&
                                    (ch.hs_quota_bucket == failed_ch.hs_quota_bucket) &&
                                    (ch.hs_warmer_mode == failed_ch.hs_warmer_mode);
                                const bool same_draft =
                                    (ch.draft_identity_key == failed_ch.draft_identity_key) &&
                                    same_op_profile;
                                const auto ch_draft_pool = find_device_mem_pool_id(facts_, ch.target_device_idx);
                                const bool same_mtp_footprint =
                                    (failed_ch.source_kind == DraftSourceKind::BuiltinMtp) &&
                                    (ch.source_kind == DraftSourceKind::BuiltinMtp) &&
                                    same_op_profile &&
                                    (ch_draft_pool == failed_draft_pool) &&
                                    (sat_add_u64(ch.draft_vram_bytes, ch.draft_compute_slack_bytes) >=
                                     sat_add_u64(failed_ch.draft_vram_bytes, failed_ch.draft_compute_slack_bytes));
                                if (same_draft || same_mtp_footprint) {
                                    ch.eliminated = true;
                                    ch.elimination_reason = "pruned_by_failure_scope:shared_pool_capacity_same_footprint";
                                }
                            }
                        }
                        const ResolvedFieldTable rtbl = resolve_effective_fields(effective_request_, facts_);
                        for (std::size_t k = next_fallback_idx_; k < fallback_queue_.size(); ++k) {
                            auto & ch = fallback_queue_[k];
                            if (ch.eliminated) continue;
                            ch.peak_pool_ratio_bps = compute_max_single_pool_ratio_bps(
                                facts_, effective_request_, rtbl,
                                ch.use_streaming_qsa, ch.cs_tokens,
                                ch.draft_vram_bytes, ch.draft_compute_slack_bytes, ch.target_device_idx);
                        }
                        std::sort(fallback_queue_.begin() + static_cast<std::ptrdiff_t>(next_fallback_idx_),
                                  fallback_queue_.end(),
                                  [](const PlanCandidateChoice & a, const PlanCandidateChoice & b) {
                                      if (a.eliminated != b.eliminated) return !a.eliminated;
                                      if (a.combo_tier_rank != b.combo_tier_rank) return a.combo_tier_rank < b.combo_tier_rank;
                                      if (a.workload_score_bucket != b.workload_score_bucket) return a.workload_score_bucket < b.workload_score_bucket;
                                      if (a.peak_pool_ratio_bps != b.peak_pool_ratio_bps) return a.peak_pool_ratio_bps < b.peak_pool_ratio_bps;
                                      return a.canonical_candidate_id < b.canonical_candidate_id;
                                  });
                    }
                    break;
                }
                case FailureScope::None: {
                    // Legacy caller without explicit FailureScope:
                    // - Do not spuriously spin through MoE op-only siblings (cold_cpu/async_h2d toggles)
                    //   for the exact same (kv_path, cs_layout, draft) when FailureScope::DeviceOp was not raised.
                    // - When BuiltinMtp fails, eliminate all BuiltinMtp variants on the same KV path so
                    //   legacy 4-tier trajectory remains bit-identical.
                    for (auto & ch : fallback_queue_) {
                        if (ch.eliminated) {
                            continue;
                        }
                        const bool same_kv_and_draft =
                            (ch.kv_path == failed_ch.kv_path) &&
                            (ch.cs_tokens == failed_ch.cs_tokens) &&
                            (ch.cs_granularity == failed_ch.cs_granularity) &&
                            (ch.draft_identity_key == failed_ch.draft_identity_key);
                        const bool legacy_mtp_sibling =
                            (failed_ch.source_kind == DraftSourceKind::BuiltinMtp) &&
                            (ch.kv_path == failed_ch.kv_path) &&
                            (ch.source_kind == DraftSourceKind::BuiltinMtp);
                        if (same_kv_and_draft || legacy_mtp_sibling) {
                            ch.eliminated = true;
                            ch.elimination_reason = legacy_mtp_sibling
                                ? "pruned_legacy_builtin_mtp"
                                : "pruned_legacy_same_kv_draft_variant";
                        }
                    }
                    break;
                }
                case FailureScope::UnrecoverableLoadError:
                    break;
            }
        }

        state_ = SessionState::RetryReady;
        return false;
    }

    // Allocate/publish external model_load_epoch ONLY ONCE after Phase 5 passes.
    // Reject invalid epoch == 0 or exhausted epoch == UINT64_MAX without publishing.
    constexpr std::uint64_t kMaxValidEpoch = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t eff_epoch = model_load_epoch_;
    if (epoch_supplier) {
        eff_epoch = epoch_supplier();
    }
    if (eff_epoch == 0u || eff_epoch == kMaxValidEpoch) {
        if (pre_release_on_invalid_epoch) {
            pre_release_on_invalid_epoch();
        }
        if (reservation_ledger_ != nullptr) {
            reservation_ledger_->release_attempt(session_id_, current_candidate_.attempt_id);
        }
        active_reservation_ids_.clear();
        push_hard(out_diags, "hard_conflict", "invalid_or_exhausted_model_load_epoch",
                  "model_load_epoch=" + std::to_string(eff_epoch),
                  "valid_range=[1, UINT64_MAX-1]",
                  "model_load_epoch is zero or exhausted; refusing to publish ExecutionPlan",
                  "supply a strictly monotonic non-zero external epoch below UINT64_MAX");
        has_active_candidate_ = false;
        state_ = SessionState::Aborted;
        aborted_ = true;
        return false;
    }
    model_load_epoch_ = eff_epoch;
    published_model_load_epoch_ = eff_epoch;

    // Publish single immutable ExecutionPlan carrying full candidate & post-load summary.
    ExecutionPlan plan{};
    plan.session_id = session_id_;
    plan.model_load_epoch = eff_epoch;
    plan.policy_version = 1u;
    plan.published_candidate_id = current_candidate_.candidate_id;
    plan.execution_dedup_key = current_candidate_.execution_dedup_key;
    plan.planned_kv_path = current_candidate_.planned_kv_path;
    plan.precision_tier = current_candidate_.precision_tier;
    plan.strict_exact = effective_request_.strict_exact;
    plan.derived_env_class = current_candidate_.derived_env_class;
    plan.paged_layers = current_candidate_.paged_layers;
    plan.published_attempt_id = current_candidate_.attempt_id;
    plan.chosen_spec_kind = current_candidate_.chosen_spec_kind;
    plan.chosen_draft_model_path = current_candidate_.chosen_draft_model_path;
    plan.chosen_draft_source = current_candidate_.chosen_draft_source;
    plan.chosen_draft_device_idx = current_candidate_.chosen_draft_device_idx;
    plan.chosen_draft_identity_key = current_candidate_.chosen_draft_identity_key;
    plan.joint_solver_invoked = current_candidate_.joint_solver_invoked;
    plan.spec_yield_allowed = current_candidate_.spec_yield_allowed;
    plan.spec_draft_switch_allowed = current_candidate_.spec_draft_switch_allowed;
    plan.graph_workspace_upper_bytes = current_candidate_.graph_workspace_upper_bytes;
    plan.host_budget_reserved_bytes = current_candidate_.host_budget_reserved_bytes;
    plan.kv_cold_pool_bytes = current_candidate_.kv_cold_pool_bytes;
    plan.expert_hs_budget_bytes = current_candidate_.expert_hs_budget_bytes;
    plan.warm_pages = current_candidate_.warm_pages;
    plan.warm_lag1 = current_candidate_.warm_lag1;
    plan.warm_dtype = current_candidate_.warm_dtype;
    plan.est_warm_gpu_bytes = current_candidate_.est_warm_gpu_bytes;
    plan.elastic_kv_eligible = current_candidate_.elastic_kv_eligible;
    plan.spec_fallback_chain_ids = current_candidate_.spec_fallback_chain_ids;
    plan.actual_graph_workspace_bytes = ledger.actual_graph_workspace_bytes;
    plan.actual_host_quota_bytes = ledger.actual_host_quota_bytes;
    plan.has_actual_usage_report = ledger.has_actual_usage_report || !ledger.actual_alloc_views.empty();
    plan.effective_max_ubatch = current_candidate_.effective_max_ubatch;
    plan.per_device_slices = current_candidate_.per_device_slices;
    plan.per_layer_kv_tier = current_candidate_.per_layer_kv_tier;
    plan.per_layer_cold_dtype = current_candidate_.per_layer_cold_dtype;
    plan.actual_alloc_views = ledger.actual_alloc_views;
    plan.pass_audit = current_candidate_.pass_audit;
    plan.field_provenance = current_candidate_.field_provenance;
    plan.retry_history = retry_history_;
    plan.startup_hot_snapshot = current_candidate_.effective_hot_snapshot;
    plan.startup_hot_snapshot.policy_version = 1u;
    plan.load_rule_audit = current_candidate_.load_rule_audit;
    plan.rules_loaded_count = effective_request_.rules.size();
    plan.runtime_rules.clear();
    for (const auto & r : effective_request_.rules) {
        if (r.stage == RuleStage::Runtime) {
            plan.runtime_rules.push_back(r);
        }
    }
    plan.has_actual_binding_evidence = ledger.has_actual_binding_evidence;
    plan.actual_kv_path = ledger.actual_kv_path;
    plan.actual_streaming_cs_tokens = ledger.actual_streaming_cs_tokens;
    plan.actual_streaming_granularity = ledger.actual_streaming_granularity;
    plan.actual_n_seq_eff = ledger.actual_n_seq_eff;
    plan.actual_flash_attn_active = ledger.actual_flash_attn_active;
    plan.actual_trunk_model_verified = ledger.actual_trunk_model_verified;
    plan.actual_trunk_model_identity = ledger.actual_trunk_model_identity;
    plan.actual_draft_bound = ledger.actual_draft_bound;
    plan.runtime_draft_paused_by_gate = ledger.runtime_draft_paused_by_gate;
    plan.draft_views_append_attempted = ledger.draft_views_append_attempted;
    plan.draft_views_appended_ok = ledger.draft_views_appended_ok;
    plan.alloc_roots_complete = ledger.alloc_roots_complete;
    plan.context_reused = ledger.context_reused;
    plan.reused_from_attempt_id = ledger.reused_from_attempt_id;
    plan.planned_spec_strategy = current_candidate_.planned_spec_strategy;
    plan.planned_paging_mode = current_candidate_.planned_paging_mode;
    plan.planned_cold_cpu_mode = current_candidate_.planned_cold_cpu_mode;
    plan.planned_async_h2d_mode = current_candidate_.planned_async_h2d_mode;
    plan.planned_async_dual_branch_mode = current_candidate_.planned_async_dual_branch_mode;
    plan.planned_hs_quota_bucket = current_candidate_.planned_hs_quota_bucket;
    plan.planned_hs_warmer_mode = current_candidate_.planned_hs_warmer_mode;
    plan.planned_device_placement_hash = current_candidate_.planned_device_placement_hash;
    plan.planned_kv_weight_precision = current_candidate_.planned_kv_weight_precision;
    plan.estimated_builtin_mtp_vram_bytes = current_candidate_.estimated_builtin_mtp_vram_bytes;
    plan.ple_host_reserved_bytes = current_candidate_.ple_host_reserved_bytes;
    plan.ple_host_table_reserved_bytes = current_candidate_.ple_host_table_reserved_bytes;
    plan.ple_preempted_hs = current_candidate_.ple_preempted_hs;
    plan.ple_lazy_mmap_bounded = current_candidate_.ple_lazy_mmap_bounded;
    plan.planned_recurrent_max_draft = current_candidate_.planned_recurrent_max_draft;
    plan.planned_recurrent_requires_replay = current_candidate_.planned_recurrent_requires_replay;
    plan.selection_origin = current_candidate_.selection_origin;
    plan.entry_pass_id = current_candidate_.entry_pass_id;
    plan.entry_selection_origin = current_candidate_.entry_selection_origin;
    plan.entry_is_custom = current_candidate_.entry_is_custom;
    plan.planned_vram_policy = current_candidate_.planned_vram_policy;
    plan.planned_vram_policy_origin = current_candidate_.planned_vram_policy_origin;
    plan.planned_vram_policy_locked = current_candidate_.planned_vram_policy_locked;
    plan.planned_vram_policy_l1l2_antipingpong = current_candidate_.planned_vram_policy_l1l2_antipingpong;
    plan.planned_prefill_protect_decode_hot = current_candidate_.planned_prefill_protect_decode_hot;
    plan.planned_prefill_protect_origin = current_candidate_.planned_prefill_protect_origin;
    plan.planned_memory_regime = current_candidate_.planned_memory_regime;
    plan.planned_paged_floor_pct = current_candidate_.planned_paged_floor_pct;
    plan.planned_resident_layers = current_candidate_.planned_resident_layers;
    plan.planned_paged_residency_ratio = current_candidate_.planned_paged_residency_ratio;
    plan.planned_kv_yield_reason = current_candidate_.planned_kv_yield_reason;
    plan.planned_spec_cliff_reason = current_candidate_.planned_spec_cliff_reason;
    plan.async_capability_split = current_candidate_.async_capability_split;
    plan.capability_resolutions = current_candidate_.capability_resolutions;
    plan.locked_scope = current_candidate_.locked_scope;
    plan.fallback_occurred = current_candidate_.fallback_occurred;
    plan.changed_items = current_candidate_.changed_items;
    plan.selection_reason = current_candidate_.selection_reason;
    plan.pool_budgets = current_candidate_.pool_budgets;
    plan.build_identity = ledger.has_build_identity ? ledger.build_identity : sample_binary_build_identity();
    plan.model_receipt = ledger.model_receipt;
    plan.reuse_kind = ledger.reuse_kind;
    plan.model_reuse_compat_verified = ledger.model_reuse_compat_verified;
    plan.device_moe_receipts = ledger.device_moe_receipts;
    plan.capability_receipts = ledger.capability_receipts;
    plan.actual_n_ctx_total = ledger.actual_n_ctx_total;
    plan.actual_n_ctx_seq = ledger.actual_n_ctx_seq;
    plan.actual_n_stream = ledger.actual_n_stream;
    plan.actual_fits_in_cs = ledger.actual_fits_in_cs;
    plan.actual_aligned_cs_tokens = ledger.actual_aligned_cs_tokens;
    plan.shared_pool_admission = ledger.shared_pool_admission;
    plan.declared_instance_dispatch = current_candidate_.declared_instance_dispatch;
    plan.bound_instance_dispatch = ledger.instance_dispatch_receipt;
    plan.planned_hip_rdna3_mmvq_mode = current_candidate_.planned_hip_rdna3_mmvq_mode;
    plan.planned_vk_inkling2_fusion = current_candidate_.planned_vk_inkling2_fusion;
    plan.planned_vk_mmid_small_batch = current_candidate_.planned_vk_mmid_small_batch;
    plan.aos_autopack_plan = current_candidate_.aos_autopack_plan;
    plan.ledger_audit = verify_post_load_ledger_shadow(
        effective_request_, facts_, current_candidate_, ledger, nullptr,
        /*strict_minimum_receipt=*/ledger.has_build_identity);

    // Convert tentative attempt reservations into realized pool holdings owned by published ExecutionPlan.
    if (reservation_ledger_ != nullptr && !active_reservation_ids_.empty()) {
        std::map<std::uint32_t, std::uint64_t> realized_by_pool;
        const auto actual_sum = account_alloc_views_by_pool(ledger.actual_alloc_views);
        for (const auto & pb : actual_sum.per_pool) {
            realized_by_pool[pb.mem_pool_id] = pb.incremental_new_bytes;
        }
        const auto billed_ws = account_bucket_incremental_views_by_pool(
            ledger.actual_alloc_views, SubquotaBucket::Workspace);
        const auto billed_host = account_bucket_incremental_views_by_pool(
            ledger.actual_alloc_views, SubquotaBucket::HostQuota);
        const std::optional<std::uint32_t> primary_pid =
            find_device_mem_pool_id(facts_, facts_.topology.primary_device_idx);
        const std::uint32_t host_pid = effective_host_pool_id(facts_);
        if (!ledger.actual_graph_workspace_by_pool.empty()) {
            for (const auto & [ws_pid, ws_b] : ledger.actual_graph_workspace_by_pool) {
                const std::uint64_t b_ws = billed_ws.count(ws_pid) ? billed_ws.at(ws_pid) : 0ULL;
                realized_by_pool[ws_pid] = sat_add_u64(realized_by_pool[ws_pid], sat_sub_u64(ws_b, b_ws));
            }
        } else if (ledger.actual_graph_workspace_bytes > 0ULL) {
            const std::uint32_t ws_pid = primary_pid.value_or(host_pid);
            const std::uint64_t b_ws = billed_ws.count(ws_pid) ? billed_ws.at(ws_pid) : 0ULL;
            realized_by_pool[ws_pid] = sat_add_u64(
                realized_by_pool[ws_pid], sat_sub_u64(ledger.actual_graph_workspace_bytes, b_ws));
        }
        if (ledger.actual_host_quota_bytes > 0ULL) {
            const std::uint32_t h_pid = ledger.actual_host_quota_pool_id.value_or(host_pid);
            const std::uint64_t b_host = billed_host.count(h_pid) ? billed_host.at(h_pid) : 0ULL;
            realized_by_pool[h_pid] = sat_add_u64(
                realized_by_pool[h_pid], sat_sub_u64(ledger.actual_host_quota_bytes, b_host));
        }
        std::vector<std::pair<std::uint32_t, std::uint64_t>> realized_vec;
        realized_vec.reserve(realized_by_pool.size());
        for (const auto & kv : realized_by_pool) {
            realized_vec.emplace_back(kv.first, kv.second);
        }
        const std::uint64_t commit_ep =
            std::max(ledger.commit_sample_epoch, baseline_sample_epoch_);
        reservation_ledger_->commit_session_realized(
            session_id_, current_candidate_.attempt_id, realized_vec, commit_ep);
        // Synchronize published pool_budgets snapshot with post-commit committed / remaining balances.
        for (auto & pb : plan.pool_budgets) {
            const std::uint64_t post_comm = reservation_ledger_->effective_pool_committed(
                pb.mem_pool_id, ledger.actual_alloc_views, pb.sample_epoch);
            const std::uint64_t realized_self = realized_by_pool.count(pb.mem_pool_id)
                ? realized_by_pool[pb.mem_pool_id]
                : 0ULL;
            pb.committed_bytes = std::max(post_comm, realized_self);
            pb.remaining_bytes = sat_sub_u64(pb.pool_cap_d_bytes, pb.committed_bytes);
        }
        plan.reservation_ids = current_candidate_.reservation_ids;
        plan.reservation_lease = reservation_ledger_->make_session_release_lease(session_id_);
        active_reservation_ids_.clear();
    } else if (!plan.pool_budgets.empty()) {
        // Refresh committed/remaining even when no shared ledger was attached.
        const auto actual_sum = account_alloc_views_by_pool(ledger.actual_alloc_views);
        std::map<std::uint32_t, std::uint64_t> actual_by_pid;
        for (const auto & ab : actual_sum.per_pool) {
            actual_by_pid[ab.mem_pool_id] = ab.incremental_new_bytes;
        }
        for (auto & pb : plan.pool_budgets) {
            if (const auto it = actual_by_pid.find(pb.mem_pool_id); it != actual_by_pid.end()) {
                pb.committed_bytes = std::max(pb.committed_bytes, it->second);
                pb.remaining_bytes = sat_sub_u64(pb.pool_cap_d_bytes, pb.committed_bytes);
            }
        }
    }

    // Single source of truth: reconcile actual post-load server capability facts BEFORE publishing
    // ExecutionPlan so plan audit, JSON dumps, and runtime hot-switch whitelist always agree.
    if (ledger.has_actual_server_runtime) {
        auto update_audit_if_present = [&](PassId pid, bool active, const char * reason) {
            for (auto & rec : plan.pass_audit) {
                if (rec.pass == pid) {
                    rec.active = active;
                    rec.reason = reason;
                    return;
                }
            }
        };
        if (!ledger.actual_spec_active) {
            update_audit_if_present(PassId::SpecRuntimeControl, false, "pruned_no_active_spec");
            plan.startup_hot_snapshot.spec_concurrency_gate_mode = HotSwitchTriMode::Off;
            plan.startup_hot_snapshot.spec_concurrency_gate_enabled = false;
            plan.startup_hot_snapshot.spec_adaptive_d_enabled = false;
            plan.startup_hot_snapshot.spec_adaptive_cap_d = 0u;
        }
        const bool multi_slot_live = (ledger.actual_n_parallel > 1u) && !ledger.actual_has_multimodal;
        if (!multi_slot_live) {
            update_audit_if_present(PassId::SchedSlotBatching, false, "pruned_single_slot_or_multimodal");
            plan.startup_hot_snapshot.mixed_prefill_cap_mode = MixedPrefillCapMode::Off;
            plan.startup_hot_snapshot.mixed_prefill_cap_tokens = 0u;
            plan.startup_hot_snapshot.slot_sched_expert_aware = false;
        } else {
            // Normalize live multi-slot server mixed_prefill_cap uniformly before publish even when
            // hot_switch_api is off and SchedSlotBatching was inactive (or auto-parallel expanded
            // from <= 1 pre-load to > 1 live slots), so zero-rule and never-firing-rule server paths
            // share one exact startup_hot_snapshot.
            bool sched_is_active = false;
            for (const auto & rec : plan.pass_audit) {
                if (rec.pass == PassId::SchedSlotBatching) {
                    sched_is_active = rec.active;
                    break;
                }
            }
            if ((!sched_is_active || facts_.workload.n_parallel <= 1u) &&
                !contains_pass(effective_request_.explicit_disable_passes, PassId::SchedSlotBatching)) {
                const FieldProvenance * fp =
                    find_field_provenance(plan.field_provenance, "pass.sched.slot_batching.mixed_prefill_cap");
                const std::string cap_lit = fp ? fp->resolved_literal : std::string("auto");
                if (cap_lit == "off") {
                    plan.startup_hot_snapshot.mixed_prefill_cap_mode = MixedPrefillCapMode::Off;
                    plan.startup_hot_snapshot.mixed_prefill_cap_tokens = 0u;
                } else if (cap_lit == "auto" || cap_lit.empty()) {
                    plan.startup_hot_snapshot.mixed_prefill_cap_mode = MixedPrefillCapMode::Auto;
                } else {
                    std::uint32_t parsed_cap = 0u;
                    if (parse_u32_strict_local(cap_lit, parsed_cap)) {
                        if (parsed_cap > 0u && plan.effective_max_ubatch > 0u && parsed_cap > plan.effective_max_ubatch) {
                            parsed_cap = plan.effective_max_ubatch;
                        }
                        plan.startup_hot_snapshot.mixed_prefill_cap_mode =
                            (parsed_cap == 0u) ? MixedPrefillCapMode::Off : MixedPrefillCapMode::Explicit;
                        plan.startup_hot_snapshot.mixed_prefill_cap_tokens = parsed_cap;
                    }
                }
            }
            if (plan.startup_hot_snapshot.mixed_prefill_cap_mode == MixedPrefillCapMode::Auto) {
                std::uint32_t auto_cap = (ledger.actual_n_ubatch > 0u)
                    ? ledger.actual_n_ubatch
                    : ledger.actual_n_batch;
                if (auto_cap > 0u) {
                    if (plan.effective_max_ubatch > 0u && auto_cap > plan.effective_max_ubatch) {
                        auto_cap = plan.effective_max_ubatch;
                    }
                    plan.startup_hot_snapshot.mixed_prefill_cap_tokens = auto_cap;
                }
            }
        }
    }

    plan.active_pass_set_fingerprint = compute_active_pass_set_fingerprint(plan.pass_audit);
    plan.rule_set_fingerprint = compute_rule_set_fingerprint(plan.runtime_rules);

    consumed_receipt_keys_.insert(receipt_key);
    published_ = true;
    has_active_candidate_ = false;
    state_ = SessionState::Published;
    out_published_plan = std::move(plan);
    return true;
}

WatermarkRecheckDecision PlanSession::handle_runtime_watermark_event(
    const WatermarkRecheckInput & in,
    PoolReservationLedger * ledger_override) {
    PoolReservationLedger * target_ledger = ledger_override ? ledger_override : reservation_ledger_;
    if (target_ledger != nullptr) {
        return apply_runtime_watermark_event_to_ledger(in, *target_ledger);
    }
    return evaluate_os_watermark_recheck(in);
}

} // namespace ppr
