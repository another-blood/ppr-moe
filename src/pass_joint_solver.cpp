#include "ppr/pass_joint_solver.hpp"
#include "ppr/aos_sidecar.hpp"
#include "ppr/device_slot_pool.hpp"
#include "ppr/expert_source.hpp"
#include "ppr/kv_streaming_pool.hpp"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <utility>

namespace ppr {
namespace {

constexpr std::uint64_t kMiB = 1ULL << 20u;
constexpr std::uint32_t kMaxGgufSplitCount = 256u;
constexpr std::uint32_t kMaxLlamaLayers = 512u;

bool checked_mul_u64(std::uint64_t a, std::uint64_t b, std::uint64_t & out) noexcept {
    if (a == 0ULL || b == 0ULL) {
        out = 0ULL;
        return true;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

ggml_type parse_kv_ggml_type(std::string_view name, ggml_type fallback) noexcept {
    if (name.empty()) {
        return fallback;
    }
    for (int t = 0; t < static_cast<int>(GGML_TYPE_COUNT); ++t) {
        const char * tn = ggml_type_name(static_cast<ggml_type>(t));
        if (tn != nullptr) {
            const std::string_view tnv(tn);
            if (tnv.size() == name.size()) {
                bool eq = true;
                for (std::size_t i = 0u; i < tnv.size(); ++i) {
                    if (std::tolower(static_cast<unsigned char>(tnv[i])) !=
                        std::tolower(static_cast<unsigned char>(name[i]))) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    return static_cast<ggml_type>(t);
                }
            }
        }
    }
    return fallback;
}

std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > std::numeric_limits<std::uint64_t>::max() - b)
        ? std::numeric_limits<std::uint64_t>::max()
        : (a + b);
}

bool checked_add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t & out) noexcept {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

std::uint64_t sat_sub_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

std::uint64_t sat_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    return (a > std::numeric_limits<std::uint64_t>::max() / b)
        ? std::numeric_limits<std::uint64_t>::max()
        : (a * b);
}

std::uint64_t scale_u64_ratio(std::uint64_t total,
                              std::uint64_t num,
                              std::uint64_t denom) noexcept {
    if (total == 0ULL || num == 0ULL || denom == 0ULL) {
        return 0ULL;
    }
    if (num == denom) {
        return total;
    }
    const std::uint64_t q = total / denom;
    const std::uint64_t r = total % denom;
    const std::uint64_t hi = sat_mul_u64(q, num);
    std::uint64_t lo = 0ULL;
    if (r == 0ULL) {
        lo = 0ULL;
    } else if (r <= std::numeric_limits<std::uint64_t>::max() / num) {
        lo = (r * num) / denom;
    } else {
        const long double frac =
            (static_cast<long double>(r) * static_cast<long double>(num)) /
            static_cast<long double>(denom);
        if (frac >= static_cast<long double>(std::numeric_limits<std::uint64_t>::max())) {
            return std::numeric_limits<std::uint64_t>::max();
        }
        lo = static_cast<std::uint64_t>(frac);
    }
    return sat_add_u64(hi, lo);
}

std::uint64_t sum_unique_pool_min_free_bytes(const std::vector<DeviceFacts> & devices) {
    std::map<std::uint32_t, std::uint64_t> pool_min_free;
    for (const auto & d : devices) {
        const auto it = pool_min_free.find(d.mem_pool_id);
        if (it == pool_min_free.end()) {
            pool_min_free.emplace(d.mem_pool_id, d.vram_free_bytes);
        } else {
            it->second = std::min(it->second, d.vram_free_bytes);
        }
    }
    std::uint64_t total = 0ULL;
    for (const auto & kv : pool_min_free) {
        total = sat_add_u64(total, kv.second);
    }
    return total;
}

bool equals_ci(std::string_view a, std::string_view b) noexcept {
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

bool is_eagle3_kind(std::string_view s) noexcept {
    return s == "draft-eagle3" || s.find("eagle3") != std::string_view::npos;
}

std::string lookup_field_str(const RequestedConfig & req,
                             std::string_view qualified_key,
                             const std::string & fallback) {
    const auto it = req.field_intents.find(std::string(qualified_key));
    if (it != req.field_intents.end() &&
        (it->second.intent_state == ValueIntentState::ExplicitValue ||
         it->second.intent_state == ValueIntentState::ExplicitAuto) &&
        !it->second.resolved_literal.empty()) {
        return it->second.resolved_literal;
    }
    return fallback;
}

bool has_explicit_field(const RequestedConfig & req, std::string_view qualified_key) noexcept {
    const auto it = req.field_intents.find(std::string(qualified_key));
    return it != req.field_intents.end() &&
           it->second.intent_state == ValueIntentState::ExplicitValue;
}

bool is_explicit_auto_field(const RequestedConfig & req, std::string_view qualified_key) noexcept {
    const auto it = req.field_intents.find(std::string(qualified_key));
    return it != req.field_intents.end() &&
           it->second.intent_state == ValueIntentState::ExplicitAuto;
}

std::optional<std::uint64_t> lookup_field_bytes(const RequestedConfig & req,
                                                std::string_view qualified_key) {
    const auto it = req.field_intents.find(std::string(qualified_key));
    if (it == req.field_intents.end() ||
        it->second.intent_state != ValueIntentState::ExplicitValue ||
        it->second.resolved_literal.empty()) {
        return std::nullopt;
    }
    std::uint64_t out = 0ULL;
    std::string err;
    if (parse_byte_size_strict(it->second.resolved_literal, out, err)) {
        return out;
    }
    return std::nullopt;
}

std::optional<std::int64_t> lookup_field_i64(const RequestedConfig & req,
                                             std::string_view qualified_key) {
    const auto it = req.field_intents.find(std::string(qualified_key));
    if (it == req.field_intents.end() ||
        it->second.intent_state != ValueIntentState::ExplicitValue ||
        it->second.resolved_literal.empty()) {
        return std::nullopt;
    }
    std::istringstream iss(it->second.resolved_literal);
    iss.imbue(std::locale::classic());
    std::int64_t val = 0;
    char extra = '\0';
    if ((iss >> val) && !(iss >> extra)) {
        return val;
    }
    return std::nullopt;
}

bool lookup_field_bool(const RequestedConfig & req,
                       std::string_view qualified_key,
                       bool fallback) noexcept {
    const auto it = req.field_intents.find(std::string(qualified_key));
    if (it == req.field_intents.end() ||
        it->second.intent_state != ValueIntentState::ExplicitValue) {
        return fallback;
    }
    const std::string & s = it->second.resolved_literal;
    if (equals_ci(s, "true") || s == "1" || equals_ci(s, "on") || equals_ci(s, "yes")) {
        return true;
    }
    if (equals_ci(s, "false") || s == "0" || equals_ci(s, "off") || equals_ci(s, "no")) {
        return false;
    }
    return fallback;
}

bool contains_pass_id(const std::vector<PassId> & vec, PassId id) noexcept {
    return std::find(vec.begin(), vec.end(), id) != vec.end();
}

KvB3ColdDtype parse_cold_dtype_lenient(std::string_view s) noexcept {
    if (equals_ci(s, "q4_0"))   return KvB3ColdDtype::q4_0;
    if (equals_ci(s, "q3_ppr")) return KvB3ColdDtype::q3_ppr;
    if (equals_ci(s, "q2_ppr")) return KvB3ColdDtype::q2_ppr;
    if (equals_ci(s, "q3_k"))   return KvB3ColdDtype::q3_k;
    return KvB3ColdDtype::off;
}

std::string resolve_preset_default(const RequestedConfig & req,
                                   const std::string & exact_val,
                                   const std::string & balanced_val,
                                   const std::string & throughput_val,
                                   const std::string & base_default) {
    if (req.meta_preset_base == "exact") return exact_val;
    if (req.meta_preset_base == "balanced") return balanced_val;
    if (req.meta_preset_base == "throughput") return throughput_val;
    return base_default;
}

bool cold_cpu_traits_compatible(const ModelTraits & m) noexcept {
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

std::uint64_t compute_host_usable_bytes(const HostEnvFacts & host) noexcept {
    if (host.cgroup_v2_missing_current) {
        return 0ULL;
    }
    if (host.cgroup_v2_avail_known && host.cgroup_v2_avail_bytes == 0ULL) {
        return 0ULL;
    }
    if (host.host_ram_avail_bytes == 0ULL) {
        return 0ULL;
    }
    std::uint64_t cap = host.host_ram_avail_bytes;
    if (host.cgroup_v2_avail_known) {
        cap = std::min(cap, host.cgroup_v2_avail_bytes);
    }
    if (host.cgroup_v2_mem_limit_bytes > 0ULL) {
        cap = std::min(cap, host.cgroup_v2_mem_limit_bytes);
        if (!host.cgroup_v2_avail_known && host.cgroup_v2_mem_current_bytes > 0ULL) {
            cap = std::min(cap, sat_sub_u64(host.cgroup_v2_mem_limit_bytes, host.cgroup_v2_mem_current_bytes));
        }
    }
    const std::uint64_t reserve = host.has_settled_host_budget
        ? host.settled_os_safety_reserve_bytes
        : host.os_safety_reserve_bytes;
    return sat_sub_u64(cap, reserve);
}

double compute_k_bytes_fraction(const ModelTraits & m) noexcept {
    if (m.kv_row_elements_k > 0u || m.kv_row_elements_v > 0u) {
        const double k = static_cast<double>(m.kv_row_elements_k);
        const double v = static_cast<double>(m.kv_row_elements_v);
        if (k + v > 0.0) {
            return k / (k + v);
        }
    }
    if (m.kv_head_dim_k > 0u || m.kv_head_dim_v > 0u) {
        const double k = static_cast<double>(m.kv_head_dim_k);
        const double v = static_cast<double>(m.kv_head_dim_v);
        if (k + v > 0.0) {
            return k / (k + v);
        }
    }
    return 0.5;
}

std::uint64_t gpu_resident_non_expert_bytes_of(const ModelTraits & m) noexcept {
    if (m.has_lazy_ple_table) {
        return m.ple_table_included_in_non_expert_bytes
            ? sat_sub_u64(m.total_non_expert_bytes, m.ple_static_table_bytes)
            : m.total_non_expert_bytes;
    }
    return m.ple_table_included_in_non_expert_bytes
        ? m.total_non_expert_bytes
        : sat_add_u64(m.total_non_expert_bytes, m.ple_static_table_bytes);
}

EnvClassificationInput build_env_classification_input(const ExecutionFacts & facts,
                                                      const RequestedConfig & req) {
    EnvClassificationInput ein{};
    ein.topology = to_device_topology_class(facts.topology.physical_topology);
    ein.total_free_vram_bytes = sum_unique_pool_min_free_bytes(facts.topology.devices);
    ein.non_expert_bytes = gpu_resident_non_expert_bytes_of(facts.model);
    ein.estimated_kv_bytes = facts.estimated_kv_bytes;
    ein.compute_workspace_bytes = facts.compute_workspace_bytes;
    ein.driver_misc_reserve_bytes = facts.driver_misc_reserve_bytes;
    ein.safety_headroom_bytes = facts.safety_headroom_bytes;
    ein.model_expert_bytes = facts.model.total_expert_bytes;
    ein.host_mem_available_bytes = facts.host.host_ram_avail_bytes;
    if (const auto cs_b = lookup_field_bytes(req, "pass.cap.joint_solver.cs_budget")) {
        ein.explicit_cs_budget_bytes = *cs_b;
    }
    if (const auto hs_b = lookup_field_bytes(req, "pass.cap.joint_solver.hs_budget")) {
        ein.explicit_hs_budget_bytes = *hs_b;
    }
    return ein;
}

std::vector<SpecFallbackStep> build_spec_fallback_chain(const ExecutionFacts & facts,
                                                        const RequestedConfig & req,
                                                        bool cold_or_sparse_kv_active,
                                                        bool spec_auto_enabled,
                                                        bool spec_yield_allowed) {
    std::vector<SpecFallbackStep> chain;

    std::vector<DraftCandidateInfo> sorted_drafts = facts.draft_candidates;
    std::sort(sorted_drafts.begin(), sorted_drafts.end(),
              [](const DraftCandidateInfo & a, const DraftCandidateInfo & b) {
                  if (a.source_kind != b.source_kind) {
                      return static_cast<int>(a.source_kind) < static_cast<int>(b.source_kind);
                  }
                  if (a.spec_kind != b.spec_kind) return a.spec_kind < b.spec_kind;
                  if (a.model_path != b.model_path) return a.model_path < b.model_path;
                  return a.target_device_idx < b.target_device_idx;
              });

    const bool mtp_hw_eligible =
        (facts.model.n_layer_nextn > 0u) && facts.model.arch_supports_mtp_graph;

    const bool explicit_spec_none =
        (req.explicit_spec_type == "none" || req.explicit_spec_type == "off");
    const bool spec_explicit_disabled = explicit_spec_none ||
        !spec_auto_enabled ||
        contains_pass_id(req.explicit_disable_passes, PassId::SpecAutoSelect);

    const std::int32_t primary_dev = facts.topology.primary_device_idx;

    auto effective_draft_vram = [&](const DraftCandidateInfo & dc) noexcept -> std::uint64_t {
        const std::uint64_t gross = sat_add_u64(
            sat_add_u64(dc.weight_vram_bytes, dc.kv_vram_bytes), dc.compute_slack_bytes);
        if (dc.shares_target_lm_head && dc.shared_lm_head_bytes > 0ULL) {
            return sat_sub_u64(gross, std::min(dc.weight_vram_bytes, dc.shared_lm_head_bytes));
        }
        return gross;
    };

    // C1: Explicit external draft (-md / ExplicitExternalPath)
    bool has_c1 = false;
    for (const auto & dc : sorted_drafts) {
        if (dc.source_kind != DraftSourceKind::ExplicitExternalPath) {
            continue;
        }
        has_c1 = true;
        const bool e3_ok = !is_eagle3_kind(dc.spec_kind) || dc.pre_load_compat_checked;
        const bool elig = !spec_explicit_disabled && e3_ok &&
                          !(cold_or_sparse_kv_active && spec_yield_allowed);
        chain.push_back(SpecFallbackStep{
            "C1",
            dc.spec_kind.empty() ? std::string("draft") : dc.spec_kind,
            dc.source_kind,
            effective_draft_vram(dc),
            dc.target_device_idx >= 0 ? dc.target_device_idx : primary_dev,
            elig,
            elig ? "explicit_external_draft"
                 : (!e3_ok ? "eagle3_pre_load_unverified"
                           : (cold_or_sparse_kv_active ? "yielded_for_tiered_kv" : "spec_disabled")),
        });
    }
    if (!has_c1) {
        chain.push_back(SpecFallbackStep{
            "C1", "", DraftSourceKind::ExplicitExternalPath, 0ULL, -1, false, "not_provided"});
    }

    // C4: Built-in NextN MTP (ranks ahead of auto-discovered external drafts when present,
    // saving external draft VRAM; explicit C1 still ranks first).
    {
        bool found_mtp_candidate = false;
        for (const auto & dc : sorted_drafts) {
            if (dc.source_kind == DraftSourceKind::BuiltinMtp) {
                found_mtp_candidate = true;
                const bool elig = !spec_explicit_disabled && mtp_hw_eligible &&
                                  !(cold_or_sparse_kv_active && spec_yield_allowed);
                const BuiltinMtpVramEstimate mtp_est = estimate_builtin_mtp_vram(facts, &dc);
                const std::uint64_t dc_vram = effective_draft_vram(dc);
                const std::uint64_t final_vram = (dc_vram > 0ULL) ? std::max(dc_vram, mtp_est.total_bytes) : mtp_est.total_bytes;
                chain.push_back(SpecFallbackStep{
                    "C4",
                    "chained(ngram+draft-mtp)",
                    DraftSourceKind::BuiltinMtp,
                    final_vram,
                    dc.target_device_idx >= 0 ? dc.target_device_idx : primary_dev,
                    elig,
                    elig ? "builtin_nextn_mtp"
                         : (!mtp_hw_eligible ? "mtp_graph_unsupported" : "disabled_or_yielded"),
                });
                break;
            }
        }
        if (!found_mtp_candidate) {
            const bool elig = !spec_explicit_disabled && mtp_hw_eligible &&
                              !(cold_or_sparse_kv_active && spec_yield_allowed);
            const BuiltinMtpVramEstimate mtp_est = mtp_hw_eligible
                ? estimate_builtin_mtp_vram(facts, nullptr)
                : BuiltinMtpVramEstimate{};
            chain.push_back(SpecFallbackStep{
                "C4",
                mtp_hw_eligible ? std::string("chained(ngram+draft-mtp)") : std::string(),
                DraftSourceKind::BuiltinMtp,
                mtp_est.total_bytes,
                mtp_hw_eligible ? primary_dev : -1,
                elig,
                elig ? "builtin_nextn_mtp_synthesized"
                     : (!mtp_hw_eligible ? "no_nextn_mtp" : "disabled_or_yielded"),
            });
        }
    }

    // C2: Auto-discovered EAGLE-3 external head
    bool has_c2 = false;
    for (const auto & dc : sorted_drafts) {
        if (dc.source_kind != DraftSourceKind::AutoDiscoveredExternal || !is_eagle3_kind(dc.spec_kind)) {
            continue;
        }
        has_c2 = true;
        const bool elig = !spec_explicit_disabled && dc.pre_load_compat_checked &&
                          !(cold_or_sparse_kv_active && spec_yield_allowed);
        chain.push_back(SpecFallbackStep{
            "C2",
            dc.spec_kind,
            dc.source_kind,
            effective_draft_vram(dc),
            dc.target_device_idx >= 0 ? dc.target_device_idx : primary_dev,
            elig,
            elig ? "auto_discovered_eagle3"
                 : (!dc.pre_load_compat_checked ? "eagle3_pre_load_unverified" : "disabled_or_yielded"),
        });
    }
    if (!has_c2) {
        chain.push_back(SpecFallbackStep{
            "C2", "", DraftSourceKind::AutoDiscoveredExternal, 0ULL, -1, false, "not_discovered"});
    }

    // C3: Auto-discovered general external draft
    bool has_c3 = false;
    for (const auto & dc : sorted_drafts) {
        if (dc.source_kind != DraftSourceKind::AutoDiscoveredExternal || is_eagle3_kind(dc.spec_kind)) {
            continue;
        }
        has_c3 = true;
        const bool elig = !spec_explicit_disabled &&
                          !(cold_or_sparse_kv_active && spec_yield_allowed);
        chain.push_back(SpecFallbackStep{
            "C3",
            dc.spec_kind.empty() ? std::string("draft") : dc.spec_kind,
            dc.source_kind,
            effective_draft_vram(dc),
            dc.target_device_idx >= 0 ? dc.target_device_idx : primary_dev,
            elig,
            elig ? "auto_discovered_external_draft" : "disabled_or_yielded",
        });
    }
    if (!has_c3) {
        chain.push_back(SpecFallbackStep{
            "C3", "", DraftSourceKind::AutoDiscoveredExternal, 0ULL, -1, false, "not_discovered"});
    }

    // C5: Zero-cost ngram-mod universal fallback
    {
        const bool elig = !spec_explicit_disabled &&
                          !(cold_or_sparse_kv_active && spec_yield_allowed);
        chain.push_back(SpecFallbackStep{
            "C5",
            "ngram-mod",
            DraftSourceKind::ZeroCostNgram,
            0ULL,
            -1,
            elig,
            elig ? "zero_cost_ngram_fallback"
                 : (cold_or_sparse_kv_active ? "yielded_for_tiered_kv" : "spec_disabled"),
        });
    }

    // C6: Speculation off (terminal KV-yield / disabled state)
    chain.push_back(SpecFallbackStep{
        "C6",
        "",
        DraftSourceKind::None,
        0ULL,
        -1,
        true,
        spec_explicit_disabled ? "spec_off" : "terminal_yield_none",
    });

    return chain;
}

// Completely independent legacy speculative fallback chain evaluator:
// reads ONLY ExecutionFacts + legacy ResolvedRuntimeConfig + legacy KvAutoPlanResult
// (never calls build_spec_fallback_chain and never reads RequestedConfig).
void build_legacy_spec_fallback_order(const ExecutionFacts & facts,
                                      const ResolvedRuntimeConfig & legacy_rt,
                                      const KvAutoPlanResult & legacy_kv_auto,
                                      std::vector<std::string> & out_order,
                                      std::string & out_chosen_kind,
                                      DraftSourceKind & out_chosen_source) {
    out_order.clear();
    out_chosen_kind.clear();
    out_chosen_source = DraftSourceKind::None;

    const bool cold_or_sparse =
        (legacy_kv_auto.effective_mode == KvOffloadMode::b2_paged) &&
        (legacy_kv_auto.cold_dtype != KvB3ColdDtype::off || legacy_kv_auto.sparse_enabled);
    const bool blocked_by_exact_or_b2 =
        (legacy_rt.ppr_preset == PprPresetMode::exact) ||
        legacy_rt.kv_auto_exact ||
        legacy_rt.strict_exact ||
        (legacy_rt.kv_offload_mode == KvOffloadMode::b2_paged) ||
        (legacy_rt.sources.kv_b3_cold_dtype != ConfigSource::default_value &&
         legacy_rt.kv_b3_cold_dtype != KvB3ColdDtype::off) ||
        legacy_rt.kv_b2_sparse;
    const bool auto_yielded = cold_or_sparse && (legacy_rt.spec_auto == "auto");
    const bool allow_candidates =
        (legacy_rt.spec_auto != "off") && !blocked_by_exact_or_b2 && !auto_yielded;

    auto push_step = [&](const char * code, const std::string & kind, DraftSourceKind src) {
        out_order.push_back(std::string(code) + ":" + (kind.empty() ? std::string("none") : kind));
        if (out_chosen_kind.empty() && !kind.empty()) {
            out_chosen_kind = kind;
            out_chosen_source = src;
        }
    };

    if (allow_candidates) {
        std::vector<DraftCandidateInfo> sorted = facts.draft_candidates;
        std::sort(sorted.begin(), sorted.end(), [](const DraftCandidateInfo & a, const DraftCandidateInfo & b) {
            if (a.source_kind != b.source_kind) {
                return static_cast<int>(a.source_kind) < static_cast<int>(b.source_kind);
            }
            if (a.spec_kind != b.spec_kind) return a.spec_kind < b.spec_kind;
            if (a.model_path != b.model_path) return a.model_path < b.model_path;
            return a.target_device_idx < b.target_device_idx;
        });

        for (const auto & dc : sorted) {
            if (dc.source_kind == DraftSourceKind::ExplicitExternalPath) {
                const bool e3_ok = !is_eagle3_kind(dc.spec_kind) || dc.pre_load_compat_checked;
                if (e3_ok) {
                    push_step("C1", dc.spec_kind.empty() ? std::string("draft") : dc.spec_kind,
                              DraftSourceKind::ExplicitExternalPath);
                }
            }
        }
        if (facts.model.n_layer_nextn > 0u && facts.model.arch_supports_mtp_graph) {
            push_step("C4", "chained(ngram+draft-mtp)", DraftSourceKind::BuiltinMtp);
        }
        for (const auto & dc : sorted) {
            if (dc.source_kind == DraftSourceKind::AutoDiscoveredExternal &&
                is_eagle3_kind(dc.spec_kind) && dc.pre_load_compat_checked) {
                push_step("C2", dc.spec_kind, DraftSourceKind::AutoDiscoveredExternal);
            }
        }
        for (const auto & dc : sorted) {
            if (dc.source_kind == DraftSourceKind::AutoDiscoveredExternal && !is_eagle3_kind(dc.spec_kind)) {
                push_step("C3", dc.spec_kind.empty() ? std::string("draft") : dc.spec_kind,
                          DraftSourceKind::AutoDiscoveredExternal);
            }
        }
        push_step("C5", "ngram-mod", DraftSourceKind::ZeroCostNgram);
    }

    push_step("C6", "", DraftSourceKind::None);
}

// Compute effective per-layer KV tier and cold dtype purely from KV auto plan,
// optional B1 multi-GPU mask (ONLY when B1 is selected), and per_layer_device_map.
void compute_per_layer_kv_assignment(const ExecutionFacts & facts,
                                     const KvAutoPlanResult & kv_auto,
                                     const MultiGpuPreKvPlan & pre_kv_b1,
                                     std::vector<std::uint8_t> & out_tiers,
                                     std::vector<KvB3ColdDtype> & out_dtypes) {
    out_tiers.clear();
    out_dtypes.clear();
    const std::uint32_t n_layers = facts.model.n_layer_logical;
    if (n_layers == 0u) {
        return;
    }
    const bool b1_selected =
        (kv_auto.effective_mode == KvOffloadMode::b1_hybrid) ||
        (kv_auto.tier == KvAutoTier::b1_hybrid);

    std::map<std::int32_t, std::pair<std::uint8_t, KvB3ColdDtype>> dev_tier_map;
    for (const auto & pg : kv_auto.per_gpu) {
        dev_tier_map[pg.device_index] = {kv_auto_tier_to_plan_code(pg.tier), pg.cold_dtype};
    }

    const std::uint8_t global_tier = kv_auto_tier_to_plan_code(kv_auto.tier);
    const KvB3ColdDtype global_cold = kv_auto.cold_dtype;
    out_tiers.assign(n_layers, global_tier);
    out_dtypes.assign(n_layers, global_cold);

    for (std::uint32_t il = 0u; il < n_layers; ++il) {
        if (b1_selected &&
            il < pre_kv_b1.cpu_kv_layer_mask.size() &&
            pre_kv_b1.cpu_kv_layer_mask[il] != 0u) {
            out_tiers[il] = kv_auto_tier_to_plan_code(KvAutoTier::b1_hybrid);
            out_dtypes[il] = KvB3ColdDtype::off;
            continue;
        }
        if (il < facts.model.per_layer_device_map.size()) {
            const std::int32_t dev_id = facts.model.per_layer_device_map[il];
            if (dev_id < 0) {
                out_tiers[il] = kv_auto_tier_to_plan_code(KvAutoTier::b1_hybrid);
                out_dtypes[il] = KvB3ColdDtype::off;
            } else if (const auto it = dev_tier_map.find(dev_id); it != dev_tier_map.end()) {
                out_tiers[il] = it->second.first;
                out_dtypes[il] = it->second.second;
            }
        }
    }
}

// Strict integer reader for GGUF metadata (rejects non-integer and negative values).
bool gguf_read_u64_strict(const gguf_context * ctx,
                          const char * key,
                          bool & out_found,
                          std::uint64_t & out_val,
                          std::string & out_error) {
    out_found = false;
    out_val = 0ULL;
    const std::int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return true;
    }
    out_found = true;
    switch (gguf_get_kv_type(ctx, kid)) {
        case GGUF_TYPE_UINT8:  out_val = gguf_get_val_u8(ctx, kid);  return true;
        case GGUF_TYPE_UINT16: out_val = gguf_get_val_u16(ctx, kid); return true;
        case GGUF_TYPE_UINT32: out_val = gguf_get_val_u32(ctx, kid); return true;
        case GGUF_TYPE_UINT64: out_val = gguf_get_val_u64(ctx, kid); return true;
        case GGUF_TYPE_INT8: {
            const std::int8_t v = gguf_get_val_i8(ctx, kid);
            if (v < 0) { out_error = std::string("negative GGUF metadata value for ") + key; return false; }
            out_val = static_cast<std::uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_INT16: {
            const std::int16_t v = gguf_get_val_i16(ctx, kid);
            if (v < 0) { out_error = std::string("negative GGUF metadata value for ") + key; return false; }
            out_val = static_cast<std::uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_INT32: {
            const std::int32_t v = gguf_get_val_i32(ctx, kid);
            if (v < 0) { out_error = std::string("negative GGUF metadata value for ") + key; return false; }
            out_val = static_cast<std::uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_INT64: {
            const std::int64_t v = gguf_get_val_i64(ctx, kid);
            if (v < 0) { out_error = std::string("negative GGUF metadata value for ") + key; return false; }
            out_val = static_cast<std::uint64_t>(v);
            return true;
        }
        default:
            out_error = std::string("invalid non-integer GGUF metadata type for ") + key;
            return false;
    }
}

bool gguf_read_u32_strict(const gguf_context * ctx,
                          const char * key,
                          bool & out_found,
                          std::uint32_t & out_val,
                          std::string & out_error) {
    out_found = false;
    out_val = 0u;
    std::uint64_t v = 0ULL;
    if (!gguf_read_u64_strict(ctx, key, out_found, v, out_error)) {
        return false;
    }
    if (!out_found) {
        return true;
    }
    if (v > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
        out_error = std::string("uint32 overflow in GGUF metadata value for ") + key;
        return false;
    }
    out_val = static_cast<std::uint32_t>(v);
    return true;
}

bool gguf_read_bool_strict(const gguf_context * ctx,
                           const char * key,
                           bool & out_found,
                           bool & out_val,
                           std::string & out_error) {
    out_found = false;
    out_val = false;
    const std::int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return true;
    }
    out_found = true;
    if (gguf_get_kv_type(ctx, kid) != GGUF_TYPE_BOOL) {
        out_error = std::string("invalid non-bool GGUF metadata type for ") + key;
        return false;
    }
    out_val = gguf_get_val_bool(ctx, kid);
    return true;
}

// Engine-identical 32-bit integer array element decoder (matches llama_model_loader::get_key_or_arr<uint32_t>):
// strictly accepts ONLY GGUF_TYPE_UINT32 and GGUF_TYPE_INT32 (rejecting negative values and other widths)
// and decodes via std::memcpy to avoid unaligned pointer dereference UB.
bool gguf_decode_int_array_elem_u32(gguf_type at,
                                    const void * data,
                                    std::size_t idx,
                                    const char * key,
                                    std::uint32_t & out_val,
                                    std::string & out_error) {
    const auto * bytes = static_cast<const char *>(data);
    switch (at) {
        case GGUF_TYPE_UINT32: {
            std::uint32_t v = 0u;
            std::memcpy(&v, bytes + idx * sizeof(v), sizeof(v));
            out_val = v;
            return true;
        }
        case GGUF_TYPE_INT32: {
            std::int32_t v = 0;
            std::memcpy(&v, bytes + idx * sizeof(v), sizeof(v));
            if (v < 0) {
                out_error = std::string("negative integer in GGUF array metadata for ") + key;
                return false;
            }
            out_val = static_cast<std::uint32_t>(v);
            return true;
        }
        default:
            out_error = std::string("invalid GGUF array element type (expected uint32/int32) for ") + key;
            return false;
    }
}

bool gguf_read_u32_or_array_strict(const gguf_context * ctx,
                                   const char * key,
                                   std::uint32_t expected_len,
                                   bool & out_found,
                                   std::vector<std::uint32_t> & out_per_layer,
                                   std::string & out_error) {
    out_found = false;
    out_per_layer.clear();
    const std::int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return true;
    }
    out_found = true;
    const gguf_type kt = gguf_get_kv_type(ctx, kid);
    if (kt == GGUF_TYPE_ARRAY) {
        const std::size_t n = gguf_get_arr_n(ctx, kid);
        const gguf_type at = gguf_get_arr_type(ctx, kid);
        // MUST validate array element type BEFORE calling gguf_get_arr_data() (which aborts on GGUF_TYPE_STRING).
        if (at != GGUF_TYPE_UINT32 && at != GGUF_TYPE_INT32) {
            out_error = std::string("invalid GGUF array element type (expected uint32/int32) for ") + key;
            return false;
        }
        if (n == 0u || (expected_len > 0u && n != expected_len)) {
            out_error = std::string("GGUF array length mismatch for ") + key +
                        " (got " + std::to_string(n) +
                        ", expected " + std::to_string(expected_len) + ")";
            return false;
        }
        if (n > kMaxLlamaLayers) {
            out_error = std::string("GGUF array length exceeds maximum layers for ") + key;
            return false;
        }
        const void * data = gguf_get_arr_data(ctx, kid);
        if (!data) {
            out_error = std::string("null GGUF array metadata for ") + key;
            return false;
        }
        std::vector<std::uint32_t> raw(n, 0u);
        for (std::size_t i = 0u; i < n; ++i) {
            if (!gguf_decode_int_array_elem_u32(at, data, i, key, raw[i], out_error)) {
                return false;
            }
        }
        out_per_layer = std::move(raw);
        return true;
    }
    bool scalar_found = false;
    std::uint32_t scalar = 0u;
    if (!gguf_read_u32_strict(ctx, key, scalar_found, scalar, out_error)) {
        return false;
    }
    const std::uint32_t cnt = (expected_len > 0u) ? expected_len : 1u;
    out_per_layer.assign(cnt, scalar);
    return true;
}

bool gguf_read_bool_or_array_strict(const gguf_context * ctx,
                                    const char * key,
                                    std::uint32_t expected_len,
                                    bool & out_found,
                                    std::vector<bool> & out_per_layer,
                                    std::string & out_error,
                                    bool allow_int_pattern = false,
                                    std::uint32_t n_trunk_for_pattern = 0u) {
    out_found = false;
    out_per_layer.clear();
    const std::int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return true;
    }
    out_found = true;
    const gguf_type kt = gguf_get_kv_type(ctx, kid);
    if (kt == GGUF_TYPE_ARRAY) {
        const std::size_t n = gguf_get_arr_n(ctx, kid);
        const gguf_type at = gguf_get_arr_type(ctx, kid);
        // MUST validate array element type BEFORE calling gguf_get_arr_data() (aborts on string arrays).
        const bool is_bool_arr = (at == GGUF_TYPE_BOOL);
        const bool is_int_arr  = (at == GGUF_TYPE_UINT32 || at == GGUF_TYPE_INT32);
        if (!is_bool_arr && !is_int_arr) {
            out_error = std::string("invalid non-bool/int GGUF array element type for ") + key;
            return false;
        }
        if (n == 0u || (expected_len > 0u && n != expected_len)) {
            out_error = std::string("GGUF bool array length mismatch for ") + key +
                        " (got " + std::to_string(n) +
                        ", expected " + std::to_string(expected_len) + ")";
            return false;
        }
        if (n > kMaxLlamaLayers) {
            out_error = std::string("GGUF bool array length exceeds maximum layers for ") + key;
            return false;
        }
        const void * data = gguf_get_arr_data(ctx, kid);
        if (!data) {
            out_error = std::string("null GGUF bool array metadata for ") + key;
            return false;
        }
        out_per_layer.resize(n, false);
        if (is_bool_arr) {
            const auto * bytes = static_cast<const std::int8_t *>(data);
            for (std::size_t i = 0u; i < n; ++i) {
                out_per_layer[i] = (bytes[i] != 0);
            }
        } else if (at == GGUF_TYPE_UINT32) {
            const auto * raw = static_cast<const unsigned char *>(data);
            for (std::size_t i = 0u; i < n; ++i) {
                std::uint32_t v = 0u;
                std::memcpy(&v, raw + i * sizeof(std::uint32_t), sizeof(std::uint32_t));
                out_per_layer[i] = (v != 0u);
            }
        } else {
            const auto * raw = static_cast<const unsigned char *>(data);
            for (std::size_t i = 0u; i < n; ++i) {
                std::int32_t v = 0;
                std::memcpy(&v, raw + i * sizeof(std::int32_t), sizeof(std::int32_t));
                if (v < 0) {
                    out_error = std::string("negative integer flag in GGUF array for ") + key;
                    return false;
                }
                out_per_layer[i] = (v != 0);
            }
        }
        return true;
    }
    if (allow_int_pattern && (kt == GGUF_TYPE_UINT32 || kt == GGUF_TYPE_INT32 || kt == GGUF_TYPE_UINT64 || kt == GGUF_TYPE_INT64)) {
        bool pat_found = false;
        std::uint64_t n_pattern_u64 = 0ULL;
        if (!gguf_read_u64_strict(ctx, key, pat_found, n_pattern_u64, out_error)) {
            return false;
        }
        if (n_pattern_u64 > std::numeric_limits<std::uint32_t>::max()) {
            out_error = std::string("integer pattern overflow for ") + key;
            return false;
        }
        const std::uint32_t n_pattern = static_cast<std::uint32_t>(n_pattern_u64);
        const std::uint32_t cnt = (expected_len > 0u) ? expected_len : 1u;
        const std::uint32_t n_trunk = (n_trunk_for_pattern > 0u) ? std::min(n_trunk_for_pattern, cnt) : cnt;
        out_per_layer.assign(cnt, false);
        // Match llama_hparams::set_swa_pattern(n_pattern, /*dense_first=*/false):
        // trunk layers with (il % n_pattern < n_pattern - 1) are SWA; NextN layers are never SWA.
        for (std::uint32_t il = 0u; il < n_trunk; ++il) {
            out_per_layer[il] = (n_pattern == 0u) || ((il % n_pattern) < (n_pattern - 1u));
        }
        return true;
    }
    bool scalar_found = false;
    bool scalar = false;
    if (!gguf_read_bool_strict(ctx, key, scalar_found, scalar, out_error)) {
        return false;
    }
    const std::uint32_t cnt = (expected_len > 0u) ? expected_len : 1u;
    out_per_layer.assign(cnt, scalar);
    return true;
}

bool gguf_read_u32_list_strict(const gguf_context * ctx,
                               const char * key,
                               bool & out_found,
                               std::vector<std::uint32_t> & out_vals,
                               std::string & out_error) {
    out_found = false;
    out_vals.clear();
    const std::int64_t kid = gguf_find_key(ctx, key);
    if (kid < 0) {
        return true;
    }
    out_found = true;
    const gguf_type kt = gguf_get_kv_type(ctx, kid);
    if (kt == GGUF_TYPE_ARRAY) {
        const std::size_t n = gguf_get_arr_n(ctx, kid);
        const gguf_type at = gguf_get_arr_type(ctx, kid);
        // MUST validate array element type BEFORE calling gguf_get_arr_data() (aborts on string arrays).
        if (at != GGUF_TYPE_UINT32 && at != GGUF_TYPE_INT32) {
            out_error = std::string("invalid GGUF array element type (expected uint32/int32) for ") + key;
            return false;
        }
        if (n == 0u) {
            return true;
        }
        if (n > kMaxLlamaLayers) {
            out_error = std::string("GGUF list length exceeds maximum layers for ") + key;
            return false;
        }
        const void * data = gguf_get_arr_data(ctx, kid);
        if (!data) {
            out_error = std::string("null GGUF array data for ") + key;
            return false;
        }
        out_vals.resize(n, 0u);
        for (std::size_t i = 0u; i < n; ++i) {
            if (!gguf_decode_int_array_elem_u32(at, data, i, key, out_vals[i], out_error)) {
                return false;
            }
        }
        return true;
    }
    bool scalar_found = false;
    std::uint32_t scalar = 0u;
    if (!gguf_read_u32_strict(ctx, key, scalar_found, scalar, out_error)) {
        return false;
    }
    out_vals.push_back(scalar);
    return true;
}

bool parse_split_gguf_filename(const std::string & path,
                               std::string & out_prefix,
                               std::uint32_t & out_shard_1based,
                               std::uint32_t & out_total_shards) {
    // Expects "<prefix>-NNNNN-of-MMMMM.gguf" (5-digit shard index and count).
    constexpr std::string_view kSuffix = ".gguf";
    constexpr std::size_t kPatternLen = 1u + 5u + 4u + 5u + 5u; // "-NNNNN-of-MMMMM.gguf" = 20 chars
    if (path.size() <= kPatternLen) {
        return false;
    }
    const std::size_t base = path.size() - kPatternLen;
    if (path[base] != '-' ||
        path.compare(base + 6u, 4u, "-of-") != 0 ||
        path.compare(base + 15u, kSuffix.size(), kSuffix) != 0) {
        return false;
    }
    auto parse_5digits = [&](std::size_t pos, std::uint32_t & out) -> bool {
        std::uint32_t v = 0u;
        for (std::size_t i = 0u; i < 5u; ++i) {
            const char c = path[pos + i];
            if (c < '0' || c > '9') return false;
            v = v * 10u + static_cast<std::uint32_t>(c - '0');
        }
        out = v;
        return true;
    };
    if (!parse_5digits(base + 1u, out_shard_1based) ||
        !parse_5digits(base + 10u, out_total_shards)) {
        return false;
    }
    if (out_total_shards == 0u || out_shard_1based == 0u || out_shard_1based > out_total_shards) {
        return false;
    }
    out_prefix = path.substr(0u, base);
    return !out_prefix.empty();
}

std::string format_split_gguf_path(const std::string & prefix,
                                   std::uint32_t shard_0based,
                                   std::uint32_t split_count) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "-%05u-of-%05u.gguf",
                  static_cast<unsigned>(shard_0based + 1u),
                  static_cast<unsigned>(split_count));
    return prefix + buf;
}

bool tensor_name_is_expert(std::string_view name) noexcept {
    return name.find("_exps.") != std::string_view::npos ||
           name.find("_exps_") != std::string_view::npos ||
           name.find(".experts.") != std::string_view::npos ||
           name.find("ffn_gate_exps") != std::string_view::npos ||
           name.find("ffn_up_exps") != std::string_view::npos ||
           name.find("ffn_down_exps") != std::string_view::npos ||
           name.find("ffn_gate_up_exps") != std::string_view::npos;
}

template <typename T>
std::string to_str_classic(const T & v) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << v;
    return oss.str();
}

} // namespace

// ============================================================================
// Cold-CPU quant support table & per-device residency decision
// ============================================================================

bool cold_cpu_expert_types_supported(std::uint64_t expert_quant_mask) noexcept {
    if (expert_quant_mask == 0ULL) {
        return true;
    }
    const std::uint64_t unsupported_mask =
        quant_type_dense_bit(GGML_TYPE_Q8_1) |
        quant_type_dense_bit(GGML_TYPE_Q8_K) |
        quant_type_dense_bit(GGML_TYPE_I8)   |
        quant_type_dense_bit(GGML_TYPE_I16)  |
        quant_type_dense_bit(GGML_TYPE_I32)  |
        quant_type_dense_bit(GGML_TYPE_I64)  |
        quant_type_dense_bit(GGML_TYPE_F64)  |
        kUnknownQuantTypeBit;
    return (expert_quant_mask & unsupported_mask) == 0ULL;
}

bool is_cold_cpu_expert_type_supported(ggml_type type) noexcept {
    if (type < 0 || type >= GGML_TYPE_COUNT) {
        return false;
    }
    const std::uint64_t bit = quant_type_dense_bit(type);
    if (bit == 0ULL) {
        return false;
    }
    return cold_cpu_expert_types_supported(bit);
}

ColdCpuQuantParityReport verify_cold_cpu_quant_table(
    bool (*runtime_cpu_predicate)(ggml_type) noexcept) {
    ColdCpuQuantParityReport rep{};
    if (!runtime_cpu_predicate) {
        rep.all_matched = false;
        rep.mismatches.push_back("null runtime_cpu_predicate");
        return rep;
    }
    for (int t = 0; t < static_cast<int>(GGML_TYPE_COUNT); ++t) {
        const auto gt = static_cast<ggml_type>(t);
        const bool static_ok = is_cold_cpu_expert_type_supported(gt);
        const bool runtime_ok = runtime_cpu_predicate(gt);
        ++rep.types_checked;
        if (static_ok != runtime_ok) {
            rep.all_matched = false;
            const char * tname = ggml_type_name(gt);
            std::ostringstream oss;
            oss.imbue(std::locale::classic());
            oss << "ggml_type(" << t << ":" << (tname ? tname : "unknown")
                << "): static_table=" << (static_ok ? "true" : "false")
                << " runtime_ggml_cpu=" << (runtime_ok ? "true" : "false");
            rep.mismatches.push_back(oss.str());
        }
    }
    return rep;
}

ColdCpuDecision evaluate_cold_cpu_per_device(
    HeteroColdCpuMode mode,
    EnvClass env_class,
    bool has_usable_hs,
    bool model_traits_ok,
    bool quant_types_ok,
    std::size_t n_slots,
    double fallback_global_coverage,
    bool is_uma_or_cpu,
    bool is_paged_moe,
    const std::vector<PerDeviceResidencyFacts> & per_device) {
    ColdCpuDecision dec{};
    dec.per_device_active.assign(per_device.size(), false);
    if (mode == HeteroColdCpuMode::off) {
        dec.reason = "disabled";
        return dec;
    }
    if (!is_paged_moe || is_uma_or_cpu || !has_usable_hs) {
        dec.reason = "pruned_non_paged_uma_or_no_hs";
        return dec;
    }
    if (!model_traits_ok || !quant_types_ok) {
        dec.reason = !quant_types_ok ? "unsupported_expert_quant_type" : "model_traits_incompatible";
        return dec;
    }
    if (mode == HeteroColdCpuMode::always_on) {
        if (per_device.empty()) {
            dec.any_active = true;
            dec.reason = "explicit_always_on";
            return dec;
        }
        for (std::size_t i = 0u; i < per_device.size(); ++i) {
            if (!per_device[i].is_uma && per_device[i].has_paged_layers) {
                dec.per_device_active[i] = true;
                dec.any_active = true;
            }
        }
        dec.reason = dec.any_active ? "explicit_always_on" : "pruned_no_paged_discrete_device";
        return dec;
    }

    // auto_select mode: Type C discrete GPU with per-device residency below 25% (single slot) or 55% (multi-slot).
    const double thresh = (n_slots > 1u) ? 0.55 : 0.25;
    if (per_device.empty()) {
        dec.any_active = (env_class == EnvClass::type_c) && (fallback_global_coverage < thresh);
        dec.reason = dec.any_active ? "auto_type_c_below_threshold" : "auto_above_threshold_or_non_type_c";
        return dec;
    }
    if (env_class != EnvClass::type_c) {
        dec.reason = "auto_above_threshold_or_non_type_c";
        return dec;
    }
    for (std::size_t i = 0u; i < per_device.size(); ++i) {
        const auto & d = per_device[i];
        const double ratio = (d.owned_experts > 0u)
            ? (static_cast<double>(d.vram_slots) / static_cast<double>(d.owned_experts))
            : 1.0;
        if (!d.is_uma && d.has_paged_layers && ratio < thresh) {
            dec.per_device_active[i] = true;
            dec.any_active = true;
        }
    }
    dec.reason = dec.any_active ? "auto_type_c_below_threshold" : "auto_above_threshold_or_non_type_c";
    return dec;
}

// ============================================================================
// Architecture NextN MTP capability table & strict GGUF multi-shard pre-load probe
// ============================================================================

bool arch_supports_mtp_graph_for_tag(std::string_view arch_name, std::uint32_t n_layer_nextn) noexcept {
    if (arch_name.empty() || n_layer_nextn == 0u) {
        return false;
    }
    static constexpr std::string_view kMultiBlockMtpArchs[] = {
        "hy_v3",
        "mimo2",
        "step35",
    };
    for (const auto a : kMultiBlockMtpArchs) {
        if (arch_name == a) {
            return true;
        }
    }
    if (n_layer_nextn != 1u) {
        return false;
    }
    static constexpr std::string_view kSingleBlockMtpArchs[] = {
        "bailingmoe3",
        "cohere2moe",
        "deepseek2",
        "deepseek32",
        "deepseek4",
        "glm-dsa",
        "glm4moe",
        "glm5-next",
        "mellum",
        "nemotron_h_moe",
        "qwen35",
        "qwen35moe",
        "qwen3next",
        "qwen4exp",
        "xing4_0",
    };
    for (const auto a : kSingleBlockMtpArchs) {
        if (arch_name == a) {
            return true;
        }
    }
    return false;
}

PreLoadModelProbeResult probe_gguf_model_preload_strict(const std::string & model_path) {
    PreLoadModelProbeResult res{};
    if (model_path.empty()) {
        res.error = "model path is empty";
        return res;
    }

    auto open_gguf = [](const std::string & p) {
        gguf_init_params gp{};
        gp.no_alloc = true;
        gp.ctx = nullptr;
        return std::unique_ptr<gguf_context, decltype(&gguf_free)>(
            gguf_init_from_file(p.c_str(), gp), &gguf_free);
    };

    auto g0 = open_gguf(model_path);
    if (!g0) {
        res.error = "failed to open or parse GGUF file: " + model_path;
        return res;
    }

    // 1. Validate split.count & split.no strictly before discovering sibling shards.
    bool has_split_count = false;
    bool has_split_no = false;
    std::uint64_t split_count_u64 = 1ULL;
    std::uint64_t split_no_u64 = 0ULL;
    if (!gguf_read_u64_strict(g0.get(), "split.count", has_split_count, split_count_u64, res.error) ||
        !gguf_read_u64_strict(g0.get(), "split.no", has_split_no, split_no_u64, res.error)) {
        return res;
    }
    if (!has_split_count && has_split_no) {
        res.error = "corrupt split GGUF metadata: split.no present without split.count";
        return res;
    }
    std::uint32_t split_count = 1u;
    std::uint32_t primary_split_no = 0u;
    if (has_split_count) {
        if (split_count_u64 == 0ULL || split_count_u64 > kMaxGgufSplitCount) {
            res.error = "invalid GGUF split.count=" + std::to_string(split_count_u64);
            return res;
        }
        split_count = static_cast<std::uint32_t>(split_count_u64);
        if (has_split_no) {
            if (split_no_u64 >= split_count_u64) {
                res.error = "invalid GGUF split.no=" + std::to_string(split_no_u64) +
                            " >= split.count=" + std::to_string(split_count_u64);
                return res;
            }
            primary_split_no = static_cast<std::uint32_t>(split_no_u64);
        } else if (split_count > 1u) {
            res.error = "multi-shard GGUF missing split.no metadata";
            return res;
        }
    }
    res.split_count = split_count;

    // 2. Build ordered shard list [0 .. split_count - 1] and open all shards strictly.
    std::vector<std::string> shard_paths;
    std::vector<std::unique_ptr<gguf_context, decltype(&gguf_free)>> shard_ctxs;
    if (split_count == 1u) {
        shard_paths.push_back(model_path);
        shard_ctxs.push_back(std::move(g0));
    } else {
        std::string prefix;
        std::uint32_t fname_idx_1based = 0u;
        std::uint32_t fname_total = 0u;
        if (!parse_split_gguf_filename(model_path, prefix, fname_idx_1based, fname_total)) {
            res.error = "multi-shard GGUF filename does not match -NNNNN-of-MMMMM.gguf: " + model_path;
            return res;
        }
        if (fname_total != split_count) {
            res.error = "multi-shard GGUF filename total (" + std::to_string(fname_total) +
                        ") does not match metadata split.count (" + std::to_string(split_count) + ")";
            return res;
        }
        if (fname_idx_1based != primary_split_no + 1u) {
            res.error = "multi-shard GGUF filename shard number (" + std::to_string(fname_idx_1based) +
                        ") does not match metadata split.no+1 (" + std::to_string(primary_split_no + 1u) + ")";
            return res;
        }

        shard_paths.reserve(split_count);
        shard_ctxs.reserve(split_count);
        std::set<std::uint32_t> seen_split_nos;
        for (std::uint32_t idx = 0u; idx < split_count; ++idx) {
            const std::string sp = format_split_gguf_path(prefix, idx, split_count);
            auto gi = (idx == primary_split_no) ? std::move(g0) : open_gguf(sp);
            if (!gi) {
                res.error = "missing or corrupt GGUF shard " + std::to_string(idx + 1u) +
                            "/" + std::to_string(split_count) + ": " + sp;
                return res;
            }
            bool sc_found = false;
            bool sn_found = false;
            std::uint64_t sc_val = 0ULL;
            std::uint64_t sn_val = 0ULL;
            if (!gguf_read_u64_strict(gi.get(), "split.count", sc_found, sc_val, res.error) ||
                !gguf_read_u64_strict(gi.get(), "split.no", sn_found, sn_val, res.error)) {
                return res;
            }
            if (!sc_found || sc_val != split_count || !sn_found || sn_val != idx) {
                res.error = "inconsistent shard metadata in " + sp +
                            " (expected split.no=" + std::to_string(idx) +
                            ", split.count=" + std::to_string(split_count) + ")";
                return res;
            }
            if (!seen_split_nos.insert(static_cast<std::uint32_t>(sn_val)).second) {
                res.error = "duplicate split.no=" + std::to_string(sn_val) + " across GGUF shards";
                return res;
            }
            shard_paths.push_back(sp);
            shard_ctxs.push_back(std::move(gi));
        }
    }

    // 3. Parse architecture and hyperparameters from shard 0 (authoritative metadata shard).
    const gguf_context * meta_ctx = shard_ctxs[0].get();
    const std::int64_t arch_kid = gguf_find_key(meta_ctx, "general.architecture");
    if (arch_kid < 0 || gguf_get_kv_type(meta_ctx, arch_kid) != GGUF_TYPE_STRING) {
        res.error = "GGUF metadata missing required string key general.architecture";
        return res;
    }
    const char * arch_cstr = gguf_get_val_str(meta_ctx, arch_kid);
    if (!arch_cstr || !*arch_cstr) {
        res.error = "GGUF metadata has empty general.architecture";
        return res;
    }
    const std::string arch(arch_cstr);

    auto read_arch_u32 = [&](const char * suffix, bool & out_found, std::uint32_t & out_v) -> bool {
        const std::string full = arch + "." + suffix;
        std::string err;
        if (!gguf_read_u32_strict(meta_ctx, full.c_str(), out_found, out_v, err)) {
            res.error = err;
            return false;
        }
        return true;
    };
    auto read_arch_bool = [&](const char * suffix, bool & out_found, bool & out_v) -> bool {
        const std::string full = arch + "." + suffix;
        std::string err;
        if (!gguf_read_bool_strict(meta_ctx, full.c_str(), out_found, out_v, err)) {
            res.error = err;
            return false;
        }
        return true;
    };

    EngineModelFactsInput ef{};
    ef.gguf_arch_tag = arch;

    bool has_block_count = false;
    bool has_embd = false;
    bool has_expert = false;
    bool has_expert_groups = false;
    bool has_nextn = false;
    bool has_kv_lora_rank = false;
    bool has_key_len_mla = false;
    bool has_val_len_mla = false;
    bool has_kda_head_dim = false;
    bool has_ctx_train = false;
    bool has_swa_window = false;
    bool has_full_attn_interval = false;
    bool has_shortconv_l_cache = false;
    bool has_attn_res_block_size = false;
    bool has_hc_count = false;
    bool has_idx_heads = false;
    bool has_idx_key_len = false;
    bool has_idx_top_k = false;
    bool has_ssm_conv_kernel = false;
    bool has_ssm_state_size = false;
    bool has_ssm_group_count = false;
    bool has_ssm_time_step_rank = false;
    bool has_ssm_inner_size = false;
    bool has_ple_ngram_size = false;
    bool has_ple_heads_per_ngram = false;
    bool has_ple_conv_kernel = false;
    bool has_embd_per_layer = false;
    bool has_engram_pad = false;
    bool has_loop_start = false;
    bool has_loop_end = false;
    bool has_loop_count = false;
    bool has_loop_gate_rank = false;
    bool has_loop_varying = false;

    std::uint32_t n_blocks_raw = 0u;
    std::uint32_t n_embd = 0u;
    std::uint32_t n_expert = 0u;
    std::uint32_t n_expert_groups = 0u;
    std::uint32_t n_layer_nextn = 0u;
    std::uint32_t kv_lora_rank = 0u;
    std::uint32_t key_len_mla = 0u;
    std::uint32_t val_len_mla = 0u;
    std::uint32_t kda_head_dim = 0u;
    std::uint32_t n_ctx_train = 0u;
    std::uint32_t swa_window = 0u;
    std::uint32_t full_attn_interval = 0u;
    std::uint32_t shortconv_l_cache = 0u;
    std::uint32_t attn_res_block_size = 0u;
    std::uint32_t n_hyper_connections = 0u;
    std::uint32_t idx_head_count = 0u;
    std::uint32_t idx_key_length = 0u;
    std::uint32_t idx_top_k = 0u;
    std::uint32_t ssm_conv_kernel = 0u;
    std::uint32_t ssm_state_size = 0u;
    std::uint32_t ssm_group_count = 0u;
    std::uint32_t ssm_time_step_rank = 0u;
    std::uint32_t ssm_inner_size = 0u;
    std::uint32_t ple_ngram_size = 0u;
    std::uint32_t ple_heads_per_ngram = 0u;
    std::uint32_t ple_conv_kernel = 0u;
    std::uint32_t embd_per_layer = 0u;
    std::uint32_t engram_pad_token_id = 0u;
    std::uint32_t loop_start = 0u;
    std::uint32_t loop_end = 0u;
    std::uint32_t loop_count = 0u;
    std::uint32_t loop_gate_rank = 0u;
    bool          loop_varying = false;

    if (!read_arch_u32("block_count", has_block_count, n_blocks_raw) ||
        !read_arch_u32("embedding_length", has_embd, n_embd) ||
        !read_arch_u32("expert_count", has_expert, n_expert) ||
        !read_arch_u32("expert_group_count", has_expert_groups, n_expert_groups) ||
        !read_arch_u32("nextn_predict_layers", has_nextn, n_layer_nextn) ||
        !read_arch_u32("attention.kv_lora_rank", has_kv_lora_rank, kv_lora_rank) ||
        !read_arch_u32("attention.key_length_mla", has_key_len_mla, key_len_mla) ||
        !read_arch_u32("attention.value_length_mla", has_val_len_mla, val_len_mla) ||
        !read_arch_u32("kda.head_dim", has_kda_head_dim, kda_head_dim) ||
        !read_arch_u32("context_length", has_ctx_train, n_ctx_train) ||
        !read_arch_u32("attention.sliding_window", has_swa_window, swa_window) ||
        !read_arch_u32("full_attention_interval", has_full_attn_interval, full_attn_interval) ||
        !read_arch_u32("shortconv.l_cache", has_shortconv_l_cache, shortconv_l_cache) ||
        !read_arch_u32("attn_res.block_size", has_attn_res_block_size, attn_res_block_size) ||
        !read_arch_u32("hyper_connection.count", has_hc_count, n_hyper_connections) ||
        !read_arch_u32("attention.indexer.head_count", has_idx_heads, idx_head_count) ||
        !read_arch_u32("attention.indexer.key_length", has_idx_key_len, idx_key_length) ||
        !read_arch_u32("attention.indexer.top_k", has_idx_top_k, idx_top_k) ||
        !read_arch_u32("ssm.conv_kernel", has_ssm_conv_kernel, ssm_conv_kernel) ||
        !read_arch_u32("ssm.state_size", has_ssm_state_size, ssm_state_size) ||
        !read_arch_u32("ssm.group_count", has_ssm_group_count, ssm_group_count) ||
        !read_arch_u32("ssm.time_step_rank", has_ssm_time_step_rank, ssm_time_step_rank) ||
        !read_arch_u32("ssm.inner_size", has_ssm_inner_size, ssm_inner_size) ||
        !read_arch_u32("ple.ngram_size", has_ple_ngram_size, ple_ngram_size) ||
        !read_arch_u32("ple.heads_per_ngram", has_ple_heads_per_ngram, ple_heads_per_ngram) ||
        !read_arch_u32("ple.conv_kernel", has_ple_conv_kernel, ple_conv_kernel) ||
        !read_arch_u32("embedding_length_per_layer_input", has_embd_per_layer, embd_per_layer) ||
        !read_arch_u32("engram.pad_token_id", has_engram_pad, engram_pad_token_id) ||
        !read_arch_u32("loop.start", has_loop_start, loop_start) ||
        !read_arch_u32("loop.end", has_loop_end, loop_end) ||
        !read_arch_u32("loop.count", has_loop_count, loop_count) ||
        !read_arch_u32("loop.gate_rank", has_loop_gate_rank, loop_gate_rank) ||
        !read_arch_bool("loop.varying", has_loop_varying, loop_varying)) {
        return res;
    }

    // Optional vocab size from tokenizer.ggml.tokens array length or <arch>.vocab_size.
    if (const std::int64_t tok_kid = gguf_find_key(meta_ctx, "tokenizer.ggml.tokens");
        tok_kid >= 0 && gguf_get_kv_type(meta_ctx, tok_kid) == GGUF_TYPE_ARRAY) {
        res.n_vocab = static_cast<std::uint32_t>(
            std::min<std::size_t>(gguf_get_arr_n(meta_ctx, tok_kid), std::numeric_limits<std::uint32_t>::max()));
    } else {
        bool has_vsz = false;
        std::uint32_t vsz = 0u;
        if (!read_arch_u32("vocab_size", has_vsz, vsz)) {
            return res;
        }
        res.n_vocab = vsz;
    }
    res.n_ctx_train = n_ctx_train;

    // 4. Scan ALL tensors across ALL shards strictly with overflow checks & structural hints.
    std::uint64_t total_expert_bytes = 0ULL;
    std::uint64_t total_non_expert_bytes = 0ULL;
    std::uint64_t total_tensors_seen = 0ULL;
    std::uint64_t ple_static_table_bytes = 0ULL;
    bool has_gate_exps = false;
    bool has_up_exps = false;
    bool has_down_exps = false;
    bool has_expert_bias = false;
    bool has_nextn_tensors = false;
    bool has_bf16_down = false;
    bool has_dual_state_conv_tensors = false;
    bool has_ple_or_engram_table_tensor = false;
    std::int64_t max_blk_layer_seen = -1;
    std::set<std::uint32_t> blk_attn_layers_seen;
    std::set<std::uint32_t> blk_recr_layers_seen;
    std::set<std::uint32_t> blk_expert_layers_seen;
    std::map<std::uint32_t, std::uint64_t> blk_expert_bytes_by_idx;
    std::map<std::uint32_t, std::uint64_t> blk_non_expert_bytes_by_idx;
    std::uint64_t nextn_non_blk_expert_bytes = 0ULL;
    std::uint64_t nextn_non_blk_non_expert_bytes = 0ULL;
    std::set<ggml_type> exp_types_set;
    std::set<ggml_type> non_exp_types_set;

    for (std::size_t si = 0u; si < shard_ctxs.size(); ++si) {
        const gguf_context * sc = shard_ctxs[si].get();
        const std::int64_t nt = gguf_get_n_tensors(sc);
        if (nt < 0) {
            res.error = "negative tensor count in GGUF shard " + shard_paths[si];
            return res;
        }
        total_tensors_seen += static_cast<std::uint64_t>(nt);
        for (std::int64_t ti = 0; ti < nt; ++ti) {
            const char * tname_c = gguf_get_tensor_name(sc, ti);
            const std::string_view tname = tname_c ? std::string_view(tname_c) : std::string_view();
            const ggml_type tt = gguf_get_tensor_type(sc, ti);
            if (static_cast<int>(tt) < 0 || tt >= GGML_TYPE_COUNT) {
                res.error = "invalid ggml_type in GGUF tensor " + std::string(tname);
                return res;
            }
            const std::int64_t * ne = gguf_get_tensor_ne(sc, ti);
            if (ne) {
                std::uint64_t elems = 1ULL;
                for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                    if (ne[d] <= 0) {
                        res.error = "non-positive tensor dimension in GGUF tensor " + std::string(tname);
                        return res;
                    }
                    const std::uint64_t dim = static_cast<std::uint64_t>(ne[d]);
                    if (dim > 0ULL && elems > std::numeric_limits<std::uint64_t>::max() / dim) {
                        res.error = "tensor element count overflow in GGUF tensor " + std::string(tname);
                        return res;
                    }
                    elems *= dim;
                }
                const std::size_t blk_sz = ggml_blck_size(tt);
                if (blk_sz > 1u && (static_cast<std::uint64_t>(ne[0]) % blk_sz) != 0ULL) {
                    res.error = "unaligned quantized tensor ne[0] in GGUF tensor " + std::string(tname);
                    return res;
                }
                const std::uint64_t type_sz = ggml_type_size(tt);
                const std::uint64_t nblocks = elems / std::max<std::uint64_t>(1ULL, blk_sz);
                if (type_sz > 0ULL && nblocks > std::numeric_limits<std::uint64_t>::max() / type_sz) {
                    res.error = "tensor byte size overflow in GGUF tensor " + std::string(tname);
                    return res;
                }
            }

            const std::uint64_t tbytes = static_cast<std::uint64_t>(gguf_get_tensor_size(sc, ti));
            const bool is_exp = tensor_name_is_expert(tname);
            bool parsed_blk_layer = false;
            std::uint32_t parsed_blk_idx = 0u;
            if (tname.compare(0u, 4u, "blk.") == 0) {
                std::size_t p = 4u;
                std::uint64_t lid = 0ULL;
                bool any_digit = false;
                bool lid_overflow = false;
                constexpr std::uint64_t kMaxBlkLayerIndex = 1000000ULL;
                while (p < tname.size() && tname[p] >= '0' && tname[p] <= '9') {
                    any_digit = true;
                    const std::uint64_t d = static_cast<std::uint64_t>(tname[p] - '0');
                    if (lid > (kMaxBlkLayerIndex - d) / 10ULL) {
                        lid_overflow = true;
                    } else {
                        lid = lid * 10ULL + d;
                    }
                    ++p;
                }
                if (any_digit && p < tname.size() && tname[p] == '.') {
                    if (lid_overflow) {
                        res.error = "layer index overflow in GGUF tensor " + std::string(tname);
                        return res;
                    }
                    max_blk_layer_seen = std::max(max_blk_layer_seen, static_cast<std::int64_t>(lid));
                    const std::string_view suffix = tname.substr(p + 1u);
                    const std::uint32_t lid_u32 = static_cast<std::uint32_t>(lid);
                    parsed_blk_layer = true;
                    parsed_blk_idx = lid_u32;
                    if (is_exp) {
                        blk_expert_layers_seen.insert(lid_u32);
                        blk_expert_bytes_by_idx[lid_u32] = sat_add_u64(blk_expert_bytes_by_idx[lid_u32], tbytes);
                    } else {
                        blk_non_expert_bytes_by_idx[lid_u32] = sat_add_u64(blk_non_expert_bytes_by_idx[lid_u32], tbytes);
                    }
                    if (suffix.find("attn_q.") != std::string_view::npos ||
                        suffix.find("attn_k.") != std::string_view::npos ||
                        suffix.find("attn_kv_") != std::string_view::npos ||
                        suffix.find("attn_qkv.") != std::string_view::npos) {
                        blk_attn_layers_seen.insert(lid_u32);
                    }
                    if (suffix.find("ssm_") != std::string_view::npos ||
                        suffix.find("shortconv.") != std::string_view::npos) {
                        blk_recr_layers_seen.insert(lid_u32);
                    }
                    if (suffix.find("attn_k_conv") != std::string_view::npos ||
                        suffix.find("attn_v_conv") != std::string_view::npos ||
                        suffix.find("attn_post_conv") != std::string_view::npos ||
                        suffix.find("ffn_post_conv") != std::string_view::npos) {
                        has_dual_state_conv_tensors = true;
                        blk_recr_layers_seen.insert(lid_u32);
                    }
                }
            }
            if (!is_exp &&
                tname.find("nextn") == std::string_view::npos &&
                (tname.find("per_layer_token_embd") != std::string_view::npos ||
                 tname.find("ple_embd") != std::string_view::npos ||
                 tname.find("engram") != std::string_view::npos)) {
                has_ple_or_engram_table_tensor = true;
                ple_static_table_bytes = sat_add_u64(ple_static_table_bytes, tbytes);
            }
            if (tname.find("nextn") != std::string_view::npos) {
                has_nextn_tensors = true;
                if (!parsed_blk_layer) {
                    if (is_exp) {
                        nextn_non_blk_expert_bytes = sat_add_u64(nextn_non_blk_expert_bytes, tbytes);
                    } else {
                        nextn_non_blk_non_expert_bytes = sat_add_u64(nextn_non_blk_non_expert_bytes, tbytes);
                    }
                }
            }
            (void) parsed_blk_idx;
            if (is_exp) {
                if (!checked_add_u64(total_expert_bytes, tbytes, total_expert_bytes)) {
                    res.error = "total_expert_bytes overflowed uint64_t across GGUF shards";
                    return res;
                }
                exp_types_set.insert(tt);
                if (tname.find("ffn_gate_exps") != std::string_view::npos) has_gate_exps = true;
                if (tname.find("ffn_up_exps") != std::string_view::npos)   has_up_exps = true;
                if (tname.find("ffn_down_exps") != std::string_view::npos) {
                    has_down_exps = true;
                    if (tt == GGML_TYPE_BF16) has_bf16_down = true;
                }
                if (tname.find(".bias") != std::string_view::npos) has_expert_bias = true;
            } else {
                if (!checked_add_u64(total_non_expert_bytes, tbytes, total_non_expert_bytes)) {
                    res.error = "total_non_expert_bytes overflowed uint64_t across GGUF shards";
                    return res;
                }
                non_exp_types_set.insert(tt);
            }
        }
    }

    // Verify optional split.tensors.count if present on shard 0.
    {
        bool stc_found = false;
        std::uint64_t stc_val = 0ULL;
        if (!gguf_read_u64_strict(meta_ctx, "split.tensors.count", stc_found, stc_val, res.error)) {
            return res;
        }
        if (stc_found && stc_val > 0ULL && stc_val != total_tensors_seen) {
            res.error = "split.tensors.count (" + std::to_string(stc_val) +
                        ") does not match summed tensor count across shards (" +
                        std::to_string(total_tensors_seen) + ")";
            return res;
        }
    }

    std::uint64_t combined_weights = 0ULL;
    if (!checked_add_u64(total_expert_bytes, total_non_expert_bytes, combined_weights)) {
        res.error = "total model weight bytes overflowed uint64_t";
        return res;
    }

    if (n_blocks_raw == 0u && max_blk_layer_seen >= 0) {
        n_blocks_raw = static_cast<std::uint32_t>(max_blk_layer_seen + 1);
    }

    if (n_blocks_raw > kMaxLlamaLayers) {
        res.error = "invalid GGUF metadata: block_count (" + std::to_string(n_blocks_raw) +
                    ") exceeds maximum supported layers (" + std::to_string(kMaxLlamaLayers) + ")";
        return res;
    }

    if (n_blocks_raw > 0u && n_layer_nextn > n_blocks_raw) {
        res.error = "invalid GGUF metadata: nextn_predict_layers (" + std::to_string(n_layer_nextn) +
                    ") exceeds block_count (" + std::to_string(n_blocks_raw) + ")";
        return res;
    }

    if ((key_len_mla > 0u) != (val_len_mla > 0u)) {
        res.error = "invalid MLA GGUF metadata: attention.key_length_mla and attention.value_length_mla must both be set or both zero";
        return res;
    }
    (void) has_kv_lora_rank;
    (void) kv_lora_rank;
    (void) has_key_len_mla;
    (void) has_val_len_mla;

    // Split physical blocks strictly by role: trailing NextN draft blocks are excluded from trunk layer count.
    const std::uint32_t n_trunk_phys = (n_blocks_raw >= n_layer_nextn)
        ? (n_blocks_raw - n_layer_nextn)
        : 0u;

    // 5. Strict per-layer array metadata parsing matching engine get_key_or_arr() contract.
    std::vector<std::uint32_t> head_count_arr;
    std::vector<std::uint32_t> head_count_kv_arr;
    std::vector<std::uint32_t> key_len_arr;
    std::vector<std::uint32_t> val_len_arr;
    std::vector<std::uint32_t> key_len_swa_arr;
    std::vector<std::uint32_t> val_len_swa_arr;
    std::vector<std::uint32_t> expert_used_arr;
    std::vector<std::uint32_t> compress_ratios_arr;
    std::vector<bool>          recurrent_layers_arr;
    std::vector<bool>          swa_pattern_arr;
    std::vector<std::uint32_t> ple_layers_list;

    bool has_head_count = false;
    bool has_head_count_kv = false;
    bool has_key_len = false;
    bool has_val_len = false;
    bool has_key_len_swa = false;
    bool has_val_len_swa = false;
    bool has_expert_used = false;
    bool has_compress_ratios = false;
    bool has_recurrent_layers = false;
    bool has_swa_pattern = false;
    bool has_ple_layers = false;

    auto read_u32_arr = [&](const char * suffix, bool & found, std::vector<std::uint32_t> & out) -> bool {
        const std::string full = arch + "." + suffix;
        return gguf_read_u32_or_array_strict(
            meta_ctx, full.c_str(), n_blocks_raw, found, out, res.error);
    };
    auto read_bool_arr = [&](const char * suffix, bool & found, std::vector<bool> & out) -> bool {
        const std::string full = arch + "." + suffix;
        return gguf_read_bool_or_array_strict(
            meta_ctx, full.c_str(), n_blocks_raw, found, out, res.error);
    };

    if (!read_u32_arr("attention.head_count", has_head_count, head_count_arr) ||
        !read_u32_arr("attention.head_count_kv", has_head_count_kv, head_count_kv_arr) ||
        !read_u32_arr("attention.key_length", has_key_len, key_len_arr) ||
        !read_u32_arr("attention.value_length", has_val_len, val_len_arr) ||
        !read_u32_arr("attention.key_length_swa", has_key_len_swa, key_len_swa_arr) ||
        !read_u32_arr("attention.value_length_swa", has_val_len_swa, val_len_swa_arr) ||
        !read_u32_arr("expert_used_count", has_expert_used, expert_used_arr) ||
        !read_u32_arr("attention.compress_ratios", has_compress_ratios, compress_ratios_arr) ||
        !read_bool_arr("attention.recurrent_layers", has_recurrent_layers, recurrent_layers_arr) ||
        !gguf_read_bool_or_array_strict(meta_ctx, (arch + ".attention.sliding_window_pattern").c_str(),
                                        n_blocks_raw, has_swa_pattern, swa_pattern_arr, res.error,
                                        /*allow_int_pattern=*/true, n_trunk_phys) ||
        !gguf_read_u32_list_strict(meta_ctx, (arch + ".ple.layers").c_str(), has_ple_layers, ple_layers_list, res.error)) {
        return res;
    }

    // 6. Strict looped-transformer boundary validation & logical-to-physical slot expansion.
    const bool any_loop_key =
        has_loop_start || has_loop_end || has_loop_count || has_loop_gate_rank || has_loop_varying;
    const bool is_looped_arch = (arch == "inkling2_loop");
    const bool is_dual_conv_arch = (arch == "inkling2" || arch == "inkling2_loop");
    std::uint32_t n_trunk_logical = n_trunk_phys;
    std::vector<std::uint32_t> logical_to_physical;
    if (any_loop_key || is_looped_arch) {
        if (!has_loop_start || !has_loop_end || !has_loop_count || !has_loop_gate_rank) {
            res.error = "incomplete loop metadata: loop.start, loop.end, loop.count, and loop.gate_rank must all be present";
            return res;
        }
        const std::uint32_t min_passes = loop_varying ? 1u : 2u;
        if (n_trunk_phys == 0u ||
            loop_start == 0u ||
            loop_count < min_passes ||
            loop_start >= loop_end ||
            loop_end > n_trunk_phys ||
            loop_gate_rank == 0u ||
            n_layer_nextn > 0u) {
            res.error = "invalid looped-layer boundaries: start=" + std::to_string(loop_start) +
                        " end=" + std::to_string(loop_end) +
                        " count=" + std::to_string(loop_count) +
                        " gate_rank=" + std::to_string(loop_gate_rank) +
                        " nextn=" + std::to_string(n_layer_nextn) +
                        " physical_blocks=" + std::to_string(n_trunk_phys);
            return res;
        }
        if (has_attn_res_block_size && attn_res_block_size > 0u &&
            ((loop_start % attn_res_block_size) != 0u || (loop_end % attn_res_block_size) != 0u)) {
            res.error = "invalid looped-layer boundaries not aligned to attn_res.block_size=" +
                        std::to_string(attn_res_block_size);
            return res;
        }
        const std::uint64_t core_len = static_cast<std::uint64_t>(loop_end - loop_start);
        std::uint64_t extra_slots = 0ULL;
        std::uint64_t total_slots = 0ULL;
        if (!checked_mul_u64(static_cast<std::uint64_t>(loop_count - 1u), core_len, extra_slots) ||
            !checked_add_u64(static_cast<std::uint64_t>(n_trunk_phys), extra_slots, total_slots) ||
            total_slots == 0ULL || total_slots > kMaxLlamaLayers) {
            res.error = "looped-layer logical slot count out of range: " + std::to_string(total_slots);
            return res;
        }
        n_trunk_logical = static_cast<std::uint32_t>(total_slots);
        logical_to_physical.resize(n_trunk_logical, 0u);
        for (std::uint32_t il = 0u; il < n_trunk_logical; ++il) {
            logical_to_physical[il] = (il < n_trunk_phys)
                ? il
                : (loop_start + ((il - n_trunk_phys) % (loop_end - loop_start)));
        }
    }

    // Validate PLE layer indices strictly against block_count / logical trunk count.
    std::set<std::uint32_t> ple_layer_set;
    if (has_ple_layers) {
        const std::uint32_t max_ple_idx = std::max(n_blocks_raw, n_trunk_logical);
        for (std::uint32_t pl : ple_layers_list) {
            if (max_ple_idx > 0u && pl >= max_ple_idx) {
                res.error = "PLE layer index " + std::to_string(pl) +
                            " out of bounds (max=" + std::to_string(max_ple_idx) + ")";
                return res;
            }
            ple_layer_set.insert(pl);
        }
    }

    // Validate QSA compress ratios structurally if provided.
    std::uint32_t uniform_qsa_ratio = 0u;
    if (has_compress_ratios) {
        for (std::uint32_t r : compress_ratios_arr) {
            if (r == 0u) {
                continue;
            }
            if (r == 1u) {
                res.error = "invalid attention.compress_ratios entry 1 (must be 0 or > 1)";
                return res;
            }
            if (uniform_qsa_ratio != 0u && r != uniform_qsa_ratio) {
                res.error = "inconsistent attention.compress_ratios values (" +
                            std::to_string(uniform_qsa_ratio) + " vs " + std::to_string(r) + ")";
                return res;
            }
            uniform_qsa_ratio = r;
        }
        if (uniform_qsa_ratio > 1u && has_idx_top_k && idx_top_k > 0u &&
            (idx_top_k % uniform_qsa_ratio) != 0u) {
            res.error = "attention.indexer.top_k (" + std::to_string(idx_top_k) +
                        ") not divisible by compress_ratio (" + std::to_string(uniform_qsa_ratio) + ")";
            return res;
        }
    }

    // Helper lookups per physical block index.
    auto get_u32_at = [](const std::vector<std::uint32_t> & v, std::uint32_t idx, std::uint32_t def) -> std::uint32_t {
        if (v.empty()) return def;
        return (idx < v.size()) ? v[idx] : v.back();
    };
    auto get_bool_at = [](const std::vector<bool> & v, std::uint32_t idx, bool def) -> bool {
        if (v.empty()) return def;
        return (idx < v.size()) ? v[idx] : v.back();
    };

    const std::uint32_t n_expert_used = !expert_used_arr.empty()
        ? *std::max_element(expert_used_arr.begin(), expert_used_arr.end())
        : 0u;
    if (n_expert > 0u && has_expert_used && n_expert_used > n_expert) {
        res.error = "invalid GGUF metadata: expert_used_count (" + std::to_string(n_expert_used) +
                    ") exceeds expert_count (" + std::to_string(n_expert) + ")";
        return res;
    }
    if (is_dual_conv_arch && n_expert > 0u && (!has_expert_used || n_expert_used == 0u)) {
        res.error = "invalid GGUF metadata: MoE dual-conv architecture requires expert_used_count > 0";
        return res;
    }

    // Precompute recurrent / conv / KDA / PLE state sizes aligned with llama-hparams.cpp (checked overflow).
    const std::uint32_t hq_first = !head_count_arr.empty() ? head_count_arr.front() : 0u;
    std::uint32_t sconv_channels = 0u;
    if (has_shortconv_l_cache && shortconv_l_cache >= 2u && has_dual_state_conv_tensors) {
        std::uint64_t ch_max = 0ULL;
        for (std::uint32_t p = 0u; p < n_trunk_phys; ++p) {
            const std::uint32_t hq = get_u32_at(head_count_arr, p, 0u);
            const std::uint32_t hkv = has_head_count_kv ? get_u32_at(head_count_kv_arr, p, hq) : hq;
            std::uint32_t dk = has_key_len ? get_u32_at(key_len_arr, p, 0u) : 0u;
            if (!has_key_len && n_embd > 0u && hq > 0u) {
                dk = n_embd / hq;
            }
            std::uint64_t k_gqa = 0ULL;
            std::uint64_t t1 = 0ULL;
            std::uint64_t t2 = 0ULL;
            std::uint64_t ch = 0ULL;
            if (!checked_mul_u64(static_cast<std::uint64_t>(hkv), static_cast<std::uint64_t>(dk), k_gqa) ||
                !checked_mul_u64(2ULL, k_gqa, t1) ||
                !checked_mul_u64(2ULL, static_cast<std::uint64_t>(n_embd), t2) ||
                !checked_add_u64(t1, t2, ch)) {
                res.error = "shortconv dual-state channel size overflow";
                return res;
            }
            ch_max = std::max(ch_max, ch);
        }
        std::uint64_t sc_total = 0ULL;
        if (!checked_mul_u64(ch_max, static_cast<std::uint64_t>(shortconv_l_cache - 1u), sc_total) ||
            sc_total > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "shortconv dual-state channel size overflow";
            return res;
        }
        sconv_channels = static_cast<std::uint32_t>(ch_max);
    }

    // Compute exact per-sequence conv, recurrent, KDA, and PLE history element counts with strict overflow checks.
    std::uint32_t n_embd_r = 0u;
    std::uint32_t n_embd_s = 0u;
    if (sconv_channels > 0u && shortconv_l_cache >= 2u) {
        n_embd_r = sconv_channels * (shortconv_l_cache - 1u);
    } else if (has_shortconv_l_cache && shortconv_l_cache >= 2u && n_embd > 0u) {
        std::uint64_t sc64 = 0ULL;
        if (!checked_mul_u64(static_cast<std::uint64_t>(n_embd),
                             static_cast<std::uint64_t>(shortconv_l_cache - 1u), sc64) ||
            sc64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "shortconv state size uint32 overflow";
            return res;
        }
        n_embd_r = static_cast<std::uint32_t>(sc64);
    } else if (has_kda_head_dim && kda_head_dim > 0u && hq_first > 0u) {
        const std::uint64_t conv_hist = (ssm_conv_kernel > 0u) ? static_cast<std::uint64_t>(ssm_conv_kernel - 1u) : 3ULL;
        std::uint64_t d_inner = 0ULL;
        std::uint64_t r64 = 0ULL;
        std::uint64_t tmp = 0ULL;
        if (!checked_mul_u64(static_cast<std::uint64_t>(hq_first), static_cast<std::uint64_t>(kda_head_dim), d_inner) ||
            !checked_mul_u64(3ULL, conv_hist, tmp) ||
            !checked_mul_u64(tmp, d_inner, r64) ||
            r64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "KDA conv state size uint32 overflow";
            return res;
        }
        n_embd_r = static_cast<std::uint32_t>(r64);
    } else if (ssm_conv_kernel > 0u && (ssm_inner_size > 0u || (ssm_group_count > 0u && ssm_state_size > 0u))) {
        std::uint64_t gs = 0ULL;
        std::uint64_t two_gs = 0ULL;
        std::uint64_t ch = 0ULL;
        std::uint64_t r64 = 0ULL;
        if (!checked_mul_u64(ssm_group_count, ssm_state_size, gs) ||
            !checked_mul_u64(2ULL, gs, two_gs) ||
            !checked_add_u64(static_cast<std::uint64_t>(ssm_inner_size), two_gs, ch) ||
            !checked_mul_u64(static_cast<std::uint64_t>(ssm_conv_kernel - 1u), ch, r64) ||
            r64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "SSM conv state size uint32 overflow";
            return res;
        }
        n_embd_r = static_cast<std::uint32_t>(r64);
    }
    if (has_kda_head_dim && kda_head_dim > 0u && hq_first > 0u) {
        std::uint64_t kd2 = 0ULL;
        std::uint64_t s64 = 0ULL;
        if (!checked_mul_u64(kda_head_dim, kda_head_dim, kd2) ||
            !checked_mul_u64(kd2, hq_first, s64) ||
            s64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "KDA recurrent state size uint32 overflow";
            return res;
        }
        n_embd_s = static_cast<std::uint32_t>(s64);
    } else if (ssm_state_size > 0u && ssm_inner_size > 0u) {
        std::uint64_t s64 = 0ULL;
        if (!checked_mul_u64(ssm_state_size, ssm_inner_size, s64) ||
            s64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "SSM recurrent state size uint32 overflow";
            return res;
        }
        n_embd_s = static_cast<std::uint32_t>(s64);
    }
    std::uint32_t ple_n_heads = 0u;
    if (ple_ngram_size > 1u && ple_heads_per_ngram > 0u) {
        std::uint64_t ph64 = 0ULL;
        if (!checked_mul_u64(static_cast<std::uint64_t>(ple_ngram_size - 1u),
                             static_cast<std::uint64_t>(ple_heads_per_ngram), ph64) ||
            ph64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "PLE head count uint32 overflow";
            return res;
        }
        ple_n_heads = static_cast<std::uint32_t>(ph64);
    }
    std::uint32_t ple_conv_state = 0u;
    if (ple_n_heads > 0u && ple_conv_kernel > 1u && n_embd > 0u) {
        const std::uint64_t hc_mult = std::max<std::uint64_t>(1ULL, n_hyper_connections);
        std::uint64_t a = 0ULL;
        std::uint64_t b = 0ULL;
        std::uint64_t p64 = 0ULL;
        if (!checked_mul_u64(static_cast<std::uint64_t>(ple_conv_kernel - 1u), ple_ngram_size, a) ||
            !checked_mul_u64(hc_mult, n_embd, b) ||
            !checked_mul_u64(a, b, p64) ||
            p64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "PLE conv state size uint32 overflow";
            return res;
        }
        ple_conv_state = static_cast<std::uint32_t>(p64);
    }

    RecurrentStateParams rparams{};
    rparams.n_embd_r = n_embd_r;
    rparams.n_embd_s = n_embd_s;
    rparams.ssm_d_conv = (ssm_conv_kernel > 0u) ? ssm_conv_kernel : (has_kda_head_dim ? 4u : 0u);
    rparams.ssm_d_state = ssm_state_size;
    rparams.ssm_n_group = ssm_group_count;
    rparams.ssm_d_inner = ssm_inner_size;
    rparams.ssm_dt_rank = ssm_time_step_rank;
    rparams.kda_head_dim = kda_head_dim;
    rparams.n_head = hq_first;
    rparams.mem_size = 1u; // Per-seq unit cost stored in LayerResourceDescriptor.
    rparams.has_ple = !ple_layer_set.empty() || (ple_conv_state > 0u);
    rparams.ple_conv_state = ple_conv_state;
    rparams.ple_conv_kernel = ple_conv_kernel;
    rparams.ple_ngram_size = ple_ngram_size;
    const RecurrentLayerStateBreakdown recr_unit = compute_recurrent_layer_state_bytes(rparams);
    if (recr_unit.overflow) {
        res.error = "recurrent state size calculation overflowed uint64";
        return res;
    }
    res.base_recurrent_params = rparams;
    (void) embd_per_layer;

    // Derive representative K/V head dims matching llama-model.cpp: both K and V independently
    // default to n_embd / n_head() when unspecified.
    const std::uint32_t default_head_dim_rep = (n_embd > 0u && hq_first > 0u) ? (n_embd / hq_first) : 0u;
    const std::uint32_t head_dim_k_rep = !key_len_arr.empty() ? key_len_arr.front() : default_head_dim_rep;
    const std::uint32_t head_dim_v_rep = !val_len_arr.empty()
        ? val_len_arr.front()
        : ((default_head_dim_rep > 0u) ? default_head_dim_rep : head_dim_k_rep);

    ef.n_embd = n_embd;
    ef.n_vocab = res.n_vocab;
    ef.n_layer_logical = n_trunk_logical;
    ef.n_layer_physical = n_trunk_phys;
    ef.logical_to_physical_layer = std::move(logical_to_physical);
    ef.is_moe = (n_expert > 0u) || (total_expert_bytes > 0ULL);
    ef.n_expert = n_expert;
    ef.n_expert_used = n_expert_used;
    ef.n_expert_groups = n_expert_groups;
    if (ef.is_moe) {
        if (has_gate_exps && has_up_exps && has_down_exps) {
            ef.fallback_expert_layout = ExpertLayout::split_3role;
        } else if (has_up_exps && has_down_exps && !has_gate_exps) {
            ef.fallback_expert_layout = ExpertLayout::ungated_2role;
        } else {
            ef.fallback_expert_layout = ExpertLayout::split_3role;
        }
    }
    ef.ffn_activation = FfnActivation::StandardSilu;
    ef.has_expert_bias = has_expert_bias;
    ef.has_bf16_down_weight = has_bf16_down;
    {
        std::uint32_t trunk_moe_phys = 0u;
        for (std::uint32_t lid : blk_expert_layers_seen) {
            if (lid < n_trunk_phys) {
                ++trunk_moe_phys;
            }
        }
        ef.n_physical_moe_layers = trunk_moe_phys;
        std::uint64_t nextn_exp_w = nextn_non_blk_expert_bytes;
        std::uint64_t nextn_non_exp_w = nextn_non_blk_non_expert_bytes;
        for (const auto & kv : blk_expert_bytes_by_idx) {
            if (kv.first >= n_trunk_phys) {
                nextn_exp_w = sat_add_u64(nextn_exp_w, kv.second);
            }
        }
        for (const auto & kv : blk_non_expert_bytes_by_idx) {
            if (kv.first >= n_trunk_phys) {
                nextn_non_exp_w = sat_add_u64(nextn_non_exp_w, kv.second);
            }
        }
        ef.nextn_weight_bytes = sat_add_u64(nextn_exp_w, nextn_non_exp_w);
        // Keep trunk weight totals strictly disjoint from NextN draft weights to prevent
        // double-counting when built-in MTP is budgeted or phantom billing when MTP is disabled.
        ef.total_expert_bytes = (total_expert_bytes >= nextn_exp_w)
            ? (total_expert_bytes - nextn_exp_w)
            : 0ULL;
        ef.total_non_expert_bytes = (total_non_expert_bytes >= nextn_non_exp_w)
            ? (total_non_expert_bytes - nextn_non_exp_w)
            : 0ULL;
    }
    ef.n_hyper_connections = n_hyper_connections;
    ef.swa_window = swa_window;
    ef.qsa_compress_ratio = uniform_qsa_ratio;
    ef.indexer_top_k = idx_top_k;
    ef.indexer_head_count = idx_head_count;
    ef.indexer_head_dim = idx_key_length;
    std::uint32_t idx_kpool_row = 0u;
    if (idx_top_k > 0u && idx_head_count > 0u && idx_key_length > 0u) {
        if (arch == "glm5-next") {
            idx_kpool_row = 3u;
        } else if (uniform_qsa_ratio > 1u || arch == "qwen4exp") {
            idx_kpool_row = 2u;
        } else {
            idx_kpool_row = 1u;
        }
    }
    ef.indexer_kpool_row = idx_kpool_row;
    std::uint32_t idx_row_elems = 0u;
    if (idx_kpool_row > 0u) {
        std::uint64_t ir64 = 0ULL;
        if (!checked_mul_u64(static_cast<std::uint64_t>(idx_key_length),
                             static_cast<std::uint64_t>(idx_kpool_row), ir64) ||
            ir64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            res.error = "indexer cache row dimension uint32 overflow";
            return res;
        }
        idx_row_elems = static_cast<std::uint32_t>(ir64);
    }
    ef.ple_ngram_size = ple_ngram_size;
    ef.ple_static_table_bytes = ple_static_table_bytes;
    // Separate Host-resident PLE/Engram static lookup tables from GPU-resident trunk non-expert bytes
    // so discrete GPU VRAM budgeting never double-bills tables already reserved on Host RAM.
    if (has_ple_or_engram_table_tensor && ple_static_table_bytes > 0ULL) {
        ef.total_non_expert_bytes = sat_sub_u64(ef.total_non_expert_bytes, ple_static_table_bytes);
    }
    ef.ple_table_included_in_non_expert_bytes = false;
    ef.has_engram_or_ngram_table =
        has_ple_or_engram_table_tensor || has_engram_pad || !ple_layer_set.empty() ||
        (ple_ngram_size > 0u && ple_heads_per_ngram > 0u);
    ef.has_lazy_ple_table = has_ple_or_engram_table_tensor && (ple_static_table_bytes > 0ULL);

    const bool all_layers_dual_conv =
        has_shortconv_l_cache && shortconv_l_cache >= 2u && has_dual_state_conv_tensors;
    // Strict MLA K-only layout requires BOTH attention.key_length_mla > 0 and attention.value_length_mla > 0,
    // matching llama_hparams::is_mla().
    const bool mla_k_only = (key_len_mla > 0u && val_len_mla > 0u);
    bool layer_dim_overflow = false;
    std::string layer_shape_error;

    auto make_layer_info = [&](std::uint32_t logical_idx,
                               std::uint32_t phys_idx,
                               LayerRole role) -> EngineLayerKvInfo {
        EngineLayerKvInfo li{};
        li.role = role;
        li.physical_block_idx = phys_idx;
        li.has_physical_block_idx = true;

        const std::uint32_t hq = get_u32_at(head_count_arr, phys_idx, 0u);
        const std::uint32_t hkv = has_head_count_kv ? get_u32_at(head_count_kv_arr, phys_idx, hq) : hq;

        bool is_swa_l = false;
        if (has_swa_pattern) {
            is_swa_l = get_bool_at(swa_pattern_arr, phys_idx, false);
        } else if (swa_window > 0u) {
            if (has_full_attn_interval && full_attn_interval > 0u) {
                is_swa_l = (((phys_idx + 1u) % full_attn_interval) != 0u);
            } else {
                is_swa_l = true;
            }
        }

        bool is_recr_exclusive = false;
        if (has_recurrent_layers) {
            is_recr_exclusive = get_bool_at(recurrent_layers_arr, phys_idx, false);
        } else if (!all_layers_dual_conv &&
                   role == LayerRole::Trunk &&
                   has_full_attn_interval && full_attn_interval > 0u &&
                   swa_window == 0u &&
                   (has_ssm_state_size || has_ssm_conv_kernel || has_kda_head_dim || !blk_recr_layers_seen.empty())) {
            is_recr_exclusive = (((phys_idx + 1u) % full_attn_interval) != 0u);
        } else if (!all_layers_dual_conv &&
                   blk_recr_layers_seen.count(phys_idx) > 0u &&
                   blk_attn_layers_seen.count(phys_idx) == 0u) {
            is_recr_exclusive = true;
        } else if (hkv == 0u && (has_ssm_state_size || has_shortconv_l_cache || has_kda_head_dim ||
                                 blk_recr_layers_seen.count(phys_idx) > 0u)) {
            is_recr_exclusive = true;
        }

        const bool has_coexisting_conv =
            all_layers_dual_conv ||
            (!is_recr_exclusive && blk_attn_layers_seen.count(phys_idx) > 0u &&
             blk_recr_layers_seen.count(phys_idx) > 0u);

        li.is_recurrent = is_recr_exclusive;
        li.has_conv_or_recurrent = is_recr_exclusive || has_coexisting_conv;
        li.has_attention_kv = !is_recr_exclusive && (hkv > 0u || mla_k_only);
        li.is_swa = li.has_attention_kv && is_swa_l;

        if ((is_dual_conv_arch || any_loop_key) && role == LayerRole::Trunk) {
            if (hq == 0u || hkv == 0u || (hq % hkv) != 0u) {
                if (layer_shape_error.empty()) {
                    layer_shape_error = "invalid head_count/head_count_kv in looped/dual-conv model (block " +
                                        std::to_string(phys_idx) + ")";
                }
            }
        } else if (li.has_attention_kv && hq > 0u && hkv > 0u && (hq % hkv) != 0u) {
            if (layer_shape_error.empty()) {
                layer_shape_error = "attention.head_count (" + std::to_string(hq) +
                                    ") not divisible by attention.head_count_kv (" + std::to_string(hkv) + ")";
            }
        }

        // Match engine default: both K and V default independently to n_embd / head_count[0]
        // (never per-layer n_embd / hq and never dv = dk fallback).
        const std::uint32_t hq_first = get_u32_at(head_count_arr, 0u, 0u);
        const std::uint32_t default_hd = (n_embd > 0u && hq_first > 0u) ? (n_embd / hq_first) : 0u;
        std::uint32_t dk = 0u;
        std::uint32_t dv = 0u;
        const bool explicit_k_present = (li.is_swa && has_key_len_swa) || has_key_len;
        const bool explicit_v_present = (li.is_swa && has_val_len_swa) || has_val_len;
        if (li.is_swa && has_key_len_swa) {
            dk = get_u32_at(key_len_swa_arr, phys_idx, 0u);
        } else if (has_key_len) {
            dk = get_u32_at(key_len_arr, phys_idx, 0u);
        } else {
            dk = default_hd;
        }
        if (li.is_swa && has_val_len_swa) {
            dv = get_u32_at(val_len_swa_arr, phys_idx, 0u);
        } else if (has_val_len) {
            dv = get_u32_at(val_len_arr, phys_idx, 0u);
        } else if (!mla_k_only) {
            dv = default_hd;
        }

        if (li.has_attention_kv && explicit_k_present && dk == 0u) {
            if (layer_shape_error.empty()) {
                layer_shape_error = "explicit zero attention.key_length on active attention block " + std::to_string(phys_idx);
            }
        }
        if (li.has_attention_kv && !mla_k_only && explicit_v_present && dv == 0u) {
            if (layer_shape_error.empty()) {
                layer_shape_error = "explicit zero attention.value_length on active attention block " + std::to_string(phys_idx);
            }
        }
        if ((is_dual_conv_arch || any_loop_key) && li.has_attention_kv && (dk == 0u || dk != dv)) {
            if (layer_shape_error.empty()) {
                layer_shape_error = "looped/dual-conv model requires non-zero equal K/V head dimensions (block " +
                                    std::to_string(phys_idx) + ")";
            }
        }

        li.head_count_q = hq;
        li.head_count_kv = hkv;
        li.head_dim_k = dk;
        li.head_dim_v = dv;

        if (li.has_attention_kv) {
            if (mla_k_only) {
                li.kv_layout = KvStorageLayout::KOnlyDeclared;
                // Engine MLA KV cache stores n_embd_k_gqa = head_count_kv * key_length, omitting separate V.
                std::uint64_t k_gqa64 = 0ULL;
                if (!checked_mul_u64(static_cast<std::uint64_t>(hkv), static_cast<std::uint64_t>(dk), k_gqa64) ||
                    k_gqa64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                    layer_dim_overflow = true;
                } else {
                    li.n_embd_k_gqa = static_cast<std::uint32_t>(k_gqa64);
                }
                li.n_embd_v_gqa = 0u;
            } else {
                li.kv_layout = KvStorageLayout::StandardKV;
                std::uint64_t k_gqa64 = 0ULL;
                std::uint64_t v_gqa64 = 0ULL;
                if (!checked_mul_u64(static_cast<std::uint64_t>(hkv), static_cast<std::uint64_t>(dk), k_gqa64) ||
                    !checked_mul_u64(static_cast<std::uint64_t>(hkv), static_cast<std::uint64_t>(dv), v_gqa64) ||
                    k_gqa64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) ||
                    v_gqa64 > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                    layer_dim_overflow = true;
                } else {
                    li.n_embd_k_gqa = static_cast<std::uint32_t>(k_gqa64);
                    li.n_embd_v_gqa = static_cast<std::uint32_t>(v_gqa64);
                }
            }
            const std::uint32_t cr = has_compress_ratios ? get_u32_at(compress_ratios_arr, phys_idx, 0u) : 0u;
            if (cr > 1u && !li.is_swa) {
                li.qsa_compress_ratio = cr;
                li.has_native_sparse_qsa = true;
            }
            if (idx_row_elems > 0u && !li.is_swa && (li.has_native_sparse_qsa || !has_compress_ratios)) {
                li.has_indexer_cache = true;
                li.indexer_row_elems = idx_row_elems;
            }
        }

        if (li.has_conv_or_recurrent) {
            li.conv_state_bytes_per_seq = recr_unit.conv_r_bytes;
            li.recurrent_state_bytes_per_seq = recr_unit.state_s_bytes;
            li.replay_scratch_bytes = recr_unit.total_replay_scratch_bytes();
        }

        if (ple_layer_set.count(logical_idx) > 0u || ple_layer_set.count(phys_idx) > 0u) {
            li.has_ple_or_table = true;
            li.ple_history_bytes_per_seq = recr_unit.ple_history_bytes;
        }
        return li;
    };

    ef.kv_head_dim_k = head_dim_k_rep;
    ef.kv_head_dim_v = head_dim_v_rep;
    ef.per_layer_kv.reserve(static_cast<std::size_t>(n_trunk_logical) + n_layer_nextn);

    std::uint32_t n_trunk_full = 0u;
    std::uint32_t n_trunk_qsa = 0u;
    std::uint32_t n_trunk_swa = 0u;
    std::uint32_t n_trunk_recr = 0u;

    for (std::uint32_t il = 0u; il < n_trunk_logical; ++il) {
        const std::uint32_t phys = (il < ef.logical_to_physical_layer.size())
            ? ef.logical_to_physical_layer[il]
            : il;
        EngineLayerKvInfo li = make_layer_info(il, phys, LayerRole::Trunk);
        if (li.has_attention_kv) {
            if (li.is_swa) {
                ++n_trunk_swa;
            } else {
                ++n_trunk_full;
                if (li.has_native_sparse_qsa) {
                    ++n_trunk_qsa;
                }
            }
            ef.kv_n_embd_v_gqa_max = std::max(ef.kv_n_embd_v_gqa_max, li.n_embd_v_gqa);
        }
        if (li.has_conv_or_recurrent) {
            ++n_trunk_recr;
        }
        ef.per_layer_kv.push_back(std::move(li));
    }
    for (std::uint32_t ni = 0u; ni < n_layer_nextn; ++ni) {
        const std::uint32_t phys = n_trunk_phys + ni;
        EngineLayerKvInfo li = make_layer_info(n_trunk_logical + ni, phys, LayerRole::NextNDraft);
        ef.per_layer_kv.push_back(std::move(li));
    }
    if (!layer_shape_error.empty()) {
        res.error = layer_shape_error;
        return res;
    }
    if (layer_dim_overflow) {
        res.error = "per-layer KV row dimension uint32 overflow (head_count_kv * head_dim)";
        return res;
    }

    // Separate structural sparse QSA fact, valid indexer fact, and backend execution capability
    // (GGUF metadata alone NEVER asserts backend op capability has_kv_rows_native).
    const bool valid_qsa_indexer =
        (n_trunk_qsa > 0u) &&
        (uniform_qsa_ratio > 1u) &&
        (idx_top_k > 0u) &&
        ((idx_top_k % uniform_qsa_ratio) == 0u) &&
        (idx_head_count > 0u) &&
        (idx_key_length > 0u);
    ef.has_native_sparse_qsa = (n_trunk_qsa > 0u);
    ef.has_valid_qsa_indexer = valid_qsa_indexer;
    ef.has_kv_rows_native = false;

    if (mla_k_only) {
        ef.attn_topology = AttnTopology::Mla;
    } else if (n_trunk_qsa > 0u) {
        ef.attn_topology = AttnTopology::NativeSparseQsa;
    } else if (n_trunk_swa > 0u) {
        ef.attn_topology = AttnTopology::HybridSwa;
    } else if (n_trunk_recr > 0u) {
        ef.attn_topology = AttnTopology::HybridRecurrentSsm;
    } else {
        ef.attn_topology = AttnTopology::FullDense;
    }

    if (n_trunk_logical == 0u) {
        ef.kv_full_layers_certainty = CountCertainty::MissingKey;
        ef.swa_layers_certainty = CountCertainty::MissingKey;
        ef.recurrent_layers_certainty = CountCertainty::MissingKey;
    } else {
        if (n_trunk_full > 0u) {
            ef.kv_full_layers_certainty = CountCertainty::Determined;
        } else if ((n_trunk_swa + n_trunk_recr) >= n_trunk_logical) {
            ef.kv_full_layers_certainty = CountCertainty::KnownZero;
        } else {
            ef.kv_full_layers_certainty = CountCertainty::MissingKey;
        }
        ef.swa_layers_certainty = (n_trunk_swa > 0u) ? CountCertainty::Determined : CountCertainty::KnownZero;
        ef.recurrent_layers_certainty = (n_trunk_recr > 0u) ? CountCertainty::Determined : CountCertainty::KnownZero;
    }

    ef.expert_weight_types.assign(exp_types_set.begin(), exp_types_set.end());
    ef.non_expert_weight_types.assign(non_exp_types_set.begin(), non_exp_types_set.end());
    ef.n_layer_nextn = n_layer_nextn;
    ef.arch_supports_mtp_graph = arch_supports_mtp_graph_for_tag(arch, n_layer_nextn);

    res.ok = true;
    res.engine_facts = std::move(ef);
    res.shard_paths = std::move(shard_paths);
    res.has_nextn_tensors = has_nextn_tensors;
    return res;
}

bool build_shared_preload_execution_facts(const SharedPreLoadProbeInput & input,
                                          ExecutionFacts & out_facts,
                                          std::vector<std::string> & out_shard_paths,
                                          std::string & out_error) {
    out_facts = ExecutionFacts{};
    out_shard_paths.clear();
    out_error.clear();

    const PreLoadModelProbeResult probe = probe_gguf_model_preload_strict(input.model_path);
    if (!probe.ok) {
        out_error = probe.error;
        return false;
    }

    out_shard_paths = probe.shard_paths;
    out_facts.stage = ProbeStage::PreLoad;
    out_facts.workload.entrypoint = input.entrypoint;
    out_facts.model_path = input.model_path;

    sample_model_traits_from_engine_facts(
        probe.engine_facts, out_facts.model, nullptr, &out_facts.gguf_arch_tag);

    if (out_facts.model.is_moe && !probe.shard_paths.empty()) {
        try {
            const auto meta_src = ExpertSource::open_metadata_only(probe.shard_paths);
            if (meta_src && meta_src->moe_layer_count() > 0 && meta_src->experts() > 0) {
                out_facts.model.aos_model_fingerprint_hex16 =
                    format_aos_fingerprint_hex16(meta_src->aos_model_fingerprint());
                const AosSidecarEstimate est = estimate_aos_sidecar_bytes(*meta_src);
                out_facts.model.aos_est_all_moe_bytes = est.estimated_file_bytes;
                out_facts.model.aos_packable_experts = static_cast<std::uint32_t>(est.packable_experts);
            }
        } catch (...) {
            // Best-effort read-only AoS metadata probe; keep pre-load facts fail-soft.
        }
    }

    // Workload facts using exact engine context & microbatch normalization.
    const std::uint32_t n_parallel = std::max<std::uint32_t>(1u, input.n_parallel);
    const std::uint32_t raw_ctx = (input.n_ctx_requested > 0u)
        ? input.n_ctx_requested
        : ((probe.n_ctx_train > 0u) ? probe.n_ctx_train : 4096u);
    const NormalizedContextDims norm_ctx = normalize_context_dims(
        raw_ctx, probe.n_ctx_train, n_parallel,
        input.n_batch, input.n_ubatch, input.kv_unified_requested, /*causal_attn=*/true);

    out_facts.workload.n_parallel = n_parallel;
    out_facts.workload.n_ctx_total = norm_ctx.n_ctx;
    out_facts.workload.n_ctx_per_slot = norm_ctx.n_ctx_seq;
    out_facts.workload.n_batch = norm_ctx.n_batch;
    out_facts.workload.n_ubatch = norm_ctx.n_ubatch;
    out_facts.workload.kv_unified_requested = input.kv_unified_requested;
    out_facts.workload.cont_batching = input.cont_batching;
    out_facts.workload.cache_prompt = input.cache_prompt;
    out_facts.workload.cache_ram_mib = input.cache_ram_mib;
    out_facts.workload.has_multimodal = input.has_multimodal;
    out_facts.workload.n_rs_seq = input.n_rs_seq;
    out_facts.workload.rs_replay = input.rs_replay;
    out_facts.workload.prefer_prefill = input.prefer_prefill;
    out_facts.workload.requested_spec_draft_max = input.requested_spec_draft_max;
    out_facts.kv_type_k = input.type_k;
    out_facts.kv_type_v = input.type_v;
    const ggml_type eff_draft_type_k = input.draft_type_k.value_or(GGML_TYPE_F16);
    const ggml_type eff_draft_type_v = input.draft_type_v.value_or(GGML_TYPE_F16);
    out_facts.draft_kv_type_k = eff_draft_type_k;
    out_facts.draft_kv_type_v = eff_draft_type_v;
    out_facts.has_explicit_draft_kv_types =
        input.draft_type_k.has_value() || input.draft_type_v.has_value();

    // Topology facts (-ngl 0 forces CPU-only execution even when GPU devices are installed).
    out_facts.topology.ext_caps = sample_compile_time_ext_caps();
    out_facts.topology.ppr_experts_enabled = input.ppr_experts_enabled;

    const bool cpu_only = (input.n_gpu_layers == 0) || input.devices.empty();
    if (cpu_only) {
        out_facts.topology.backend = BackendKind::Cpu;
        out_facts.topology.physical_topology = PhysicalTopology::CpuOnly;
        out_facts.topology.primary_device_idx = -1;
        out_facts.topology.is_multi_gpu = false;
        out_facts.topology.multi_gpu_layer_split = true;
        out_facts.workload.kv_offload_gpu = false;
        out_facts.topology.pool_map = PhysicalPoolMap::freeze_from_devices(out_facts.topology.devices);
        out_facts.topology.host_mem_pool_id = out_facts.topology.pool_map.host_mem_pool_id;
    } else {
        out_facts.topology.devices = input.devices;
        std::sort(out_facts.topology.devices.begin(), out_facts.topology.devices.end(),
                  [](const DeviceFacts & a, const DeviceFacts & b) {
                      return a.device_idx < b.device_idx;
                  });
        out_facts.topology.pool_map = PhysicalPoolMap::freeze_from_devices(out_facts.topology.devices);
        out_facts.topology.host_mem_pool_id = out_facts.topology.pool_map.host_mem_pool_id;
        out_facts.topology.is_multi_gpu = (out_facts.topology.devices.size() >= 2u);
        out_facts.topology.multi_gpu_layer_split = input.multi_gpu_layer_split;
        out_facts.workload.kv_offload_gpu = input.kv_offload_gpu;

        std::int32_t pdev = out_facts.topology.devices.front().device_idx;
        if (input.primary_device_idx >= 0) {
            for (const auto & d : out_facts.topology.devices) {
                if (d.device_idx == input.primary_device_idx) {
                    pdev = d.device_idx;
                    break;
                }
            }
        }
        out_facts.topology.primary_device_idx = pdev;

        const DeviceFacts * primary_df = &out_facts.topology.devices.front();
        for (const auto & d : out_facts.topology.devices) {
            if (d.device_idx == pdev) {
                primary_df = &d;
                break;
            }
        }
        if (primary_df->resolved_backend.has_value()) {
            out_facts.topology.backend = *primary_df->resolved_backend;
        } else if (const auto inferred = infer_backend_kind_from_name(primary_df->backend_name)) {
            out_facts.topology.backend = *inferred;
        } else {
            out_facts.topology.backend = BackendKind::Cpu;
        }

        if (primary_df->is_adreno || primary_df->is_mobile_gpu) {
            out_facts.topology.physical_topology = PhysicalTopology::WeakIgpu;
        } else if (primary_df->is_unified_memory) {
            out_facts.topology.physical_topology = PhysicalTopology::StrongUmaGpu;
        } else {
            out_facts.topology.physical_topology = PhysicalTopology::DiscreteGpu;
        }
    }

    // Backend capability has_kv_rows_native is gated on non-CPU execution, supported sparse QSA engine path,
    // valid QSA indexer metadata, and absence of explicit Unsupported device op-cap.
    bool kv_rows_unsupported = false;
    for (const auto & cap : out_facts.topology.per_device_op_caps) {
        if (cap.supports_fa_kv_rows == TriStateCap::Unsupported) {
            kv_rows_unsupported = true;
            break;
        }
    }
    out_facts.model.has_kv_rows_native =
        !cpu_only &&
        out_facts.model.has_native_sparse_qsa &&
        out_facts.model.has_valid_qsa_indexer &&
        !kv_rows_unsupported;

    // Host environment facts (zero trial allocations).
    HostEnvProbeOptions hopts{};
    hopts.model_path = input.model_path;
    hopts.kv_disk_dir = input.kv_disk_dir;
    hopts.guard_active_override = input.guard_active_override;
    out_facts.host = sample_host_env_facts(hopts);

    // Recompute recurrent/conv/replay/PLE state bytes with actual workload n_parallel, n_rs_seq, and rs_replay.
    const bool arch_uses_rs_replay =
        (out_facts.gguf_arch_tag == "qwen35" || out_facts.gguf_arch_tag == "qwen35moe" ||
         out_facts.gguf_arch_tag == "qwen4exp" || out_facts.gguf_arch_tag == "clovermoe" ||
         out_facts.gguf_arch_tag == "kimi-k3" || out_facts.gguf_arch_tag == "kimi-k31" ||
         out_facts.gguf_arch_tag == "glm5-next" || out_facts.gguf_arch_tag == "bailingmoe3" ||
         out_facts.gguf_arch_tag == "raon1-mini");
    const bool eff_rs_replay = input.rs_replay || (input.n_rs_seq > 0u && arch_uses_rs_replay);
    out_facts.workload.rs_replay = eff_rs_replay;
    RecurrentStateParams actual_rparams = probe.base_recurrent_params;
    actual_rparams.mem_size = n_parallel;
    actual_rparams.n_rs_seq = input.n_rs_seq;
    actual_rparams.rs_replay = eff_rs_replay;
    const RecurrentLayerStateBreakdown actual_recr = compute_recurrent_layer_state_bytes(actual_rparams);
    if (actual_recr.overflow) {
        out_error = "recurrent state size overflow for requested workload parameters";
        return false;
    }

    // Real pre-load KV + SWA + QSA indexer + recurrent/conv/replay/PLE footprint estimates
    // using quant-block-checked row sizing and exact normalized context dimensions.
    std::uint64_t full_kv_bytes_per_token = 0ULL;
    std::uint64_t full_f16_kv_bytes_per_token = 0ULL;
    std::uint64_t swa_kv_bytes_per_token = 0ULL;
    std::uint64_t trunk_indexer_bytes_per_token = 0ULL;
    std::uint64_t draft_kv_bytes_per_token = 0ULL;
    std::uint64_t draft_indexer_bytes_per_token = 0ULL;
    std::uint64_t total_recr_state = 0ULL;
    std::uint64_t total_ple_hist = 0ULL;
    std::uint64_t total_replay_scratch = 0ULL;
    std::set<std::uint32_t> billed_full_sources;
    std::set<std::uint32_t> billed_swa_sources;

    for (std::size_t idx = 0u; idx < probe.engine_facts.per_layer_kv.size(); ++idx) {
        const auto & li = probe.engine_facts.per_layer_kv[idx];
        if (li.role == LayerRole::NextNDraft) {
            if (li.has_attention_kv && li.kv_layout != KvStorageLayout::CorruptShape) {
                std::uint64_t dk_row = 0ULL;
                std::uint64_t dv_row = 0ULL;
                if (li.n_embd_k_gqa > 0u) {
                    if (!safe_ggml_row_size(eff_draft_type_k, li.n_embd_k_gqa, dk_row)) {
                        out_error = "unaligned draft K cache row width for draft cache_type_k";
                        return false;
                    }
                }
                if (li.kv_layout != KvStorageLayout::KOnlyDeclared && li.n_embd_v_gqa > 0u) {
                    if (!safe_ggml_row_size(eff_draft_type_v, li.n_embd_v_gqa, dv_row)) {
                        out_error = "unaligned draft V cache row width for draft cache_type_v";
                        return false;
                    }
                }
                std::uint64_t dkv_row = 0ULL;
                if (!checked_add_u64(dk_row, dv_row, dkv_row) ||
                    !checked_add_u64(draft_kv_bytes_per_token, dkv_row, draft_kv_bytes_per_token)) {
                    out_error = "draft KV bytes per token overflow";
                    return false;
                }
            }
            if (li.has_indexer_cache && li.indexer_row_elems > 0u) {
                std::uint64_t idx_row = 0ULL;
                if (!safe_ggml_row_size(eff_draft_type_k, li.indexer_row_elems, idx_row)) {
                    out_error = "unaligned draft indexer cache row width for draft cache_type_k";
                    return false;
                }
                if (!checked_add_u64(draft_indexer_bytes_per_token, idx_row, draft_indexer_bytes_per_token)) {
                    out_error = "draft indexer KV bytes per token overflow";
                    return false;
                }
            }
            continue;
        }
        if (li.has_conv_or_recurrent || li.is_recurrent) {
            std::uint64_t layer_recr = 0ULL;
            if (!checked_add_u64(actual_recr.state_s_bytes, actual_recr.conv_r_bytes, layer_recr) ||
                !checked_add_u64(total_recr_state, layer_recr, total_recr_state) ||
                !checked_add_u64(total_replay_scratch, actual_recr.total_replay_scratch_bytes(), total_replay_scratch)) {
                out_error = "recurrent state total bytes overflow";
                return false;
            }
            if (idx < out_facts.model.layer_resources.size()) {
                out_facts.model.layer_resources[idx].replay_scratch_bytes = actual_recr.total_replay_scratch_bytes();
            }
        }
        if (li.has_ple_or_table) {
            if (!checked_add_u64(total_ple_hist, actual_recr.ple_history_bytes, total_ple_hist)) {
                out_error = "PLE history bytes overflow";
                return false;
            }
        }
        const bool participates_in_attn = (!li.is_recurrent) || li.has_attention_kv;
        if (!participates_in_attn || li.kv_layout == KvStorageLayout::CorruptShape) {
            continue;
        }
        const std::uint32_t src_key = (li.kv_source_layer >= 0)
            ? static_cast<std::uint32_t>(li.kv_source_layer)
            : static_cast<std::uint32_t>(idx);
        std::uint64_t k_row = 0ULL;
        std::uint64_t v_row = 0ULL;
        std::uint64_t f16_k_row = 0ULL;
        std::uint64_t f16_v_row = 0ULL;
        if (li.n_embd_k_gqa > 0u) {
            if (!safe_ggml_row_size(input.type_k, li.n_embd_k_gqa, k_row) ||
                !safe_ggml_row_size(GGML_TYPE_F16, li.n_embd_k_gqa, f16_k_row)) {
                out_error = "unaligned K cache row width (" + std::to_string(li.n_embd_k_gqa) +
                            ") for quant block size";
                return false;
            }
        }
        if (li.kv_layout != KvStorageLayout::KOnlyDeclared && li.n_embd_v_gqa > 0u) {
            if (!safe_ggml_row_size(input.type_v, li.n_embd_v_gqa, v_row) ||
                !safe_ggml_row_size(GGML_TYPE_F16, li.n_embd_v_gqa, f16_v_row)) {
                out_error = "unaligned V cache row width (" + std::to_string(li.n_embd_v_gqa) +
                            ") for quant block size";
                return false;
            }
        }
        std::uint64_t kv_row = 0ULL;
        std::uint64_t f16_kv_row = 0ULL;
        if (!checked_add_u64(k_row, v_row, kv_row) ||
            !checked_add_u64(f16_k_row, f16_v_row, f16_kv_row)) {
            out_error = "per-layer KV row bytes overflow";
            return false;
        }
        if (li.is_swa) {
            if (billed_swa_sources.insert(src_key).second) {
                if (!checked_add_u64(swa_kv_bytes_per_token, kv_row, swa_kv_bytes_per_token)) {
                    out_error = "SWA KV bytes per token overflow";
                    return false;
                }
            }
        } else {
            if (billed_full_sources.insert(src_key).second) {
                if (!checked_add_u64(full_kv_bytes_per_token, kv_row, full_kv_bytes_per_token) ||
                    !checked_add_u64(full_f16_kv_bytes_per_token, f16_kv_row, full_f16_kv_bytes_per_token)) {
                    out_error = "full-attention KV bytes per token overflow";
                    return false;
                }
            }
            if (li.has_indexer_cache && li.indexer_row_elems > 0u) {
                std::uint64_t idx_row = 0ULL;
                if (!safe_ggml_row_size(input.type_k, li.indexer_row_elems, idx_row)) {
                    out_error = "unaligned trunk indexer cache row width for cache_type_k";
                    return false;
                }
                if (!checked_add_u64(trunk_indexer_bytes_per_token, idx_row, trunk_indexer_bytes_per_token)) {
                    out_error = "trunk indexer KV bytes per token overflow";
                    return false;
                }
            }
        }
    }
    out_facts.model.estimated_recurrent_state_bytes = total_recr_state;
    out_facts.model.estimated_ple_history_bytes = total_ple_hist;
    out_facts.model.estimated_replay_scratch_bytes = total_replay_scratch;
    if (norm_ctx.n_ctx > 0u) {
        const std::uint64_t nctx = norm_ctx.n_ctx;
        if (full_kv_bytes_per_token > 0ULL) {
            if (!checked_mul_u64(full_kv_bytes_per_token, nctx, out_facts.estimated_kv_bytes)) {
                out_error = "estimated_kv_bytes overflow";
                return false;
            }
        }
        if (full_f16_kv_bytes_per_token > 0ULL) {
            if (!checked_mul_u64(full_f16_kv_bytes_per_token, nctx, out_facts.f16_equiv_kv_bytes)) {
                out_error = "f16_equiv_kv_bytes overflow";
                return false;
            }
        }
        if (trunk_indexer_bytes_per_token > 0ULL) {
            if (!checked_mul_u64(trunk_indexer_bytes_per_token, nctx, out_facts.model.estimated_indexer_kv_bytes)) {
                out_error = "estimated_indexer_kv_bytes overflow";
                return false;
            }
        }
        if (draft_kv_bytes_per_token > 0ULL) {
            if (!checked_mul_u64(draft_kv_bytes_per_token, nctx, out_facts.model.estimated_draft_kv_bytes)) {
                out_error = "estimated_draft_kv_bytes overflow";
                return false;
            }
            out_facts.model.draft_kv_bytes_already_typed = true;
        }
        if (draft_indexer_bytes_per_token > 0ULL) {
            if (!checked_mul_u64(draft_indexer_bytes_per_token, nctx, out_facts.model.estimated_draft_indexer_kv_bytes)) {
                out_error = "estimated_draft_indexer_kv_bytes overflow";
                return false;
            }
        }
        if (swa_kv_bytes_per_token > 0ULL && out_facts.model.swa_window > 0u) {
            const std::uint64_t swa_cells = compute_iswa_swa_cell_count(
                out_facts.model.swa_window,
                norm_ctx.n_ctx_seq,
                norm_ctx.n_seq_max,
                norm_ctx.n_ubatch,
                input.kv_unified_requested,
                input.swa_full);
            std::uint64_t total_swa_cells = 0ULL;
            if (!checked_mul_u64(swa_cells, static_cast<std::uint64_t>(norm_ctx.n_stream), total_swa_cells) ||
                !checked_mul_u64(swa_kv_bytes_per_token, total_swa_cells, out_facts.model.estimated_swa_kv_bytes)) {
                out_error = "estimated_swa_kv_bytes overflow";
                return false;
            }
        }
    }
    out_facts.kv_is_fp16_or_bf16 =
        (input.type_k == GGML_TYPE_F16 || input.type_k == GGML_TYPE_BF16) &&
        (input.type_v == GGML_TYPE_F16 || input.type_v == GGML_TYPE_BF16);

    // Real pre-load compute workspace upper bound based on model embedding, vocab, and ubatch.
    const std::uint64_t ub = std::max<std::uint64_t>(1ULL, out_facts.workload.n_ubatch);
    const std::uint64_t embd_dim = std::max<std::uint64_t>(
        out_facts.model.kv_row_elements_k,
        static_cast<std::uint64_t>(out_facts.model.kv_head_dim_k) * 8ULL);
    const std::uint64_t vocab_ws = (probe.n_vocab > 0u)
        ? sat_mul_u64(sat_mul_u64(ub, static_cast<std::uint64_t>(probe.n_vocab)), 8ULL)
        : 0ULL;
    const std::uint64_t act_ws = sat_mul_u64(sat_mul_u64(ub, std::max<std::uint64_t>(128ULL, embd_dim)), 64ULL);
    const std::uint64_t base_margin = (probe.n_vocab > 0u) ? (512ULL * kMiB) : (32ULL * kMiB);
    out_facts.compute_workspace_bytes = sat_add_u64(base_margin, sat_add_u64(vocab_ws, act_ws));

    // Populate default recurrent rollback boundary capabilities from model traits and runtime params.
    if (!out_facts.model.has_explicit_recurrent_rollback_caps) {
        auto & rcaps = out_facts.model.recurrent_rollback_caps;
        rcaps.has_recurrent_layers = (out_facts.model.n_layer_recurrent > 0u);
        if (rcaps.has_recurrent_layers) {
            const std::string & arch = out_facts.gguf_arch_tag;
            const bool arch_uses_replay =
                (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" ||
                 arch == "clovermoe" || arch == "kimi-k3" || arch == "kimi-k31" ||
                 arch == "glm5-next" || arch == "bailingmoe3" || arch == "raon1-mini");
            if (input.n_rs_seq > 0u) {
                rcaps.supports_replay_rollback = input.rs_replay || arch_uses_replay;
                rcaps.supports_snapshot_rollback = !rcaps.supports_replay_rollback;
                rcaps.max_reject_depth = input.n_rs_seq;
            } else {
                rcaps.supports_replay_rollback = false;
                rcaps.supports_snapshot_rollback = false;
                rcaps.max_reject_depth = 0u;
            }
            rcaps.supports_full_checkpoint =
                (input.entrypoint == EntrypointKind::LlamaServer ||
                 input.entrypoint == EntrypointKind::LlamaCli);
            rcaps.intra_ubatch_contiguous_tail = true;
            rcaps.supports_cross_ubatch_rollback = rcaps.supports_full_checkpoint;
            rcaps.supports_slot_cancel_clean = true;
            rcaps.supports_slot_reuse_clean = true;
            rcaps.neighbor_slot_isolated = true;
        }
    }

    if (!cpu_only) {
        out_facts.safety_headroom_bytes = kDefaultVramSafetyHeadroomBytes;
        out_facts.driver_misc_reserve_bytes = 256ULL * kMiB;
    }
    const std::uint64_t non_full_state_bytes = sat_add_u64(
        sat_add_u64(out_facts.model.estimated_recurrent_state_bytes, out_facts.model.estimated_swa_kv_bytes),
        sat_add_u64(
            sat_add_u64(out_facts.model.estimated_ple_history_bytes, out_facts.model.estimated_replay_scratch_bytes),
            out_facts.model.estimated_indexer_kv_bytes));
    const std::uint64_t gpu_non_exp_excl_lazy_ple =
        gpu_resident_non_expert_bytes_of(out_facts.model);
    const std::uint64_t non_full_state_excl_host_ple =
        (cpu_only || !out_facts.workload.kv_offload_gpu)
            ? sat_sub_u64(non_full_state_bytes, out_facts.model.estimated_ple_history_bytes)
            : non_full_state_bytes;
    if (cpu_only) {
        out_facts.fixed_overhead_bytes = sat_add_u64(gpu_non_exp_excl_lazy_ple, non_full_state_excl_host_ple);
    } else if (out_facts.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
               out_facts.topology.physical_topology == PhysicalTopology::WeakIgpu) {
        out_facts.uma_shared_vram_bytes = sat_add_u64(
            sat_add_u64(gpu_non_exp_excl_lazy_ple,
                        sat_add_u64(out_facts.estimated_kv_bytes, non_full_state_excl_host_ple)),
            out_facts.compute_workspace_bytes);
    }

    out_facts.draft_candidates = input.draft_candidates;
    return true;
}

// ============================================================================
// Shared KvAutoPlanInput & HostBudgetPlanInput synthesis
// ============================================================================

KvAutoPlanInput build_joint_kv_auto_input(const JointCapacityInput & input,
                                          EnvClass env_class,
                                          const ResolvedRuntimeConfig * rt_hint) {
    KvAutoPlanInput ain{};
    const auto & f = input.facts;
    const auto & req = input.request;
    ain.env_class = (!f.workload.kv_offload_gpu || f.topology.devices.empty())
        ? EnvClass::cpu_fallback
        : env_class;

    std::vector<DeviceFacts> devs = f.topology.devices;
    std::sort(devs.begin(), devs.end(), [](const DeviceFacts & a, const DeviceFacts & b) {
        return a.device_idx < b.device_idx;
    });

    // Resolve active draft footprint explicitly (never resurrect abandoned draft when active_draft is zero-cost/None).
    std::uint64_t active_draft_vram = 0ULL;
    std::uint64_t active_draft_slack = 0ULL;
    std::int32_t active_draft_dev = f.topology.primary_device_idx;
    if (input.active_draft.has_value()) {
        active_draft_vram = input.active_draft->draft_vram_bytes;
        active_draft_slack = input.active_draft->draft_compute_slack_bytes;
        active_draft_dev = (input.active_draft->target_device_idx >= 0)
            ? input.active_draft->target_device_idx
            : f.topology.primary_device_idx;
    } else if (input.draft_vram_reserve_bytes > 0ULL) {
        active_draft_vram = input.draft_vram_reserve_bytes;
        active_draft_dev = (input.draft_device_idx >= 0)
            ? input.draft_device_idx
            : f.topology.primary_device_idx;
    }

    const std::uint64_t total_free = sum_unique_pool_min_free_bytes(devs);
    ain.live_free_pre_kv_bytes = sat_sub_u64(total_free, active_draft_vram);
    std::vector<PoolBudgetResult> pbudgets;
    std::map<std::uint32_t, const PoolBudgetResult *> pool_br_by_id;
    std::map<std::int32_t, const DeviceBudgetResult *> dev_br_by_idx;
    if (!devs.empty()) {
        if (!input.precomputed_pool_budgets.empty()) {
            pbudgets = input.precomputed_pool_budgets;
        } else {
            std::vector<ConflictDiagnostic> tmp_bdiags;
            pbudgets = resolve_all_pool_budgets(req, f, nullptr, tmp_bdiags);
        }
        for (const auto & pb : pbudgets) {
            pool_br_by_id[pb.mem_pool_id] = &pb;
            for (const auto & dr : pb.per_device) {
                dev_br_by_idx[dr.device_idx] = &dr;
            }
        }
        if (ain.env_class == EnvClass::cpu_fallback) {
            // KV cache is hosted on CPU RAM; do not impose GPU VRAM cap onto CPU KV selection.
        } else if (ain.env_class == EnvClass::type_b) {
            std::uint64_t sum_d = 0ULL;
            bool any_known = false;
            for (const auto & pb : pbudgets) {
                if (pb.capacity_known) {
                    any_known = true;
                    sum_d = sat_add_u64(sum_d, pb.remaining_bytes);
                }
            }
            if (any_known) {
                ain.authorized_pool_cap_d_bytes = sat_sub_u64(sum_d, active_draft_vram);
            }
        } else if (devs.size() == 1u) {
            const auto it_pb = pool_br_by_id.find(devs[0].mem_pool_id);
            const auto it_dr = dev_br_by_idx.find(devs[0].device_idx);
            if (it_pb != pool_br_by_id.end() && it_pb->second != nullptr && it_pb->second->capacity_known) {
                std::uint64_t cap = it_pb->second->remaining_bytes;
                if (it_dr != dev_br_by_idx.end() && it_dr->second != nullptr && it_dr->second->capacity_known) {
                    cap = std::min(cap, it_dr->second->authorized_d_bytes);
                }
                ain.authorized_pool_cap_d_bytes = sat_sub_u64(cap, active_draft_vram);
            }
        }
    }
    ain.safety_headroom_bytes = f.safety_headroom_bytes;
    if (devs.size() == 1u) {
        const auto & d0 = devs[0];
        const auto it_dr = dev_br_by_idx.find(d0.device_idx);
        if (it_dr != dev_br_by_idx.end() && it_dr->second != nullptr) {
            const DeviceBudgetResult * dr0 = it_dr->second;
            const bool explicit_display_semantics =
                d0.display_state_probed ||
                d0.display_state == DisplayProbeState::Active ||
                d0.display_state == DisplayProbeState::ConfirmedHeadless ||
                d0.is_primary_display ||
                d0.is_display_active_or_unknown ||
                dr0->gui_delta_active ||
                dr0->headless_override_applied ||
                dr0->legacy_compat_exemption_used;
            if (explicit_display_semantics) {
                ain.safety_headroom_bytes = dr0->gui_delta_bytes;
            }
        }
    }
    ain.driver_misc_reserve_bytes = f.driver_misc_reserve_bytes;
    ain.estimated_compute_workspace_bytes = sat_add_u64(f.compute_workspace_bytes, active_draft_slack);
    const bool ple_hist_on_gpu_kv =
        f.workload.kv_offload_gpu && f.topology.backend != BackendKind::Cpu && !devs.empty();
    ain.recurrent_ssm_est_bytes = sat_add_u64(
        sat_add_u64(f.model.estimated_recurrent_state_bytes, f.model.estimated_swa_kv_bytes),
        sat_add_u64(
            sat_add_u64(ple_hist_on_gpu_kv ? f.model.estimated_ple_history_bytes : 0ULL,
                        f.model.estimated_replay_scratch_bytes),
            f.model.estimated_indexer_kv_bytes));
    ain.host_avail_bytes = compute_host_usable_bytes(f.host);
    ain.paged_expert_bytes = input.is_paged_moe ? f.model.total_expert_bytes : 0ULL;
    ain.n_ctx = (f.workload.n_ctx_total > 0u) ? f.workload.n_ctx_total : 4096u;
    ain.n_batch = (f.workload.n_batch > 0u) ? f.workload.n_batch : 512u;
    ain.n_seq_max = std::max<std::uint32_t>(1u, f.workload.n_parallel);
    ain.n_gpu_devices = static_cast<std::uint32_t>(std::max<std::size_t>(1u, devs.size()));

    // Resolve FlashAttention state early so V-transposed padding and eligibility share one source of truth.
    const bool auto_opt_on = req.auto_opt_explicit.value_or(true);
    const std::string fa_default =
        (auto_opt_on &&
         f.topology.physical_topology != PhysicalTopology::CpuOnly &&
         !f.topology.adreno_auto_fa_guard_active) ? "on" : "auto";
    const std::string fa_fallback =
        (req.explicit_flash_attn.has_value() && !req.explicit_flash_attn->empty())
            ? *req.explicit_flash_attn : fa_default;
    std::string fa_str;
    if (has_explicit_field(req, "pass.guard.device_placement.flash_attn") ||
        is_explicit_auto_field(req, "pass.guard.device_placement.flash_attn")) {
        fa_str = lookup_field_str(req, "pass.guard.device_placement.flash_attn", fa_fallback);
    } else if (rt_hint) {
        fa_str = std::string(flash_attn_mode_name(rt_hint->flash_attn));
    } else {
        fa_str = fa_fallback;
    }
    const bool fa_auto_blocked = (fa_str == "auto" && f.topology.adreno_auto_fa_guard_active);
    ain.flash_attn_enabled = (fa_str != "off") && !fa_auto_blocked && (f.topology.backend != BackendKind::Cpu);

    const ggml_type eff_type_k = parse_kv_ggml_type(req.explicit_cache_type_k, f.kv_type_k);
    const ggml_type eff_type_v = parse_kv_ggml_type(req.explicit_cache_type_v, f.kv_type_v);
    const bool v_trans_eff =
        f.model.kv_v_transposed ||
        (f.topology.backend != BackendKind::Cpu && !ain.flash_attn_enabled);

    // Strict certainty semantics:
    //   - KnownZero: proven 0 full-attention layers -> 0 full KV layers.
    //   - Malformed: fail closed (0 eligible cold/B1 layers; hard-rejected in solve_joint_capacity_plan).
    //   - MissingKey: NEVER zero-cost; conservatively upper-bound by n_layer_logical (and disallow B1/B2).
    //   - Unknown: legacy backward-compatible fallback when no non-full evidence exists.
    switch (f.model.kv_full_layers_certainty) {
        case CountCertainty::KnownZero:
        case CountCertainty::Malformed:
            ain.n_kv_layers = 0u;
            break;
        case CountCertainty::MissingKey:
            ain.n_kv_layers = (f.model.n_layer_kv_full > 0u)
                ? f.model.n_layer_kv_full
                : f.model.n_layer_logical;
            break;
        case CountCertainty::Determined:
            ain.n_kv_layers = f.model.n_layer_kv_full;
            break;
        case CountCertainty::Unknown:
        default: {
            if (f.model.n_layer_kv_full > 0u) {
                ain.n_kv_layers = f.model.n_layer_kv_full;
            } else {
                const std::uint64_t known_non_full_u64 =
                    static_cast<std::uint64_t>(f.model.n_layer_kv_swa) +
                    static_cast<std::uint64_t>(f.model.n_layer_recurrent);
                if (!f.model.layer_resources.empty()) {
                    std::size_t trunk_slots_seen = 0u;
                    bool any_full = false;
                    for (const auto & d : f.model.layer_resources) {
                        if (d.role == LayerRole::Trunk) {
                            ++trunk_slots_seen;
                            if (d.has_full_attn && !d.has_swa) {
                                any_full = true;
                            }
                        }
                    }
                    if (!any_full && f.model.n_layer_logical > 0u &&
                        trunk_slots_seen >= f.model.n_layer_logical) {
                        ain.n_kv_layers = 0u;
                    } else {
                        ain.n_kv_layers = (f.model.n_layer_logical > known_non_full_u64)
                            ? static_cast<std::uint32_t>(f.model.n_layer_logical - known_non_full_u64)
                            : 0u;
                    }
                } else {
                    // Partial non-full counts under Unknown certainty must NEVER zero out unaccounted trunk layers.
                    ain.n_kv_layers = (f.model.n_layer_logical > known_non_full_u64)
                        ? static_cast<std::uint32_t>(f.model.n_layer_logical - known_non_full_u64)
                        : 0u;
                }
            }
            break;
        }
    }

    // Collect global trunk full-attention KV geometries and check quant-block alignment.
    bool any_kv_quant_misaligned = false;
    std::uint32_t max_v_dim_trunk = f.model.kv_max_row_elements_v;
    std::map<std::uint32_t, const LayerResourceDescriptor *> trunk_slot_map;
    if (!f.model.layer_resources.empty()) {
        for (const auto & desc : f.model.layer_resources) {
            if (desc.role == LayerRole::Trunk) {
                trunk_slot_map[desc.logical_slot_idx] = &desc;
                if (desc.has_full_attn && !desc.has_swa &&
                    desc.kv_layout != KvStorageLayout::KOnlyDeclared &&
                    desc.kv_layout != KvStorageLayout::CorruptShape) {
                    max_v_dim_trunk = std::max(max_v_dim_trunk, desc.val_dim);
                }
            }
        }
        std::set<std::uint32_t> seen_global_sources;
        for (const auto & desc : f.model.layer_resources) {
            if (desc.role != LayerRole::Trunk || !desc.has_full_attn || desc.has_swa ||
                desc.kv_layout == KvStorageLayout::CorruptShape) {
                continue;
            }
            std::uint32_t src_key = desc.logical_slot_idx;
            if (desc.kv_source_layer >= 0) {
                const std::uint32_t cand_src = static_cast<std::uint32_t>(desc.kv_source_layer);
                const auto it_src = trunk_slot_map.find(cand_src);
                if (it_src != trunk_slot_map.end() &&
                    it_src->second->key_dim == desc.key_dim &&
                    it_src->second->val_dim == desc.val_dim &&
                    it_src->second->kv_layout == desc.kv_layout) {
                    src_key = cand_src;
                }
            }
            if (!seen_global_sources.insert(src_key).second) {
                continue;
            }
            const std::uint32_t eff_v_dim = (desc.kv_layout == KvStorageLayout::KOnlyDeclared)
                ? 0u
                : (v_trans_eff ? std::max(desc.val_dim, max_v_dim_trunk) : desc.val_dim);
            std::uint64_t tmp_row = 0ULL;
            if ((desc.key_dim > 0u && !safe_ggml_row_size(eff_type_k, desc.key_dim, tmp_row)) ||
                (eff_v_dim > 0u && !safe_ggml_row_size(eff_type_v, eff_v_dim, tmp_row))) {
                any_kv_quant_misaligned = true;
            }
            if (desc.key_dim > 0u || eff_v_dim > 0u) {
                ain.layer_kv_geoms.push_back(KvLayerGeometry{desc.key_dim, eff_v_dim});
            }
        }
    }

    const bool req_kv_non_f16 =
        (!req.explicit_cache_type_k.empty() &&
         !equals_ci(req.explicit_cache_type_k, "f16") &&
         !equals_ci(req.explicit_cache_type_k, "bf16")) ||
        (!req.explicit_cache_type_v.empty() &&
         !equals_ci(req.explicit_cache_type_v, "f16") &&
         !equals_ci(req.explicit_cache_type_v, "bf16"));
    ain.current_kv_is_fp16_or_bf16 =
        f.kv_is_fp16_or_bf16 && !req_kv_non_f16 &&
        (eff_type_k == GGML_TYPE_F16 || eff_type_k == GGML_TYPE_BF16) &&
        (eff_type_v == GGML_TYPE_F16 || eff_type_v == GGML_TYPE_BF16);

    // Compute exact actual-dtype and F16-equiv per-token KV from layer manifest when available.
    std::uint64_t manifest_global_actual_bpt = 0ULL;
    std::uint64_t manifest_global_f16_bpt = 0ULL;
    std::uint64_t manifest_global_f16_k_bpt = 0ULL;
    auto compute_layer_kv_bpt = [&](const LayerResourceDescriptor & desc,
                                    std::uint64_t & out_actual,
                                    std::uint64_t & out_f16,
                                    std::uint64_t & out_f16_k) {
        out_actual = 0ULL;
        out_f16 = 0ULL;
        out_f16_k = 0ULL;
        const std::uint32_t eff_v_dim = (desc.kv_layout == KvStorageLayout::KOnlyDeclared)
            ? 0u
            : (v_trans_eff ? std::max(desc.val_dim, max_v_dim_trunk) : desc.val_dim);
        if (desc.key_dim > 0u || eff_v_dim > 0u) {
            std::uint64_t ka = 0ULL;
            std::uint64_t va = 0ULL;
            std::uint64_t kf = 0ULL;
            std::uint64_t vf = 0ULL;
            if (desc.key_dim > 0u) {
                if (!safe_ggml_row_size(eff_type_k, desc.key_dim, ka)) {
                    any_kv_quant_misaligned = true;
                    ka = sat_mul_u64(static_cast<std::uint64_t>(desc.key_dim), 2ULL);
                }
                if (!safe_ggml_row_size(GGML_TYPE_F16, desc.key_dim, kf)) {
                    kf = sat_mul_u64(static_cast<std::uint64_t>(desc.key_dim), 2ULL);
                }
            }
            if (eff_v_dim > 0u) {
                if (!safe_ggml_row_size(eff_type_v, eff_v_dim, va)) {
                    any_kv_quant_misaligned = true;
                    va = sat_mul_u64(static_cast<std::uint64_t>(eff_v_dim), 2ULL);
                }
                if (!safe_ggml_row_size(GGML_TYPE_F16, eff_v_dim, vf)) {
                    vf = sat_mul_u64(static_cast<std::uint64_t>(eff_v_dim), 2ULL);
                }
            }
            out_actual = sat_add_u64(ka, va);
            out_f16 = sat_add_u64(kf, vf);
            out_f16_k = kf;
        } else if (desc.kv_bytes_per_token_f16 > 0ULL) {
            out_actual = desc.kv_bytes_per_token_f16;
            out_f16 = desc.kv_bytes_per_token_f16;
            out_f16_k = (desc.kv_layout == KvStorageLayout::KOnlyDeclared)
                ? desc.kv_bytes_per_token_f16
                : (desc.kv_bytes_per_token_f16 / 2ULL);
        } else {
            out_actual = 1ULL;
            out_f16 = 1ULL;
            out_f16_k = 1ULL;
        }
    };
    if (!f.model.layer_resources.empty()) {
        std::set<std::uint32_t> seen_src;
        for (const auto & desc : f.model.layer_resources) {
            if (desc.role != LayerRole::Trunk || !desc.has_full_attn || desc.has_swa ||
                desc.kv_layout == KvStorageLayout::CorruptShape) {
                continue;
            }
            std::uint32_t src_key = desc.logical_slot_idx;
            if (desc.kv_source_layer >= 0) {
                const std::uint32_t cand_src = static_cast<std::uint32_t>(desc.kv_source_layer);
                const auto it_src = trunk_slot_map.find(cand_src);
                if (it_src != trunk_slot_map.end() &&
                    it_src->second->key_dim == desc.key_dim &&
                    it_src->second->val_dim == desc.val_dim &&
                    it_src->second->kv_layout == desc.kv_layout) {
                    src_key = cand_src;
                }
            }
            if (!seen_src.insert(src_key).second) {
                continue;
            }
            std::uint64_t a = 0ULL, f16 = 0ULL, fk = 0ULL;
            compute_layer_kv_bpt(desc, a, f16, fk);
            if (desc.key_dim > 0u || desc.val_dim > 0u || desc.kv_bytes_per_token_f16 > 0ULL) {
                manifest_global_actual_bpt = sat_add_u64(manifest_global_actual_bpt, a);
                manifest_global_f16_bpt = sat_add_u64(manifest_global_f16_bpt, f16);
                manifest_global_f16_k_bpt = sat_add_u64(manifest_global_f16_k_bpt, fk);
            }
        }
    }

    if (ain.n_kv_layers == 0u &&
        (f.model.kv_full_layers_certainty == CountCertainty::KnownZero ||
         f.model.kv_full_layers_certainty == CountCertainty::Malformed)) {
        ain.full_kv_bytes = 0ULL;
        ain.f16_equiv_kv_bytes = 0ULL;
        ain.f16_equiv_k_bytes = 0ULL;
    } else {
        const bool kv_layout_or_dtype_changed =
            (eff_type_k != f.kv_type_k) ||
            (eff_type_v != f.kv_type_v) ||
            (v_trans_eff != f.model.kv_v_transposed);
        std::uint64_t uniform_actual_kv_bytes = 0ULL;
        if (kv_layout_or_dtype_changed && manifest_global_actual_bpt == 0ULL &&
            (f.model.kv_row_elements_k > 0u || f.model.kv_row_elements_v > 0u) &&
            ain.n_kv_layers > 0u && ain.n_ctx > 0u) {
            std::uint64_t rk = 0ULL;
            std::uint64_t rv = 0ULL;
            const std::uint32_t ev_u = (f.model.attn_topology == AttnTopology::Mla || f.model.kv_row_elements_v == 0u)
                ? 0u
                : (v_trans_eff ? std::max(f.model.kv_row_elements_v, f.model.kv_max_row_elements_v)
                               : f.model.kv_row_elements_v);
            if (f.model.kv_row_elements_k > 0u &&
                !safe_ggml_row_size(eff_type_k, f.model.kv_row_elements_k, rk)) {
                any_kv_quant_misaligned = true;
                rk = sat_mul_u64(static_cast<std::uint64_t>(f.model.kv_row_elements_k), 2ULL);
            }
            if (ev_u > 0u && !safe_ggml_row_size(eff_type_v, ev_u, rv)) {
                any_kv_quant_misaligned = true;
                rv = sat_mul_u64(static_cast<std::uint64_t>(ev_u), 2ULL);
            }
            uniform_actual_kv_bytes =
                sat_mul_u64(sat_mul_u64(sat_add_u64(rk, rv), ain.n_kv_layers), ain.n_ctx);
        }
        if (kv_layout_or_dtype_changed && manifest_global_actual_bpt > 0ULL && ain.n_ctx > 0u) {
            ain.full_kv_bytes = sat_mul_u64(manifest_global_actual_bpt, ain.n_ctx);
        } else if (kv_layout_or_dtype_changed && uniform_actual_kv_bytes > 0ULL) {
            ain.full_kv_bytes = uniform_actual_kv_bytes;
        } else if (f.estimated_kv_bytes > 0ULL) {
            ain.full_kv_bytes = f.estimated_kv_bytes;
        } else if (manifest_global_actual_bpt > 0ULL && ain.n_ctx > 0u) {
            ain.full_kv_bytes = sat_mul_u64(manifest_global_actual_bpt, ain.n_ctx);
        } else {
            ain.full_kv_bytes = 0ULL;
        }
        if (kv_layout_or_dtype_changed && manifest_global_f16_bpt > 0ULL && ain.n_ctx > 0u) {
            ain.f16_equiv_kv_bytes = sat_mul_u64(manifest_global_f16_bpt, ain.n_ctx);
        } else if (f.f16_equiv_kv_bytes > 0ULL) {
            ain.f16_equiv_kv_bytes = f.f16_equiv_kv_bytes;
        } else if (manifest_global_f16_bpt > 0ULL && ain.n_ctx > 0u) {
            ain.f16_equiv_kv_bytes = sat_mul_u64(manifest_global_f16_bpt, ain.n_ctx);
        } else if (!ain.current_kv_is_fp16_or_bf16 &&
                   (f.model.kv_row_elements_k > 0u || f.model.kv_row_elements_v > 0u) &&
                   ain.n_kv_layers > 0u && ain.n_ctx > 0u) {
            const std::uint64_t row_elems =
                static_cast<std::uint64_t>(f.model.kv_row_elements_k) +
                static_cast<std::uint64_t>(f.model.kv_row_elements_v);
            const std::uint64_t per_tok = sat_mul_u64(sat_mul_u64(row_elems, 2ULL), ain.n_kv_layers);
            ain.f16_equiv_kv_bytes = sat_mul_u64(per_tok, ain.n_ctx);
        } else {
            ain.f16_equiv_kv_bytes = ain.full_kv_bytes;
        }
        if (manifest_global_f16_k_bpt > 0ULL && manifest_global_f16_bpt > 0ULL) {
            ain.f16_equiv_k_bytes = scale_u64_ratio(
                ain.f16_equiv_kv_bytes, manifest_global_f16_k_bpt, manifest_global_f16_bpt);
        } else {
            const double k_frac = compute_k_bytes_fraction(f.model);
            ain.f16_equiv_k_bytes = static_cast<std::uint64_t>(
                std::llround(static_cast<double>(ain.f16_equiv_kv_bytes) * k_frac));
        }
    }
    const double k_frac = compute_k_bytes_fraction(f.model);

    // Synthesize full per_gpu vector whenever >= 2 devices are present so multi-GPU solver & row-split
    // checks ALWAYS execute even when caller did not pre-populate kv_auto_input.per_gpu!
    if (devs.size() >= 2u) {
        const std::size_t n_devs = devs.size();
        std::set<std::int32_t> known_gpu_ids;
        for (const auto & d : devs) {
            known_gpu_ids.insert(d.device_idx);
        }
        std::vector<double> shares(n_devs, 0.0);
        bool used_split = false;
        if (req.explicit_tensor_split.size() == n_devs) {
            double ssum = 0.0;
            for (double w : req.explicit_tensor_split) ssum += w;
            if (ssum > 0.0) {
                for (std::size_t i = 0u; i < n_devs; ++i) shares[i] = req.explicit_tensor_split[i] / ssum;
                used_split = true;
            }
        }
        if (!used_split) {
            std::uint64_t sum_free = 0ULL;
            for (const auto & d : devs) sum_free = sat_add_u64(sum_free, d.vram_free_bytes);
            for (std::size_t i = 0u; i < n_devs; ++i) {
                shares[i] = (sum_free > 0ULL)
                    ? (static_cast<double>(devs[i].vram_free_bytes) / static_cast<double>(sum_free))
                    : (1.0 / static_cast<double>(n_devs));
            }
        }

        // Exact per-layer actual-dtype & transposed multi-GPU KV conservation:
        // - Uses real (eff_type_k, eff_type_v) and transposed max V padding (never F16-equiv ratio).
        // - Strictly distinguishes explicit CPU (-1) from unknown/missing/invalid device IDs (which
        //   are conservatively billed as independent upper bounds rather than silently dropped).
        // - Deduplicates same-GPU shared kv_source_layer after validating matching shapes, while
        //   billing cross-GPU physical replicas separately.
        struct DevLayerAccounting {
            std::uint32_t full_unique_layers = 0u;
            std::uint32_t recr_layer_count = 0u;
            std::uint32_t indexer_layer_count = 0u;
            std::uint64_t actual_full_bpt = 0ULL;
            std::uint64_t f16_full_bpt = 0ULL;
            std::uint64_t f16_k_bpt = 0ULL;
            std::uint64_t actual_swa_bpt = 0ULL;
            std::uint64_t state_bytes = 0ULL;
            std::vector<KvLayerGeometry> geoms;
            bool any_non_256_aligned = false;
            std::set<std::uint32_t> seen_full_sources;
            std::set<std::uint32_t> seen_swa_sources;
        };
        const bool use_resource_manifest = !f.model.layer_resources.empty();
        std::map<std::int32_t, DevLayerAccounting> dev_acct;
        std::map<std::uint32_t, std::uint64_t> global_full_source_actual;
        std::map<std::uint32_t, std::uint64_t> global_full_source_f16;
        std::map<std::uint32_t, std::uint64_t> global_full_source_f16_k;
        std::map<std::uint32_t, std::uint64_t> global_swa_source_actual;
        std::uint64_t total_global_actual_full_bpt = 0ULL;
        std::uint64_t total_global_f16_full_bpt = 0ULL;
        std::uint64_t total_global_f16_k_bpt = 0ULL;
        std::uint64_t total_global_actual_swa_bpt = 0ULL;
        std::uint64_t total_manifest_state_bytes = 0ULL;
        std::uint32_t total_manifest_recr_layers = 0u;
        std::uint32_t total_manifest_indexer_layers = 0u;

        if (use_resource_manifest) {
            std::vector<const LayerResourceDescriptor *> trunk_descs;
            trunk_descs.reserve(f.model.layer_resources.size());
            for (const auto & desc : f.model.layer_resources) {
                if (desc.role == LayerRole::Trunk) {
                    trunk_descs.push_back(&desc);
                }
            }

            std::vector<std::int32_t> resolved_dev(trunk_descs.size(), kLayerDeviceUnknown);
            if (!f.model.per_layer_device_map.empty()) {
                for (std::size_t ti = 0u; ti < trunk_descs.size(); ++ti) {
                    const std::uint32_t slot = trunk_descs[ti]->logical_slot_idx;
                    if (slot < f.model.per_layer_device_map.size()) {
                        resolved_dev[ti] = f.model.per_layer_device_map[slot];
                    } else if (ti < f.model.per_layer_device_map.size()) {
                        resolved_dev[ti] = f.model.per_layer_device_map[ti];
                    } else {
                        resolved_dev[ti] = kLayerDeviceUnknown;
                    }
                }
            } else if (!trunk_descs.empty()) {
                std::size_t cursor = 0u;
                for (std::size_t di = 0u; di < n_devs; ++di) {
                    const std::size_t cnt = (di + 1u == n_devs)
                        ? (trunk_descs.size() - cursor)
                        : std::min<std::size_t>(
                              trunk_descs.size() - cursor,
                              static_cast<std::size_t>(std::floor(static_cast<double>(trunk_descs.size()) * shares[di])));
                    for (std::size_t k = 0u; k < cnt; ++k) {
                        resolved_dev[cursor + k] = devs[di].device_idx;
                    }
                    cursor += cnt;
                }
            }

            auto target_devices_for = [&](std::int32_t did) -> std::vector<std::int32_t> {
                if (did == kLayerDeviceCpu) {
                    return {}; // Explicit CPU placement (-1): 0 GPU VRAM.
                }
                if (did >= 0 && known_gpu_ids.count(did) > 0u) {
                    return {did};
                }
                // Unknown (-2) or unmapped/invalid GPU ID: conservatively charge all participating GPUs.
                std::vector<std::int32_t> all;
                all.reserve(devs.size());
                for (const auto & d : devs) {
                    all.push_back(d.device_idx);
                }
                return all;
            };

            for (std::size_t ti = 0u; ti < trunk_descs.size(); ++ti) {
                const LayerResourceDescriptor & desc = *trunk_descs[ti];
                const std::vector<std::int32_t> target_devs = target_devices_for(resolved_dev[ti]);

                std::uint32_t src_key = desc.logical_slot_idx;
                if (desc.kv_source_layer >= 0) {
                    const std::uint32_t cand_src = static_cast<std::uint32_t>(desc.kv_source_layer);
                    const auto it_src = trunk_slot_map.find(cand_src);
                    if (it_src != trunk_slot_map.end() &&
                        it_src->second->key_dim == desc.key_dim &&
                        it_src->second->val_dim == desc.val_dim &&
                        it_src->second->kv_layout == desc.kv_layout) {
                        src_key = cand_src;
                    }
                }

                if (desc.has_full_attn && !desc.has_swa && desc.kv_layout != KvStorageLayout::CorruptShape) {
                    std::uint64_t w_act = 0ULL, w_f16 = 0ULL, kw_f16 = 0ULL;
                    compute_layer_kv_bpt(desc, w_act, w_f16, kw_f16);
                    if (global_full_source_actual.emplace(src_key, w_act).second) {
                        total_global_actual_full_bpt = sat_add_u64(total_global_actual_full_bpt, w_act);
                    }
                    if (global_full_source_f16.emplace(src_key, w_f16).second) {
                        total_global_f16_full_bpt = sat_add_u64(total_global_f16_full_bpt, w_f16);
                    }
                    if (global_full_source_f16_k.emplace(src_key, kw_f16).second) {
                        total_global_f16_k_bpt = sat_add_u64(total_global_f16_k_bpt, kw_f16);
                    }
                    const std::uint32_t eff_v_dim = (desc.kv_layout == KvStorageLayout::KOnlyDeclared)
                        ? 0u
                        : (v_trans_eff ? std::max(desc.val_dim, max_v_dim_trunk) : desc.val_dim);
                    for (std::int32_t did : target_devs) {
                        auto & da = dev_acct[did];
                        if (da.seen_full_sources.insert(src_key).second) {
                            ++da.full_unique_layers;
                            da.actual_full_bpt = sat_add_u64(da.actual_full_bpt, w_act);
                            da.f16_full_bpt = sat_add_u64(da.f16_full_bpt, w_f16);
                            da.f16_k_bpt = sat_add_u64(da.f16_k_bpt, kw_f16);
                            if (desc.key_dim > 0u || eff_v_dim > 0u) {
                                da.geoms.push_back(KvLayerGeometry{desc.key_dim, eff_v_dim});
                                if ((desc.key_dim % 256u) != 0u ||
                                    (eff_v_dim > 0u && (eff_v_dim % 256u) != 0u)) {
                                    da.any_non_256_aligned = true;
                                }
                            }
                        }
                    }
                    if (desc.has_indexer_cache) {
                        ++total_manifest_indexer_layers;
                        for (std::int32_t did : target_devs) {
                            ++dev_acct[did].indexer_layer_count;
                        }
                    }
                } else if (desc.has_swa && desc.kv_layout != KvStorageLayout::CorruptShape) {
                    std::uint64_t sw_act = 0ULL, sw_f16 = 0ULL, sw_fk = 0ULL;
                    compute_layer_kv_bpt(desc, sw_act, sw_f16, sw_fk);
                    if (global_swa_source_actual.emplace(src_key, sw_act).second) {
                        total_global_actual_swa_bpt = sat_add_u64(total_global_actual_swa_bpt, sw_act);
                    }
                    for (std::int32_t did : target_devs) {
                        auto & da = dev_acct[did];
                        if (da.seen_swa_sources.insert(src_key).second) {
                            da.actual_swa_bpt = sat_add_u64(da.actual_swa_bpt, sw_act);
                        }
                    }
                }

                // Recurrent / conv / replay / PLE state is billed independently of full/SWA attention.
                std::uint64_t layer_state = 0ULL;
                if (desc.has_recurrent_or_conv) {
                    ++total_manifest_recr_layers;
                    for (std::int32_t did : target_devs) {
                        ++dev_acct[did].recr_layer_count;
                    }
                    const std::uint64_t per_seq =
                        sat_add_u64(desc.recurrent_state_bytes_per_seq, desc.conv_state_bytes_per_seq);
                    layer_state = sat_add_u64(
                        layer_state,
                        sat_add_u64(sat_mul_u64(per_seq, ain.n_seq_max), desc.replay_scratch_bytes));
                }
                if (desc.has_ple_or_table) {
                    layer_state = sat_add_u64(
                        layer_state,
                        sat_mul_u64(desc.ple_history_bytes_per_seq, ain.n_seq_max));
                }
                total_manifest_state_bytes = sat_add_u64(total_manifest_state_bytes, layer_state);
                if (layer_state > 0ULL) {
                    for (std::int32_t did : target_devs) {
                        dev_acct[did].state_bytes = sat_add_u64(dev_acct[did].state_bytes, layer_state);
                    }
                }
            }
        }

        std::map<std::int32_t, std::uint32_t> dev_layer_counts;
        std::uint32_t total_mapped_gpu_layers = 0u;
        if (!use_resource_manifest && !f.model.per_layer_device_map.empty()) {
            for (std::int32_t did : f.model.per_layer_device_map) {
                if (did >= 0 && known_gpu_ids.count(did) > 0u) {
                    ++dev_layer_counts[did];
                    ++total_mapped_gpu_layers;
                }
            }
        }
        std::map<std::uint32_t, std::size_t> pool_dev_counts;
        std::map<std::uint32_t, double> pool_share_sums;
        std::optional<std::uint32_t> active_draft_pool;
        for (std::size_t i = 0u; i < n_devs; ++i) {
            ++pool_dev_counts[devs[i].mem_pool_id];
            pool_share_sums[devs[i].mem_pool_id] += shares[i];
            if (devs[i].device_idx == active_draft_dev) {
                active_draft_pool = devs[i].mem_pool_id;
            }
        }

        const std::uint32_t total_kv_layers = ain.n_kv_layers;
        std::uint32_t assigned_layers = 0u;
        ain.per_gpu.reserve(n_devs);
        for (std::size_t i = 0u; i < n_devs; ++i) {
            const auto & d = devs[i];
            GpuDeviceKvBudget g{};
            g.device_index = d.device_idx;
            g.env_class = d.is_unified_memory ? EnvClass::type_b : env_class;
            g.live_free_pre_kv_bytes = (d.device_idx == active_draft_dev)
                ? sat_sub_u64(d.vram_free_bytes, active_draft_vram)
                : d.vram_free_bytes;
            const auto it_dr = dev_br_by_idx.find(d.device_idx);
            if (it_dr != dev_br_by_idx.end() && it_dr->second != nullptr) {
                g.safety_headroom_bytes = it_dr->second->gui_delta_bytes;
            } else {
                g.safety_headroom_bytes = (d.is_primary_display || d.is_display_active_or_unknown)
                    ? f.safety_headroom_bytes
                    : 0ULL;
            }
            {
                const auto it_pb = pool_br_by_id.find(d.mem_pool_id);
                if (it_pb != pool_br_by_id.end() && it_pb->second != nullptr &&
                    it_pb->second->capacity_known) {
                    std::uint64_t pool_rem = it_pb->second->remaining_bytes;
                    if (active_draft_pool.has_value() && *active_draft_pool == d.mem_pool_id) {
                        pool_rem = sat_sub_u64(pool_rem, active_draft_vram);
                    }
                    const std::size_t peer_cnt = pool_dev_counts[d.mem_pool_id];
                    std::uint64_t dev_share_cap = pool_rem;
                    if (peer_cnt > 1u) {
                        const double psum = pool_share_sums[d.mem_pool_id];
                        const double frac = (psum > 0.0)
                            ? (shares[i] / psum)
                            : (1.0 / static_cast<double>(peer_cnt));
                        dev_share_cap = static_cast<std::uint64_t>(
                            std::floor(static_cast<double>(pool_rem) * frac));
                    }
                    if (it_dr != dev_br_by_idx.end() && it_dr->second != nullptr &&
                        it_dr->second->capacity_known) {
                        const std::uint64_t single_dev_cap = (d.device_idx == active_draft_dev)
                            ? sat_sub_u64(it_dr->second->authorized_d_bytes, active_draft_vram)
                            : it_dr->second->authorized_d_bytes;
                        dev_share_cap = std::min(dev_share_cap, single_dev_cap);
                    }
                    g.authorized_pool_cap_d_bytes = dev_share_cap;
                }
            }
            g.driver_misc_reserve_bytes = f.driver_misc_reserve_bytes;
            g.estimated_compute_workspace_bytes =
                (d.device_idx == f.topology.primary_device_idx) ? f.compute_workspace_bytes : 0ULL;
            g.paged_expert_bytes = static_cast<std::uint64_t>(std::floor(static_cast<double>(ain.paged_expert_bytes) * shares[i]));

            if (use_resource_manifest) {
                const auto it_da = dev_acct.find(d.device_idx);
                if (it_da != dev_acct.end()) {
                    const auto & da = it_da->second;
                    g.n_kv_layers = da.full_unique_layers;
                    g.layer_kv_geoms = da.geoms;
                    if (!da.geoms.empty()) {
                        g.q3_k_eligible = !da.any_non_256_aligned;
                    } else {
                        g.q3_k_eligible = (f.model.kv_row_align_gcd > 0u) && ((f.model.kv_row_align_gcd % 256u) == 0u);
                    }
                    if (total_global_actual_full_bpt > 0ULL && da.actual_full_bpt > 0ULL) {
                        g.full_kv_bytes = (ain.full_kv_bytes > 0ULL)
                            ? scale_u64_ratio(ain.full_kv_bytes, da.actual_full_bpt, total_global_actual_full_bpt)
                            : sat_mul_u64(da.actual_full_bpt, ain.n_ctx);
                        g.f16_equiv_kv_bytes = (total_global_f16_full_bpt > 0ULL && ain.f16_equiv_kv_bytes > 0ULL)
                            ? scale_u64_ratio(ain.f16_equiv_kv_bytes, da.f16_full_bpt, total_global_f16_full_bpt)
                            : sat_mul_u64(da.f16_full_bpt, ain.n_ctx);
                        g.f16_equiv_k_bytes = (total_global_f16_k_bpt > 0ULL && ain.f16_equiv_k_bytes > 0ULL)
                            ? scale_u64_ratio(ain.f16_equiv_k_bytes, da.f16_k_bpt, total_global_f16_k_bpt)
                            : static_cast<std::uint64_t>(std::llround(static_cast<double>(g.f16_equiv_kv_bytes) * k_frac));
                    }
                    const std::uint64_t dev_swa_bytes =
                        (total_global_actual_swa_bpt > 0ULL && da.actual_swa_bpt > 0ULL && f.model.estimated_swa_kv_bytes > 0ULL)
                            ? scale_u64_ratio(f.model.estimated_swa_kv_bytes, da.actual_swa_bpt, total_global_actual_swa_bpt)
                            : 0ULL;
                    std::uint64_t dev_recr_bytes = da.state_bytes;
                    if (dev_recr_bytes == 0ULL && total_manifest_state_bytes == 0ULL &&
                        f.model.estimated_recurrent_state_bytes > 0ULL &&
                        total_manifest_recr_layers > 0u && da.recr_layer_count > 0u) {
                        dev_recr_bytes = scale_u64_ratio(
                            f.model.estimated_recurrent_state_bytes,
                            da.recr_layer_count,
                            total_manifest_recr_layers);
                    }
                    const std::uint64_t dev_idx_bytes =
                        (f.model.estimated_indexer_kv_bytes > 0ULL &&
                         total_manifest_indexer_layers > 0u && da.indexer_layer_count > 0u)
                            ? scale_u64_ratio(
                                  f.model.estimated_indexer_kv_bytes,
                                  da.indexer_layer_count,
                                  total_manifest_indexer_layers)
                            : 0ULL;
                    g.recurrent_ssm_est_bytes = sat_add_u64(sat_add_u64(dev_recr_bytes, dev_swa_bytes), dev_idx_bytes);
                } else {
                    g.n_kv_layers = 0u;
                    g.q3_k_eligible = (f.model.kv_row_align_gcd > 0u) && ((f.model.kv_row_align_gcd % 256u) == 0u);
                }
            } else {
                g.q3_k_eligible = (f.model.kv_row_align_gcd > 0u) && ((f.model.kv_row_align_gcd % 256u) == 0u);
                std::uint32_t n_dev_layers = 0u;
                if (!f.model.per_layer_device_map.empty()) {
                    const auto it_cnt = dev_layer_counts.find(d.device_idx);
                    n_dev_layers = (it_cnt != dev_layer_counts.end()) ? it_cnt->second : 0u;
                } else if (total_kv_layers > 0u) {
                    if (i + 1u == n_devs) {
                        n_dev_layers = (total_kv_layers > assigned_layers) ? (total_kv_layers - assigned_layers) : 0u;
                    } else {
                        n_dev_layers = static_cast<std::uint32_t>(std::floor(static_cast<double>(total_kv_layers) * shares[i]));
                    }
                    assigned_layers += n_dev_layers;
                }
                double kv_share = shares[i];
                if (!f.model.per_layer_device_map.empty()) {
                    const std::uint32_t denom = std::max(total_kv_layers, total_mapped_gpu_layers);
                    kv_share = (denom > 0u)
                        ? (static_cast<double>(n_dev_layers) / static_cast<double>(denom))
                        : 0.0;
                } else if (total_kv_layers > 0u) {
                    kv_share = static_cast<double>(n_dev_layers) / static_cast<double>(total_kv_layers);
                } else {
                    kv_share = 0.0;
                }
                if (total_kv_layers == 0u) {
                    g.n_kv_layers = 0u;
                } else if (!f.model.per_layer_device_map.empty() && total_mapped_gpu_layers > total_kv_layers) {
                    g.n_kv_layers = static_cast<std::uint32_t>(
                        std::llround(static_cast<double>(total_kv_layers) * kv_share));
                } else {
                    g.n_kv_layers = n_dev_layers;
                }
                g.full_kv_bytes = static_cast<std::uint64_t>(std::floor(static_cast<double>(ain.full_kv_bytes) * kv_share));
                g.f16_equiv_kv_bytes = static_cast<std::uint64_t>(std::floor(static_cast<double>(ain.f16_equiv_kv_bytes) * kv_share));
                g.f16_equiv_k_bytes = static_cast<std::uint64_t>(std::llround(static_cast<double>(g.f16_equiv_kv_bytes) * k_frac));
                g.recurrent_ssm_est_bytes = static_cast<std::uint64_t>(
                    std::floor(static_cast<double>(ain.recurrent_ssm_est_bytes) * shares[i]));
            }
            const bool dev_kv_quant_warm_ok =
                (f.topology.backend == BackendKind::Hip && f.topology.ext_caps.hip_kv_quant_warm) ||
                (f.topology.backend == BackendKind::Cuda && f.topology.ext_caps.cuda_kv_quant_warm) ||
                (f.topology.backend == BackendKind::Vulkan && f.topology.ext_caps.vulkan_kv_quant_warm);
            g.warm_quant_ext_supported = dev_kv_quant_warm_ok;
            g.warm_q8_0_eligible = (f.model.kv_row_align_gcd == 0u) || ((f.model.kv_row_align_gcd % 32u) == 0u);
            ain.per_gpu.push_back(g);
        }
    }

    const bool kv_geom_verified =
        !any_kv_quant_misaligned &&
        !(f.model.engine_facts_populated && f.model.n_layer_kv_full > 0u && !f.model.kv_geometry_valid);
    ain.model_kv_malformed =
        f.model.has_corrupt_kv_shape ||
        (f.model.kv_full_layers_certainty == CountCertainty::Malformed);
    const bool kv_shape_safe = !ain.model_kv_malformed &&
                               (f.model.kv_full_layers_certainty != CountCertainty::MissingKey) &&
                               kv_geom_verified;
    ain.b2_eligible = ain.flash_attn_enabled && kv_shape_safe &&
                      (ain.n_kv_layers > 0u) &&
                      (f.model.attn_topology != AttnTopology::Mla) &&
                      (f.model.attn_topology != AttnTopology::NativeSparseQsa);
    ain.q3_k_eligible = ain.b2_eligible && (f.model.kv_row_align_gcd > 0u) &&
                        ((f.model.kv_row_align_gcd % 256u) == 0u);
    ain.b1_eligible = (f.topology.physical_topology == PhysicalTopology::DiscreteGpu) && kv_shape_safe &&
                      (ain.n_kv_layers > 0u) &&
                      (f.model.attn_topology != AttnTopology::Mla);
    ain.preset_exact = (req.meta_preset_base == "exact") || req.strict_exact ||
                       (rt_hint && (rt_hint->ppr_preset == PprPresetMode::exact || rt_hint->strict_exact));
    ain.kv_auto_exact = ain.preset_exact ||
                        lookup_field_bool(
                            req, "pass.cap.joint_solver.kv_auto_exact",
                            (!is_explicit_auto_field(req, "pass.cap.joint_solver.kv_auto_exact") && rt_hint)
                                ? rt_hint->kv_auto_exact : false);
    ain.speculative_enabled = input.has_speculative_override
        ? input.speculative_override
        : (!req.explicit_spec_type.empty() && req.explicit_spec_type != "none" && req.explicit_spec_type != "off");
    ain.kv_type_explicit = !req.explicit_cache_type_k.empty() || !req.explicit_cache_type_v.empty();

    bool any_adreno = false;
    for (const auto & d : devs) {
        if (d.is_adreno) any_adreno = true;
    }
    const auto op_caps = aggregate_device_op_caps(f.topology.primary_device_idx, f.topology.per_device_op_caps);
    ain.q8_0_fa_supported = !any_adreno && (op_caps.supports_fa_q8_0 == TriStateCap::Supported);
    const bool backend_kv_quant_warm_ok =
        (f.topology.backend == BackendKind::Hip && f.topology.ext_caps.hip_kv_quant_warm) ||
        (f.topology.backend == BackendKind::Cuda && f.topology.ext_caps.cuda_kv_quant_warm) ||
        (f.topology.backend == BackendKind::Vulkan && f.topology.ext_caps.vulkan_kv_quant_warm);
    ain.warm_quant_ext_supported = !devs.empty() && backend_kv_quant_warm_ok;
    ain.warm_q8_0_eligible = (f.model.kv_row_align_gcd == 0u) || ((f.model.kv_row_align_gcd % 32u) == 0u);
    ain.is_row_split = input.is_row_split || !f.topology.multi_gpu_layer_split;
    ain.allow_hetero_per_gpu_cold = input.allow_hetero_per_gpu_cold;

    if (has_explicit_field(req, "pass.kv.tiered_m3.cold_dtype")) {
        ain.explicit_cold_dtype = parse_cold_dtype_lenient(
            lookup_field_str(req, "pass.kv.tiered_m3.cold_dtype", "off"));
    } else if (!is_explicit_auto_field(req, "pass.kv.tiered_m3.cold_dtype") &&
               rt_hint && rt_hint->sources.kv_b3_cold_dtype != ConfigSource::default_value) {
        ain.explicit_cold_dtype = rt_hint->kv_b3_cold_dtype;
    }
    if (has_explicit_field(req, "pass.kv.tiered_m3.sparse")) {
        ain.explicit_sparse = lookup_field_bool(req, "pass.kv.tiered_m3.sparse", false);
    } else if (!is_explicit_auto_field(req, "pass.kv.tiered_m3.sparse") &&
               rt_hint && rt_hint->sources.kv_b2_sparse != ConfigSource::default_value) {
        ain.explicit_sparse = rt_hint->kv_b2_sparse;
    }
    if (const auto wp = lookup_field_i64(req, "pass.kv.warm_cache.pages")) {
        if (*wp >= 0) ain.explicit_warm_pages = static_cast<std::uint32_t>(*wp);
    } else if (!is_explicit_auto_field(req, "pass.kv.warm_cache.pages") &&
               rt_hint && rt_hint->sources.kv_b3_warm_pages != ConfigSource::default_value) {
        ain.explicit_warm_pages = rt_hint->kv_b3_warm_pages;
    }
    if (has_explicit_field(req, "pass.kv.warm_cache.lag1")) {
        ain.explicit_warm_lag1 = lookup_field_bool(req, "pass.kv.warm_cache.lag1", false);
    } else if (!is_explicit_auto_field(req, "pass.kv.warm_cache.lag1") &&
               rt_hint && rt_hint->sources.kv_b3_warm_lag1 != ConfigSource::default_value) {
        ain.explicit_warm_lag1 = rt_hint->kv_b3_warm_lag1;
    }
    if (has_explicit_field(req, "pass.kv.warm_cache.dtype")) {
        bool ok = false;
        const auto wd = parse_kv_b3_warm_dtype(
            lookup_field_str(req, "pass.kv.warm_cache.dtype", "auto").c_str(), &ok);
        if (ok) ain.requested_warm_dtype = wd;
    } else if (!is_explicit_auto_field(req, "pass.kv.warm_cache.dtype") && rt_hint) {
        ain.requested_warm_dtype = rt_hint->kv_b3_warm_dtype;
    }

    const std::string disk_dir = is_explicit_auto_field(req, "pass.kv.disk_spill.dir")
        ? std::string()
        : lookup_field_str(req, "pass.kv.disk_spill.dir", rt_hint ? rt_hint->kv_disk_dir : std::string());
    const std::uint64_t kv_ram = is_explicit_auto_field(req, "pass.cap.joint_solver.kv_ram_budget")
        ? 0ULL
        : lookup_field_bytes(req, "pass.cap.joint_solver.kv_ram_budget")
              .value_or(rt_hint && rt_hint->kv_ram_budget.has_value() ? *rt_hint->kv_ram_budget : 0ULL);
    const std::uint64_t disk_budget = is_explicit_auto_field(req, "pass.kv.disk_spill.budget")
        ? (4ULL << 30)
        : lookup_field_bytes(req, "pass.kv.disk_spill.budget")
              .value_or(rt_hint ? rt_hint->kv_disk_budget : (4ULL << 30));
    if (!disk_dir.empty() && kv_ram > 0ULL && disk_budget >= kMinKvDiskBudgetBytes) {
        ain.disk_spill_enabled = true;
        ain.disk_spill_ram_cap_bytes = kv_ram;
        ain.disk_spill_budget_bytes = disk_budget;
        const std::uint64_t coalesce_b = std::min<std::uint64_t>(
            4ULL * kMiB, std::max<std::uint64_t>(kMiB, disk_budget / 2ULL));
        ain.disk_spill_staging_bytes = coalesce_b * 2ULL;
    }

    return ain;
}

HostBudgetPlanInput build_joint_host_budget_input(const JointCapacityInput & input,
                                                  const EnvClassificationResult & env_res,
                                                  const KvAutoPlanResult & kv_res,
                                                  const ResolvedRuntimeConfig * rt_hint) {
    HostBudgetPlanInput hin{};
    const auto & f = input.facts;
    const auto & req = input.request;
    if (f.host.host_ram_avail_bytes > 0ULL) {
        std::uint64_t avail = f.host.host_ram_avail_bytes;
        if (f.host.cgroup_v2_mem_limit_bytes > 0ULL) {
            avail = std::min(avail, f.host.cgroup_v2_mem_limit_bytes);
        }
        hin.initial_avail_host_bytes = avail;
    }
    hin.desktop_active = f.host.desktop_reserve_active;
    hin.ppr_active = f.topology.ppr_experts_enabled;
    hin.has_prompt_cache = f.workload.cache_prompt;
    hin.requested_cache_ram_mib = f.workload.cache_ram_mib;
    hin.fixed_overhead_bytes = f.fixed_overhead_bytes;
    hin.uma_shared_vram_bytes = f.uma_shared_vram_bytes;
    hin.kv_mode = kv_res.effective_mode;
    hin.kv_ram_budget_override = lookup_field_bytes(req, "pass.cap.joint_solver.kv_ram_budget");
    if (!hin.kv_ram_budget_override.has_value() &&
        !is_explicit_auto_field(req, "pass.cap.joint_solver.kv_ram_budget") &&
        rt_hint && rt_hint->kv_ram_budget.has_value()) {
        hin.kv_ram_budget_override = rt_hint->kv_ram_budget;
    }
    if (kv_res.effective_mode == KvOffloadMode::b1_hybrid ||
        kv_res.effective_mode == KvOffloadMode::b2_paged) {
        hin.kv_active_req_bytes = kv_res.est_host_kv_bytes;
    }
    if (input.streaming_host_backing_bytes > 0ULL) {
        hin.kv_active_req_bytes = sat_add_u64(hin.kv_active_req_bytes, input.streaming_host_backing_bytes);
        hin.ppr_active = true;
    }
    const bool is_uma = (f.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
                         f.topology.physical_topology == PhysicalTopology::WeakIgpu);
    const bool uma_hs_override = lookup_field_bool(
        req, "pass.guard.hw_compat.uma_host_hs",
        (!is_explicit_auto_field(req, "pass.guard.hw_compat.uma_host_hs") && rt_hint)
            ? rt_hint->hetero_uma_host_hs : false);
    std::optional<std::uint64_t> explicit_hs = lookup_field_bytes(req, "pass.cap.joint_solver.hs_budget");
    if (!explicit_hs.has_value() &&
        !is_explicit_auto_field(req, "pass.cap.joint_solver.hs_budget") &&
        rt_hint && rt_hint->scattered.hs_budget.is_explicit_value()) {
        explicit_hs = rt_hint->scattered.hs_budget.value;
    }
    hin.expert_hs_explicit_bytes = explicit_hs;
    hin.expert_hs_enabled = input.is_paged_moe && (!is_uma || uma_hs_override) &&
                            (!explicit_hs.has_value() || *explicit_hs > 0ULL);
    if (hin.expert_hs_enabled && f.model.total_expert_bytes > env_res.net_expert_vram_bytes) {
        hin.expert_hs_overflow_bytes = f.model.total_expert_bytes - env_res.net_expert_vram_bytes;
    }
    // Placement-aware PLE host accounting:
    // - Static PLE/n-gram table belongs to Host RAM only when lazy/host-resident or CPU-only
    //   (never double-counted on Host RAM when placed purely in GPU non-expert weights).
    // - Demand-paged lazy-mmap tables > 4 GiB that exceed half of usable host RAM are bounded
    //   to their active token-row working set instead of locking 100% of on-disk virtual size.
    // - Sequence PLE conv history belongs to Host RAM only when state is on Host (!kv_offload_gpu
    //   or CPU-only); when GPU-offloaded it is accounted once inside GPU fixed_non_full_state_bytes.
    const bool cpu_only_ple =
        f.topology.devices.empty() || f.topology.backend == BackendKind::Cpu ||
        (lookup_field_i64(req, "pass.guard.device_placement.ngl").value_or(-1) == 0);
    const bool ple_table_on_host = f.model.has_lazy_ple_table || cpu_only_ple;
    const bool ple_hist_on_host = cpu_only_ple || !f.workload.kv_offload_gpu;
    std::uint64_t ple_ref_host_usable = compute_host_usable_bytes(f.host);
    if (ple_ref_host_usable == 0ULL && is_uma && !f.topology.devices.empty()) {
        ple_ref_host_usable = f.topology.devices[0].vram_free_bytes;
    }
    const PleEffectiveHostTableBudget ple_tbl_eff = ple_table_on_host
        ? compute_effective_ple_host_table_bytes(
              f.model.ple_static_table_bytes, f.model.has_lazy_ple_table,
              f.model.n_vocab, f.workload.n_ctx_total, ple_ref_host_usable)
        : PleEffectiveHostTableBudget{};
    const std::uint64_t eff_ple_host_table = ple_tbl_eff.effective_bytes;
    const std::uint64_t eff_ple_host_hist = ple_hist_on_host ? f.model.estimated_ple_history_bytes : 0ULL;
    if (eff_ple_host_table > 0ULL || eff_ple_host_hist > 0ULL) {
        hin.ple_table_working_set_bytes = eff_ple_host_table;
        hin.ple_seq_history_bytes = eff_ple_host_hist;
        hin.ppr_active = true;
    }
    return hin;
}

PleEffectiveHostTableBudget compute_effective_ple_host_table_bytes(
    std::uint64_t ple_static_table_bytes,
    bool          has_lazy_ple_table,
    std::uint32_t n_vocab,
    std::uint32_t n_ctx_total,
    std::uint64_t host_usable_bytes) noexcept {
    PleEffectiveHostTableBudget out{};
    if (ple_static_table_bytes == 0ULL) {
        return out;
    }
    // Tensors <= 4 GiB (llama.cpp LLAMA_LAZY_MODE_AUTO auto_min_size) or non-lazy tables
    // load into physical RAM in full; tables that comfortably fit in <= 50% of usable host RAM
    // also reserve their full physical footprint for predictable zero-page-fault latency.
    if (!has_lazy_ple_table ||
        ple_static_table_bytes <= kLazyPleDemandPageThresholdBytes ||
        host_usable_bytes == 0ULL ||
        ple_static_table_bytes <= (host_usable_bytes / 2ULL)) {
        out.effective_bytes = ple_static_table_bytes;
        out.working_set_bounded = false;
        return out;
    }
    // Demand-paged lazy-mmap PLE table (> 4 GiB) on memory-constrained host/UMA:
    // bill 2x active token rows (covering prompt+gen diversity & OS readahead), clamped to
    // [min(256 MiB, static_size), min(static_size, max(256 MiB, host_usable / 4))].
    const std::uint64_t eff_vocab = (n_vocab > 0u) ? static_cast<std::uint64_t>(n_vocab) : 262144ULL;
    const std::uint64_t row_bytes = (ple_static_table_bytes + eff_vocab - 1ULL) / eff_vocab;
    const std::uint64_t active_tokens = std::min<std::uint64_t>(
        eff_vocab, std::max<std::uint64_t>(1024ULL, static_cast<std::uint64_t>(n_ctx_total)));
    const std::uint64_t raw_ws = sat_mul_u64(2ULL, sat_mul_u64(active_tokens, std::max<std::uint64_t>(1ULL, row_bytes)));
    const std::uint64_t floor_ws = std::min<std::uint64_t>(256ULL * kMiB, ple_static_table_bytes);
    const std::uint64_t cap_ws = std::min<std::uint64_t>(
        ple_static_table_bytes, std::max<std::uint64_t>(256ULL * kMiB, host_usable_bytes / 4ULL));
    const std::uint64_t bounded = std::clamp(raw_ws, floor_ws, std::max(floor_ws, cap_ws));
    out.effective_bytes = bounded;
    out.working_set_bounded = (bounded < ple_static_table_bytes);
    return out;
}

BuiltinMtpVramEstimate estimate_builtin_mtp_vram(
    const ExecutionFacts & facts,
    const DraftCandidateInfo * mtp_cand) noexcept {
    BuiltinMtpVramEstimate out{};
    const auto & m = facts.model;
    const bool has_mtp = (m.n_layer_nextn > 0u) && m.arch_supports_mtp_graph;
    if (!has_mtp) {
        return out;
    }

    // 1. NextN block weights (measured GGUF NextN weights -> candidate report -> conservative per-layer bound).
    if (m.nextn_weight_bytes > 0ULL) {
        out.weight_bytes = m.nextn_weight_bytes;
    } else if (mtp_cand != nullptr && mtp_cand->weight_vram_bytes > 0ULL) {
        out.weight_bytes = mtp_cand->weight_vram_bytes;
    } else {
        const std::uint64_t total_w = sat_add_u64(m.total_non_expert_bytes, m.total_expert_bytes);
        const std::uint32_t denom_layers = std::max<std::uint32_t>(
            1u, m.n_layer_physical + m.n_layer_nextn);
        const std::uint64_t avg_layer_bytes = (total_w > 0ULL) ? (total_w / denom_layers) : 0ULL;
        const std::uint64_t min_floor = sat_mul_u64(static_cast<std::uint64_t>(m.n_layer_nextn), 64ULL * kMiB);
        out.weight_bytes = std::max(sat_mul_u64(avg_layer_bytes, static_cast<std::uint64_t>(m.n_layer_nextn)), min_floor);
    }

    // 2. Independent NextN draft KV cache footprint (using draft cache_type_k/v rather than trunk types).
    const ggml_type d_tk = facts.has_explicit_draft_kv_types ? facts.draft_kv_type_k : GGML_TYPE_F16;
    const ggml_type d_tv = facts.has_explicit_draft_kv_types ? facts.draft_kv_type_v : GGML_TYPE_F16;
    std::uint64_t eff_total_cells = 4096ULL;
    if (facts.workload.n_ctx_total > 0u) {
        eff_total_cells = static_cast<std::uint64_t>(facts.workload.n_ctx_total);
    } else if (facts.workload.n_ctx_per_slot > 0u) {
        const std::uint64_t mult = facts.workload.kv_unified_requested
            ? 1ULL
            : static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, facts.workload.n_parallel));
        eff_total_cells = sat_mul_u64(static_cast<std::uint64_t>(facts.workload.n_ctx_per_slot), mult);
    }
    if (m.estimated_draft_kv_bytes > 0ULL && !facts.has_explicit_draft_kv_types) {
        out.kv_bytes = m.estimated_draft_kv_bytes;
    } else if (mtp_cand != nullptr && mtp_cand->kv_vram_bytes > 0ULL && !facts.has_explicit_draft_kv_types) {
        out.kv_bytes = mtp_cand->kv_vram_bytes;
    } else {
        std::uint64_t from_manifest = 0ULL;
        for (const auto & lr : m.layer_resources) {
            if (lr.role != LayerRole::NextNDraft) {
                continue;
            }
            std::uint64_t row_b = 0ULL;
            if (facts.has_explicit_draft_kv_types && lr.head_count_kv > 0u && lr.key_dim > 0u) {
                std::uint64_t rk = 0ULL;
                std::uint64_t rv = 0ULL;
                const std::uint32_t k_elems = lr.head_count_kv * lr.key_dim;
                const std::uint32_t v_elems =
                    (lr.kv_layout == KvStorageLayout::KOnlyDeclared) ? 0u : (lr.head_count_kv * lr.val_dim);
                if (safe_ggml_row_size(d_tk, k_elems, rk) &&
                    (v_elems == 0u || safe_ggml_row_size(d_tv, v_elems, rv))) {
                    row_b = sat_add_u64(rk, rv);
                }
            }
            if (row_b == 0ULL && lr.kv_bytes_per_token_f16 > 0ULL) {
                row_b = lr.kv_bytes_per_token_f16;
                if (facts.has_explicit_draft_kv_types &&
                    (d_tk != GGML_TYPE_F16 || d_tv != GGML_TYPE_F16)) {
                    std::uint64_t f16_ref = 0ULL;
                    std::uint64_t k_ref = 0ULL;
                    std::uint64_t v_ref = 0ULL;
                    if (safe_ggml_row_size(GGML_TYPE_F16, 256u, f16_ref) && f16_ref > 0ULL &&
                        safe_ggml_row_size(d_tk, 256u, k_ref) &&
                        safe_ggml_row_size(d_tv, 256u, v_ref)) {
                        row_b = scale_u64_ratio(row_b, sat_add_u64(k_ref, v_ref), sat_mul_u64(f16_ref, 2ULL));
                    }
                }
            }
            if (row_b > 0ULL) {
                from_manifest = sat_add_u64(from_manifest, sat_mul_u64(row_b, eff_total_cells));
            }
        }
        auto scale_f16_kv_for_draft_types = [&](std::uint64_t f16_bytes) -> std::uint64_t {
            if (f16_bytes == 0ULL || !facts.has_explicit_draft_kv_types ||
                (d_tk == GGML_TYPE_F16 && d_tv == GGML_TYPE_F16)) {
                return f16_bytes;
            }
            std::uint64_t f16_ref = 0ULL;
            std::uint64_t k_ref = 0ULL;
            std::uint64_t v_ref = 0ULL;
            if (safe_ggml_row_size(GGML_TYPE_F16, 256u, f16_ref) && f16_ref > 0ULL &&
                safe_ggml_row_size(d_tk, 256u, k_ref) &&
                safe_ggml_row_size(d_tv, 256u, v_ref)) {
                return scale_u64_ratio(f16_bytes, sat_add_u64(k_ref, v_ref), sat_mul_u64(f16_ref, 2ULL));
            }
            return f16_bytes;
        };
        if (from_manifest > 0ULL) {
            out.kv_bytes = from_manifest;
        } else if (m.estimated_draft_kv_bytes > 0ULL) {
            // Only scale estimated_draft_kv_bytes when it holds an F16 baseline; if pre-load
            // probing already computed it using eff_draft_type_k/v, never scale it a second time.
            out.kv_bytes = m.draft_kv_bytes_already_typed
                ? m.estimated_draft_kv_bytes
                : std::max<std::uint64_t>(1ULL * kMiB, scale_f16_kv_for_draft_types(m.estimated_draft_kv_bytes));
        } else if (mtp_cand != nullptr && mtp_cand->kv_vram_bytes > 0ULL) {
            out.kv_bytes = mtp_cand->kv_vram_bytes;
        } else if (facts.f16_equiv_kv_bytes > 0ULL || facts.estimated_kv_bytes > 0ULL) {
            const std::uint64_t base_kv = (facts.f16_equiv_kv_bytes > 0ULL)
                ? facts.f16_equiv_kv_bytes : facts.estimated_kv_bytes;
            const std::uint32_t kv_denom = std::max<std::uint32_t>(
                1u, (m.n_layer_kv_full > 0u ? m.n_layer_kv_full : m.n_layer_logical) + m.n_layer_nextn);
            const std::uint64_t f16_layer_kv = std::max<std::uint64_t>(
                16ULL * kMiB,
                sat_mul_u64(base_kv / kv_denom, static_cast<std::uint64_t>(m.n_layer_nextn)));
            out.kv_bytes = std::max<std::uint64_t>(1ULL * kMiB, scale_f16_kv_for_draft_types(f16_layer_kv));
        } else {
            out.kv_bytes = sat_mul_u64(static_cast<std::uint64_t>(m.n_layer_nextn), 16ULL * kMiB);
        }
    }

    // 3. Independent NextN draft indexer cache footprint (honoring draft_kv_type_k when manifest present).
    std::uint64_t manifest_idx_bytes = 0ULL;
    if (facts.has_explicit_draft_kv_types && m.indexer_head_dim > 0u && m.indexer_kpool_row > 0u) {
        const std::uint32_t idx_row_elems = m.indexer_head_dim * m.indexer_kpool_row;
        std::uint64_t idx_row_b = 0ULL;
        if (idx_row_elems > 0u && safe_ggml_row_size(d_tk, idx_row_elems, idx_row_b) && idx_row_b > 0ULL) {
            for (const auto & lr : m.layer_resources) {
                if (lr.role == LayerRole::NextNDraft && lr.has_indexer_cache) {
                    manifest_idx_bytes = sat_add_u64(manifest_idx_bytes, sat_mul_u64(idx_row_b, eff_total_cells));
                }
            }
        }
    }
    out.indexer_bytes = (manifest_idx_bytes > 0ULL) ? manifest_idx_bytes : m.estimated_draft_indexer_kv_bytes;

    // 4. Mutually-exclusive resident draft bytes vs compute/shared-head workspace slack.
    out.resident_bytes = sat_add_u64(sat_add_u64(out.weight_bytes, out.kv_bytes), out.indexer_bytes);

    if (mtp_cand != nullptr && mtp_cand->compute_slack_bytes > 0ULL) {
        out.compute_slack_bytes = mtp_cand->compute_slack_bytes;
    } else {
        const std::uint64_t vocab_logits = (m.n_vocab > 0u)
            ? sat_mul_u64(static_cast<std::uint64_t>(m.n_vocab), 64ULL * sizeof(float))
            : 0ULL;
        out.compute_slack_bytes = std::max<std::uint64_t>(64ULL * kMiB, sat_add_u64(32ULL * kMiB, vocab_logits));
    }

    out.total_bytes = sat_add_u64(out.resident_bytes, out.compute_slack_bytes);
    return out;
}

// ============================================================================
// Atomic cap.joint_solver wrapper
// ============================================================================

std::uint8_t kv_auto_tier_to_plan_code(KvAutoTier tier) noexcept {
    switch (tier) {
        case KvAutoTier::l0_tier_a:    return 0u;
        case KvAutoTier::l1_b2_sparse: return 1u;
        case KvAutoTier::l2_m3_1_q4:   return 2u;
        case KvAutoTier::l2_m3_1_q3k:  return 2u;
        case KvAutoTier::l3_m3_2_q3:   return 3u;
        case KvAutoTier::l4_m3_2_q2:   return 4u;
        case KvAutoTier::b1_hybrid:    return 5u;
        case KvAutoTier::fail_closed:  return 6u;
    }
    return 0u;
}

JointCapacityPlan solve_joint_capacity_plan(const JointCapacityInput & input) {
    JointCapacityPlan out{};
    const auto & f = input.facts;
    const auto & req = input.request;
    const ResolvedRuntimeConfig * rt = input.resolved_rt_hint ? &(*input.resolved_rt_hint) : nullptr;

    // 1. Unified environment classification.
    const EnvClassificationInput ein = build_env_classification_input(f, req);
    out.env_classification = classify_runtime_env(ein);
    out.derived_env_class = derive_policy_env_class(
        out.env_classification.env_class, f.topology.physical_topology);

    // Malformed / corrupt KV geometry MUST fail closed immediately and NEVER fall through to L0.
    if (f.model.has_corrupt_kv_shape || f.model.kv_full_layers_certainty == CountCertainty::Malformed) {
        out.feasible = false;
        out.reason = "malformed_kv_geometry";
        out.error = "Corrupt or malformed model KV geometry cannot be admitted into capacity planning";
        out.kv_auto_plan.feasible = false;
        out.kv_auto_plan.route = KvAutoRoute::fail_closed;
        out.kv_auto_plan.tier = KvAutoTier::fail_closed;
        out.kv_auto_plan.reason = out.reason;
        out.kv_auto_plan.error = out.error;
        return out;
    }
    if (f.model.kv_full_layers_certainty == CountCertainty::MissingKey &&
        f.model.n_layer_logical == 0u && f.estimated_kv_bytes == 0ULL) {
        out.feasible = false;
        out.reason = "missing_kv_layer_count";
        out.error = "Missing model layer metadata prevents safe KV capacity upper-bound quoting";
        out.kv_auto_plan.feasible = false;
        out.kv_auto_plan.route = KvAutoRoute::fail_closed;
        out.kv_auto_plan.tier = KvAutoTier::fail_closed;
        out.kv_auto_plan.reason = out.reason;
        out.kv_auto_plan.error = out.error;
        return out;
    }

    // 2. Unified KV auto tier & multi-GPU mixed-tier planning (VramPlacementPlanner::plan_kv_auto).
    KvAutoPlanInput kv_in = input.kv_auto_input.has_value()
        ? *input.kv_auto_input
        : build_joint_kv_auto_input(input, out.env_classification.env_class, rt);

    // When active_draft is explicitly bound on a caller-supplied KvAutoPlanInput, deduct that
    // candidate's exact draft resident VRAM and workspace slack before running plan_kv_auto!
    if (input.kv_auto_input.has_value() && input.active_draft.has_value()) {
        const std::uint64_t dv = input.active_draft->draft_vram_bytes;
        const std::uint64_t dslack = input.active_draft->draft_compute_slack_bytes;
        if (dv > 0ULL) {
            const std::int32_t ddev = (input.active_draft->target_device_idx >= 0)
                ? input.active_draft->target_device_idx
                : f.topology.primary_device_idx;
            kv_in.live_free_pre_kv_bytes = sat_sub_u64(kv_in.live_free_pre_kv_bytes, dv);
            for (auto & pg : kv_in.per_gpu) {
                if (pg.device_index == ddev) {
                    pg.live_free_pre_kv_bytes = sat_sub_u64(pg.live_free_pre_kv_bytes, dv);
                }
            }
        }
        if (dslack > 0ULL) {
            kv_in.estimated_compute_workspace_bytes =
                sat_add_u64(kv_in.estimated_compute_workspace_bytes, dslack);
        }
    }

    out.kv_auto_plan = VramPlacementPlanner::plan_kv_auto(kv_in);

    // 3. Multi-GPU pre-KV hybrid B1 placement (evaluated when SamplePoint1 devices supplied,
    //    but only gates feasibility & layer masks when B1 hybrid is actually selected!).
    const bool b1_selected =
        (out.kv_auto_plan.effective_mode == KvOffloadMode::b1_hybrid) ||
        (out.kv_auto_plan.tier == KvAutoTier::b1_hybrid);
    if (!input.pre_kv_devices.empty()) {
        const std::uint64_t host_usable = (kv_in.host_avail_bytes > 0ULL)
            ? kv_in.host_avail_bytes
            : compute_host_usable_bytes(f.host);
        out.pre_kv_multi_gpu_plan = VramPlacementPlanner::plan_pre_kv_multi_gpu(
            input.pre_kv_devices, host_usable, kv_in.is_row_split);
    }

    // 4. Post-KV single-deduction VRAM settlement (when SamplePoint2 devices supplied).
    out.post_kv_settled.reserve(input.post_kv_devices.size());
    for (const auto & sp2 : input.post_kv_devices) {
        out.post_kv_settled.push_back(VramPlacementPlanner::settle_post_kv(sp2));
    }

    // 5. 4-tier waterfall host RAM budget planning (plan_host_budgets).
    // Always refresh candidate-dependent KV mode & active host KV / Streaming backing demand
    // whenever candidate state changes, even if a caller supplied a base HostBudgetPlanInput.
    HostBudgetPlanInput host_in = input.host_budget_input.has_value()
        ? *input.host_budget_input
        : build_joint_host_budget_input(input, out.env_classification, out.kv_auto_plan, rt);
    if (input.host_budget_input.has_value()) {
        std::uint64_t cand_active_host_kv = 0ULL;
        if (out.kv_auto_plan.effective_mode == KvOffloadMode::b1_hybrid ||
            out.kv_auto_plan.effective_mode == KvOffloadMode::b2_paged) {
            cand_active_host_kv = out.kv_auto_plan.est_host_kv_bytes;
        }
        cand_active_host_kv = sat_add_u64(cand_active_host_kv, input.streaming_host_backing_bytes);
        if (out.kv_auto_plan.effective_mode != input.host_budget_input->kv_mode ||
            input.streaming_host_backing_bytes > 0ULL ||
            input.active_draft.has_value()) {
            host_in.kv_mode = out.kv_auto_plan.effective_mode;
            host_in.kv_active_req_bytes = cand_active_host_kv;
            if (cand_active_host_kv > 0ULL) {
                host_in.ppr_active = true;
            }
        }
        const bool cpu_only_ple_ov =
            f.topology.devices.empty() || f.topology.backend == BackendKind::Cpu ||
            (lookup_field_i64(req, "pass.guard.device_placement.ngl").value_or(-1) == 0);
        const bool ple_table_on_host_ov = f.model.has_lazy_ple_table || cpu_only_ple_ov;
        const bool ple_hist_on_host_ov = cpu_only_ple_ov || !f.workload.kv_offload_gpu;
        const bool is_uma_ple_ov =
            (f.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
             f.topology.physical_topology == PhysicalTopology::WeakIgpu);
        std::uint64_t ple_ref_usable_ov = compute_host_usable_bytes(f.host);
        if (ple_ref_usable_ov == 0ULL && is_uma_ple_ov && !f.topology.devices.empty()) {
            ple_ref_usable_ov = f.topology.devices[0].vram_free_bytes;
        }
        if (host_in.ple_table_working_set_bytes == 0ULL && ple_table_on_host_ov &&
            f.model.ple_static_table_bytes > 0ULL) {
            const auto ple_eff_ov = compute_effective_ple_host_table_bytes(
                f.model.ple_static_table_bytes, f.model.has_lazy_ple_table,
                f.model.n_vocab, f.workload.n_ctx_total, ple_ref_usable_ov);
            host_in.ple_table_working_set_bytes = ple_eff_ov.effective_bytes;
            host_in.ppr_active = true;
        }
        if (host_in.ple_seq_history_bytes == 0ULL && ple_hist_on_host_ov &&
            f.model.estimated_ple_history_bytes > 0ULL) {
            host_in.ple_seq_history_bytes = f.model.estimated_ple_history_bytes;
            host_in.ppr_active = true;
        }
    }
    out.host_budget_plan = plan_host_budgets(host_in);

    out.expert_hs_budget_bytes = out.host_budget_plan.expert_hs_budget_bytes;
    out.kv_cold_pool_bytes = out.host_budget_plan.kv_cold_pool_bytes;
    out.ple_host_reserved_bytes = out.host_budget_plan.ple_host_reserved_bytes;
    out.ple_host_table_reserved_bytes = host_in.ple_table_working_set_bytes;
    out.ple_preempted_hs = out.host_budget_plan.ple_preempted_hs;
    out.ple_lazy_mmap_bounded =
        f.model.has_lazy_ple_table &&
        host_in.ple_table_working_set_bytes > 0ULL &&
        host_in.ple_table_working_set_bytes < f.model.ple_static_table_bytes;
    const bool is_opportunistic_passthrough =
        (out.host_budget_plan.reason == "ppr_inactive_passthrough" ||
         out.host_budget_plan.reason == "kv_offload_mode_off_passthrough") &&
        out.host_budget_plan.os_safety_reserve_bytes == 0ULL &&
        out.host_budget_plan.expert_hs_budget_bytes == 0ULL &&
        out.host_budget_plan.kv_active_req_bytes == 0ULL &&
        out.host_budget_plan.ple_host_reserved_bytes == 0ULL;
    out.host_budget_reserved_bytes = is_opportunistic_passthrough
        ? 0ULL
        : sat_add_u64(
              out.host_budget_plan.os_safety_reserve_bytes,
              sat_add_u64(
                  sat_add_u64(out.host_budget_plan.expert_hs_budget_bytes,
                              out.host_budget_plan.kv_pool_total_bytes),
                  out.host_budget_plan.ple_host_reserved_bytes));

    // 6. Warm cache summary directly from plan_kv_auto().
    out.warm_pages = out.kv_auto_plan.warm_pages;
    out.warm_lag1 = out.kv_auto_plan.warm_lag1;
    out.warm_dtype = out.kv_auto_plan.warm_dtype;
    out.est_warm_gpu_bytes = out.kv_auto_plan.est_warm_gpu_bytes;

    // 7. Feasibility & reason aggregation (B1 pre-KV feasibility gates ONLY when B1 is selected).
    if (!out.kv_auto_plan.feasible) {
        out.feasible = false;
        out.error = out.kv_auto_plan.error;
        out.reason = out.kv_auto_plan.reason;
    } else if (b1_selected && !input.pre_kv_devices.empty() && !out.pre_kv_multi_gpu_plan.feasible) {
        out.feasible = false;
        out.error = out.pre_kv_multi_gpu_plan.error;
        out.reason = out.pre_kv_multi_gpu_plan.reason;
    } else if (!out.host_budget_plan.feasible) {
        out.feasible = false;
        out.error = out.host_budget_plan.error;
        out.reason = out.host_budget_plan.reason;
    } else {
        out.feasible = true;
        out.reason = out.kv_auto_plan.reason;
    }

    // 8. Speculative fallback chain (C1..C6).
    const bool tiered_cold_or_sparse =
        (out.kv_auto_plan.effective_mode == KvOffloadMode::b2_paged) &&
        (out.kv_auto_plan.cold_dtype != KvB3ColdDtype::off || out.kv_auto_plan.sparse_enabled);
    const bool explicit_spec_none =
        (req.explicit_spec_type == "none" || req.explicit_spec_type == "off");
    const bool explicit_spec_active = !req.explicit_spec_type.empty() && !explicit_spec_none;
    const std::string spec_mode_default = resolve_preset_default(req, "off", "auto", "auto", "off");
    const std::string spec_mode =
        (has_explicit_field(req, "pass.spec.auto_select.mode") ||
         is_explicit_auto_field(req, "pass.spec.auto_select.mode"))
            ? lookup_field_str(req, "pass.spec.auto_select.mode", spec_mode_default)
            : (rt ? rt->spec_auto : spec_mode_default);
    const std::string kv_mode_default = resolve_preset_default(req, "tier_a", "auto", "auto", "tier_a");
    const std::string req_kv_mode =
        (has_explicit_field(req, "pass.cap.joint_solver.kv_offload_mode") ||
         is_explicit_auto_field(req, "pass.cap.joint_solver.kv_offload_mode"))
            ? lookup_field_str(req, "pass.cap.joint_solver.kv_offload_mode", kv_mode_default)
            : (rt ? std::string(kv_offload_mode_name(rt->kv_offload_mode)) : kv_mode_default);
    const bool req_kv_auto_exact =
        req.meta_preset_base == "exact" || req.strict_exact ||
        lookup_field_bool(
            req, "pass.cap.joint_solver.kv_auto_exact",
            (!is_explicit_auto_field(req, "pass.cap.joint_solver.kv_auto_exact") && rt)
                ? (rt->kv_auto_exact || rt->strict_exact) : false);
    const std::string req_cold_dtype =
        has_explicit_field(req, "pass.kv.tiered_m3.cold_dtype")
            ? lookup_field_str(req, "pass.kv.tiered_m3.cold_dtype", "off")
            : ((!is_explicit_auto_field(req, "pass.kv.tiered_m3.cold_dtype") && rt)
                   ? std::string(kv_b3_cold_dtype_name(rt->kv_b3_cold_dtype)) : std::string("off"));
    const bool req_sparse = lookup_field_bool(
        req, "pass.kv.tiered_m3.sparse",
        (!is_explicit_auto_field(req, "pass.kv.tiered_m3.sparse") && rt)
            ? rt->kv_b2_sparse : false);
    const bool legacy_spec_blocked =
        req.legacy_entrypoint_compat && !explicit_spec_active &&
        (req.meta_preset_base == "exact" || req_kv_auto_exact ||
         req_kv_mode == "b2_paged" ||
         (has_explicit_field(req, "pass.kv.tiered_m3.cold_dtype") && req_cold_dtype != "off") ||
         req_sparse);
    const bool spec_yield_allowed = !explicit_spec_active && !explicit_spec_none && (spec_mode == "auto");
    const bool spec_auto_enabled = !explicit_spec_none && !legacy_spec_blocked &&
                                   ((spec_mode != "off") || explicit_spec_active);
    out.spec_fallback_chain = build_spec_fallback_chain(
        f, req, tiered_cold_or_sparse || legacy_spec_blocked, spec_auto_enabled, spec_yield_allowed);
    for (const auto & step : out.spec_fallback_chain) {
        if (step.eligible) {
            out.selected_spec_kind = step.spec_kind;
            out.selected_draft_source = step.source_kind;
            break;
        }
    }

    // 9. Exact per-device plan slices (respecting explicit active_draft & keeping weight_cs_bytes distinct from VRAM cap).
    std::vector<DeviceFacts> sorted_devs = f.topology.devices;
    std::sort(sorted_devs.begin(), sorted_devs.end(), [](const DeviceFacts & a, const DeviceFacts & b) {
        return a.device_idx < b.device_idx;
    });

    std::map<int, const PerGpuKvPlan *> per_gpu_kv_map;
    for (const auto & pg : out.kv_auto_plan.per_gpu) {
        per_gpu_kv_map[pg.device_index] = &pg;
    }
    std::map<int, const GpuDeviceKvBudget *> per_gpu_in_map;
    for (const auto & gi : kv_in.per_gpu) {
        per_gpu_in_map[gi.device_index] = &gi;
    }
    std::map<int, const VramSettledBudget *> post_kv_map;
    for (std::size_t i = 0u; i < input.post_kv_devices.size() && i < out.post_kv_settled.size(); ++i) {
        post_kv_map[input.post_kv_devices[i].device_index] = &out.post_kv_settled[i];
    }

    std::int32_t eff_draft_dev = -1;
    std::uint64_t eff_draft_bytes = 0ULL;
    if (input.active_draft.has_value()) {
        // Explicit active candidate draft: zero-cost ngram or None strictly uses 0 bytes!
        eff_draft_bytes = input.active_draft->draft_vram_bytes;
        eff_draft_dev = input.active_draft->target_device_idx;
    } else {
        eff_draft_dev = input.draft_device_idx;
        eff_draft_bytes = input.draft_vram_reserve_bytes;
        if (eff_draft_bytes == 0ULL && !out.selected_spec_kind.empty()) {
            for (const auto & step : out.spec_fallback_chain) {
                if (step.eligible && step.spec_kind == out.selected_spec_kind) {
                    eff_draft_bytes = step.draft_vram_bytes;
                    if (eff_draft_dev < 0) eff_draft_dev = step.target_device_idx;
                    break;
                }
            }
        }
    }

    const bool fa_active = kv_in.flash_attn_enabled;
    const std::size_t n_devs = sorted_devs.size();

    if (n_devs == 0u && !out.kv_auto_plan.per_gpu.empty()) {
        std::int32_t eff_primary_pg = out.kv_auto_plan.per_gpu.front().device_index;
        for (const auto & pg : out.kv_auto_plan.per_gpu) {
            if (pg.device_index == f.topology.primary_device_idx) {
                eff_primary_pg = pg.device_index;
                break;
            }
        }
        for (const auto & pg : out.kv_auto_plan.per_gpu) {
            PerDevicePlanSlice slice{};
            slice.device_idx = pg.device_index;
            slice.mem_pool_id = static_cast<std::uint32_t>(std::max(0, pg.device_index));
            slice.kv_gpu_bytes = pg.est_gpu_kv_bytes;
            if (auto it_gi = per_gpu_in_map.find(pg.device_index); it_gi != per_gpu_in_map.end()) {
                slice.fixed_non_full_state_bytes = it_gi->second->recurrent_ssm_est_bytes;
            }
            std::uint64_t cap_rem = sat_sub_u64(pg.vram_avail_bytes, pg.est_gpu_kv_bytes);
            if (auto it_p = post_kv_map.find(pg.device_index); it_p != post_kv_map.end()) {
                cap_rem = it_p->second->net_expert_vram_bytes;
            }
            if (auto it_gi = per_gpu_in_map.find(pg.device_index); it_gi != per_gpu_in_map.end() &&
                it_gi->second->paged_expert_bytes > 0ULL) {
                slice.weight_cs_bytes = std::min(cap_rem, it_gi->second->paged_expert_bytes);
            } else {
                slice.weight_cs_bytes = std::min(
                    cap_rem,
                    sat_add_u64(gpu_resident_non_expert_bytes_of(f.model), f.model.total_expert_bytes));
            }
            if (eff_draft_bytes > 0ULL &&
                (pg.device_index == eff_draft_dev || (eff_draft_dev < 0 && pg.device_index == eff_primary_pg))) {
                slice.draft_vram_bytes = eff_draft_bytes;
            }
            slice.kv_tier_code = kv_auto_tier_to_plan_code(pg.tier);
            slice.kv_cold_dtype = kv_b3_cold_dtype_name(pg.cold_dtype);
            slice.kv_sparse_enabled = out.kv_auto_plan.sparse_enabled;
            slice.kv_unified = f.workload.kv_unified_requested ||
                               (out.kv_auto_plan.effective_mode == KvOffloadMode::b2_paged);
            slice.flash_attn_active = fa_active;
            out.per_device_slices.push_back(std::move(slice));
        }
    } else {
        const std::int64_t eff_ngl_j = lookup_field_i64(req, "pass.guard.device_placement.ngl").value_or(-1);
        const bool gpu_weights_on_dev = (eff_ngl_j != 0);
        std::vector<double> dev_shares(n_devs, 0.0);
        bool used_split = false;
        if (req.explicit_tensor_split.size() == n_devs) {
            double ssum = 0.0;
            for (double w : req.explicit_tensor_split) ssum += w;
            if (ssum > 0.0) {
                for (std::size_t i = 0u; i < n_devs; ++i) {
                    dev_shares[i] = req.explicit_tensor_split[i] / ssum;
                }
                used_split = true;
            }
        }
        if (!used_split) {
            std::uint64_t total_free_devs = 0ULL;
            for (const auto & d : sorted_devs) {
                total_free_devs = sat_add_u64(total_free_devs, d.vram_free_bytes);
            }
            for (std::size_t i = 0u; i < n_devs; ++i) {
                dev_shares[i] = (total_free_devs > 0ULL)
                    ? (static_cast<double>(sorted_devs[i].vram_free_bytes) / static_cast<double>(total_free_devs))
                    : (1.0 / static_cast<double>(n_devs));
            }
        }
        std::int32_t eff_primary_dev = sorted_devs.empty() ? f.topology.primary_device_idx : sorted_devs.front().device_idx;
        for (const auto & d : sorted_devs) {
            if (d.device_idx == f.topology.primary_device_idx) {
                eff_primary_dev = d.device_idx;
                break;
            }
        }
        const std::uint64_t total_cs_cap = !gpu_weights_on_dev
            ? 0ULL
            : (input.is_paged_moe
                   ? std::min(f.model.total_expert_bytes, out.env_classification.net_expert_vram_bytes)
                   : f.model.total_expert_bytes);

        double max_pct = 0.0;
        {
            const std::string pct_s = lookup_field_str(req, "pass.guard.desktop_vram.max_pct", "");
            if (!pct_s.empty()) {
                char * end = nullptr;
                const double parsed = std::strtod(pct_s.c_str(), &end);
                if (end != pct_s.c_str() && std::isfinite(parsed)) {
                    max_pct = parsed;
                }
            }
        }
        const std::uint64_t explicit_drv =
            lookup_field_bytes(req, "pass.guard.desktop_vram.driver_reserve").value_or(0ULL);
        const std::uint64_t eff_drv = (explicit_drv > 0ULL) ? explicit_drv : f.driver_misc_reserve_bytes;

        const std::uint64_t eff_draft_slack =
            input.active_draft.has_value() ? input.active_draft->draft_compute_slack_bytes : 0ULL;
        const std::uint64_t eff_workspace_upper = sat_add_u64(f.compute_workspace_bytes, eff_draft_slack);
        const std::uint64_t gpu_non_exp_total = !gpu_weights_on_dev
            ? 0ULL
            : gpu_resident_non_expert_bytes_of(f.model);
        std::uint32_t host_pool_id = f.topology.host_mem_pool_id;
        if (!f.topology.pool_map.devices.empty()) {
            host_pool_id = f.topology.pool_map.host_mem_pool_id;
        } else {
            for (const auto & d_uma : sorted_devs) {
                if (d_uma.is_unified_memory) {
                    host_pool_id = d_uma.mem_pool_id;
                    break;
                }
            }
        }
        // Strip os_safety_reserve_bytes on shared UMA pools because authorized pool ceiling D
        // already accounts for hard_floor + gui_delta + uma_reserve once (single-deduction contract).
        const std::uint64_t eff_host_quota_no_os =
            sat_sub_u64(out.host_budget_reserved_bytes, out.host_budget_plan.os_safety_reserve_bytes);

        std::vector<std::uint64_t> slice_non_exp_vec(n_devs, 0ULL);
        std::vector<std::uint64_t> slice_exp_vec(n_devs, 0ULL);
        std::vector<std::uint64_t> slice_dev_ceil_vec(n_devs, 0ULL);
        std::vector<bool> slice_dev_known_vec(n_devs, false);

        std::vector<ConflictDiagnostic> slice_budget_diags;
        const auto resolved_pbudgets = !input.precomputed_pool_budgets.empty()
            ? input.precomputed_pool_budgets
            : resolve_all_pool_budgets(req, f, nullptr, slice_budget_diags);
        std::map<std::uint32_t, const PoolBudgetResult *> pool_budget_by_id;
        std::map<std::int32_t, const DeviceBudgetResult *> dev_budget_by_idx;
        for (const auto & pb : resolved_pbudgets) {
            pool_budget_by_id[pb.mem_pool_id] = &pb;
            for (const auto & dr : pb.per_device) {
                dev_budget_by_idx[dr.device_idx] = &dr;
            }
        }

        for (std::size_t i = 0u; i < n_devs; ++i) {
            const auto & d = sorted_devs[i];
            const double share = dev_shares[i];

            bool dev_known = d.vram_free_known || (d.vram_free_bytes > 0ULL);
            std::uint64_t dev_pool_ceiling = 0ULL;
            if (const auto bit = dev_budget_by_idx.find(d.device_idx); bit != dev_budget_by_idx.end()) {
                dev_known = bit->second->capacity_known;
                dev_pool_ceiling = bit->second->authorized_d_bytes;
            } else {
                const bool dev_disp = d.is_primary_display || d.is_display_active_or_unknown;
                const std::uint64_t dev_res = sat_add_u64(eff_drv, dev_disp ? f.safety_headroom_bytes : 0ULL);
                dev_pool_ceiling = sat_sub_u64(d.vram_free_bytes, dev_res);
                if (max_pct >= 50.0 && max_pct <= 99.5 && d.vram_total_bytes > 0ULL) {
                    const std::uint64_t pct_cap = delta_from_total_pct(
                        d.vram_total_bytes, sat_sub_u64(d.vram_total_bytes, d.vram_free_bytes),
                        std::min(max_pct, kHardPoolPctCeiling));
                    dev_pool_ceiling = std::min(dev_pool_ceiling, pct_cap);
                }
                if (d.device_vram_cap_bytes > 0ULL) {
                    dev_pool_ceiling = std::min(dev_pool_ceiling, d.device_vram_cap_bytes);
                }
            }
            slice_dev_ceil_vec[i] = dev_pool_ceiling;
            slice_dev_known_vec[i] = dev_known;

            PerDevicePlanSlice slice{};
            slice.device_idx = d.device_idx;
            slice.mem_pool_id = d.mem_pool_id;
            slice.stable_device_id = d.stable_device_id;
            if (eff_draft_bytes > 0ULL &&
                (d.device_idx == eff_draft_dev ||
                 (eff_draft_dev < 0 && d.device_idx == eff_primary_dev))) {
                slice.draft_vram_bytes = eff_draft_bytes;
            }

            const std::uint64_t non_exp_i = static_cast<std::uint64_t>(
                std::floor(static_cast<double>(gpu_non_exp_total) * share));
            const std::uint64_t eff_non_exp_i = f.model_weights_already_in_baseline ? 0ULL : non_exp_i;
            const std::uint64_t target_exp_i = static_cast<std::uint64_t>(
                std::floor(static_cast<double>(total_cs_cap) * share));
            const std::uint64_t dev_ws_i =
                (d.device_idx == eff_primary_dev) ? eff_workspace_upper : 0ULL;
            const std::uint64_t dev_uma_host_i =
                (d.is_unified_memory && d.mem_pool_id == host_pool_id) ? eff_host_quota_no_os : 0ULL;

            std::uint64_t exp_i = 0ULL;
            if (auto it_pg = per_gpu_kv_map.find(d.device_idx); it_pg != per_gpu_kv_map.end()) {
                const PerGpuKvPlan & pg = *it_pg->second;
                slice.kv_gpu_bytes = pg.est_gpu_kv_bytes;
                slice.kv_tier_code = kv_auto_tier_to_plan_code(pg.tier);
                slice.kv_cold_dtype = kv_b3_cold_dtype_name(pg.cold_dtype);
                if (auto it_gi = per_gpu_in_map.find(d.device_idx); it_gi != per_gpu_in_map.end()) {
                    slice.fixed_non_full_state_bytes = it_gi->second->recurrent_ssm_est_bytes;
                }
                std::uint64_t exp_cap = sat_sub_u64(pg.vram_avail_bytes, pg.est_gpu_kv_bytes);
                if (auto it_p = post_kv_map.find(d.device_idx); it_p != post_kv_map.end()) {
                    exp_cap = std::min(exp_cap, it_p->second->net_expert_vram_bytes);
                }
                std::uint64_t desired_exp = target_exp_i;
                if (auto it_gi = per_gpu_in_map.find(d.device_idx); it_gi != per_gpu_in_map.end() &&
                    it_gi->second->paged_expert_bytes > 0ULL) {
                    desired_exp = it_gi->second->paged_expert_bytes;
                }
                exp_i = std::min(desired_exp, exp_cap);
                if (input.is_paged_moe && dev_known) {
                    const std::uint64_t dev_stage_i =
                        (d.device_idx == eff_primary_dev) ? input.primary_pool_staging_carveout_bytes : 0ULL;
                    const std::uint64_t fixed_used = sat_add_u64(
                        sat_add_u64(sat_add_u64(eff_non_exp_i, slice.kv_gpu_bytes),
                                    sat_add_u64(slice.fixed_non_full_state_bytes, slice.draft_vram_bytes)),
                        sat_add_u64(sat_add_u64(dev_ws_i, dev_uma_host_i), dev_stage_i));
                    exp_i = std::min(exp_i, sat_sub_u64(dev_pool_ceiling, fixed_used));
                }
                slice.weight_cs_bytes = sat_add_u64(non_exp_i, exp_i);
            } else {
                slice.kv_gpu_bytes = (n_devs == 1u)
                    ? out.kv_auto_plan.est_gpu_kv_bytes
                    : static_cast<std::uint64_t>(std::floor(static_cast<double>(out.kv_auto_plan.est_gpu_kv_bytes) * share));
                slice.fixed_non_full_state_bytes = (n_devs == 1u)
                    ? kv_in.recurrent_ssm_est_bytes
                    : static_cast<std::uint64_t>(std::floor(static_cast<double>(kv_in.recurrent_ssm_est_bytes) * share));
                slice.kv_tier_code = kv_auto_tier_to_plan_code(out.kv_auto_plan.tier);
                slice.kv_cold_dtype = kv_b3_cold_dtype_name(out.kv_auto_plan.cold_dtype);
                exp_i = target_exp_i;
                if (auto it_p = post_kv_map.find(d.device_idx); it_p != post_kv_map.end()) {
                    exp_i = std::min(exp_i, it_p->second->net_expert_vram_bytes);
                }
                if (input.is_paged_moe && dev_known) {
                    const std::uint64_t dev_stage_i =
                        (d.device_idx == eff_primary_dev) ? input.primary_pool_staging_carveout_bytes : 0ULL;
                    const std::uint64_t fixed_used = sat_add_u64(
                        sat_add_u64(sat_add_u64(eff_non_exp_i, slice.kv_gpu_bytes),
                                    sat_add_u64(slice.fixed_non_full_state_bytes, slice.draft_vram_bytes)),
                        sat_add_u64(sat_add_u64(dev_ws_i, dev_uma_host_i), dev_stage_i));
                    exp_i = std::min(exp_i, sat_sub_u64(dev_pool_ceiling, fixed_used));
                }
                slice.weight_cs_bytes = sat_add_u64(non_exp_i, exp_i);
            }
            slice_non_exp_vec[i] = non_exp_i;
            slice_exp_vec[i] = exp_i;
            slice.kv_sparse_enabled = out.kv_auto_plan.sparse_enabled;
            slice.kv_unified = f.workload.kv_unified_requested ||
                               (out.kv_auto_plan.effective_mode == KvOffloadMode::b2_paged);
            slice.flash_attn_active = fa_active;
            out.per_device_slices.push_back(std::move(slice));
        }

        // Post-solve per-physical-pool conservation pass: guarantee (non_expert + kv + fixed_state
        // + draft + expert + workspace + uma_host) <= pool_ceiling across all physical pools.
        std::map<std::uint32_t, std::vector<std::size_t>> pool_to_slice_idxs;
        for (std::size_t i = 0u; i < n_devs; ++i) {
            pool_to_slice_idxs[sorted_devs[i].mem_pool_id].push_back(i);
        }
        for (const auto & [pid, idxs] : pool_to_slice_idxs) {
            bool pool_known = true;
            bool pool_any_uma = false;
            std::uint64_t pool_cap = std::numeric_limits<std::uint64_t>::max();
            // Consume merged shared physical pool balance (remaining_bytes <= pool_cap_d_bytes) FIRST,
            // intersected with individual device ceilings as an additional guard (never loosening 120 -> 122!).
            if (const auto pbit = pool_budget_by_id.find(pid); pbit != pool_budget_by_id.end() && pbit->second != nullptr) {
                if (!pbit->second->capacity_known) {
                    pool_known = false;
                } else {
                    pool_cap = std::min(pool_cap, pbit->second->remaining_bytes);
                }
            }
            for (const std::size_t idx : idxs) {
                if (!slice_dev_known_vec[idx]) {
                    pool_known = false;
                } else {
                    pool_cap = std::min(pool_cap, slice_dev_ceil_vec[idx]);
                }
                if (sorted_devs[idx].is_unified_memory) {
                    pool_any_uma = true;
                }
            }
            if (!pool_known || pool_cap == std::numeric_limits<std::uint64_t>::max()) {
                continue;
            }
            std::uint64_t pool_fixed = 0ULL;
            std::uint64_t pool_exp = 0ULL;
            bool has_primary = false;
            for (const std::size_t idx : idxs) {
                const auto & s = out.per_device_slices[idx];
                const std::uint64_t eff_ne = f.model_weights_already_in_baseline ? 0ULL : slice_non_exp_vec[idx];
                const std::uint64_t eff_ex = f.model_weights_already_in_baseline ? 0ULL : slice_exp_vec[idx];
                pool_fixed = sat_add_u64(
                    pool_fixed,
                    sat_add_u64(sat_add_u64(eff_ne, s.kv_gpu_bytes),
                                sat_add_u64(s.fixed_non_full_state_bytes, s.draft_vram_bytes)));
                pool_exp = sat_add_u64(pool_exp, eff_ex);
                if (sorted_devs[idx].device_idx == eff_primary_dev) {
                    has_primary = true;
                }
            }
            if (has_primary) {
                pool_fixed = sat_add_u64(pool_fixed, eff_workspace_upper);
            }
            if (pool_any_uma && pid == host_pool_id) {
                pool_fixed = sat_add_u64(pool_fixed, eff_host_quota_no_os);
            }
            std::uint64_t pool_stage_carve = 0ULL;
            if (input.is_paged_moe && input.primary_pool_staging_carveout_bytes > 0ULL) {
                for (const std::size_t idx : idxs) {
                    if (out.per_device_slices[idx].device_idx == eff_primary_dev) {
                        pool_stage_carve = input.primary_pool_staging_carveout_bytes;
                        break;
                    }
                }
            }
            const std::uint64_t pool_fixed_plus_stage = sat_add_u64(pool_fixed, pool_stage_carve);
            if (sat_add_u64(pool_fixed_plus_stage, pool_exp) > pool_cap) {
                if (input.is_paged_moe && pool_exp > 0ULL && pool_fixed <= pool_cap) {
                    std::uint64_t rem_exp_cap = sat_sub_u64(pool_cap, std::min(pool_cap, pool_fixed_plus_stage));
                    for (const std::size_t idx : idxs) {
                        const std::uint64_t keep_exp = std::min(slice_exp_vec[idx], rem_exp_cap);
                        rem_exp_cap -= keep_exp;
                        slice_exp_vec[idx] = keep_exp;
                        out.per_device_slices[idx].weight_cs_bytes =
                            sat_add_u64(slice_non_exp_vec[idx], keep_exp);
                    }
                } else if (sat_add_u64(pool_fixed, pool_exp) > pool_cap) {
                    // Either fixed allocations alone exceed pool_cap, or non-paged resident experts
                    // plus fixed allocations exceed pool_cap -> fail closed cleanly!
                    if (input.is_paged_moe) {
                        for (const std::size_t idx : idxs) {
                            slice_exp_vec[idx] = 0ULL;
                            out.per_device_slices[idx].weight_cs_bytes = slice_non_exp_vec[idx];
                        }
                    }
                    if (out.feasible) {
                        out.feasible = false;
                        out.reason = "joint_pool_capacity_exceeded";
                        out.error = "Per-pool allocations (non-expert + KV + fixed_state + draft + expert + workspace) exceed physical pool ceiling";
                    }
                }
            }
        }

        // Single-source MoE resident/paged floor and regime evaluation per device.
        const std::uint32_t plan_ub_base =
            (input.n_ubatch > 0)
                ? static_cast<std::uint32_t>(input.n_ubatch)
                : (f.workload.n_ubatch > 0u ? f.workload.n_ubatch : 512u);
        std::uint32_t plan_eff_ub = plan_ub_base;
        if (guard_hw_compat_adreno_active(f)) {
            std::optional<std::int64_t> req_ub = lookup_field_i64(req, "pass.guard.hw_compat.adreno_max_ubatch");
            if (!req_ub.has_value() && rt && rt->scattered.adreno_max_ubatch.is_explicit_value()) {
                req_ub = static_cast<std::int64_t>(rt->scattered.adreno_max_ubatch.value);
            }
            if (req_ub.has_value()) {
                if (*req_ub > 0) {
                    plan_eff_ub = std::min<std::uint32_t>(
                        plan_eff_ub, static_cast<std::uint32_t>(std::min<std::int64_t>(*req_ub, 512)));
                }
            } else {
                plan_eff_ub = std::min<std::uint32_t>(plan_eff_ub, 8u);
            }
        }
        std::uint64_t eff_hs_usable = 0ULL;
        if (out.env_classification.host_hs_usable) {
            std::optional<std::uint64_t> explicit_hs = lookup_field_bytes(req, "pass.cap.joint_solver.hs_budget");
            if (!explicit_hs.has_value() &&
                !is_explicit_auto_field(req, "pass.cap.joint_solver.hs_budget") &&
                rt && rt->scattered.hs_budget.is_explicit_value()) {
                explicit_hs = rt->scattered.hs_budget.value;
            }
            if (explicit_hs.has_value()) {
                eff_hs_usable = *explicit_hs;
            } else {
                std::uint64_t avail_h = f.host.host_ram_avail_bytes;
                if (f.host.cgroup_v2_avail_known) {
                    avail_h = (avail_h > 0ULL) ? std::min(avail_h, f.host.cgroup_v2_avail_bytes) : f.host.cgroup_v2_avail_bytes;
                }
                const std::uint64_t min_res = std::min<std::uint64_t>(
                    f.host.desktop_reserve_active ? (4ULL << 30u) : (2ULL << 30u), avail_h / 4ULL);
                const std::uint64_t frac_res = avail_h / 7ULL;
                const std::uint64_t total_res = sat_add_u64(std::max(min_res, frac_res), (128ULL + 512ULL) * kMiB);
                const std::uint64_t raw_usable = sat_sub_u64(avail_h, total_res);
                eff_hs_usable = (raw_usable / (16ULL * kMiB)) * (16ULL * kMiB);
            }
        }
        std::vector<std::uint64_t> moe_exp_budgets(n_devs, 0ULL);
        for (std::size_t i = 0u; i < n_devs; ++i) {
            moe_exp_budgets[i] = slice_dev_known_vec[i] ? slice_exp_vec[i] : 0ULL;
        }
        const MoeResidentPagedSummary moe_sum = plan_moe_resident_paged_for_slices(
            f, req, out.per_device_slices, moe_exp_budgets, eff_hs_usable, plan_eff_ub, rt);
        out.moe_resident_plan_evaluated = moe_sum.evaluated;
        out.planned_memory_regime = moe_sum.planned_memory_regime;
        out.planned_paged_floor_pct = moe_sum.planned_paged_floor_pct;
        out.planned_paged_floor_explicit = moe_sum.planned_paged_floor_explicit;
        out.planned_resident_layers = moe_sum.planned_resident_layers;
        out.planned_paged_layers = moe_sum.planned_paged_layers;
        out.planned_paged_residency_ratio = moe_sum.planned_paged_residency_ratio;
    }

    // 10. Per-layer KV tier & per-layer cold dtype (B1 mask applied ONLY when B1 is selected!).
    compute_per_layer_kv_assignment(
        f, out.kv_auto_plan, out.pre_kv_multi_gpu_plan,
        out.per_layer_kv_tier, out.per_layer_cold_dtype);

    // 11. Residency tier summaries.
    if (input.is_paged_moe) {
        out.weight_tier = out.env_classification.host_hs_usable
            ? WeightResidencyTier::CsPlusHsPlusSs
            : WeightResidencyTier::CsPlusHs;
    } else {
        out.weight_tier = WeightResidencyTier::CsAll;
    }
    if (out.kv_auto_plan.cold_disk_spill_active) {
        out.kv_tier = KvResidencyTier::CsPlusHsPlusSs;
    } else if (out.kv_auto_plan.cold_dtype == KvB3ColdDtype::q3_ppr ||
               out.kv_auto_plan.cold_dtype == KvB3ColdDtype::q2_ppr ||
               out.kv_auto_plan.effective_mode == KvOffloadMode::b1_hybrid) {
        out.kv_tier = KvResidencyTier::CsPlusHs;
    } else {
        out.kv_tier = KvResidencyTier::CsAll;
    }

    // 12. Elastic KV tail-borrowing eligibility (aligned with ElasticKvTailManager::init preconditions).
    const std::string elastic_default = resolve_preset_default(req, "off", "auto", "auto", "off");
    const std::string elastic_mode =
        (has_explicit_field(req, "pass.kv.elastic_tail.borrow") ||
         is_explicit_auto_field(req, "pass.kv.elastic_tail.borrow"))
            ? lookup_field_str(req, "pass.kv.elastic_tail.borrow", elastic_default)
            : (rt ? std::string(elastic_kv_borrow_mode_name(rt->kv_elastic_borrow)) : elastic_default);
    const bool streaming_rt_active =
        !is_explicit_auto_field(req, "pass.kv.streaming_qsa.mode") &&
        !has_explicit_field(req, "pass.kv.streaming_qsa.mode") &&
        rt && rt->kv_streaming;
    const bool streaming_active =
        (out.kv_auto_plan.route == KvAutoRoute::streaming_kv) ||
        streaming_rt_active ||
        lookup_field_bool(req, "pass.kv.streaming_qsa.mode", false);
    const bool b2_active = (out.kv_auto_plan.effective_mode == KvOffloadMode::b2_paged);
    const std::size_t max_slots_el =
        std::max<std::size_t>(std::max<std::size_t>(1u, input.n_slots), f.workload.n_parallel);
    const std::uint32_t eff_n_stream = f.workload.kv_unified_requested
        ? 1u
        : static_cast<std::uint32_t>(max_slots_el);
    const bool v_trans = f.model.kv_v_transposed || !kv_in.flash_attn_enabled;
    const std::uint32_t eff_n_ctx = (f.workload.n_ctx_total > 0u) ? f.workload.n_ctx_total : kv_in.n_ctx;
    if (contains_pass_id(req.explicit_disable_passes, PassId::KvElasticTail) || elastic_mode == "off") {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = "elastic_kv_disabled";
    } else if (!input.is_paged_moe || input.is_all_resident) {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = input.is_all_resident ? "all_resident" : "requires_paged_moe";
    } else if (b2_active || streaming_active) {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = b2_active ? "mutex_with_b2_paged" : "mutex_with_streaming_kv";
    } else if (eff_n_stream != 1u) {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = "multi_stream_non_unified_kv";
    } else if (v_trans) {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = "v_trans_enabled_require_fa_on";
    } else if (f.model.n_layer_kv_swa > 0u) {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = "swa_not_supported";
    } else if (eff_n_ctx <= 512u) {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = "ctx_below_min_threshold";
    } else if (elastic_mode == "auto" && eff_n_ctx < 4096u) {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = "auto_ctx_below_threshold";
    } else if (req.strict_exact && elastic_mode != "on") {
        out.elastic_kv_eligible = false;
        out.elastic_kv_reason = "blocked_by_strict_exact";
    } else {
        out.elastic_kv_eligible = true;
        out.elastic_kv_reason = "eligible_l0_exact_paged_moe";
    }

    // 13. Microbatch safety cap (Adreno parity: 0 disables, 1..512 caps, default 8),
    //     slot microbatch scheduler, mixed-batch prefill cap, and spec concurrency gate.
    if (guard_hw_compat_adreno_active(f)) {
        std::optional<std::int64_t> req_ub = lookup_field_i64(req, "pass.guard.hw_compat.adreno_max_ubatch");
        if (!req_ub.has_value() && rt && rt->scattered.adreno_max_ubatch.is_explicit_value()) {
            req_ub = static_cast<std::int64_t>(rt->scattered.adreno_max_ubatch.value);
        }
        const std::uint32_t cur_ub = (input.n_ubatch > 0)
            ? static_cast<std::uint32_t>(input.n_ubatch)
            : f.workload.n_ubatch;
        if (req_ub.has_value()) {
            if (*req_ub <= 0) {
                out.effective_max_ubatch = 0u;
            } else {
                const std::uint32_t lim = static_cast<std::uint32_t>(std::min<std::int64_t>(*req_ub, 512));
                out.effective_max_ubatch = (cur_ub > 0u) ? std::min(cur_ub, lim) : lim;
            }
        } else {
            out.effective_max_ubatch = (cur_ub > 0u) ? std::min<std::uint32_t>(cur_ub, 8u) : 8u;
        }
    }

    const std::string slot_sched_str = rt
        ? rt->slot_sched_expert_aware
        : lookup_field_str(req, "pass.sched.slot_batching.expert_aware",
                           resolve_preset_default(req, "off", "auto", "on", "off"));
    SlotMicrobatchConfig scfg{};
    scfg.mode = parse_slot_microbatch_mode(slot_sched_str.c_str(), SlotMicrobatchMode::off);
    if (const auto mdb = lookup_field_i64(req, "pass.sched.slot_batching.max_decode_batch")) {
        if (*mdb >= 1 && *mdb <= 16) {
            scfg.max_decode_batch = static_cast<std::uint32_t>(*mdb);
        }
    }
    SlotMicrobatchScheduler sched(scfg);
    const std::size_t eff_slots =
        std::max<std::size_t>(std::max<std::size_t>(1u, input.n_slots), f.workload.n_parallel);
    out.slot_sched_enabled = !contains_pass_id(req.explicit_disable_passes, PassId::SchedSlotBatching) &&
                             !f.workload.has_multimodal &&
                             sched.is_enabled(input.is_paged_moe, eff_slots);
    out.slot_sched_max_decode_batch = scfg.max_decode_batch;

    const std::string mixed_cap_str = rt
        ? rt->mixed_batch_prefill_cap
        : lookup_field_str(req, "pass.sched.slot_batching.mixed_prefill_cap",
                           resolve_preset_default(req, "off", "auto", "auto", "auto"));
    const std::int32_t eff_n_batch = (input.n_batch > 0)
        ? input.n_batch
        : static_cast<std::int32_t>(f.workload.n_batch > 0u ? f.workload.n_batch : 512u);
    std::int32_t eff_n_ubatch = (input.n_ubatch > 0)
        ? input.n_ubatch
        : static_cast<std::int32_t>(f.workload.n_ubatch > 0u ? f.workload.n_ubatch : 512u);
    if (out.effective_max_ubatch > 0u && eff_n_ubatch > static_cast<std::int32_t>(out.effective_max_ubatch)) {
        eff_n_ubatch = static_cast<std::int32_t>(out.effective_max_ubatch);
    }
    out.mixed_batch_prefill_limit = compute_mixed_batch_prefill_limit(
        mixed_cap_str.c_str(), eff_n_batch, eff_n_ubatch, input.current_batch_size, input.has_active_decode);

    const std::string gate_mode_str = rt
        ? rt->spec_concurrency_gate
        : lookup_field_str(req, "pass.spec.runtime_control.concurrency_gate",
                           resolve_preset_default(req, "off", "auto", "auto", "auto"));
    SpecConcurrencyGateInput gin{};
    gin.mode = parse_spec_concurrency_gate_mode(gate_mode_str.c_str(), SpecConcurrencyGateMode::auto_select);
    gin.active_gen_slots = std::max<std::uint32_t>(1u, input.active_gen_slots);
    gin.n_expert = f.model.n_expert;
    gin.n_expert_used = f.model.n_expert_used;
    gin.has_ngram = !out.selected_spec_kind.empty();
    gin.has_model_draft = !out.selected_spec_kind.empty() && (out.selected_draft_source != DraftSourceKind::ZeroCostNgram);
    gin.user_n_max = 8;
    gin.user_n_max_model = 3;
    out.spec_concurrency_gate = evaluate_spec_concurrency_gate(gin);

    // 14. Cold-CPU activation aligned with llama_hetero per-device residency rules.
    const bool auto_opt_on = req.auto_opt_explicit.value_or(true);
    const std::string cold_base_default =
        (auto_opt_on &&
         f.topology.physical_topology == PhysicalTopology::DiscreteGpu &&
         out.env_classification.env_class == EnvClass::type_c)
            ? "auto"
            : "off";
    const std::string cold_mode_str = rt
        ? std::string(hetero_cold_cpu_mode_name(rt->hetero_cold_cpu))
        : lookup_field_str(req, "pass.moe.cold_cpu.mode",
                           resolve_preset_default(req, "off", "auto", "auto", cold_base_default));
    HeteroColdCpuMode cold_mode_enum = HeteroColdCpuMode::off;
    if (contains_pass_id(req.explicit_disable_passes, PassId::MoeColdCpu) || cold_mode_str == "off") {
        cold_mode_enum = HeteroColdCpuMode::off;
    } else if (cold_mode_str == "on" || contains_pass_id(req.explicit_enable_passes, PassId::MoeColdCpu)) {
        cold_mode_enum = HeteroColdCpuMode::always_on;
    } else {
        cold_mode_enum = req.strict_exact ? HeteroColdCpuMode::off : HeteroColdCpuMode::auto_select;
    }
    const bool is_uma_or_cpu =
        (f.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
         f.topology.physical_topology == PhysicalTopology::WeakIgpu ||
         f.topology.physical_topology == PhysicalTopology::CpuOnly ||
         out.env_classification.env_class == EnvClass::type_b ||
         out.env_classification.env_class == EnvClass::cpu_fallback);
    const ColdCpuDecision cdec = evaluate_cold_cpu_per_device(
        cold_mode_enum,
        out.env_classification.env_class,
        out.env_classification.host_hs_usable,
        cold_cpu_traits_compatible(f.model),
        cold_cpu_expert_types_supported(f.model.expert_quant_mask),
        eff_slots,
        out.env_classification.vram_coverage_ratio,
        is_uma_or_cpu,
        input.is_paged_moe,
        input.per_device_residency);
    out.cold_cpu_active = cdec.any_active;
    out.cold_cpu_reason = cdec.reason;

    return out;
}

MoeResidentPagedSummary plan_moe_resident_paged_for_slices(
    const ExecutionFacts & facts,
    const RequestedConfig & request,
    std::vector<PerDevicePlanSlice> & slices,
    const std::vector<std::uint64_t> & slice_exp_budgets,
    std::uint64_t host_hs_usable_bytes,
    std::uint32_t effective_ubatch,
    const ResolvedRuntimeConfig * rt_hint) {
    MoeResidentPagedSummary sum{};
    if (!facts.model.is_moe || !facts.topology.ppr_experts_enabled ||
        contains_pass_id(request.explicit_disable_passes, PassId::MoePagedPool) ||
        slices.empty()) {
        return sum;
    }
    const std::uint32_t phys_layers =
        (facts.model.n_physical_moe_layers > 0u)
            ? facts.model.n_physical_moe_layers
            : ((facts.model.n_layer_physical > 0u)
                   ? facts.model.n_layer_physical
                   : facts.model.n_layer_logical);
    if (phys_layers == 0u || facts.model.total_expert_bytes == 0ULL) {
        return sum;
    }

    const std::string res_mode_req =
        (has_explicit_field(request, "pass.moe.paged_pool.resident_mode") ||
         is_explicit_auto_field(request, "pass.moe.paged_pool.resident_mode"))
            ? lookup_field_str(request, "pass.moe.paged_pool.resident_mode", "auto")
            : (rt_hint ? std::string(rt_hint->hetero_resident_mode ? "auto" : "off") : std::string("auto"));
    const bool enable_resident_layers = (res_mode_req != "off");

    std::uint32_t explicit_floor_pct = 0u;
    if (const auto pf = lookup_field_i64(request, "pass.moe.paged_pool.paged_floor_pct")) {
        if (*pf >= 20 && *pf <= 95) {
            explicit_floor_pct = static_cast<std::uint32_t>(*pf);
        }
    } else if (rt_hint && rt_hint->hetero_paged_floor_pct >= 20u && rt_hint->hetero_paged_floor_pct <= 95u) {
        explicit_floor_pct = rt_hint->hetero_paged_floor_pct;
    }
    sum.planned_paged_floor_explicit = (explicit_floor_pct >= 20u && explicit_floor_pct <= 95u);

    std::map<std::int32_t, const DeviceFacts *> dev_by_idx;
    for (const auto & d : facts.topology.devices) {
        dev_by_idx[d.device_idx] = &d;
    }

    // Canonical device order sorted strictly by (stable_device_id, device_idx) for permutation invariance.
    std::vector<std::size_t> order(slices.size());
    for (std::size_t i = 0u; i < slices.size(); ++i) {
        order[i] = i;
        if (slices[i].stable_device_id.empty()) {
            if (const auto it = dev_by_idx.find(slices[i].device_idx); it != dev_by_idx.end()) {
                slices[i].stable_device_id = it->second->stable_device_id;
            }
        }
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        if (slices[a].stable_device_id != slices[b].stable_device_id) {
            return slices[a].stable_device_id < slices[b].stable_device_id;
        }
        return slices[a].device_idx < slices[b].device_idx;
    });

    // Compute per-device layer shares deterministically in canonical order.
    const std::size_t n_s = order.size();
    std::vector<double> shares(n_s, 0.0);
    bool used_split = false;
    if (request.explicit_tensor_split.size() == n_s &&
        facts.topology.devices.size() == n_s) {
        std::vector<std::size_t> idx_order(n_s);
        for (std::size_t i = 0u; i < n_s; ++i) idx_order[i] = i;
        std::sort(idx_order.begin(), idx_order.end(), [&](std::size_t a, std::size_t b) {
            return slices[a].device_idx < slices[b].device_idx;
        });
        std::map<std::size_t, double> slice_split;
        double ssum = 0.0;
        for (std::size_t k = 0u; k < n_s; ++k) {
            const double w = std::max(0.0, request.explicit_tensor_split[k]);
            slice_split[idx_order[k]] = w;
            ssum += w;
        }
        if (ssum > 0.0) {
            for (std::size_t k = 0u; k < n_s; ++k) {
                shares[k] = slice_split[order[k]] / ssum;
            }
            used_split = true;
        }
    }
    if (!used_split) {
        std::uint64_t total_free = 0ULL;
        for (std::size_t k = 0u; k < n_s; ++k) {
            const auto it = dev_by_idx.find(slices[order[k]].device_idx);
            if (it != dev_by_idx.end()) {
                total_free = sat_add_u64(total_free, it->second->vram_free_bytes);
            }
        }
        for (std::size_t k = 0u; k < n_s; ++k) {
            const auto it = dev_by_idx.find(slices[order[k]].device_idx);
            if (total_free > 0ULL && it != dev_by_idx.end()) {
                shares[k] = static_cast<double>(it->second->vram_free_bytes) / static_cast<double>(total_free);
            } else {
                shares[k] = 1.0 / static_cast<double>(n_s);
            }
        }
    }

    std::vector<std::uint32_t> owned_layers(n_s, 0u);
    std::uint32_t assigned = 0u;
    for (std::size_t k = 0u; k < n_s; ++k) {
        if (k + 1u == n_s) {
            owned_layers[k] = (phys_layers > assigned) ? (phys_layers - assigned) : 0u;
        } else {
            std::uint32_t cnt = static_cast<std::uint32_t>(std::floor(static_cast<double>(phys_layers) * shares[k] + 0.5));
            if (cnt > phys_layers - assigned) {
                cnt = phys_layers - assigned;
            }
            owned_layers[k] = cnt;
        }
        assigned += owned_layers[k];
    }

    auto slice_topology = [&](const DeviceFacts * df) noexcept -> DeviceTopologyClass {
        if (!df) {
            return to_device_topology_class(facts.topology.physical_topology);
        }
        if (df->is_unified_memory) {
            if (facts.topology.physical_topology == PhysicalTopology::WeakIgpu && !df->is_apple_silicon) {
                return DeviceTopologyClass::weak_igpu;
            }
            return DeviceTopologyClass::strong_uma_gpu;
        }
        return DeviceTopologyClass::discrete_gpu;
    };

    auto slice_is_adreno = [&](const DeviceFacts * df) noexcept -> bool {
        if (df && df->is_adreno) {
            const BackendKind bk = df->resolved_backend.value_or(facts.topology.backend);
            return bk == BackendKind::Vulkan;
        }
        return guard_hw_compat_adreno_active(facts);
    };

    std::uint64_t remaining_discrete_owned_bytes = 0ULL;
    std::vector<std::uint64_t> owned_bytes_vec(n_s, 0ULL);
    for (std::size_t k = 0u; k < n_s; ++k) {
        owned_bytes_vec[k] = scale_u64_ratio(facts.model.total_expert_bytes, owned_layers[k], phys_layers);
        const auto it = dev_by_idx.find(slices[order[k]].device_idx);
        const DeviceFacts * df = (it != dev_by_idx.end()) ? it->second : nullptr;
        if (slice_topology(df) == DeviceTopologyClass::discrete_gpu && !slice_is_adreno(df)) {
            remaining_discrete_owned_bytes = sat_add_u64(remaining_discrete_owned_bytes, owned_bytes_vec[k]);
        }
    }

    auto regime_severity = [](MemoryRegime r) noexcept -> int {
        switch (r) {
            case MemoryRegime::Q4bUmaLow:     return 4;
            case MemoryRegime::Q3TypeCDisk:   return 3;
            case MemoryRegime::Q4aUmaMid:     return 2;
            case MemoryRegime::Q2TypeCUpload: return 1;
            case MemoryRegime::Q1FullRes:     return 0;
        }
        return 0;
    };

    std::uint64_t cumulative_paged_bytes = 0ULL;
    std::uint64_t total_paged_budget_num = 0ULL;
    std::uint64_t total_paged_bytes_den = 0ULL;
    std::uint32_t total_res_layers = 0u;
    std::uint32_t total_paged_layers = 0u;
    MemoryRegime binding_regime = MemoryRegime::Q1FullRes;
    int binding_severity = -1;
    std::uint32_t agg_floor_pct = 0u;

    const std::size_t model_e = facts.model.n_expert;
    const std::size_t model_k = facts.model.n_expert_used;
    const std::uint64_t avg_expert_stride =
        (phys_layers > 0u && model_e > 0u)
            ? std::max<std::uint64_t>(1ULL, facts.model.total_expert_bytes / (static_cast<std::uint64_t>(phys_layers) * model_e))
            : 0ULL;
    const std::uint64_t min_paged_floor_bytes =
        sat_mul_u64(std::max<std::size_t>(model_k * 2u + 1u, 17u), avg_expert_stride);

    std::size_t layer_cursor = 0u;
    for (std::size_t k = 0u; k < n_s; ++k) {
        const std::size_t si = order[k];
        auto & sl = slices[si];
        const std::uint32_t n_l = owned_layers[k];
        const std::uint64_t dev_owned_bytes = owned_bytes_vec[k];
        const std::uint64_t raw_exp_budget =
            (si < slice_exp_budgets.size()) ? slice_exp_budgets[si] : sl.weight_cs_bytes;
        const std::uint64_t dev_hard_budget = std::min(raw_exp_budget, dev_owned_bytes);

        const auto it = dev_by_idx.find(sl.device_idx);
        const DeviceFacts * df = (it != dev_by_idx.end()) ? it->second : nullptr;
        const DeviceTopologyClass topo = slice_topology(df);
        const bool is_adreno = slice_is_adreno(df);
        const bool is_discrete = (topo == DeviceTopologyClass::discrete_gpu);

        std::uint64_t dev_host_hs = 0ULL;
        if (is_discrete && !is_adreno && host_hs_usable_bytes > cumulative_paged_bytes) {
            const std::uint64_t rem_hs = host_hs_usable_bytes - cumulative_paged_bytes;
            if (remaining_discrete_owned_bytes > dev_owned_bytes && dev_owned_bytes > 0ULL) {
                dev_host_hs = scale_u64_ratio(rem_hs, dev_owned_bytes, remaining_discrete_owned_bytes);
            } else {
                dev_host_hs = rem_hs;
            }
        }

        if (n_l == 0u || dev_owned_bytes == 0ULL) {
            sl.planned_memory_regime = memory_regime_name(MemoryRegime::Q1FullRes);
            sl.planned_paged_floor_pct = 0u;
            sl.planned_resident_layers = 0u;
            sl.planned_paged_layers = 0u;
            sl.planned_paged_residency_ratio = 1.0;
            continue;
        }

        MemoryRegime dev_regime = MemoryRegime::Q1FullRes;
        std::uint32_t dev_floor_pct = 0u;
        std::uint32_t dev_res = 0u;
        std::uint32_t dev_paged = 0u;
        std::uint64_t dev_rem_paged_bytes = 0ULL;
        std::uint64_t dev_rem_paged_budget = 0ULL;
        double dev_paged_ratio = 1.0;

        if (!enable_resident_layers) {
            PagedFloorInput pfin{};
            pfin.topology = topo;
            pfin.is_adreno_vulkan = is_adreno;
            pfin.is_upload_bound_typec = is_discrete && dev_host_hs > 0ULL && dev_owned_bytes <= dev_host_hs;
            pfin.gross_residency_ratio =
                static_cast<double>(dev_hard_budget) / static_cast<double>(dev_owned_bytes);
            pfin.fits_all_resident = false;
            pfin.experts_per_layer = model_e;
            pfin.top_k = model_k;
            pfin.effective_ubatch = effective_ubatch;
            pfin.explicit_paged_floor_pct = explicit_floor_pct;
            const PagedFloorDecision pfdec = compute_effective_paged_floor_bps(pfin);
            dev_regime = pfdec.regime;
            dev_floor_pct = pfdec.floor_pct;
            dev_res = 0u;
            dev_paged = n_l;
            dev_rem_paged_bytes = dev_owned_bytes;
            dev_rem_paged_budget = dev_hard_budget;
            dev_paged_ratio = std::clamp(pfin.gross_residency_ratio, 0.0, 1.0);
        } else {
            HeteroResidentPlanInput rpin{};
            rpin.layers.reserve(n_l);
            const std::uint64_t base_lb = dev_owned_bytes / n_l;
            const std::uint64_t rem_lb = dev_owned_bytes % n_l;
            for (std::uint32_t j = 0u; j < n_l; ++j) {
                const std::uint64_t lb = base_lb + ((j < rem_lb) ? 1ULL : 0ULL);
                rpin.layers.push_back(HeteroResidentLayerInput{
                    layer_cursor + j, 0u, lb, lb, 1u, true
                });
            }
            rpin.num_classes = 1u;
            rpin.dev_hard_budget = dev_hard_budget;
            rpin.min_paged_floor = min_paged_floor_bytes;
            rpin.topology = topo;
            rpin.is_adreno_vulkan = is_adreno;
            rpin.host_usable_for_hs = dev_host_hs;
            rpin.experts_per_layer = model_e;
            rpin.top_k = model_k;
            rpin.effective_ubatch = effective_ubatch;
            rpin.explicit_paged_floor_pct = explicit_floor_pct;

            const HeteroResidentPlanResult rpres = select_hetero_resident_layers(rpin);
            dev_regime = rpres.memory_regime;
            dev_floor_pct = rpres.effective_paged_floor_pct;
            dev_res = static_cast<std::uint32_t>(rpres.resident_layers.size());
            dev_paged = static_cast<std::uint32_t>(rpres.rem_paged_count);
            dev_rem_paged_bytes = rpres.rem_paged_bytes;
            dev_rem_paged_budget = sat_sub_u64(dev_hard_budget, rpres.resident_bytes);
            dev_paged_ratio = rpres.paged_residency_ratio;
        }
        layer_cursor += n_l;

        if (is_discrete && !is_adreno) {
            cumulative_paged_bytes = sat_add_u64(cumulative_paged_bytes, dev_rem_paged_bytes);
            remaining_discrete_owned_bytes = sat_sub_u64(remaining_discrete_owned_bytes, dev_owned_bytes);
        }

        sl.planned_memory_regime = memory_regime_name(dev_regime);
        sl.planned_paged_floor_pct = dev_floor_pct;
        sl.planned_resident_layers = dev_res;
        sl.planned_paged_layers = dev_paged;
        sl.planned_paged_residency_ratio = dev_paged_ratio;

        total_res_layers += dev_res;
        total_paged_layers += dev_paged;
        total_paged_budget_num = sat_add_u64(total_paged_budget_num, dev_rem_paged_budget);
        total_paged_bytes_den = sat_add_u64(total_paged_bytes_den, dev_rem_paged_bytes);

        const int sev = regime_severity(dev_regime);
        if (sev > binding_severity) {
            binding_severity = sev;
            binding_regime = dev_regime;
        }
        if (dev_paged > 0u) {
            agg_floor_pct = std::max(agg_floor_pct, dev_floor_pct);
        }
    }

    sum.evaluated = true;
    sum.planned_memory_regime = memory_regime_name(binding_regime);
    sum.planned_paged_floor_pct = (total_paged_layers > 0u)
        ? (sum.planned_paged_floor_explicit ? explicit_floor_pct : agg_floor_pct)
        : 0u;
    sum.planned_resident_layers = total_res_layers;
    sum.planned_paged_layers = total_paged_layers;
    sum.planned_paged_residency_ratio = (total_paged_bytes_den > 0ULL)
        ? std::clamp(static_cast<double>(total_paged_budget_num) /
                     static_cast<double>(total_paged_bytes_den),
                     0.0, 1.0)
        : 1.0;
    return sum;
}

void apply_joint_capacity_to_candidate(const JointCapacityPlan & joint,
                                       CandidatePlan & candidate) {
    candidate.derived_env_class = joint.derived_env_class;
    candidate.weight_tier = joint.weight_tier;
    candidate.kv_tier = joint.kv_tier;
    if (!joint.per_device_slices.empty()) {
        candidate.per_device_slices = joint.per_device_slices;
    }
    if (joint.moe_resident_plan_evaluated) {
        candidate.planned_memory_regime = joint.planned_memory_regime;
        candidate.planned_paged_floor_pct = joint.planned_paged_floor_pct;
        candidate.planned_paged_floor_explicit = joint.planned_paged_floor_explicit;
        candidate.planned_resident_layers = joint.planned_resident_layers;
        candidate.planned_paged_residency_ratio = joint.planned_paged_residency_ratio;
        if (candidate.paged_layers > 0u) {
            candidate.paged_layers = joint.planned_paged_layers;
        }
    }
    if (!joint.per_layer_kv_tier.empty()) {
        candidate.per_layer_kv_tier = joint.per_layer_kv_tier;
    }
    if (!joint.per_layer_cold_dtype.empty()) {
        candidate.per_layer_cold_dtype = joint.per_layer_cold_dtype;
    }
    candidate.host_budget_reserved_bytes = joint.host_budget_reserved_bytes;
    candidate.kv_cold_pool_bytes = joint.kv_cold_pool_bytes;
    candidate.expert_hs_budget_bytes = joint.expert_hs_budget_bytes;
    candidate.ple_host_reserved_bytes = joint.ple_host_reserved_bytes;
    candidate.ple_host_table_reserved_bytes = joint.ple_host_table_reserved_bytes;
    candidate.ple_preempted_hs = joint.ple_preempted_hs;
    candidate.ple_lazy_mmap_bounded = joint.ple_lazy_mmap_bounded;
    candidate.warm_pages = joint.warm_pages;
    candidate.warm_lag1 = joint.warm_lag1;
    candidate.warm_dtype = joint.warm_dtype;
    candidate.est_warm_gpu_bytes = joint.est_warm_gpu_bytes;
    candidate.elastic_kv_eligible = joint.elastic_kv_eligible;
    candidate.planned_kv_offload_mode = joint.kv_auto_plan.effective_mode;
    candidate.planned_kv_b2_sparse = joint.kv_auto_plan.sparse_enabled;
    candidate.planned_kv_b3_cold_dtype = joint.kv_auto_plan.cold_dtype;
    auto set_audit = [&](PassId pid, bool active, const std::string & reason) {
        auto & act = candidate.active_passes;
        if (active) {
            if (std::find(act.begin(), act.end(), pid) == act.end()) {
                act.push_back(pid);
            }
        } else {
            act.erase(std::remove(act.begin(), act.end(), pid), act.end());
        }
        for (auto & rec : candidate.pass_audit) {
            if (rec.pass == pid) {
                rec.active = active;
                if (!reason.empty()) {
                    rec.reason = reason;
                }
                return;
            }
        }
    };
    if (!joint.elastic_kv_eligible) {
        set_audit(PassId::KvElasticTail, false,
                  joint.elastic_kv_reason.empty() ? "joint_solver_elastic_ineligible" : joint.elastic_kv_reason);
    }
    const bool streaming_qsa_active_cand =
        candidate.planned_kv_streaming_enabled ||
        (std::find(candidate.active_passes.begin(), candidate.active_passes.end(), PassId::KvStreamingQsa) !=
         candidate.active_passes.end());
    const bool joint_tiered_cold_or_sparse =
        !streaming_qsa_active_cand &&
        (joint.kv_auto_plan.route == KvAutoRoute::paged_tiered) &&
        (joint.kv_auto_plan.sparse_enabled || joint.kv_auto_plan.cold_dtype != KvB3ColdDtype::off ||
         std::any_of(joint.per_device_slices.begin(), joint.per_device_slices.end(),
                     [](const PerDevicePlanSlice & s) {
                         return s.kv_sparse_enabled ||
                                is_lossy_cold_kv_tier_code(s.kv_tier_code) ||
                                (!s.kv_cold_dtype.empty() && s.kv_cold_dtype != "off");
                     }));
    if (!streaming_qsa_active_cand && joint.kv_auto_plan.route == KvAutoRoute::paged_tiered) {
        set_audit(PassId::KvTieredM3, true,
                  joint.kv_auto_plan.reason.empty() ? "joint_solver_paged_tiered" : joint.kv_auto_plan.reason);
    }
    if (joint_tiered_cold_or_sparse && candidate.spec_yield_allowed) {
        candidate.chosen_spec_kind.clear();
        candidate.chosen_draft_model_path.clear();
        candidate.chosen_draft_source = DraftSourceKind::None;
        candidate.chosen_draft_device_idx = -1;
        candidate.chosen_draft_identity_key =
            make_canonical_draft_identity_key(DraftSourceKind::None, "none", "", "", -1);
        candidate.planned_spec_strategy = "none";
        candidate.estimated_builtin_mtp_vram_bytes = 0ULL;
        // Release yielded draft VRAM from every slice so budget accounting stays exact!
        for (auto & s : candidate.per_device_slices) {
            s.draft_vram_bytes = 0ULL;
        }
        set_audit(PassId::SpecAutoSelect, false, "joint_solver_spec_auto_yield_cold_kv");
        set_audit(PassId::SpecRuntimeControl, false, "joint_solver_spec_auto_yield_cold_kv");
        candidate.effective_hot_snapshot.spec_concurrency_gate_mode = HotSwitchTriMode::Off;
        candidate.effective_hot_snapshot.spec_concurrency_gate_enabled = false;
        candidate.effective_hot_snapshot.spec_adaptive_d_enabled = false;
        candidate.effective_hot_snapshot.spec_adaptive_cap_d = 0u;
    }
    if (joint.effective_max_ubatch > 0u) {
        candidate.effective_max_ubatch = (candidate.effective_max_ubatch > 0u)
            ? std::min(candidate.effective_max_ubatch, joint.effective_max_ubatch)
            : joint.effective_max_ubatch;
    }
    candidate.spec_fallback_chain_ids.clear();
    for (const auto & step : joint.spec_fallback_chain) {
        if (step.eligible) {
            candidate.spec_fallback_chain_ids.push_back(
                step.step_code + ":" + (step.spec_kind.empty() ? std::string("none") : step.spec_kind));
        }
    }
}

// ============================================================================
// Cliff-aware KV-yield, speculative residency pruning, and async/cold preference
// ============================================================================

namespace {

MemoryRegime parse_memory_regime_local(std::string_view name) noexcept {
    if (name == "q2_typec_upload") return MemoryRegime::Q2TypeCUpload;
    if (name == "q3_typec_disk")   return MemoryRegime::Q3TypeCDisk;
    if (name == "q4a_uma_mid")     return MemoryRegime::Q4aUmaMid;
    if (name == "q4b_uma_low")     return MemoryRegime::Q4bUmaLow;
    return MemoryRegime::Q1FullRes;
}

bool host_avail_known_local(const HostEnvFacts & host) noexcept {
    return host.host_ram_avail_known || host.host_ram_physical_avail_known ||
           host.cgroup_v2_avail_known || host.cgroup_v2_missing_current;
}

std::uint32_t effective_host_pool_id_local(const ExecutionFacts & facts) noexcept {
    if (facts.topology.host_mem_pool_id != 0u) {
        return facts.topology.host_mem_pool_id;
    }
    if (facts.topology.pool_map.host_mem_pool_id != 0u) {
        return facts.topology.pool_map.host_mem_pool_id;
    }
    for (const auto & d : facts.topology.devices) {
        if (d.is_unified_memory) {
            return d.mem_pool_id;
        }
    }
    return 0x7FFFFFFFu;
}

std::optional<std::uint32_t> find_device_pool_id_local(const ExecutionFacts & facts,
                                                       std::int32_t device_idx) noexcept {
    for (const auto & d : facts.topology.devices) {
        if (d.device_idx == device_idx) {
            return d.mem_pool_id;
        }
    }
    return std::nullopt;
}

std::uint64_t compute_auto_host_hs_raw_bytes(const ExecutionFacts & f,
                                             const RequestedConfig & req) noexcept {
    std::uint64_t avail_h = f.host.host_ram_avail_bytes;
    if (f.host.cgroup_v2_avail_known) {
        avail_h = (avail_h > 0ULL) ? std::min(avail_h, f.host.cgroup_v2_avail_bytes) : f.host.cgroup_v2_avail_bytes;
    }
    if (f.host.cgroup_v2_missing_current) {
        avail_h = 0ULL;
    }
    const std::uint64_t min_res = std::min<std::uint64_t>(
        f.host.desktop_reserve_active ? (4ULL << 30u) : (2ULL << 30u), avail_h / 4ULL);
    const std::uint64_t frac_res = avail_h / 7ULL;
    const std::uint64_t total_res = sat_add_u64(std::max(min_res, frac_res), (128ULL + 512ULL) * kMiB);
    const std::uint64_t raw_usable = sat_sub_u64(avail_h, total_res);
    const std::uint64_t auto_hs = (raw_usable / (16ULL * kMiB)) * (16ULL * kMiB);
    if (const auto exp_hs = lookup_field_bytes(req, "pass.cap.joint_solver.hs_budget");
        exp_hs.has_value() && !is_explicit_auto_field(req, "pass.cap.joint_solver.hs_budget")) {
        return (auto_hs > 0ULL) ? std::min(*exp_hs, auto_hs) : *exp_hs;
    }
    return auto_hs;
}

struct PoolResidencySimResult {
    bool          capacity_known              = false;
    bool          feasible                    = true;
    bool          is_uma                      = false;
    MemoryRegime  binding_regime              = MemoryRegime::Q1FullRes;
    std::uint32_t paged_floor_pct             = 0;
    std::uint32_t resident_layers             = 0;
    std::uint32_t paged_layers                = 0;
    double        gross_residency_ratio       = 1.0;
    double        paged_residency_ratio       = 1.0;
    std::uint64_t total_expert_budget_bytes   = 0;
    std::uint64_t effective_host_hs_bytes     = 0;
    std::uint64_t target_pool_cap_d_bytes     = 0;
    std::uint64_t net_incremental_draft_bytes = 0;
    std::uint32_t safe_ubatch                 = 0; // 0 = unrestricted
};

PoolResidencySimResult simulate_pool_expert_residency_state(
    const ExecutionFacts & facts,
    const RequestedConfig & request,
    const std::vector<PoolBudgetResult> & precomputed_pool_budgets,
    std::uint64_t gpu_kv_bytes,
    std::uint64_t host_backing_bytes,
    std::uint64_t staging_bytes,
    std::uint64_t draft_resident_bytes,
    std::uint64_t draft_slack_bytes,
    std::int32_t  draft_device_idx,
    std::uint32_t effective_ubatch) {
    PoolResidencySimResult sim{};
    const bool is_uma_topo =
        (facts.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
         facts.topology.physical_topology == PhysicalTopology::WeakIgpu);
    sim.is_uma = is_uma_topo;

    if (facts.topology.devices.empty() || facts.topology.backend == BackendKind::Cpu) {
        return sim;
    }

    std::vector<DeviceFacts> sorted_devs = facts.topology.devices;
    std::sort(sorted_devs.begin(), sorted_devs.end(), [](const DeviceFacts & a, const DeviceFacts & b) {
        return a.device_idx < b.device_idx;
    });
    const std::size_t n_devs = sorted_devs.size();
    for (const auto & d : sorted_devs) {
        if (d.is_unified_memory) {
            sim.is_uma = true;
        }
    }

    std::vector<PoolBudgetResult> local_pbudgets;
    const std::vector<PoolBudgetResult> * pbudgets_ptr = &precomputed_pool_budgets;
    if (precomputed_pool_budgets.empty()) {
        std::vector<ConflictDiagnostic> tmp_diags;
        local_pbudgets = resolve_all_pool_budgets(request, facts, nullptr, tmp_diags);
        pbudgets_ptr = &local_pbudgets;
    }
    std::map<std::uint32_t, const PoolBudgetResult *> pb_by_id;
    for (const auto & pb : *pbudgets_ptr) {
        pb_by_id[pb.mem_pool_id] = &pb;
    }

    std::vector<double> split_weights(n_devs, 0.0);
    bool used_explicit_split = false;
    if (request.explicit_tensor_split.size() == n_devs) {
        double ssum = 0.0;
        for (double w : request.explicit_tensor_split) ssum += std::max(0.0, w);
        if (ssum > 0.0) {
            for (std::size_t i = 0u; i < n_devs; ++i) {
                split_weights[i] = std::max(0.0, request.explicit_tensor_split[i]) / ssum;
            }
            used_explicit_split = true;
        }
    }
    if (!used_explicit_split) {
        std::uint64_t total_free = 0ULL;
        for (const auto & d : sorted_devs) total_free = sat_add_u64(total_free, d.vram_free_bytes);
        for (std::size_t i = 0u; i < n_devs; ++i) {
            split_weights[i] = (total_free > 0ULL)
                ? (static_cast<double>(sorted_devs[i].vram_free_bytes) / static_cast<double>(total_free))
                : (1.0 / static_cast<double>(n_devs));
        }
    }

    const std::int64_t eff_ngl = lookup_field_i64(request, "pass.guard.device_placement.ngl").value_or(-1);
    const bool gpu_weights_active = (eff_ngl != 0);
    const bool cpu_only_ple = (eff_ngl == 0);
    const bool ple_table_on_host = facts.model.has_lazy_ple_table || cpu_only_ple;
    const bool ple_hist_on_host = cpu_only_ple || !facts.workload.kv_offload_gpu;
    std::uint64_t ple_ref_usable = compute_host_usable_bytes(facts.host);
    if (ple_ref_usable == 0ULL && sim.is_uma && !sorted_devs.empty()) {
        ple_ref_usable = sorted_devs[0].vram_free_bytes;
    }
    std::uint64_t ple_host_table = 0ULL;
    if (ple_table_on_host && facts.model.ple_static_table_bytes > 0ULL) {
        ple_host_table = compute_effective_ple_host_table_bytes(
            facts.model.ple_static_table_bytes, facts.model.has_lazy_ple_table,
            facts.model.n_vocab, facts.workload.n_ctx_total, ple_ref_usable).effective_bytes;
    }
    const std::uint64_t ple_host_hist = ple_hist_on_host ? facts.model.estimated_ple_history_bytes : 0ULL;
    const std::uint64_t ple_gpu_hist = ple_hist_on_host ? 0ULL : facts.model.estimated_ple_history_bytes;
    const std::uint64_t ple_host_req = sat_add_u64(ple_host_table, ple_host_hist);
    std::uint64_t eff_non_exp_gpu = facts.model.total_non_expert_bytes;
    if (ple_table_on_host && facts.model.ple_table_included_in_non_expert_bytes) {
        eff_non_exp_gpu = sat_sub_u64(eff_non_exp_gpu, facts.model.ple_static_table_bytes);
    } else if (!ple_table_on_host && !facts.model.ple_table_included_in_non_expert_bytes) {
        eff_non_exp_gpu = sat_add_u64(eff_non_exp_gpu, facts.model.ple_static_table_bytes);
    }

    const std::uint64_t total_non_exp_gpu = gpu_weights_active
        ? eff_non_exp_gpu
        : 0ULL;
    const std::uint64_t total_gpu_kv = facts.workload.kv_offload_gpu ? gpu_kv_bytes : 0ULL;
    const std::uint64_t total_gpu_state = facts.workload.kv_offload_gpu
        ? sat_add_u64(
              sat_add_u64(facts.model.estimated_recurrent_state_bytes, facts.model.estimated_swa_kv_bytes),
              sat_add_u64(ple_gpu_hist,
                          sat_add_u64(facts.model.estimated_replay_scratch_bytes,
                                      facts.model.estimated_indexer_kv_bytes)))
        : 0ULL;

    std::int32_t eff_primary_dev = facts.topology.primary_device_idx;
    if (std::none_of(sorted_devs.begin(), sorted_devs.end(),
                     [eff_primary_dev](const DeviceFacts & d) { return d.device_idx == eff_primary_dev; })) {
        eff_primary_dev = sorted_devs[0].device_idx;
    }
    const std::int32_t eff_draft_dev = (draft_device_idx >= 0) ? draft_device_idx : eff_primary_dev;

    std::vector<std::uint64_t> non_exp_per_dev(n_devs, 0ULL);
    std::vector<std::uint64_t> kv_per_dev(n_devs, 0ULL);
    std::vector<std::uint64_t> state_per_dev(n_devs, 0ULL);
    std::vector<std::uint64_t> draft_per_dev(n_devs, 0ULL);
    std::map<std::uint32_t, std::uint64_t> non_exp_by_pool;
    std::map<std::uint32_t, std::uint64_t> kv_by_pool;
    std::map<std::uint32_t, std::uint64_t> state_by_pool;
    std::map<std::uint32_t, std::uint64_t> draft_by_pool;
    std::map<std::uint32_t, std::uint64_t> ws_by_pool;
    std::map<std::uint32_t, std::uint64_t> base_ws_by_pool;
    std::map<std::uint32_t, std::uint64_t> stage_by_pool;
    std::map<std::uint32_t, bool> pool_is_uma;

    for (std::size_t i = 0u; i < n_devs; ++i) {
        const auto & d = sorted_devs[i];
        pool_is_uma[d.mem_pool_id] = pool_is_uma[d.mem_pool_id] || d.is_unified_memory;
        non_exp_per_dev[i] = static_cast<std::uint64_t>(std::floor(static_cast<double>(total_non_exp_gpu) * split_weights[i]));
        kv_per_dev[i] = static_cast<std::uint64_t>(std::floor(static_cast<double>(total_gpu_kv) * split_weights[i]));
        state_per_dev[i] = static_cast<std::uint64_t>(std::floor(static_cast<double>(total_gpu_state) * split_weights[i]));
        if (d.device_idx == eff_draft_dev) {
            draft_per_dev[i] = draft_resident_bytes;
        }
        const std::uint64_t eff_ne = facts.model_weights_already_in_baseline ? 0ULL : non_exp_per_dev[i];
        non_exp_by_pool[d.mem_pool_id] = sat_add_u64(non_exp_by_pool[d.mem_pool_id], eff_ne);
        kv_by_pool[d.mem_pool_id] = sat_add_u64(kv_by_pool[d.mem_pool_id], kv_per_dev[i]);
        state_by_pool[d.mem_pool_id] = sat_add_u64(state_by_pool[d.mem_pool_id], state_per_dev[i]);
        draft_by_pool[d.mem_pool_id] = sat_add_u64(draft_by_pool[d.mem_pool_id], draft_per_dev[i]);
        if (d.device_idx == eff_primary_dev) {
            base_ws_by_pool[d.mem_pool_id] = sat_add_u64(base_ws_by_pool[d.mem_pool_id], facts.compute_workspace_bytes);
            ws_by_pool[d.mem_pool_id] = sat_add_u64(
                ws_by_pool[d.mem_pool_id], sat_add_u64(facts.compute_workspace_bytes, draft_slack_bytes));
            stage_by_pool[d.mem_pool_id] = sat_add_u64(stage_by_pool[d.mem_pool_id], staging_bytes);
        }
    }

    const auto ex_sum = account_alloc_views_by_pool(facts.alloc_views);
    std::map<std::uint32_t, std::uint64_t> ex_views_by_pool;
    for (const auto & pb : ex_sum.per_pool) {
        ex_views_by_pool[pb.mem_pool_id] = pb.incremental_new_bytes;
    }
    const auto ex_w   = account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::Weights);
    const auto ex_kv  = account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::KvCache);
    const auto ex_st  = account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::NonFullState);
    const auto ex_dr  = account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::Draft);
    const auto ex_ws  = account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::Workspace);
    const auto ex_hst = account_bucket_incremental_views_by_pool(facts.alloc_views, SubquotaBucket::HostQuota);

    const std::uint32_t host_pid = effective_host_pool_id_local(facts);
    const std::uint64_t uma_host_req = sat_add_u64(ple_host_req, host_backing_bytes);
    const auto target_draft_pid = find_device_pool_id_local(facts, eff_draft_dev);
    const auto prim_pid = find_device_pool_id_local(facts, eff_primary_dev);

    if (target_draft_pid.has_value()) {
        if (const auto pbit = pb_by_id.find(*target_draft_pid);
            pbit != pb_by_id.end() && pbit->second != nullptr && pbit->second->capacity_known) {
            sim.target_pool_cap_d_bytes = pbit->second->pool_cap_d_bytes;
        }
        const std::uint64_t bdr = ex_dr.count(*target_draft_pid) ? ex_dr.at(*target_draft_pid) : 0ULL;
        const std::uint64_t inc_res = sat_sub_u64(draft_by_pool[*target_draft_pid], bdr);
        std::uint64_t inc_ws = 0ULL;
        if (prim_pid.has_value() && *prim_pid == *target_draft_pid) {
            const std::uint64_t bws = ex_ws.count(*target_draft_pid) ? ex_ws.at(*target_draft_pid) : 0ULL;
            const std::uint64_t with_ws = sat_sub_u64(ws_by_pool[*target_draft_pid], bws);
            const std::uint64_t without_ws = sat_sub_u64(base_ws_by_pool[*target_draft_pid], bws);
            inc_ws = sat_sub_u64(with_ws, without_ws);
        }
        sim.net_incremental_draft_bytes = sat_add_u64(inc_res, inc_ws);
    }

    const bool paged_moe =
        facts.model.is_moe && facts.topology.ppr_experts_enabled &&
        !contains_pass_id(request.explicit_disable_passes, PassId::MoePagedPool);
    const std::uint32_t phys_layers =
        (facts.model.n_physical_moe_layers > 0u)
            ? facts.model.n_physical_moe_layers
            : ((facts.model.n_layer_physical > 0u) ? facts.model.n_layer_physical : facts.model.n_layer_logical);
    const std::size_t model_e = facts.model.n_expert;
    const std::size_t model_k = facts.model.n_expert_used;
    const std::uint64_t avg_stride =
        (phys_layers > 0u && model_e > 0u && facts.model.total_expert_bytes > 0ULL)
            ? std::max<std::uint64_t>(1ULL, facts.model.total_expert_bytes /
                                                (static_cast<std::uint64_t>(phys_layers) * model_e))
            : 0ULL;
    const std::uint64_t min_paged_floor_bytes =
        (paged_moe && avg_stride > 0ULL)
            ? sat_mul_u64(std::max<std::size_t>(model_k * 2u + 1u, 17u), avg_stride)
            : 0ULL;

    std::map<std::uint32_t, std::uint64_t> pool_exp_room;
    std::map<std::uint32_t, bool> pool_cap_known;
    for (const auto & [pid, is_uma_p] : pool_is_uma) {
        const auto pbit = pb_by_id.find(pid);
        if (pbit == pb_by_id.end() || pbit->second == nullptr || !pbit->second->capacity_known) {
            pool_cap_known[pid] = false;
            continue;
        }
        sim.capacity_known = true;
        pool_cap_known[pid] = true;
        const std::uint64_t pool_cap = pbit->second->remaining_bytes;
        const std::uint64_t base_v = ex_views_by_pool.count(pid) ? ex_views_by_pool[pid] : 0ULL;
        const std::uint64_t bw  = ex_w.count(pid)   ? ex_w.at(pid)   : 0ULL;
        const std::uint64_t bkv = ex_kv.count(pid)  ? ex_kv.at(pid)  : 0ULL;
        const std::uint64_t bst = ex_st.count(pid)  ? ex_st.at(pid)  : 0ULL;
        const std::uint64_t bdr = ex_dr.count(pid)  ? ex_dr.at(pid)  : 0ULL;
        const std::uint64_t bws = ex_ws.count(pid)  ? ex_ws.at(pid)  : 0ULL;
        const std::uint64_t bh  = ex_hst.count(pid) ? ex_hst.at(pid) : 0ULL;
        const std::uint64_t hreq = (is_uma_p && pid == host_pid) ? uma_host_req : 0ULL;

        const std::uint64_t fixed_non_weight = sat_add_u64(
            base_v,
            sat_add_u64(
                sat_add_u64(sat_sub_u64(kv_by_pool[pid], bkv), sat_sub_u64(state_by_pool[pid], bst)),
                sat_add_u64(sat_sub_u64(draft_by_pool[pid], bdr),
                            sat_add_u64(sat_sub_u64(ws_by_pool[pid], bws),
                                        sat_add_u64(sat_sub_u64(hreq, bh), stage_by_pool[pid])))));
        if (fixed_non_weight > pool_cap) {
            sim.feasible = false;
            pool_exp_room[pid] = 0ULL;
            continue;
        }
        const std::uint64_t rem_after_fixed = pool_cap - fixed_non_weight;
        const std::uint64_t max_total_weights = sat_add_u64(bw, rem_after_fixed);
        if (non_exp_by_pool[pid] > max_total_weights) {
            sim.feasible = false;
            pool_exp_room[pid] = 0ULL;
            continue;
        }
        pool_exp_room[pid] = max_total_weights - non_exp_by_pool[pid];
    }

    // Check discrete host RAM ceiling against PLE + streaming/host KV backing.
    if (!sim.is_uma && host_avail_known_local(facts.host)) {
        const std::uint64_t host_usable = compute_host_usable_bytes(facts.host);
        const std::uint64_t host_fixed_req = sat_add_u64(ple_host_req, host_backing_bytes);
        if (host_fixed_req > host_usable) {
            sim.feasible = false;
        }
    }

    if (!sim.capacity_known) {
        return sim;
    }

    // Compute per-device expert budgets from pool headroom (proportional across devices in same pool).
    std::vector<PerDevicePlanSlice> slices;
    slices.reserve(n_devs);
    std::vector<std::uint64_t> slice_exp_budgets(n_devs, 0ULL);
    std::map<std::uint32_t, std::uint64_t> pool_room_rem = pool_exp_room;

    for (std::size_t i = 0u; i < n_devs; ++i) {
        const auto & d = sorted_devs[i];
        PerDevicePlanSlice sl{};
        sl.device_idx = d.device_idx;
        sl.mem_pool_id = d.mem_pool_id;
        sl.stable_device_id = d.stable_device_id;
        sl.kv_gpu_bytes = kv_per_dev[i];
        sl.fixed_non_full_state_bytes = state_per_dev[i];
        sl.draft_vram_bytes = draft_per_dev[i];
        const std::uint64_t owned_exp_i = static_cast<std::uint64_t>(
            std::floor(static_cast<double>(facts.model.total_expert_bytes) * split_weights[i]));
        std::uint64_t exp_i = owned_exp_i;
        if (!facts.model_weights_already_in_baseline && pool_cap_known[d.mem_pool_id]) {
            auto & rem = pool_room_rem[d.mem_pool_id];
            if (paged_moe) {
                exp_i = std::min(owned_exp_i, rem);
                rem -= exp_i;
            } else {
                if (owned_exp_i > rem) {
                    sim.feasible = false;
                    exp_i = rem;
                    rem = 0ULL;
                } else {
                    rem -= owned_exp_i;
                }
            }
        }
        if (paged_moe && owned_exp_i > 0ULL && exp_i < owned_exp_i &&
            min_paged_floor_bytes > 0ULL && exp_i < min_paged_floor_bytes) {
            sim.feasible = false;
        }
        slice_exp_budgets[i] = exp_i;
        sim.total_expert_budget_bytes = sat_add_u64(sim.total_expert_budget_bytes, exp_i);
        sl.weight_cs_bytes = sat_add_u64(non_exp_per_dev[i], exp_i);
        slices.push_back(std::move(sl));
    }

    // Compute remaining Host HS usable for MoE experts AFTER deducting PLE and active host KV backing.
    std::uint64_t eff_host_hs = 0ULL;
    if (!sim.is_uma) {
        const std::uint64_t raw_hs = compute_auto_host_hs_raw_bytes(facts, request);
        eff_host_hs = sat_sub_u64(raw_hs, sat_add_u64(ple_host_req, host_backing_bytes));
    }
    sim.effective_host_hs_bytes = eff_host_hs;

    sim.gross_residency_ratio = (facts.model.total_expert_bytes > 0ULL)
        ? std::clamp(static_cast<double>(sim.total_expert_budget_bytes) /
                         static_cast<double>(facts.model.total_expert_bytes),
                     0.0, 1.0)
        : 1.0;

    if (!paged_moe || phys_layers == 0u || facts.model.total_expert_bytes == 0ULL) {
        sim.binding_regime = MemoryRegime::Q1FullRes;
        sim.paged_residency_ratio = 1.0;
        return sim;
    }

    const std::uint32_t plan_ub = (effective_ubatch > 0u)
        ? effective_ubatch
        : (facts.workload.n_ubatch > 0u ? facts.workload.n_ubatch : 512u);
    const MoeResidentPagedSummary moe_sum = plan_moe_resident_paged_for_slices(
        facts, request, slices, slice_exp_budgets, eff_host_hs, plan_ub, nullptr);
    if (moe_sum.evaluated) {
        sim.binding_regime = parse_memory_regime_local(moe_sum.planned_memory_regime);
        sim.paged_floor_pct = moe_sum.planned_paged_floor_pct;
        sim.resident_layers = moe_sum.planned_resident_layers;
        sim.paged_layers = moe_sum.planned_paged_layers;
        sim.paged_residency_ratio = moe_sum.planned_paged_residency_ratio;
    }

    // Estimate per-device safe_ubatch limit from paged pool slots (0 = unrestricted).
    if (sim.paged_layers > 0u && avg_stride > 0ULL && model_e > 0u && model_k > 0u) {
        std::uint32_t min_safe_ub = 0u;
        for (std::size_t i = 0u; i < slices.size(); ++i) {
            const auto & sl = slices[i];
            if (sl.planned_paged_layers == 0u) {
                continue;
            }
            const std::uint64_t res_bytes =
                scale_u64_ratio(facts.model.total_expert_bytes, sl.planned_resident_layers, phys_layers);
            const std::uint64_t paged_budget = sat_sub_u64(slice_exp_budgets[i], res_bytes);
            const std::uint64_t raw_slots = paged_budget / avg_stride;
            const std::uint64_t usable_slots = (raw_slots > 1ULL) ? (raw_slots - 1ULL) : raw_slots;
            if (usable_slots < model_e) {
                const std::uint32_t dev_ub = static_cast<std::uint32_t>(
                    std::max<std::uint64_t>(1ULL, usable_slots / model_k));
                min_safe_ub = (min_safe_ub == 0u) ? dev_ub : std::min(min_safe_ub, dev_ub);
            }
        }
        sim.safe_ubatch = min_safe_ub;
    }
    return sim;
}

} // namespace

KvYieldEvaluationResult evaluate_kv_yield_to_experts(const KvYieldEvaluationInput & input) {
    KvYieldEvaluationResult out{};

    const bool is_uma_topo =
        (input.facts.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
         input.facts.topology.physical_topology == PhysicalTopology::WeakIgpu ||
         std::any_of(input.facts.topology.devices.begin(), input.facts.topology.devices.end(),
                     [](const DeviceFacts & d) { return d.is_unified_memory; }));
    if (input.is_streaming_qsa && is_uma_topo && !input.reduces_total_physical_footprint) {
        out.allow_auto = false;
        out.reason = "kv_yield_blocked_uma_no_physical_reduction";
        return out;
    }

    out.delta_vram_kv_bytes = sat_sub_u64(input.baseline_gpu_kv_bytes, input.reduced_gpu_kv_bytes);

    const PoolResidencySimResult base = simulate_pool_expert_residency_state(
        input.facts, input.request, input.precomputed_pool_budgets,
        input.baseline_gpu_kv_bytes, input.baseline_host_backing_bytes, 0ULL,
        input.draft_vram_bytes, input.draft_compute_slack_bytes, input.draft_device_idx,
        input.effective_ubatch);
    const PoolResidencySimResult red = simulate_pool_expert_residency_state(
        input.facts, input.request, input.precomputed_pool_budgets,
        input.reduced_gpu_kv_bytes, input.reduced_host_backing_bytes, input.reduced_staging_bytes,
        input.draft_vram_bytes, input.draft_compute_slack_bytes, input.draft_device_idx,
        input.effective_ubatch);

    out.baseline_expert_budget_bytes = base.total_expert_budget_bytes;
    out.reduced_expert_budget_bytes = red.total_expert_budget_bytes;
    out.baseline_regime = base.binding_regime;
    out.reduced_regime = red.binding_regime;
    out.baseline_paged_floor_pct = base.paged_floor_pct;
    out.reduced_paged_floor_pct = red.paged_floor_pct;
    out.baseline_paged_residency = base.paged_residency_ratio;
    out.reduced_paged_residency = red.paged_residency_ratio;
    out.baseline_safe_ubatch = base.safe_ubatch;
    out.reduced_safe_ubatch = red.safe_ubatch;

    if (!base.capacity_known) {
        out.allow_auto = false;
        out.reason = "kv_yield_capacity_unknown";
        return out;
    }

    if (out.delta_vram_kv_bytes == 0ULL && base.feasible) {
        out.allow_auto = false;
        out.reason = "kv_yield_zero_vram_gain";
        return out;
    }

    if (!red.feasible) {
        out.allow_auto = false;
        out.reason = "kv_yield_rejected_reduced_kv_infeasible";
        return out;
    }

    // Trigger 1: Capacity necessity (baseline full L0 KV cannot fit in pool cap D or expert floor).
    if (!base.feasible && red.feasible) {
        out.allow_auto = true;
        out.triggered_capacity_required = true;
        out.reason = "kv_yield_capacity_required";
        return out;
    }

    // Mandatory negative guard: reject KV yield whose host backing pushes experts from Q2 into Q3.
    if (base.binding_regime == MemoryRegime::Q2TypeCUpload &&
        red.binding_regime == MemoryRegime::Q3TypeCDisk) {
        out.allow_auto = false;
        out.rejected_host_hs_regression = true;
        out.reason = "kv_yield_rejected_host_hs_disk_bound_regression";
        return out;
    }

    // Trigger 2: Disk-Bound escape (Q3 -> Q2 or Q1 after accounting for host KV backing).
    if (base.binding_regime == MemoryRegime::Q3TypeCDisk &&
        (red.binding_regime == MemoryRegime::Q2TypeCUpload ||
         red.binding_regime == MemoryRegime::Q1FullRes)) {
        out.allow_auto = true;
        out.triggered_disk_escape = true;
        out.reason = "kv_yield_escapes_disk_bound";
        return out;
    }

    // Already all-resident with no capacity or microbatch bottleneck: keep full L0 KV.
    if (base.binding_regime == MemoryRegime::Q1FullRes && base.paged_layers == 0u && base.safe_ubatch == 0u) {
        out.allow_auto = false;
        out.reason = "kv_yield_already_full_resident";
        return out;
    }

    // Trigger 3a/3b: Working-set residency cliff (crosses paged_floor, OR +8% gross residency & >= 1.5 GiB).
    const double floor_ratio = static_cast<double>(
        (base.paged_floor_pct > 0u) ? base.paged_floor_pct : red.paged_floor_pct) / 100.0;
    const bool crosses_paged_floor =
        (base.paged_layers > 0u) && (floor_ratio > 0.0) &&
        (base.paged_residency_ratio + 1e-6 < floor_ratio) &&
        ((red.binding_regime == MemoryRegime::Q1FullRes) ||
         (red.paged_residency_ratio + 1e-6 >= floor_ratio) ||
         (red.gross_residency_ratio + 1e-6 >= floor_ratio));
    const double delta_rho = std::max(
        red.gross_residency_ratio - base.gross_residency_ratio,
        red.paged_residency_ratio - base.paged_residency_ratio);
    constexpr std::uint64_t kSignificantKvYieldBytes = 1536ULL * kMiB; // 1.5 GiB
    const bool significant_residency_jump =
        (base.paged_layers > 0u) &&
        (delta_rho + 1e-6 >= 0.08) &&
        (out.delta_vram_kv_bytes >= kSignificantKvYieldBytes);
    if (crosses_paged_floor || significant_residency_jump) {
        out.allow_auto = true;
        out.triggered_residency_cliff = true;
        out.reason = crosses_paged_floor
            ? "kv_yield_crosses_paged_floor_cliff"
            : "kv_yield_significant_residency_gain";
        return out;
    }

    // Trigger 3c: Safe microbatch cliff lift (< 64 lifted to unrestricted or >= 64).
    if (base.safe_ubatch > 0u && base.safe_ubatch < 64u &&
        (red.safe_ubatch == 0u || red.safe_ubatch >= 64u)) {
        out.allow_auto = true;
        out.triggered_ubatch_lift = true;
        out.reason = "kv_yield_lifts_safe_ubatch_cliff";
        return out;
    }

    out.allow_auto = false;
    out.reason = "kv_yield_below_cliff_threshold";
    return out;
}

StreamingCsSelectionResult select_optimal_streaming_cs_ratio(const StreamingCsSelectionInput & input) {
    StreamingCsSelectionResult out{};
    if (input.eff_kv_size == 0u) {
        out.reason = "streaming_unknown_ctx_size";
        return out;
    }

    const std::uint32_t kpool = (input.facts.model.qsa_compress_ratio > 0u)
        ? input.facts.model.qsa_compress_ratio : 4u;
    const std::uint32_t top_k = (input.facts.model.indexer_top_k > 0u)
        ? input.facts.model.indexer_top_k : 2048u;
    const KvStreamingGranularity base_gran =
        parse_kv_streaming_granularity(input.requested_granularity.c_str());

    // Compute single-slot minimum CS and multi-slot unified concurrent eviction lower bound.
    KvStreamingEnvConfig min_cfg{};
    min_cfg.enabled = true;
    min_cfg.cs_tokens = 1u;
    min_cfg.cs_tokens_explicit = true;
    min_cfg.granularity = base_gran;
    KvStreamingGranularity min_gran = base_gran;
    const std::uint32_t single_min_cs = compute_streaming_cs_size(
        input.eff_kv_size, min_cfg, kpool, top_k, &min_gran, nullptr);
    if (single_min_cs >= input.eff_kv_size) {
        out.fits_in_cs_bypass = true;
        out.reason = "streaming_fits_in_cs_bypass";
        return out;
    }

    std::uint32_t min_safe_cs = single_min_cs;
    const std::uint32_t np = std::max<std::uint32_t>(1u, input.facts.workload.n_parallel);
    if (np > 1u && input.facts.workload.kv_unified_requested) {
        const std::uint32_t per_slot_min = std::max<std::uint32_t>(top_k + 256u, 2048u);
        const std::uint64_t raw_multi = static_cast<std::uint64_t>(np) * static_cast<std::uint64_t>(per_slot_min);
        const std::uint64_t aligned_multi = ((raw_multi + 255ULL) / 256ULL) * 256ULL;
        if (aligned_multi >= static_cast<std::uint64_t>(input.eff_kv_size)) {
            out.fits_in_cs_bypass = true;
            out.reason = "streaming_multi_slot_min_cs_covers_ctx";
            return out;
        }
        min_safe_cs = std::max<std::uint32_t>(min_safe_cs, static_cast<std::uint32_t>(aligned_multi));
    }

    const std::uint64_t full_gpu_kv = input.facts.workload.kv_offload_gpu ? input.facts.estimated_kv_bytes : 0ULL;
    const std::uint64_t qsa_staging = std::clamp<std::uint64_t>(
        input.facts.estimated_kv_bytes / 16ULL, 8ULL * kMiB, 64ULL * kMiB);

    auto eval_one_layout = [&](std::uint32_t aligned_cs, double ratio_val,
                               KvStreamingGranularity gran_val, bool & out_host_reg,
                               std::string & out_last_reason) {
        if (aligned_cs == 0u || aligned_cs >= input.eff_kv_size) {
            return;
        }
        const double scale = static_cast<double>(aligned_cs) / static_cast<double>(input.eff_kv_size);
        const std::uint64_t reduced_gpu_kv = (full_gpu_kv > 0ULL)
            ? static_cast<std::uint64_t>(std::ceil(static_cast<double>(full_gpu_kv) * scale))
            : 0ULL;

        KvYieldEvaluationInput yin{};
        yin.facts = input.facts;
        yin.request = input.request;
        yin.precomputed_pool_budgets = input.precomputed_pool_budgets;
        yin.baseline_gpu_kv_bytes = full_gpu_kv;
        yin.reduced_gpu_kv_bytes = reduced_gpu_kv;
        yin.baseline_host_backing_bytes = 0ULL;
        yin.reduced_host_backing_bytes = input.facts.estimated_kv_bytes;
        yin.reduced_staging_bytes = qsa_staging;
        yin.draft_vram_bytes = input.draft_vram_bytes;
        yin.draft_compute_slack_bytes = input.draft_compute_slack_bytes;
        yin.draft_device_idx = input.draft_device_idx;
        yin.effective_ubatch = input.effective_ubatch;
        yin.is_streaming_qsa = true;
        yin.reduces_total_physical_footprint = false;

        const KvYieldEvaluationResult yres = evaluate_kv_yield_to_experts(yin);
        if (yres.rejected_host_hs_regression) {
            out_host_reg = true;
        }
        out_last_reason = yres.reason;
        if (yres.allow_auto) {
            StreamingCsCandidateOption opt{};
            opt.cs_tokens = aligned_cs;
            opt.cs_ratio = ratio_val;
            opt.granularity = kv_streaming_granularity_name(gran_val);
            opt.yield_reason = yres.reason;
            if (!out.activate_streaming) {
                out.activate_streaming = true;
                out.selected_cs_tokens = opt.cs_tokens;
                out.selected_cs_ratio = opt.cs_ratio;
                out.selected_granularity = opt.granularity;
                out.winning_yield = yres;
                out.reason = yres.reason;
            }
            if (input.allow_step_down || out.candidate_layouts.empty()) {
                out.candidate_layouts.push_back(std::move(opt));
            }
        }
    };

    bool any_host_hs_reg = false;
    std::string last_reason;

    if (input.has_explicit_cs_lock) {
        KvStreamingEnvConfig lock_cfg{};
        lock_cfg.enabled = true;
        lock_cfg.granularity = base_gran;
        if (input.locked_cs_tokens > 0u) {
            lock_cfg.cs_tokens = input.locked_cs_tokens;
            lock_cfg.cs_tokens_explicit = true;
            lock_cfg.cs_ratio = static_cast<float>(input.locked_cs_ratio);
            lock_cfg.cs_ratio_explicit = false;
        } else if (input.locked_cs_ratio > 0.0) {
            lock_cfg.cs_ratio = static_cast<float>(input.locked_cs_ratio);
            lock_cfg.cs_ratio_explicit = true;
            lock_cfg.cs_tokens_explicit = false;
        }
        KvStreamingGranularity resolved_gran = base_gran;
        const std::uint32_t aligned = compute_streaming_cs_size(
            input.eff_kv_size, lock_cfg, kpool, top_k, &resolved_gran, nullptr);
        if (aligned >= input.eff_kv_size) {
            out.fits_in_cs_bypass = true;
            out.reason = "streaming_fits_in_cs_bypass";
            return out;
        }
        const double eff_ratio = (input.locked_cs_ratio > 0.0)
            ? input.locked_cs_ratio
            : (static_cast<double>(aligned) / static_cast<double>(input.eff_kv_size));
        eval_one_layout(aligned, eff_ratio, resolved_gran, any_host_hs_reg, last_reason);
    } else {
        // Unlocked discrete ratio tiers sorted largest-first so the largest CS meeting the cliff wins.
        static constexpr double kDiscreteRatios[3] = { 0.50, 0.35, 0.25 };
        std::set<std::uint32_t> seen_cs;
        for (double ratio : kDiscreteRatios) {
            const std::uint32_t raw_target = static_cast<std::uint32_t>(
                std::min<double>(static_cast<double>(input.eff_kv_size),
                                 std::ceil(static_cast<double>(input.eff_kv_size) * ratio)));
            KvStreamingEnvConfig cfg{};
            cfg.enabled = true;
            cfg.granularity = base_gran;
            if (raw_target < min_safe_cs) {
                cfg.cs_tokens = min_safe_cs;
                cfg.cs_tokens_explicit = true;
                cfg.cs_ratio_explicit = false;
            } else {
                cfg.cs_ratio = static_cast<float>(ratio);
                cfg.cs_ratio_explicit = true;
                cfg.cs_tokens_explicit = false;
            }
            KvStreamingGranularity resolved_gran = base_gran;
            const std::uint32_t aligned = compute_streaming_cs_size(
                input.eff_kv_size, cfg, kpool, top_k, &resolved_gran, nullptr);
            if (aligned < min_safe_cs || aligned >= input.eff_kv_size) {
                continue;
            }
            if (!seen_cs.insert(aligned).second) {
                continue;
            }
            eval_one_layout(aligned, ratio, resolved_gran, any_host_hs_reg, last_reason);
        }
    }

    if (!out.activate_streaming) {
        out.rejected_host_hs_regression = any_host_hs_reg;
        out.reason = any_host_hs_reg
            ? "kv_yield_rejected_host_hs_disk_bound_regression"
            : (last_reason.empty() ? "kv_yield_below_cliff_threshold" : last_reason);
    }
    return out;
}

SpecDraftCliffResult evaluate_spec_draft_residency_cliff(const SpecDraftCliffInput & input) {
    SpecDraftCliffResult out{};
    if (input.draft_vram_bytes == 0ULL && input.draft_compute_slack_bytes == 0ULL) {
        return out;
    }

    const PoolResidencySimResult base = simulate_pool_expert_residency_state(
        input.facts, input.request, input.precomputed_pool_budgets,
        input.active_gpu_kv_bytes, input.active_host_backing_bytes, input.active_staging_bytes,
        0ULL, 0ULL, -1, input.effective_ubatch);
    const PoolResidencySimResult after = simulate_pool_expert_residency_state(
        input.facts, input.request, input.precomputed_pool_budgets,
        input.active_gpu_kv_bytes, input.active_host_backing_bytes, input.active_staging_bytes,
        input.draft_vram_bytes, input.draft_compute_slack_bytes, input.draft_device_idx,
        input.effective_ubatch);

    out.baseline_regime = base.binding_regime;
    out.after_regime = after.binding_regime;
    out.baseline_paged_floor_pct = base.paged_floor_pct;
    out.baseline_paged_residency = base.paged_residency_ratio;
    out.after_paged_residency = after.paged_residency_ratio;
    out.baseline_safe_ubatch = base.safe_ubatch;
    out.after_safe_ubatch = after.safe_ubatch;
    out.net_incremental_draft_bytes = after.net_incremental_draft_bytes;
    out.target_pool_cap_d_bytes = after.target_pool_cap_d_bytes;

    if (!base.capacity_known || !base.feasible) {
        return out;
    }

    // If the draft itself exceeds physical pool cap D, report capacity_infeasible so standard
    // pool-capacity pre-load pruning handles OOM distinctly from residency-cliff demotion.
    if (!after.feasible) {
        out.capacity_infeasible = true;
        return out;
    }

    // Trigger 1: Pushes expert residency below paged_floor - 5% with at least an 8% drop.
    const std::uint32_t eff_floor_pct = (base.paged_floor_pct > 0u)
        ? base.paged_floor_pct : after.paged_floor_pct;
    const double floor_ratio = static_cast<double>(eff_floor_pct) / 100.0;
    const double drop_rho = std::max(
        base.gross_residency_ratio - after.gross_residency_ratio,
        base.paged_residency_ratio - after.paged_residency_ratio);
    if (floor_ratio > 0.0 &&
        base.gross_residency_ratio + 1e-6 >= floor_ratio &&
        after.paged_residency_ratio + 1e-6 < (floor_ratio - 0.05) &&
        drop_rho + 1e-6 >= 0.08) {
        out.triggered_paged_floor = true;
    }

    // Trigger 2: Pushes Upload-Bound (or Full-Res) experts into Q3 Disk-Bound.
    if ((base.binding_regime == MemoryRegime::Q2TypeCUpload ||
         base.binding_regime == MemoryRegime::Q1FullRes) &&
        after.binding_regime == MemoryRegime::Q3TypeCDisk) {
        out.triggered_disk_bound = true;
    }

    // Trigger 3: Low-memory UMA ultra-low residency protection (rho_base < 25% and net draft > 10% of D).
    if (base.is_uma &&
        base.paged_residency_ratio + 1e-6 < 0.25 &&
        after.target_pool_cap_d_bytes > 0ULL &&
        sat_mul_u64(after.net_incremental_draft_bytes, 10ULL) > after.target_pool_cap_d_bytes) {
        out.triggered_uma_low_res = true;
    }

    // Trigger 4: Collapses trunk safe_ubatch by more than 50% (or unrestricted -> < 32).
    if ((base.safe_ubatch == 0u && after.safe_ubatch > 0u && after.safe_ubatch < 32u) ||
        (base.safe_ubatch > 0u && after.safe_ubatch > 0u &&
         static_cast<std::uint64_t>(after.safe_ubatch) * 2ULL < static_cast<std::uint64_t>(base.safe_ubatch))) {
        out.triggered_ubatch_collapse = true;
    }

    if (out.triggered_paged_floor || out.triggered_disk_bound ||
        out.triggered_uma_low_res || out.triggered_ubatch_collapse) {
        out.demote = true;
        out.reason_code = "spec_draft_demoted_expert_residency_cliff";
        std::string det;
        auto append_det = [&](const char * tok) {
            if (!det.empty()) det += "+";
            det += tok;
        };
        if (out.triggered_paged_floor)     append_det("paged_floor_breach");
        if (out.triggered_disk_bound)      append_det("disk_bound_regression");
        if (out.triggered_uma_low_res)     append_det("uma_low_residency_pressure");
        if (out.triggered_ubatch_collapse) append_det("safe_ubatch_collapse");
        out.detail = std::move(det);
    }
    return out;
}

MoeAsyncColdPreferenceResult evaluate_moe_async_and_cold_preference(
    const MoeAsyncColdPreferenceInput & input) noexcept {
    MoeAsyncColdPreferenceResult out{};

    constexpr std::uint64_t kSmallExpertUploadBytesThreshold = 8ULL * 1024ULL * 1024ULL; // 8 MiB/expert
    const bool is_small_expert =
        (input.avg_expert_bytes == 0ULL) || (input.avg_expert_bytes <= kSmallExpertUploadBytesThreshold);
    const bool is_known_small_expert =
        (input.avg_expert_bytes > 0ULL) && (input.avg_expert_bytes <= kSmallExpertUploadBytesThreshold);
    out.is_small_expert_upload_bound =
        (input.regime == MemoryRegime::Q2TypeCUpload) && is_small_expert;

    // 1. Cold-CPU resolution (respect explicit locks, strict_exact, manual mode, and regime).
    if (!input.is_paged_moe || input.cold_cpu_disabled ||
        (input.cold_cpu_explicit && input.req_cold_cpu_mode == "off")) {
        out.preferred_cold_cpu_mode = "off";
    } else if (input.cold_cpu_explicit && input.req_cold_cpu_mode == "on") {
        out.preferred_cold_cpu_mode = "on";
    } else if (!input.is_manual_mode && input.req_cold_cpu_mode == "auto" &&
               !input.strict_exact && input.host_hs_usable &&
               input.cold_traits_ok && input.cold_types_ok) {
        const double cold_thresh = (input.n_parallel > 1u) ? 0.55 : 0.25;
        if (input.regime == MemoryRegime::Q3TypeCDisk) {
            if (input.vram_coverage_ratio < cold_thresh) {
                out.cold_cpu_auto_eligible = true;
                out.preferred_cold_cpu_mode = "auto";
            }
        } else if (input.regime == MemoryRegime::Q2TypeCUpload) {
            if (!is_small_expert && input.vram_coverage_ratio < cold_thresh) {
                out.cold_cpu_auto_eligible = true;
                out.preferred_cold_cpu_mode = "auto";
            }
        }
    }

    // 2. Async H2D & dual-branch resolution (capabilities, hard locks, and regime).
    const bool overlap_off =
        input.async_pipeline_disabled ||
        (input.async_overlap_explicit && input.req_async_overlap_mode == "off") ||
        (input.req_async_overlap_mode == "off");
    if (!input.is_paged_moe || overlap_off) {
        out.preferred_async_h2d_mode = "off";
        out.preferred_dual_branch_mode = "off";
        out.reason = !input.is_paged_moe ? "non_paged_all_off" : "async_pipeline_disabled";
        return out;
    }

    if (input.async_h2d_explicit && input.req_async_h2d_mode == "off") {
        out.preferred_async_h2d_mode = "off";
    } else if (input.async_h2d_explicit && input.req_async_h2d_mode == "on") {
        out.preferred_async_h2d_mode = "on";
    } else if (!input.is_manual_mode && input.req_async_h2d_mode == "auto") {
        if (input.async_capability_split.async_h2d_eligible &&
            (input.regime == MemoryRegime::Q2TypeCUpload ||
             input.regime == MemoryRegime::Q3TypeCDisk)) {
            out.async_h2d_auto_eligible = true;
            out.preferred_async_h2d_mode = "auto";
        } else {
            out.preferred_async_h2d_mode = "off";
        }
    }

    if (input.dual_branch_explicit && input.req_dual_branch_mode == "off") {
        out.preferred_dual_branch_mode = "off";
    } else if (input.dual_branch_explicit && input.req_dual_branch_mode == "on") {
        out.preferred_dual_branch_mode = "on";
    } else if (out.preferred_async_h2d_mode == "off") {
        out.preferred_dual_branch_mode = "off";
    } else if (!input.is_manual_mode && input.req_dual_branch_mode == "auto") {
        const bool cold_cpu_active = (out.preferred_cold_cpu_mode != "off");
        if (input.regime == MemoryRegime::Q3TypeCDisk &&
            input.async_capability_split.dual_branch_eligible &&
            (!is_known_small_expert || cold_cpu_active)) {
            out.dual_branch_auto_eligible = true;
            out.preferred_dual_branch_mode = "auto";
        } else {
            out.preferred_dual_branch_mode = "off";
        }
    }

    switch (input.regime) {
        case MemoryRegime::Q1FullRes:
            out.reason = "q1_full_res_prefer_sequential";
            break;
        case MemoryRegime::Q4aUmaMid:
        case MemoryRegime::Q4bUmaLow:
            out.reason = "q4_uma_prefer_off";
            break;
        case MemoryRegime::Q2TypeCUpload:
            if (!input.async_capability_split.async_h2d_eligible) {
                out.reason = "q2_upload_no_async_h2d_fallback_sequential";
            } else if (out.is_small_expert_upload_bound) {
                out.reason = "q2_small_expert_single_stream_h2d_no_dual_branch_no_cold_cpu";
            } else {
                out.reason = "q2_upload_single_stream_h2d_no_dual_branch";
            }
            break;
        case MemoryRegime::Q3TypeCDisk:
            if (!input.async_capability_split.async_h2d_eligible) {
                out.reason = "q3_disk_no_async_h2d_fallback_sequential";
            } else if (out.preferred_dual_branch_mode == "off" && is_known_small_expert &&
                       out.preferred_cold_cpu_mode == "off") {
                out.reason = "q3_disk_small_expert_single_stream_h2d_no_dual_branch";
            } else if (input.async_capability_split.dynamic_empty_branch_skip_eligible) {
                out.reason = "q3_disk_full_pipeline_dual_branch_sched_skip";
            } else {
                out.reason = "q3_disk_dual_branch_ordinary_merge";
            }
            break;
    }
    return out;
}

// ============================================================================
// Same-sample shadow planning comparator (independent legacy vs pass pipeline)
// ============================================================================

const char * shadow_diff_category_name(ShadowDiffCategory category) noexcept {
    switch (category) {
        case ShadowDiffCategory::None:                           return "none";
        case ShadowDiffCategory::PinnedSyncConflictPolicy:       return "pinned_sync_conflict_policy";
        case ShadowDiffCategory::TypeAExplicitColdCpuPolicy:     return "type_a_explicit_cold_cpu_policy";
        case ShadowDiffCategory::TomlStrictExactSpecConflict:    return "toml_strict_exact_spec_conflict";
        case ShadowDiffCategory::ConfigDirTomlScanExtension:     return "config_dir_toml_scan_extension";
        case ShadowDiffCategory::MatchTopologyWeakIgpuExtension: return "match_topology_weak_igpu_extension";
        case ShadowDiffCategory::MatchEnvCpuAliasExtension:      return "match_env_cpu_alias_extension";
        case ShadowDiffCategory::ConfigDirConditionalMatchSkip:  return "config_dir_conditional_match_skip";
        case ShadowDiffCategory::InstanceScopedEnvMigration:     return "instance_scoped_env_migration";
        case ShadowDiffCategory::BaselineExtCapsAlignment:       return "baseline_ext_caps_alignment";
        case ShadowDiffCategory::PresetNoneCancellation:         return "preset_none_cancellation";
        case ShadowDiffCategory::ConfigDirSymlinkFailClosed:     return "config_dir_symlink_fail_closed";
        case ShadowDiffCategory::Unwhitelisted:                  return "unwhitelisted";
    }
    return "unwhitelisted";
}

void evaluate_shadow_comparison_diffs(const ShadowComparisonSample & sample,
                                      ShadowComparisonReport & rep) {
    rep.diffs.clear();
    rep.total_diffs = 0u;
    rep.whitelisted_diffs = 0u;
    rep.unwhitelisted_diffs = 0u;

    auto add_diff = [&](std::string field,
                        std::string legacy_val,
                        std::string pass_val,
                        ShadowDiffCategory cat,
                        std::string note = "") {
        rep.diffs.push_back(ShadowDiffEntry{
            std::move(field),
            std::move(legacy_val),
            std::move(pass_val),
            cat,
            std::move(note),
        });
        ++rep.total_diffs;
        if (cat == ShadowDiffCategory::Unwhitelisted) {
            ++rep.unwhitelisted_diffs;
        } else if (cat != ShadowDiffCategory::None) {
            ++rep.whitelisted_diffs;
        }
    };

    const bool legacy_b1_selected =
        (rep.legacy_kv_auto.effective_mode == KvOffloadMode::b1_hybrid) ||
        (rep.legacy_kv_auto.tier == KvAutoTier::b1_hybrid);
    const bool legacy_feasible =
        rep.legacy_kv_auto.feasible &&
        (!legacy_b1_selected || sample.pre_kv_devices.empty() || rep.legacy_pre_kv.feasible) &&
        rep.legacy_host_budget.feasible;

    if (!rep.pass_candidate_ok) {
        bool all_hard_are_toml_spec_conflict = false;
        bool has_any_hard = false;
        bool has_joint_infeasible = false;
        bool has_other_hard = false;
        for (const auto & d : rep.pass_diags) {
            if (d.severity != ConflictDiagnostic::Severity::HardConflict) {
                continue;
            }
            has_any_hard = true;
            if (d.rule_id == "conflict_kv_tiered_with_spec" ||
                d.rule_id == "conflict_exact_with_spec_auto_on" ||
                d.rule_id == "conflict_strict_exact_with_spec" ||
                d.rule_id == "conflict_strict_exact_violation") {
                all_hard_are_toml_spec_conflict = true;
            } else if (d.rule_id == "joint_capacity_infeasible") {
                has_joint_infeasible = true;
            } else {
                has_other_hard = true;
            }
        }
        if (has_joint_infeasible && !has_other_hard && !legacy_feasible) {
            // Compare exact failure stage rather than blindly short-circuiting!
            const bool pass_b1_selected =
                (rep.pass_joint_plan.kv_auto_plan.effective_mode == KvOffloadMode::b1_hybrid) ||
                (rep.pass_joint_plan.kv_auto_plan.tier == KvAutoTier::b1_hybrid);
            std::string pass_stage = "unknown";
            if (!rep.pass_joint_plan.kv_auto_plan.feasible) {
                pass_stage = "kv_auto";
            } else if (pass_b1_selected && !sample.pre_kv_devices.empty() &&
                       !rep.pass_joint_plan.pre_kv_multi_gpu_plan.feasible) {
                pass_stage = "pre_kv_b1";
            } else if (!rep.pass_joint_plan.host_budget_plan.feasible) {
                pass_stage = "host_budget";
            }
            if (rep.legacy_infeasible_stage != pass_stage) {
                add_diff("infeasible_stage",
                         rep.legacy_infeasible_stage,
                         pass_stage,
                         ShadowDiffCategory::Unwhitelisted,
                         "both sides failed capacity check at different stages");
            }
            if (rep.legacy_kv_auto.tier != rep.pass_joint_plan.kv_auto_plan.tier) {
                add_diff("kv_auto.tier",
                         kv_auto_tier_name(rep.legacy_kv_auto.tier),
                         kv_auto_tier_name(rep.pass_joint_plan.kv_auto_plan.tier),
                         ShadowDiffCategory::Unwhitelisted);
            }
            return;
        }
        if (sample.is_toml_syntax && has_any_hard && all_hard_are_toml_spec_conflict && !has_other_hard && !has_joint_infeasible) {
            add_diff("phase2_candidate_validation",
                     "legacy_silent_spec_block",
                     "toml_phase2_hard_conflict",
                     ShadowDiffCategory::TomlStrictExactSpecConflict,
                     "strict declarative TOML fails closed on explicit cold/exact KV vs spec-auto=on");
            return;
        }
        std::string diag_summary;
        for (const auto & d : rep.pass_diags) {
            if (!diag_summary.empty()) diag_summary += "; ";
            diag_summary += d.code + ":" + d.rule_id;
        }
        add_diff("phase2_candidate_validation",
                 legacy_feasible ? "accepted" : ("infeasible:" + rep.legacy_infeasible_stage),
                 "rejected(" + diag_summary + ")",
                 ShadowDiffCategory::Unwhitelisted);
        return;
    }

    // 3a. Derived EnvClass parity
    const PolicyEnvClass legacy_policy_env =
        derive_policy_env_class(rep.legacy_env.env_class, sample.facts.topology.physical_topology);
    if (legacy_policy_env != rep.pass_joint_plan.derived_env_class) {
        add_diff("derived_env_class",
                 policy_env_class_name(legacy_policy_env),
                 policy_env_class_name(rep.pass_joint_plan.derived_env_class),
                 ShadowDiffCategory::Unwhitelisted);
    }

    // 3b. KV Auto Plan parity (global & per-GPU heterogeneous tiers + warm cache)
    const auto & lk = rep.legacy_kv_auto;
    const auto & pk = rep.pass_joint_plan.kv_auto_plan;
    if (lk.feasible != pk.feasible) {
        add_diff("kv_auto.feasible", lk.feasible ? "true" : "false", pk.feasible ? "true" : "false",
                 ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.route != pk.route) {
        add_diff("kv_auto.route", kv_auto_route_name(lk.route), kv_auto_route_name(pk.route),
                 ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.tier != pk.tier) {
        add_diff("kv_auto.tier", kv_auto_tier_name(lk.tier), kv_auto_tier_name(pk.tier),
                 ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.effective_mode != pk.effective_mode) {
        add_diff("kv_auto.effective_mode", kv_offload_mode_name(lk.effective_mode),
                 kv_offload_mode_name(pk.effective_mode), ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.cold_dtype != pk.cold_dtype) {
        add_diff("kv_auto.cold_dtype", kv_b3_cold_dtype_name(lk.cold_dtype),
                 kv_b3_cold_dtype_name(pk.cold_dtype), ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.sparse_enabled != pk.sparse_enabled) {
        add_diff("kv_auto.sparse_enabled", lk.sparse_enabled ? "true" : "false",
                 pk.sparse_enabled ? "true" : "false", ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.auto_q8_0_selected != pk.auto_q8_0_selected) {
        add_diff("kv_auto.auto_q8_0_selected", lk.auto_q8_0_selected ? "true" : "false",
                 pk.auto_q8_0_selected ? "true" : "false", ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.est_gpu_kv_bytes != pk.est_gpu_kv_bytes) {
        add_diff("kv_auto.est_gpu_kv_bytes", to_str_classic(lk.est_gpu_kv_bytes),
                 to_str_classic(pk.est_gpu_kv_bytes), ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.est_host_kv_bytes != pk.est_host_kv_bytes) {
        add_diff("kv_auto.est_host_kv_bytes", to_str_classic(lk.est_host_kv_bytes),
                 to_str_classic(pk.est_host_kv_bytes), ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.warm_pages != rep.pass_joint_plan.warm_pages) {
        add_diff("kv_auto.warm_pages", to_str_classic(lk.warm_pages),
                 to_str_classic(rep.pass_joint_plan.warm_pages), ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.warm_lag1 != rep.pass_joint_plan.warm_lag1) {
        add_diff("kv_auto.warm_lag1", lk.warm_lag1 ? "true" : "false",
                 rep.pass_joint_plan.warm_lag1 ? "true" : "false", ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.warm_dtype != rep.pass_joint_plan.warm_dtype) {
        add_diff("kv_auto.warm_dtype", kv_b3_warm_dtype_name(lk.warm_dtype),
                 kv_b3_warm_dtype_name(rep.pass_joint_plan.warm_dtype), ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.est_warm_gpu_bytes != rep.pass_joint_plan.est_warm_gpu_bytes) {
        add_diff("kv_auto.est_warm_gpu_bytes", to_str_classic(lk.est_warm_gpu_bytes),
                 to_str_classic(rep.pass_joint_plan.est_warm_gpu_bytes), ShadowDiffCategory::Unwhitelisted);
    }
    if (lk.cold_disk_spill_active != pk.cold_disk_spill_active) {
        add_diff("kv_auto.cold_disk_spill_active", lk.cold_disk_spill_active ? "true" : "false",
                 pk.cold_disk_spill_active ? "true" : "false", ShadowDiffCategory::Unwhitelisted);
    }

    // Per-GPU mixed-tier parity & mandatory slice presence check!
    if (lk.per_gpu.size() != pk.per_gpu.size()) {
        add_diff("kv_auto.per_gpu.size", to_str_classic(lk.per_gpu.size()),
                 to_str_classic(pk.per_gpu.size()), ShadowDiffCategory::Unwhitelisted);
    } else {
        for (std::size_t d = 0u; d < lk.per_gpu.size(); ++d) {
            const auto & lg = lk.per_gpu[d];
            const auto & pg = pk.per_gpu[d];
            const std::string pfx = "kv_auto.per_gpu[" + std::to_string(d) + "].";
            if (lg.device_index != pg.device_index) {
                add_diff(pfx + "device_index", to_str_classic(lg.device_index),
                         to_str_classic(pg.device_index), ShadowDiffCategory::Unwhitelisted);
            }
            if (lg.tier != pg.tier) {
                add_diff(pfx + "tier", kv_auto_tier_name(lg.tier),
                         kv_auto_tier_name(pg.tier), ShadowDiffCategory::Unwhitelisted);
            }
            if (lg.cold_dtype != pg.cold_dtype) {
                add_diff(pfx + "cold_dtype", kv_b3_cold_dtype_name(lg.cold_dtype),
                         kv_b3_cold_dtype_name(pg.cold_dtype), ShadowDiffCategory::Unwhitelisted);
            }
            if (lg.est_gpu_kv_bytes != pg.est_gpu_kv_bytes) {
                add_diff(pfx + "est_gpu_kv_bytes", to_str_classic(lg.est_gpu_kv_bytes),
                         to_str_classic(pg.est_gpu_kv_bytes), ShadowDiffCategory::Unwhitelisted);
            }
            if (lg.est_host_kv_bytes != pg.est_host_kv_bytes) {
                add_diff(pfx + "est_host_kv_bytes", to_str_classic(lg.est_host_kv_bytes),
                         to_str_classic(pg.est_host_kv_bytes), ShadowDiffCategory::Unwhitelisted);
            }
            bool found_matching_slice = false;
            for (const auto & slice : rep.pass_candidate.per_device_slices) {
                if (slice.device_idx == lg.device_index) {
                    found_matching_slice = true;
                    if (slice.kv_tier_code != kv_auto_tier_to_plan_code(lg.tier)) {
                        add_diff(pfx + "candidate_slice.kv_tier_code",
                                 to_str_classic(static_cast<unsigned>(kv_auto_tier_to_plan_code(lg.tier))),
                                 to_str_classic(static_cast<unsigned>(slice.kv_tier_code)),
                                 ShadowDiffCategory::Unwhitelisted);
                    }
                    if (slice.kv_cold_dtype != kv_b3_cold_dtype_name(lg.cold_dtype)) {
                        add_diff(pfx + "candidate_slice.kv_cold_dtype",
                                 kv_b3_cold_dtype_name(lg.cold_dtype),
                                 slice.kv_cold_dtype,
                                 ShadowDiffCategory::Unwhitelisted);
                    }
                    if (slice.kv_gpu_bytes != lg.est_gpu_kv_bytes) {
                        add_diff(pfx + "candidate_slice.kv_gpu_bytes",
                                 to_str_classic(lg.est_gpu_kv_bytes),
                                 to_str_classic(slice.kv_gpu_bytes),
                                 ShadowDiffCategory::Unwhitelisted);
                    }
                    break;
                }
            }
            if (!found_matching_slice) {
                add_diff(pfx + "candidate_slice.missing",
                         "device=" + to_str_classic(lg.device_index),
                         "missing",
                         ShadowDiffCategory::Unwhitelisted);
            }
        }
    }
    if (rep.pass_candidate.per_device_slices.size() != sample.facts.topology.devices.size() &&
        !sample.facts.topology.devices.empty()) {
        add_diff("candidate.per_device_slices.size",
                 to_str_classic(sample.facts.topology.devices.size()),
                 to_str_classic(rep.pass_candidate.per_device_slices.size()),
                 ShadowDiffCategory::Unwhitelisted);
    }

    // 3c. Multi-GPU Pre-KV B1 parity
    if (!sample.pre_kv_devices.empty()) {
        const auto & lp = rep.legacy_pre_kv;
        const auto & pp = rep.pass_joint_plan.pre_kv_multi_gpu_plan;
        if (lp.feasible != pp.feasible) {
            add_diff("pre_kv.feasible", lp.feasible ? "true" : "false", pp.feasible ? "true" : "false",
                     ShadowDiffCategory::Unwhitelisted);
        }
        if (lp.total_vram_kv_est_bytes != pp.total_vram_kv_est_bytes) {
            add_diff("pre_kv.total_vram_kv_est_bytes", to_str_classic(lp.total_vram_kv_est_bytes),
                     to_str_classic(pp.total_vram_kv_est_bytes), ShadowDiffCategory::Unwhitelisted);
        }
        if (lp.total_cpu_kv_est_bytes != pp.total_cpu_kv_est_bytes) {
            add_diff("pre_kv.total_cpu_kv_est_bytes", to_str_classic(lp.total_cpu_kv_est_bytes),
                     to_str_classic(pp.total_cpu_kv_est_bytes), ShadowDiffCategory::Unwhitelisted);
        }
        if (lp.cpu_kv_layer_mask != pp.cpu_kv_layer_mask) {
            add_diff("pre_kv.cpu_kv_layer_mask", to_str_classic(lp.cpu_kv_layer_mask.size()),
                     to_str_classic(pp.cpu_kv_layer_mask.size()), ShadowDiffCategory::Unwhitelisted);
        }
    }

    // 3d. Post-KV single-deduction settlement parity
    if (rep.legacy_post_kv.size() != rep.pass_joint_plan.post_kv_settled.size()) {
        add_diff("post_kv.size", to_str_classic(rep.legacy_post_kv.size()),
                 to_str_classic(rep.pass_joint_plan.post_kv_settled.size()),
                 ShadowDiffCategory::Unwhitelisted);
    } else {
        for (std::size_t i = 0u; i < rep.legacy_post_kv.size(); ++i) {
            const auto & ls = rep.legacy_post_kv[i];
            const auto & ps = rep.pass_joint_plan.post_kv_settled[i];
            const std::string pfx = "post_kv[" + std::to_string(i) + "].";
            if (ls.net_expert_vram_bytes != ps.net_expert_vram_bytes) {
                add_diff(pfx + "net_expert_vram_bytes", to_str_classic(ls.net_expert_vram_bytes),
                         to_str_classic(ps.net_expert_vram_bytes), ShadowDiffCategory::Unwhitelisted);
            }
            if (ls.kv_deducted_once_bytes != ps.kv_deducted_once_bytes) {
                add_diff(pfx + "kv_deducted_once_bytes", to_str_classic(ls.kv_deducted_once_bytes),
                         to_str_classic(ps.kv_deducted_once_bytes), ShadowDiffCategory::Unwhitelisted);
            }
            if (ls.total_reserves_bytes != ps.total_reserves_bytes) {
                add_diff(pfx + "total_reserves_bytes", to_str_classic(ls.total_reserves_bytes),
                         to_str_classic(ps.total_reserves_bytes), ShadowDiffCategory::Unwhitelisted);
            }
        }
    }

    // 3e. Host budget 4-tier waterfall parity
    {
        const auto & lh = rep.legacy_host_budget;
        const auto & ph = rep.pass_joint_plan.host_budget_plan;
        if (lh.feasible != ph.feasible) {
            add_diff("host_budget.feasible", lh.feasible ? "true" : "false", ph.feasible ? "true" : "false",
                     ShadowDiffCategory::Unwhitelisted);
        }
        if (lh.os_safety_reserve_bytes != ph.os_safety_reserve_bytes) {
            add_diff("host_budget.os_safety_reserve_bytes", to_str_classic(lh.os_safety_reserve_bytes),
                     to_str_classic(ph.os_safety_reserve_bytes), ShadowDiffCategory::Unwhitelisted);
        }
        if (lh.expert_hs_budget_bytes != ph.expert_hs_budget_bytes) {
            add_diff("host_budget.expert_hs_budget_bytes", to_str_classic(lh.expert_hs_budget_bytes),
                     to_str_classic(ph.expert_hs_budget_bytes), ShadowDiffCategory::Unwhitelisted);
        }
        if (lh.kv_cold_pool_bytes != ph.kv_cold_pool_bytes) {
            add_diff("host_budget.kv_cold_pool_bytes", to_str_classic(lh.kv_cold_pool_bytes),
                     to_str_classic(ph.kv_cold_pool_bytes), ShadowDiffCategory::Unwhitelisted);
        }
        if (lh.effective_cache_ram_mib != ph.effective_cache_ram_mib) {
            add_diff("host_budget.effective_cache_ram_mib", to_str_classic(lh.effective_cache_ram_mib),
                     to_str_classic(ph.effective_cache_ram_mib), ShadowDiffCategory::Unwhitelisted);
        }
    }

    // 3f. Microbatch cap, SlotMicrobatchScheduler, mixed prefill cap, spec concurrency gate
    if (rep.legacy_effective_max_ubatch != rep.pass_joint_plan.effective_max_ubatch) {
        add_diff("effective_max_ubatch", to_str_classic(rep.legacy_effective_max_ubatch),
                 to_str_classic(rep.pass_joint_plan.effective_max_ubatch), ShadowDiffCategory::Unwhitelisted);
    }
    if (rep.legacy_slot_sched_enabled != rep.pass_joint_plan.slot_sched_enabled) {
        add_diff("slot_sched_enabled", rep.legacy_slot_sched_enabled ? "true" : "false",
                 rep.pass_joint_plan.slot_sched_enabled ? "true" : "false", ShadowDiffCategory::Unwhitelisted);
    }
    if (rep.legacy_mixed_prefill_limit != rep.pass_joint_plan.mixed_batch_prefill_limit) {
        add_diff("mixed_batch_prefill_limit", to_str_classic(rep.legacy_mixed_prefill_limit),
                 to_str_classic(rep.pass_joint_plan.mixed_batch_prefill_limit), ShadowDiffCategory::Unwhitelisted);
    }
    {
        const auto & lg = rep.legacy_spec_gate;
        const auto & pg = rep.pass_joint_plan.spec_concurrency_gate;
        if (lg.gated != pg.gated || lg.skipped != pg.skipped || lg.n_max != pg.n_max ||
            lg.n_max_ngram != pg.n_max_ngram || lg.n_max_model != pg.n_max_model) {
            add_diff("spec_concurrency_gate",
                     to_str_classic(lg.gated) + "/" + to_str_classic(lg.skipped) + "/" + to_str_classic(lg.n_max),
                     to_str_classic(pg.gated) + "/" + to_str_classic(pg.skipped) + "/" + to_str_classic(pg.n_max),
                     ShadowDiffCategory::Unwhitelisted);
        }
    }

    // 3g. Cold-CPU, elastic KV, INDEPENDENT per-layer tier/dtype parity, and spec fallback chain ordering
    if (rep.legacy_cold_cpu_active != rep.pass_joint_plan.cold_cpu_active) {
        add_diff("cold_cpu_active",
                 rep.legacy_cold_cpu_active ? "true" : "false",
                 rep.pass_joint_plan.cold_cpu_active ? "true" : "false",
                 ShadowDiffCategory::Unwhitelisted);
    }
    if (rep.legacy_elastic_kv_eligible != rep.pass_joint_plan.elastic_kv_eligible) {
        add_diff("elastic_kv_eligible",
                 rep.legacy_elastic_kv_eligible ? "true" : "false",
                 rep.pass_joint_plan.elastic_kv_eligible ? "true" : "false",
                 ShadowDiffCategory::Unwhitelisted);
    }

    // Independent per-layer comparison: legacy vs pass_joint_plan AND legacy vs pass_candidate!
    if (rep.legacy_per_layer_kv_tier != rep.pass_joint_plan.per_layer_kv_tier) {
        add_diff("joint.per_layer_kv_tier",
                 to_str_classic(rep.legacy_per_layer_kv_tier.size()),
                 to_str_classic(rep.pass_joint_plan.per_layer_kv_tier.size()),
                 ShadowDiffCategory::Unwhitelisted);
    }
    if (rep.legacy_per_layer_kv_tier != rep.pass_candidate.per_layer_kv_tier) {
        add_diff("candidate.per_layer_kv_tier",
                 to_str_classic(rep.legacy_per_layer_kv_tier.size()),
                 to_str_classic(rep.pass_candidate.per_layer_kv_tier.size()),
                 ShadowDiffCategory::Unwhitelisted);
    }
    if (rep.legacy_per_layer_cold_dtype != rep.pass_joint_plan.per_layer_cold_dtype) {
        add_diff("joint.per_layer_cold_dtype",
                 to_str_classic(rep.legacy_per_layer_cold_dtype.size()),
                 to_str_classic(rep.pass_joint_plan.per_layer_cold_dtype.size()),
                 ShadowDiffCategory::Unwhitelisted);
    }
    if (rep.legacy_per_layer_cold_dtype != rep.pass_candidate.per_layer_cold_dtype) {
        add_diff("candidate.per_layer_cold_dtype",
                 to_str_classic(rep.legacy_per_layer_cold_dtype.size()),
                 to_str_classic(rep.pass_candidate.per_layer_cold_dtype.size()),
                 ShadowDiffCategory::Unwhitelisted);
    }
    auto join_str = [](const std::vector<std::string> & v) {
        std::string s;
        for (std::size_t i = 0u; i < v.size(); ++i) {
            if (i > 0u) s += " -> ";
            s += v[i];
        }
        return s;
    };
    if (rep.legacy_spec_order != rep.pass_candidate.spec_fallback_chain_ids) {
        add_diff("candidate.spec_fallback_order",
                 join_str(rep.legacy_spec_order),
                 join_str(rep.pass_candidate.spec_fallback_chain_ids),
                 ShadowDiffCategory::Unwhitelisted);
    }
    std::vector<std::string> joint_spec_order;
    joint_spec_order.reserve(rep.pass_joint_plan.spec_fallback_chain.size());
    for (const auto & st : rep.pass_joint_plan.spec_fallback_chain) {
        if (st.eligible) {
            joint_spec_order.push_back(st.step_code + ":" + (st.spec_kind.empty() ? std::string("none") : st.spec_kind));
        }
    }
    if (rep.legacy_spec_order != joint_spec_order) {
        add_diff("joint.spec_fallback_order",
                 join_str(rep.legacy_spec_order),
                 join_str(joint_spec_order),
                 ShadowDiffCategory::Unwhitelisted);
    }
}

ShadowComparisonReport run_same_sample_shadow_comparison(
    const ShadowComparisonSample & sample) {
    ShadowComparisonReport rep{};
    rep.sample_id = sample.sample_id;

    // ------------------------------------------------------------------------
    // 1. Legacy path on the SINGLE frozen sample (consumes EXACT sample.env_vars!)
    // ------------------------------------------------------------------------
    rep.legacy_resolved = sample.pre_resolved_legacy.has_value()
        ? *sample.pre_resolved_legacy
        : resolve_runtime_config(sample.legacy_layers, sample.legacy_auto_ctx,
                                 /*resolve_io_backend=*/false, &sample.env_vars);

    EnvClassificationInput legacy_ein = sample.legacy_env_input;
    if (legacy_ein.total_free_vram_bytes == 0ULL && legacy_ein.model_expert_bytes == 0ULL &&
        legacy_ein.host_mem_available_bytes == 0ULL && !sample.facts.topology.devices.empty()) {
        legacy_ein = build_env_classification_input(sample.facts, RequestedConfig{});
    }
    rep.legacy_env = classify_runtime_env(legacy_ein);

    // Legacy KV auto plan (reusing exact frozen sample inputs).
    KvAutoPlanInput kv_in{};
    if (sample.kv_auto_input.has_value()) {
        kv_in = *sample.kv_auto_input;
    } else {
        JointCapacityInput tmp_ji{};
        tmp_ji.facts = sample.facts;
        tmp_ji.resolved_rt_hint = rep.legacy_resolved;
        tmp_ji.is_paged_moe = sample.is_paged_moe;
        tmp_ji.is_all_resident = sample.is_all_resident;
        tmp_ji.is_row_split = sample.is_row_split;
        tmp_ji.allow_hetero_per_gpu_cold = sample.allow_hetero_per_gpu_cold;
        kv_in = build_joint_kv_auto_input(tmp_ji, rep.legacy_env.env_class, &rep.legacy_resolved);
    }
    rep.legacy_kv_auto = VramPlacementPlanner::plan_kv_auto(kv_in);

    // Legacy Multi-GPU Pre-KV B1 plan.
    if (!sample.pre_kv_devices.empty()) {
        const std::uint64_t host_usable = (kv_in.host_avail_bytes > 0ULL)
            ? kv_in.host_avail_bytes
            : compute_host_usable_bytes(sample.facts.host);
        rep.legacy_pre_kv = VramPlacementPlanner::plan_pre_kv_multi_gpu(
            sample.pre_kv_devices, host_usable, kv_in.is_row_split);
    }

    // Legacy Post-KV settlement.
    rep.legacy_post_kv.reserve(sample.post_kv_devices.size());
    for (const auto & sp2 : sample.post_kv_devices) {
        rep.legacy_post_kv.push_back(VramPlacementPlanner::settle_post_kv(sp2));
    }

    // Legacy Host Budget 4-tier waterfall.
    HostBudgetPlanInput host_in{};
    if (sample.host_budget_input.has_value()) {
        host_in = *sample.host_budget_input;
    } else {
        JointCapacityInput tmp_ji{};
        tmp_ji.facts = sample.facts;
        tmp_ji.resolved_rt_hint = rep.legacy_resolved;
        tmp_ji.is_paged_moe = sample.is_paged_moe;
        host_in = build_joint_host_budget_input(tmp_ji, rep.legacy_env, rep.legacy_kv_auto, &rep.legacy_resolved);
    }
    rep.legacy_host_budget = plan_host_budgets(host_in);

    // Record exact legacy infeasibility stage & reason.
    const bool legacy_b1_selected =
        (rep.legacy_kv_auto.effective_mode == KvOffloadMode::b1_hybrid) ||
        (rep.legacy_kv_auto.tier == KvAutoTier::b1_hybrid);
    if (!rep.legacy_kv_auto.feasible) {
        rep.legacy_infeasible_stage = "kv_auto";
        rep.legacy_infeasible_reason = !rep.legacy_kv_auto.error.empty()
            ? rep.legacy_kv_auto.error : rep.legacy_kv_auto.reason;
    } else if (legacy_b1_selected && !sample.pre_kv_devices.empty() && !rep.legacy_pre_kv.feasible) {
        rep.legacy_infeasible_stage = "pre_kv_b1";
        rep.legacy_infeasible_reason = !rep.legacy_pre_kv.error.empty()
            ? rep.legacy_pre_kv.error : rep.legacy_pre_kv.reason;
    } else if (!rep.legacy_host_budget.feasible) {
        rep.legacy_infeasible_stage = "host_budget";
        rep.legacy_infeasible_reason = !rep.legacy_host_budget.error.empty()
            ? rep.legacy_host_budget.error : rep.legacy_host_budget.reason;
    }

    // Legacy independent per-layer KV tier & cold dtype assignment!
    compute_per_layer_kv_assignment(
        sample.facts, rep.legacy_kv_auto, rep.legacy_pre_kv,
        rep.legacy_per_layer_kv_tier, rep.legacy_per_layer_cold_dtype);

    // Legacy Adreno ubatch cap (matches llama_hetero.cpp: default 8, explicit 0 disables, 1..512 caps).
    if (guard_hw_compat_adreno_active(sample.facts)) {
        const std::uint32_t cur_ub = (sample.n_ubatch > 0)
            ? static_cast<std::uint32_t>(sample.n_ubatch)
            : sample.facts.workload.n_ubatch;
        if (rep.legacy_resolved.scattered.adreno_max_ubatch.is_explicit_value()) {
            const std::uint32_t val = rep.legacy_resolved.scattered.adreno_max_ubatch.value;
            rep.legacy_effective_max_ubatch = (val == 0u)
                ? 0u
                : ((cur_ub > 0u) ? std::min<std::uint32_t>(cur_ub, std::min<std::uint32_t>(val, 512u))
                                 : std::min<std::uint32_t>(val, 512u));
        } else {
            rep.legacy_effective_max_ubatch = (cur_ub > 0u) ? std::min<std::uint32_t>(cur_ub, 8u) : 8u;
        }
    }
    {
        SlotMicrobatchConfig lscfg{};
        lscfg.mode = parse_slot_microbatch_mode(
            rep.legacy_resolved.slot_sched_expert_aware.c_str(), SlotMicrobatchMode::off);
        SlotMicrobatchScheduler lsched(lscfg);
        rep.legacy_slot_sched_enabled =
            !sample.facts.workload.has_multimodal &&
            lsched.is_enabled(sample.is_paged_moe, std::max<std::size_t>(1u, sample.n_slots));
    }
    {
        std::int32_t eff_ub = sample.n_ubatch;
        if (rep.legacy_effective_max_ubatch > 0u &&
            eff_ub > static_cast<std::int32_t>(rep.legacy_effective_max_ubatch)) {
            eff_ub = static_cast<std::int32_t>(rep.legacy_effective_max_ubatch);
        }
        rep.legacy_mixed_prefill_limit = compute_mixed_batch_prefill_limit(
            rep.legacy_resolved.mixed_batch_prefill_cap.c_str(),
            sample.n_batch, eff_ub, sample.current_batch_size, sample.has_active_decode);
    }

    // Legacy INDEPENDENT speculative fallback order & concurrency gate!
    {
        std::string legacy_chosen;
        DraftSourceKind legacy_src = DraftSourceKind::None;
        build_legacy_spec_fallback_order(
            sample.facts, rep.legacy_resolved, rep.legacy_kv_auto,
            rep.legacy_spec_order, legacy_chosen, legacy_src);

        SpecConcurrencyGateInput lgin{};
        lgin.mode = parse_spec_concurrency_gate_mode(
            rep.legacy_resolved.spec_concurrency_gate.c_str(), SpecConcurrencyGateMode::auto_select);
        lgin.active_gen_slots = std::max<std::uint32_t>(1u, sample.active_gen_slots);
        lgin.n_expert = sample.facts.model.n_expert;
        lgin.n_expert_used = sample.facts.model.n_expert_used;
        lgin.has_ngram = !legacy_chosen.empty();
        lgin.has_model_draft = !legacy_chosen.empty() && (legacy_src != DraftSourceKind::ZeroCostNgram);
        lgin.user_n_max = 8;
        lgin.user_n_max_model = 3;
        rep.legacy_spec_gate = evaluate_spec_concurrency_gate(lgin);
    }

    // Legacy Cold-CPU & elastic KV eligibility (direct legacy rules on the same frozen sample).
    {
        const bool is_uma_or_cpu =
            (sample.facts.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
             sample.facts.topology.physical_topology == PhysicalTopology::WeakIgpu ||
             sample.facts.topology.physical_topology == PhysicalTopology::CpuOnly ||
             rep.legacy_env.env_class == EnvClass::type_b ||
             rep.legacy_env.env_class == EnvClass::cpu_fallback);
        const std::size_t eff_slots =
            std::max<std::size_t>(std::max<std::size_t>(1u, sample.n_slots), sample.facts.workload.n_parallel);
        const ColdCpuDecision lcdec = evaluate_cold_cpu_per_device(
            rep.legacy_resolved.hetero_cold_cpu,
            rep.legacy_env.env_class,
            rep.legacy_env.host_hs_usable,
            cold_cpu_traits_compatible(sample.facts.model),
            cold_cpu_expert_types_supported(sample.facts.model.expert_quant_mask),
            eff_slots,
            rep.legacy_env.vram_coverage_ratio,
            is_uma_or_cpu,
            sample.is_paged_moe,
            sample.per_device_residency);
        rep.legacy_cold_cpu_active = lcdec.any_active;

        const bool l_streaming =
            (rep.legacy_kv_auto.route == KvAutoRoute::streaming_kv) || rep.legacy_resolved.kv_streaming;
        const bool l_b2 = (rep.legacy_kv_auto.effective_mode == KvOffloadMode::b2_paged);
        const std::uint32_t l_n_stream = sample.facts.workload.kv_unified_requested
            ? 1u
            : static_cast<std::uint32_t>(std::max<std::size_t>(1u, eff_slots));
        const bool l_v_trans = sample.facts.model.kv_v_transposed || !kv_in.flash_attn_enabled;
        const std::uint32_t l_n_ctx = (sample.facts.workload.n_ctx_total > 0u)
            ? sample.facts.workload.n_ctx_total : kv_in.n_ctx;
        rep.legacy_elastic_kv_eligible =
            (rep.legacy_resolved.kv_elastic_borrow != ElasticKvBorrowMode::off) &&
            sample.is_paged_moe && !sample.is_all_resident &&
            !l_b2 && !l_streaming &&
            (l_n_stream == 1u) && !l_v_trans &&
            (sample.facts.model.n_layer_kv_swa == 0u) &&
            (l_n_ctx > 512u) &&
            (rep.legacy_resolved.kv_elastic_borrow != ElasticKvBorrowMode::auto_select || l_n_ctx >= 4096u);
    }

    // ------------------------------------------------------------------------
    // 2. New Pass pipeline on the EXACT SAME frozen sample (ZERO legacy_resolved leakage!)
    // ------------------------------------------------------------------------
    RequestedConfig req{};
    bool bridge_failed = false;
    std::vector<ParseDiagnostic> pdiags;
    if (sample.explicit_request.has_value()) {
        req = *sample.explicit_request;
    } else {
        const bool ok = build_requested_config_from_legacy_layers(
            sample.legacy_layers, sample.env_vars, req, pdiags,
            /*legacy_entrypoint_compat=*/!sample.is_toml_syntax);
        if (!ok) {
            bridge_failed = true;
        }
    }

    JointCapacityInput ji{};
    ji.facts = sample.facts;
    ji.request = req;
    ji.kv_auto_input = sample.kv_auto_input;
    ji.pre_kv_devices = sample.pre_kv_devices;
    ji.post_kv_devices = sample.post_kv_devices;
    ji.host_budget_input = sample.host_budget_input;
    ji.is_paged_moe = sample.is_paged_moe;
    ji.is_all_resident = sample.is_all_resident;
    ji.n_slots = sample.n_slots;
    ji.active_gen_slots = sample.active_gen_slots;
    ji.has_active_decode = sample.has_active_decode;
    ji.current_batch_size = sample.current_batch_size;
    ji.n_batch = sample.n_batch;
    ji.n_ubatch = sample.n_ubatch;
    ji.is_row_split = sample.is_row_split;
    ji.allow_hetero_per_gpu_cold = sample.allow_hetero_per_gpu_cold;
    ji.per_device_residency = sample.per_device_residency;

    rep.pass_joint_plan = solve_joint_capacity_plan(ji);
    rep.joint_plan_feasible = rep.pass_joint_plan.feasible;

    const KvAutoPlanInput pass_kv_in = sample.kv_auto_input.has_value()
        ? *sample.kv_auto_input
        : build_joint_kv_auto_input(ji, rep.pass_joint_plan.env_classification.env_class, nullptr);
    const HostBudgetPlanInput pass_host_in = sample.host_budget_input.has_value()
        ? *sample.host_budget_input
        : build_joint_host_budget_input(ji, rep.pass_joint_plan.env_classification,
                                        rep.pass_joint_plan.kv_auto_plan, nullptr);

    PoolReservationLedger shadow_ledger;
    PlanSession session(req, sample.facts, 1u, &shadow_ledger);
    session.set_joint_capacity_inputs(pass_kv_in, sample.pre_kv_devices, sample.post_kv_devices, pass_host_in);
    rep.pass_candidate_ok = session.next_candidate(rep.pass_candidate, rep.pass_diags);

    // ------------------------------------------------------------------------
    // 3. Exhaustive independent parity evaluation & whitelist attribution
    // ------------------------------------------------------------------------
    evaluate_shadow_comparison_diffs(sample, rep);
    if (bridge_failed) {
        for (const auto & d : pdiags) {
            if (!d.is_warning) {
                rep.diffs.push_back(ShadowDiffEntry{
                    "requested_config_bridge", "ok", format_parse_diagnostic(d),
                    ShadowDiffCategory::Unwhitelisted, "legacy bridge failed"});
                ++rep.total_diffs;
                ++rep.unwhitelisted_diffs;
            }
        }
    }

    return rep;
}

} // namespace ppr
