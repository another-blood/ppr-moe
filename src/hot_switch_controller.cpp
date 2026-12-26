#include "ppr/pass_planner.hpp"
#include "ppr/action_contracts.hpp"
#include "ppr/spec_adaptive_draft.hpp"

#include <algorithm>
#include <cstdio>
#include <new>
#include <sstream>
#include <utility>

namespace ppr {
namespace {

void push_hs_diag(std::vector<ConflictDiagnostic> & out,
                  const std::string & code,
                  const std::string & rule_id,
                  const std::string & lhs,
                  const std::string & rhs,
                  const std::string & reason,
                  const std::string & remediation) {
    ConflictDiagnostic d{};
    d.severity = ConflictDiagnostic::Severity::HardConflict;
    d.code = code;
    d.rule_id = rule_id;
    d.lhs = lhs;
    d.rhs = rhs;
    d.reason = reason;
    d.remediation = remediation;
    out.push_back(std::move(d));
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

void append_json_string(std::ostringstream & oss, std::string_view s) {
    oss << '"' << json_escape(s) << '"';
}

void append_pass_list_json(std::ostringstream & oss, const std::vector<PassId> & passes) {
    oss << '[';
    for (std::size_t i = 0; i < passes.size(); ++i) {
        if (i > 0u) oss << ',';
        const auto * desc = find_pass_descriptor(passes[i]);
        append_json_string(oss, desc ? desc->canonical_name : std::string_view("unknown"));
    }
    oss << ']';
}

void append_string_list_json(std::ostringstream & oss, const std::vector<std::string> & items) {
    oss << '[';
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0u) oss << ',';
        append_json_string(oss, items[i]);
    }
    oss << ']';
}

void append_diagnostics_json(std::ostringstream & oss, const std::vector<ConflictDiagnostic> & diags) {
    oss << '[';
    for (std::size_t i = 0; i < diags.size(); ++i) {
        if (i > 0u) oss << ',';
        const auto & d = diags[i];
        oss << '{'
            << "\"severity\":";
        append_json_string(oss, d.severity == ConflictDiagnostic::Severity::HardConflict ? "error" : "warn");
        oss << ",\"code\":";
        append_json_string(oss, d.code);
        oss << ",\"rule_id\":";
        append_json_string(oss, d.rule_id);
        oss << ",\"lhs\":";
        append_json_string(oss, d.lhs);
        oss << ",\"rhs\":";
        append_json_string(oss, d.rhs);
        oss << ",\"reason\":";
        append_json_string(oss, d.reason);
        oss << ",\"remediation\":";
        append_json_string(oss, d.remediation);
        oss << '}';
    }
    oss << ']';
}

void append_effective_summary_json(std::ostringstream & oss, const HotPathPlanSnapshot & snap) {
    oss << '{'
        << "\"pass.spec.runtime_control.concurrency_gate\":";
    append_json_string(oss, hot_switch_tri_mode_name(snap.spec_concurrency_gate_mode));
    oss << ",\"pass.spec.runtime_control.concurrency_gate_enabled\":"
        << (snap.spec_concurrency_gate_enabled ? "true" : "false")
        << ",\"pass.sched.slot_batching.mixed_prefill_cap\":";
    if (snap.mixed_prefill_cap_mode == MixedPrefillCapMode::Explicit && snap.mixed_prefill_cap_tokens > 0u) {
        oss << snap.mixed_prefill_cap_tokens;
    } else if (snap.mixed_prefill_cap_mode == MixedPrefillCapMode::Auto) {
        append_json_string(oss, "auto");
    } else {
        append_json_string(oss, "off");
    }
    oss << ",\"pass.sched.slot_batching.mixed_prefill_cap_tokens\":"
        << snap.mixed_prefill_cap_tokens
        << '}';
}

void mask_to_pass_vector_inplace(std::uint64_t mask, std::vector<PassId> & out) noexcept {
    out.clear();
    const std::size_t count = static_cast<std::size_t>(PassId::Count);
    for (std::size_t i = 0u; i < count; ++i) {
        if ((mask & (std::uint64_t{1u} << i)) != 0u) {
            out.push_back(static_cast<PassId>(i));
        }
    }
}

std::vector<PassId> mask_to_pass_vector(std::uint64_t mask) {
    std::vector<PassId> out;
    out.reserve(static_cast<std::size_t>(PassId::Count));
    mask_to_pass_vector_inplace(mask, out);
    return out;
}

std::int8_t compute_spec_gate_direction(const HotPathPlanSnapshot & prev,
                                        const HotPathPlanSnapshot & next) noexcept {
    const int p = static_cast<int>(prev.spec_concurrency_gate_mode);
    const int n = static_cast<int>(next.spec_concurrency_gate_mode);
    if (n > p) return 1;
    if (n < p) return -1;
    if (next.spec_concurrency_gate_enabled != prev.spec_concurrency_gate_enabled) {
        return next.spec_concurrency_gate_enabled ? 1 : -1;
    }
    return 0;
}

std::int8_t compute_mixed_cap_direction(const HotPathPlanSnapshot & prev,
                                        const HotPathPlanSnapshot & next) noexcept {
    if (next.mixed_prefill_cap_tokens > prev.mixed_prefill_cap_tokens) return 1;
    if (next.mixed_prefill_cap_tokens < prev.mixed_prefill_cap_tokens) return -1;
    const int p = static_cast<int>(prev.mixed_prefill_cap_mode);
    const int n = static_cast<int>(next.mixed_prefill_cap_mode);
    if (n > p) return 1;
    if (n < p) return -1;
    return 0;
}

} // namespace

const char * hot_switch_status_name(HotSwitchStatus status) noexcept {
    switch (status) {
        case HotSwitchStatus::Committed:                  return "committed";
        case HotSwitchStatus::AcceptedAsyncPending:       return "accepted_async_pending";
        case HotSwitchStatus::RejectedReloadRequired:     return "rejected_reload_required";
        case HotSwitchStatus::RejectedMixedSafepoint:     return "rejected_mixed_safepoint";
        case HotSwitchStatus::RejectedStaleVersion:       return "rejected_stale_version";
        case HotSwitchStatus::RejectedWriteInProgress:    return "rejected_write_in_progress";
        case HotSwitchStatus::RejectedConflict:           return "rejected_conflict";
        case HotSwitchStatus::RejectedLockedByOperator:   return "rejected_locked_by_operator";
        case HotSwitchStatus::RejectedCooldown:           return "rejected_cooldown";
        case HotSwitchStatus::RejectedSyntaxError:        return "rejected_syntax_error";
        case HotSwitchStatus::AbortedInstanceUnavailable: return "aborted_instance_unavailable";
    }
    return "aborted_instance_unavailable";
}

const char * hot_switch_tri_mode_name(HotSwitchTriMode mode) noexcept {
    switch (mode) {
        case HotSwitchTriMode::Off:  return "off";
        case HotSwitchTriMode::Auto: return "auto";
        case HotSwitchTriMode::On:   return "on";
    }
    return "auto";
}

const char * mixed_prefill_cap_mode_name(MixedPrefillCapMode mode) noexcept {
    switch (mode) {
        case MixedPrefillCapMode::Off:      return "off";
        case MixedPrefillCapMode::Auto:     return "auto";
        case MixedPrefillCapMode::Explicit: return "explicit";
    }
    return "auto";
}

std::string format_mixed_prefill_cap_effective(const HotPathPlanSnapshot & snap) {
    switch (snap.mixed_prefill_cap_mode) {
        case MixedPrefillCapMode::Off:
            return "off";
        case MixedPrefillCapMode::Auto:
            return "auto";
        case MixedPrefillCapMode::Explicit:
            return (snap.mixed_prefill_cap_tokens == 0u)
                ? std::string("off")
                : std::to_string(snap.mixed_prefill_cap_tokens);
    }
    return "auto";
}

std::int32_t compute_mixed_batch_prefill_limit_from_snapshot(
    const HotPathPlanSnapshot & snap,
    std::int32_t n_batch,
    std::int32_t n_ubatch,
    std::uint32_t effective_max_ubatch,
    std::int32_t current_batch_size,
    bool has_active_decode) noexcept {
    if (n_batch <= 0 || !has_active_decode || current_batch_size <= 0) {
        return n_batch;
    }

    std::int32_t eff_ubatch = n_ubatch;
    if (effective_max_ubatch > 0u) {
        const std::int32_t clamp_ub = static_cast<std::int32_t>(effective_max_ubatch);
        if (eff_ubatch <= 0 || eff_ubatch > clamp_ub) {
            eff_ubatch = clamp_ub;
        }
    }

    switch (snap.mixed_prefill_cap_mode) {
        case MixedPrefillCapMode::Off:
            return n_batch;
        case MixedPrefillCapMode::Auto: {
            std::int32_t auto_ub = eff_ubatch;
            if (snap.mixed_prefill_cap_tokens > 0u) {
                const std::int32_t snap_cap = static_cast<std::int32_t>(snap.mixed_prefill_cap_tokens);
                if (auto_ub <= 0 || snap_cap < auto_ub) {
                    auto_ub = snap_cap;
                }
            }
            return compute_mixed_batch_prefill_limit(
                "auto", n_batch, auto_ub, current_batch_size, has_active_decode);
        }
        case MixedPrefillCapMode::Explicit: {
            if (snap.mixed_prefill_cap_tokens == 0u) {
                return n_batch;
            }
            std::uint32_t eff_cap = snap.mixed_prefill_cap_tokens;
            if (effective_max_ubatch > 0u && eff_cap > effective_max_ubatch) {
                eff_cap = effective_max_ubatch;
            }
            const long long limit = static_cast<long long>(current_batch_size) + static_cast<long long>(eff_cap);
            if (limit >= static_cast<long long>(n_batch)) {
                return n_batch;
            }
            return static_cast<std::int32_t>(limit);
        }
    }
    return n_batch;
}

std::int32_t compute_mixed_batch_prefill_limit_from_snapshot_tighten_only(
    const HotPathPlanSnapshot & snap,
    std::int32_t n_batch,
    std::int32_t n_ubatch,
    std::uint32_t effective_max_ubatch,
    std::int32_t current_batch_size,
    bool has_active_decode) noexcept {
    if (n_batch <= 0 || !has_active_decode || current_batch_size <= 0) {
        return n_batch;
    }
    if (!snap.mixed_prefill_cap_tighten_only ||
        snap.mixed_prefill_cap_mode != MixedPrefillCapMode::Explicit ||
        snap.mixed_prefill_cap_tokens == 0u) {
        return compute_mixed_batch_prefill_limit_from_snapshot(
            snap, n_batch, n_ubatch, effective_max_ubatch, current_batch_size, has_active_decode);
    }
    HotPathPlanSnapshot auto_snap = snap;
    auto_snap.mixed_prefill_cap_mode = MixedPrefillCapMode::Auto;
    auto_snap.mixed_prefill_cap_tokens = 0u;
    const std::int32_t auto_lim = compute_mixed_batch_prefill_limit_from_snapshot(
        auto_snap, n_batch, n_ubatch, effective_max_ubatch, current_batch_size, has_active_decode);
    const std::int32_t explicit_lim = compute_mixed_batch_prefill_limit_from_snapshot(
        snap, n_batch, n_ubatch, effective_max_ubatch, current_batch_size, has_active_decode);
    return std::min(auto_lim, explicit_lim);
}

SlotSpecGateStepResult evaluate_slot_spec_gate_for_step(
    const HotPathPlanSnapshot & snap,
    bool has_inflight_draft,
    std::uint32_t active_gen_slots,
    std::uint32_t n_expert,
    std::uint32_t n_expert_used,
    bool has_ngram,
    bool has_model_draft,
    int user_n_max,
    std::int32_t user_n_max_ngram,
    std::int32_t user_n_max_model) noexcept {
    SlotSpecGateStepResult out{};
    out.n_draft_max = user_n_max;
    out.n_max_ngram = user_n_max_ngram;
    out.n_max_model = user_n_max_model;

    SpecConcurrencyGateMode mode = SpecConcurrencyGateMode::auto_select;
    switch (snap.spec_concurrency_gate_mode) {
        case HotSwitchTriMode::Off:  mode = SpecConcurrencyGateMode::off;         break;
        case HotSwitchTriMode::Auto: mode = SpecConcurrencyGateMode::auto_select; break;
        case HotSwitchTriMode::On:   mode = SpecConcurrencyGateMode::on;          break;
    }

    // Protect any in-flight partial speculative draft so flipping the gate never corrupts checkpoints.
    if (has_inflight_draft) {
        if (mode != SpecConcurrencyGateMode::off && active_gen_slots >= 2u && user_n_max > 0) {
            out.replay_protected = true;
        }
        return out;
    }

    if (user_n_max <= 0 || active_gen_slots < 2u) {
        return out;
    }

    SpecConcurrencyGateInput gin{};
    gin.mode             = mode;
    gin.active_gen_slots = active_gen_slots;
    gin.n_expert         = n_expert;
    gin.n_expert_used    = n_expert_used;
    gin.has_model_draft  = has_model_draft;
    gin.has_ngram        = has_ngram;
    gin.user_n_max       = user_n_max;
    gin.user_n_max_ngram = user_n_max_ngram;
    gin.user_n_max_model = user_n_max_model;
    const auto gdec = evaluate_spec_concurrency_gate(gin);
    if (gdec.gated) {
        out.gated = true;
        out.skipped = gdec.skipped;
        out.n_draft_max = gdec.n_max;
        if (has_ngram && has_model_draft) {
            out.n_max_ngram = gdec.n_max_ngram;
            out.n_max_model = gdec.n_max_model;
        }
    }
    return out;
}

std::string serialize_plan_view_json(const HotSwitchPlanView & view,
                                     const HotSwitchRuntimeCounters * counters,
                                     const RuntimeRuleAuditSummary * rule_audit) {
    std::ostringstream oss;
    oss << '{'
        << "\"model_load_epoch\":" << view.model_load_epoch
        << ",\"policy_version\":" << view.policy_version
        << ",\"precision_tier\":";
    append_json_string(oss, precision_tier_name(view.precision_tier));
    oss << ",\"strict_exact\":" << (view.strict_exact ? "true" : "false")
        << ",\"derived_env_class\":";
    append_json_string(oss, policy_env_class_name(view.derived_env_class));
    oss << ",\"paged_layers\":" << view.paged_layers
        << ",\"effective_max_ubatch\":" << view.effective_max_ubatch
        << ",\"chosen_spec_kind\":";
    append_json_string(oss, view.chosen_spec_kind);
    oss << ",\"has_pending_write\":" << (view.has_pending_write ? "true" : "false")
        << ",\"instance_available\":" << (view.instance_available ? "true" : "false")
        << ",\"effective_summary\":";
    append_effective_summary_json(oss, view.effective_snapshot);
    oss << ",\"operator_locks\":";
    append_pass_list_json(oss, view.operator_locks);
    oss << ",\"writable_whitelist_fields\":";
    append_string_list_json(oss, view.writable_whitelist_fields);
    oss << ",\"runtime_counters\":{";
    const std::uint64_t tgt_same = counters ? counters->target_graph_realloc_same : 0u;
    const std::uint64_t tgt_diff = counters ? counters->target_graph_realloc_diff : 0u;
    const std::uint64_t tgt_bchg = counters ? counters->target_backend_ids_changed : 0u;
    const std::uint64_t tgt_resv = counters ? counters->target_graph_reserve_calls : 0u;
    const std::uint64_t tgt_aloc = counters ? counters->target_graph_alloc_calls : 0u;
    const std::uint64_t dft_same = counters ? counters->draft_graph_realloc_same : 0u;
    const std::uint64_t dft_diff = counters ? counters->draft_graph_realloc_diff : 0u;
    const std::uint64_t dft_bchg = counters ? counters->draft_backend_ids_changed : 0u;
    const std::uint64_t dft_tot  = counters
        ? (counters->draft_graph_realloc_total != 0u
               ? counters->draft_graph_realloc_total
               : (dft_same + dft_diff + dft_bchg))
        : 0u;
    const std::uint64_t g_same = counters
        ? (counters->graph_reallocs_same != 0u ? counters->graph_reallocs_same : (tgt_same + dft_same))
        : 0u;
    const std::uint64_t g_diff = counters
        ? (counters->graph_reallocs_diff != 0u ? counters->graph_reallocs_diff : (tgt_diff + dft_diff))
        : 0u;
    const std::uint64_t g_bchg = counters
        ? (counters->backend_ids_changed != 0u ? counters->backend_ids_changed : (tgt_bchg + dft_bchg))
        : 0u;
    const std::uint64_t g_tot = counters
        ? (counters->graph_reallocs != 0u ? counters->graph_reallocs : (g_same + g_diff + g_bchg))
        : 0u;
    const std::uint32_t max_wait = counters ? counters->max_slot_wait_age : 0u;
    const std::uint64_t commits = counters && counters->hot_switch_commits > view.hot_switch_commits
        ? counters->hot_switch_commits
        : view.hot_switch_commits;
    const std::uint64_t replays = counters ? counters->inflight_replay_protected : 0u;
    const std::uint64_t steps = counters && counters->safe_epoch_steps > view.safe_epoch_steps
        ? counters->safe_epoch_steps
        : view.safe_epoch_steps;
    oss << "\"graph_reallocs\":" << g_tot
        << ",\"total_graph_reallocs\":" << g_tot
        << ",\"graph_reallocs_same\":" << g_same
        << ",\"graph_reallocs_diff\":" << g_diff
        << ",\"backend_ids_changed\":" << g_bchg
        << ",\"target_graph_realloc_same\":" << tgt_same
        << ",\"target_graph_realloc_diff\":" << tgt_diff
        << ",\"target_backend_ids_changed\":" << tgt_bchg
        << ",\"target_graph_reserve_calls\":" << tgt_resv
        << ",\"target_graph_alloc_calls\":" << tgt_aloc
        << ",\"draft_graph_realloc_same\":" << dft_same
        << ",\"draft_graph_realloc_diff\":" << dft_diff
        << ",\"draft_backend_ids_changed\":" << dft_bchg
        << ",\"draft_graph_realloc_total\":" << dft_tot
        << ",\"max_slot_wait_age\":" << max_wait
        << ",\"hot_switch_commits\":" << commits
        << ",\"inflight_replay_protected\":" << replays
        << ",\"safe_epoch_steps\":" << steps
        << ",\"active_same_batch_gen_slots\":" << (counters ? counters->active_same_batch_gen_slots : 0u)
        << ",\"catchup_all_gen_slots\":" << (counters ? counters->catchup_all_gen_slots : 0u)
        << "}"
        << ",\"rules_loaded_count\":" << (rule_audit ? rule_audit->rules_loaded_count : 0u)
        << ",\"runtime_rules_count\":" << (rule_audit ? rule_audit->runtime_rules_count : 0u)
        << ",\"runtime_rule_committed_policy_version\":" << (rule_audit ? rule_audit->committed_policy_version : view.policy_version)
        << ",\"runtime_rule_triggers\":" << (rule_audit ? rule_audit->runtime_rule_triggers : 0u)
        << ",\"runtime_rule_suppressed_by_lock\":" << (rule_audit ? rule_audit->runtime_rule_suppressed_by_lock : 0u)
        << ",\"runtime_rule_suppressed_by_cooldown\":" << (rule_audit ? rule_audit->runtime_rule_suppressed_by_cooldown : 0u)
        << ",\"active_pass_set_fingerprint\":";
    append_json_string(oss, view.active_pass_set_fingerprint);
    oss << ",\"rule_set_fingerprint\":";
    append_json_string(oss, view.rule_set_fingerprint);
    oss << ",\"ledger_strict_ok\":" << (view.ledger_strict_ok ? "true" : "false")
        << ",\"instance_ops_bindings\":{"
        << "\"declared\":{"
        << "\"moe_evict_policy\":";
    append_json_string(oss, view.declared_instance_dispatch.moe_evict_policy);
    oss << ",\"moe_transfer_mode\":";
    append_json_string(oss, view.declared_instance_dispatch.moe_transfer_mode);
    oss << ",\"kv_stream_move_mode\":";
    append_json_string(oss, view.declared_instance_dispatch.kv_stream_move_mode);
    oss << ",\"kv_warm_gather_mode\":";
    append_json_string(oss, view.declared_instance_dispatch.kv_warm_gather_mode);
    oss << ",\"kernel_tuning_flags\":" << view.declared_instance_dispatch.kernel_tuning_flags
        << ",\"kernel_tuning_flags_enforced\":"
        << (view.declared_instance_dispatch.kernel_tuning_flags_enforced ? "true" : "false")
        << "},\"bound\":{"
        << "\"populated\":" << (view.bound_instance_dispatch.populated ? "true" : "false")
        << ",\"frozen\":" << (view.bound_instance_dispatch.frozen ? "true" : "false")
        << ",\"context_instance_id\":" << view.bound_instance_dispatch.context_instance_id
        << ",\"moe_evict\":";
    append_json_string(oss, view.bound_instance_dispatch.moe_evict_bound);
    oss << ",\"per_device_evict\":[";
    for (std::size_t di = 0u; di < view.bound_instance_dispatch.per_device_evict_bound.size(); ++di) {
        if (di > 0u) oss << ',';
        oss << "{\"device_idx\":" << view.bound_instance_dispatch.per_device_evict_bound[di].first
            << ",\"strategy\":";
        append_json_string(oss, view.bound_instance_dispatch.per_device_evict_bound[di].second);
        oss << '}';
    }
    oss << "],\"moe_transfer\":";
    append_json_string(oss, view.bound_instance_dispatch.moe_transfer_bound);
    oss << ",\"kv_stream_move\":";
    append_json_string(oss, view.bound_instance_dispatch.kv_stream_move_bound);
    oss << ",\"kv_warm_gather\":";
    append_json_string(oss, view.bound_instance_dispatch.kv_warm_gather_bound);
    oss << ",\"kernel_tuning_flags\":" << view.bound_instance_dispatch.kernel_tuning_bound_flags
        << "}}";
    {
        const bool kt_matched = !view.declared_instance_dispatch.kernel_tuning_flags_enforced ||
            (view.bound_instance_dispatch.populated &&
             view.bound_instance_dispatch.kernel_tuning_bound_flags == view.declared_instance_dispatch.kernel_tuning_flags);
        oss << ",\"kernel_tuning_bindings\":{"
            << "\"declared_flags\":" << view.declared_instance_dispatch.kernel_tuning_flags
            << ",\"bound_flags\":" << view.bound_instance_dispatch.kernel_tuning_bound_flags
            << ",\"enforced\":" << (view.declared_instance_dispatch.kernel_tuning_flags_enforced ? "true" : "false")
            << ",\"matched\":" << (kt_matched ? "true" : "false")
            << ",\"hip_rdna3_mmvq_mode\":";
        append_json_string(oss, view.planned_hip_rdna3_mmvq_mode);
        oss << ",\"vk_inkling2_fusion\":";
        append_json_string(oss, view.planned_vk_inkling2_fusion);
        oss << ",\"vk_mmid_small_batch\":";
        append_json_string(oss, view.planned_vk_mmid_small_batch);
        oss << ",\"compiled_abi\":{"
            << "\"hip_rdna3_mmvq\":" << static_cast<unsigned>(view.compiled_hip_rdna3_mmvq_abi)
            << ",\"vulkan_inkling2_fusion\":" << static_cast<unsigned>(view.compiled_vk_inkling2_fusion_abi)
            << ",\"vulkan_mmid_small_batch\":" << static_cast<unsigned>(view.compiled_vk_mmid_small_batch_abi)
            << "}}";
        oss << ",\"aos_autopack_plan\":{"
            << "\"mode\":";
        append_json_string(oss, view.aos_autopack_plan.mode);
        oss << ",\"scope\":";
        append_json_string(oss, view.aos_autopack_plan.scope);
        oss << ",\"eligible\":" << (view.aos_autopack_plan.eligible ? "true" : "false")
            << ",\"action\":";
        append_json_string(oss, view.aos_autopack_plan.action);
        oss << ",\"target_path\":";
        append_json_string(oss, view.aos_autopack_plan.target_path);
        oss << ",\"estimated_bytes\":" << view.aos_autopack_plan.estimated_bytes
            << ",\"available_bytes\":" << view.aos_autopack_plan.available_bytes
            << ",\"space_checked\":" << (view.aos_autopack_plan.space_checked ? "true" : "false")
            << ",\"min_free_bytes\":" << view.aos_autopack_plan.min_free_bytes
            << ",\"reason\":";
        append_json_string(oss, view.aos_autopack_plan.reason);
        oss << "},\"aos_sidecar_receipt\":{"
            << "\"populated\":" << (view.bound_instance_dispatch.aos_receipt.populated ? "true" : "false")
            << ",\"status\":";
        append_json_string(oss, view.bound_instance_dispatch.aos_receipt.status);
        oss << ",\"path\":";
        append_json_string(oss, view.bound_instance_dispatch.aos_receipt.path);
        oss << ",\"pack_elapsed_ms\":" << view.bound_instance_dispatch.aos_receipt.pack_elapsed_ms
            << ",\"packed_experts\":" << view.bound_instance_dispatch.aos_receipt.packed_experts
            << ",\"direct_io_active\":" << (view.bound_instance_dispatch.aos_receipt.direct_io_active ? "true" : "false")
            << ",\"detail\":";
        append_json_string(oss, view.bound_instance_dispatch.aos_receipt.detail);
        oss << '}';
    }
    oss << ",\"runtime_rule_events\":[";
    if (rule_audit) {
        for (std::size_t i = 0u; i < rule_audit->recent_events.size(); ++i) {
            if (i > 0u) oss << ',';
            const auto & ev = rule_audit->recent_events[i];
            oss << "{\"step\":" << ev.step
                << ",\"rule_name\":";
            append_json_string(oss, ev.rule_name);
            oss << ",\"outcome\":";
            append_json_string(oss, ev.outcome);
            oss << ",\"new_policy_version\":" << ev.new_policy_version
                << ",\"detail\":";
            append_json_string(oss, ev.detail);
            oss << '}';
        }
    }
    oss << "]}";
    return oss.str();
}

std::string serialize_request_record_json(const HotSwitchRequestRecord & rec) {
    std::ostringstream oss;
    oss << '{'
        << "\"request_id\":";
    append_json_string(oss, rec.request_id);
    oss << ",\"status\":";
    append_json_string(oss, hot_switch_status_name(rec.status));
    oss << ",\"operation\":";
    append_json_string(oss, rec.operation);
    oss << ",\"model_load_epoch\":" << rec.model_load_epoch
        << ",\"expected_policy_version\":" << rec.expected_policy_version
        << ",\"new_policy_version\":" << rec.new_policy_version
        << ",\"safepoint\":";
    append_json_string(oss, rec.safepoint);
    oss << ",\"diagnostics\":";
    append_diagnostics_json(oss, rec.diagnostics);
    if (rec.has_committed_view) {
        oss << ",\"effective_summary\":";
        append_effective_summary_json(oss, rec.committed_snapshot);
        oss << ",\"operator_locks\":";
        append_pass_list_json(oss, rec.committed_operator_locks);
        if (rec.operation == "release_lock") {
            oss << ",\"released_passes\":";
            append_pass_list_json(oss, rec.released_passes);
        }
    }
    if (rec.rollback_report.has_value()) {
        const auto & rb = *rec.rollback_report;
        oss << ",\"rollback_report\":{"
            << "\"new_policy_version\":" << rb.new_policy_version
            << ",\"restored_fields\":";
        append_string_list_json(oss, rb.restored_fields);
        oss << ",\"skipped_unsafe_fields\":";
        append_string_list_json(oss, rb.skipped_unsafe_fields);
        oss << ",\"released_locks\":";
        append_pass_list_json(oss, rb.released_locks);
        oss << '}';
    }
    oss << '}';
    return oss.str();
}

// ============================================================================
// HotSwitchTerminalHistory (cross-sleep/reload bounded terminal request log)
// ============================================================================

void HotSwitchTerminalHistory::record(const HotSwitchRequestRecord & rec) {
    if (rec.request_id.empty() || rec.status == HotSwitchStatus::AcceptedAsyncPending) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    // Update existing entry in-place if already recorded.
    for (std::size_t i = 0u; i < count_; ++i) {
        const std::size_t idx = (head_ + kMaxTerminalHistory - 1u - i) % kMaxTerminalHistory;
        if (ring_[idx].request_id == rec.request_id) {
            ring_[idx] = rec;
            return;
        }
    }
    ring_[head_] = rec;
    head_ = (head_ + 1u) % kMaxTerminalHistory;
    if (count_ < kMaxTerminalHistory) {
        ++count_;
    }
}

void HotSwitchTerminalHistory::import_records(const std::vector<HotSwitchRequestRecord> & recs) {
    for (const auto & r : recs) {
        record(r);
    }
}

std::vector<HotSwitchRequestRecord> HotSwitchTerminalHistory::export_all() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<HotSwitchRequestRecord> out;
    out.reserve(count_);
    for (std::size_t i = 0u; i < count_; ++i) {
        const std::size_t idx = (head_ + kMaxTerminalHistory - count_ + i) % kMaxTerminalHistory;
        out.push_back(ring_[idx]);
    }
    return out;
}

std::optional<HotSwitchRequestRecord> HotSwitchTerminalHistory::find(std::string_view request_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (std::size_t i = 0u; i < count_; ++i) {
        const std::size_t idx = (head_ + kMaxTerminalHistory - 1u - i) % kMaxTerminalHistory;
        if (ring_[idx].request_id == request_id) {
            return ring_[idx];
        }
    }
    return std::nullopt;
}

std::size_t HotSwitchTerminalHistory::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return count_;
}

// ============================================================================
// HotSwitchController (versioned safe-epoch conditional write controller)
// ============================================================================

HotSwitchController::HotSwitchController(const ExecutionPlan & startup_plan)
    : startup_plan_(startup_plan),
      active_pass_set_fingerprint_(startup_plan.active_pass_set_fingerprint.empty()
          ? compute_active_pass_set_fingerprint(startup_plan.pass_audit)
          : startup_plan.active_pass_set_fingerprint),
      rule_set_fingerprint_(startup_plan.rule_set_fingerprint.empty()
          ? compute_rule_set_fingerprint(startup_plan.runtime_rules)
          : startup_plan.rule_set_fingerprint),
      current_snapshot_(startup_plan.startup_hot_snapshot),
      pending_snapshot_(startup_plan.startup_hot_snapshot) {
    // Eagerly initialize static contract lookup tables prior to live control operations.
    (void) find_field_contract("pass.spec.runtime_control.concurrency_gate");
    if (current_snapshot_.policy_version == 0u) {
        current_snapshot_.policy_version = startup_plan_.policy_version > 0u ? startup_plan_.policy_version : 1u;
        pending_snapshot_.policy_version = current_snapshot_.policy_version;
    }
}

bool HotSwitchController::is_startup_pass_active_locked(PassId pid) const noexcept {
    // Fail closed when pass_audit is empty (never assume all passes active on missing audit).
    if (startup_plan_.pass_audit.empty()) {
        return false;
    }
    for (const auto & rec : startup_plan_.pass_audit) {
        if (rec.pass == pid) {
            return rec.active;
        }
    }
    return false;
}

std::string HotSwitchController::allocate_request_id_locked() const {
    const std::uint64_t next_seq = next_request_seq_ + 1u;
    return "hs-" + std::to_string(startup_plan_.model_load_epoch) + "-" + std::to_string(next_seq);
}

void HotSwitchController::record_enqueued_request_locked(std::shared_ptr<HotSwitchRequestRecord> rec) noexcept {
    request_history_ring_[request_history_head_] = std::move(rec);
    request_history_head_ = (request_history_head_ + 1u) % kMaxRequestHistory;
    if (request_history_count_ < kMaxRequestHistory) {
        ++request_history_count_;
    }
}

std::shared_ptr<HotSwitchRequestRecord> HotSwitchController::find_request_record_locked(
    std::string_view request_id) const noexcept {
    for (std::size_t i = 0u; i < request_history_count_; ++i) {
        const std::size_t idx = (request_history_head_ + kMaxRequestHistory - 1u - i) % kMaxRequestHistory;
        const auto & ptr = request_history_ring_[idx];
        if (ptr && ptr->request_id == request_id) {
            return ptr;
        }
    }
    return nullptr;
}

void HotSwitchController::clear_pending_locked() const noexcept {
    has_pending_write_ = false;
    has_pending_atomic_.store(false, std::memory_order_release);
    pending_op_kind_ = PendingOpKind::None;
    pending_requires_multi_slot_ = false;
    pending_requires_spec_ctrl_ = false;
    pending_locks_to_add_mask_ = 0u;
    pending_locks_to_remove_mask_ = 0u;
    pending_touched_passes_mask_ = 0u;
    pending_directions_.fill(0);
    pending_rollback_has_enqueue_facts_ = false;
    pending_deadline_ = std::chrono::steady_clock::time_point{};
    pending_request_id_.clear();
    pending_request_rec_.reset();
}

void HotSwitchController::publish_terminal_record_unlocked(
    const std::shared_ptr<HotSwitchTerminalHistory> & sink,
    const HotSwitchRequestRecord & rec) const {
    if (sink) {
        sink->record(rec);
    }
}

bool HotSwitchController::enforce_pending_deadline_locked(
    std::chrono::steady_clock::time_point now,
    std::shared_ptr<HotSwitchTerminalHistory> & out_sink,
    std::optional<HotSwitchRequestRecord> & out_expired_rec) const {
    if (!has_pending_write_ || pending_deadline_ == std::chrono::steady_clock::time_point{}) {
        return false;
    }
    if (now < pending_deadline_) {
        return false;
    }
    const auto rec = pending_request_rec_;
    if (rec && rec->status == HotSwitchStatus::AcceptedAsyncPending) {
        try {
            push_hs_diag(rec->diagnostics, "instance_unavailable", "hot_switch_commit_timeout",
                         "request_id=" + rec->request_id, "deadline_expired",
                         "pending hot-switch request exceeded its safe-epoch commit deadline and was cancelled",
                         "retry once the server loop is actively reaching safe epochs");
        } catch (...) {
            // Preserve noexcept-safe cancellation even under memory pressure.
        }
        rec->status = HotSwitchStatus::AbortedInstanceUnavailable;
        rec->new_policy_version = current_snapshot_.policy_version;
        rec->rollback_report.reset();
        rec->released_passes.clear();
        rec->has_committed_view = false;
        if (terminal_history_) {
            out_sink = terminal_history_;
            try {
                out_expired_rec = *rec;
            } catch (...) {
                out_expired_rec.reset();
            }
        }
    }
    clear_pending_locked();
    last_commit_status_ = HotSwitchStatus::AbortedInstanceUnavailable;
    cv_.notify_all();
    return true;
}

void HotSwitchController::evaluate_rollback_locked(const ExecutionFacts & facts,
                                                   HotPathPlanSnapshot & out_snap,
                                                   RollbackReport & out_report,
                                                   std::uint64_t & out_locks_to_release_mask) const {
    out_snap = current_snapshot_;
    out_report = RollbackReport{};
    out_locks_to_release_mask = 0u;

    const HotPathPlanSnapshot & startup_snap = startup_plan_.startup_hot_snapshot;
    std::uint64_t skipped_mask = 0u;

    const bool spec_ctrl_safe = is_startup_pass_active_locked(PassId::SpecRuntimeControl);
    const bool spec_changed =
        (current_snapshot_.spec_concurrency_gate_enabled != startup_snap.spec_concurrency_gate_enabled) ||
        (current_snapshot_.spec_concurrency_gate_mode != startup_snap.spec_concurrency_gate_mode);
    if (spec_changed) {
        if (spec_ctrl_safe) {
            out_snap.spec_concurrency_gate_enabled = startup_snap.spec_concurrency_gate_enabled;
            out_snap.spec_concurrency_gate_mode = startup_snap.spec_concurrency_gate_mode;
            out_report.restored_fields.push_back("pass.spec.runtime_control.concurrency_gate");
        } else {
            out_report.skipped_unsafe_fields.push_back("pass.spec.runtime_control.concurrency_gate");
            skipped_mask |= pass_bit(PassId::SpecRuntimeControl);
        }
    }

    const bool multi_slot_safe =
        is_startup_pass_active_locked(PassId::SchedSlotBatching) &&
        facts.workload.n_parallel > 1u &&
        !facts.workload.has_multimodal &&
        (startup_plan_.effective_max_ubatch == 0u ||
         startup_snap.mixed_prefill_cap_tokens <= startup_plan_.effective_max_ubatch);
    const bool cap_changed =
        (current_snapshot_.mixed_prefill_cap_tokens != startup_snap.mixed_prefill_cap_tokens) ||
        (current_snapshot_.mixed_prefill_cap_mode != startup_snap.mixed_prefill_cap_mode);
    if (cap_changed) {
        const bool startup_is_disabled =
            (startup_snap.mixed_prefill_cap_tokens == 0u &&
             startup_snap.mixed_prefill_cap_mode == MixedPrefillCapMode::Off);
        if (multi_slot_safe || startup_is_disabled) {
            out_snap.mixed_prefill_cap_tokens = startup_snap.mixed_prefill_cap_tokens;
            out_snap.mixed_prefill_cap_mode = startup_snap.mixed_prefill_cap_mode;
            out_report.restored_fields.push_back("pass.sched.slot_batching.mixed_prefill_cap");
        } else {
            out_report.skipped_unsafe_fields.push_back("pass.sched.slot_batching.mixed_prefill_cap");
            skipped_mask |= pass_bit(PassId::SchedSlotBatching);
        }
    }

    // Release locks ONLY for passes whose fields were not skipped as unsafe.
    out_locks_to_release_mask = operator_locks_mask_ & ~skipped_mask;
    out_report.released_locks = mask_to_pass_vector(out_locks_to_release_mask);
}

HotSwitchStatus HotSwitchController::invoke_async_wake_or_abort(
    const std::shared_ptr<HotSwitchRequestRecord> & rec,
    std::function<bool()> wake_cb,
    std::uint64_t & out_new_version,
    std::vector<ConflictDiagnostic> & out_diags) {
    if (!wake_cb) {
        return HotSwitchStatus::AcceptedAsyncPending;
    }

    bool woken = false;
    bool threw = false;
    try {
        woken = wake_cb();
    } catch (...) {
        threw = true;
    }
    if (woken && !threw) {
        return HotSwitchStatus::AcceptedAsyncPending;
    }

    std::shared_ptr<HotSwitchTerminalHistory> sink;
    std::optional<HotSwitchRequestRecord> term_copy;
    HotSwitchStatus final_st = HotSwitchStatus::AcceptedAsyncPending;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (rec && rec->status != HotSwitchStatus::AcceptedAsyncPending) {
            if (rec->status == HotSwitchStatus::Committed) {
                // Re-entrant wake callback already committed this request cleanly.
                return HotSwitchStatus::AcceptedAsyncPending;
            }
            // Concurrent abort/rejection (e.g. sleep/unload) already finalized this request:
            // never falsely return AcceptedAsyncPending when wake also failed.
            out_new_version = current_snapshot_.policy_version;
            try {
                out_diags = rec->diagnostics;
            } catch (...) {
            }
            return rec->status;
        }
        if (has_pending_write_ && pending_request_rec_ == rec) {
            clear_pending_locked();
        }
        if (rec) {
            rec->status = HotSwitchStatus::AbortedInstanceUnavailable;
            rec->new_policy_version = current_snapshot_.policy_version;
            rec->rollback_report.reset();
            rec->released_passes.clear();
            rec->has_committed_view = false;
        }
        out_new_version = current_snapshot_.policy_version;
        last_commit_status_ = HotSwitchStatus::AbortedInstanceUnavailable;
        final_st = HotSwitchStatus::AbortedInstanceUnavailable;
        cv_.notify_all();
        if (rec) {
            try {
                push_hs_diag(rec->diagnostics,
                             "instance_unavailable",
                             threw ? "hot_switch_wake_exception" : "hot_switch_wake_failed",
                             "request_id=" + rec->request_id,
                             threw ? "wake_callback_threw" : "instance_sleeping_or_stopping",
                             threw
                                 ? "safe-epoch wake callback threw an exception; pending write was cancelled"
                                 : "failed to wake server loop (instance sleeping or stopping); pending write was cancelled",
                             "retry once the target model instance is awake and running");
            } catch (...) {
            }
            try {
                out_diags = rec->diagnostics;
            } catch (...) {
            }
            if (terminal_history_) {
                sink = terminal_history_;
                try {
                    term_copy = *rec;
                } catch (...) {
                    term_copy.reset();
                }
            }
        }
    }
    if (term_copy.has_value()) {
        try {
            publish_terminal_record_unlocked(sink, *term_copy);
        } catch (...) {
        }
    }
    return final_st;
}

HotSwitchStatus HotSwitchController::submit_patch(const HotSwitchRequest & req,
                                                  const ExecutionFacts & facts,
                                                  TriggerSource trigger,
                                                  std::uint64_t & out_new_version,
                                                  std::vector<ConflictDiagnostic> & out_diags) {
    std::string req_id;
    return submit_patch_async(req, facts, trigger, out_new_version, req_id, out_diags);
}

HotSwitchStatus HotSwitchController::submit_patch_enqueue(const HotSwitchRequest & req,
                                                          const ExecutionFacts & facts,
                                                          TriggerSource trigger,
                                                          std::chrono::milliseconds pending_timeout,
                                                          std::uint64_t & out_new_version,
                                                          std::string & out_request_id,
                                                          std::vector<ConflictDiagnostic> & out_diags,
                                                          std::shared_ptr<HotSwitchRequestRecord> & out_rec,
                                                          std::function<bool()> & out_wake_cb,
                                                          std::chrono::steady_clock::time_point & out_deadline) {
    std::shared_ptr<HotSwitchTerminalHistory> expired_sink;
    std::optional<HotSwitchRequestRecord> expired_rec;
    HotSwitchStatus ret_status = HotSwitchStatus::AcceptedAsyncPending;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        enforce_pending_deadline_locked(now, expired_sink, expired_rec);

        out_new_version = current_snapshot_.policy_version;
        out_request_id.clear();
        out_rec.reset();
        out_wake_cb = nullptr;
        out_deadline = std::chrono::steady_clock::time_point{};

        if (!instance_available_) {
            push_hs_diag(out_diags, "instance_unavailable", "hot_switch_instance_unavailable",
                         "instance_available=false", "hot_switch",
                         "target instance is unavailable (sleeping, unloading, or reloading)",
                         "retry after the target model instance is loaded and ready");
            ret_status = HotSwitchStatus::AbortedInstanceUnavailable;
            goto done_locked;
        }
        if (req.model_load_epoch != startup_plan_.model_load_epoch ||
            req.expected_policy_version != current_snapshot_.policy_version) {
            push_hs_diag(out_diags, "stale_policy_version", "hot_switch_stale_version",
                         "epoch=" + std::to_string(req.model_load_epoch) +
                             ", version=" + std::to_string(req.expected_policy_version),
                         "current_epoch=" + std::to_string(startup_plan_.model_load_epoch) +
                             ", current_version=" + std::to_string(current_snapshot_.policy_version),
                         "hot-switch request carries stale model_load_epoch or policy_version",
                         "re-read /ppr/v1/plan and retry with current epoch and policy_version");
            ret_status = HotSwitchStatus::RejectedStaleVersion;
            goto done_locked;
        }
        if (has_pending_write_) {
            push_hs_diag(out_diags, "write_in_progress", "hot_switch_write_in_progress",
                         "pending_request_id=" + pending_request_id_,
                         "policy_version=" + std::to_string(current_snapshot_.policy_version),
                         "another hot-switch write is already pending commit on this instance",
                         "wait for the in-flight write to commit, refresh /ppr/v1/plan, and retry");
            ret_status = HotSwitchStatus::RejectedWriteInProgress;
            goto done_locked;
        }

        {
            HotPathPlanSnapshot next_snap = current_snapshot_;
            bool touched_any = false;
            bool req_multi_slot = false;
            bool req_spec_ctrl = false;
            std::uint64_t touched_mask = 0u;
            std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> dirs{};

            std::vector<std::string> sorted_tables;
            sorted_tables.reserve(req.patch.tables.size());
            for (const auto & tkv : req.patch.tables) sorted_tables.push_back(tkv.first);
            std::sort(sorted_tables.begin(), sorted_tables.end());

            struct ResolvedPatchField {
                std::string table;
                std::string key;
                const PassParamSchema * schema = nullptr;
                const TomlEntry * entry = nullptr;
            };
            std::vector<ResolvedPatchField> fields;

            // Pass 1a: Validate ALL parameter keys exist in schema first (for non-[match]/[plan] tables)
            // so unknown/internal keys always fail with syntax error independent of table ordering.
            for (const auto & tname : sorted_tables) {
                if (tname == "match" || tname == "plan") {
                    continue;
                }
                const auto & tbl_map = req.patch.tables.at(tname);
                std::vector<std::string> sorted_keys;
                sorted_keys.reserve(tbl_map.size());
                for (const auto & kv : tbl_map) sorted_keys.push_back(kv.first);
                std::sort(sorted_keys.begin(), sorted_keys.end());

                for (const auto & k : sorted_keys) {
                    const auto & entry = tbl_map.at(k);
                    const PassParamSchema * schema = find_section_param_schema(tname, k);
                    if (!schema || schema->internal_only) {
                        push_hs_diag(out_diags, "unknown_key", "hot_switch_unknown_key",
                                     tname + "." + k, "hot_switch",
                                     "unknown or internal-only parameter in hot-switch patch",
                                     "remove unknown key and use only registered whitelisted parameters");
                        ret_status = HotSwitchStatus::RejectedSyntaxError;
                        goto done_locked;
                    }
                    fields.push_back(ResolvedPatchField{tname, k, schema, &entry});
                }
            }

            // Pass 1b: Reject [match]/[plan] and any G4-G6 fields across ALL tables before safepoint checks.
            for (const auto & tname : sorted_tables) {
                if (tname == "match" || tname == "plan") {
                    push_hs_diag(out_diags, "reload_required", "hot_switch_disallowed_section",
                                 "[" + tname + "]", "hot_switch",
                                 "section [" + tname + "] cannot be hot-switched",
                                 "reload context or model with updated configuration");
                    ret_status = HotSwitchStatus::RejectedReloadRequired;
                    goto done_locked;
                }
            }
            for (const auto & f : fields) {
                if (f.schema->max_mutability >= MutabilityGranularity::G4_ContextReload) {
                    push_hs_diag(out_diags, "reload_required", "hot_switch_requires_reload",
                                 f.table + "." + f.key, mutability_granularity_name(f.schema->max_mutability),
                                 "parameter requires context/model reload or rebuild",
                                 "reload instance with updated configuration");
                    ret_status = HotSwitchStatus::RejectedReloadRequired;
                    goto done_locked;
                }
            }

            if (fields.empty()) {
                push_hs_diag(out_diags, "invalid_request", "hot_switch_empty_patch",
                             "patch", "hot_switch",
                             "hot-switch patch must specify at least one parameter",
                             "include at least one whitelisted G0 parameter in the TOML patch");
                ret_status = HotSwitchStatus::RejectedSyntaxError;
                goto done_locked;
            }

            // Pass 1c & 1d: Unified action-contract safepoint & single-source whitelist validation
            // (strictly forbids max-G merging across incompatible safepoint domains).
            {
                std::vector<const FieldContractBinding *> field_bindings;
                field_bindings.reserve(fields.size());
                for (const auto & f : fields) {
                    const auto * fb = find_field_contract(f.table, f.key);
                    if (!fb) {
                        push_hs_diag(out_diags, "unknown_key", "hot_switch_unknown_key",
                                     f.table + "." + f.key, "hot_switch",
                                     "parameter has no registered action contract",
                                     "target only registered whitelisted parameters");
                        ret_status = HotSwitchStatus::RejectedSyntaxError;
                        goto done_locked;
                    }
                    field_bindings.push_back(fb);
                }
                const ActionSource act_src = (trigger == TriggerSource::OperatorOverride)
                    ? ActionSource::OperatorDirect
                    : ActionSource::RuntimeRule;
                const TransactionSafepointVerdict sp_verdict =
                    check_transaction_common_safepoint(field_bindings, act_src);
                if (sp_verdict.status == TransactionSafepointStatus::ReloadRequired) {
                    push_hs_diag(out_diags, "reload_required", "hot_switch_requires_reload",
                                 sp_verdict.lhs_detail, sp_verdict.rhs_detail,
                                 sp_verdict.reason,
                                 "reload instance with updated configuration");
                    ret_status = HotSwitchStatus::RejectedReloadRequired;
                    goto done_locked;
                }
                if (sp_verdict.status == TransactionSafepointStatus::MixedSafepoint) {
                    push_hs_diag(out_diags, "mixed_safepoint_patch", "hot_switch_mixed_safepoint",
                                 sp_verdict.lhs_detail, sp_verdict.rhs_detail,
                                 sp_verdict.reason,
                                 "split patch by concrete safepoint domain");
                    ret_status = HotSwitchStatus::RejectedMixedSafepoint;
                    goto done_locked;
                }
                if (sp_verdict.status == TransactionSafepointStatus::FieldNotWhitelisted ||
                    sp_verdict.status == TransactionSafepointStatus::SourceNotAuthorized) {
                    push_hs_diag(out_diags, "reload_required", "hot_switch_field_not_whitelisted",
                                 sp_verdict.lhs_detail, sp_verdict.rhs_detail,
                                 sp_verdict.reason,
                                 "reload context with updated configuration");
                    ret_status = HotSwitchStatus::RejectedReloadRequired;
                    goto done_locked;
                }
                if (sp_verdict.status == TransactionSafepointStatus::NonAtomicRollbackUnsupported) {
                    push_hs_diag(out_diags, "hard_conflict", "hot_switch_non_atomic_rollback",
                                 sp_verdict.lhs_detail, sp_verdict.rhs_detail,
                                 sp_verdict.reason,
                                 "split non-atomic actions into independent requests");
                    ret_status = HotSwitchStatus::RejectedConflict;
                    goto done_locked;
                }
            }

            // Pass 2: Validate 2-field G0 whitelist, instance pass activation, operator locks, and value bounds.
            for (const auto & f : fields) {
                const std::string qk = f.table + "." + f.key;
                const auto & entry = *f.entry;
                if (qk == "pass.spec.runtime_control.concurrency_gate") {
                    if (!is_startup_pass_active_locked(PassId::SpecRuntimeControl)) {
                        push_hs_diag(out_diags, "reload_required", "hot_switch_pass_inactive",
                                     qk, "pass.spec.runtime_control=inactive",
                                     "target pass spec.runtime_control is not active on this instance",
                                     "reload context with speculative decoding enabled");
                        ret_status = HotSwitchStatus::RejectedReloadRequired;
                        goto done_locked;
                    }
                    if (trigger == TriggerSource::TelemetryAuto &&
                        (operator_locks_mask_ & pass_bit(PassId::SpecRuntimeControl)) != 0u) {
                        push_hs_diag(out_diags, "locked_by_operator", "hot_switch_locked_by_operator",
                                     qk, "trigger=telemetry_auto",
                                     "pass spec.runtime_control is locked by operator override",
                                     "call release_operator_locks() before telemetry_auto updates");
                        ret_status = HotSwitchStatus::RejectedLockedByOperator;
                        goto done_locked;
                    }
                    if (!std::holds_alternative<std::string>(entry.value)) {
                        push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                                     qk, "expected string",
                                     "concurrency_gate requires string literal \"auto\", \"on\", or \"off\"",
                                     "set concurrency_gate to \"auto\", \"on\", or \"off\"");
                        ret_status = HotSwitchStatus::RejectedSyntaxError;
                        goto done_locked;
                    }
                    const auto & s = std::get<std::string>(entry.value);
                    if (s == "on") {
                        next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::On;
                        next_snap.spec_concurrency_gate_enabled = true;
                    } else if (s == "off") {
                        next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::Off;
                        next_snap.spec_concurrency_gate_enabled = false;
                    } else if (s == "auto") {
                        next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::Auto;
                        next_snap.spec_concurrency_gate_enabled =
                            (facts.model.sparsity_class == SparsityClass::SparseMoe);
                    } else {
                        push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                                     qk, s,
                                     "concurrency_gate must be \"auto\", \"on\", or \"off\"",
                                     "set concurrency_gate to \"auto\", \"on\", or \"off\"");
                        ret_status = HotSwitchStatus::RejectedSyntaxError;
                        goto done_locked;
                    }
                    touched_mask |= pass_bit(PassId::SpecRuntimeControl);
                    dirs[static_cast<std::size_t>(PassId::SpecRuntimeControl)] =
                        compute_spec_gate_direction(current_snapshot_, next_snap);
                    req_spec_ctrl = true;
                    touched_any = true;
                } else if (qk == "pass.sched.slot_batching.mixed_prefill_cap") {
                    if (!is_startup_pass_active_locked(PassId::SchedSlotBatching) ||
                        facts.workload.n_parallel <= 1u ||
                        facts.workload.has_multimodal) {
                        push_hs_diag(out_diags, "reload_required", "hot_switch_pass_inactive",
                                     qk,
                                     "n_parallel=" + std::to_string(facts.workload.n_parallel) +
                                         ", has_multimodal=" + (facts.workload.has_multimodal ? "true" : "false"),
                                     "mixed_prefill_cap hot-switch requires active non-multimodal multi-slot scheduling (n_parallel > 1)",
                                     "reload server with --parallel > 1 and non-multimodal workload");
                        ret_status = HotSwitchStatus::RejectedReloadRequired;
                        goto done_locked;
                    }
                    if (trigger == TriggerSource::TelemetryAuto &&
                        (operator_locks_mask_ & pass_bit(PassId::SchedSlotBatching)) != 0u) {
                        push_hs_diag(out_diags, "locked_by_operator", "hot_switch_locked_by_operator",
                                     qk, "trigger=telemetry_auto",
                                     "pass sched.slot_batching is locked by operator override",
                                     "call release_operator_locks() before telemetry_auto updates");
                        ret_status = HotSwitchStatus::RejectedLockedByOperator;
                        goto done_locked;
                    }
                    if (std::holds_alternative<std::int64_t>(entry.value)) {
                        const std::int64_t cap = std::get<std::int64_t>(entry.value);
                        if (cap < 0 || cap > 1048576) {
                            push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                                         qk, std::to_string(cap),
                                         "mixed_prefill_cap integer must be within 0..1048576",
                                         "use \"auto\", \"off\", or an integer in 0..1048576");
                            ret_status = HotSwitchStatus::RejectedSyntaxError;
                            goto done_locked;
                        }
                        if (startup_plan_.effective_max_ubatch > 0u &&
                            cap > 0 &&
                            static_cast<std::uint64_t>(cap) > startup_plan_.effective_max_ubatch) {
                            push_hs_diag(out_diags, "hard_conflict", "guard_adreno_unpack8_unsafe_ubatch",
                                         "mixed_prefill_cap=" + std::to_string(cap),
                                         "effective_max_ubatch=" + std::to_string(startup_plan_.effective_max_ubatch),
                                         "hot-switch cannot raise mixed_prefill_cap above startup hardware effective_max_ubatch safety clamp",
                                         "keep mixed_prefill_cap <= " + std::to_string(startup_plan_.effective_max_ubatch));
                            ret_status = HotSwitchStatus::RejectedConflict;
                            goto done_locked;
                        }
                        next_snap.mixed_prefill_cap_tokens = static_cast<std::uint32_t>(cap);
                        next_snap.mixed_prefill_cap_mode =
                            (cap == 0) ? MixedPrefillCapMode::Off : MixedPrefillCapMode::Explicit;
                    } else if (std::holds_alternative<std::string>(entry.value)) {
                        const auto & s = std::get<std::string>(entry.value);
                        if (s == "off") {
                            next_snap.mixed_prefill_cap_mode = MixedPrefillCapMode::Off;
                            next_snap.mixed_prefill_cap_tokens = 0u;
                        } else if (s == "auto") {
                            std::uint32_t auto_cap =
                                (facts.workload.n_ubatch > 0u) ? facts.workload.n_ubatch : facts.workload.n_batch;
                            if (startup_plan_.effective_max_ubatch > 0u && auto_cap > startup_plan_.effective_max_ubatch) {
                                auto_cap = startup_plan_.effective_max_ubatch;
                            }
                            next_snap.mixed_prefill_cap_mode = MixedPrefillCapMode::Auto;
                            next_snap.mixed_prefill_cap_tokens = auto_cap;
                        } else {
                            push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                                         qk, s,
                                         "mixed_prefill_cap string must be \"auto\" or \"off\"",
                                         "use \"auto\", \"off\", or an integer in 0..1048576");
                            ret_status = HotSwitchStatus::RejectedSyntaxError;
                            goto done_locked;
                        }
                    } else {
                        push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                                     qk, "unsupported type",
                                     "mixed_prefill_cap requires \"auto\", \"off\", or an integer in 0..1048576",
                                     "use \"auto\", \"off\", or an integer in 0..1048576");
                        ret_status = HotSwitchStatus::RejectedSyntaxError;
                        goto done_locked;
                    }
                    touched_mask |= pass_bit(PassId::SchedSlotBatching);
                    dirs[static_cast<std::size_t>(PassId::SchedSlotBatching)] =
                        compute_mixed_cap_direction(current_snapshot_, next_snap);
                    req_multi_slot = true;
                    touched_any = true;
                } else {
                    push_hs_diag(out_diags, "reload_required", "hot_switch_field_not_whitelisted",
                                 qk, mutability_granularity_name(f.schema->max_mutability),
                                 "field is not enabled in the runtime hot-switch whitelist",
                                 "reload context with updated configuration");
                    ret_status = HotSwitchStatus::RejectedReloadRequired;
                    goto done_locked;
                }
            }

            if (!touched_any) {
                push_hs_diag(out_diags, "invalid_request", "hot_switch_empty_patch",
                             "patch", "hot_switch",
                             "hot-switch patch did not target any whitelisted field",
                             "include at least one whitelisted G0 parameter");
                ret_status = HotSwitchStatus::RejectedSyntaxError;
                goto done_locked;
            }

            // Pass 3: Anti-flapping cooldown + direction-reversal hysteresis for TelemetryAuto
            // (never blocks OperatorOverride). Respects unified hold_until_step/hold_until_time
            // across both submit_patch(TelemetryAuto) and RuntimeRuleEvaluator commits.
            if (trigger == TriggerSource::TelemetryAuto) {
                const std::uint64_t cur_steps = safe_epoch_steps_atomic_.load(std::memory_order_relaxed);
                const std::size_t n_passes = static_cast<std::size_t>(PassId::Count);
                for (std::size_t i = 0u; i < n_passes; ++i) {
                    if ((touched_mask & (std::uint64_t{1u} << i)) == 0u) {
                        continue;
                    }
                    std::uint64_t elapsed_steps = 0u;
                    std::uint64_t req_steps = 0u;
                    std::uint64_t elapsed_ms = 0u;
                    std::uint64_t req_ms = 0u;
                    bool is_reversal = false;
                    if (is_telemetry_cooldown_blocked_locked(
                            i, dirs[i], cur_steps, now, cooldown_policy_,
                            elapsed_steps, req_steps, elapsed_ms, req_ms, is_reversal)) {
                        const auto * desc = find_pass_descriptor(static_cast<PassId>(i));
                        const std::string pass_name = desc ? std::string(desc->canonical_name) : std::string("unknown");
                        push_hs_diag(out_diags, "cooldown_active", "hot_switch_telemetry_cooldown",
                                     pass_name,
                                     "elapsed_steps=" + std::to_string(elapsed_steps) +
                                         "/" + std::to_string(req_steps) +
                                         ", elapsed_ms=" + std::to_string(elapsed_ms) +
                                         "/" + std::to_string(req_ms),
                                     is_reversal
                                         ? "telemetry_auto direction reversal rejected inside hysteresis/cooldown window"
                                         : "telemetry_auto hot-switch rejected inside anti-flapping cooldown window",
                                     "wait for cooldown_steps/hold_ms to expire or issue an operator override");
                        ret_status = HotSwitchStatus::RejectedCooldown;
                        goto done_locked;
                    }
                }
            }

            // Prepare ALL throwing allocations in local variables BEFORE mutating controller state.
            std::string req_id = allocate_request_id_locked();
            std::string req_id_copy = req_id;
            std::string req_id_out = req_id;
            auto rec = std::make_shared<HotSwitchRequestRecord>();
            rec->request_id = std::move(req_id);
            rec->status = HotSwitchStatus::AcceptedAsyncPending;
            rec->model_load_epoch = startup_plan_.model_load_epoch;
            rec->expected_policy_version = req.expected_policy_version;
            rec->new_policy_version = 0u;
            rec->safepoint = "G0";
            rec->operation = "patch";
            rec->committed_operator_locks.reserve(static_cast<std::size_t>(PassId::Count));
            rec->released_passes.reserve(static_cast<std::size_t>(PassId::Count));

            const auto eff_timeout = (pending_timeout.count() > 0)
                ? pending_timeout
                : std::chrono::milliseconds(1);
            const auto deadline = now + eff_timeout;
            std::function<bool()> wake_copy = wake_safe_epoch_cb_;

            // Strictly noexcept state publish section.
            ++next_request_seq_;
            next_snap.policy_version = current_snapshot_.policy_version + 1u;
            pending_locks_to_add_mask_ = (trigger == TriggerSource::OperatorOverride) ? touched_mask : 0u;
            pending_locks_to_remove_mask_ = 0u;
            pending_touched_passes_mask_ = touched_mask;
            pending_directions_ = dirs;
            pending_rollback_has_enqueue_facts_ = false;
            pending_snapshot_ = next_snap;
            pending_op_kind_ = PendingOpKind::Patch;
            pending_requires_multi_slot_ = req_multi_slot;
            pending_requires_spec_ctrl_ = req_spec_ctrl;
            pending_trigger_ = trigger;
            pending_deadline_ = deadline;
            pending_request_id_ = std::move(req_id_copy);
            pending_request_rec_ = rec;
            record_enqueued_request_locked(rec);
            has_pending_write_ = true;
            has_pending_atomic_.store(true, std::memory_order_release);

            out_request_id = std::move(req_id_out);
            out_new_version = pending_snapshot_.policy_version;
            out_rec = std::move(rec);
            out_wake_cb = std::move(wake_copy);
            out_deadline = deadline;
            ret_status = HotSwitchStatus::AcceptedAsyncPending;
        }
done_locked:
        ;
    }
    if (expired_rec.has_value()) {
        publish_terminal_record_unlocked(expired_sink, *expired_rec);
    }
    return ret_status;
}

HotSwitchStatus HotSwitchController::submit_patch_async(const HotSwitchRequest & req,
                                                        const ExecutionFacts & facts,
                                                        TriggerSource trigger,
                                                        std::uint64_t & out_new_version,
                                                        std::string & out_request_id,
                                                        std::vector<ConflictDiagnostic> & out_diags) {
    std::shared_ptr<HotSwitchRequestRecord> rec;
    std::function<bool()> wake_cb;
    std::chrono::steady_clock::time_point deadline{};
    const auto async_to = async_pending_timeout();
    const HotSwitchStatus st = submit_patch_enqueue(
        req, facts, trigger, async_to, out_new_version, out_request_id, out_diags, rec, wake_cb, deadline);
    if (st != HotSwitchStatus::AcceptedAsyncPending) {
        return st;
    }
    return invoke_async_wake_or_abort(rec, std::move(wake_cb), out_new_version, out_diags);
}

HotSwitchStatus HotSwitchController::wait_for_request_terminal(const std::shared_ptr<HotSwitchRequestRecord> & rec,
                                                               std::function<bool()> wake_cb,
                                                               std::chrono::steady_clock::time_point deadline,
                                                               std::chrono::milliseconds timeout_for_diag,
                                                               std::uint64_t & out_new_version,
                                                               std::vector<ConflictDiagnostic> & out_diags,
                                                               RollbackReport * out_rollback_report,
                                                               HotSwitchRequestRecord * out_record) {
    bool wake_failed = false;
    bool wake_threw = false;
    if (wake_cb) {
        try {
            if (!wake_cb()) {
                wake_failed = true;
            }
        } catch (...) {
            wake_threw = true;
            wake_failed = true;
        }
    }

    std::shared_ptr<HotSwitchTerminalHistory> term_sink;
    std::optional<HotSwitchRequestRecord> term_copy;
    HotSwitchStatus ret_status = HotSwitchStatus::AbortedInstanceUnavailable;
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (!rec) {
            out_new_version = current_snapshot_.policy_version;
            return HotSwitchStatus::AbortedInstanceUnavailable;
        }

        auto is_terminal = [&]() -> bool {
            return rec->status != HotSwitchStatus::AcceptedAsyncPending;
        };

        if (wake_failed && !is_terminal()) {
            if (has_pending_write_ && pending_request_rec_ == rec) {
                clear_pending_locked();
            }
            rec->status = HotSwitchStatus::AbortedInstanceUnavailable;
            rec->new_policy_version = current_snapshot_.policy_version;
            rec->rollback_report.reset();
            rec->released_passes.clear();
            rec->has_committed_view = false;
            last_commit_status_ = HotSwitchStatus::AbortedInstanceUnavailable;
            cv_.notify_all();
            try {
                push_hs_diag(rec->diagnostics,
                             "instance_unavailable",
                             wake_threw ? "hot_switch_wake_exception" : "hot_switch_wake_failed",
                             "request_id=" + rec->request_id,
                             wake_threw ? "wake_callback_threw" : "instance_sleeping_or_stopping",
                             wake_threw
                                 ? "safe-epoch wake callback threw an exception; pending write was cancelled"
                                 : "failed to wake server loop (instance sleeping or stopping); pending write was cancelled",
                             "retry once the target model instance is awake and running");
            } catch (...) {
            }
            if (terminal_history_) {
                term_sink = terminal_history_;
                try {
                    term_copy = *rec;
                } catch (...) {
                    term_copy.reset();
                }
            }
        } else if (!is_terminal()) {
            cv_.wait_until(lk, deadline, is_terminal);
        }

        if (rec->status == HotSwitchStatus::AcceptedAsyncPending) {
            // Timeout fired before safe-epoch commit: atomically cancel pending write under lock
            // so the single pending slot is never left permanently wedged with write_in_progress.
            if (has_pending_write_ && pending_request_rec_ == rec) {
                clear_pending_locked();
            }
            rec->status = HotSwitchStatus::AbortedInstanceUnavailable;
            rec->new_policy_version = current_snapshot_.policy_version;
            rec->rollback_report.reset();
            rec->released_passes.clear();
            rec->has_committed_view = false;
            last_commit_status_ = HotSwitchStatus::AbortedInstanceUnavailable;
            cv_.notify_all();
            try {
                push_hs_diag(rec->diagnostics, "instance_unavailable", "hot_switch_commit_timeout",
                             "request_id=" + rec->request_id,
                             "timeout_ms=" + std::to_string(timeout_for_diag.count()),
                             "timed out waiting for safe-epoch commit; pending write was cancelled",
                             "retry once the server loop reaches the next safe epoch");
            } catch (...) {
            }
            if (terminal_history_) {
                term_sink = terminal_history_;
                try {
                    term_copy = *rec;
                } catch (...) {
                    term_copy.reset();
                }
            }
        }

        out_new_version = (rec->status == HotSwitchStatus::Committed)
            ? rec->new_policy_version
            : current_snapshot_.policy_version;
        try {
            out_diags = rec->diagnostics;
        } catch (...) {
        }
        if (out_rollback_report != nullptr) {
            if (rec->status == HotSwitchStatus::Committed && rec->rollback_report.has_value()) {
                *out_rollback_report = *rec->rollback_report;
            } else {
                *out_rollback_report = RollbackReport{};
            }
        }
        if (out_record != nullptr) {
            *out_record = *rec;
        }
        ret_status = rec->status;
    }

    if (term_copy.has_value()) {
        try {
            publish_terminal_record_unlocked(term_sink, *term_copy);
        } catch (...) {
        }
    }
    return ret_status;
}

HotSwitchStatus HotSwitchController::submit_patch_sync(const HotSwitchRequest & req,
                                                       const ExecutionFacts & facts,
                                                       TriggerSource trigger,
                                                       std::uint64_t & out_new_version,
                                                       std::string & out_request_id,
                                                       std::vector<ConflictDiagnostic> & out_diags,
                                                       std::chrono::milliseconds timeout,
                                                       HotSwitchRequestRecord * out_record) {
    std::uint64_t queued_ver = 0u;
    std::shared_ptr<HotSwitchRequestRecord> rec;
    std::function<bool()> wake_cb;
    std::chrono::steady_clock::time_point deadline{};
    const HotSwitchStatus st = submit_patch_enqueue(
        req, facts, trigger, timeout, queued_ver, out_request_id, out_diags, rec, wake_cb, deadline);
    if (st != HotSwitchStatus::AcceptedAsyncPending) {
        out_new_version = queued_ver;
        return st;
    }
    return wait_for_request_terminal(
        rec, std::move(wake_cb), deadline, timeout, out_new_version, out_diags, nullptr, out_record);
}

HotPathPlanSnapshot HotSwitchController::commit_at_safe_epoch_locked(
    const ExecutionFacts * current_facts,
    SafeEpochReadiness readiness,
    std::shared_ptr<HotSwitchTerminalHistory> & out_sink,
    std::optional<HotSwitchRequestRecord> & out_terminal_rec) {
    const std::uint64_t step_now = safe_epoch_steps_atomic_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    const auto now = std::chrono::steady_clock::now();

    // Always enforce deadline expiry before inspecting readiness so a stalled barrier never wedges forever.
    if (enforce_pending_deadline_locked(now, out_sink, out_terminal_rec)) {
        return current_snapshot_;
    }
    if (!has_pending_write_) {
        return current_snapshot_;
    }

    // Defer commit cleanly if the compute graph or conflicting async I/O has not settled.
    if (!readiness.graph_idle || !readiness.io_idle) {
        return current_snapshot_;
    }

    const auto rec = pending_request_rec_;
    auto finish_failed = [&](HotSwitchStatus fail_status,
                             const std::string & code,
                             const std::string & rule_id,
                             const std::string & reason) -> HotPathPlanSnapshot {
        if (rec) {
            try {
                push_hs_diag(rec->diagnostics, code, rule_id,
                             "request_id=" + pending_request_id_, "safe_epoch",
                             reason,
                             "refresh /ppr/v1/plan and re-evaluate instance state");
            } catch (...) {
            }
            rec->status = fail_status;
            rec->new_policy_version = current_snapshot_.policy_version;
            rec->rollback_report.reset();
            rec->released_passes.clear();
            rec->has_committed_view = false;
            if (terminal_history_) {
                out_sink = terminal_history_;
                try {
                    out_terminal_rec = *rec;
                } catch (...) {
                    out_terminal_rec.reset();
                }
            }
        }
        clear_pending_locked();
        last_commit_status_ = fail_status;
        cv_.notify_all();
        return current_snapshot_;
    };

    if (!instance_available_) {
        return finish_failed(HotSwitchStatus::AbortedInstanceUnavailable,
                             "instance_unavailable", "hot_switch_instance_unavailable",
                             "instance became unavailable before safe-epoch commit");
    }

    if (pending_op_kind_ == PendingOpKind::Rollback) {
        // Re-evaluate rollback safety against live safe-epoch facts in local temporaries first
        // so any allocation failure leaves current_snapshot_ and operator_locks_mask_ untouched.
        try {
            const ExecutionFacts fallback_facts{};
            const ExecutionFacts & eval_facts = (current_facts != nullptr)
                ? *current_facts
                : (pending_rollback_has_enqueue_facts_ ? pending_rollback_enqueue_facts_ : fallback_facts);
            HotPathPlanSnapshot final_snap{};
            RollbackReport final_report{};
            std::uint64_t locks_to_release_mask = 0u;
            evaluate_rollback_locked(eval_facts, final_snap, final_report, locks_to_release_mask);
            final_snap.policy_version = current_snapshot_.policy_version + 1u;
            final_report.new_policy_version = final_snap.policy_version;
            const std::uint64_t new_locks_mask = operator_locks_mask_ & ~locks_to_release_mask;

            // Strictly noexcept publish section: note rollback preserves TelemetryAuto cooldown marks
            // consistently with release_operator_locks to prevent immediate post-rollback flapping.
            current_snapshot_ = final_snap;
            operator_locks_mask_ = new_locks_mask;
            ++commit_count_;
            if (rec) {
                rec->status = HotSwitchStatus::Committed;
                rec->new_policy_version = current_snapshot_.policy_version;
                rec->rollback_report.emplace(std::move(final_report));
                rec->has_committed_view = true;
                rec->committed_snapshot = current_snapshot_;
                mask_to_pass_vector_inplace(operator_locks_mask_, rec->committed_operator_locks);
                if (terminal_history_) {
                    out_sink = terminal_history_;
                    try {
                        out_terminal_rec = *rec;
                    } catch (...) {
                        out_terminal_rec.reset();
                    }
                }
            }
            clear_pending_locked();
            last_commit_status_ = HotSwitchStatus::Committed;
            cv_.notify_all();
            return current_snapshot_;
        } catch (const std::bad_alloc &) {
            // Abort cleanly without partial mutation or permanent pending wedge.
            if (rec) {
                rec->status = HotSwitchStatus::AbortedInstanceUnavailable;
                rec->new_policy_version = current_snapshot_.policy_version;
                rec->rollback_report.reset();
                rec->has_committed_view = false;
            }
            clear_pending_locked();
            last_commit_status_ = HotSwitchStatus::AbortedInstanceUnavailable;
            cv_.notify_all();
            return current_snapshot_;
        }
    }

    // Re-verify runtime conditions at the safe epoch before committing Patch / ReleaseLocks.
    if (pending_requires_spec_ctrl_ && !is_startup_pass_active_locked(PassId::SpecRuntimeControl)) {
        return finish_failed(HotSwitchStatus::RejectedReloadRequired,
                             "reload_required", "hot_switch_pass_inactive",
                             "spec.runtime_control is no longer active at safe-epoch commit");
    }
    if (current_facts != nullptr) {
        if (pending_requires_multi_slot_ &&
            (current_facts->workload.n_parallel <= 1u || current_facts->workload.has_multimodal)) {
            return finish_failed(HotSwitchStatus::RejectedReloadRequired,
                                 "reload_required", "hot_switch_pass_inactive",
                                 "multi-slot non-multimodal scheduling invariant no longer holds at safe epoch");
        }
    }

    // Zero-allocation noexcept publish section for Patch and ReleaseLocks:
    // committed_operator_locks and released_passes were pre-reserved at enqueue time.
    const std::uint64_t actually_released_mask =
        (pending_op_kind_ == PendingOpKind::ReleaseLocks)
            ? (operator_locks_mask_ & pending_locks_to_remove_mask_)
            : 0u;
    const std::uint64_t next_locks_mask =
        (operator_locks_mask_ & ~pending_locks_to_remove_mask_) | pending_locks_to_add_mask_;

    current_snapshot_ = pending_snapshot_;
    operator_locks_mask_ = next_locks_mask;

    if (pending_op_kind_ == PendingOpKind::Patch && pending_trigger_ == TriggerSource::TelemetryAuto) {
        const std::size_t n_passes = static_cast<std::size_t>(PassId::Count);
        for (std::size_t i = 0u; i < n_passes; ++i) {
            if ((pending_touched_passes_mask_ & (std::uint64_t{1u} << i)) != 0u) {
                telemetry_cooldown_marks_[i] = TelemetryCooldownMark{
                    true,
                    step_now,
                    now,
                    pending_directions_[i],
                    (cooldown_policy_.cooldown_steps > 0u) ? (step_now + cooldown_policy_.cooldown_steps) : 0u,
                    (cooldown_policy_.hold_ms > 0u),
                    (cooldown_policy_.hold_ms > 0u) ? (now + std::chrono::milliseconds(cooldown_policy_.hold_ms))
                                                    : std::chrono::steady_clock::time_point{},
                };
            }
        }
    }

    ++commit_count_;
    if (rec) {
        rec->status = HotSwitchStatus::Committed;
        rec->new_policy_version = current_snapshot_.policy_version;
        rec->has_committed_view = true;
        rec->committed_snapshot = current_snapshot_;
        mask_to_pass_vector_inplace(operator_locks_mask_, rec->committed_operator_locks);
        if (pending_op_kind_ == PendingOpKind::ReleaseLocks) {
            mask_to_pass_vector_inplace(actually_released_mask, rec->released_passes);
        }
        if (terminal_history_) {
            out_sink = terminal_history_;
            try {
                out_terminal_rec = *rec;
            } catch (...) {
                out_terminal_rec.reset();
            }
        }
    }

    clear_pending_locked();
    last_commit_status_ = HotSwitchStatus::Committed;
    cv_.notify_all();
    return current_snapshot_;
}

HotPathPlanSnapshot HotSwitchController::commit_and_snapshot_at_safe_epoch() {
    std::shared_ptr<HotSwitchTerminalHistory> sink;
    std::optional<HotSwitchRequestRecord> term_rec;
    HotPathPlanSnapshot snap{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        snap = commit_at_safe_epoch_locked(nullptr, SafeEpochReadiness{true, true}, sink, term_rec);
    }
    if (term_rec.has_value()) {
        publish_terminal_record_unlocked(sink, *term_rec);
    }
    return snap;
}

HotPathPlanSnapshot HotSwitchController::commit_and_snapshot_at_safe_epoch(const ExecutionFacts & current_facts) {
    return commit_and_snapshot_at_safe_epoch(current_facts, SafeEpochReadiness{true, true});
}

HotPathPlanSnapshot HotSwitchController::commit_and_snapshot_at_safe_epoch(const ExecutionFacts & current_facts,
                                                                           SafeEpochReadiness readiness) {
    std::shared_ptr<HotSwitchTerminalHistory> sink;
    std::optional<HotSwitchRequestRecord> term_rec;
    HotPathPlanSnapshot snap{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        snap = commit_at_safe_epoch_locked(&current_facts, readiness, sink, term_rec);
    }
    if (term_rec.has_value()) {
        publish_terminal_record_unlocked(sink, *term_rec);
    }
    return snap;
}

bool HotSwitchController::would_patch_change_snapshot(const TomlDocument & patch,
                                                      const ExecutionFacts & facts) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!instance_available_ || patch.tables.empty()) {
        return true;
    }
    bool saw_any_field = false;
    for (const auto & tkv : patch.tables) {
        const std::string & tname = tkv.first;
        for (const auto & kv : tkv.second) {
            saw_any_field = true;
            const std::string qk = tname + "." + kv.first;
            const auto & val = kv.second.value;
            if (qk == "pass.spec.runtime_control.concurrency_gate") {
                if (!is_startup_pass_active_locked(PassId::SpecRuntimeControl) ||
                    !std::holds_alternative<std::string>(val)) {
                    return true;
                }
                const auto & s = std::get<std::string>(val);
                HotSwitchTriMode want_mode = HotSwitchTriMode::Auto;
                bool want_en = false;
                if (s == "on") {
                    want_mode = HotSwitchTriMode::On;
                    want_en = true;
                } else if (s == "off") {
                    want_mode = HotSwitchTriMode::Off;
                    want_en = false;
                } else if (s == "auto") {
                    want_mode = HotSwitchTriMode::Auto;
                    want_en = (facts.model.sparsity_class == SparsityClass::SparseMoe);
                } else {
                    return true;
                }
                if (want_mode != current_snapshot_.spec_concurrency_gate_mode ||
                    want_en != current_snapshot_.spec_concurrency_gate_enabled) {
                    return true;
                }
            } else if (qk == "pass.sched.slot_batching.mixed_prefill_cap") {
                if (!is_startup_pass_active_locked(PassId::SchedSlotBatching) ||
                    facts.workload.n_parallel <= 1u ||
                    facts.workload.has_multimodal) {
                    return true;
                }
                MixedPrefillCapMode want_mode = MixedPrefillCapMode::Off;
                std::uint32_t want_toks = 0u;
                if (std::holds_alternative<std::int64_t>(val)) {
                    const std::int64_t cap = std::get<std::int64_t>(val);
                    if (cap < 0 || cap > 1048576) {
                        return true;
                    }
                    want_toks = static_cast<std::uint32_t>(cap);
                    want_mode = (cap == 0) ? MixedPrefillCapMode::Off : MixedPrefillCapMode::Explicit;
                } else if (std::holds_alternative<std::string>(val)) {
                    const auto & s = std::get<std::string>(val);
                    if (s == "off") {
                        want_mode = MixedPrefillCapMode::Off;
                        want_toks = 0u;
                    } else if (s == "auto") {
                        std::uint32_t auto_cap =
                            (facts.workload.n_ubatch > 0u) ? facts.workload.n_ubatch : facts.workload.n_batch;
                        if (startup_plan_.effective_max_ubatch > 0u && auto_cap > startup_plan_.effective_max_ubatch) {
                            auto_cap = startup_plan_.effective_max_ubatch;
                        }
                        want_mode = MixedPrefillCapMode::Auto;
                        want_toks = auto_cap;
                    } else {
                        return true;
                    }
                } else {
                    return true;
                }
                if (want_mode != current_snapshot_.mixed_prefill_cap_mode ||
                    want_toks != current_snapshot_.mixed_prefill_cap_tokens) {
                    return true;
                }
            } else {
                // Non-whitelisted target must reach try_apply so rejection is audited cleanly.
                return true;
            }
        }
    }
    return !saw_any_field;
}

HotSwitchStatus HotSwitchController::evaluate_telemetry_patch_locked(
    const TomlDocument & patch,
    const ExecutionFacts & facts,
    const HotSwitchCooldownPolicy & rule_cooldown,
    std::chrono::steady_clock::time_point now,
    bool & out_would_change,
    HotPathPlanSnapshot & out_next_snap,
    std::uint64_t & out_touched_mask,
    std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> & out_dirs,
    std::vector<ConflictDiagnostic> & out_diags) const {
    out_would_change = false;
    out_next_snap = current_snapshot_;
    out_touched_mask = 0u;
    out_dirs.fill(0);

    if (!instance_available_) {
        push_hs_diag(out_diags, "instance_unavailable", "hot_switch_instance_unavailable",
                     "instance_available=false", "runtime_rule",
                     "target instance is unavailable",
                     "wait until model instance is ready");
        return HotSwitchStatus::AbortedInstanceUnavailable;
    }
    if (has_pending_write_) {
        push_hs_diag(out_diags, "write_in_progress", "hot_switch_write_in_progress",
                     "pending_request_id=" + pending_request_id_, "runtime_rule",
                     "pending operator hot-switch write has priority at safe epoch",
                     "retry on subsequent safe epoch");
        return HotSwitchStatus::RejectedWriteInProgress;
    }

    std::vector<std::string> sorted_tables;
    sorted_tables.reserve(patch.tables.size());
    for (const auto & tkv : patch.tables) sorted_tables.push_back(tkv.first);
    std::sort(sorted_tables.begin(), sorted_tables.end());

    struct ResolvedField {
        std::string table;
        std::string key;
        const PassParamSchema * schema = nullptr;
        const TomlEntry * entry = nullptr;
    };
    std::vector<ResolvedField> fields;

    for (const auto & tname : sorted_tables) {
        if (tname == "match" || tname == "plan") {
            continue;
        }
        const auto & tbl_map = patch.tables.at(tname);
        std::vector<std::string> sorted_keys;
        sorted_keys.reserve(tbl_map.size());
        for (const auto & kv : tbl_map) sorted_keys.push_back(kv.first);
        std::sort(sorted_keys.begin(), sorted_keys.end());
        for (const auto & k : sorted_keys) {
            const auto & entry = tbl_map.at(k);
            const PassParamSchema * schema = find_section_param_schema(tname, k);
            if (!schema || schema->internal_only) {
                push_hs_diag(out_diags, "unknown_key", "hot_switch_unknown_key",
                             tname + "." + k, "runtime_rule",
                             "unknown or internal-only parameter in runtime rule patch",
                             "target only registered whitelisted parameters");
                return HotSwitchStatus::RejectedSyntaxError;
            }
            fields.push_back(ResolvedField{tname, k, schema, &entry});
        }
    }

    for (const auto & tname : sorted_tables) {
        if (tname == "match" || tname == "plan") {
            push_hs_diag(out_diags, "reload_required", "hot_switch_disallowed_section",
                         "[" + tname + "]", "runtime_rule",
                         "section [" + tname + "] cannot be mutated at runtime",
                         "reload context with updated configuration");
            return HotSwitchStatus::RejectedReloadRequired;
        }
    }
    for (const auto & f : fields) {
        if (f.schema->max_mutability >= MutabilityGranularity::G4_ContextReload) {
            push_hs_diag(out_diags, "reload_required", "hot_switch_requires_reload",
                         f.table + "." + f.key, mutability_granularity_name(f.schema->max_mutability),
                         "parameter requires context or model reload",
                         "reload instance with updated configuration");
            return HotSwitchStatus::RejectedReloadRequired;
        }
    }
    if (fields.empty()) {
        push_hs_diag(out_diags, "invalid_request", "hot_switch_empty_patch",
                     "patch", "runtime_rule",
                     "runtime rule patch has no target fields",
                     "specify at least one whitelisted parameter");
        return HotSwitchStatus::RejectedSyntaxError;
    }

    {
        std::vector<const FieldContractBinding *> field_bindings;
        field_bindings.reserve(fields.size());
        for (const auto & f : fields) {
            const auto * fb = find_field_contract(f.table, f.key);
            if (!fb) {
                push_hs_diag(out_diags, "unknown_key", "hot_switch_unknown_key",
                             f.table + "." + f.key, "runtime_rule",
                             "parameter has no registered action contract",
                             "target only registered whitelisted parameters");
                return HotSwitchStatus::RejectedSyntaxError;
            }
            field_bindings.push_back(fb);
        }
        const TransactionSafepointVerdict sp_verdict =
            check_transaction_common_safepoint(field_bindings, ActionSource::RuntimeRule);
        if (sp_verdict.status == TransactionSafepointStatus::ReloadRequired) {
            push_hs_diag(out_diags, "reload_required", "hot_switch_requires_reload",
                         sp_verdict.lhs_detail, sp_verdict.rhs_detail,
                         sp_verdict.reason,
                         "reload instance with updated configuration");
            return HotSwitchStatus::RejectedReloadRequired;
        }
        if (sp_verdict.status == TransactionSafepointStatus::MixedSafepoint) {
            push_hs_diag(out_diags, "mixed_safepoint_patch", "hot_switch_mixed_safepoint",
                         sp_verdict.lhs_detail, sp_verdict.rhs_detail,
                         sp_verdict.reason,
                         "split rule by concrete safepoint domain");
            return HotSwitchStatus::RejectedMixedSafepoint;
        }
        if (sp_verdict.status == TransactionSafepointStatus::FieldNotWhitelisted ||
            sp_verdict.status == TransactionSafepointStatus::SourceNotAuthorized) {
            push_hs_diag(out_diags, "reload_required", "hot_switch_field_not_whitelisted",
                         sp_verdict.lhs_detail, sp_verdict.rhs_detail,
                         sp_verdict.reason,
                         "reload context with updated configuration");
            return HotSwitchStatus::RejectedReloadRequired;
        }
        if (sp_verdict.status == TransactionSafepointStatus::NonAtomicRollbackUnsupported) {
            push_hs_diag(out_diags, "hard_conflict", "hot_switch_non_atomic_rollback",
                         sp_verdict.lhs_detail, sp_verdict.rhs_detail,
                         sp_verdict.reason,
                         "split non-atomic actions into independent rules");
            return HotSwitchStatus::RejectedConflict;
        }
    }

    HotPathPlanSnapshot next_snap = current_snapshot_;
    std::uint64_t touched_mask = 0u;
    std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> dirs{};

    for (const auto & f : fields) {
        const std::string qk = f.table + "." + f.key;
        const auto & entry = *f.entry;
        if (qk == "pass.spec.runtime_control.concurrency_gate") {
            if (!is_startup_pass_active_locked(PassId::SpecRuntimeControl)) {
                push_hs_diag(out_diags, "reload_required", "hot_switch_pass_inactive",
                             qk, "pass.spec.runtime_control=inactive",
                             "target pass spec.runtime_control is not active on this instance",
                             "reload context with speculative decoding enabled");
                return HotSwitchStatus::RejectedReloadRequired;
            }
            if (!std::holds_alternative<std::string>(entry.value)) {
                push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                             qk, "expected string",
                             "concurrency_gate must be \"auto\", \"on\", or \"off\"",
                             "set concurrency_gate to \"auto\", \"on\", or \"off\"");
                return HotSwitchStatus::RejectedSyntaxError;
            }
            const auto & s = std::get<std::string>(entry.value);
            if (s == "on") {
                next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::On;
                next_snap.spec_concurrency_gate_enabled = true;
            } else if (s == "off") {
                next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::Off;
                next_snap.spec_concurrency_gate_enabled = false;
            } else if (s == "auto") {
                next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::Auto;
                next_snap.spec_concurrency_gate_enabled =
                    (facts.model.sparsity_class == SparsityClass::SparseMoe);
            } else {
                push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                             qk, s,
                             "concurrency_gate must be \"auto\", \"on\", or \"off\"",
                             "set concurrency_gate to \"auto\", \"on\", or \"off\"");
                return HotSwitchStatus::RejectedSyntaxError;
            }
            touched_mask |= pass_bit(PassId::SpecRuntimeControl);
            dirs[static_cast<std::size_t>(PassId::SpecRuntimeControl)] =
                compute_spec_gate_direction(current_snapshot_, next_snap);
        } else if (qk == "pass.sched.slot_batching.mixed_prefill_cap") {
            if (!is_startup_pass_active_locked(PassId::SchedSlotBatching) ||
                facts.workload.n_parallel <= 1u ||
                facts.workload.has_multimodal) {
                push_hs_diag(out_diags, "reload_required", "hot_switch_pass_inactive",
                             qk, "multi_slot_inactive",
                             "mixed_prefill_cap requires active non-multimodal multi-slot scheduling",
                             "reload server with --parallel > 1 and non-multimodal workload");
                return HotSwitchStatus::RejectedReloadRequired;
            }
            if (std::holds_alternative<std::int64_t>(entry.value)) {
                const std::int64_t cap = std::get<std::int64_t>(entry.value);
                if (cap < 0 || cap > 1048576) {
                    push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                                 qk, std::to_string(cap),
                                 "mixed_prefill_cap integer must be within 0..1048576",
                                 "use \"auto\", \"off\", or an integer in 0..1048576");
                    return HotSwitchStatus::RejectedSyntaxError;
                }
                if (startup_plan_.effective_max_ubatch > 0u &&
                    cap > 0 &&
                    static_cast<std::uint64_t>(cap) > startup_plan_.effective_max_ubatch) {
                    push_hs_diag(out_diags, "hard_conflict", "guard_adreno_unpack8_unsafe_ubatch",
                                 "mixed_prefill_cap=" + std::to_string(cap),
                                 "effective_max_ubatch=" + std::to_string(startup_plan_.effective_max_ubatch),
                                 "runtime rule cannot raise mixed_prefill_cap above hardware effective_max_ubatch",
                                 "keep mixed_prefill_cap <= " + std::to_string(startup_plan_.effective_max_ubatch));
                    return HotSwitchStatus::RejectedConflict;
                }
                next_snap.mixed_prefill_cap_tokens = static_cast<std::uint32_t>(cap);
                next_snap.mixed_prefill_cap_mode =
                    (cap == 0) ? MixedPrefillCapMode::Off : MixedPrefillCapMode::Explicit;
            } else if (std::holds_alternative<std::string>(entry.value)) {
                const auto & s = std::get<std::string>(entry.value);
                if (s == "off") {
                    next_snap.mixed_prefill_cap_mode = MixedPrefillCapMode::Off;
                    next_snap.mixed_prefill_cap_tokens = 0u;
                } else if (s == "auto") {
                    std::uint32_t auto_cap =
                        (facts.workload.n_ubatch > 0u) ? facts.workload.n_ubatch : facts.workload.n_batch;
                    if (startup_plan_.effective_max_ubatch > 0u && auto_cap > startup_plan_.effective_max_ubatch) {
                        auto_cap = startup_plan_.effective_max_ubatch;
                    }
                    next_snap.mixed_prefill_cap_mode = MixedPrefillCapMode::Auto;
                    next_snap.mixed_prefill_cap_tokens = auto_cap;
                } else {
                    push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                                 qk, s,
                                 "mixed_prefill_cap string must be \"auto\" or \"off\"",
                                 "use \"auto\", \"off\", or an integer in 0..1048576");
                    return HotSwitchStatus::RejectedSyntaxError;
                }
            } else {
                push_hs_diag(out_diags, "invalid_value_type", "hot_switch_invalid_value",
                             qk, "unsupported type",
                             "mixed_prefill_cap requires \"auto\", \"off\", or an integer",
                             "use \"auto\", \"off\", or an integer in 0..1048576");
                return HotSwitchStatus::RejectedSyntaxError;
            }
            touched_mask |= pass_bit(PassId::SchedSlotBatching);
            dirs[static_cast<std::size_t>(PassId::SchedSlotBatching)] =
                compute_mixed_cap_direction(current_snapshot_, next_snap);
        }
    }

    // Idempotent no-op: desired state already equals active snapshot -> zero version churn.
    if (next_snap.spec_concurrency_gate_mode == current_snapshot_.spec_concurrency_gate_mode &&
        next_snap.spec_concurrency_gate_enabled == current_snapshot_.spec_concurrency_gate_enabled &&
        next_snap.mixed_prefill_cap_mode == current_snapshot_.mixed_prefill_cap_mode &&
        next_snap.mixed_prefill_cap_tokens == current_snapshot_.mixed_prefill_cap_tokens) {
        out_would_change = false;
        return HotSwitchStatus::Committed;
    }

    // OperatorOverride lock precedence: TelemetryAuto never overrides an operator-locked pass.
    if ((operator_locks_mask_ & touched_mask) != 0u) {
        std::string locked_pass = "unknown";
        for (std::size_t i = 0u; i < static_cast<std::size_t>(PassId::Count); ++i) {
            if (((operator_locks_mask_ & touched_mask) & (std::uint64_t{1u} << i)) != 0u) {
                const auto * desc = find_pass_descriptor(static_cast<PassId>(i));
                if (desc) locked_pass = std::string(desc->canonical_name);
                break;
            }
        }
        push_hs_diag(out_diags, "locked_by_operator", "hot_switch_locked_by_operator",
                     locked_pass, "trigger=telemetry_auto",
                     "pass " + locked_pass + " is locked by operator override",
                     "call release_operator_locks() before runtime rule updates");
        return HotSwitchStatus::RejectedLockedByOperator;
    }

    // Per-pass & per-rule anti-flapping hysteresis/cooldown enforcement (unified with submit_patch).
    const std::uint64_t cur_steps = safe_epoch_steps_atomic_.load(std::memory_order_relaxed);
    const std::size_t n_passes = static_cast<std::size_t>(PassId::Count);
    for (std::size_t i = 0u; i < n_passes; ++i) {
        if ((touched_mask & (std::uint64_t{1u} << i)) == 0u) {
            continue;
        }
        std::uint64_t elapsed_steps = 0u;
        std::uint64_t req_steps = 0u;
        std::uint64_t elapsed_ms = 0u;
        std::uint64_t req_ms = 0u;
        bool is_reversal = false;
        if (is_telemetry_cooldown_blocked_locked(
                i, dirs[i], cur_steps, now, rule_cooldown,
                elapsed_steps, req_steps, elapsed_ms, req_ms, is_reversal)) {
            const auto * desc = find_pass_descriptor(static_cast<PassId>(i));
            const std::string pass_name = desc ? std::string(desc->canonical_name) : std::string("unknown");
            push_hs_diag(out_diags, "cooldown_active", "hot_switch_telemetry_cooldown",
                         pass_name,
                         "elapsed_steps=" + std::to_string(elapsed_steps) +
                             "/" + std::to_string(req_steps) +
                             ", elapsed_ms=" + std::to_string(elapsed_ms) +
                             "/" + std::to_string(req_ms),
                         "runtime rule transition suppressed inside anti-flapping cooldown window",
                         "wait for cooldown_steps/hold_ms to expire or issue an operator override");
            return HotSwitchStatus::RejectedCooldown;
        }
    }

    out_would_change = true;
    out_next_snap = next_snap;
    out_touched_mask = touched_mask;
    out_dirs = dirs;
    return HotSwitchStatus::Committed;
}

HotSwitchStatus HotSwitchController::preflight_telemetry_patch_at_safe_epoch(
    const TomlDocument & patch,
    const ExecutionFacts & facts,
    const HotSwitchCooldownPolicy & rule_cooldown,
    std::chrono::steady_clock::time_point now,
    bool & out_ready_to_commit,
    HotPathPlanSnapshot & out_snapshot,
    std::vector<ConflictDiagnostic> & out_diags) const {
    std::lock_guard<std::mutex> lk(mu_);
    out_ready_to_commit = false;
    out_snapshot = current_snapshot_;
    HotPathPlanSnapshot next_snap{};
    std::uint64_t touched_mask = 0u;
    std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> dirs{};
    return evaluate_telemetry_patch_locked(
        patch, facts, rule_cooldown, now, out_ready_to_commit, next_snap, touched_mask, dirs, out_diags);
}

HotSwitchStatus HotSwitchController::try_apply_telemetry_patch_at_safe_epoch(
    const TomlDocument & patch,
    const ExecutionFacts & facts,
    SafeEpochReadiness readiness,
    const HotSwitchCooldownPolicy & rule_cooldown,
    std::chrono::steady_clock::time_point now,
    bool & out_changed,
    HotPathPlanSnapshot & out_snapshot,
    std::vector<ConflictDiagnostic> & out_diags) {
    std::lock_guard<std::mutex> lk(mu_);
    out_changed = false;
    out_snapshot = current_snapshot_;

    bool would_change = false;
    HotPathPlanSnapshot next_snap{};
    std::uint64_t touched_mask = 0u;
    std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> dirs{};
    const HotSwitchStatus eval_st = evaluate_telemetry_patch_locked(
        patch, facts, rule_cooldown, now, would_change, next_snap, touched_mask, dirs, out_diags);
    if (eval_st != HotSwitchStatus::Committed || !would_change) {
        return eval_st;
    }

    // Defer cleanly if compute graph or conflicting async I/O is not yet settled.
    if (!readiness.graph_idle || !readiness.io_idle) {
        push_hs_diag(out_diags, "write_in_progress", "hot_switch_safepoint_not_ready",
                     "readiness", "safe_epoch",
                     "compute graph or async I/O not idle at safe epoch",
                     "retry on next safe epoch");
        return HotSwitchStatus::RejectedWriteInProgress;
    }

    // Atomic commit at safe epoch: increment policy_version once and record cooldown marks.
    const std::uint64_t cur_steps = safe_epoch_steps_atomic_.load(std::memory_order_relaxed);
    const std::size_t n_passes = static_cast<std::size_t>(PassId::Count);
    next_snap.policy_version = current_snapshot_.policy_version + 1u;
    current_snapshot_ = next_snap;
    for (std::size_t i = 0u; i < n_passes; ++i) {
        if ((touched_mask & (std::uint64_t{1u} << i)) != 0u) {
            telemetry_cooldown_marks_[i] = TelemetryCooldownMark{
                true,
                cur_steps,
                now,
                dirs[i],
                (rule_cooldown.cooldown_steps > 0u) ? (cur_steps + rule_cooldown.cooldown_steps) : 0u,
                (rule_cooldown.hold_ms > 0u),
                (rule_cooldown.hold_ms > 0u) ? (now + std::chrono::milliseconds(rule_cooldown.hold_ms))
                                             : std::chrono::steady_clock::time_point{},
            };
        }
    }
    ++commit_count_;
    last_commit_status_ = HotSwitchStatus::Committed;
    out_changed = true;
    out_snapshot = current_snapshot_;
    return HotSwitchStatus::Committed;
}

bool HotSwitchController::is_telemetry_cooldown_blocked_locked(
    std::size_t pass_idx,
    std::int8_t dir,
    std::uint64_t cur_steps,
    std::chrono::steady_clock::time_point now,
    const HotSwitchCooldownPolicy & active_policy,
    std::uint64_t & out_elapsed_steps,
    std::uint64_t & out_req_steps,
    std::uint64_t & out_elapsed_ms,
    std::uint64_t & out_req_ms,
    bool & out_is_reversal) const noexcept {
    out_elapsed_steps = 0u;
    out_req_steps = active_policy.cooldown_steps;
    out_elapsed_ms = 0u;
    out_req_ms = active_policy.hold_ms;
    out_is_reversal = false;

    if (pass_idx >= static_cast<std::size_t>(PassId::Count)) {
        return false;
    }
    const auto & mark = telemetry_cooldown_marks_[pass_idx];
    if (!mark.valid) {
        return false;
    }

    const std::uint64_t elapsed_steps =
        (cur_steps >= mark.step) ? (cur_steps - mark.step) : 0u;
    const auto elapsed_ms = static_cast<std::uint64_t>(
        std::max<std::int64_t>(
            0,
            std::chrono::duration_cast<std::chrono::milliseconds>(now - mark.time).count()));
    const bool is_reversal =
        (mark.last_direction != 0 && dir != 0 && mark.last_direction != dir);
    const std::uint64_t eff_rev_hyst =
        std::max(active_policy.reverse_hysteresis_steps, cooldown_policy_.reverse_hysteresis_steps);
    const std::uint64_t req_steps = is_reversal
        ? (active_policy.cooldown_steps + eff_rev_hyst)
        : active_policy.cooldown_steps;

    const std::uint64_t prev_req_step =
        (mark.hold_until_step > 0u)
            ? (mark.hold_until_step + (is_reversal ? eff_rev_hyst : 0u))
            : 0u;
    const bool prev_step_hold = (prev_req_step > 0u && cur_steps < prev_req_step);
    const bool prev_time_hold = (mark.has_hold_until_time && now < mark.hold_until_time);
    const bool cur_step_block = (req_steps > 0u && elapsed_steps < req_steps);
    const bool cur_time_block = (active_policy.hold_ms > 0u && elapsed_ms < active_policy.hold_ms);

    out_elapsed_steps = elapsed_steps;
    out_req_steps = req_steps;
    out_elapsed_ms = elapsed_ms;
    out_req_ms = active_policy.hold_ms;
    out_is_reversal = is_reversal;

    if (prev_step_hold) {
        const std::uint64_t mark_span =
            (prev_req_step >= mark.step) ? (prev_req_step - mark.step) : 0u;
        if (mark_span > out_req_steps) {
            out_req_steps = mark_span;
        }
    }
    if (prev_time_hold) {
        const auto mark_ms = static_cast<std::uint64_t>(
            std::max<std::int64_t>(
                0,
                std::chrono::duration_cast<std::chrono::milliseconds>(mark.hold_until_time - mark.time).count()));
        if (mark_ms > out_req_ms) {
            out_req_ms = mark_ms;
        }
    }
    return prev_step_hold || prev_time_hold || cur_step_block || cur_time_block;
}

bool HotSwitchController::would_compiled_patch_change_snapshot(
    const CompiledRuntimePatch & patch,
    const ExecutionFacts & facts) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (patch.static_rejection != CompiledRuntimePatchRejection::None || patch.action_count == 0u) {
        return true;
    }
    for (std::uint8_t idx = 0u; idx < patch.action_count; ++idx) {
        const auto & act = patch.actions[idx];
        if (act.field == CompiledRuntimeFieldKind::SpecConcurrencyGate) {
            if (!is_startup_pass_active_locked(PassId::SpecRuntimeControl)) {
                return true;
            }
            HotSwitchTriMode want_mode = HotSwitchTriMode::Auto;
            bool want_en = false;
            if (act.mode_code == 2u) {
                want_mode = HotSwitchTriMode::On;
                want_en = true;
            } else if (act.mode_code == 0u) {
                want_mode = HotSwitchTriMode::Off;
                want_en = false;
            } else {
                want_mode = HotSwitchTriMode::Auto;
                want_en = (facts.model.sparsity_class == SparsityClass::SparseMoe);
            }
            if (want_mode != current_snapshot_.spec_concurrency_gate_mode ||
                want_en != current_snapshot_.spec_concurrency_gate_enabled) {
                return true;
            }
        } else if (act.field == CompiledRuntimeFieldKind::SchedMixedPrefillCap) {
            if (!is_startup_pass_active_locked(PassId::SchedSlotBatching) ||
                facts.workload.n_parallel <= 1u ||
                facts.workload.has_multimodal) {
                return true;
            }
            MixedPrefillCapMode want_mode = MixedPrefillCapMode::Off;
            std::uint32_t want_toks = 0u;
            if (act.mode_code == 0u) {
                want_mode = MixedPrefillCapMode::Off;
                want_toks = 0u;
            } else if (act.mode_code == 1u) {
                std::uint32_t auto_cap =
                    (facts.workload.n_ubatch > 0u) ? facts.workload.n_ubatch : facts.workload.n_batch;
                if (startup_plan_.effective_max_ubatch > 0u && auto_cap > startup_plan_.effective_max_ubatch) {
                    auto_cap = startup_plan_.effective_max_ubatch;
                }
                want_mode = MixedPrefillCapMode::Auto;
                want_toks = auto_cap;
            } else {
                if (act.u32_val > 0u && startup_plan_.effective_max_ubatch > 0u &&
                    act.u32_val > startup_plan_.effective_max_ubatch) {
                    return true;
                }
                want_mode = (act.u32_val == 0u) ? MixedPrefillCapMode::Off : MixedPrefillCapMode::Explicit;
                want_toks = act.u32_val;
            }
            if (want_mode != current_snapshot_.mixed_prefill_cap_mode ||
                want_toks != current_snapshot_.mixed_prefill_cap_tokens) {
                return true;
            }
        }
    }
    return false;
}

HotSwitchStatus HotSwitchController::evaluate_compiled_telemetry_patch_locked(
    const CompiledRuntimePatch & patch,
    const ExecutionFacts & facts,
    const HotSwitchCooldownPolicy & rule_cooldown,
    std::chrono::steady_clock::time_point now,
    bool & out_would_change,
    HotPathPlanSnapshot & out_next_snap,
    std::uint64_t & out_touched_mask,
    std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> & out_dirs,
    TelemetryRejectReason & out_reason) const noexcept {
    out_would_change = false;
    out_next_snap = current_snapshot_;
    out_touched_mask = 0u;
    out_dirs.fill(0);
    out_reason = TelemetryRejectReason::None;

    if (!instance_available_) {
        out_reason = TelemetryRejectReason::InstanceUnavailable;
        return HotSwitchStatus::AbortedInstanceUnavailable;
    }
    if (has_pending_write_) {
        out_reason = TelemetryRejectReason::WriteInProgress;
        return HotSwitchStatus::RejectedWriteInProgress;
    }

    switch (patch.static_rejection) {
        case CompiledRuntimePatchRejection::None:
            break;
        case CompiledRuntimePatchRejection::EmptyPatch:
        case CompiledRuntimePatchRejection::InvalidValue:
            out_reason = TelemetryRejectReason::InvalidValue;
            return HotSwitchStatus::RejectedSyntaxError;
        case CompiledRuntimePatchRejection::UnknownKey:
            out_reason = TelemetryRejectReason::UnknownKey;
            return HotSwitchStatus::RejectedSyntaxError;
        case CompiledRuntimePatchRejection::DisallowedSection:
        case CompiledRuntimePatchRejection::RequiresReloadG4ToG6:
            out_reason = TelemetryRejectReason::RequiresReload;
            return HotSwitchStatus::RejectedReloadRequired;
        case CompiledRuntimePatchRejection::MixedSafepoint:
            out_reason = TelemetryRejectReason::MixedSafepoint;
            return HotSwitchStatus::RejectedMixedSafepoint;
        case CompiledRuntimePatchRejection::FieldNotWhitelisted:
            out_reason = TelemetryRejectReason::FieldNotWhitelisted;
            return HotSwitchStatus::RejectedReloadRequired;
        case CompiledRuntimePatchRejection::RuntimePassToggleForbidden:
            out_reason = TelemetryRejectReason::RuntimePassToggleForbidden;
            return HotSwitchStatus::RejectedSyntaxError;
    }

    if (patch.action_count == 0u) {
        out_reason = TelemetryRejectReason::InvalidValue;
        return HotSwitchStatus::RejectedSyntaxError;
    }

    HotPathPlanSnapshot next_snap = current_snapshot_;
    std::uint64_t touched_mask = 0u;
    std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> dirs{};

    for (std::uint8_t idx = 0u; idx < patch.action_count; ++idx) {
        const auto & act = patch.actions[idx];
        if (act.field == CompiledRuntimeFieldKind::SpecConcurrencyGate) {
            if (!is_startup_pass_active_locked(PassId::SpecRuntimeControl)) {
                out_reason = TelemetryRejectReason::PassInactive;
                return HotSwitchStatus::RejectedReloadRequired;
            }
            if (act.mode_code == 2u) {
                next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::On;
                next_snap.spec_concurrency_gate_enabled = true;
            } else if (act.mode_code == 0u) {
                next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::Off;
                next_snap.spec_concurrency_gate_enabled = false;
            } else {
                next_snap.spec_concurrency_gate_mode = HotSwitchTriMode::Auto;
                next_snap.spec_concurrency_gate_enabled =
                    (facts.model.sparsity_class == SparsityClass::SparseMoe);
            }
            touched_mask |= pass_bit(PassId::SpecRuntimeControl);
            dirs[static_cast<std::size_t>(PassId::SpecRuntimeControl)] =
                compute_spec_gate_direction(current_snapshot_, next_snap);
        } else if (act.field == CompiledRuntimeFieldKind::SchedMixedPrefillCap) {
            if (!is_startup_pass_active_locked(PassId::SchedSlotBatching) ||
                facts.workload.n_parallel <= 1u ||
                facts.workload.has_multimodal) {
                out_reason = TelemetryRejectReason::PassInactive;
                return HotSwitchStatus::RejectedReloadRequired;
            }
            if (act.mode_code == 0u) {
                next_snap.mixed_prefill_cap_mode = MixedPrefillCapMode::Off;
                next_snap.mixed_prefill_cap_tokens = 0u;
            } else if (act.mode_code == 1u) {
                std::uint32_t auto_cap =
                    (facts.workload.n_ubatch > 0u) ? facts.workload.n_ubatch : facts.workload.n_batch;
                if (startup_plan_.effective_max_ubatch > 0u && auto_cap > startup_plan_.effective_max_ubatch) {
                    auto_cap = startup_plan_.effective_max_ubatch;
                }
                next_snap.mixed_prefill_cap_mode = MixedPrefillCapMode::Auto;
                next_snap.mixed_prefill_cap_tokens = auto_cap;
            } else {
                if (act.u32_val > 0u && startup_plan_.effective_max_ubatch > 0u &&
                    act.u32_val > startup_plan_.effective_max_ubatch) {
                    out_reason = TelemetryRejectReason::HardwareClampConflict;
                    return HotSwitchStatus::RejectedConflict;
                }
                next_snap.mixed_prefill_cap_tokens = act.u32_val;
                next_snap.mixed_prefill_cap_mode =
                    (act.u32_val == 0u) ? MixedPrefillCapMode::Off : MixedPrefillCapMode::Explicit;
            }
            touched_mask |= pass_bit(PassId::SchedSlotBatching);
            dirs[static_cast<std::size_t>(PassId::SchedSlotBatching)] =
                compute_mixed_cap_direction(current_snapshot_, next_snap);
        }
    }

    if (next_snap.spec_concurrency_gate_mode == current_snapshot_.spec_concurrency_gate_mode &&
        next_snap.spec_concurrency_gate_enabled == current_snapshot_.spec_concurrency_gate_enabled &&
        next_snap.mixed_prefill_cap_mode == current_snapshot_.mixed_prefill_cap_mode &&
        next_snap.mixed_prefill_cap_tokens == current_snapshot_.mixed_prefill_cap_tokens) {
        out_would_change = false;
        return HotSwitchStatus::Committed;
    }

    if ((operator_locks_mask_ & touched_mask) != 0u) {
        out_reason = TelemetryRejectReason::LockedByOperator;
        return HotSwitchStatus::RejectedLockedByOperator;
    }

    const std::uint64_t cur_steps = safe_epoch_steps_atomic_.load(std::memory_order_relaxed);
    const std::size_t n_passes = static_cast<std::size_t>(PassId::Count);
    for (std::size_t i = 0u; i < n_passes; ++i) {
        if ((touched_mask & (std::uint64_t{1u} << i)) == 0u) {
            continue;
        }
        std::uint64_t elapsed_steps = 0u;
        std::uint64_t req_steps = 0u;
        std::uint64_t elapsed_ms = 0u;
        std::uint64_t req_ms = 0u;
        bool is_reversal = false;
        if (is_telemetry_cooldown_blocked_locked(
                i, dirs[i], cur_steps, now, rule_cooldown,
                elapsed_steps, req_steps, elapsed_ms, req_ms, is_reversal)) {
            out_reason = TelemetryRejectReason::CooldownActive;
            return HotSwitchStatus::RejectedCooldown;
        }
    }

    out_would_change = true;
    out_next_snap = next_snap;
    out_touched_mask = touched_mask;
    out_dirs = dirs;
    return HotSwitchStatus::Committed;
}

HotSwitchStatus HotSwitchController::preflight_compiled_telemetry_patch_at_safe_epoch(
    const CompiledRuntimePatch & patch,
    const ExecutionFacts & facts,
    const HotSwitchCooldownPolicy & rule_cooldown,
    std::chrono::steady_clock::time_point now,
    bool & out_ready_to_commit,
    HotPathPlanSnapshot & out_snapshot,
    TelemetryRejectReason & out_reason) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    out_ready_to_commit = false;
    out_snapshot = current_snapshot_;
    out_reason = TelemetryRejectReason::None;
    HotPathPlanSnapshot next_snap{};
    std::uint64_t touched_mask = 0u;
    std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> dirs{};
    return evaluate_compiled_telemetry_patch_locked(
        patch, facts, rule_cooldown, now, out_ready_to_commit, next_snap, touched_mask, dirs, out_reason);
}

HotSwitchStatus HotSwitchController::try_apply_compiled_telemetry_patch_at_safe_epoch(
    const CompiledRuntimePatch & patch,
    const ExecutionFacts & facts,
    SafeEpochReadiness readiness,
    const HotSwitchCooldownPolicy & rule_cooldown,
    std::chrono::steady_clock::time_point now,
    bool & out_changed,
    HotPathPlanSnapshot & out_snapshot,
    TelemetryRejectReason & out_reason) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    out_changed = false;
    out_snapshot = current_snapshot_;
    out_reason = TelemetryRejectReason::None;

    bool would_change = false;
    HotPathPlanSnapshot next_snap{};
    std::uint64_t touched_mask = 0u;
    std::array<std::int8_t, static_cast<std::size_t>(PassId::Count)> dirs{};
    const HotSwitchStatus eval_st = evaluate_compiled_telemetry_patch_locked(
        patch, facts, rule_cooldown, now, would_change, next_snap, touched_mask, dirs, out_reason);
    if (eval_st != HotSwitchStatus::Committed || !would_change) {
        return eval_st;
    }

    if (!readiness.graph_idle || !readiness.io_idle) {
        out_reason = TelemetryRejectReason::SafepointNotReady;
        return HotSwitchStatus::RejectedWriteInProgress;
    }

    const std::uint64_t cur_steps = safe_epoch_steps_atomic_.load(std::memory_order_relaxed);
    const std::size_t n_passes = static_cast<std::size_t>(PassId::Count);
    next_snap.policy_version = current_snapshot_.policy_version + 1u;
    current_snapshot_ = next_snap;
    for (std::size_t i = 0u; i < n_passes; ++i) {
        if ((touched_mask & (std::uint64_t{1u} << i)) != 0u) {
            telemetry_cooldown_marks_[i] = TelemetryCooldownMark{
                true,
                cur_steps,
                now,
                dirs[i],
                (rule_cooldown.cooldown_steps > 0u) ? (cur_steps + rule_cooldown.cooldown_steps) : 0u,
                (rule_cooldown.hold_ms > 0u),
                (rule_cooldown.hold_ms > 0u) ? (now + std::chrono::milliseconds(rule_cooldown.hold_ms))
                                             : std::chrono::steady_clock::time_point{},
            };
        }
    }
    ++commit_count_;
    last_commit_status_ = HotSwitchStatus::Committed;
    out_changed = true;
    out_snapshot = current_snapshot_;
    return HotSwitchStatus::Committed;
}

HotSwitchStatus HotSwitchController::release_operator_locks(std::uint64_t model_load_epoch,
                                                            std::uint64_t expected_policy_version,
                                                            const std::vector<PassId> & target_passes,
                                                            std::uint64_t & out_new_version) {
    std::string req_id;
    std::vector<ConflictDiagnostic> diags;
    return release_operator_locks_async(
        model_load_epoch, expected_policy_version, target_passes, out_new_version, req_id, diags);
}

HotSwitchStatus HotSwitchController::release_operator_locks_enqueue(std::uint64_t model_load_epoch,
                                                                    std::uint64_t expected_policy_version,
                                                                    const std::vector<PassId> & target_passes,
                                                                    std::chrono::milliseconds pending_timeout,
                                                                    std::uint64_t & out_new_version,
                                                                    std::string & out_request_id,
                                                                    std::vector<ConflictDiagnostic> & out_diags,
                                                                    std::shared_ptr<HotSwitchRequestRecord> & out_rec,
                                                                    std::function<bool()> & out_wake_cb,
                                                                    std::chrono::steady_clock::time_point & out_deadline) {
    std::shared_ptr<HotSwitchTerminalHistory> expired_sink;
    std::optional<HotSwitchRequestRecord> expired_rec;
    HotSwitchStatus ret_status = HotSwitchStatus::AcceptedAsyncPending;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        enforce_pending_deadline_locked(now, expired_sink, expired_rec);

        out_new_version = current_snapshot_.policy_version;
        out_request_id.clear();
        out_rec.reset();
        out_wake_cb = nullptr;
        out_deadline = std::chrono::steady_clock::time_point{};

        if (!instance_available_) {
            push_hs_diag(out_diags, "instance_unavailable", "hot_switch_instance_unavailable",
                         "instance_available=false", "release_lock",
                         "target instance is unavailable",
                         "retry after the target model instance is loaded and ready");
            ret_status = HotSwitchStatus::AbortedInstanceUnavailable;
            goto done_locked;
        }
        if (model_load_epoch != startup_plan_.model_load_epoch ||
            expected_policy_version != current_snapshot_.policy_version) {
            push_hs_diag(out_diags, "stale_policy_version", "hot_switch_stale_version",
                         "epoch=" + std::to_string(model_load_epoch) +
                             ", version=" + std::to_string(expected_policy_version),
                         "current_epoch=" + std::to_string(startup_plan_.model_load_epoch) +
                             ", current_version=" + std::to_string(current_snapshot_.policy_version),
                         "release-lock request carries stale model_load_epoch or policy_version",
                         "re-read /ppr/v1/plan and retry with current epoch and policy_version");
            ret_status = HotSwitchStatus::RejectedStaleVersion;
            goto done_locked;
        }
        if (has_pending_write_) {
            push_hs_diag(out_diags, "write_in_progress", "hot_switch_write_in_progress",
                         "pending_request_id=" + pending_request_id_,
                         "policy_version=" + std::to_string(current_snapshot_.policy_version),
                         "another hot-switch write is already pending commit on this instance",
                         "wait for the in-flight write to commit, refresh /ppr/v1/plan, and retry");
            ret_status = HotSwitchStatus::RejectedWriteInProgress;
            goto done_locked;
        }

        {
            std::uint64_t remove_mask = 0u;
            for (PassId pid : target_passes) {
                remove_mask |= pass_bit(pid);
            }

            // Prepare all allocations in local temporaries before publishing pending state.
            std::string req_id = allocate_request_id_locked();
            std::string req_id_copy = req_id;
            std::string req_id_out = req_id;
            auto rec = std::make_shared<HotSwitchRequestRecord>();
            rec->request_id = std::move(req_id);
            rec->status = HotSwitchStatus::AcceptedAsyncPending;
            rec->model_load_epoch = startup_plan_.model_load_epoch;
            rec->expected_policy_version = expected_policy_version;
            rec->new_policy_version = 0u;
            rec->safepoint = "G0";
            rec->operation = "release_lock";
            rec->committed_operator_locks.reserve(static_cast<std::size_t>(PassId::Count));
            rec->released_passes.reserve(static_cast<std::size_t>(PassId::Count));

            const auto eff_timeout = (pending_timeout.count() > 0)
                ? pending_timeout
                : std::chrono::milliseconds(1);
            const auto deadline = now + eff_timeout;
            std::function<bool()> wake_copy = wake_safe_epoch_cb_;

            // Strictly noexcept publish section.
            ++next_request_seq_;
            pending_locks_to_add_mask_ = 0u;
            pending_locks_to_remove_mask_ = remove_mask;
            pending_touched_passes_mask_ = 0u;
            pending_directions_.fill(0);
            pending_rollback_has_enqueue_facts_ = false;
            pending_snapshot_ = current_snapshot_;
            pending_snapshot_.policy_version = current_snapshot_.policy_version + 1u;
            pending_op_kind_ = PendingOpKind::ReleaseLocks;
            pending_requires_multi_slot_ = false;
            pending_requires_spec_ctrl_ = false;
            pending_trigger_ = TriggerSource::OperatorOverride;
            pending_deadline_ = deadline;
            pending_request_id_ = std::move(req_id_copy);
            pending_request_rec_ = rec;
            record_enqueued_request_locked(rec);
            has_pending_write_ = true;
            has_pending_atomic_.store(true, std::memory_order_release);

            out_request_id = std::move(req_id_out);
            out_new_version = pending_snapshot_.policy_version;
            out_rec = std::move(rec);
            out_wake_cb = std::move(wake_copy);
            out_deadline = deadline;
            ret_status = HotSwitchStatus::AcceptedAsyncPending;
        }
done_locked:
        ;
    }
    if (expired_rec.has_value()) {
        publish_terminal_record_unlocked(expired_sink, *expired_rec);
    }
    return ret_status;
}

HotSwitchStatus HotSwitchController::release_operator_locks_async(std::uint64_t model_load_epoch,
                                                                  std::uint64_t expected_policy_version,
                                                                  const std::vector<PassId> & target_passes,
                                                                  std::uint64_t & out_new_version,
                                                                  std::string & out_request_id,
                                                                  std::vector<ConflictDiagnostic> & out_diags) {
    std::shared_ptr<HotSwitchRequestRecord> rec;
    std::function<bool()> wake_cb;
    std::chrono::steady_clock::time_point deadline{};
    const auto async_to = async_pending_timeout();
    const HotSwitchStatus st = release_operator_locks_enqueue(
        model_load_epoch, expected_policy_version, target_passes, async_to,
        out_new_version, out_request_id, out_diags, rec, wake_cb, deadline);
    if (st != HotSwitchStatus::AcceptedAsyncPending) {
        return st;
    }
    return invoke_async_wake_or_abort(rec, std::move(wake_cb), out_new_version, out_diags);
}

HotSwitchStatus HotSwitchController::release_operator_locks_sync(std::uint64_t model_load_epoch,
                                                                 std::uint64_t expected_policy_version,
                                                                 const std::vector<PassId> & target_passes,
                                                                 std::uint64_t & out_new_version,
                                                                 std::string & out_request_id,
                                                                 std::vector<ConflictDiagnostic> & out_diags,
                                                                 std::chrono::milliseconds timeout,
                                                                 HotSwitchRequestRecord * out_record) {
    std::uint64_t queued_ver = 0u;
    std::shared_ptr<HotSwitchRequestRecord> rec;
    std::function<bool()> wake_cb;
    std::chrono::steady_clock::time_point deadline{};
    const HotSwitchStatus st = release_operator_locks_enqueue(
        model_load_epoch, expected_policy_version, target_passes, timeout,
        queued_ver, out_request_id, out_diags, rec, wake_cb, deadline);
    if (st != HotSwitchStatus::AcceptedAsyncPending) {
        out_new_version = queued_ver;
        return st;
    }
    return wait_for_request_terminal(
        rec, std::move(wake_cb), deadline, timeout, out_new_version, out_diags, nullptr, out_record);
}

HotSwitchStatus HotSwitchController::rollback_to_startup(std::uint64_t model_load_epoch,
                                                         std::uint64_t expected_policy_version,
                                                         const ExecutionFacts & facts,
                                                         RollbackReport & out_report) {
    std::string req_id;
    std::vector<ConflictDiagnostic> diags;
    return rollback_to_startup_async(
        model_load_epoch, expected_policy_version, facts, out_report, req_id, diags);
}

HotSwitchStatus HotSwitchController::rollback_to_startup_enqueue(std::uint64_t model_load_epoch,
                                                                 std::uint64_t expected_policy_version,
                                                                 const ExecutionFacts & facts,
                                                                 std::chrono::milliseconds pending_timeout,
                                                                 RollbackReport & out_report,
                                                                 std::string & out_request_id,
                                                                 std::vector<ConflictDiagnostic> & out_diags,
                                                                 std::shared_ptr<HotSwitchRequestRecord> & out_rec,
                                                                 std::function<bool()> & out_wake_cb,
                                                                 std::chrono::steady_clock::time_point & out_deadline) {
    std::shared_ptr<HotSwitchTerminalHistory> expired_sink;
    std::optional<HotSwitchRequestRecord> expired_rec;
    HotSwitchStatus ret_status = HotSwitchStatus::AcceptedAsyncPending;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        enforce_pending_deadline_locked(now, expired_sink, expired_rec);

        // Keep out_report strictly empty while pending; populated only upon actual safe-epoch commit.
        out_report = RollbackReport{};
        out_request_id.clear();
        out_rec.reset();
        out_wake_cb = nullptr;
        out_deadline = std::chrono::steady_clock::time_point{};

        if (!instance_available_) {
            push_hs_diag(out_diags, "instance_unavailable", "hot_switch_instance_unavailable",
                         "instance_available=false", "rollback",
                         "target instance is unavailable",
                         "retry after the target model instance is loaded and ready");
            ret_status = HotSwitchStatus::AbortedInstanceUnavailable;
            goto done_locked;
        }
        if (model_load_epoch != startup_plan_.model_load_epoch ||
            expected_policy_version != current_snapshot_.policy_version) {
            push_hs_diag(out_diags, "stale_policy_version", "hot_switch_stale_version",
                         "epoch=" + std::to_string(model_load_epoch) +
                             ", version=" + std::to_string(expected_policy_version),
                         "current_epoch=" + std::to_string(startup_plan_.model_load_epoch) +
                             ", current_version=" + std::to_string(current_snapshot_.policy_version),
                         "rollback request carries stale model_load_epoch or policy_version",
                         "re-read /ppr/v1/plan and retry with current epoch and policy_version");
            ret_status = HotSwitchStatus::RejectedStaleVersion;
            goto done_locked;
        }
        if (has_pending_write_) {
            push_hs_diag(out_diags, "write_in_progress", "hot_switch_write_in_progress",
                         "pending_request_id=" + pending_request_id_,
                         "policy_version=" + std::to_string(current_snapshot_.policy_version),
                         "another hot-switch write is already pending commit on this instance",
                         "wait for the in-flight write to commit, refresh /ppr/v1/plan, and retry");
            ret_status = HotSwitchStatus::RejectedWriteInProgress;
            goto done_locked;
        }

        {
            // Prepare all potentially-throwing objects in local temporaries before publishing pending state.
            ExecutionFacts facts_copy = facts;
            std::string req_id = allocate_request_id_locked();
            std::string req_id_copy = req_id;
            std::string req_id_out = req_id;
            auto rec = std::make_shared<HotSwitchRequestRecord>();
            rec->request_id = std::move(req_id);
            rec->status = HotSwitchStatus::AcceptedAsyncPending;
            rec->model_load_epoch = startup_plan_.model_load_epoch;
            rec->expected_policy_version = expected_policy_version;
            rec->new_policy_version = 0u;
            rec->safepoint = "G0";
            rec->operation = "rollback";
            rec->committed_operator_locks.reserve(static_cast<std::size_t>(PassId::Count));
            rec->released_passes.reserve(static_cast<std::size_t>(PassId::Count));

            const auto eff_timeout = (pending_timeout.count() > 0)
                ? pending_timeout
                : std::chrono::milliseconds(1);
            const auto deadline = now + eff_timeout;
            std::function<bool()> wake_copy = wake_safe_epoch_cb_;

            // Strictly noexcept publish section.
            ++next_request_seq_;
            pending_snapshot_ = current_snapshot_;
            pending_snapshot_.policy_version = current_snapshot_.policy_version + 1u;
            pending_locks_to_add_mask_ = 0u;
            pending_locks_to_remove_mask_ = 0u;
            pending_touched_passes_mask_ = 0u;
            pending_directions_.fill(0);
            pending_rollback_enqueue_facts_ = std::move(facts_copy);
            pending_rollback_has_enqueue_facts_ = true;
            pending_op_kind_ = PendingOpKind::Rollback;
            pending_requires_multi_slot_ = false;
            pending_requires_spec_ctrl_ = false;
            pending_trigger_ = TriggerSource::OperatorOverride;
            pending_deadline_ = deadline;
            pending_request_id_ = std::move(req_id_copy);
            pending_request_rec_ = rec;
            record_enqueued_request_locked(rec);
            has_pending_write_ = true;
            has_pending_atomic_.store(true, std::memory_order_release);

            out_request_id = std::move(req_id_out);
            out_rec = std::move(rec);
            out_wake_cb = std::move(wake_copy);
            out_deadline = deadline;
            ret_status = HotSwitchStatus::AcceptedAsyncPending;
        }
done_locked:
        ;
    }
    if (expired_rec.has_value()) {
        publish_terminal_record_unlocked(expired_sink, *expired_rec);
    }
    return ret_status;
}

HotSwitchStatus HotSwitchController::rollback_to_startup_async(std::uint64_t model_load_epoch,
                                                               std::uint64_t expected_policy_version,
                                                               const ExecutionFacts & facts,
                                                               RollbackReport & out_report,
                                                               std::string & out_request_id,
                                                               std::vector<ConflictDiagnostic> & out_diags) {
    std::shared_ptr<HotSwitchRequestRecord> rec;
    std::function<bool()> wake_cb;
    std::chrono::steady_clock::time_point deadline{};
    const auto async_to = async_pending_timeout();
    const HotSwitchStatus st = rollback_to_startup_enqueue(
        model_load_epoch, expected_policy_version, facts, async_to,
        out_report, out_request_id, out_diags, rec, wake_cb, deadline);
    if (st != HotSwitchStatus::AcceptedAsyncPending) {
        return st;
    }
    std::uint64_t dummy_ver = 0u;
    const HotSwitchStatus wake_st = invoke_async_wake_or_abort(rec, std::move(wake_cb), dummy_ver, out_diags);
    if (wake_st != HotSwitchStatus::AcceptedAsyncPending) {
        out_report = RollbackReport{};
    }
    return wake_st;
}

HotSwitchStatus HotSwitchController::rollback_to_startup_sync(std::uint64_t model_load_epoch,
                                                              std::uint64_t expected_policy_version,
                                                              const ExecutionFacts & facts,
                                                              RollbackReport & out_report,
                                                              std::string & out_request_id,
                                                              std::vector<ConflictDiagnostic> & out_diags,
                                                              std::chrono::milliseconds timeout,
                                                              HotSwitchRequestRecord * out_record) {
    std::shared_ptr<HotSwitchRequestRecord> rec;
    std::function<bool()> wake_cb;
    std::chrono::steady_clock::time_point deadline{};
    const HotSwitchStatus st = rollback_to_startup_enqueue(
        model_load_epoch, expected_policy_version, facts, timeout,
        out_report, out_request_id, out_diags, rec, wake_cb, deadline);
    if (st != HotSwitchStatus::AcceptedAsyncPending) {
        return st;
    }
    std::uint64_t committed_ver = 0u;
    const HotSwitchStatus final_st = wait_for_request_terminal(
        rec, std::move(wake_cb), deadline, timeout, committed_ver, out_diags, &out_report, out_record);
    if (final_st == HotSwitchStatus::Committed) {
        out_report.new_policy_version = committed_ver;
    }
    return final_st;
}

std::optional<HotSwitchRequestRecord> HotSwitchController::get_request_status(std::string_view request_id) const {
    std::shared_ptr<HotSwitchTerminalHistory> expired_sink;
    std::shared_ptr<HotSwitchTerminalHistory> fallback_hist;
    std::optional<HotSwitchRequestRecord> expired_rec;
    std::optional<HotSwitchRequestRecord> result;
    {
        std::lock_guard<std::mutex> lk(mu_);
        enforce_pending_deadline_locked(std::chrono::steady_clock::now(), expired_sink, expired_rec);
        const auto rec = find_request_record_locked(request_id);
        if (rec) {
            result = *rec;
        } else {
            fallback_hist = terminal_history_;
        }
    }
    if (expired_rec.has_value()) {
        publish_terminal_record_unlocked(expired_sink, *expired_rec);
    }
    if (!result.has_value() && fallback_hist) {
        result = fallback_hist->find(request_id);
    }
    return result;
}

HotSwitchStatus HotSwitchController::cancel_pending_request(std::string_view request_id,
                                                            std::vector<ConflictDiagnostic> & out_diags) {
    std::shared_ptr<HotSwitchTerminalHistory> sink;
    std::optional<HotSwitchRequestRecord> cancelled_copy;
    HotSwitchStatus ret = HotSwitchStatus::RejectedConflict;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!has_pending_write_ || !pending_request_rec_ || pending_request_rec_->request_id != request_id) {
            push_hs_diag(out_diags, "not_pending", "hot_switch_cancel_not_pending",
                         "request_id=" + std::string(request_id),
                         has_pending_write_ ? ("pending=" + pending_request_id_) : "no_pending_write",
                         "requested hot-switch operation is not currently pending cancellation",
                         "inspect request status via get_request_status()");
            return HotSwitchStatus::RejectedConflict;
        }
        const auto rec = pending_request_rec_;
        rec->status = HotSwitchStatus::AbortedInstanceUnavailable;
        rec->new_policy_version = current_snapshot_.policy_version;
        rec->rollback_report.reset();
        rec->released_passes.clear();
        rec->has_committed_view = false;
        try {
            push_hs_diag(rec->diagnostics, "cancelled", "hot_switch_cancelled_by_caller",
                         "request_id=" + rec->request_id, "pre_safepoint_cancel",
                         "pending hot-switch request was cancelled prior to safe-epoch commit; policy_version unchanged",
                         "submit a new request if an update is still desired");
            out_diags = rec->diagnostics;
        } catch (...) {
        }
        if (terminal_history_) {
            sink = terminal_history_;
            try {
                cancelled_copy = *rec;
            } catch (...) {
                cancelled_copy.reset();
            }
        }
        clear_pending_locked();
        last_commit_status_ = HotSwitchStatus::AbortedInstanceUnavailable;
        cv_.notify_all();
        ret = HotSwitchStatus::AbortedInstanceUnavailable;
    }
    if (cancelled_copy.has_value()) {
        publish_terminal_record_unlocked(sink, *cancelled_copy);
    }
    return ret;
}

std::vector<HotSwitchRequestRecord> HotSwitchController::export_terminal_records() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<HotSwitchRequestRecord> out;
    out.reserve(request_history_count_);
    for (std::size_t i = 0u; i < request_history_count_; ++i) {
        const std::size_t idx =
            (request_history_head_ + kMaxRequestHistory - request_history_count_ + i) % kMaxRequestHistory;
        const auto & ptr = request_history_ring_[idx];
        if (ptr && ptr->status != HotSwitchStatus::AcceptedAsyncPending) {
            out.push_back(*ptr);
        }
    }
    return out;
}

void HotSwitchController::set_terminal_history(std::shared_ptr<HotSwitchTerminalHistory> history) {
    std::lock_guard<std::mutex> lk(mu_);
    terminal_history_ = std::move(history);
}

HotSwitchPlanView HotSwitchController::build_plan_view(const ExecutionFacts & current_facts) const {
    std::shared_ptr<HotSwitchTerminalHistory> expired_sink;
    std::optional<HotSwitchRequestRecord> expired_rec;
    HotSwitchPlanView view{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        enforce_pending_deadline_locked(std::chrono::steady_clock::now(), expired_sink, expired_rec);
        view.model_load_epoch = startup_plan_.model_load_epoch;
        view.policy_version = current_snapshot_.policy_version;
        view.precision_tier = startup_plan_.precision_tier;
        view.strict_exact = startup_plan_.strict_exact;
        view.derived_env_class = startup_plan_.derived_env_class;
        view.paged_layers = startup_plan_.paged_layers;
        view.effective_max_ubatch = startup_plan_.effective_max_ubatch;
        view.chosen_spec_kind = startup_plan_.chosen_spec_kind;
        view.has_pending_write = has_pending_write_;
        view.instance_available = instance_available_;
        view.effective_snapshot = current_snapshot_;
        view.hot_switch_commits = commit_count_;
        view.safe_epoch_steps = safe_epoch_steps_atomic_.load(std::memory_order_relaxed);
        view.operator_locks = mask_to_pass_vector(operator_locks_mask_);
        view.active_pass_set_fingerprint = active_pass_set_fingerprint_;
        view.rule_set_fingerprint = rule_set_fingerprint_;
        view.declared_instance_dispatch = startup_plan_.declared_instance_dispatch;
        view.bound_instance_dispatch = startup_plan_.bound_instance_dispatch;
        view.planned_hip_rdna3_mmvq_mode = startup_plan_.planned_hip_rdna3_mmvq_mode;
        view.planned_vk_inkling2_fusion = startup_plan_.planned_vk_inkling2_fusion;
        view.planned_vk_mmid_small_batch = startup_plan_.planned_vk_mmid_small_batch;
        view.compiled_hip_rdna3_mmvq_abi = current_facts.topology.ext_caps.hip_rdna3_mmvq_abi;
        view.compiled_vk_inkling2_fusion_abi = current_facts.topology.ext_caps.vulkan_fused_ops_abi;
        view.compiled_vk_mmid_small_batch_abi = current_facts.topology.ext_caps.vulkan_mmid_small_batch_abi;
        view.aos_autopack_plan = startup_plan_.aos_autopack_plan;
        view.ledger_strict_ok = startup_plan_.ledger_audit.strict_ok;

        if (instance_available_) {
            view.writable_whitelist_fields = list_active_whitelisted_fields(
                is_startup_pass_active_locked(PassId::SpecRuntimeControl),
                is_startup_pass_active_locked(PassId::SchedSlotBatching),
                current_facts);
        }
    }
    if (expired_rec.has_value()) {
        publish_terminal_record_unlocked(expired_sink, *expired_rec);
    }
    return view;
}

std::string HotSwitchController::serialize_plan_view_json(const ExecutionFacts & current_facts,
                                                          const HotSwitchRuntimeCounters * counters,
                                                          const RuntimeRuleAuditSummary * rule_audit) const {
    const HotSwitchPlanView view = build_plan_view(current_facts);
    if (rule_audit != nullptr) {
        return ppr::serialize_plan_view_json(view, counters, rule_audit);
    }
    RuntimeRuleAuditSummary fallback{};
    fallback.rules_loaded_count = startup_plan_.rules_loaded_count;
    fallback.runtime_rules_count = startup_plan_.runtime_rules.size();
    fallback.load_rules_count = (startup_plan_.rules_loaded_count >= startup_plan_.runtime_rules.size())
        ? (startup_plan_.rules_loaded_count - startup_plan_.runtime_rules.size())
        : 0u;
    return ppr::serialize_plan_view_json(view, counters, &fallback);
}

void HotSwitchController::set_telemetry_cooldown(const HotSwitchCooldownPolicy & policy) {
    std::lock_guard<std::mutex> lk(mu_);
    HotSwitchCooldownPolicy effective = policy;
    // Always maintain a minimum anti-flapping cooldown window for TelemetryAuto.
    if (effective.cooldown_steps == 0u && effective.hold_ms == 0u) {
        effective.cooldown_steps = 1u;
    }
    cooldown_policy_ = effective;
}

HotSwitchCooldownPolicy HotSwitchController::telemetry_cooldown() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cooldown_policy_;
}

void HotSwitchController::set_async_pending_timeout(std::chrono::milliseconds timeout) {
    std::lock_guard<std::mutex> lk(mu_);
    async_pending_timeout_ = (timeout.count() > 0) ? timeout : std::chrono::milliseconds(1);
}

std::chrono::milliseconds HotSwitchController::async_pending_timeout() const {
    std::lock_guard<std::mutex> lk(mu_);
    return async_pending_timeout_;
}

void HotSwitchController::set_wake_safe_epoch_callback(std::function<void()> cb) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cb) {
        wake_safe_epoch_cb_ = nullptr;
    } else {
        wake_safe_epoch_cb_ = [fn = std::move(cb)]() -> bool {
            fn();
            return true;
        };
    }
}

void HotSwitchController::set_wake_safe_epoch_checked_callback(std::function<bool()> cb) {
    std::lock_guard<std::mutex> lk(mu_);
    wake_safe_epoch_cb_ = std::move(cb);
}

HotPathPlanSnapshot HotSwitchController::current_snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    return current_snapshot_;
}

void HotSwitchController::mark_instance_unavailable() {
    std::shared_ptr<HotSwitchTerminalHistory> sink;
    std::vector<HotSwitchRequestRecord> to_flush;
    {
        std::lock_guard<std::mutex> lk(mu_);
        instance_available_ = false;
        if (has_pending_write_) {
            const auto rec = pending_request_rec_;
            if (rec) {
                rec->status = HotSwitchStatus::AbortedInstanceUnavailable;
                rec->new_policy_version = current_snapshot_.policy_version;
                rec->rollback_report.reset();
                rec->released_passes.clear();
                rec->has_committed_view = false;
                try {
                    push_hs_diag(rec->diagnostics, "instance_unavailable",
                                 "hot_switch_instance_unavailable",
                                 "request_id=" + pending_request_id_, "lifecycle",
                                 "instance became unavailable (unload, sleep, or reload) while hot-switch was pending",
                                 "retry after the model instance is reloaded and ready");
                } catch (...) {
                }
            }
            clear_pending_locked();
            last_commit_status_ = HotSwitchStatus::AbortedInstanceUnavailable;
        }
        cv_.notify_all();
        if (terminal_history_) {
            sink = terminal_history_;
            try {
                for (std::size_t i = 0u; i < request_history_count_; ++i) {
                    const std::size_t idx =
                        (request_history_head_ + kMaxRequestHistory - request_history_count_ + i) % kMaxRequestHistory;
                    const auto & ptr = request_history_ring_[idx];
                    if (ptr && ptr->status != HotSwitchStatus::AcceptedAsyncPending) {
                        to_flush.push_back(*ptr);
                    }
                }
            } catch (...) {
            }
        }
    }
    if (sink && !to_flush.empty()) {
        try {
            sink->import_records(to_flush);
        } catch (...) {
        }
    }
}

HotSwitchStatus HotSwitchController::last_commit_status() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return last_commit_status_;
}

std::uint64_t HotSwitchController::model_load_epoch() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return startup_plan_.model_load_epoch;
}

std::uint64_t HotSwitchController::safe_epoch_steps() const noexcept {
    return safe_epoch_steps_atomic_.load(std::memory_order_relaxed);
}

std::uint64_t HotSwitchController::commit_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return commit_count_;
}

} // namespace ppr
