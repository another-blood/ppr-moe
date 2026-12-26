#include "ppr/action_contracts.hpp"
#include "sha256_port.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_map>

namespace ppr {

namespace {

constexpr std::uint32_t kStaticInitSources =
    kActionSourceInternalAuto | kActionSourceLoadRule;
constexpr std::uint32_t kInternalRuntimeSources =
    kActionSourceInternalAuto | kActionSourceLoadRule;
constexpr std::uint32_t kExternalWhitelistSources =
    kActionSourceInternalAuto | kActionSourceLoadRule | kActionSourceRuntimeRule |
    kActionSourceOperatorDirect | kActionSourceOperatorHttp;

std::string sha256_hex_string(std::string_view payload) {
    Sha256 h;
    if (!payload.empty()) {
        h.update(payload.data(), payload.size());
    }
    unsigned char digest[32];
    h.finish(digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (std::size_t i = 0u; i < 32u; ++i) {
        out[i * 2u]      = kHex[(digest[i] >> 4u) & 0x0Fu];
        out[i * 2u + 1u] = kHex[digest[i] & 0x0Fu];
    }
    return out;
}

RebuildScope rebuild_scope_from_g(MutabilityGranularity g) noexcept {
    switch (g) {
        case MutabilityGranularity::G0_TokenStep:
        case MutabilityGranularity::G1_StepDualGraph:
        case MutabilityGranularity::G2_TurnBoundary:
        case MutabilityGranularity::G3_SlotIdle:
            return RebuildScope::None;
        case MutabilityGranularity::G4_ContextReload:
            return RebuildScope::ContextG4;
        case MutabilityGranularity::G5_ModelReload:
            return RebuildScope::ModelG5;
        case MutabilityGranularity::G6_BuildImmutable:
            return RebuildScope::ProcessOrBuildG6;
    }
    return RebuildScope::ContextG4;
}

ActionLifecyclePhase lifecycle_from_g(MutabilityGranularity g) noexcept {
    switch (g) {
        case MutabilityGranularity::G0_TokenStep:
        case MutabilityGranularity::G1_StepDualGraph:
        case MutabilityGranularity::G2_TurnBoundary:
        case MutabilityGranularity::G3_SlotIdle:
            return ActionLifecyclePhase::RuntimeStep;
        case MutabilityGranularity::G4_ContextReload:
            return ActionLifecyclePhase::ContextInit;
        case MutabilityGranularity::G5_ModelReload:
            return ActionLifecyclePhase::ModelLoad;
        case MutabilityGranularity::G6_BuildImmutable:
            return ActionLifecyclePhase::BuildTime;
    }
    return ActionLifecyclePhase::ContextInit;
}

CommitSafepoint safepoint_from_g(MutabilityGranularity g) noexcept {
    switch (g) {
        case MutabilityGranularity::G0_TokenStep:       return CommitSafepoint::StepBoundaryG0;
        case MutabilityGranularity::G1_StepDualGraph:   return CommitSafepoint::StepDualGraphG1;
        case MutabilityGranularity::G2_TurnBoundary:    return CommitSafepoint::RequestTurnBoundaryG2;
        case MutabilityGranularity::G3_SlotIdle:        return CommitSafepoint::SlotIdlePageRangeG3;
        case MutabilityGranularity::G4_ContextReload:   return CommitSafepoint::ContextReloadG4;
        case MutabilityGranularity::G5_ModelReload:     return CommitSafepoint::ModelReloadG5;
        case MutabilityGranularity::G6_BuildImmutable:  return CommitSafepoint::BuildBoundaryG6;
    }
    return CommitSafepoint::NoneStaticOnly;
}

struct ExplicitFieldContractSpec {
    std::string_view        qualified_field;
    std::string_view        table_name;
    std::string_view        key_name;
    std::optional<PassId>   pass_id;
    FieldBindingRole        role;
    MutabilityGranularity   legacy_g;
    std::string_view        action_id;
    std::string_view        sub_capability;
    ActionScope             scope;
    std::string_view        state_owner;
    RuntimeControlEventKind trigger_event;
    std::string_view        required_facts;
    CommitSafepoint         safepoint;
    std::string_view        joint_token;
    bool                    touches_graph;
    bool                    touches_inflight_refs;
    bool                    touches_queues;
    bool                    touches_replay;
    bool                    requires_pre_reservation;
    bool                    zero_extra_alloc;
    std::string_view        shared_root_impact;
    bool                    quota_conservation;
    std::string_view        failure_release_rule;
    std::uint32_t           allowed_sources;
    bool                    external_whitelist;
    std::string_view        domain_summary;
    std::string_view        max_step_delta;
    bool                    requires_cooldown;
    bool                    deferrable;
    std::string_view        max_wait_policy;
    std::string_view        degrade_unit;
    std::uint32_t           priority_rank;
    std::string_view        precision_impact;
    std::string_view        migration_rule;
    bool                    atomic_rollback;
    std::string_view        default_reject;
    std::string_view        audit_policy;
    std::string_view        compat_note;
};

FieldContractBinding materialize_binding(const ExplicitFieldContractSpec & s) {
    FieldContractBinding b{};
    b.qualified_field = s.qualified_field;
    b.table_name = s.table_name;
    b.key_name = s.key_name;
    b.pass_id = s.pass_id;
    b.role = s.role;
    b.legacy_g_grade = s.legacy_g;
    b.action_id = s.action_id;
    b.compat_target_or_note = s.compat_note;

    ActionContract & c = b.contract;
    c.action_id = s.action_id;
    c.pass_id = s.pass_id.value_or(PassId::MetaAuto);
    c.sub_capability = s.sub_capability;
    c.qualified_field = s.qualified_field;
    c.scope = s.scope;
    c.state_owner = s.state_owner;
    c.determined_at = lifecycle_from_g(s.legacy_g);
    c.reusable_across_context = (s.legacy_g >= MutabilityGranularity::G5_ModelReload);
    c.rebuild_scope = rebuild_scope_from_g(s.legacy_g);
    c.legacy_g_grade = s.legacy_g;
    c.trigger_event = s.trigger_event;
    c.required_verified_facts = s.required_facts;
    c.stale_or_missing_policy = (s.deferrable ? StaleInputPolicy::DeferToNextEpoch : StaleInputPolicy::FailClosed);
    c.safepoint = s.safepoint;
    c.joint_safepoint_token = s.joint_token;
    c.touches_graph = s.touches_graph;
    c.touches_inflight_refs = s.touches_inflight_refs;
    c.touches_queues = s.touches_queues;
    c.touches_replay_or_rollback = s.touches_replay;
    c.requires_joint_commit = (!s.joint_token.empty() && s.role == FieldBindingRole::RuntimeActionContract);
    c.requires_pre_reservation = s.requires_pre_reservation;
    c.zero_extra_alloc_required = s.zero_extra_alloc;
    c.shared_root_impact = s.shared_root_impact;
    c.quota_conservation_required = s.quota_conservation;
    c.failure_release_rule = s.failure_release_rule;
    c.allowed_sources_mask = s.allowed_sources;
    c.external_writable_whitelist = s.external_whitelist;
    c.operator_lock_overrides_auto = true;
    c.safety_guard_non_bypassable = true;
    c.domain_summary = s.domain_summary;
    c.max_step_delta = s.max_step_delta;
    c.requires_cooldown_and_hysteresis = s.requires_cooldown;
    c.deferrable = s.deferrable;
    c.max_wait_policy = s.max_wait_policy;
    c.degrade_unit = s.degrade_unit;
    c.priority_rank = s.priority_rank;
    c.numerical_precision_impact = s.precision_impact;
    c.state_migration_or_reset_rule = s.migration_rule;
    c.atomic_rollback_supported = s.atomic_rollback;
    c.default_reject_reason = s.default_reject;
    c.audit_policy = s.audit_policy;
    return b;
}

// Helper constructors to keep all 143 field entries concise, explicit, and readable.
ExplicitFieldContractSpec make_static_pass_field(
    std::string_view qf, std::string_view tbl, std::string_view key, PassId pid,
    MutabilityGranularity g, std::string_view act_id, std::string_view sub_cap,
    ActionScope scope, std::string_view owner, std::string_view req_facts,
    std::string_view root_impact, std::string_view domain, std::string_view prec,
    std::string_view mig, std::string_view note = "") {
    return ExplicitFieldContractSpec{
        qf, tbl, key, pid, FieldBindingRole::StaticBinding, g, act_id, sub_cap,
        scope, owner, RuntimeControlEventKind::InitNormalize, req_facts,
        safepoint_from_g(g), "", false, false, false, false,
        (g == MutabilityGranularity::G4_ContextReload), false, root_impact, false,
        "abort_attempt_release_reservations", kStaticInitSources, false,
        domain, "init_only", false, false, "none", "context_or_model", 100u,
        prec, mig, false, "reload_required", "plan_audit_json", note
    };
}

ExplicitFieldContractSpec make_runtime_pass_field(
    std::string_view qf, std::string_view tbl, std::string_view key, PassId pid,
    MutabilityGranularity g, std::string_view act_id, std::string_view sub_cap,
    ActionScope scope, std::string_view owner, RuntimeControlEventKind ev,
    std::string_view req_facts, CommitSafepoint sp, std::string_view joint_tok,
    bool t_graph, bool t_refs, bool t_queues, bool t_replay,
    bool pre_res, bool zero_alloc, std::string_view root_impact, bool quota_cons,
    std::uint32_t sources, bool ext_wl, std::string_view domain, std::string_view step_delta,
    bool cooldown, bool deferrable, std::string_view wait_pol, std::string_view deg_unit,
    std::uint32_t prio, std::string_view prec, std::string_view mig, bool atomic_rb,
    std::string_view def_rej, std::string_view note = "") {
    return ExplicitFieldContractSpec{
        qf, tbl, key, pid, FieldBindingRole::RuntimeActionContract, g, act_id, sub_cap,
        scope, owner, ev, req_facts, sp, joint_tok,
        t_graph, t_refs, t_queues, t_replay, pre_res, zero_alloc, root_impact, quota_cons,
        "preserve_prior_state_and_quota", sources, ext_wl,
        domain, step_delta, cooldown, deferrable, wait_pol, deg_unit, prio,
        prec, mig, atomic_rb, def_rej, "bounded_ring_and_counters", note
    };
}

ExplicitFieldContractSpec make_section_field(
    std::string_view qf, std::string_view tbl, std::string_view key,
    FieldBindingRole role, MutabilityGranularity g, std::string_view act_id,
    std::string_view sub_cap, ActionScope scope, std::string_view owner,
    std::string_view domain, std::string_view note = "") {
    return ExplicitFieldContractSpec{
        qf, tbl, key, std::nullopt, role, g, act_id, sub_cap,
        scope, owner, RuntimeControlEventKind::InitNormalize, "config_and_facts",
        safepoint_from_g(g), "", false, false, false, false,
        false, (role == FieldBindingRole::ReadOnlyDerived), "none", false,
        "fail_closed_no_mutation", kStaticInitSources, false,
        domain, "init_only", false, false, "none", "none", 200u,
        "none", "reload_or_diagnostic_only", false, "reload_required", "plan_audit_json", note
    };
}

std::vector<FieldContractBinding> build_all_field_contract_bindings() {
    std::vector<ExplicitFieldContractSpec> specs;
    specs.reserve(160u);

    // -------------------------------------------------------------------------
    // 1. guard.desktop_vram (7 fields: all G4)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.guard.desktop_vram.guard", "pass.guard.desktop_vram", "guard", PassId::GuardDesktopVram,
        MutabilityGranularity::G4_ContextReload, "static.guard.desktop_vram.guard", "display_guard_mode",
        ActionScope::Pool, "DesktopBudgetGuard", "display_probe_and_pool_map",
        "pool_authorization_ceiling", "auto|on|off", "none", "context_recreate_tighten_only"));
    specs.push_back(make_static_pass_field(
        "pass.guard.desktop_vram.headroom_tier", "pass.guard.desktop_vram", "headroom_tier", PassId::GuardDesktopVram,
        MutabilityGranularity::G4_ContextReload, "static.guard.desktop_vram.headroom_tier", "uma_headroom_tier",
        ActionScope::Pool, "DesktopBudgetGuard", "uma_capacity_and_trusted_policy",
        "uma_headroom_curve_tier", "auto|low|medium|high", "none", "low_requires_trusted_uma_relax_policy"));
    specs.push_back(make_static_pass_field(
        "pass.guard.desktop_vram.max_pct", "pass.guard.desktop_vram", "max_pct", PassId::GuardDesktopVram,
        MutabilityGranularity::G4_ContextReload, "static.guard.desktop_vram.max_pct", "vram_pct_ceiling",
        ActionScope::Pool, "DesktopBudgetGuard", "device_vram_total_and_policy",
        "pool_authorization_ceiling", "0|50.0..99.5", "none", "context_recreate_clamped_hard_cap"));
    specs.push_back(make_static_pass_field(
        "pass.guard.desktop_vram.driver_reserve", "pass.guard.desktop_vram", "driver_reserve", PassId::GuardDesktopVram,
        MutabilityGranularity::G4_ContextReload, "static.guard.desktop_vram.driver_reserve", "driver_reserve_floor",
        ActionScope::Device, "DesktopBudgetGuard", "device_vram_free",
        "pool_reserve_floor", "bytes>=0", "none", "context_recreate"));
    specs.push_back(make_static_pass_field(
        "pass.guard.desktop_vram.uma_reserve", "pass.guard.desktop_vram", "uma_reserve", PassId::GuardDesktopVram,
        MutabilityGranularity::G4_ContextReload, "static.guard.desktop_vram.uma_reserve", "uma_host_reserve_floor",
        ActionScope::Pool, "DesktopBudgetGuard", "host_ram_and_uma_topology",
        "uma_pool_floor", "bytes>=0", "none", "context_recreate"));
    specs.push_back(make_static_pass_field(
        "pass.guard.desktop_vram.allow_headless_override", "pass.guard.desktop_vram", "allow_headless_override", PassId::GuardDesktopVram,
        MutabilityGranularity::G4_ContextReload, "static.guard.desktop_vram.allow_headless_override", "trusted_headless_grant",
        ActionScope::Device, "DesktopBudgetGuard", "trusted_system_policy_only",
        "trusted_policy_grant", "bool(trusted_only)", "none", "never_granted_by_user_or_rule"));
    specs.push_back(make_static_pass_field(
        "pass.guard.desktop_vram.allow_uma_relax", "pass.guard.desktop_vram", "allow_uma_relax", PassId::GuardDesktopVram,
        MutabilityGranularity::G4_ContextReload, "static.guard.desktop_vram.allow_uma_relax", "trusted_uma_relax_grant",
        ActionScope::Pool, "DesktopBudgetGuard", "trusted_system_policy_only",
        "trusted_policy_grant", "bool(trusted_only)", "none", "never_granted_by_user_or_rule"));

    // -------------------------------------------------------------------------
    // 2. guard.hw_compat (4 fields: all G4)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.guard.hw_compat.uma_host_hs", "pass.guard.hw_compat", "uma_host_hs", PassId::GuardHwCompat,
        MutabilityGranularity::G4_ContextReload, "static.guard.hw_compat.uma_host_hs", "uma_host_staging_gate",
        ActionScope::Pool, "HwCompatGuard", "uma_topology_and_pool_map",
        "host_staging_eligibility", "auto|on|off", "none", "context_recreate"));
    specs.push_back(make_static_pass_field(
        "pass.guard.hw_compat.group_identity_check", "pass.guard.hw_compat", "group_identity_check", PassId::GuardHwCompat,
        MutabilityGranularity::G4_ContextReload, "static.guard.hw_compat.group_identity_check", "group_identity_verify",
        ActionScope::Instance, "HwCompatGuard", "post_load_group_identity_receipt",
        "none", "bool", "numerical_safety_check", "context_recreate"));
    specs.push_back(make_static_pass_field(
        "pass.guard.hw_compat.adreno_max_ubatch", "pass.guard.hw_compat", "adreno_max_ubatch", PassId::GuardHwCompat,
        MutabilityGranularity::G4_ContextReload, "static.guard.hw_compat.adreno_max_ubatch", "adreno_q4k_ubatch_ceiling",
        ActionScope::Device, "HwCompatGuard", "adreno_device_and_ext_caps",
        "compute_workspace_ceiling", "0..512", "prevents_adreno_unpack8_corruption", "context_recreate_non_bypassable"));
    specs.push_back(make_static_pass_field(
        "pass.guard.hw_compat.metal_direct_shared", "pass.guard.hw_compat", "metal_direct_shared", PassId::GuardHwCompat,
        MutabilityGranularity::G4_ContextReload, "static.guard.hw_compat.metal_direct_shared", "metal_shared_buffer_gate",
        ActionScope::Device, "HwCompatGuard", "metal_uma_device_caps",
        "shared_buffer_binding", "auto|on|off", "none", "context_recreate"));

    // -------------------------------------------------------------------------
    // 3. guard.device_placement (6 fields: G4=1, G5=4, G6=1)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.guard.device_placement.backend", "pass.guard.device_placement", "backend", PassId::GuardDevicePlacement,
        MutabilityGranularity::G6_BuildImmutable, "static.guard.device_placement.backend", "compiled_backend_select",
        ActionScope::Instance, "DevicePlacementGuard", "compiled_backend_and_devices",
        "backend_binary_boundary", "auto|cpu|hip|vulkan|cuda|metal", "backend_kernel_contract", "process_or_rebuild_g6"));
    specs.push_back(make_static_pass_field(
        "pass.guard.device_placement.device", "pass.guard.device_placement", "device", PassId::GuardDevicePlacement,
        MutabilityGranularity::G5_ModelReload, "static.guard.device_placement.device", "device_selection_list",
        ActionScope::Device, "DevicePlacementGuard", "stable_device_ids_and_pool_map",
        "model_root_device_placement", "int_list|auto", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.guard.device_placement.ngl", "pass.guard.device_placement", "ngl", PassId::GuardDevicePlacement,
        MutabilityGranularity::G5_ModelReload, "static.guard.device_placement.ngl", "gpu_layer_offload_count",
        ActionScope::Layer, "DevicePlacementGuard", "model_layer_count_and_vram",
        "model_root_layer_split", "-1..10000", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.guard.device_placement.tensor_split", "pass.guard.device_placement", "tensor_split", PassId::GuardDevicePlacement,
        MutabilityGranularity::G5_ModelReload, "static.guard.device_placement.tensor_split", "multi_gpu_split_ratios",
        ActionScope::Device, "DevicePlacementGuard", "multi_gpu_device_list",
        "model_root_split_weights", "float_list", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.guard.device_placement.flash_attn", "pass.guard.device_placement", "flash_attn", PassId::GuardDevicePlacement,
        MutabilityGranularity::G4_ContextReload, "static.guard.device_placement.flash_attn", "flash_attention_binding",
        ActionScope::Instance, "DevicePlacementGuard", "device_op_caps_and_kv_layout",
        "context_graph_and_kv_layout", "auto|on|off", "fa_kernel_numeric_contract", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.guard.device_placement.ppr_experts", "pass.guard.device_placement", "ppr_experts", PassId::GuardDevicePlacement,
        MutabilityGranularity::G5_ModelReload, "static.guard.device_placement.ppr_experts", "ondemand_expert_engine_enable",
        ActionScope::Instance, "ModelHandle", "moe_model_traits",
        "model_root_expert_mapping", "bool(internal_bridge)", "none", "model_reload_g5", "internal_engine_bridge"));

    // -------------------------------------------------------------------------
    // 4. cap.joint_solver (7 fields: all G4)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.cap.joint_solver.capacity_config", "pass.cap.joint_solver", "capacity_config", PassId::CapJointSolver,
        MutabilityGranularity::G4_ContextReload, "static.cap.joint_solver.capacity_config", "capacity_profile_path",
        ActionScope::Instance, "JointCapacitySolver", "topology_and_pool_budgets",
        "joint_budget_quote", "path", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.cap.joint_solver.kv_offload_mode", "pass.cap.joint_solver", "kv_offload_mode", PassId::CapJointSolver,
        MutabilityGranularity::G4_ContextReload, "static.cap.joint_solver.kv_offload_mode", "kv_tier_mode_selection",
        ActionScope::Instance, "JointCapacitySolver", "kv_geometry_and_pool_budgets",
        "context_kv_root_layout", "auto|off|tier_a|b1_hybrid|b2_paged", "kv_quant_or_sparse_tier", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.cap.joint_solver.kv_auto_exact", "pass.cap.joint_solver", "kv_auto_exact", PassId::CapJointSolver,
        MutabilityGranularity::G4_ContextReload, "static.cap.joint_solver.kv_auto_exact", "exact_kv_precision_lock",
        ActionScope::Instance, "JointCapacitySolver", "precision_tier_and_kv_types",
        "context_kv_root_dtype", "bool", "enforces_f16_bf16_f32_kv", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.cap.joint_solver.kv_ram_budget", "pass.cap.joint_solver", "kv_ram_budget", PassId::CapJointSolver,
        MutabilityGranularity::G4_ContextReload, "static.cap.joint_solver.kv_ram_budget", "host_kv_ram_quota",
        ActionScope::Pool, "HostBudgetBroker", "host_ram_avail_and_cgroup",
        "host_ram_kv_subquota", "bytes>=0", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.cap.joint_solver.kv_b1_cpu_layers", "pass.cap.joint_solver", "kv_b1_cpu_layers", PassId::CapJointSolver,
        MutabilityGranularity::G4_ContextReload, "static.cap.joint_solver.kv_b1_cpu_layers", "hybrid_cpu_kv_layer_count",
        ActionScope::Layer, "JointCapacitySolver", "layer_count_and_kv_budget",
        "context_kv_layer_placement", "auto|0..4096", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.cap.joint_solver.cs_budget", "pass.cap.joint_solver", "cs_budget", PassId::CapJointSolver,
        MutabilityGranularity::G4_ContextReload, "static.cap.joint_solver.cs_budget", "expert_cs_vram_quota",
        ActionScope::Pool, "JointCapacitySolver", "vram_free_and_desktop_guard",
        "device_cs_pool_allocation", "bytes>=0", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.cap.joint_solver.hs_budget", "pass.cap.joint_solver", "hs_budget", PassId::CapJointSolver,
        MutabilityGranularity::G4_ContextReload, "static.cap.joint_solver.hs_budget", "expert_hs_host_quota",
        ActionScope::Pool, "HostBudgetBroker", "host_ram_avail_and_uma_guard",
        "host_hs_staging_allocation", "bytes>=0", "none", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 5. moe.paged_pool (10 fields: all G4)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.slot_pool", "pass.moe.paged_pool", "slot_pool", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.slot_pool", "slot_pool_mode",
        ActionScope::Pool, "DeviceSlotPool", "moe_expert_sizes_and_cs_budget",
        "device_slot_pool_alloc", "auto|on|off", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.slot_class_weights", "pass.moe.paged_pool", "slot_class_weights", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.slot_class_weights", "bank_class_weights",
        ActionScope::Pool, "DeviceSlotPool", "bank_class_geometry",
        "device_slot_pool_partition", "float_list", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.resident_mode", "pass.moe.paged_pool", "resident_mode", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.resident_mode", "resident_vs_paged_split",
        ActionScope::Layer, "HeteroExperts", "per_device_vram_and_layer_sizes",
        "device_resident_layer_alloc", "auto|on|off", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.paged_floor_pct", "pass.moe.paged_pool", "paged_floor_pct", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.paged_floor_pct", "paged_residency_floor_pct",
        ActionScope::Device, "HeteroExperts", "per_device_vram_and_routing_geometry",
        "device_resident_layer_alloc", "0|int[20,95]", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.resident_routes", "pass.moe.paged_pool", "resident_routes", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.resident_routes", "resident_fast_route",
        ActionScope::Layer, "HeteroExperts", "resident_layer_bitmap",
        "none", "bool", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.adaptive_ubatch", "pass.moe.paged_pool", "adaptive_ubatch", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.adaptive_ubatch", "paged_ubatch_sizing",
        ActionScope::Instance, "HeteroExperts", "cs_slots_and_adreno_guard",
        "compute_workspace_sizing", "auto|on|off", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.hs_tiering", "pass.moe.paged_pool", "hs_tiering", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.hs_tiering", "host_hs_cache_tier",
        ActionScope::Pool, "HeteroExperts", "host_hs_budget_and_uma_guard",
        "host_hs_pool_alloc", "auto|on|off", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.cs_pretouch", "pass.moe.paged_pool", "cs_pretouch", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.cs_pretouch", "cs_pool_page_pretouch",
        ActionScope::Pool, "DeviceSlotPool", "cs_pool_allocated",
        "cs_pool_physical_fault", "bool", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.slot_rebalance", "pass.moe.paged_pool", "slot_rebalance", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.slot_rebalance", "class_slot_rebalance",
        ActionScope::Pool, "DeviceSlotPool", "bank_class_distribution",
        "slot_class_balance", "bool", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.paged_pool.multi_seq_place", "pass.moe.paged_pool", "multi_seq_place", PassId::MoePagedPool,
        MutabilityGranularity::G4_ContextReload, "static.moe.paged_pool.multi_seq_place", "multi_seq_expert_placement",
        ActionScope::Instance, "HeteroExperts", "n_parallel_and_pool_layout",
        "multi_seq_slot_affinity", "off|on|auto", "none", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 6. moe.vram_policy (10 fields: G0=6, G4=4; prefetch is CompatAlias)
    // -------------------------------------------------------------------------
    specs.push_back(make_runtime_pass_field(
        "pass.moe.vram_policy.policy", "pass.moe.vram_policy", "policy", PassId::MoeVramPolicy,
        MutabilityGranularity::G0_TokenStep, "action.moe.vram_policy.policy", "expert_replacement_queue_policy",
        ActionScope::Device, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "paged_pool_active_and_residency_ratio", CommitSafepoint::StepBoundaryG0, "moe_cache_queue_g0",
        false, true, true, false, true, true, "per_device_eviction_queue", false,
        kInternalRuntimeSources, false, "auto|freq|2q|lru", "policy_enum", true, true,
        "next_safe_epoch", "device_queue", 50u, "bitexact_weights_order_only",
        "LRU/2Q switch requires verified queue migration or context reload", false,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.vram_policy.l1l2_antipingpong", "pass.moe.vram_policy", "l1l2_antipingpong", PassId::MoeVramPolicy,
        MutabilityGranularity::G0_TokenStep, "action.moe.vram_policy.l1l2_antipingpong", "promotion_antipingpong_gate",
        ActionScope::Device, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "paged_pool_active", CommitSafepoint::StepBoundaryG0, "moe_cache_queue_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "bool", "toggle", true, true,
        "next_safe_epoch", "device_queue", 55u, "none", "reset_counters_safe", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.vram_policy.evict_cooldown", "pass.moe.vram_policy", "evict_cooldown", PassId::MoeVramPolicy,
        MutabilityGranularity::G0_TokenStep, "action.moe.vram_policy.evict_cooldown", "eviction_cooldown_steps",
        ActionScope::Device, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "paged_pool_active", CommitSafepoint::StepBoundaryG0, "moe_cache_queue_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "0..100000", "step_count", true, true,
        "next_safe_epoch", "device_queue", 55u, "none", "in_place_threshold_update", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.vram_policy.max_promo_per_layer", "pass.moe.vram_policy", "max_promo_per_layer", PassId::MoeVramPolicy,
        MutabilityGranularity::G0_TokenStep, "action.moe.vram_policy.max_promo_per_layer", "per_layer_promotion_cap",
        ActionScope::Layer, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "paged_pool_active", CommitSafepoint::StepBoundaryG0, "moe_cache_queue_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "0..64", "count", true, true,
        "next_safe_epoch", "layer_queue", 55u, "none", "in_place_threshold_update", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.vram_policy.promo_grace", "pass.moe.vram_policy", "promo_grace", PassId::MoeVramPolicy,
        MutabilityGranularity::G0_TokenStep, "action.moe.vram_policy.promo_grace", "promotion_grace_window",
        ActionScope::Device, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "paged_pool_active", CommitSafepoint::StepBoundaryG0, "moe_cache_queue_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "0..100000", "step_count", true, true,
        "next_safe_epoch", "device_queue", 55u, "none", "in_place_threshold_update", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.vram_policy.promo_hysteresis", "pass.moe.vram_policy", "promo_hysteresis", PassId::MoeVramPolicy,
        MutabilityGranularity::G0_TokenStep, "action.moe.vram_policy.promo_hysteresis", "promotion_hysteresis_threshold",
        ActionScope::Device, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "paged_pool_active", CommitSafepoint::StepBoundaryG0, "moe_cache_queue_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "0..1024", "count", true, true,
        "next_safe_epoch", "device_queue", 55u, "none", "in_place_threshold_update", true,
        "hot_switch_field_not_whitelisted"));
    {
        auto pref = make_static_pass_field(
            "pass.moe.vram_policy.prefetch", "pass.moe.vram_policy", "prefetch", PassId::MoeVramPolicy,
            MutabilityGranularity::G4_ContextReload, "compat.moe.vram_policy.prefetch", "deprecated_prefetch_alias",
            ActionScope::Instance, "RuntimeConfig", "none",
            "none", "bool(deprecated_warn_ignore)", "none", "deprecated_noop", "deprecated_warn_ignore");
        pref.role = FieldBindingRole::CompatAlias;
        specs.push_back(pref);
    }
    specs.push_back(make_static_pass_field(
        "pass.moe.vram_policy.hs_warmer", "pass.moe.vram_policy", "hs_warmer", PassId::MoeVramPolicy,
        MutabilityGranularity::G4_ContextReload, "static.moe.vram_policy.hs_warmer", "hs_background_warmer",
        ActionScope::Pool, "HeteroExperts", "host_hs_pool_and_manual_opt_in",
        "host_hs_warmer_thread", "off|on|auto|sync", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.vram_policy.hotspot_profile", "pass.moe.vram_policy", "hotspot_profile", PassId::MoeVramPolicy,
        MutabilityGranularity::G4_ContextReload, "static.moe.vram_policy.hotspot_profile", "offline_hotspot_profile_path",
        ActionScope::Instance, "HotspotProfile", "model_identity_match",
        "initial_cs_preload_order", "path", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.vram_policy.hotspot_prefill_vram", "pass.moe.vram_policy", "hotspot_prefill_vram", PassId::MoeVramPolicy,
        MutabilityGranularity::G4_ContextReload, "static.moe.vram_policy.hotspot_prefill_vram", "hotspot_initial_vram_fill",
        ActionScope::Device, "HeteroExperts", "hotspot_profile_loaded",
        "initial_cs_preload", "bool", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.moe.vram_policy.prefill_protect_decode_hot", "pass.moe.vram_policy", "prefill_protect_decode_hot", PassId::MoeVramPolicy,
        MutabilityGranularity::G4_ContextReload, "static.moe.vram_policy.prefill_protect_decode_hot", "prefill_decode_hot_protection",
        ActionScope::Device, "HeteroExperts", "freq_2q_paged_pool_active",
        "freq_2q_protected_pool", "bool", "none", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 7. moe.cold_cpu (5 fields: G0=1, G1=2, G4=2)
    // -------------------------------------------------------------------------
    specs.push_back(make_runtime_pass_field(
        "pass.moe.cold_cpu.mode", "pass.moe.cold_cpu", "mode", PassId::MoeColdCpu,
        MutabilityGranularity::G1_StepDualGraph, "action.moe.cold_cpu.mode", "cold_cpu_offload_dual_path",
        ActionScope::Step, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "strict_exact_and_dual_path_reserved", CommitSafepoint::StepDualGraphG1, "moe_cold_dual_graph_g1",
        true, true, false, false, true, true, "pre_reserved_cpu_merge_scratch", false,
        kInternalRuntimeSources, false, "auto|on|off", "tri_mode", true, true,
        "next_step_graph_boundary", "step_batch", 45u, "fp32_merge_tolerance_checked",
        "switch_pre_reserved_graph_branch", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_static_pass_field(
        "pass.moe.cold_cpu.threads", "pass.moe.cold_cpu", "threads", PassId::MoeColdCpu,
        MutabilityGranularity::G4_ContextReload, "static.moe.cold_cpu.threads", "cold_cpu_worker_pool_size",
        ActionScope::Instance, "HeteroExperts", "cpu_thread_budget",
        "worker_thread_pool", "0..64", "none", "context_recreate_g4"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.cold_cpu.spec_cold_cpu", "pass.moe.cold_cpu", "spec_cold_cpu", PassId::MoeColdCpu,
        MutabilityGranularity::G1_StepDualGraph, "action.moe.cold_cpu.spec_cold_cpu", "spec_verify_cold_cpu_route",
        ActionScope::Step, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "spec_active_and_dual_path_reserved", CommitSafepoint::StepDualGraphG1, "moe_cold_dual_graph_g1",
        true, true, false, true, true, true, "pre_reserved_cpu_merge_scratch", false,
        kInternalRuntimeSources, false, "auto|on|off", "tri_mode", true, true,
        "next_step_graph_boundary", "step_batch", 46u, "fp32_merge_tolerance_checked",
        "switch_pre_reserved_graph_branch", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.cold_cpu.hs_cost_route", "pass.moe.cold_cpu", "hs_cost_route", PassId::MoeColdCpu,
        MutabilityGranularity::G0_TokenStep, "action.moe.cold_cpu.hs_cost_route", "hs_vs_cpu_cost_router",
        ActionScope::Step, "HeteroExperts", RuntimeControlEventKind::SafeEpochStep,
        "cold_cpu_and_hs_active", CommitSafepoint::StepBoundaryG0, "moe_cold_route_g0",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "auto|on|off", "tri_mode", true, true,
        "next_safe_epoch", "step_route", 47u, "none", "in_place_route_threshold", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_static_pass_field(
        "pass.moe.cold_cpu.nvme_async_path", "pass.moe.cold_cpu", "nvme_async_path", PassId::MoeColdCpu,
        MutabilityGranularity::G4_ContextReload, "static.moe.cold_cpu.nvme_async_path", "cold_storage_async_reader",
        ActionScope::Instance, "HeteroExperts", "io_engine_and_storage_caps",
        "async_reader_queue", "auto|on|off|workers|uring_async|uring_legacy", "none", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 8. moe.async_pipeline (9 fields: G1=2, G2=3, G4=3, G6=1)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.moe.async_pipeline.overlap", "pass.moe.async_pipeline", "overlap", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G4_ContextReload, "static.moe.async_pipeline.overlap", "async_overlap_master_reserve",
        ActionScope::Device, "HeteroExperts", "backend_async_caps_and_staging_budget",
        "pinned_ring_and_transfer_stream", "auto|on|off", "none", "context_recreate_g4"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.async_pipeline.h2d", "pass.moe.async_pipeline", "h2d", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G1_StepDualGraph, "action.moe.async_pipeline.h2d", "async_h2d_transfer_branch",
        ActionScope::Device, "DeviceBackend", RuntimeControlEventKind::AsyncTransferPressure,
        "backend_async_h2d_cap_and_reserved_staging", CommitSafepoint::StepDualGraphG1, "moe_async_dual_branch_g1",
        true, true, true, false, true, true, "pre_reserved_pinned_staging_ring", false,
        kInternalRuntimeSources, false, "auto|on|off", "tri_mode", true, true,
        "wait_producer_consumer_events_or_fallback", "step_transfer", 40u, "bitexact_weight_upload",
        "drain_events_forbid_unsafe_capture_and_premature_free", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.async_pipeline.dual_branch", "pass.moe.async_pipeline", "dual_branch", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G1_StepDualGraph, "action.moe.async_pipeline.dual_branch", "hit_miss_dual_branch_select",
        ActionScope::Device, "DeviceBackend", RuntimeControlEventKind::AsyncTransferPressure,
        "backend_async_h2d_cap_and_dual_branch_reserved", CommitSafepoint::StepDualGraphG1, "moe_async_dual_branch_g1",
        true, true, true, false, true, true, "pre_reserved_dual_branch_graph", false,
        kInternalRuntimeSources, false, "auto|on|off", "tri_mode", true, true,
        "defer_or_ordinary_add_fallback", "step_branch", 41u, "bitexact_or_ordinary_add_merge",
        "verify_events_capture_and_scatter_before_commit", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_static_pass_field(
        "pass.moe.async_pipeline.pinned_sync", "pass.moe.async_pipeline", "pinned_sync", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G6_BuildImmutable, "static.moe.async_pipeline.pinned_sync", "pinned_sync_abi_guard",
        ActionScope::Device, "DeviceBackend", "ext_caps_pinned_sync_abi",
        "backend_driver_abi_boundary", "bool", "prevents_async_race", "process_or_rebuild_g6"));
    specs.push_back(make_static_pass_field(
        "pass.moe.async_pipeline.pinned_hs_cap_mib", "pass.moe.async_pipeline", "pinned_hs_cap_mib", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G4_ContextReload, "static.moe.async_pipeline.pinned_hs_cap_mib", "pinned_host_staging_cap",
        ActionScope::Pool, "PinnedRing", "host_ram_and_mlock_limit",
        "pinned_host_memory_root", "auto|0..max_mib", "none", "context_recreate_g4"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.async_pipeline.vk_async_h2d_min_bytes", "pass.moe.async_pipeline", "vk_async_h2d_min_bytes", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G2_TurnBoundary, "action.moe.async_pipeline.vk_async_h2d_min_bytes", "vk_h2d_threshold_bytes",
        ActionScope::Request, "VulkanDeviceBackend", RuntimeControlEventKind::RequestBoundary,
        "vulkan_async_h2d_active", CommitSafepoint::RequestTurnBoundaryG2, "moe_async_req_g2",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "bytes>=0", "bytes", true, true,
        "next_request_boundary", "request", 60u, "none", "request_boundary_threshold", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.async_pipeline.prefill_cs_retain", "pass.moe.async_pipeline", "prefill_cs_retain", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G2_TurnBoundary, "action.moe.async_pipeline.prefill_cs_retain", "prefill_cs_retention_mode",
        ActionScope::Request, "HeteroExperts", RuntimeControlEventKind::RequestBoundary,
        "paged_pool_active", CommitSafepoint::RequestTurnBoundaryG2, "moe_async_req_g2",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "all|skip|last_token", "enum", true, true,
        "next_request_boundary", "request", 61u, "none", "request_boundary_mode", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_static_pass_field(
        "pass.moe.async_pipeline.prefill_double_buffer", "pass.moe.async_pipeline", "prefill_double_buffer", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G4_ContextReload, "static.moe.async_pipeline.prefill_double_buffer", "prefill_double_staging",
        ActionScope::Device, "HeteroExperts", "staging_budget_and_device_caps",
        "double_staging_buffer_alloc", "bool", "none", "context_recreate_g4"));
    specs.push_back(make_runtime_pass_field(
        "pass.moe.async_pipeline.prefill_coalesce_read", "pass.moe.async_pipeline", "prefill_coalesce_read", PassId::MoeAsyncPipeline,
        MutabilityGranularity::G2_TurnBoundary, "action.moe.async_pipeline.prefill_coalesce_read", "prefill_io_coalescing",
        ActionScope::Request, "HeteroExperts", RuntimeControlEventKind::RequestBoundary,
        "storage_engine_active", CommitSafepoint::RequestTurnBoundaryG2, "moe_async_req_g2",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "bool", "toggle", true, true,
        "next_request_boundary", "request", 62u, "none", "request_boundary_flag", true,
        "hot_switch_field_not_whitelisted"));

    // -------------------------------------------------------------------------
    // 9. io.storage_engine (21 fields: G5=13, G0=8)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.io_engine", "pass.io.storage_engine", "io_engine", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.io_engine", "storage_io_backend",
        ActionScope::Instance, "ExpertSource", "kernel_io_uring_caps",
        "model_file_descriptors", "pread|io_uring|auto", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.io_uring_qd", "pass.io.storage_engine", "io_uring_qd", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.io_uring_qd", "io_uring_queue_depth",
        ActionScope::Instance, "IoUringRing", "io_uring_enabled",
        "ring_submission_queue", "1..256", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.direct_io", "pass.io.storage_engine", "direct_io", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.direct_io", "o_direct_open_mode",
        ActionScope::Instance, "ExpertSource", "filesystem_o_direct_support",
        "model_fd_open_flags", "off|on|prefill|auto", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.io_uring_direct_slots", "pass.io.storage_engine", "io_uring_direct_slots", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.io_uring_direct_slots", "direct_io_ring_slots",
        ActionScope::Instance, "BatchIoUring", "direct_io_and_io_uring",
        "aligned_bounce_buffers", "0|1..32", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.prefetch_direct", "pass.io.storage_engine", "prefetch_direct", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.prefetch_direct", "prefetch_o_direct_mode",
        ActionScope::Instance, "ExpertPrefetch", "direct_io_support",
        "prefetch_fd_flags", "auto|on|off", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.aos_cache", "pass.io.storage_engine", "aos_cache", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.aos_cache", "aos_sidecar_binding",
        ActionScope::Instance, "AosSidecar", "sidecar_magic_and_source_fstat",
        "sidecar_file_mapping", "auto|auto_pack|on|off|path", "sidecar_digest_verified", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.aos_verify", "pass.io.storage_engine", "aos_verify", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.aos_verify", "aos_integrity_check_level",
        ActionScope::Instance, "AosSidecar", "aos_sidecar_present",
        "none", "off|on|auto|full", "checksum_verification", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.aos_cache_dir", "pass.io.storage_engine", "aos_cache_dir", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.aos_cache_dir", "aos_sidecar_cache_directory",
        ActionScope::Instance, "AosSidecar", "cache_dir_space_and_permissions",
        "sidecar_cache_dir", "empty|directory_path", "space_precheck_verified", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.aos_pack_scope", "pass.io.storage_engine", "aos_pack_scope", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.aos_pack_scope", "aos_autopack_layer_scope",
        ActionScope::Instance, "AosSidecar", "aos_autopack_enabled",
        "sidecar_packed_layers", "all_moe|paged_only", "sidecar_digest_verified", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.aos_pack_min_free_bytes", "pass.io.storage_engine", "aos_pack_min_free_bytes", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.aos_pack_min_free_bytes", "aos_autopack_space_margin",
        ActionScope::Instance, "AosSidecar", "statvfs_free_space",
        "none", "byte_size>=0", "space_precheck_verified", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.nonexpert_pack", "pass.io.storage_engine", "nonexpert_pack", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.nonexpert_pack", "nonexpert_packed_source",
        ActionScope::Instance, "ModelHandle", "model_file_open",
        "model_nonexpert_backing", "path|auto|on|off", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.nonexpert_pack_madv_seq", "pass.io.storage_engine", "nonexpert_pack_madv_seq", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.nonexpert_pack_madv_seq", "nonexpert_madvise_seq",
        ActionScope::Instance, "ModelHandle", "mmap_enabled",
        "os_page_cache_hint", "bool", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.expert_fadv_dontneed", "pass.io.storage_engine", "expert_fadv_dontneed", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.expert_fadv_dontneed", "expert_fadvise_dontneed",
        ActionScope::Instance, "ExpertSource", "model_fd_open",
        "os_page_cache_evict_hint", "bool", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.expert_fadv_random", "pass.io.storage_engine", "expert_fadv_random", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.expert_fadv_random", "expert_fadvise_random",
        ActionScope::Instance, "ExpertSource", "model_fd_open",
        "os_readahead_disable", "bool", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.io_threads", "pass.io.storage_engine", "io_threads", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.io_threads", "storage_worker_threads",
        ActionScope::Instance, "ExpertPrefetch", "host_cpu_count",
        "io_worker_thread_pool", "0..16", "none", "model_reload_g5"));
    specs.push_back(make_static_pass_field(
        "pass.io.storage_engine.p0_io_threads", "pass.io.storage_engine", "p0_io_threads", PassId::IoStorageEngine,
        MutabilityGranularity::G5_ModelReload, "static.io.storage_engine.p0_io_threads", "p0_priority_io_threads",
        ActionScope::Instance, "ExpertPrefetch", "host_cpu_count",
        "p0_io_worker_pool", "1..8", "none", "model_reload_g5"));
    for (const auto & io_g0 : std::array<std::pair<std::string_view, std::string_view>, 8>{{
             {"p0_coalesce_min", "0..1024"},
             {"p0_coalesce_us", "0..1000000"},
             {"p0_max_rounds", "1..16"},
             {"p0_pause_p2", "bool"},
             {"p0_tail_wait_us", "0..1000000"},
             {"p2_cancel_roles", "bool"},
             {"p2_role_ready", "bool"},
             {"sched_d21", "bool"},
         }}) {
        // Stable static storage via switch so string_views never dangle.
        std::string_view qf{}, aid{};
        if (io_g0.first == "p0_coalesce_min") { qf = "pass.io.storage_engine.p0_coalesce_min"; aid = "action.io.storage_engine.p0_coalesce_min"; }
        else if (io_g0.first == "p0_coalesce_us") { qf = "pass.io.storage_engine.p0_coalesce_us"; aid = "action.io.storage_engine.p0_coalesce_us"; }
        else if (io_g0.first == "p0_max_rounds") { qf = "pass.io.storage_engine.p0_max_rounds"; aid = "action.io.storage_engine.p0_max_rounds"; }
        else if (io_g0.first == "p0_pause_p2") { qf = "pass.io.storage_engine.p0_pause_p2"; aid = "action.io.storage_engine.p0_pause_p2"; }
        else if (io_g0.first == "p0_tail_wait_us") { qf = "pass.io.storage_engine.p0_tail_wait_us"; aid = "action.io.storage_engine.p0_tail_wait_us"; }
        else if (io_g0.first == "p2_cancel_roles") { qf = "pass.io.storage_engine.p2_cancel_roles"; aid = "action.io.storage_engine.p2_cancel_roles"; }
        else if (io_g0.first == "p2_role_ready") { qf = "pass.io.storage_engine.p2_role_ready"; aid = "action.io.storage_engine.p2_role_ready"; }
        else { qf = "pass.io.storage_engine.sched_d21"; aid = "action.io.storage_engine.sched_d21"; }
        specs.push_back(make_runtime_pass_field(
            qf, "pass.io.storage_engine", io_g0.first, PassId::IoStorageEngine,
            MutabilityGranularity::G0_TokenStep, aid, "io_queue_scheduling_knob",
            ActionScope::Instance, "ExpertPrefetch", RuntimeControlEventKind::SafeEpochStep,
            "io_queue_initialized", CommitSafepoint::StepBoundaryG0, "io_queue_sched_g0",
            false, true, true, false, false, true, "none", false,
            kInternalRuntimeSources, false, io_g0.second, "bounded_knob", true, true,
            "wait_inflight_io_completion", "io_queue", 70u, "none",
            "cancel_waits_completion_preserves_refs", true, "hot_switch_field_not_whitelisted"));
    }

    // -------------------------------------------------------------------------
    // 10. kv.tiered_m3 (11 fields: G1=2, G2=2, G4=7)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.kv.tiered_m3.sparse", "pass.kv.tiered_m3", "sparse", PassId::KvTieredM3,
        MutabilityGranularity::G4_ContextReload, "static.kv.tiered_m3.sparse", "sparse_attention_enable",
        ActionScope::Instance, "KvPagedPool", "kv_geometry_and_precision_tier",
        "context_kv_tiered_pool", "bool", "sparse_page_selection", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.tiered_m3.exec", "pass.kv.tiered_m3", "exec", PassId::KvTieredM3,
        MutabilityGranularity::G4_ContextReload, "static.kv.tiered_m3.exec", "tiered_kv_exec_path",
        ActionScope::Device, "KvPagedPool", "backend_kv_rows_ext_cap",
        "context_kv_scratch_layout", "auto|ext_rows|scratch_gather", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.tiered_m3.page_tokens", "pass.kv.tiered_m3", "page_tokens", PassId::KvTieredM3,
        MutabilityGranularity::G4_ContextReload, "static.kv.tiered_m3.page_tokens", "kv_page_granularity",
        ActionScope::Pool, "KvPagedPool", "kv_row_align_gcd",
        "context_kv_page_layout", "16..256", "none", "context_recreate_g4"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.tiered_m3.sink_pages", "pass.kv.tiered_m3", "sink_pages", PassId::KvTieredM3,
        MutabilityGranularity::G2_TurnBoundary, "action.kv.tiered_m3.sink_pages", "sink_window_pages",
        ActionScope::Request, "KvPagedPool", RuntimeControlEventKind::RequestBoundary,
        "tiered_m3_active", CommitSafepoint::RequestTurnBoundaryG2, "kv_m3_req_g2",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "0..64", "pages", true, true,
        "next_request_boundary", "request", 65u, "sparse_sink_retention",
        "apply_at_request_boundary", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.tiered_m3.recent_pages", "pass.kv.tiered_m3", "recent_pages", PassId::KvTieredM3,
        MutabilityGranularity::G2_TurnBoundary, "action.kv.tiered_m3.recent_pages", "recent_window_pages",
        ActionScope::Request, "KvPagedPool", RuntimeControlEventKind::RequestBoundary,
        "tiered_m3_active", CommitSafepoint::RequestTurnBoundaryG2, "kv_m3_req_g2",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "1..256", "pages", true, true,
        "next_request_boundary", "request", 66u, "sparse_recent_retention",
        "apply_at_request_boundary", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.tiered_m3.topk_pages", "pass.kv.tiered_m3", "topk_pages", PassId::KvTieredM3,
        MutabilityGranularity::G1_StepDualGraph, "action.kv.tiered_m3.topk_pages", "step_topk_page_cap",
        ActionScope::Step, "KvPagedPool", RuntimeControlEventKind::SafeEpochStep,
        "tiered_m3_reserved_scratch", CommitSafepoint::StepDualGraphG1, "kv_m3_step_bypass_g1",
        true, true, false, false, true, true, "bounded_by_reserved_scratch", false,
        kInternalRuntimeSources, false, "1..4096", "pages", true, true,
        "next_step_graph_boundary", "step", 50u, "sparse_recall_tradeoff",
        "clamped_to_reserved_hot_scratch", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.tiered_m3.bypass_tokens", "pass.kv.tiered_m3", "bypass_tokens", PassId::KvTieredM3,
        MutabilityGranularity::G1_StepDualGraph, "action.kv.tiered_m3.bypass_tokens", "short_ctx_dense_bypass",
        ActionScope::Step, "KvPagedPool", RuntimeControlEventKind::SafeEpochStep,
        "tiered_m3_dual_path_reserved", CommitSafepoint::StepDualGraphG1, "kv_m3_step_bypass_g1",
        true, false, false, false, true, true, "pre_reserved_dense_or_sparse_graph", false,
        kInternalRuntimeSources, false, "0..262144", "tokens", true, true,
        "next_step_graph_boundary", "step", 51u, "exact_below_threshold",
        "switch_pre_reserved_graph_branch", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_static_pass_field(
        "pass.kv.tiered_m3.hot_pages", "pass.kv.tiered_m3", "hot_pages", PassId::KvTieredM3,
        MutabilityGranularity::G4_ContextReload, "static.kv.tiered_m3.hot_pages", "hot_page_pool_capacity",
        ActionScope::Pool, "KvPagedPool", "vram_kv_budget",
        "context_hot_kv_pool", "auto|0..16384", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.tiered_m3.cold_dtype", "pass.kv.tiered_m3", "cold_dtype", PassId::KvTieredM3,
        MutabilityGranularity::G4_ContextReload, "static.kv.tiered_m3.cold_dtype", "cold_kv_quant_dtype",
        ActionScope::Pool, "KvPagedPool", "precision_tier_and_kv_align",
        "context_cold_kv_pool", "off|q4_0|q3_k|q3_ppr|q2_ppr", "cold_kv_quant_precision", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.tiered_m3.summary_dtype", "pass.kv.tiered_m3", "summary_dtype", PassId::KvTieredM3,
        MutabilityGranularity::G4_ContextReload, "static.kv.tiered_m3.summary_dtype", "page_summary_dtype",
        ActionScope::Pool, "KvPagedPool", "tiered_m3_active",
        "context_summary_table", "f16|q8_0", "summary_scoring_precision", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.tiered_m3.pinned_scratch", "pass.kv.tiered_m3", "pinned_scratch", PassId::KvTieredM3,
        MutabilityGranularity::G4_ContextReload, "static.kv.tiered_m3.pinned_scratch", "pinned_gather_scratch",
        ActionScope::Pool, "KvPagedPool", "host_pinned_budget",
        "context_pinned_kv_scratch", "bool", "none", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 11. kv.warm_cache (3 fields: all G4)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.kv.warm_cache.pages", "pass.kv.warm_cache", "pages", PassId::KvWarmCache,
        MutabilityGranularity::G4_ContextReload, "static.kv.warm_cache.pages", "gpu_warm_cache_capacity",
        ActionScope::Pool, "KvPagedPool", "kv_cold_pool_l3_l4_active",
        "context_warm_kv_pool", "auto|off|0..1024", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.warm_cache.lag1", "pass.kv.warm_cache", "lag1", PassId::KvWarmCache,
        MutabilityGranularity::G4_ContextReload, "static.kv.warm_cache.lag1", "lag1_warm_prefetch",
        ActionScope::Instance, "KvPagedPool", "warm_cache_active",
        "none", "bool", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.warm_cache.dtype", "pass.kv.warm_cache", "dtype", PassId::KvWarmCache,
        MutabilityGranularity::G4_ContextReload, "static.kv.warm_cache.dtype", "warm_cache_storage_dtype",
        ActionScope::Pool, "KvPagedPool", "ext_caps_kv_quant_warm",
        "context_warm_kv_dtype", "auto|f16|q8_0|quant_ext", "warm_cache_quant_contract", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 12. kv.disk_spill (6 fields: G2=3, G4=3)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.kv.disk_spill.dir", "pass.kv.disk_spill", "dir", PassId::KvDiskSpill,
        MutabilityGranularity::G4_ContextReload, "static.kv.disk_spill.dir", "spill_arena_directory",
        ActionScope::Instance, "KvSpillArena", "writable_directory_and_kv_mode",
        "disk_spill_backing_files", "path", "prefix_sig_verified", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.disk_spill.budget", "pass.kv.disk_spill", "budget", PassId::KvDiskSpill,
        MutabilityGranularity::G4_ContextReload, "static.kv.disk_spill.budget", "spill_disk_quota",
        ActionScope::Pool, "KvSpillArena", "spill_dir_configured",
        "disk_spill_quota", "16MiB..4TiB", "none", "context_recreate_g4"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.disk_spill.coalesce_mib", "pass.kv.disk_spill", "coalesce_mib", PassId::KvDiskSpill,
        MutabilityGranularity::G2_TurnBoundary, "action.kv.disk_spill.coalesce_mib", "spill_write_coalesce_cap",
        ActionScope::Request, "KvSpillArena", RuntimeControlEventKind::RequestBoundary,
        "spill_arena_active", CommitSafepoint::RequestTurnBoundaryG2, "kv_spill_req_g2",
        false, true, true, false, false, true, "bounded_by_spill_quota", false,
        kInternalRuntimeSources, false, "1..4096", "MiB", true, true,
        "next_request_boundary_after_io", "request", 68u, "none",
        "drain_inflight_spill_io", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.disk_spill.min_tokens", "pass.kv.disk_spill", "min_tokens", PassId::KvDiskSpill,
        MutabilityGranularity::G2_TurnBoundary, "action.kv.disk_spill.min_tokens", "prefix_spill_min_tokens",
        ActionScope::Request, "KvPrefixIndex", RuntimeControlEventKind::RequestBoundary,
        "spill_arena_active", CommitSafepoint::RequestTurnBoundaryG2, "kv_spill_req_g2",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "1..1048576", "tokens", true, true,
        "next_request_boundary", "request", 69u, "none",
        "apply_to_new_prefix_saves", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.disk_spill.flush_on_exit", "pass.kv.disk_spill", "flush_on_exit", PassId::KvDiskSpill,
        MutabilityGranularity::G2_TurnBoundary, "action.kv.disk_spill.flush_on_exit", "prefix_cache_exit_flush",
        ActionScope::Instance, "KvSpillArena", RuntimeControlEventKind::RequestBoundary,
        "spill_arena_active", CommitSafepoint::RequestTurnBoundaryG2, "kv_spill_req_g2",
        false, true, false, false, false, true, "disk_prefix_index", false,
        kInternalRuntimeSources, false, "bool", "toggle", true, true,
        "before_context_destroy", "instance", 70u, "none",
        "flush_after_inflight_io", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_static_pass_field(
        "pass.kv.disk_spill.direct_io", "pass.kv.disk_spill", "direct_io", PassId::KvDiskSpill,
        MutabilityGranularity::G4_ContextReload, "static.kv.disk_spill.direct_io", "spill_o_direct_mode",
        ActionScope::Instance, "KvSpillArena", "filesystem_o_direct_support",
        "spill_fd_open_flags", "auto|on|off", "none", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 13. kv.streaming_qsa (4 fields: all G4)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.kv.streaming_qsa.mode", "pass.kv.streaming_qsa", "mode", PassId::KvStreamingQsa,
        MutabilityGranularity::G4_ContextReload, "static.kv.streaming_qsa.mode", "native_qsa_streaming_enable",
        ActionScope::Instance, "KvStreamingPool", "native_sparse_qsa_model_traits",
        "context_streaming_kv_pool", "auto|on|off", "native_qsa_eviction_contract", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.streaming_qsa.cs_ratio", "pass.kv.streaming_qsa", "cs_ratio", PassId::KvStreamingQsa,
        MutabilityGranularity::G4_ContextReload, "static.kv.streaming_qsa.cs_ratio", "streaming_cs_ratio",
        ActionScope::Pool, "KvStreamingPool", "n_ctx_and_vram_budget",
        "context_streaming_cs_slots", "(0.0,1.0]", "native_qsa_cs_retention", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.streaming_qsa.cs_tokens", "pass.kv.streaming_qsa", "cs_tokens", PassId::KvStreamingQsa,
        MutabilityGranularity::G4_ContextReload, "static.kv.streaming_qsa.cs_tokens", "streaming_cs_token_slots",
        ActionScope::Pool, "KvStreamingPool", "n_ctx_and_vram_budget",
        "context_streaming_cs_slots", "auto|0..u32max", "native_qsa_cs_retention", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.streaming_qsa.granularity", "pass.kv.streaming_qsa", "granularity", PassId::KvStreamingQsa,
        MutabilityGranularity::G4_ContextReload, "static.kv.streaming_qsa.granularity", "streaming_page_granularity",
        ActionScope::Pool, "KvStreamingPool", "qsa_compress_ratio",
        "context_streaming_page_size", "low|medium|high", "none", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 14. kv.elastic_tail (6 fields: G2=3, G3=1, G4=2)
    // -------------------------------------------------------------------------
    specs.push_back(make_runtime_pass_field(
        "pass.kv.elastic_tail.borrow", "pass.kv.elastic_tail", "borrow", PassId::KvElasticTail,
        MutabilityGranularity::G3_SlotIdle, "action.kv.elastic_tail.borrow", "elastic_tail_range_transfer",
        ActionScope::PageRange, "ElasticKvTail", RuntimeControlEventKind::SlotIdle,
        "range_idle_no_readers_writers_io_async_refs_fenced", CommitSafepoint::SlotIdlePageRangeG3, "kv_elastic_page_range_g3",
        false, true, true, false, true, true, "donor_borrower_tail_page_range", true,
        kInternalRuntimeSources, false, "auto|on|off", "one_slice_per_step", true, true,
        "defer_until_range_idle_and_fenced", "page_range", 35u, "exact_kv_bytes_conserved",
        "atomic_owner_gen_quota_update_or_zero_mutation", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_static_pass_field(
        "pass.kv.elastic_tail.floor_pct", "pass.kv.elastic_tail", "floor_pct", PassId::KvElasticTail,
        MutabilityGranularity::G4_ContextReload, "static.kv.elastic_tail.floor_pct", "elastic_fixed_floor_pct",
        ActionScope::Pool, "ElasticKvTail", "cs_and_kv_pool_budgets",
        "fixed_vs_borrowable_partition", "5..95", "none", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.kv.elastic_tail.step_pct", "pass.kv.elastic_tail", "step_pct", PassId::KvElasticTail,
        MutabilityGranularity::G4_ContextReload, "static.kv.elastic_tail.step_pct", "elastic_slice_step_pct",
        ActionScope::Pool, "ElasticKvTail", "elastic_tail_enabled",
        "slice_granularity", "1..50", "none", "context_recreate_g4"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.elastic_tail.headroom_pct", "pass.kv.elastic_tail", "headroom_pct", PassId::KvElasticTail,
        MutabilityGranularity::G2_TurnBoundary, "action.kv.elastic_tail.headroom_pct", "elastic_borrow_headroom",
        ActionScope::Request, "ElasticKvTail", RuntimeControlEventKind::RequestBoundary,
        "elastic_tail_active", CommitSafepoint::RequestTurnBoundaryG2, "kv_elastic_req_g2",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "0..50", "pct", true, true,
        "next_request_boundary", "request", 60u, "none", "threshold_only", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.elastic_tail.reclaim_hyst_pct", "pass.kv.elastic_tail", "reclaim_hyst_pct", PassId::KvElasticTail,
        MutabilityGranularity::G2_TurnBoundary, "action.kv.elastic_tail.reclaim_hyst_pct", "elastic_reclaim_hysteresis",
        ActionScope::Request, "ElasticKvTail", RuntimeControlEventKind::RequestBoundary,
        "elastic_tail_active", CommitSafepoint::RequestTurnBoundaryG2, "kv_elastic_req_g2",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "1..80", "pct", true, true,
        "next_request_boundary", "request", 61u, "none", "threshold_only", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.kv.elastic_tail.reclaim_hold_ms", "pass.kv.elastic_tail", "reclaim_hold_ms", PassId::KvElasticTail,
        MutabilityGranularity::G2_TurnBoundary, "action.kv.elastic_tail.reclaim_hold_ms", "elastic_reclaim_hold_window",
        ActionScope::Request, "ElasticKvTail", RuntimeControlEventKind::RequestBoundary,
        "elastic_tail_active", CommitSafepoint::RequestTurnBoundaryG2, "kv_elastic_req_g2",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "0..600000", "ms", true, true,
        "next_request_boundary", "request", 62u, "none", "threshold_only", true,
        "hot_switch_field_not_whitelisted"));

    // -------------------------------------------------------------------------
    // 15. spec.auto_select (3 fields: all G4)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.spec.auto_select.mode", "pass.spec.auto_select", "mode", PassId::SpecAutoSelect,
        MutabilityGranularity::G4_ContextReload, "static.spec.auto_select.mode", "speculative_enable_mode",
        ActionScope::Instance, "PlanSession", "draft_budget_and_recurrent_rollback_caps",
        "draft_model_and_kv_roots", "auto|on|off", "lossless_spec_verification", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.spec.auto_select.strategy", "pass.spec.auto_select", "strategy", PassId::SpecAutoSelect,
        MutabilityGranularity::G4_ContextReload, "static.spec.auto_select.strategy", "speculative_draft_identity",
        ActionScope::Instance, "PlanSession", "mtp_or_external_draft_verified",
        "draft_model_identity_immutable", "auto|chained_mtp|draft-mtp|ngram-mod|external",
        "lossless_spec_verification", "context_recreate_g4_identity_immutable"));
    specs.push_back(make_static_pass_field(
        "pass.spec.auto_select.internal_auto_draft", "pass.spec.auto_select", "internal_auto_draft", PassId::SpecAutoSelect,
        MutabilityGranularity::G4_ContextReload, "static.spec.auto_select.internal_auto_draft", "internal_draft_path_bridge",
        ActionScope::Instance, "PlanSession", "resolved_draft_path",
        "draft_model_root", "path(internal_only)", "none", "context_recreate_g4", "internal_engine_bridge"));

    // -------------------------------------------------------------------------
    // 16. spec.runtime_control (5 fields: all G0; ONLY concurrency_gate is external writable)
    // -------------------------------------------------------------------------
    specs.push_back(make_runtime_pass_field(
        "pass.spec.runtime_control.adaptive_d", "pass.spec.runtime_control", "adaptive_d", PassId::SpecRuntimeControl,
        MutabilityGranularity::G0_TokenStep, "action.spec.runtime_control.adaptive_d", "adaptive_draft_length_ctrl",
        ActionScope::Slot, "SpecAdaptiveDraft", RuntimeControlEventKind::SafeEpochStep,
        "spec_runtime_control_active", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, false, true, false, true, "none", false,
        kInternalRuntimeSources, false, "auto|on|off", "tri_mode", true, true,
        "next_safe_epoch", "slot_step", 20u, "lossless_spec_verify",
        "preserves_inflight_draft_and_replay", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.spec.runtime_control.concurrency_gate", "pass.spec.runtime_control", "concurrency_gate", PassId::SpecRuntimeControl,
        MutabilityGranularity::G0_TokenStep, "action.spec.runtime_control.concurrency_gate", "spec_concurrency_gate",
        ActionScope::Instance, "HotSwitchController", RuntimeControlEventKind::SafeEpochStep,
        "spec_runtime_control_active_and_safepoint_idle", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, false, true, false, true, "none", false,
        kExternalWhitelistSources, true, "auto|on|off", "tri_mode", true, true,
        "next_safe_epoch_or_timeout_cancel", "instance_step", 10u, "lossless_spec_verify",
        "preserves_inflight_draft_replay_and_draft_identity", true, "hot_switch_pass_inactive",
        "runtime_writable_whitelist_target"));
    specs.push_back(make_runtime_pass_field(
        "pass.spec.runtime_control.adaptive_policy", "pass.spec.runtime_control", "adaptive_policy", PassId::SpecRuntimeControl,
        MutabilityGranularity::G0_TokenStep, "action.spec.runtime_control.adaptive_policy", "adaptive_draft_policy_fn",
        ActionScope::Slot, "SpecAdaptiveDraft", RuntimeControlEventKind::SafeEpochStep,
        "spec_runtime_control_active", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, false, false, false, true, "none", false,
        kInternalRuntimeSources, false, "rel_acc|legacy_bytes|exposed_ratio", "enum", true, true,
        "next_safe_epoch", "slot_step", 25u, "lossless_spec_verify",
        "in_place_policy_selector", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.spec.runtime_control.sleep_mode", "pass.spec.runtime_control", "sleep_mode", PassId::SpecRuntimeControl,
        MutabilityGranularity::G0_TokenStep, "action.spec.runtime_control.sleep_mode", "spec_sleep_backoff_ctrl",
        ActionScope::Slot, "SpecAdaptiveDraft", RuntimeControlEventKind::SafeEpochStep,
        "spec_runtime_control_active", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, false, true, false, true, "none", false,
        kInternalRuntimeSources, false, "auto|on|off", "tri_mode", true, true,
        "next_safe_epoch", "slot_step", 26u, "lossless_spec_verify",
        "preserves_inflight_draft", true, "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.spec.runtime_control.adaptive_cap_d", "pass.spec.runtime_control", "adaptive_cap_d", PassId::SpecRuntimeControl,
        MutabilityGranularity::G0_TokenStep, "action.spec.runtime_control.adaptive_cap_d", "adaptive_draft_max_cap",
        ActionScope::Slot, "SpecAdaptiveDraft", RuntimeControlEventKind::SafeEpochStep,
        "spec_runtime_control_active_and_recurrent_max_reject", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, false, true, false, true, "none", false,
        kInternalRuntimeSources, false, "0..15", "draft_tokens", true, true,
        "next_safe_epoch", "slot_step", 22u, "lossless_spec_verify",
        "clamped_by_recurrent_max_reject_depth", true, "hot_switch_field_not_whitelisted"));

    // -------------------------------------------------------------------------
    // 17. sched.slot_batching (7 fields: G0=6, G4=1; ONLY mixed_prefill_cap is external writable)
    // -------------------------------------------------------------------------
    specs.push_back(make_runtime_pass_field(
        "pass.sched.slot_batching.expert_aware", "pass.sched.slot_batching", "expert_aware", PassId::SchedSlotBatching,
        MutabilityGranularity::G0_TokenStep, "action.sched.slot_batching.expert_aware", "expert_affinity_slot_grouping",
        ActionScope::Step, "SlotMicrobatchSched", RuntimeControlEventKind::SafeEpochStep,
        "multi_slot_non_multimodal", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "auto|on|off", "tri_mode", true, true,
        "next_safe_epoch", "step_batch", 30u, "none", "preserves_slot_fairness_age", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.sched.slot_batching.mixed_prefill_cap", "pass.sched.slot_batching", "mixed_prefill_cap", PassId::SchedSlotBatching,
        MutabilityGranularity::G0_TokenStep, "action.sched.slot_batching.mixed_prefill_cap", "mixed_batch_prefill_throttle",
        ActionScope::Instance, "HotSwitchController", RuntimeControlEventKind::SafeEpochStep,
        "multi_slot_non_multimodal_and_hardware_ubatch_clamp", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, true, false, false, true, "none", false,
        kExternalWhitelistSources, true, "auto|off|0..1048576(<=effective_max_ubatch)", "tokens", true, true,
        "next_safe_epoch_or_timeout_cancel", "instance_step", 11u, "none",
        "clamped_by_startup_effective_max_ubatch", true, "hot_switch_pass_inactive",
        "runtime_writable_whitelist_target"));
    specs.push_back(make_static_pass_field(
        "pass.sched.slot_batching.mixed_prefill_cap_tighten_only", "pass.sched.slot_batching", "mixed_prefill_cap_tighten_only", PassId::SchedSlotBatching,
        MutabilityGranularity::G4_ContextReload, "static.sched.slot_batching.mixed_prefill_cap_tighten_only", "mixed_cap_tighten_only_invariant",
        ActionScope::Instance, "HotSwitchController", "multi_slot_scheduler_init",
        "none", "bool", "none", "context_recreate_g4"));
    specs.push_back(make_runtime_pass_field(
        "pass.sched.slot_batching.max_decode_batch", "pass.sched.slot_batching", "max_decode_batch", PassId::SchedSlotBatching,
        MutabilityGranularity::G0_TokenStep, "action.sched.slot_batching.max_decode_batch", "decode_microbatch_cap",
        ActionScope::Step, "SlotMicrobatchSched", RuntimeControlEventKind::SafeEpochStep,
        "multi_slot_active", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "1..16", "slots", true, true,
        "next_safe_epoch", "step_batch", 31u, "none", "in_place_bound", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.sched.slot_batching.cluster_quantum", "pass.sched.slot_batching", "cluster_quantum", PassId::SchedSlotBatching,
        MutabilityGranularity::G0_TokenStep, "action.sched.slot_batching.cluster_quantum", "affinity_cluster_quantum",
        ActionScope::Step, "SlotMicrobatchSched", RuntimeControlEventKind::SafeEpochStep,
        "multi_slot_active", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "1..8", "steps", true, true,
        "next_safe_epoch", "step_batch", 32u, "none", "in_place_bound", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.sched.slot_batching.max_wait", "pass.sched.slot_batching", "max_wait", PassId::SchedSlotBatching,
        MutabilityGranularity::G0_TokenStep, "action.sched.slot_batching.max_wait", "decode_fairness_max_wait",
        ActionScope::Step, "SlotMicrobatchSched", RuntimeControlEventKind::SafeEpochStep,
        "multi_slot_active", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "1..16", "steps", true, true,
        "next_safe_epoch", "step_batch", 33u, "none", "in_place_fairness_bound", true,
        "hot_switch_field_not_whitelisted"));
    specs.push_back(make_runtime_pass_field(
        "pass.sched.slot_batching.max_prefill_wait", "pass.sched.slot_batching", "max_prefill_wait", PassId::SchedSlotBatching,
        MutabilityGranularity::G0_TokenStep, "action.sched.slot_batching.max_prefill_wait", "prefill_fairness_max_wait",
        ActionScope::Step, "SlotMicrobatchSched", RuntimeControlEventKind::SafeEpochStep,
        "multi_slot_active", CommitSafepoint::StepBoundaryG0, "step_control_g0",
        false, false, true, false, false, true, "none", false,
        kInternalRuntimeSources, false, "1..16", "steps", true, true,
        "next_safe_epoch", "step_batch", 34u, "none", "in_place_fairness_bound", true,
        "hot_switch_field_not_whitelisted"));

    // -------------------------------------------------------------------------
    // 17b. backend.kernel_tuning (3 fields: all G4, manual-only, never runtime-whitelisted)
    // -------------------------------------------------------------------------
    specs.push_back(make_static_pass_field(
        "pass.backend.kernel_tuning.hip_rdna3_mmvq_mode", "pass.backend.kernel_tuning", "hip_rdna3_mmvq_mode",
        PassId::BackendKernelTuning, MutabilityGranularity::G4_ContextReload,
        "static.backend.kernel_tuning.hip_rdna3_mmvq_mode", "hip_rdna3_mmvq_tuning_mode",
        ActionScope::Device, "DeviceBackend", "hip_rdna3_mmvq_abi2",
        "backend_kernel_dispatch", "auto|tuned|standard", "bitexact_fix_always_on", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.backend.kernel_tuning.vk_inkling2_fusion", "pass.backend.kernel_tuning", "vk_inkling2_fusion",
        PassId::BackendKernelTuning, MutabilityGranularity::G4_ContextReload,
        "static.backend.kernel_tuning.vk_inkling2_fusion", "vulkan_inkling2_fusion_mode",
        ActionScope::Device, "VulkanDeviceBackend", "vulkan_inkling2_fusion_abi2",
        "backend_graph_optimize", "auto|on|off", "fp32_fusion_parity", "context_recreate_g4"));
    specs.push_back(make_static_pass_field(
        "pass.backend.kernel_tuning.vk_mmid_small_batch", "pass.backend.kernel_tuning", "vk_mmid_small_batch",
        PassId::BackendKernelTuning, MutabilityGranularity::G4_ContextReload,
        "static.backend.kernel_tuning.vk_mmid_small_batch", "vulkan_mmid_small_batch_mode",
        ActionScope::Device, "VulkanDeviceBackend", "vulkan_mmid_small_batch_abi2",
        "backend_shader_dispatch", "auto|on|off", "bitexact_shader_switch", "context_recreate_g4"));

    // -------------------------------------------------------------------------
    // 18. Section schemas: [match] (8), [plan] (7), [telemetry] (7)
    // -------------------------------------------------------------------------
    specs.push_back(make_section_field(
        "match.arch", "match", "arch", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G5_ModelReload,
        "section.match.arch", "match_predicate_arch", ActionScope::Instance, "ConfigLoader", "gguf_arch_tag"));
    specs.push_back(make_section_field(
        "match.backend", "match", "backend", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G6_BuildImmutable,
        "section.match.backend", "match_predicate_backend", ActionScope::Instance, "ConfigLoader", "backend_kind"));
    specs.push_back(make_section_field(
        "match.topology", "match", "topology", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G6_BuildImmutable,
        "section.match.topology", "match_predicate_topology", ActionScope::Instance, "ConfigLoader", "physical_topology"));
    specs.push_back(make_section_field(
        "match.os", "match", "os", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G6_BuildImmutable,
        "section.match.os", "match_predicate_os", ActionScope::Instance, "ConfigLoader", "host_os_name"));
    specs.push_back(make_section_field(
        "match.env", "match", "env", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G4_ContextReload,
        "section.match.env", "match_predicate_env", ActionScope::Instance, "ConfigLoader", "policy_env_class"));
    specs.push_back(make_section_field(
        "match.layers", "match", "layers", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G5_ModelReload,
        "section.match.layers", "match_predicate_layers", ActionScope::Instance, "ConfigLoader", "int>=1"));
    specs.push_back(make_section_field(
        "match.experts", "match", "experts", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G5_ModelReload,
        "section.match.experts", "match_predicate_experts", ActionScope::Instance, "ConfigLoader", "int>=1"));
    specs.push_back(make_section_field(
        "match.topk", "match", "topk", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G5_ModelReload,
        "section.match.topk", "match_predicate_topk", ActionScope::Instance, "ConfigLoader", "int>=1"));

    specs.push_back(make_section_field(
        "plan.passes", "plan", "passes", FieldBindingRole::StaticBinding, MutabilityGranularity::G4_ContextReload,
        "section.plan.passes", "plan_pass_selection", ActionScope::Instance, "PlanSession", "pass_directive_list"));
    specs.push_back(make_section_field(
        "plan.auto_opt", "plan", "auto_opt", FieldBindingRole::StaticBinding, MutabilityGranularity::G4_ContextReload,
        "section.plan.auto_opt", "plan_auto_opt_switch", ActionScope::Instance, "PlanSession", "on|off"));
    specs.push_back(make_section_field(
        "plan.strict_tuning", "plan", "strict_tuning", FieldBindingRole::StaticBinding, MutabilityGranularity::G4_ContextReload,
        "section.plan.strict_tuning", "plan_strict_tuning_lock", ActionScope::Instance, "PlanSession", "bool"));
    specs.push_back(make_section_field(
        "plan.strict_exact", "plan", "strict_exact", FieldBindingRole::StaticBinding, MutabilityGranularity::G4_ContextReload,
        "section.plan.strict_exact", "plan_strict_exact_lock", ActionScope::Instance, "PlanSession", "bool"));
    specs.push_back(make_section_field(
        "plan.hot_switch_api", "plan", "hot_switch_api", FieldBindingRole::StaticBinding, MutabilityGranularity::G5_ModelReload,
        "section.plan.hot_switch_api", "plan_http_control_gate", ActionScope::Instance, "ServerHttp", "bool(default_false)"));
    specs.push_back(make_section_field(
        "plan.entry_mode", "plan", "entry_mode", FieldBindingRole::StaticBinding, MutabilityGranularity::G4_ContextReload,
        "section.plan.entry_mode", "plan_entry_mode_selector", ActionScope::Instance, "PlanSession", "auto|manual"));
    specs.push_back(make_section_field(
        "plan.entry_pass", "plan", "entry_pass", FieldBindingRole::StaticBinding, MutabilityGranularity::G4_ContextReload,
        "section.plan.entry_pass", "plan_entry_pass_selector", ActionScope::Instance, "PlanSession", "registered_entry_id"));

    specs.push_back(make_section_field(
        "telemetry.slot_pool_stats_out", "telemetry", "slot_pool_stats_out", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G4_ContextReload,
        "section.telemetry.slot_pool_stats_out", "readonly_stats_sink", ActionScope::Instance, "TelemetrySink", "path"));
    specs.push_back(make_section_field(
        "telemetry.hetero_trace_out", "telemetry", "hetero_trace_out", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G4_ContextReload,
        "section.telemetry.hetero_trace_out", "readonly_trace_sink", ActionScope::Instance, "TelemetrySink", "path"));
    specs.push_back(make_section_field(
        "telemetry.hetero_trace_roctx", "telemetry", "hetero_trace_roctx", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G5_ModelReload,
        "section.telemetry.hetero_trace_roctx", "readonly_roctx_markers", ActionScope::Instance, "TelemetrySink", "bool"));
    specs.push_back(make_section_field(
        "telemetry.stream_kv_profile", "telemetry", "stream_kv_profile", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G0_TokenStep,
        "section.telemetry.stream_kv_profile", "readonly_streaming_kv_profile", ActionScope::Instance, "TelemetrySink", "bool"));
    specs.push_back(make_section_field(
        "telemetry.hetero_stage_trace", "telemetry", "hetero_stage_trace", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G0_TokenStep,
        "section.telemetry.hetero_stage_trace", "readonly_stage_trace", ActionScope::Instance, "TelemetrySink", "bool"));
    specs.push_back(make_section_field(
        "telemetry.route_block_trace", "telemetry", "route_block_trace", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G0_TokenStep,
        "section.telemetry.route_block_trace", "readonly_route_block_trace", ActionScope::Instance, "TelemetrySink", "bool"));
    specs.push_back(make_section_field(
        "telemetry.l2_device_timing", "telemetry", "l2_device_timing", FieldBindingRole::ReadOnlyDerived, MutabilityGranularity::G0_TokenStep,
        "section.telemetry.l2_device_timing", "readonly_l2_timing", ActionScope::Instance, "TelemetrySink", "bool"));

    std::vector<FieldContractBinding> out;
    out.reserve(specs.size());
    for (const auto & s : specs) {
        out.push_back(materialize_binding(s));
    }
    return out;
}

std::uint32_t action_source_bit(ActionSource src) noexcept {
    switch (src) {
        case ActionSource::InternalAuto:   return kActionSourceInternalAuto;
        case ActionSource::LoadRule:       return kActionSourceLoadRule;
        case ActionSource::RuntimeRule:    return kActionSourceRuntimeRule;
        case ActionSource::OperatorDirect: return kActionSourceOperatorDirect;
        case ActionSource::OperatorHttp:   return kActionSourceOperatorHttp;
    }
    return kActionSourceNone;
}

} // namespace

const char * field_binding_role_name(FieldBindingRole role) noexcept {
    switch (role) {
        case FieldBindingRole::StaticBinding:         return "static_binding";
        case FieldBindingRole::RuntimeActionContract: return "runtime_action_contract";
        case FieldBindingRole::ReadOnlyDerived:       return "readonly_derived";
        case FieldBindingRole::CompatAlias:           return "compat_alias";
    }
    return "static_binding";
}

const char * action_scope_name(ActionScope scope) noexcept {
    switch (scope) {
        case ActionScope::Instance:  return "instance";
        case ActionScope::Device:    return "device";
        case ActionScope::Pool:      return "pool";
        case ActionScope::Layer:     return "layer";
        case ActionScope::PageRange: return "page_range";
        case ActionScope::Request:   return "request";
        case ActionScope::Slot:      return "slot";
        case ActionScope::Step:      return "step";
    }
    return "instance";
}

const char * action_lifecycle_phase_name(ActionLifecyclePhase phase) noexcept {
    switch (phase) {
        case ActionLifecyclePhase::BuildTime:   return "build_time";
        case ActionLifecyclePhase::ModelLoad:   return "model_load";
        case ActionLifecyclePhase::ContextInit: return "context_init";
        case ActionLifecyclePhase::RuntimeStep: return "runtime_step";
    }
    return "context_init";
}

const char * rebuild_scope_name(RebuildScope scope) noexcept {
    switch (scope) {
        case RebuildScope::None:             return "none";
        case RebuildScope::ContextG4:        return "context_g4";
        case RebuildScope::ModelG5:          return "model_g5";
        case RebuildScope::ProcessOrBuildG6: return "process_or_build_g6";
    }
    return "context_g4";
}

const char * runtime_control_event_name(RuntimeControlEventKind ev) noexcept {
    switch (ev) {
        case RuntimeControlEventKind::Unknown:               return "unknown";
        case RuntimeControlEventKind::InitNormalize:         return "init_normalize";
        case RuntimeControlEventKind::SafeEpochStep:         return "safe_epoch_step";
        case RuntimeControlEventKind::RequestBoundary:       return "request_boundary";
        case RuntimeControlEventKind::SlotIdle:              return "slot_idle";
        case RuntimeControlEventKind::AsyncTransferPressure: return "async_transfer_pressure";
        case RuntimeControlEventKind::MemoryPressure:        return "memory_pressure";
        case RuntimeControlEventKind::OperatorRequest:       return "operator_request";
        case RuntimeControlEventKind::RollbackRequest:       return "rollback_request";
    }
    return "unknown";
}

const char * commit_safepoint_name(CommitSafepoint sp) noexcept {
    switch (sp) {
        case CommitSafepoint::NoneStaticOnly:        return "none_static_only";
        case CommitSafepoint::StepBoundaryG0:        return "step_boundary_g0";
        case CommitSafepoint::StepDualGraphG1:       return "step_dual_graph_g1";
        case CommitSafepoint::RequestTurnBoundaryG2: return "request_turn_boundary_g2";
        case CommitSafepoint::SlotIdlePageRangeG3:   return "slot_idle_page_range_g3";
        case CommitSafepoint::ContextReloadG4:       return "context_reload_g4";
        case CommitSafepoint::ModelReloadG5:         return "model_reload_g5";
        case CommitSafepoint::BuildBoundaryG6:       return "build_boundary_g6";
    }
    return "none_static_only";
}

const char * action_source_name(ActionSource src) noexcept {
    switch (src) {
        case ActionSource::InternalAuto:   return "internal_auto";
        case ActionSource::LoadRule:       return "load_rule";
        case ActionSource::RuntimeRule:    return "runtime_rule";
        case ActionSource::OperatorDirect: return "operator_direct";
        case ActionSource::OperatorHttp:   return "operator_http";
    }
    return "internal_auto";
}

const std::vector<FieldContractBinding> & field_contract_bindings() {
    static const std::vector<FieldContractBinding> kBindings = build_all_field_contract_bindings();
    return kBindings;
}

const FieldContractBinding * find_field_contract(std::string_view qualified_field) noexcept {
    static const std::unordered_map<std::string_view, const FieldContractBinding *> kByField = []() {
        std::unordered_map<std::string_view, const FieldContractBinding *> m;
        const auto & all = field_contract_bindings();
        m.reserve(all.size() * 2u);
        for (const auto & b : all) {
            m.emplace(b.qualified_field, &b);
        }
        return m;
    }();
    const auto it = kByField.find(qualified_field);
    return (it != kByField.end()) ? it->second : nullptr;
}

const FieldContractBinding * find_field_contract(std::string_view table_name,
                                                 std::string_view key_name) noexcept {
    // Truly zero-allocation lookup (safe under noexcept & OOM fault injection).
    const std::size_t total = table_name.size() + 1u + key_name.size();
    if (total <= 192u) {
        char buf[192];
        std::copy(table_name.begin(), table_name.end(), buf);
        buf[table_name.size()] = '.';
        std::copy(key_name.begin(), key_name.end(), buf + table_name.size() + 1u);
        return find_field_contract(std::string_view(buf, total));
    }
    for (const auto & b : field_contract_bindings()) {
        if (b.table_name == table_name && b.key_name == key_name) {
            return &b;
        }
    }
    return nullptr;
}

const ActionContract * find_action_contract(std::string_view action_id) noexcept {
    static const std::unordered_map<std::string_view, const ActionContract *> kByAction = []() {
        std::unordered_map<std::string_view, const ActionContract *> m;
        const auto & all = field_contract_bindings();
        m.reserve(all.size() * 2u);
        for (const auto & b : all) {
            m.emplace(b.action_id, &b.contract);
        }
        return m;
    }();
    const auto it = kByAction.find(action_id);
    return (it != kByAction.end()) ? it->second : nullptr;
}

const ActionContract * find_action_contract_for_field(std::string_view qualified_field) noexcept {
    const auto * b = find_field_contract(qualified_field);
    return b ? &b->contract : nullptr;
}

bool is_runtime_whitelisted_field(std::string_view qualified_field) noexcept {
    const auto * c = find_action_contract_for_field(qualified_field);
    return c != nullptr && c->external_writable_whitelist;
}

bool is_action_source_authorized(const ActionContract & contract, ActionSource source) noexcept {
    return (contract.allowed_sources_mask & action_source_bit(source)) != 0u;
}

std::optional<LegacyRuntimeToggleMapping> lookup_legacy_runtime_toggle_mapping(PassId pid,
                                                                               bool enable) noexcept {
    switch (pid) {
        case PassId::SpecRuntimeControl:
            return LegacyRuntimeToggleMapping{
                pid,
                "pass.spec.runtime_control",
                "concurrency_gate",
                "pass.spec.runtime_control.concurrency_gate",
                enable ? "on" : "off",
                true,
                enable
                    ? "enables spec.runtime_control.concurrency_gate only (does not change draft identity or pass set)"
                    : "disables spec.runtime_control.concurrency_gate only (may allow more drafts under concurrency; does not unload spec.runtime_control or pause speculative decoding)",
            };
        case PassId::SchedSlotBatching:
            return LegacyRuntimeToggleMapping{
                pid,
                "pass.sched.slot_batching",
                "mixed_prefill_cap",
                "pass.sched.slot_batching.mixed_prefill_cap",
                enable ? "auto" : "off",
                true,
                enable
                    ? "restores sched.slot_batching.mixed_prefill_cap to auto only (does not alter pass set)"
                    : "disables sched.slot_batching.mixed_prefill_cap only (does not unload sched.slot_batching)",
            };
        case PassId::MoeVramPolicy:
            return LegacyRuntimeToggleMapping{
                pid,
                "pass.moe.vram_policy",
                "policy",
                "pass.moe.vram_policy.policy",
                enable ? "auto" : "lru",
                false,
                "pass.moe.vram_policy.policy is outside the runtime writable whitelist (use stage=\"load\" or reload)",
            };
        case PassId::MoeColdCpu:
            return LegacyRuntimeToggleMapping{
                pid,
                "pass.moe.cold_cpu",
                "mode",
                "pass.moe.cold_cpu.mode",
                enable ? "on" : "off",
                false,
                "pass.moe.cold_cpu.mode is outside the runtime writable whitelist (use stage=\"load\" or reload)",
            };
        case PassId::MoeAsyncPipeline:
            return LegacyRuntimeToggleMapping{
                pid,
                "pass.moe.async_pipeline",
                "h2d",
                "pass.moe.async_pipeline.h2d",
                enable ? "on" : "off",
                false,
                "pass.moe.async_pipeline.h2d is outside the runtime writable whitelist (use stage=\"load\" or reload)",
            };
        case PassId::KvElasticTail:
            return LegacyRuntimeToggleMapping{
                pid,
                "pass.kv.elastic_tail",
                "borrow",
                "pass.kv.elastic_tail.borrow",
                enable ? "on" : "off",
                false,
                "pass.kv.elastic_tail.borrow is outside the runtime writable whitelist (use stage=\"load\" or reload)",
            };
        default:
            // Never guess from the first parameter in the pass schema.
            return std::nullopt;
    }
}

TransactionSafepointVerdict check_transaction_common_safepoint(
    const std::vector<const FieldContractBinding *> & fields,
    ActionSource source) {
    TransactionSafepointVerdict v{};
    if (fields.empty()) {
        v.status = TransactionSafepointStatus::EmptyTransaction;
        v.reason = "transaction has no target fields";
        return v;
    }

    // 1. Any G4-G6 field requires reload/rebuild before safepoint comparison.
    for (const auto * b : fields) {
        if (!b) {
            v.status = TransactionSafepointStatus::ReloadRequired;
            v.reason = "unregistered field binding in transaction";
            return v;
        }
        if (b->legacy_g_grade >= MutabilityGranularity::G4_ContextReload) {
            v.status = TransactionSafepointStatus::ReloadRequired;
            v.lhs_detail = std::string(b->qualified_field);
            v.rhs_detail = mutability_granularity_name(b->legacy_g_grade);
            v.reason = "parameter requires context/model reload or rebuild";
            return v;
        }
    }

    // 2. Prove a single common concrete safepoint & compatible joint domain (never merge by max G grade).
    const FieldContractBinding * first = fields.front();
    const CommitSafepoint common_sp = first->contract.safepoint;
    const std::string_view common_tok = first->contract.joint_safepoint_token;
    for (std::size_t i = 1u; i < fields.size(); ++i) {
        const FieldContractBinding * cur = fields[i];
        if (cur->contract.safepoint != common_sp) {
            v.status = TransactionSafepointStatus::MixedSafepoint;
            v.lhs_detail = mutability_granularity_name(first->legacy_g_grade);
            v.rhs_detail = mutability_granularity_name(cur->legacy_g_grade);
            v.reason = "transaction mixes incompatible safepoints (" +
                       std::string(commit_safepoint_name(common_sp)) + " vs " +
                       std::string(commit_safepoint_name(cur->contract.safepoint)) +
                       "); max-G merging is prohibited";
            return v;
        }
        if (common_tok.empty() || cur->contract.joint_safepoint_token.empty() ||
            cur->contract.joint_safepoint_token != common_tok) {
            v.status = TransactionSafepointStatus::MixedSafepoint;
            v.lhs_detail = std::string(first->qualified_field) + "(" + std::string(common_tok) + ")";
            v.rhs_detail = std::string(cur->qualified_field) + "(" + std::string(cur->contract.joint_safepoint_token) + ")";
            v.reason = "transaction targets share legacy G grade but lack a provable common commit safepoint domain";
            return v;
        }
    }

    // 3. Enforce single-source external runtime whitelist & source authorization.
    const bool requires_external_wl =
        (source == ActionSource::RuntimeRule ||
         source == ActionSource::OperatorDirect ||
         source == ActionSource::OperatorHttp);
    for (const auto * b : fields) {
        if (requires_external_wl && !b->contract.external_writable_whitelist) {
            v.status = TransactionSafepointStatus::FieldNotWhitelisted;
            v.lhs_detail = std::string(b->qualified_field);
            v.rhs_detail = mutability_granularity_name(b->legacy_g_grade);
            v.reason = "field is not enabled in the runtime writable whitelist";
            return v;
        }
        if (!is_action_source_authorized(b->contract, source)) {
            v.status = TransactionSafepointStatus::SourceNotAuthorized;
            v.lhs_detail = std::string(b->qualified_field);
            v.rhs_detail = action_source_name(source);
            v.reason = "action source is not authorized by contract";
            return v;
        }
    }

    // 4. Multi-action atomic transactions require atomic rollback support on every participating action.
    if (fields.size() > 1u) {
        for (const auto * b : fields) {
            if (!b->contract.atomic_rollback_supported) {
                v.status = TransactionSafepointStatus::NonAtomicRollbackUnsupported;
                v.lhs_detail = std::string(b->qualified_field);
                v.rhs_detail = "atomic_rollback=false";
                v.reason = "multi-action atomic transaction contains an action without atomic rollback recovery";
                return v;
            }
        }
    }

    v.status = TransactionSafepointStatus::Ok;
    v.safepoint = common_sp;
    v.joint_token = std::string(common_tok);
    v.reason = "common_safepoint_verified";
    return v;
}

std::vector<std::string> list_active_whitelisted_fields(bool spec_runtime_ctrl_active,
                                                        bool sched_slot_batching_active,
                                                        const ExecutionFacts & facts) {
    std::vector<std::string> out;
    for (const auto & b : field_contract_bindings()) {
        if (!b.contract.external_writable_whitelist) {
            continue;
        }
        if (b.qualified_field == "pass.spec.runtime_control.concurrency_gate") {
            if (spec_runtime_ctrl_active) {
                out.emplace_back(b.qualified_field);
            }
        } else if (b.qualified_field == "pass.sched.slot_batching.mixed_prefill_cap") {
            if (sched_slot_batching_active &&
                facts.workload.n_parallel > 1u &&
                !facts.workload.has_multimodal) {
                out.emplace_back(b.qualified_field);
            }
        }
    }
    return out;
}

bool verify_action_contract_coverage(ActionContractCoverageReport & out_report) {
    out_report = ActionContractCoverageReport{};
    std::set<std::string> seen_fields;
    std::set<PassId> covered_passes;

    // 1. Validate uniqueness and 8-dimension completeness of every binding in field_contract_bindings().
    for (const auto & b : field_contract_bindings()) {
        const std::string qf(b.qualified_field);
        if (!seen_fields.insert(qf).second) {
            out_report.missing_or_invalid.push_back("duplicate_binding:" + qf);
        }
        if (b.action_id.empty() || b.contract.action_id.empty() ||
            b.contract.sub_capability.empty() || b.contract.state_owner.empty() ||
            b.contract.required_verified_facts.empty() || b.contract.domain_summary.empty() ||
            b.contract.numerical_precision_impact.empty() || b.contract.state_migration_or_reset_rule.empty() ||
            b.contract.default_reject_reason.empty() || b.contract.audit_policy.empty()) {
            out_report.missing_or_invalid.push_back("incomplete_8dim_contract:" + qf);
        }
        if (b.contract.external_writable_whitelist) {
            ++out_report.whitelisted_runtime_fields;
        }
    }

    // 2. Verify 100% of registered capability pass fields (all baseline fields + any additions).
    std::size_t expected_capability_passes = 0u;
    for (const auto & desc : pass_registry()) {
        if (desc.is_meta_pass) {
            continue;
        }
        ++expected_capability_passes;
        bool any_for_pass = false;
        for (const auto & p : desc.params) {
            ++out_report.pass_fields_registered;
            const std::string qf = "pass." + std::string(desc.canonical_name) + "." + std::string(p.canonical_key);
            const auto * b = find_field_contract(qf);
            if (!b) {
                out_report.missing_or_invalid.push_back("missing_pass_field_contract:" + qf);
                continue;
            }
            ++out_report.pass_fields_bound;
            any_for_pass = true;
            if (!b->pass_id.has_value() || *b->pass_id != desc.id) {
                out_report.missing_or_invalid.push_back("pass_id_mismatch:" + qf);
            }
            if (b->legacy_g_grade != p.max_mutability || b->contract.legacy_g_grade != p.max_mutability) {
                out_report.missing_or_invalid.push_back("legacy_g_mismatch:" + qf);
            }
            if (p.deprecated_warn_ignore && b->role != FieldBindingRole::CompatAlias) {
                out_report.missing_or_invalid.push_back("deprecated_field_not_compat_alias:" + qf);
            }
        }
        if (any_for_pass) {
            covered_passes.insert(desc.id);
        }
    }
    out_report.passes_covered = covered_passes.size();

    // 3. Verify 100% of [match], [plan], [telemetry] section fields.
    auto check_section = [&](std::string_view sec, const std::vector<PassParamSchema> & schema) {
        for (const auto & p : schema) {
            ++out_report.section_fields_registered;
            const std::string qf = std::string(sec) + "." + std::string(p.canonical_key);
            const auto * b = find_field_contract(qf);
            if (!b) {
                out_report.missing_or_invalid.push_back("missing_section_field_contract:" + qf);
                continue;
            }
            ++out_report.section_fields_bound;
            if (b->legacy_g_grade != p.max_mutability) {
                out_report.missing_or_invalid.push_back("section_g_mismatch:" + qf);
            }
        }
    };
    check_section("match", match_section_schema());
    check_section("plan", plan_section_schema());
    check_section("telemetry", telemetry_section_schema());

    // 4. Verify every non-retired legacy alias targets a valid registered contract or known plan/meta target.
    for (const auto & a : legacy_alias_table()) {
        ++out_report.legacy_aliases_checked;
        if (a.compat_handling == LegacyCompatHandling::RetiredFailClosed ||
            a.compat_handling == LegacyCompatHandling::DeprecatedWarnIgnore ||
            a.compat_handling == LegacyCompatHandling::InternalBridgeOnly) {
            continue;
        }
        if (a.canonical_target.empty()) {
            out_report.missing_or_invalid.push_back("empty_legacy_alias_target:" + std::string(a.legacy_key));
            continue;
        }
        // Accept direct contract targets, obs.telemetry.* canonical telemetry targets, and plan/meta shorthand.
        std::string_view lookup_target = a.canonical_target;
        if (lookup_target.rfind("obs.telemetry.", 0u) == 0u) {
            lookup_target.remove_prefix(4u); // "obs." -> "telemetry.<key>"
        }
        if (find_field_contract(lookup_target) == nullptr) {
            const bool known_plan_shorthand =
                a.canonical_target.rfind("plan.", 0u) == 0u ||
                a.canonical_target.rfind("meta.", 0u) == 0u ||
                a.canonical_target.rfind("pass.guard.desktop_vram", 0u) == 0u;
            if (!known_plan_shorthand) {
                out_report.missing_or_invalid.push_back(
                    "unmapped_legacy_alias_target:" + std::string(a.legacy_key) + "->" + std::string(a.canonical_target));
            }
        }
    }

    // 5. Exactly 2 runtime writable whitelist fields permitted.
    if (out_report.whitelisted_runtime_fields != 2u) {
        out_report.missing_or_invalid.push_back(
            "unexpected_whitelisted_field_count:" + std::to_string(out_report.whitelisted_runtime_fields));
    }

    out_report.ok = out_report.missing_or_invalid.empty() &&
                    out_report.pass_fields_registered == out_report.pass_fields_bound &&
                    out_report.section_fields_registered == out_report.section_fields_bound &&
                    out_report.passes_covered == expected_capability_passes;
    return out_report.ok;
}

std::string compute_active_pass_set_fingerprint(const std::vector<PassAuditRecord> & pass_audit) {
    std::vector<std::pair<std::uint8_t, bool>> items;
    items.reserve(pass_audit.size());
    for (const auto & a : pass_audit) {
        items.emplace_back(static_cast<std::uint8_t>(a.pass), a.active);
    }
    std::sort(items.begin(), items.end());
    std::ostringstream oss;
    oss << "pass_set_v1:";
    for (const auto & it : items) {
        oss << pass_id_name(static_cast<PassId>(it.first)) << "=" << (it.second ? "1" : "0") << ";";
    }
    return sha256_hex_string(oss.str());
}

std::string compute_rule_set_fingerprint(const std::vector<CompiledRule> & rules) {
    std::ostringstream oss;
    oss << "rule_set_v1:count=" << rules.size() << ";";
    for (const auto & r : rules) {
        oss << "rule{name=" << r.name
            << "|stage=" << rule_stage_name(r.stage)
            << "|when=" << r.when_expr
            << "|cd=" << r.cooldown_steps
            << "|hold=" << r.hold_ms
            << "|en=[";
        for (std::size_t i = 0u; i < r.enable_passes.size(); ++i) {
            if (i > 0u) oss << ",";
            oss << pass_id_name(r.enable_passes[i]);
        }
        oss << "]|dis=[";
        for (std::size_t i = 0u; i < r.disable_passes.size(); ++i) {
            if (i > 0u) oss << ",";
            oss << pass_id_name(r.disable_passes[i]);
        }
        oss << "]|set=[";
        for (std::size_t i = 0u; i < r.set_params.size(); ++i) {
            if (i > 0u) oss << ",";
            oss << pass_id_name(r.set_params[i].pass_id) << "." << r.set_params[i].key
                << "=" << r.set_params[i].canonical_literal;
        }
        oss << "]};";
    }
    return sha256_hex_string(oss.str());
}

RuntimeControlEventKind classify_runtime_control_event(std::string_view event_name) noexcept {
    if (event_name == "init_normalize")          return RuntimeControlEventKind::InitNormalize;
    if (event_name == "safe_epoch_step")         return RuntimeControlEventKind::SafeEpochStep;
    if (event_name == "request_boundary")        return RuntimeControlEventKind::RequestBoundary;
    if (event_name == "slot_idle")               return RuntimeControlEventKind::SlotIdle;
    if (event_name == "async_transfer_pressure") return RuntimeControlEventKind::AsyncTransferPressure;
    if (event_name == "memory_pressure")         return RuntimeControlEventKind::MemoryPressure;
    if (event_name == "operator_request")        return RuntimeControlEventKind::OperatorRequest;
    if (event_name == "rollback_request")        return RuntimeControlEventKind::RollbackRequest;
    return RuntimeControlEventKind::Unknown;
}

bool has_non_finite_telemetry(const RuntimeTelemetrySnapshot & telemetry) noexcept {
    return !std::isfinite(telemetry.kv_cache_usage_pct) ||
           !std::isfinite(telemetry.spec_accept_rate);
}

AsyncH2dActionDecision evaluate_async_h2d_branch_action(const AsyncH2dActionRequest & req,
                                                        const AsyncH2dBackendState & state) {
    AsyncH2dActionDecision out{};

    // Lifetime safety invariant: never mark staging buffer free while device write or consumer is still active.
    if (req.mark_buffer_free_requested &&
        (state.device_write_in_flight || !state.consumer_event_complete)) {
        out.outcome = AsyncH2dActionOutcome::RejectBufferFreeWhileDeviceWriteActive;
        out.reason = "cannot mark async H2D staging buffer free while device write or consumer event is active";
        return out;
    }

    const bool has_pending_deps =
        !state.producer_event_complete ||
        !state.consumer_event_complete ||
        !state.prev_scatter_complete ||
        state.device_write_in_flight;

    // Graph capture safety invariant: never begin graph capture while dependencies or prior scatter are pending.
    if ((req.graph_capture_requested || state.graph_capture_active) && has_pending_deps) {
        out.outcome = AsyncH2dActionOutcome::RejectUnsafeGraphCapture;
        out.reason = "unsafe graph capture rejected while async H2D producer/consumer/scatter dependencies are pending";
        return out;
    }

    if (!req.request_dual_branch) {
        out.outcome = AsyncH2dActionOutcome::FallbackVerifiedSafePath;
        out.used_safe_fallback = true;
        out.reason = "dual_branch_not_requested_using_verified_safe_path";
        return out;
    }

    // Pre-reservation & staging range bounds checks (overflow-safe).
    if (!state.branch_pre_reserved) {
        out.outcome = AsyncH2dActionOutcome::RejectUnreservedBranch;
        out.reason = "dual-branch async H2D path was not pre-reserved at initialization";
        return out;
    }
    if (req.staging_size_bytes == 0u ||
        req.staging_offset_bytes > state.staging_capacity_bytes ||
        req.staging_size_bytes > (state.staging_capacity_bytes - req.staging_offset_bytes)) {
        out.outcome = AsyncH2dActionOutcome::RejectStagingRangeOutOfBounds;
        out.reason = "requested async H2D staging range exceeds pre-reserved staging capacity";
        return out;
    }

    // Pending producer/consumer/scatter dependencies -> defer, safe fallback, or reject.
    if (has_pending_deps) {
        if (req.allow_defer) {
            out.outcome = AsyncH2dActionOutcome::DeferPendingDeps;
            out.reason = "pending producer/consumer/scatter dependency; deferred without unsafe overlap";
            return out;
        }
        if (req.verified_safe_path_available) {
            out.outcome = AsyncH2dActionOutcome::FallbackVerifiedSafePath;
            out.used_safe_fallback = true;
            out.reason = "pending dependency cannot defer; routed to verified safe fallback path";
            return out;
        }
        out.outcome = AsyncH2dActionOutcome::RejectDependencyIncomplete;
        out.reason = "pending dependency incomplete and neither defer nor safe fallback is permitted";
        return out;
    }

    out.outcome = AsyncH2dActionOutcome::CommitReservedDualBranch;
    out.committed_dual_branch = true;
    out.reason = "pre_reserved_dual_branch_committed_with_verified_events";
    return out;
}

ElasticTailTransferResult commit_elastic_tail_transfer_action(ElasticTailRangeState & range,
                                                              ElasticTailQuotaBook & quota,
                                                              const ElasticTailTransferRequest & req) {
    ElasticTailTransferResult res{};
    res.new_owner_id = range.owner_id;
    res.new_generation = range.generation;

    if (req.cancelled) {
        res.outcome = ElasticTailTransferOutcome::CancelledNoMutation;
        res.reason = "elastic tail range transfer cancelled prior to commit; owner and quotas unchanged";
        return res;
    }
    if (req.range_id != range.range_id ||
        req.expected_owner_id != range.owner_id ||
        req.expected_generation != range.generation) {
        res.outcome = ElasticTailTransferOutcome::RejectStaleOwnerOrGeneration;
        res.reason = "stale range id, owner, or generation; transfer rejected without mutation";
        return res;
    }
    if (req.range_bytes == 0u || req.range_bytes != range.range_bytes) {
        res.outcome = ElasticTailTransferOutcome::RejectRangeSizeMismatch;
        res.reason = "requested range bytes do not match physical elastic tail range";
        return res;
    }
    if (range.active_readers > 0u) {
        res.outcome = ElasticTailTransferOutcome::RejectActiveReaders;
        res.reason = "elastic tail range still has active readers";
        return res;
    }
    if (range.active_writers > 0u) {
        res.outcome = ElasticTailTransferOutcome::RejectActiveWriters;
        res.reason = "elastic tail range still has active writers";
        return res;
    }
    if (range.inflight_io_count > 0u) {
        res.outcome = ElasticTailTransferOutcome::RejectInflightIo;
        res.reason = "elastic tail range still has in-flight I/O";
        return res;
    }
    // Even after old_request_ended == true, pending asynchronous references forbid re-borrowing.
    if (range.pending_async_refs > 0u) {
        res.outcome = ElasticTailTransferOutcome::RejectPendingAsyncRefs;
        res.reason = "elastic tail range still holds pending asynchronous references after request end";
        return res;
    }
    if (!range.fence_completed) {
        res.outcome = ElasticTailTransferOutcome::RejectFenceIncomplete;
        res.reason = "required memory/device fence on elastic tail range has not completed";
        return res;
    }

    const std::uint64_t & src_quota = req.transfer_donor_to_borrower
        ? quota.donor_quota_bytes
        : quota.borrower_quota_bytes;
    const std::uint64_t & dst_quota = req.transfer_donor_to_borrower
        ? quota.borrower_quota_bytes
        : quota.donor_quota_bytes;
    if (src_quota < req.range_bytes ||
        dst_quota > (std::numeric_limits<std::uint64_t>::max() - req.range_bytes)) {
        res.outcome = ElasticTailTransferOutcome::RejectInsufficientQuota;
        res.reason = "source quota insufficient or destination quota overflow; balances preserved";
        return res;
    }

    // Atomic commit: update owner, generation, and both quota balances together (strictly conserved).
    if (req.transfer_donor_to_borrower) {
        quota.donor_quota_bytes -= req.range_bytes;
        quota.borrower_quota_bytes += req.range_bytes;
    } else {
        quota.borrower_quota_bytes -= req.range_bytes;
        quota.donor_quota_bytes += req.range_bytes;
    }
    range.owner_id = req.new_owner_id;
    range.generation = range.generation + 1u;

    res.outcome = ElasticTailTransferOutcome::Committed;
    res.mutated = true;
    res.new_owner_id = range.owner_id;
    res.new_generation = range.generation;
    res.reason = "elastic_tail_range_committed_atomically";
    return res;
}

} // namespace ppr
