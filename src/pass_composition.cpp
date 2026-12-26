#include "ppr/pass_composition.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>

namespace ppr {

namespace {

void push_comp_diag(std::vector<ConflictDiagnostic> & out,
                    std::string code,
                    std::string rule_id,
                    std::string lhs,
                    std::string rhs,
                    std::string reason,
                    std::string remediation) {
    ConflictDiagnostic d{};
    d.severity = (code == "advisory_warn")
        ? ConflictDiagnostic::Severity::AdvisoryWarn
        : ConflictDiagnostic::Severity::HardConflict;
    d.code = std::move(code);
    d.rule_id = std::move(rule_id);
    d.lhs = std::move(lhs);
    d.rhs = std::move(rhs);
    d.reason = std::move(reason);
    d.remediation = std::move(remediation);
    out.push_back(std::move(d));
}

bool has_unpack8_sensitive_quant_local(std::uint64_t quant_mask) noexcept {
    return quant_mask_contains(quant_mask, GGML_TYPE_Q4_K) ||
           quant_mask_contains(quant_mask, GGML_TYPE_Q5_K) ||
           quant_mask_contains(quant_mask, GGML_TYPE_Q6_K) ||
           quant_mask_contains(quant_mask, GGML_TYPE_Q3_K) ||
           quant_mask_contains(quant_mask, GGML_TYPE_Q2_K);
}

bool contains_pass_local(const std::vector<PassId> & vec, PassId pid) noexcept {
    return std::find(vec.begin(), vec.end(), pid) != vec.end();
}

void sort_unique_passes_local(std::vector<PassId> & vec) {
    std::sort(vec.begin(), vec.end(), [](PassId a, PassId b) {
        return static_cast<std::uint8_t>(a) < static_cast<std::uint8_t>(b);
    });
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

std::string json_escape_local(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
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
    out.push_back('"');
    return out;
}

std::string format_ext_profile_local(const ExtCaps & ec) {
    if (!ec.any_enabled()) {
        return "core-0diff";
    }
    std::vector<std::string> ids;
    if (ec.common_sched) ids.push_back("common:sched");
    if (ec.hip_async_h2d) ids.push_back("hip:async_h2d");
    if (ec.cuda_async_h2d) ids.push_back("cuda:async_h2d");
    if (ec.vulkan_async_h2d) ids.push_back("vulkan:async_h2d");
    if (ec.vulkan_adreno_q4k) ids.push_back("vulkan:adreno_q4k");
    if (ec.vulkan_fused_ops) ids.push_back("vulkan:inkling2_fusion");
    if (ec.vulkan_kv_quant_warm) ids.push_back("vulkan:kv_quant_warm");
    if (ec.vulkan_mmid_small_batch) ids.push_back("vulkan:mmid_small_batch");
    if (ec.hip_kv_quant_warm) ids.push_back("hip:kv_quant_warm");
    if (ec.cuda_kv_quant_warm) ids.push_back("cuda:kv_quant_warm");
    if (ec.hip_fattn_kv_rows) ids.push_back("hip:fattn_kv_rows");
    if (ec.hip_fattn_bias_scan_mask) ids.push_back("hip:fattn_bias_scan_mask");
    if (ec.hip_rdna3_mmvq) ids.push_back("hip:rdna3_mmvq");
    if (ec.metal_top_k_rows) ids.push_back("metal:top_k_rows");
    std::string out;
    for (std::size_t i = 0u; i < ids.size(); ++i) {
        if (i > 0u) out.push_back(',');
        out += ids[i];
    }
    return out;
}

bool ext_provider_compiled_and_abi(const std::string & provider_id,
                                   const ExtCaps & ec,
                                   std::uint8_t & out_abi) noexcept {
    out_abi = 0u;
    if (provider_id == "common:sched") { out_abi = ec.common_sched_abi; return ec.common_sched; }
    if (provider_id == "hip:async_h2d") { out_abi = ec.hip_async_h2d_abi; return ec.hip_async_h2d; }
    if (provider_id == "cuda:async_h2d") { out_abi = ec.cuda_async_h2d_abi; return ec.cuda_async_h2d; }
    if (provider_id == "vulkan:async_h2d") { out_abi = ec.vulkan_async_h2d_abi; return ec.vulkan_async_h2d; }
    if (provider_id == "vulkan:adreno_q4k") { out_abi = ec.vulkan_adreno_q4k_abi; return ec.vulkan_adreno_q4k; }
    if (provider_id == "vulkan:inkling2_fusion") { out_abi = ec.vulkan_fused_ops_abi; return ec.vulkan_fused_ops; }
    if (provider_id == "vulkan:kv_quant_warm") { out_abi = ec.vulkan_kv_quant_warm_abi; return ec.vulkan_kv_quant_warm; }
    if (provider_id == "vulkan:mmid_small_batch") { out_abi = ec.vulkan_mmid_small_batch_abi; return ec.vulkan_mmid_small_batch; }
    if (provider_id == "hip:kv_quant_warm") { out_abi = ec.hip_kv_quant_warm_abi; return ec.hip_kv_quant_warm; }
    if (provider_id == "cuda:kv_quant_warm") { out_abi = ec.cuda_kv_quant_warm_abi; return ec.cuda_kv_quant_warm; }
    if (provider_id == "hip:fattn_kv_rows") { out_abi = ec.hip_fattn_kv_rows_abi; return ec.hip_fattn_kv_rows; }
    if (provider_id == "hip:fattn_bias_scan_mask") { out_abi = ec.hip_fattn_bias_scan_mask_abi; return ec.hip_fattn_bias_scan_mask; }
    if (provider_id == "hip:rdna3_mmvq") { out_abi = ec.hip_rdna3_mmvq_abi; return ec.hip_rdna3_mmvq; }
    if (provider_id == "metal:top_k_rows") { out_abi = ec.metal_top_k_rows_abi; return ec.metal_top_k_rows; }
    return false;
}

bool provider_matches_backend(const std::string & target_platform,
                              BackendKind backend,
                              const ExecutionFacts & facts) noexcept {
    if (target_platform == "common") {
        return true;
    }
    if (target_platform == "hip") {
        return backend == BackendKind::Hip;
    }
    if (target_platform == "cuda") {
        return backend == BackendKind::Cuda;
    }
    if (target_platform == "vulkan") {
        return backend == BackendKind::Vulkan;
    }
    if (target_platform == "android_vulkan") {
        if (backend != BackendKind::Vulkan) {
            return false;
        }
        for (const auto & d : facts.topology.devices) {
            if (d.is_adreno || d.is_android_mobile) {
                return true;
            }
        }
        return false;
    }
    if (target_platform == "metal") {
        return backend == BackendKind::Metal;
    }
    return false;
}

struct CustomEntryRegistryState {
    std::mutex                                mu;
    std::map<std::string, EntryPassDescriptor> entries;
};

CustomEntryRegistryState & custom_entry_registry() {
    static CustomEntryRegistryState state;
    return state;
}

thread_local std::set<std::string> g_active_entry_invocation_stack;

struct ScopedEntryStackGuard {
    std::string key;
    bool active = false;
    explicit ScopedEntryStackGuard(std::string k) : key(std::move(k)) {
        active = g_active_entry_invocation_stack.insert(key).second;
    }
    ~ScopedEntryStackGuard() {
        if (active) {
            g_active_entry_invocation_stack.erase(key);
        }
    }
};

bool cond_warm_cache_needs_tiered_m3(const ExecutionFacts & /*facts*/, const CandidatePlan * cand) {
    if (!cand) {
        return true;
    }
    return cand->warm_pages > 0u || cand->planned_kv_path == "tiered_m3";
}

bool cond_disk_spill_paging_needs_tiered_m3(const ExecutionFacts & /*facts*/, const CandidatePlan * cand) {
    if (!cand) {
        return false;
    }
    return cand->planned_kv_path == "tiered_m3" &&
           (cand->planned_kv_b3_cold_dtype == KvB3ColdDtype::q3_ppr ||
            cand->planned_kv_b3_cold_dtype == KvB3ColdDtype::q2_ppr);
}

bool cond_streaming_qsa_vs_tiered_conflict(const ExecutionFacts & /*facts*/, const CandidatePlan * /*cand*/) {
    return true;
}

bool is_user_explicit_source_local(ValueSource src) noexcept {
    return src == ValueSource::Env ||
           src == ValueSource::RuleLoad ||
           src == ValueSource::ConfigDir ||
           src == ValueSource::ConfigFile ||
           src == ValueSource::Cli;
}

} // namespace

// ============================================================================
// Single Versioned Preset Preference Table
// ============================================================================

const char * preset_preference_table_version() noexcept {
    return "v1";
}

const std::vector<PresetPreferenceEntry> & preset_preference_table(std::string_view preset_name) {
    static const std::vector<PresetPreferenceEntry> kEmpty{};
    static const std::vector<PresetPreferenceEntry> kExact{
        {"pass.cap.joint_solver.kv_offload_mode", "tier_a", "ppr_preset(exact): exact tier_a lossless KV"},
        {"pass.cap.joint_solver.kv_auto_exact", "true", "ppr_preset(exact): forbid lossy KV tiers"},
        {"pass.kv.tiered_m3.sparse", "false", "ppr_preset(exact): disable sparse KV retrieval"},
        {"pass.kv.elastic_tail.borrow", "off", "ppr_preset(exact): disable elastic KV tail borrow"},
        {"pass.moe.cold_cpu.mode", "off", "ppr_preset(exact): pure GPU exact GEMM"},
        {"pass.moe.vram_policy.policy", "auto", "ppr_preset(exact): standard auto VRAM policy"},
        {"pass.moe.async_pipeline.overlap", "auto", "ppr_preset(exact): safe auto overlap"},
        {"pass.moe.async_pipeline.h2d", "off", "ppr_preset(exact): disable dual-branch async H2D for exact parity"},
        {"pass.moe.vram_policy.l1l2_antipingpong", "true", "ppr_preset(exact): exact-preserving S3-FIFO cold probation"},
        {"pass.spec.runtime_control.adaptive_d", "off", "ppr_preset(exact): fixed draft length"},
        {"pass.spec.auto_select.mode", "off", "ppr_preset(exact): disable auto speculative decoding in exact mode"},
        {"pass.spec.runtime_control.concurrency_gate", "off", "ppr_preset(exact): fixed upstream speculative concurrency"},
        {"pass.sched.slot_batching.mixed_prefill_cap", "off", "ppr_preset(exact): standard upstream mixed-batch sizing"},
        {"pass.sched.slot_batching.expert_aware", "off", "ppr_preset(exact): standard upstream slot order"},
        {"pass.moe.async_pipeline.pinned_sync", "false", "ppr_preset(exact): standard stream synchronize"},
    };
    static const std::vector<PresetPreferenceEntry> kBalanced{
        {"pass.cap.joint_solver.kv_offload_mode", "auto", "ppr_preset(balanced): auto KV tier planner (L0->L2->L3->L4)"},
        {"pass.cap.joint_solver.kv_auto_exact", "false", "ppr_preset(balanced): allow calibrated mixed-precision KV when needed"},
        {"pass.kv.tiered_m3.sparse", "false", "ppr_preset(balanced): exact KV unless auto tier engages"},
        {"pass.kv.elastic_tail.borrow", "auto", "ppr_preset(balanced): controlled 4-gate auto elastic KV"},
        {"pass.moe.cold_cpu.mode", "auto", "ppr_preset(balanced): auto Cold-CPU only on low-residency models"},
        {"pass.moe.vram_policy.policy", "freq", "ppr_preset(balanced): frequency-protected 2Q + anti-pingpong"},
        {"pass.moe.async_pipeline.overlap", "auto", "ppr_preset(balanced): 3-level static gate async overlap"},
        {"pass.moe.async_pipeline.h2d", "auto", "ppr_preset(balanced): dynamic per-layer async H2D"},
        {"pass.moe.vram_policy.l1l2_antipingpong", "true", "ppr_preset(balanced): S3-FIFO anti-pingpong enabled"},
        {"pass.spec.runtime_control.adaptive_d", "auto", "ppr_preset(balanced): MoE paging-aware adaptive draft length D"},
        {"pass.spec.auto_select.mode", "auto", "ppr_preset(balanced): auto speculative selection/chaining with KV auto-yield"},
        {"pass.spec.runtime_control.concurrency_gate", "auto", "ppr_preset(balanced): sparse MoE multi-slot speculative gating"},
        {"pass.sched.slot_batching.mixed_prefill_cap", "auto", "ppr_preset(balanced): cap mixed-batch prefill to 1 ubatch while decoders active"},
        {"pass.sched.slot_batching.expert_aware", "auto", "ppr_preset(balanced): phase-pure expert-aware slot scheduling"},
        {"pass.moe.async_pipeline.pinned_sync", "false", "ppr_preset(balanced): conservative default stream sync"},
    };
    static const std::vector<PresetPreferenceEntry> kThroughput{
        {"pass.cap.joint_solver.kv_offload_mode", "auto", "ppr_preset(throughput): auto KV tier planner"},
        {"pass.cap.joint_solver.kv_auto_exact", "false", "ppr_preset(throughput): maximize expert VRAM headroom"},
        {"pass.kv.tiered_m3.sparse", "false", "ppr_preset(throughput): auto KV tier controlled"},
        {"pass.kv.elastic_tail.borrow", "auto", "ppr_preset(throughput): controlled auto elastic KV"},
        {"pass.moe.cold_cpu.mode", "auto", "ppr_preset(throughput): auto Cold-CPU cooperative decode"},
        {"pass.moe.vram_policy.policy", "freq", "ppr_preset(throughput): frequency-protected 2Q + anti-pingpong"},
        {"pass.moe.async_pipeline.overlap", "on", "ppr_preset(throughput): force async overlap enabled"},
        {"pass.moe.async_pipeline.h2d", "auto", "ppr_preset(throughput): dynamic per-layer async H2D"},
        {"pass.moe.vram_policy.l1l2_antipingpong", "true", "ppr_preset(throughput): S3-FIFO anti-pingpong enabled"},
        {"pass.spec.runtime_control.adaptive_d", "auto", "ppr_preset(throughput): MoE paging-aware adaptive draft length D"},
        {"pass.spec.auto_select.mode", "auto", "ppr_preset(throughput): auto speculative selection/chaining with KV auto-yield"},
        {"pass.spec.runtime_control.concurrency_gate", "auto", "ppr_preset(throughput): sparse MoE multi-slot speculative gating"},
        {"pass.sched.slot_batching.mixed_prefill_cap", "auto", "ppr_preset(throughput): cap mixed-batch prefill to 1 ubatch while decoders active"},
        {"pass.sched.slot_batching.expert_aware", "on", "ppr_preset(throughput): expert-aware microbatch scheduling forced on"},
        {"pass.moe.async_pipeline.pinned_sync", "true", "ppr_preset(throughput): HIP & verified CUDA ABI 3 pinned epoch sync"},
    };

    if (preset_name == "exact") return kExact;
    if (preset_name == "balanced") return kBalanced;
    if (preset_name == "throughput") return kThroughput;
    return kEmpty;
}

const PresetPreferenceEntry * find_preset_preference(std::string_view preset_name,
                                                     std::string_view qualified_key) noexcept {
    const auto & tbl = preset_preference_table(preset_name);
    for (const auto & e : tbl) {
        if (e.qualified_key == qualified_key) {
            return &e;
        }
    }
    return nullptr;
}

// ============================================================================
// Unified Entry Qualification, Normalization & Extensible Entry Protocol
// ============================================================================

bool is_registered_entry_pass(std::string_view entry_pass_name) noexcept {
    if (is_builtin_entry_pass(entry_pass_name)) {
        return true;
    }
    return is_custom_registered_entry_pass(entry_pass_name);
}

bool is_custom_registered_entry_pass(std::string_view entry_pass_name) noexcept {
    if (entry_pass_name.empty() || is_builtin_entry_pass(entry_pass_name)) {
        return false;
    }
    try {
        auto & reg = custom_entry_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        return reg.entries.find(std::string(entry_pass_name)) != reg.entries.end();
    } catch (...) {
        return false;
    }
}

bool find_entry_pass_descriptor(std::string_view entry_pass_name, EntryPassDescriptor & out_desc) {
    if (entry_pass_name == "entry.auto") {
        out_desc = EntryPassDescriptor{};
        out_desc.entry_id = "entry.auto";
        out_desc.is_builtin = true;
        out_desc.is_entry_qualified = true;
        out_desc.is_strict_manual = false;
        out_desc.description = "Built-in automatic pass orchestration entry";
        out_desc.orchestrate = [](const RequestedConfig & request,
                                  const ExecutionFacts & facts,
                                  EntryPassOutput & out,
                                  std::vector<ConflictDiagnostic> & /*out_diags*/) -> bool {
            out = EntryPassOutput{};
            out.entry_pass_id = "entry.auto";
            out.selection_origin = "auto_preferred";
            out.allow_auto_discovery = true;
            out.allow_auto_fallback = true;
            out.strict_manual = false;
            out.required_passes = request.explicit_enable_passes;
            out.excluded_passes = request.explicit_disable_passes;
            out.allowed_passes = discover_auto_entry_candidates(facts, request.explicit_disable_passes);
            for (PassId pid : out.required_passes) {
                out.allowed_passes.push_back(pid);
            }
            sort_unique_passes_local(out.allowed_passes);
            sort_unique_passes_local(out.required_passes);
            sort_unique_passes_local(out.excluded_passes);
            out.reason = "builtin_entry_auto_orchestration";
            return true;
        };
        return true;
    }
    if (entry_pass_name == "entry.manual") {
        out_desc = EntryPassDescriptor{};
        out_desc.entry_id = "entry.manual";
        out_desc.is_builtin = true;
        out_desc.is_entry_qualified = true;
        out_desc.is_strict_manual = true;
        out_desc.description = "Built-in strict manual pass orchestration entry";
        out_desc.orchestrate = [](const RequestedConfig & request,
                                  const ExecutionFacts & /*facts*/,
                                  EntryPassOutput & out,
                                  std::vector<ConflictDiagnostic> & /*out_diags*/) -> bool {
            out = EntryPassOutput{};
            out.entry_pass_id = "entry.manual";
            out.selection_origin = "manual_override";
            out.allow_auto_discovery = false;
            out.allow_auto_fallback = false;
            out.strict_manual = true;
            out.required_passes = request.explicit_enable_passes;
            out.allowed_passes = request.explicit_enable_passes;
            out.excluded_passes = request.explicit_disable_passes;
            sort_unique_passes_local(out.allowed_passes);
            sort_unique_passes_local(out.required_passes);
            sort_unique_passes_local(out.excluded_passes);
            out.reason = "builtin_entry_manual_orchestration";
            return true;
        };
        return true;
    }

    auto & reg = custom_entry_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const auto it = reg.entries.find(std::string(entry_pass_name));
    if (it == reg.entries.end()) {
        return false;
    }
    out_desc = it->second;
    return true;
}

ScopedCustomEntryRegistration::ScopedCustomEntryRegistration(EntryPassDescriptor desc,
                                                             std::string * out_error) {
    auto set_err = [&](std::string msg) {
        if (out_error) {
            *out_error = std::move(msg);
        }
    };
    if (desc.entry_id.empty()) {
        set_err("entry_id must be non-empty");
        return;
    }
    if (desc.entry_id.rfind("entry.", 0u) != 0u || desc.entry_id.size() <= 6u) {
        set_err("custom entry_id must use the 'entry.<name>' namespace");
        return;
    }
    if (is_builtin_entry_pass(desc.entry_id)) {
        set_err("cannot override built-in entry pass '" + desc.entry_id + "'");
        return;
    }
    if (parse_pass_id(desc.entry_id).has_value() || parse_meta_pass_alias(desc.entry_id).has_value()) {
        set_err("ordinary capability or meta pass cannot register as an entry pass");
        return;
    }
    if (!desc.is_entry_qualified) {
        set_err("entry descriptor lacks entry qualification");
        return;
    }
    if (!desc.orchestrate) {
        set_err("entry descriptor requires a non-null orchestrator callback");
        return;
    }
    desc.is_builtin = false;
    auto & reg = custom_entry_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    if (reg.entries.find(desc.entry_id) != reg.entries.end()) {
        set_err("duplicate custom entry_id '" + desc.entry_id + "'");
        return;
    }
    entry_id_ = desc.entry_id;
    reg.entries.emplace(entry_id_, std::move(desc));
    registered_ = true;
}

ScopedCustomEntryRegistration::~ScopedCustomEntryRegistration() {
    unregister();
}

ScopedCustomEntryRegistration::ScopedCustomEntryRegistration(ScopedCustomEntryRegistration && other) noexcept
    : entry_id_(std::move(other.entry_id_)),
      registered_(other.registered_) {
    other.registered_ = false;
    other.entry_id_.clear();
}

ScopedCustomEntryRegistration & ScopedCustomEntryRegistration::operator=(
    ScopedCustomEntryRegistration && other) noexcept {
    if (this != &other) {
        unregister();
        entry_id_ = std::move(other.entry_id_);
        registered_ = other.registered_;
        other.registered_ = false;
        other.entry_id_.clear();
    }
    return *this;
}

void ScopedCustomEntryRegistration::unregister() noexcept {
    if (!registered_) {
        return;
    }
    try {
        auto & reg = custom_entry_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.entries.erase(entry_id_);
    } catch (...) {
    }
    registered_ = false;
    entry_id_.clear();
}

bool normalize_entry_selection(const RequestedConfig & request,
                               NormalizedEntrySelection & out_sel,
                               std::vector<ConflictDiagnostic> & out_diags) {
    out_sel = NormalizedEntrySelection{};
    out_sel.original_entry_mode_literal = request.entry_mode_explicit ? entry_mode_name(request.entry_mode) : "";
    out_sel.original_entry_pass_literal = request.entry_pass_explicit ? request.entry_pass : "";

    const std::string requested_ep = request.entry_pass;
    if (!requested_ep.empty()) {
        if (parse_pass_id(requested_ep).has_value() || parse_meta_pass_alias(requested_ep).has_value()) {
            push_comp_diag(out_diags, "hard_conflict", "unknown_entry_pass",
                           "[plan].entry_pass=\"" + requested_ep + "\"",
                           "entry_qualified_passes",
                           "ordinary capability or meta pass '" + requested_ep +
                           "' is not entry-qualified and cannot be used as [plan].entry_pass",
                           "use \"entry.auto\", \"entry.manual\", or a registered entry pass");
            return false;
        }
        EntryPassDescriptor desc{};
        if (!find_entry_pass_descriptor(requested_ep, desc) || !desc.is_entry_qualified) {
            push_comp_diag(out_diags, "hard_conflict", "unknown_entry_pass",
                           "[plan].entry_pass=\"" + requested_ep + "\"",
                           "builtin_entry_passes=[entry.auto,entry.manual]",
                           "unrecognized or unqualified [plan].entry_pass '" + requested_ep + "'",
                           "use \"entry.auto\" or \"entry.manual\"");
            return false;
        }
        if (request.entry_mode_explicit && request.entry_pass_explicit &&
            request.entry_mode_source == request.entry_pass_source) {
            const bool mode_is_manual = (request.entry_mode == EntryMode::Manual);
            if (desc.is_builtin && desc.is_strict_manual != mode_is_manual) {
                push_comp_diag(out_diags, "hard_conflict", "conflicting_entry_mode_and_pass",
                               "entry_mode=\"" + std::string(entry_mode_name(request.entry_mode)) + "\"",
                               "entry_pass=\"" + requested_ep + "\"",
                               "conflicting entry_mode and entry_pass at the same precedence layer",
                               "specify matching entry_mode and entry_pass");
                return false;
            }
        }
        out_sel.entry_pass_id = desc.entry_id;
        out_sel.is_custom_entry = !desc.is_builtin;
        out_sel.effective_mode = desc.is_strict_manual ? EntryMode::Manual : EntryMode::Auto;
        out_sel.source = request.entry_pass_explicit
            ? request.entry_pass_source
            : (request.entry_mode_explicit ? request.entry_mode_source : ValueSource::Default);
        out_sel.explicit_lock = request.entry_pass_explicit || request.entry_mode_explicit;
        if (out_sel.is_custom_entry) {
            out_sel.origin = "manual_custom_entry";
        } else if (out_sel.effective_mode == EntryMode::Manual) {
            out_sel.origin = "explicit_manual";
        } else {
            out_sel.origin = out_sel.explicit_lock ? "explicit_auto" : "default_auto";
        }
        return true;
    }

    if (request.entry_mode == EntryMode::Manual) {
        out_sel.entry_pass_id = "entry.manual";
        out_sel.effective_mode = EntryMode::Manual;
        out_sel.origin = "explicit_manual";
        out_sel.source = request.entry_mode_source;
        out_sel.explicit_lock = request.entry_mode_explicit;
        out_sel.is_custom_entry = false;
        return true;
    }

    out_sel.entry_pass_id = "entry.auto";
    out_sel.effective_mode = EntryMode::Auto;
    out_sel.origin = request.entry_mode_explicit ? "explicit_auto" : "default_auto";
    out_sel.source = request.entry_mode_explicit ? request.entry_mode_source : ValueSource::Default;
    out_sel.explicit_lock = request.entry_mode_explicit;
    out_sel.is_custom_entry = false;
    return true;
}

bool invoke_entry_pass(const NormalizedEntrySelection & sel,
                       const RequestedConfig & request,
                       const ExecutionFacts & facts,
                       EntryPassOutput & out_output,
                       std::vector<ConflictDiagnostic> & out_diags) {
    if (!g_active_entry_invocation_stack.empty()) {
        push_comp_diag(out_diags, "hard_conflict", "entry_pass_recursion_detected",
                       "entry_pass=\"" + sel.entry_pass_id + "\"",
                       "active_entry_invocation",
                       "recursive entry pass orchestration is forbidden",
                       "entry passes must emit declarative outputs without invoking another entry pass");
        return false;
    }
    EntryPassDescriptor desc{};
    if (!find_entry_pass_descriptor(sel.entry_pass_id, desc) || !desc.is_entry_qualified || !desc.orchestrate) {
        push_comp_diag(out_diags, "hard_conflict", "unknown_entry_pass",
                       "entry_pass=\"" + sel.entry_pass_id + "\"",
                       "registered_entry_passes",
                       "entry pass '" + sel.entry_pass_id + "' is not registered or lacks entry qualification",
                       "use \"entry.auto\" or \"entry.manual\"");
        return false;
    }

    ScopedEntryStackGuard guard(sel.entry_pass_id);
    if (!guard.active) {
        push_comp_diag(out_diags, "hard_conflict", "entry_pass_recursion_detected",
                       "entry_pass=\"" + sel.entry_pass_id + "\"",
                       "reentrant_entry",
                       "recursive entry pass invocation detected",
                       "remove recursive orchestration");
        return false;
    }

    out_output = EntryPassOutput{};
    if (!desc.orchestrate(request, facts, out_output, out_diags)) {
        return false;
    }

    // Enforce non-bypassable core guard boundary: no entry pass may exclude mandatory core passes.
    for (PassId pid : out_output.excluded_passes) {
        const auto * pdesc = find_pass_descriptor(pid);
        if (pdesc && pdesc->is_non_bypassable_core && pid != PassId::GuardDesktopVram) {
            push_comp_diag(out_diags, "hard_conflict", "guard_cannot_disable",
                           "entry=" + sel.entry_pass_id + " excluded=" + std::string(pass_id_name(pid)),
                           "non_bypassable_core",
                           "entry pass attempted to exclude non-bypassable foundation guard '" +
                           std::string(pass_id_name(pid)) + "'",
                           "entry passes cannot disable foundation safety guards or joint solver");
            return false;
        }
    }
    if (out_output.entry_pass_id.empty()) {
        out_output.entry_pass_id = sel.entry_pass_id;
    }
    if (out_output.selection_origin.empty()) {
        out_output.selection_origin = sel.is_custom_entry
            ? "manual_custom_entry"
            : (sel.effective_mode == EntryMode::Manual ? "manual_override" : "auto_preferred");
    }
    return true;
}

// ============================================================================
// Explicit Pass Dependency & Conflict Graph
// ============================================================================

const char * pass_edge_kind_name(PassEdgeKind kind) noexcept {
    switch (kind) {
        case PassEdgeKind::Required:            return "required";
        case PassEdgeKind::Conditional:         return "conditional";
        case PassEdgeKind::OptionalComposition: return "optional_composition";
        case PassEdgeKind::HardConflict:        return "hard_conflict";
        case PassEdgeKind::SoftConflict:        return "soft_conflict";
    }
    return "unknown";
}

const char * dependency_failure_kind_name(DependencyFailureKind kind) noexcept {
    switch (kind) {
        case DependencyFailureKind::Ok:                     return "ok";
        case DependencyFailureKind::NoProvider:             return "no_provider";
        case DependencyFailureKind::NotCompiledInBuild:     return "not_compiled_in_build";
        case DependencyFailureKind::AbiIncompatible:        return "abi_incompatible";
        case DependencyFailureKind::DeviceOrOpInapplicable: return "device_or_op_inapplicable";
        case DependencyFailureKind::UserExcluded:           return "user_excluded";
        case DependencyFailureKind::BudgetInsufficient:     return "budget_insufficient";
        case DependencyFailureKind::PostLoadBindingFailed:  return "post_load_binding_failed";
        case DependencyFailureKind::CycleDetected:          return "cycle_detected";
        case DependencyFailureKind::DanglingReference:      return "dangling_reference";
        case DependencyFailureKind::HardConflictViolation:  return "hard_conflict_violation";
        case DependencyFailureKind::GuardOverrideForbidden: return "guard_override_forbidden";
    }
    return "unknown";
}

const std::vector<PassDependencyEdge> & builtin_pass_dependency_edges() {
    static const std::vector<PassDependencyEdge> kEdges{
        // Required dependencies (unidirectional: optional consumers require moe.paged_pool, never vice versa)
        {PassId::MoeVramPolicy, PassId::MoePagedPool, PassEdgeKind::Required,
         "paged_pool_active", "", 10u, nullptr},
        {PassId::MoeColdCpu, PassId::MoePagedPool, PassEdgeKind::Required,
         "paged_pool_active", "", 10u, nullptr},
        {PassId::MoeAsyncPipeline, PassId::MoePagedPool, PassEdgeKind::Required,
         "paged_pool_active", "", 10u, nullptr},
        {PassId::KvElasticTail, PassId::MoePagedPool, PassEdgeKind::Required,
         "paged_pool_active", "", 10u, nullptr},
        {PassId::SpecRuntimeControl, PassId::SpecAutoSelect, PassEdgeKind::Required,
         "speculation_active", "", 20u, nullptr},
        // Conditional dependencies
        {PassId::KvWarmCache, PassId::KvTieredM3, PassEdgeKind::Conditional,
         "l3_l4_cold_pool_active", "", 30u, &cond_warm_cache_needs_tiered_m3},
        {PassId::KvDiskSpill, PassId::KvTieredM3, PassEdgeKind::Conditional,
         "tier3_cold_page_swap_active", "", 35u, &cond_disk_spill_paging_needs_tiered_m3},
        // Hard conflict (mutually exclusive KV layouts on the same physical pages)
        {PassId::KvStreamingQsa, PassId::KvTieredM3, PassEdgeKind::HardConflict,
         "mutually_exclusive_kv_layout", "kv_physical_pages", 5u, &cond_streaming_qsa_vs_tiered_conflict},
        // Soft conflict (shared staging pool headroom arbitrated in joint solver)
        {PassId::KvStreamingQsa, PassId::MoeAsyncPipeline, PassEdgeKind::SoftConflict,
         "shared_staging_headroom_arbitration", "shared_pool_staging", 50u, nullptr},
    };
    return kEdges;
}

DependencyGraphValidationReport validate_and_expand_dependency_graph(
    const std::vector<PassDependencyEdge> & edges,
    const std::vector<PassId> & selected_passes,
    const std::vector<PassId> & excluded_passes,
    const ExecutionFacts & facts,
    const CandidatePlan * candidate_opt) {
    DependencyGraphValidationReport rep{};

    auto valid_non_meta = [](PassId pid) noexcept -> bool {
        const auto * desc = find_pass_descriptor(pid);
        return desc != nullptr && !desc->is_meta_pass;
    };

    // 1. Validate static edge references and non-bypassable guard invariants.
    for (const auto & e : edges) {
        if (!valid_non_meta(e.consumer) || !valid_non_meta(e.provider)) {
            rep.ok = false;
            rep.failure_kind = DependencyFailureKind::DanglingReference;
            push_comp_diag(rep.diagnostics, "hard_conflict", "dependency_dangling_reference",
                           "consumer=" + std::to_string(static_cast<unsigned>(e.consumer)),
                           "provider=" + std::to_string(static_cast<unsigned>(e.provider)),
                           "dependency edge references an unregistered or meta pass identifier",
                           "register valid non-meta PassIds for both consumer and provider");
            return rep;
        }
        if (e.kind == PassEdgeKind::HardConflict) {
            const auto * cd = find_pass_descriptor(e.consumer);
            const auto * pd = find_pass_descriptor(e.provider);
            if ((cd && cd->is_non_bypassable_core) || (pd && pd->is_non_bypassable_core)) {
                rep.ok = false;
                rep.failure_kind = DependencyFailureKind::GuardOverrideForbidden;
                push_comp_diag(rep.diagnostics, "hard_conflict", "guard_override_forbidden",
                               std::string(pass_id_name(e.consumer)),
                               std::string(pass_id_name(e.provider)),
                               "dependency graph cannot declare a hard conflict overriding a foundation safety guard",
                               "remove conflict edge targeting non-bypassable core guard");
                return rep;
            }
        }
    }

    std::set<PassId> excl_set(excluded_passes.begin(), excluded_passes.end());
    for (PassId pid : excl_set) {
        const auto * desc = find_pass_descriptor(pid);
        if (desc && desc->is_non_bypassable_core && pid != PassId::GuardDesktopVram) {
            rep.ok = false;
            rep.failure_kind = DependencyFailureKind::GuardOverrideForbidden;
            push_comp_diag(rep.diagnostics, "hard_conflict", "guard_cannot_disable",
                           std::string("-") + pass_id_name(pid), "foundation_core",
                           "non-bypassable core guard/solver cannot be excluded in dependency expansion",
                           "remove exclusion of foundation core pass");
            return rep;
        }
    }

    // 2. Build active dependency adjacency list (consumer -> providers) deterministically.
    std::map<PassId, std::set<PassId>> req_adj;
    std::vector<PassDependencyEdge> active_hard_conflicts;
    for (const auto & e : edges) {
        if (e.kind == PassEdgeKind::Required) {
            req_adj[e.consumer].insert(e.provider);
        } else if (e.kind == PassEdgeKind::Conditional) {
            const bool active = (e.condition_predicate == nullptr) || e.condition_predicate(facts, candidate_opt);
            if (active) {
                req_adj[e.consumer].insert(e.provider);
            }
        } else if (e.kind == PassEdgeKind::HardConflict) {
            const bool active = (e.condition_predicate == nullptr) || e.condition_predicate(facts, candidate_opt);
            if (active) {
                active_hard_conflicts.push_back(e);
            }
        }
    }

    // 3. Collect reachable nodes from selected_passes and check for cycles via deterministic 3-color DFS.
    std::set<PassId> active_nodes;
    std::vector<PassId> worklist = selected_passes;
    sort_unique_passes_local(worklist);
    for (PassId pid : worklist) {
        if (!valid_non_meta(pid)) {
            rep.ok = false;
            rep.failure_kind = DependencyFailureKind::DanglingReference;
            push_comp_diag(rep.diagnostics, "hard_conflict", "dependency_dangling_reference",
                           "selected=" + std::to_string(static_cast<unsigned>(pid)), "valid_pass_id",
                           "selected pass list contains an invalid or meta PassId",
                           "select only registered non-meta passes");
            return rep;
        }
        active_nodes.insert(pid);
    }

    // Expand transitive dependencies while recording all consumer sources per shared provider.
    std::queue<PassId> bfs;
    for (PassId pid : active_nodes) {
        bfs.push(pid);
    }
    while (!bfs.empty()) {
        const PassId cur = bfs.front();
        bfs.pop();
        const auto it = req_adj.find(cur);
        if (it == req_adj.end()) {
            continue;
        }
        for (PassId prov : it->second) {
            rep.consumer_sources_by_provider[prov].push_back(cur);
            if (excl_set.count(prov) > 0u) {
                rep.ok = false;
                rep.failure_kind = DependencyFailureKind::UserExcluded;
                push_comp_diag(rep.diagnostics, "hard_conflict", "dependency_provider_excluded",
                               std::string(pass_id_name(cur)),
                               std::string("-") + pass_id_name(prov),
                               "selected pass '" + std::string(pass_id_name(cur)) +
                               "' requires excluded provider '" + std::string(pass_id_name(prov)) + "'",
                               "remove -" + std::string(pass_id_name(prov)) +
                               " or remove consumer " + std::string(pass_id_name(cur)));
                return rep;
            }
            if (active_nodes.insert(prov).second) {
                bfs.push(prov);
            }
        }
    }
    for (auto & kv : rep.consumer_sources_by_provider) {
        sort_unique_passes_local(kv.second);
    }

    // Check for cycles across all active nodes (and self-loops) in deterministic order.
    std::map<PassId, int> color; // 0 = white, 1 = gray, 2 = black
    std::vector<PassId> stack;
    std::function<bool(PassId)> dfs_cycle = [&](PassId u) -> bool {
        color[u] = 1;
        stack.push_back(u);
        if (const auto it = req_adj.find(u); it != req_adj.end()) {
            for (PassId v : it->second) {
                if (active_nodes.count(v) == 0u) {
                    continue;
                }
                if (color[v] == 1) {
                    const auto cyc_it = std::find(stack.begin(), stack.end(), v);
                    rep.cycle_path.assign(cyc_it, stack.end());
                    rep.cycle_path.push_back(v);
                    return true;
                }
                if (color[v] == 0 && dfs_cycle(v)) {
                    return true;
                }
            }
        }
        stack.pop_back();
        color[u] = 2;
        return false;
    };

    for (PassId u : active_nodes) {
        if (color[u] == 0 && dfs_cycle(u)) {
            rep.ok = false;
            rep.failure_kind = DependencyFailureKind::CycleDetected;
            std::string path_str;
            for (std::size_t i = 0u; i < rep.cycle_path.size(); ++i) {
                if (i > 0u) path_str += " -> ";
                path_str += pass_id_name(rep.cycle_path[i]);
            }
            push_comp_diag(rep.diagnostics, "hard_conflict", "dependency_cycle_detected",
                           path_str, "acyclic_dependency_graph",
                           "cyclic dependency detected during pass graph expansion: " + path_str,
                           "break the cyclic dependency between passes");
            return rep;
        }
    }

    // 4. Verify no active hard-conflict pair coexists in the expanded pass set.
    for (const auto & ce : active_hard_conflicts) {
        if (active_nodes.count(ce.consumer) > 0u && active_nodes.count(ce.provider) > 0u) {
            rep.ok = false;
            rep.failure_kind = DependencyFailureKind::HardConflictViolation;
            push_comp_diag(rep.diagnostics, "hard_conflict", "dependency_hard_conflict",
                           std::string(pass_id_name(ce.consumer)),
                           std::string(pass_id_name(ce.provider)),
                           "mutually exclusive passes '" + std::string(pass_id_name(ce.consumer)) +
                           "' and '" + std::string(pass_id_name(ce.provider)) +
                           "' cannot coexist (scope=" + ce.conflict_scope + ")",
                           "disable one of the conflicting passes or adjust candidate layout");
            return rep;
        }
    }

    // 5. Deterministic topological order (providers before consumers), tie-broken by (preferred_rank, canonical_name).
    auto rank_key = [](PassId pid) -> std::pair<std::uint32_t, std::string_view> {
        const auto * d = find_pass_descriptor(pid);
        return {d ? d->preferred_rank : 1000u, d ? d->canonical_name : std::string_view{}};
    };

    std::map<PassId, std::size_t> indegree;
    std::map<PassId, std::vector<PassId>> dependents;
    for (PassId u : active_nodes) {
        indegree[u] = 0u;
    }
    for (PassId u : active_nodes) {
        if (const auto it = req_adj.find(u); it != req_adj.end()) {
            for (PassId prov : it->second) {
                if (active_nodes.count(prov) > 0u) {
                    // Edge prov -> u in execution order (provider must initialize before consumer).
                    dependents[prov].push_back(u);
                    ++indegree[u];
                }
            }
        }
    }

    auto cmp = [&](PassId a, PassId b) {
        return rank_key(a) < rank_key(b);
    };
    std::set<PassId, decltype(cmp)> ready(cmp);
    for (const auto & [pid, deg] : indegree) {
        if (deg == 0u) {
            ready.insert(pid);
        }
    }
    while (!ready.empty()) {
        const PassId cur = *ready.begin();
        ready.erase(ready.begin());
        rep.topological_order.push_back(cur);
        for (PassId dep : dependents[cur]) {
            if (--indegree[dep] == 0u) {
                ready.insert(dep);
            }
        }
    }

    rep.ok = true;
    rep.failure_kind = DependencyFailureKind::Ok;
    return rep;
}

std::vector<PassId> discover_auto_entry_candidates(
    const ExecutionFacts & facts,
    const std::vector<PassId> & excluded_passes) {
    std::vector<const PassDescriptor *> cands;
    for (const auto & desc : pass_registry()) {
        if (desc.is_meta_pass || !desc.participates_in_auto) {
            continue;
        }
        if (contains_pass_local(excluded_passes, desc.id)) {
            continue;
        }
        if (desc.activation_predicate != nullptr && !desc.activation_predicate(facts)) {
            continue;
        }
        cands.push_back(&desc);
    }
    std::sort(cands.begin(), cands.end(), [](const PassDescriptor * a, const PassDescriptor * b) {
        if (a->preferred_rank != b->preferred_rank) {
            return a->preferred_rank < b->preferred_rank;
        }
        return a->canonical_name < b->canonical_name;
    });
    std::vector<PassId> out;
    out.reserve(cands.size());
    for (const auto * d : cands) {
        out.push_back(d->id);
    }
    return out;
}

// ============================================================================
// Capability Provider Catalog, 4-Way Async Split & Missing-Capability Arbitration
// ============================================================================

const char * extension_purpose_name(ExtensionPurpose p) noexcept {
    switch (p) {
        case ExtensionPurpose::Base:              return "base";
        case ExtensionPurpose::Fix:               return "fix";
        case ExtensionPurpose::Tuning:            return "tuning";
        case ExtensionPurpose::MixedFixAndTuning: return "fix+tuning";
    }
    return "unknown";
}

const char * capability_demand_strength_name(CapabilityDemandStrength s) noexcept {
    switch (s) {
        case CapabilityDemandStrength::OptionalAccel:     return "optional_accel";
        case CapabilityDemandStrength::CandidateRequired: return "candidate_required";
        case CapabilityDemandStrength::SafetyGuard:       return "safety_guard";
    }
    return "unknown";
}

const char * capability_resolution_outcome_name(CapabilityResolutionOutcome o) noexcept {
    switch (o) {
        case CapabilityResolutionOutcome::ResolvedNative:     return "resolved_native";
        case CapabilityResolutionOutcome::ResolvedExtension:  return "resolved_extension";
        case CapabilityResolutionOutcome::FallbackToOrdinary: return "fallback_to_ordinary";
        case CapabilityResolutionOutcome::PruneCandidate:     return "prune_candidate";
        case CapabilityResolutionOutcome::RejectHardLock:     return "reject_hard_lock";
        case CapabilityResolutionOutcome::RejectSafetyGuard:  return "reject_safety_guard";
        case CapabilityResolutionOutcome::NotApplicable:      return "not_applicable";
    }
    return "unknown";
}

const std::vector<CapabilityProviderDescriptor> & capability_provider_catalog() {
    static const std::vector<CapabilityProviderDescriptor> kCatalog{
        // 14 compile-time ggml-ext providers
        {"common:sched", false, ExtensionPurpose::Base, "common",
         "sched:dynamic_node_skip", 1u, false, {},
         "Scheduler node-skip and cold-branch skip hooks"},
        {"hip:async_h2d", false, ExtensionPurpose::Base, "hip",
         "transfer:async_h2d", 2u, false, {},
         "ROCm HIP dual-stream asynchronous H2D transfer bridge"},
        {"cuda:async_h2d", false, ExtensionPurpose::Base, "cuda",
         "transfer:async_h2d", 2u, false, {},
         "CUDA dual-stream asynchronous H2D transfer bridge"},
        {"vulkan:async_h2d", false, ExtensionPurpose::Base, "vulkan",
         "transfer:async_h2d", 1u, false, {},
         "Vulkan dedicated transfer-queue asynchronous H2D bridge"},
        {"hip:kv_quant_warm", false, ExtensionPurpose::Base, "hip",
         "kv:quant_warm", 2u, false, {},
         "ROCm HIP quantized warm KV cache kernels"},
        {"cuda:kv_quant_warm", false, ExtensionPurpose::Base, "cuda",
         "kv:quant_warm", 2u, false, {},
         "CUDA quantized warm KV cache kernels"},
        {"vulkan:kv_quant_warm", false, ExtensionPurpose::Base, "vulkan",
         "kv:quant_warm", 1u, false, {},
         "Vulkan quantized warm KV cache shaders"},
        {"hip:fattn_kv_rows", false, ExtensionPurpose::Base, "hip",
         "op:fattn_kv_rows", 1u, false, {},
         "ROCm HIP FlashAttention kv_rows indirect indexing support"},
        {"hip:fattn_bias_scan_mask", false, ExtensionPurpose::Base, "hip",
         "op:fattn_bias_scan_mask", 1u, false, {},
         "ROCm HIP FlashAttention bias/mask scanning support"},
        {"metal:top_k_rows", false, ExtensionPurpose::Base, "metal",
         "op:metal_top_k_rows", 1u, false, {},
         "Apple Metal sparse top-k row selection kernel"},
        {"vulkan:adreno_q4k", false, ExtensionPurpose::Fix, "android_vulkan",
         "op:adreno_q4k_unpack_fix", 2u, true, {},
         "Adreno Vulkan Q4_K unpack8 shader correctness fix"},
        {"hip:rdna3_mmvq", false, ExtensionPurpose::MixedFixAndTuning, "hip",
         "op:rdna3_mmvq_q4k_q5k", 2u, true, {},
         "RDNA3 HIP Q4_K/Q5_K scale-read fix combined with per-instance batch mmvq tuning"},
        {"vulkan:inkling2_fusion", false, ExtensionPurpose::Tuning, "vulkan",
         "op:vulkan_inkling2_fusion", 2u, true, {},
         "Vulkan per-instance fused operator tuning for Inkling-2 workloads"},
        {"vulkan:mmid_small_batch", false, ExtensionPurpose::Tuning, "vulkan",
         "op:vulkan_mmid_small_batch", 2u, true, {},
         "Vulkan per-instance small-batch MUL_MAT_ID shader tuning"},
        // Upstream native verified providers
        {"native:sync_transfer", true, ExtensionPurpose::Base, "common",
         "transfer:sync_ordinary", 1u, false, {},
         "Upstream synchronous host-to-device copy path"},
        {"native:ordinary_merge_add", true, ExtensionPurpose::Base, "common",
         "sched:ordinary_merge_add", 1u, false, {},
         "Upstream ggml_add merge path without dynamic node skip"},
        {"native:cpu_pread", true, ExtensionPurpose::Base, "common",
         "io:pread_fallback", 1u, false, {},
         "Standard POSIX pread storage fallback"},
    };
    return kCatalog;
}

AsyncTransferCapabilitySplit evaluate_async_transfer_capability_split(
    BackendKind backend,
    const ExtCaps & ext_caps,
    bool is_type_c_paged_moe,
    bool model_traits_compatible) {
    AsyncTransferCapabilitySplit split{};
    split.backend = backend;
    split.has_common_sched = ext_caps.common_sched && (ext_caps.common_sched_abi >= 1u);
    split.common_sched_abi = ext_caps.common_sched_abi;

    std::uint8_t min_async_abi = 2u;
    if (backend == BackendKind::Hip) {
        split.has_backend_async_h2d = ext_caps.hip_async_h2d;
        split.backend_async_h2d_abi = ext_caps.hip_async_h2d_abi;
        min_async_abi = 2u;
        split.pinned_sync_eligible = ext_caps.hip_async_h2d && (ext_caps.hip_async_h2d_abi >= 2u);
    } else if (backend == BackendKind::Cuda) {
        split.has_backend_async_h2d = ext_caps.cuda_async_h2d;
        split.backend_async_h2d_abi = ext_caps.cuda_async_h2d_abi;
        min_async_abi = 2u;
        split.pinned_sync_eligible = ext_caps.cuda_async_h2d && (ext_caps.cuda_async_h2d_abi >= 3u);
    } else if (backend == BackendKind::Vulkan) {
        split.has_backend_async_h2d = ext_caps.vulkan_async_h2d;
        split.backend_async_h2d_abi = ext_caps.vulkan_async_h2d_abi;
        min_async_abi = 1u;
        split.pinned_sync_eligible = false;
    }

    const bool backend_async_abi_ok = split.has_backend_async_h2d && (split.backend_async_h2d_abi >= min_async_abi);

    // 4-way capability split:
    //   (1) neither -> sync_ordinary
    //   (2) common:sched only -> NEVER infer async H2D or dual branch
    //   (3) backend:async_h2d only -> async H2D + eligible dual branch via ordinary ggml_add, NO dynamic empty-branch skip
    //   (4) both -> async H2D + dual branch + dynamic empty-branch skip via sched hooks
    if (!backend_async_abi_ok) {
        split.async_h2d_eligible = false;
        split.dual_branch_eligible = false;
        split.dynamic_empty_branch_skip_eligible = false;
        split.merge_path = "sync_ordinary";
        if (split.has_common_sched) {
            split.reason = "common_sched_only_without_backend_async_h2d";
        } else if (split.has_backend_async_h2d) {
            split.reason = "backend_async_h2d_abi_below_minimum";
        } else {
            split.reason = "no_async_h2d_extension_compiled";
        }
        return split;
    }

    split.async_h2d_eligible = is_type_c_paged_moe;
    split.dual_branch_eligible = is_type_c_paged_moe && model_traits_compatible;
    if (!split.dual_branch_eligible) {
        split.dynamic_empty_branch_skip_eligible = false;
        split.merge_path = "sync_ordinary";
        split.reason = is_type_c_paged_moe
            ? "dual_branch_blocked_by_model_traits"
            : "async_h2d_compiled_but_workload_not_type_c_paged";
        return split;
    }

    if (split.has_common_sched) {
        split.dynamic_empty_branch_skip_eligible = true;
        split.merge_path = "sched_inplace_skip";
        split.reason = "backend_async_h2d_plus_common_sched_full_pipeline";
    } else {
        split.dynamic_empty_branch_skip_eligible = false;
        split.merge_path = "ordinary_ggml_add";
        split.reason = "backend_async_h2d_only_ordinary_merge_without_dynamic_skip";
    }
    return split;
}

CapabilityResolutionRecord arbitrate_capability_demand(
    const CapabilityDemand & demand,
    const ExecutionFacts & facts,
    const ExtCaps & ext_caps) {
    CapabilityResolutionRecord rec{};
    rec.consumer = demand.consumer;
    rec.capability_id = demand.capability_id;
    rec.strength = demand.strength;
    rec.required_min_abi_version = demand.min_abi_version;
    rec.device_stable_id = demand.device_stable_id;
    rec.op_scope = demand.op_scope;
    rec.current_ext_profile = format_ext_profile_local(ext_caps);

    const BackendKind eff_backend = demand.target_backend.value_or(facts.topology.backend);

    // Locate matching catalog providers for this capability and backend.
    const CapabilityProviderDescriptor * compiled_ext = nullptr;
    std::uint8_t compiled_ext_abi = 0u;
    const CapabilityProviderDescriptor * matching_uncompiled_ext = nullptr;
    const CapabilityProviderDescriptor * native_prov = nullptr;
    bool abi_too_old = false;

    for (const auto & p : capability_provider_catalog()) {
        if (p.capability_id != demand.capability_id) {
            continue;
        }
        if (!provider_matches_backend(p.target_platform, eff_backend, facts)) {
            continue;
        }
        if (p.is_native) {
            native_prov = &p;
            continue;
        }
        std::uint8_t abi = 0u;
        const bool is_comp = ext_provider_compiled_and_abi(p.provider_id, ext_caps, abi);
        if (is_comp) {
            rec.direct_patch_in_binary = rec.direct_patch_in_binary || p.direct_kernel_or_shader_patch;
            const std::uint8_t req_abi = std::max(demand.min_abi_version, p.min_abi_version);
            if (abi >= req_abi) {
                compiled_ext = &p;
                compiled_ext_abi = abi;
            } else {
                abi_too_old = true;
                matching_uncompiled_ext = &p;
                compiled_ext_abi = abi;
            }
        } else if (matching_uncompiled_ext == nullptr) {
            matching_uncompiled_ext = &p;
        }
    }

    // Row 4: Safety precondition / correctness guard first (hard locks NEVER bypass safety guards).
    if (demand.strength == CapabilityDemandStrength::SafetyGuard || !demand.safety_precondition_met) {
        if (compiled_ext != nullptr && demand.device_or_op_applicable) {
            rec.outcome = CapabilityResolutionOutcome::ResolvedExtension;
            rec.selected_provider = compiled_ext->provider_id;
            rec.actual_abi_version = compiled_ext_abi;
            rec.reason = "safety_fix_compiled_and_applicable";
            return rec;
        }
        if (native_prov != nullptr && demand.device_or_op_applicable && demand.safety_precondition_met) {
            rec.outcome = CapabilityResolutionOutcome::ResolvedNative;
            rec.selected_provider = native_prov->provider_id;
            rec.actual_abi_version = native_prov->min_abi_version;
            rec.reason = "verified_native_safety_provider";
            return rec;
        }
        if (demand.safety_restriction_available && !demand.is_hard_locked) {
            rec.outcome = CapabilityResolutionOutcome::FallbackToOrdinary;
            rec.selected_provider = "restricted_safe_path";
            rec.actual_abi_version = compiled_ext_abi;
            rec.g6_rebuild_required = false;
            if (matching_uncompiled_ext != nullptr) {
                rec.required_ext_id = matching_uncompiled_ext->provider_id;
            }
            rec.reason = "safety_precondition_unmet_applied_safe_restriction";
            return rec;
        }
        rec.outcome = CapabilityResolutionOutcome::RejectSafetyGuard;
        rec.selected_provider = "none";
        rec.actual_abi_version = compiled_ext_abi;
        // Suggest G6 rebuild ONLY when replacing binary can supply missing fix/ABI for an applicable device.
        if (demand.device_or_op_applicable && matching_uncompiled_ext != nullptr) {
            rec.g6_rebuild_required = true;
            rec.required_ext_id = matching_uncompiled_ext->provider_id;
            rec.reason = abi_too_old
                ? "safety_guard_rejected_extension_abi_too_old_g6_rebuild_required"
                : "safety_guard_rejected_missing_fix_extension_g6_rebuild_required";
        } else {
            rec.g6_rebuild_required = false;
            rec.reason = "safety_guard_rejected_device_or_op_unsafe_cannot_bypass_lock";
        }
        return rec;
    }

    // Row 3: Compiled extension present, check device/op applicability.
    if (compiled_ext != nullptr && demand.device_or_op_applicable) {
        rec.outcome = CapabilityResolutionOutcome::ResolvedExtension;
        rec.selected_provider = compiled_ext->provider_id;
        rec.actual_abi_version = compiled_ext_abi;
        rec.reason = "compiled_extension_applicable";
        return rec;
    }
    if (native_prov != nullptr && demand.device_or_op_applicable) {
        rec.outcome = CapabilityResolutionOutcome::ResolvedNative;
        rec.selected_provider = native_prov->provider_id;
        rec.actual_abi_version = native_prov->min_abi_version;
        rec.reason = "verified_native_provider";
        return rec;
    }

    // Distinguish compiled-but-device-inapplicable (NO bogus G6 rebuild hint!) vs missing-from-binary/old-ABI (G6 hint).
    const bool compiled_but_inapplicable = (compiled_ext != nullptr && !demand.device_or_op_applicable);
    const bool rebuild_can_fix = !compiled_but_inapplicable && demand.device_or_op_applicable &&
                                 (matching_uncompiled_ext != nullptr);
    if (rebuild_can_fix) {
        rec.required_ext_id = matching_uncompiled_ext->provider_id;
    }
    rec.actual_abi_version = compiled_ext_abi;

    // Row 1: Optional acceleration with verified ordinary path.
    if (demand.strength == CapabilityDemandStrength::OptionalAccel) {
        if (!demand.is_hard_locked && demand.has_verified_ordinary_fallback) {
            rec.outcome = CapabilityResolutionOutcome::FallbackToOrdinary;
            rec.selected_provider = "native:ordinary_path";
            rec.g6_rebuild_required = false;
            rec.reason = compiled_but_inapplicable
                ? "optional_accel_inapplicable_to_device_or_op_fallback_ordinary"
                : (abi_too_old ? "optional_accel_abi_below_min_fallback_ordinary"
                               : "optional_accel_not_compiled_fallback_ordinary");
            return rec;
        }
        rec.outcome = CapabilityResolutionOutcome::RejectHardLock;
        rec.selected_provider = "none";
        rec.g6_rebuild_required = rebuild_can_fix;
        rec.reason = compiled_but_inapplicable
            ? "hard_locked_accel_inapplicable_to_device_or_op"
            : (abi_too_old ? "hard_locked_accel_abi_below_min_g6_rebuild_required"
                           : "hard_locked_accel_missing_in_binary_g6_rebuild_required");
        return rec;
    }

    // Row 2: Candidate-required capability has no legal provider.
    if (demand.is_hard_locked) {
        rec.outcome = CapabilityResolutionOutcome::RejectHardLock;
        rec.selected_provider = "none";
        rec.g6_rebuild_required = rebuild_can_fix;
        rec.reason = compiled_but_inapplicable
            ? "required_capability_inapplicable_to_device_or_op"
            : (abi_too_old ? "required_capability_abi_below_min_g6_rebuild_required"
                           : "required_capability_missing_in_binary_g6_rebuild_required");
    } else {
        rec.outcome = CapabilityResolutionOutcome::PruneCandidate;
        rec.selected_provider = "none";
        rec.g6_rebuild_required = rebuild_can_fix;
        rec.reason = compiled_but_inapplicable
            ? "pruned_candidate_capability_inapplicable_to_device_or_op"
            : (abi_too_old ? "pruned_candidate_capability_abi_below_min"
                           : "pruned_candidate_capability_not_compiled");
    }
    return rec;
}

std::vector<CapabilityResolutionRecord> evaluate_candidate_capabilities(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    const CandidatePlan & candidate,
    AsyncTransferCapabilitySplit & out_async_split,
    std::vector<ConflictDiagnostic> & out_diags) {
    std::vector<CapabilityResolutionRecord> out;

    const bool paged_active = (candidate.paged_layers > 0u) &&
        !contains_pass_local(request.explicit_disable_passes, PassId::MoePagedPool);
    const bool is_type_c_paged = paged_active &&
        (candidate.derived_env_class == PolicyEnvClass::TypeC ||
         (candidate.derived_env_class == PolicyEnvClass::TypeA &&
          facts.topology.physical_topology == PhysicalTopology::DiscreteGpu));
    const bool traits_ok = !facts.model.has_expert_bias && !facts.model.has_mmid_down_bf16;

    out_async_split = evaluate_async_transfer_capability_split(
        facts.topology.backend, facts.topology.ext_caps, is_type_c_paged, traits_ok);

    // 1. Async H2D transfer capability arbitration (HIP/CUDA/Vulkan only).
    if (facts.topology.backend == BackendKind::Hip ||
        facts.topology.backend == BackendKind::Cuda ||
        facts.topology.backend == BackendKind::Vulkan) {
        const auto h2d_it = request.field_intents.find("pass.moe.async_pipeline.h2d");
        const auto db_it = request.field_intents.find("pass.moe.async_pipeline.dual_branch");
        const bool h2d_locked_on =
            (h2d_it != request.field_intents.end() &&
             h2d_it->second.intent_state == ValueIntentState::ExplicitValue &&
             h2d_it->second.resolved_literal == "on");
        const bool db_locked_on =
            (db_it != request.field_intents.end() &&
             db_it->second.intent_state == ValueIntentState::ExplicitValue &&
             db_it->second.resolved_literal == "on");

        CapabilityDemand d_h2d{};
        d_h2d.consumer = "moe.async_pipeline.h2d";
        d_h2d.capability_id = "transfer:async_h2d";
        d_h2d.strength = (h2d_locked_on || db_locked_on)
            ? CapabilityDemandStrength::CandidateRequired
            : CapabilityDemandStrength::OptionalAccel;
        d_h2d.min_abi_version = (facts.topology.backend == BackendKind::Vulkan) ? 1u : 2u;
        d_h2d.is_hard_locked = h2d_locked_on || db_locked_on;
        d_h2d.locked_scope = db_locked_on ? "pass.moe.async_pipeline.dual_branch=on" : "pass.moe.async_pipeline.h2d=on";
        d_h2d.has_verified_ordinary_fallback = true;
        d_h2d.target_backend = facts.topology.backend;
        d_h2d.device_stable_id = facts.topology.devices.empty()
            ? std::string{}
            : facts.topology.devices.front().stable_device_id;
        d_h2d.op_scope = "expert_h2d_transfer";
        d_h2d.device_or_op_applicable = is_type_c_paged && (!db_locked_on || traits_ok);
        auto r_h2d = arbitrate_capability_demand(d_h2d, facts, facts.topology.ext_caps);
        if (r_h2d.outcome == CapabilityResolutionOutcome::RejectHardLock) {
            push_comp_diag(out_diags, "hard_conflict",
                           r_h2d.g6_rebuild_required ? "capability_missing_g6_rebuild_required" : "capability_device_inapplicable",
                           d_h2d.locked_scope, r_h2d.reason,
                           "locked async H2D capability unavailable (" + r_h2d.reason + ")",
                           r_h2d.g6_rebuild_required
                               ? "rebuild with " + r_h2d.required_ext_id + " or relax async H2D lock"
                               : "set async H2D / dual_branch to \"auto\" or \"off\" for this device/workload");
        }
        out.push_back(std::move(r_h2d));

        // 2. Dynamic empty-branch skip capability (common:sched) — strictly optional, NEVER coupled to async_h2d!
        CapabilityDemand d_skip{};
        d_skip.consumer = "moe.async_pipeline.dynamic_empty_branch_skip";
        d_skip.capability_id = "sched:dynamic_node_skip";
        d_skip.strength = CapabilityDemandStrength::OptionalAccel;
        d_skip.min_abi_version = 1u;
        d_skip.is_hard_locked = false;
        d_skip.has_verified_ordinary_fallback = true;
        d_skip.target_backend = facts.topology.backend;
        d_skip.device_stable_id = facts.topology.devices.empty()
            ? std::string{}
            : facts.topology.devices.front().stable_device_id;
        d_skip.op_scope = "miss_branch_dynamic_skip";
        d_skip.device_or_op_applicable = out_async_split.dual_branch_eligible;
        out.push_back(arbitrate_capability_demand(d_skip, facts, facts.topology.ext_caps));
    }

    // 3. Adreno Q4_K correctness fix guard: hardware limit stays active even without optional extensions.
    if (guard_hw_compat_adreno_active(facts)) {
        const std::uint64_t all_q = facts.model.non_expert_quant_mask | facts.model.expert_quant_mask;
        const bool q4k_sensitive = has_unpack8_sensitive_quant_local(all_q) ||
                                   facts.model.has_scaled_quant_experts;
        if (q4k_sensitive) {
            CapabilityDemand d_adr{};
            d_adr.consumer = "guard.hw_compat.adreno_q4k";
            d_adr.capability_id = "op:adreno_q4k_unpack_fix";
            d_adr.strength = CapabilityDemandStrength::SafetyGuard;
            d_adr.min_abi_version = 2u;
            d_adr.is_hard_locked = false;
            d_adr.target_backend = BackendKind::Vulkan;
            for (const auto & d : facts.topology.devices) {
                if (d.is_adreno) {
                    d_adr.device_stable_id = d.stable_device_id;
                    break;
                }
            }
            d_adr.op_scope = "adreno_q4k_unpack8";
            d_adr.device_or_op_applicable = true;
            d_adr.safety_precondition_met = facts.topology.ext_caps.vulkan_adreno_q4k &&
                                            facts.topology.ext_caps.vulkan_adreno_q4k_abi >= 2u;
            d_adr.safety_restriction_available = true; // adreno_max_ubatch <= 8 restriction
            out.push_back(arbitrate_capability_demand(d_adr, facts, facts.topology.ext_caps));
        }
    }

    // 4. Direct-patch audit visibility for per-instance kernel tuning extensions when compiled.
    if (facts.topology.backend == BackendKind::Hip && facts.topology.ext_caps.hip_rdna3_mmvq) {
        CapabilityDemand d_rdna3{};
        d_rdna3.consumer = "backend.kernel_tuning.hip_rdna3_mmvq";
        d_rdna3.capability_id = "op:rdna3_mmvq_q4k_q5k";
        d_rdna3.strength = CapabilityDemandStrength::OptionalAccel;
        d_rdna3.min_abi_version = 2u;
        d_rdna3.target_backend = BackendKind::Hip;
        d_rdna3.op_scope = "q4_k_q5_k_mmvq";
        bool any_rdna3 = false;
        for (const auto & d : facts.topology.devices) {
            if (d.gpu_arch.rfind("gfx11", 0u) == 0u) {
                any_rdna3 = true;
                d_rdna3.device_stable_id = d.stable_device_id;
                break;
            }
        }
        d_rdna3.device_or_op_applicable = any_rdna3;
        out.push_back(arbitrate_capability_demand(d_rdna3, facts, facts.topology.ext_caps));
    }
    if (facts.topology.backend == BackendKind::Vulkan && facts.topology.ext_caps.vulkan_fused_ops) {
        CapabilityDemand d_ink{};
        d_ink.consumer = "backend.kernel_tuning.vk_inkling2_fusion";
        d_ink.capability_id = "op:vulkan_inkling2_fusion";
        d_ink.strength = CapabilityDemandStrength::OptionalAccel;
        d_ink.min_abi_version = 2u;
        d_ink.target_backend = BackendKind::Vulkan;
        d_ink.op_scope = "inkling2_graph_fusion";
        if (!facts.topology.devices.empty()) {
            d_ink.device_stable_id = facts.topology.devices[0].stable_device_id;
        }
        d_ink.device_or_op_applicable = !facts.topology.devices.empty();
        out.push_back(arbitrate_capability_demand(d_ink, facts, facts.topology.ext_caps));
    }
    if (facts.topology.backend == BackendKind::Vulkan && facts.topology.ext_caps.vulkan_mmid_small_batch) {
        CapabilityDemand d_mmid{};
        d_mmid.consumer = "backend.kernel_tuning.vk_mmid_small_batch";
        d_mmid.capability_id = "op:vulkan_mmid_small_batch";
        d_mmid.strength = CapabilityDemandStrength::OptionalAccel;
        d_mmid.min_abi_version = 2u;
        d_mmid.target_backend = BackendKind::Vulkan;
        d_mmid.op_scope = "mmid_small_batch_coalesced";
        if (!facts.topology.devices.empty()) {
            d_mmid.device_stable_id = facts.topology.devices[0].stable_device_id;
        }
        d_mmid.device_or_op_applicable = !facts.topology.devices.empty();
        out.push_back(arbitrate_capability_demand(d_mmid, facts, facts.topology.ext_caps));
    }

    return out;
}

// ============================================================================
// Single-Source Expert Cache Policy Resolver
// ============================================================================

ExpertCachePolicyDecision resolve_expert_cache_policy_decision(
    const RequestedConfig & request,
    bool is_manual_mode,
    bool paged_active,
    bool user_touched_vram_policy,
    const FieldProvenance * policy_prov,
    const FieldProvenance * antipingpong_prov) {
    ExpertCachePolicyDecision dec{};
    const bool explicit_dis = contains_pass_local(request.explicit_disable_passes, PassId::MoeVramPolicy);
    const std::string raw_pol = policy_prov ? policy_prov->resolved_literal : std::string("lru");
    const std::string norm_pol = (raw_pol == "2q") ? std::string("freq") : raw_pol;
    dec.requested_policy = norm_pol;

    if (explicit_dis) {
        dec.pass_active = false;
        dec.audit_reason = "explicitly_disabled";
        dec.planned_policy = "lru";
        dec.origin = "excluded_fallback_base_lru";
        dec.locked = false;
        dec.l1l2_antipingpong = false;
        dec.hot_snapshot_code = 0u;
        return dec;
    }

    if (!paged_active) {
        dec.pass_active = false;
        dec.audit_reason = "pruned_no_paged_pool";
        dec.planned_policy = "lru";
        dec.origin = "inactive_no_paged_pool";
        dec.locked = false;
        dec.l1l2_antipingpong = false;
        dec.hot_snapshot_code = 0u;
        return dec;
    }

    if (is_manual_mode && !user_touched_vram_policy) {
        // Strict manual mode separates necessary basic paged replacement (LRU) from optional
        // moe.vram_policy enhancements (freq_2q / prefetch / anti-pingpong).
        dec.pass_active = false;
        dec.audit_reason = "manual_mode_not_requested";
        dec.planned_policy = "lru";
        dec.origin = "manual_base_paged_pool_lru";
        dec.locked = false;
        dec.l1l2_antipingpong = false;
        dec.hot_snapshot_code = 0u;
        return dec;
    }

    dec.pass_active = true;
    dec.audit_reason = "active_with_paged_pool";
    dec.planned_policy = (norm_pol == "freq" || norm_pol == "auto" || norm_pol == "lru") ? norm_pol : "lru";
    if (policy_prov != nullptr &&
        (policy_prov->intent_state == ValueIntentState::ExplicitValue ||
         policy_prov->intent_state == ValueIntentState::ExplicitAuto) &&
        is_user_explicit_source_local(policy_prov->source)) {
        dec.origin = (policy_prov->intent_state == ValueIntentState::ExplicitAuto)
            ? "explicit_user_auto_delegation"
            : "explicit_user";
        dec.locked = (policy_prov->intent_state == ValueIntentState::ExplicitValue);
    } else if (policy_prov != nullptr && policy_prov->source == ValueSource::MetaPresetLayer) {
        dec.origin = "meta_preset";
        dec.locked = false;
    } else if (policy_prov != nullptr && policy_prov->source == ValueSource::AutoOptLayer) {
        dec.origin = "auto_opt_delegation";
        dec.locked = false;
    } else {
        dec.origin = "schema_default";
        dec.locked = false;
    }
    dec.l1l2_antipingpong = (antipingpong_prov != nullptr)
        ? (antipingpong_prov->resolved_literal == "true")
        : true;
    if (dec.planned_policy == "freq") {
        dec.hot_snapshot_code = 2u;
    } else if (dec.planned_policy == "auto") {
        dec.hot_snapshot_code = 1u;
    } else {
        dec.hot_snapshot_code = 0u;
    }
    return dec;
}

// ============================================================================
// Offline Deterministic Replay Bundle & Tightening-Only Recipe Verification
// ============================================================================

std::string serialize_replay_bundle_json(const ReplayBundle & bundle) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"solver_version\":" << json_escape_local(bundle.solver_version)
        << ",\"preset_table_version\":" << json_escape_local(bundle.preset_table_version)
        << ",\"build_identity\":{"
        << "\"engine_commit\":" << json_escape_local(bundle.build_identity.engine_commit)
        << ",\"engine_tree\":" << json_escape_local(bundle.build_identity.engine_tree)
        << ",\"adapter_patch_sha256\":" << json_escape_local(bundle.build_identity.adapter_patch_sha256)
        << ",\"ext_profile\":" << json_escape_local(bundle.build_identity.ext_profile)
        << "}"
        << ",\"raw_config_sources\":[";
    for (std::size_t i = 0u; i < bundle.raw_config_sources.size(); ++i) {
        if (i > 0u) oss << ",";
        oss << "{\"label\":" << json_escape_local(bundle.raw_config_sources[i].first)
            << ",\"content_bytes\":" << bundle.raw_config_sources[i].second.size() << "}";
    }
    oss << "],\"relevant_env_inputs\":{";
    {
        bool first = true;
        for (const auto & [k, v] : bundle.relevant_env_inputs) {
            if (!first) oss << ",";
            first = false;
            oss << json_escape_local(k) << ":" << json_escape_local(v);
        }
    }
    oss << "},\"device_count\":" << bundle.facts.topology.devices.size()
        << ",\"attempt_count\":" << bundle.attempt_trace.size()
        << ",\"attempts\":[";
    for (std::size_t i = 0u; i < bundle.attempt_trace.size(); ++i) {
        if (i > 0u) oss << ",";
        const auto & a = bundle.attempt_trace[i];
        oss << "{\"attempt_id\":" << a.attempt_id
            << ",\"expected_candidate_id\":" << json_escape_local(a.expected_candidate_id)
            << ",\"expected_dedup_key\":" << json_escape_local(a.expected_dedup_key)
            << ",\"simulate_success\":" << (a.simulate_success ? "true" : "false")
            << "}";
    }
    oss << "]}";
    return oss.str();
}

ReplayEvaluationResult evaluate_replay_bundle_deterministic(const ReplayBundle & bundle) {
    ReplayEvaluationResult res{};
    RequestedConfig req = bundle.request;
    req.desktop_policy_locks = bundle.policy_locks;

    PoolReservationLedger local_ledger;
    PlanSession session(req, bundle.facts, /*model_load_epoch=*/1u, &local_ledger);

    const std::size_t max_steps = bundle.attempt_trace.empty() ? 1u : bundle.attempt_trace.size();
    for (std::size_t i = 0u; i < max_steps; ++i) {
        CandidatePlan cand{};
        std::vector<ConflictDiagnostic> diags;
        if (!session.next_candidate(cand, diags)) {
            res.ok = false;
            res.mismatches.push_back("attempt_" + std::to_string(i) + ": next_candidate returned false");
            res.deterministic_match = false;
            break;
        }
        res.candidate_ids.push_back(cand.candidate_id);
        res.dedup_keys.push_back(cand.execution_dedup_key);

        if (i < bundle.attempt_trace.size()) {
            const auto & expected = bundle.attempt_trace[i];
            if (!expected.expected_candidate_id.empty() && cand.candidate_id != expected.expected_candidate_id) {
                res.deterministic_match = false;
                res.mismatches.push_back("attempt_" + std::to_string(i) + ": candidate_id mismatch expected=" +
                                         expected.expected_candidate_id + " actual=" + cand.candidate_id);
            }
            if (!expected.expected_dedup_key.empty() && cand.execution_dedup_key != expected.expected_dedup_key) {
                res.deterministic_match = false;
                res.mismatches.push_back("attempt_" + std::to_string(i) + ": dedup_key mismatch expected=" +
                                         expected.expected_dedup_key + " actual=" + cand.execution_dedup_key);
            }
            if (expected.receipt.has_value()) {
                PostLoadLedger l = *expected.receipt;
                const std::uint64_t orig_sid = l.session_id;
                l.session_id = cand.session_id;
                l.attempt_id = cand.attempt_id;
                l.candidate_id = cand.candidate_id;
                for (auto & v : l.actual_alloc_views) {
                    if (v.owner_session_id == orig_sid) {
                        v.owner_session_id = cand.session_id;
                    }
                    if (v.root_scope == AllocRootScope::ContextRoot && v.root_owner_id == orig_sid) {
                        v.root_owner_id = cand.session_id;
                    }
                }
                ExecutionPlan pub{};
                std::vector<ConflictDiagnostic> fdiags;
                const bool fin_ok = session.finalize_attempt(l, pub, fdiags);
                if (fin_ok) {
                    res.published = true;
                    break;
                }
                if (expected.simulate_success) {
                    res.ok = false;
                    res.deterministic_match = false;
                    res.mismatches.push_back("attempt_" + std::to_string(i) + ": expected publish succeeded but failed");
                    break;
                }
            } else if (!expected.simulate_success) {
                PostLoadLedger fail_l = make_post_load_ledger_for_candidate(cand);
                fail_l.failure_kind = (expected.injected_failure_kind != PlanFailureKind::None)
                    ? expected.injected_failure_kind
                    : PlanFailureKind::CandidateIncompatible;
                fail_l.failure_scope = expected.injected_failure_scope;
                ExecutionPlan unused{};
                std::vector<ConflictDiagnostic> fdiags;
                (void) session.finalize_attempt(fail_l, unused, fdiags);
            }
        }
    }

    res.ok = res.ok && res.deterministic_match;
    res.summary = res.ok
        ? ("replay_deterministic_match(attempts=" + std::to_string(res.candidate_ids.size()) +
           ",published=" + std::string(res.published ? "true" : "false") + ")")
        : ("replay_mismatch(count=" + std::to_string(res.mismatches.size()) + ")");
    return res;
}

bool verify_recipe_roundtrip_tightening_only(const RequestedConfig & original,
                                             const RequestedConfig & reloaded,
                                             std::vector<std::string> & out_violations) {
    auto is_recipe_src = [](ValueSource s) noexcept -> bool {
        return s == ValueSource::Cli || s == ValueSource::ConfigFile || s == ValueSource::ConfigDir;
    };

    // 1. Exported exclusions (-pass) from recipe-eligible sources must never be lost.
    for (PassId pid : original.explicit_disable_passes) {
        const auto pit = original.pass_directive_provenance.find(pid);
        if (pit != original.pass_directive_provenance.end() && !is_recipe_src(pit->second.source)) {
            continue;
        }
        if (!contains_pass_local(reloaded.explicit_disable_passes, pid)) {
            out_violations.push_back("lost_explicit_exclusion:-" + std::string(pass_id_name(pid)));
        }
    }

    // 2. Hard plan locks (strict_exact, strict_tuning, manual entry mode) must never be relaxed.
    if (original.strict_exact && (!original.strict_exact_explicit || is_recipe_src(original.strict_exact_source)) &&
        !reloaded.strict_exact) {
        out_violations.push_back("relaxed_strict_exact_lock");
    }
    if (original.strict_tuning && (!original.strict_tuning_explicit || is_recipe_src(original.strict_tuning_source)) &&
        !reloaded.strict_tuning) {
        out_violations.push_back("relaxed_strict_tuning_lock");
    }
    if (original.entry_mode == EntryMode::Manual &&
        (!original.entry_mode_explicit || is_recipe_src(original.entry_mode_source)) &&
        reloaded.entry_mode != EntryMode::Manual) {
        out_violations.push_back("relaxed_manual_entry_mode");
    }

    // 3. ExplicitAuto delegations must stay ExplicitAuto (never hardened into a concrete literal lock).
    for (const auto & [qk, prov] : original.field_intents) {
        if (!is_recipe_src(prov.source)) {
            continue;
        }
        if (prov.intent_state == ValueIntentState::ExplicitAuto) {
            const auto rit = reloaded.field_intents.find(qk);
            if (rit == reloaded.field_intents.end() ||
                rit->second.intent_state != ValueIntentState::ExplicitAuto) {
                out_violations.push_back("delegation_turned_into_lock_or_lost:" + qk);
            }
        }
    }

    // 4. Env-only fields must never leak into the reloaded recipe.
    for (const auto & [qk, prov] : original.field_intents) {
        if (prov.source == ValueSource::Env) {
            const auto rit = reloaded.field_intents.find(qk);
            if (rit != reloaded.field_intents.end() &&
                rit->second.intent_state != ValueIntentState::Unset) {
                out_violations.push_back("env_field_leaked_into_recipe:" + qk);
            }
        }
    }

    // 5. Trusted permission grants must never be exported into recipes.
    for (const auto & [qk, prov] : reloaded.field_intents) {
        if ((qk == "pass.guard.desktop_vram.allow_headless_override" ||
             qk == "pass.guard.desktop_vram.allow_uma_relax") &&
            prov.resolved_literal == "true") {
            out_violations.push_back("trusted_policy_grant_leaked_into_recipe:" + qk);
        }
    }
    for (const auto & [dev_id, dev_map] : reloaded.desktop_vram_device_intents) {
        for (const auto & [k, prov] : dev_map) {
            if ((k == "allow_headless_override" || k == "allow_uma_relax") &&
                prov.resolved_literal == "true") {
                out_violations.push_back("per_device_trusted_grant_leaked:" + dev_id + "." + k);
            }
        }
    }

    return out_violations.empty();
}

} // namespace ppr
