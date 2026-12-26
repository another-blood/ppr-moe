#include "ppr/execution_ledger.hpp"
#include "ppr/pass_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef PPR_BUILD_ENGINE_COMMIT
#define PPR_BUILD_ENGINE_COMMIT ""
#endif
#ifndef PPR_BUILD_ENGINE_TREE
#define PPR_BUILD_ENGINE_TREE ""
#endif
#ifndef PPR_BUILD_ADAPTER_PATCH_SHA256
#define PPR_BUILD_ADAPTER_PATCH_SHA256 ""
#endif
#ifndef PPR_BUILD_TARGET
#define PPR_BUILD_TARGET ""
#endif
#ifndef PPR_BUILD_EXT_REQUEST
#define PPR_BUILD_EXT_REQUEST ""
#endif
#ifndef PPR_BUILD_EXT_DEFAULT_TABLE_VERSION
#define PPR_BUILD_EXT_DEFAULT_TABLE_VERSION ""
#endif

namespace ppr {

namespace {

constexpr std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > (std::numeric_limits<std::uint64_t>::max() - b))
        ? std::numeric_limits<std::uint64_t>::max()
        : (a + b);
}

constexpr std::uint64_t sat_sub_u64(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

bool is_pow2_u64(std::uint64_t v) noexcept {
    return v > 0ULL && ((v & (v - 1ULL)) == 0ULL);
}

void add_finding(std::vector<LedgerFinding> & out,
                 LedgerFindingSeverity sev,
                 std::string code,
                 std::string rule_id,
                 std::string subject,
                 std::string expected,
                 std::string actual,
                 std::string detail) {
    LedgerFinding f{};
    f.severity = sev;
    f.code = std::move(code);
    f.rule_id = std::move(rule_id);
    f.subject = std::move(subject);
    f.expected = std::move(expected);
    f.actual = std::move(actual);
    f.detail = std::move(detail);
    out.push_back(std::move(f));
}

std::string build_ext_profile_from_caps(const ExtCaps & ec) {
    if (!ec.any_enabled()) {
        return "core-0diff";
    }
    std::string s;
    auto append = [&](const char * tag) {
        if (!s.empty()) {
            s.push_back(',');
        }
        s.append(tag);
    };
    if (ec.common_sched) append("common:sched");
    if (ec.hip_async_h2d) append("hip:async_h2d");
    if (ec.cuda_async_h2d) append("cuda:async_h2d");
    if (ec.vulkan_async_h2d) append("vulkan:async_h2d");
    if (ec.vulkan_adreno_q4k) append("vulkan:adreno_q4k");
    if (ec.vulkan_fused_ops) append("vulkan:inkling2_fusion");
    if (ec.vulkan_kv_quant_warm) append("vulkan:kv_quant_warm");
    if (ec.vulkan_mmid_small_batch) append("vulkan:mmid_small_batch");
    if (ec.hip_kv_quant_warm) append("hip:kv_quant_warm");
    if (ec.cuda_kv_quant_warm) append("cuda:kv_quant_warm");
    if (ec.hip_fattn_kv_rows) append("hip:fattn_kv_rows");
    if (ec.hip_fattn_bias_scan_mask) append("hip:fattn_bias_scan_mask");
    if (ec.hip_rdna3_mmvq) append("hip:rdna3_mmvq");
    if (ec.metal_top_k_rows) append("metal:top_k_rows");
    return s;
}

bool ext_caps_equal(const ExtCaps & a, const ExtCaps & b) noexcept {
    return a.common_sched == b.common_sched &&
           a.hip_async_h2d == b.hip_async_h2d &&
           a.cuda_async_h2d == b.cuda_async_h2d &&
           a.vulkan_async_h2d == b.vulkan_async_h2d &&
           a.vulkan_adreno_q4k == b.vulkan_adreno_q4k &&
           a.vulkan_fused_ops == b.vulkan_fused_ops &&
           a.vulkan_kv_quant_warm == b.vulkan_kv_quant_warm &&
           a.vulkan_mmid_small_batch == b.vulkan_mmid_small_batch &&
           a.hip_kv_quant_warm == b.hip_kv_quant_warm &&
           a.cuda_kv_quant_warm == b.cuda_kv_quant_warm &&
           a.hip_fattn_kv_rows == b.hip_fattn_kv_rows &&
           a.hip_fattn_bias_scan_mask == b.hip_fattn_bias_scan_mask &&
           a.hip_rdna3_mmvq == b.hip_rdna3_mmvq &&
           a.metal_top_k_rows == b.metal_top_k_rows &&
           a.common_sched_abi == b.common_sched_abi &&
           a.hip_async_h2d_abi == b.hip_async_h2d_abi &&
           a.cuda_async_h2d_abi == b.cuda_async_h2d_abi &&
           a.vulkan_async_h2d_abi == b.vulkan_async_h2d_abi &&
           a.vulkan_adreno_q4k_abi == b.vulkan_adreno_q4k_abi &&
           a.vulkan_fused_ops_abi == b.vulkan_fused_ops_abi &&
           a.vulkan_kv_quant_warm_abi == b.vulkan_kv_quant_warm_abi &&
           a.vulkan_mmid_small_batch_abi == b.vulkan_mmid_small_batch_abi &&
           a.hip_kv_quant_warm_abi == b.hip_kv_quant_warm_abi &&
           a.cuda_kv_quant_warm_abi == b.cuda_kv_quant_warm_abi &&
           a.hip_fattn_kv_rows_abi == b.hip_fattn_kv_rows_abi &&
           a.hip_fattn_bias_scan_mask_abi == b.hip_fattn_bias_scan_mask_abi &&
           a.hip_rdna3_mmvq_abi == b.hip_rdna3_mmvq_abi &&
           a.metal_top_k_rows_abi == b.metal_top_k_rows_abi;
}

std::vector<std::uint32_t> sorted_dedup_layers(std::vector<std::uint32_t> layers, bool & had_duplicates) {
    std::sort(layers.begin(), layers.end());
    const auto new_end = std::unique(layers.begin(), layers.end());
    had_duplicates = (new_end != layers.end());
    layers.erase(new_end, layers.end());
    return layers;
}

bool layers_disjoint(const std::vector<std::uint32_t> & sorted_a,
                     const std::vector<std::uint32_t> & sorted_b) noexcept {
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < sorted_a.size() && j < sorted_b.size()) {
        if (sorted_a[i] == sorted_b[j]) {
            return false;
        }
        if (sorted_a[i] < sorted_b[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return true;
}

std::string format_layer_set(const std::vector<std::uint32_t> & layers) {
    std::ostringstream os;
    os << "[";
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (i > 0u) os << ",";
        os << layers[i];
    }
    os << "]";
    return os.str();
}

std::string json_escape_local(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 2u);
    out.push_back('"');
    for (unsigned char ch : sv) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    static constexpr char kHex[] = "0123456789abcdef";
                    buf[0] = '\\'; buf[1] = 'u'; buf[2] = '0'; buf[3] = '0';
                    buf[4] = kHex[(ch >> 4u) & 0x0Fu];
                    buf[5] = kHex[ch & 0x0Fu];
                    buf[6] = '\0';
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

} // namespace

const char * ledger_finding_severity_name(LedgerFindingSeverity severity) noexcept {
    switch (severity) {
        case LedgerFindingSeverity::Info:  return "info";
        case LedgerFindingSeverity::Warn:  return "warn";
        case LedgerFindingSeverity::Error: return "error";
    }
    return "error";
}

BinaryBuildIdentity sample_binary_build_identity() {
    BinaryBuildIdentity id{};
    id.engine_commit = PPR_BUILD_ENGINE_COMMIT;
    id.engine_tree = PPR_BUILD_ENGINE_TREE;
    id.adapter_patch_sha256 = PPR_BUILD_ADAPTER_PATCH_SHA256;
    id.build_target = PPR_BUILD_TARGET;
    id.ext_request = PPR_BUILD_EXT_REQUEST;
    id.ext_default_table_version = PPR_BUILD_EXT_DEFAULT_TABLE_VERSION;
    id.ext_caps = sample_compile_time_ext_caps();
    id.ext_profile = build_ext_profile_from_caps(id.ext_caps);
    return id;
}

bool compute_fits_in_cs(std::uint32_t effective_n_ctx_seq,
                        std::uint32_t aligned_cs_tokens) noexcept {
    if (effective_n_ctx_seq == 0u || aligned_cs_tokens == 0u) {
        return false;
    }
    return aligned_cs_tokens >= effective_n_ctx_seq;
}

AlignedPoolBudgetState compute_aligned_pool_remaining(
    std::uint32_t mem_pool_id,
    std::uint64_t authorized_incremental_bytes,
    const std::vector<AllocRootRecord> & realized_roots,
    std::uint64_t unfulfilled_commitments_bytes,
    std::uint64_t baseline_sample_epoch) noexcept {
    AlignedPoolBudgetState out{};
    out.mem_pool_id = mem_pool_id;
    out.authorized_incremental_bytes = authorized_incremental_bytes;
    out.unfulfilled_commitments_bytes = unfulfilled_commitments_bytes;
    out.sample_epoch = baseline_sample_epoch;

    std::map<std::uint64_t, std::uint64_t> billed_roots;
    for (const auto & r : realized_roots) {
        if (r.mem_pool_id != mem_pool_id || r.capacity_bytes == 0ULL) {
            continue;
        }
        // Roots already reflected in the aligned sampling baseline are excluded from incremental consumption.
        const bool already_in_baseline =
            r.reflected_in_baseline ||
            (baseline_sample_epoch > 0ULL && r.sample_epoch > 0ULL && r.sample_epoch < baseline_sample_epoch);
        if (already_in_baseline) {
            continue;
        }
        if (r.alloc_id != 0ULL) {
            auto & slot = billed_roots[r.alloc_id];
            if (r.capacity_bytes > slot) {
                slot = r.capacity_bytes;
            }
        } else {
            out.new_roots_bytes = sat_add_u64(out.new_roots_bytes, r.capacity_bytes);
        }
    }
    for (const auto & [aid, bytes] : billed_roots) {
        (void) aid;
        out.new_roots_bytes = sat_add_u64(out.new_roots_bytes, bytes);
    }
    const std::uint64_t consumed = sat_add_u64(out.new_roots_bytes, out.unfulfilled_commitments_bytes);
    out.remaining_bytes = sat_sub_u64(out.authorized_incremental_bytes, consumed);
    return out;
}

RootViewAuditResult verify_alloc_roots_and_views(
    const std::vector<AllocRootRecord> & roots,
    const std::vector<AllocSubViewRecord> & sub_views) {
    RootViewAuditResult res{};
    std::map<std::uint64_t, AllocRootRecord> root_map;

    for (const auto & r : roots) {
        if (r.alloc_id == 0ULL) {
            add_finding(res.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "alloc_root_missing_id",
                        "alloc_root:" + r.label, "alloc_id>0", "alloc_id=0",
                        "physical allocation root must carry a non-zero alloc_id");
            res.ok = false;
            continue;
        }
        if (r.alignment_bytes > 0ULL && !is_pow2_u64(r.alignment_bytes)) {
            add_finding(res.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "alloc_root_invalid_alignment",
                        "alloc_id=" + std::to_string(r.alloc_id), "power_of_two_or_zero",
                        std::to_string(r.alignment_bytes),
                        "allocation root alignment must be zero or a power of two");
            res.ok = false;
        }
        if (r.accounting_kind == AllocAccountingKind::VirtualMapping) {
            add_finding(res.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "alloc_root_virtual_mapping_as_actual",
                        "alloc_id=" + std::to_string(r.alloc_id),
                        "actual_allocated_or_lazy_working_set",
                        "virtual_mapping",
                        "virtual address mapping size cannot be submitted as a billed actual allocation root");
            res.ok = false;
        }

        const auto [it, inserted] = root_map.emplace(r.alloc_id, r);
        if (!inserted) {
            const AllocRootRecord & prev = it->second;
            const bool same_core =
                prev.mem_pool_id == r.mem_pool_id &&
                prev.scope == r.scope &&
                prev.capacity_bytes == r.capacity_bytes &&
                prev.alignment_bytes == r.alignment_bytes &&
                prev.owner_id == r.owner_id &&
                prev.generation == r.generation;
            if (!same_core) {
                add_finding(res.findings, LedgerFindingSeverity::Error,
                            "hard_conflict", "alloc_root_conflicting_definition",
                            "alloc_id=" + std::to_string(r.alloc_id),
                            "pool=" + std::to_string(prev.mem_pool_id) +
                            ",scope=" + alloc_root_scope_name(prev.scope) +
                            ",cap=" + std::to_string(prev.capacity_bytes) +
                            ",gen=" + std::to_string(prev.generation),
                            "pool=" + std::to_string(r.mem_pool_id) +
                            ",scope=" + alloc_root_scope_name(r.scope) +
                            ",cap=" + std::to_string(r.capacity_bytes) +
                            ",gen=" + std::to_string(r.generation),
                            "conflicting allocation root metadata reported for the same alloc_id");
                res.ok = false;
            }
            continue;
        }

        ++res.verified_root_count;
        if (r.scope == AllocRootScope::ModelRoot) {
            res.model_root_bytes_by_pool[r.mem_pool_id] =
                sat_add_u64(res.model_root_bytes_by_pool[r.mem_pool_id], r.capacity_bytes);
        } else if (r.scope == AllocRootScope::ContextRoot) {
            res.context_root_bytes_by_pool[r.mem_pool_id] =
                sat_add_u64(res.context_root_bytes_by_pool[r.mem_pool_id], r.capacity_bytes);
        } else {
            res.unspecified_root_bytes_by_pool[r.mem_pool_id] =
                sat_add_u64(res.unspecified_root_bytes_by_pool[r.mem_pool_id], r.capacity_bytes);
        }
        if (r.reflected_in_baseline) {
            res.reflected_baseline_bytes_by_pool[r.mem_pool_id] =
                sat_add_u64(res.reflected_baseline_bytes_by_pool[r.mem_pool_id], r.capacity_bytes);
        } else {
            res.incremental_new_bytes_by_pool[r.mem_pool_id] =
                sat_add_u64(res.incremental_new_bytes_by_pool[r.mem_pool_id], r.capacity_bytes);
        }
    }

    struct ViewSpan {
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        bool exclusive_write = false;
        std::string subquota;
    };
    std::map<std::uint64_t, std::vector<ViewSpan>> views_by_root;

    for (const auto & v : sub_views) {
        const auto it = root_map.find(v.root_alloc_id);
        if (v.root_alloc_id == 0ULL || it == root_map.end()) {
            add_finding(res.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "sub_view_missing_root",
                        "sub_view:" + v.owner_subquota,
                        "registered_root_alloc_id",
                        "root_alloc_id=" + std::to_string(v.root_alloc_id),
                        "sub-view references an unregistered or zero allocation root");
            res.ok = false;
            continue;
        }
        const AllocRootRecord & root = it->second;
        if (v.mem_pool_id != root.mem_pool_id) {
            add_finding(res.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "sub_view_pool_mismatch",
                        "sub_view:" + v.owner_subquota,
                        "mem_pool_id=" + std::to_string(root.mem_pool_id),
                        "mem_pool_id=" + std::to_string(v.mem_pool_id),
                        "sub-view mem_pool_id does not match its backing allocation root");
            res.ok = false;
        }
        const bool overflow =
            v.length_bytes > 0ULL &&
            v.offset_bytes > (std::numeric_limits<std::uint64_t>::max() - v.length_bytes);
        if (overflow || (v.offset_bytes + v.length_bytes > root.capacity_bytes)) {
            add_finding(res.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "sub_view_out_of_bounds",
                        "sub_view:" + v.owner_subquota,
                        "[0," + std::to_string(root.capacity_bytes) + "]",
                        overflow ? "offset+length_overflow"
                                 : ("[" + std::to_string(v.offset_bytes) + "," +
                                    std::to_string(v.offset_bytes + v.length_bytes) + "]"),
                        "sub-view interval exceeds backing allocation root capacity");
            res.ok = false;
        }
        const std::uint64_t req_align = std::max(root.alignment_bytes, v.required_alignment_bytes);
        if (req_align > 0ULL) {
            if (!is_pow2_u64(req_align) || (v.offset_bytes % req_align) != 0ULL) {
                add_finding(res.findings, LedgerFindingSeverity::Error,
                            "hard_conflict", "sub_view_alignment_violation",
                            "sub_view:" + v.owner_subquota,
                            "offset % " + std::to_string(req_align) + " == 0",
                            "offset=" + std::to_string(v.offset_bytes),
                            "sub-view offset violates required alignment");
                res.ok = false;
            }
        }
        if (v.expected_root_generation > 0ULL &&
            (root.generation == 0ULL || v.expected_root_generation != root.generation)) {
            add_finding(res.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "sub_view_generation_mismatch",
                        "sub_view:" + v.owner_subquota,
                        "generation=" + std::to_string(root.generation),
                        "expected_generation=" + std::to_string(v.expected_root_generation),
                        "sub-view lifetime generation does not match backing allocation root generation");
            res.ok = false;
        }
        if (!overflow && v.length_bytes > 0ULL) {
            views_by_root[v.root_alloc_id].push_back(ViewSpan{
                v.offset_bytes, v.offset_bytes + v.length_bytes, v.exclusive_write, v.owner_subquota});
        }
        ++res.verified_view_count;
    }

    for (auto & [aid, spans] : views_by_root) {
        const AllocRootRecord & root = root_map.at(aid);
        std::sort(spans.begin(), spans.end(), [](const ViewSpan & a, const ViewSpan & b) {
            if (a.begin != b.begin) return a.begin < b.begin;
            return a.end < b.end;
        });
        for (std::size_t i = 0; i < spans.size(); ++i) {
            for (std::size_t j = i + 1u; j < spans.size(); ++j) {
                if (spans[j].begin >= spans[i].end) {
                    break;
                }
                const bool illegal =
                    (root.overlap_policy == AllocOverlapPolicy::DisjointRequired) ||
                    spans[i].exclusive_write || spans[j].exclusive_write;
                if (illegal) {
                    add_finding(res.findings, LedgerFindingSeverity::Error,
                                "hard_conflict", "sub_view_illegal_overlap",
                                "alloc_id=" + std::to_string(aid),
                                "disjoint_intervals",
                                spans[i].subquota + " overlaps " + spans[j].subquota,
                                "overlapping sub-views are prohibited on exclusive or disjoint-required allocation roots");
                    res.ok = false;
                }
            }
        }
    }

    return res;
}

bool ModelRootOwnershipLedger::register_model_roots(
    std::uint64_t model_handle_id,
    std::uint64_t model_generation,
    std::string model_identity,
    std::string weight_source,
    std::string sidecar_source,
    std::string mapping_mode,
    std::vector<std::string> stable_device_ids,
    std::vector<DeviceLayerPlacement> layer_placement,
    std::vector<RootOwnershipBinding> roots,
    std::uint64_t sample_epoch,
    bool reflected_in_baseline,
    bool explicit_holder_active,
    std::string retention_reason) {
    if (model_handle_id == 0ULL || model_generation == 0ULL || model_identity.empty() || roots.empty()) {
        return false;
    }
    std::map<std::uint64_t, RootOwnershipBinding> unique_roots;
    std::map<std::uint32_t, std::uint64_t> bytes_by_pool;
    for (const auto & r : roots) {
        if (r.alloc_id == 0ULL || r.scope != AllocRootScope::ModelRoot) {
            return false;
        }
        const auto [it, inserted] = unique_roots.emplace(r.alloc_id, r);
        if (!inserted) {
            if (it->second.mem_pool_id != r.mem_pool_id ||
                it->second.capacity_bytes != r.capacity_bytes ||
                it->second.owner_id != r.owner_id ||
                it->second.generation != r.generation) {
                return false;
            }
            continue;
        }
        bytes_by_pool[r.mem_pool_id] = sat_add_u64(bytes_by_pool[r.mem_pool_id], r.capacity_bytes);
    }

    std::lock_guard<std::mutex> lk(mu_);
    const ModelKey key{model_handle_id, model_generation};
    if (models_.find(key) != models_.end()) {
        return false;
    }

    ModelEntry entry{};
    entry.snap.model_handle_id = model_handle_id;
    entry.snap.model_generation = model_generation;
    entry.snap.model_identity = std::move(model_identity);
    entry.snap.weight_source = std::move(weight_source);
    entry.snap.sidecar_source = std::move(sidecar_source);
    entry.snap.mapping_mode = std::move(mapping_mode);
    std::sort(stable_device_ids.begin(), stable_device_ids.end());
    stable_device_ids.erase(std::unique(stable_device_ids.begin(), stable_device_ids.end()), stable_device_ids.end());
    entry.snap.stable_device_ids = std::move(stable_device_ids);
    entry.snap.layer_placement = std::move(layer_placement);
    entry.snap.roots.reserve(unique_roots.size());
    for (auto & [aid, rb] : unique_roots) {
        (void) aid;
        entry.snap.roots.push_back(std::move(rb));
    }
    entry.snap.bytes_by_pool = std::move(bytes_by_pool);
    entry.snap.sample_epoch = sample_epoch;
    entry.snap.reflected_in_baseline = reflected_in_baseline;
    entry.snap.explicit_holder_active = explicit_holder_active;
    entry.snap.retention_reason = explicit_holder_active
        ? (retention_reason.empty() ? std::string("explicit_model_holder") : std::move(retention_reason))
        : std::string{};
    models_.emplace(key, std::move(entry));
    return true;
}

bool ModelRootOwnershipLedger::attach_context(std::uint64_t model_handle_id,
                                              std::uint64_t model_generation,
                                              std::uint64_t context_id,
                                              std::uint64_t session_id) {
    if (model_handle_id == 0ULL || model_generation == 0ULL || context_id == 0ULL) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const ModelKey key{model_handle_id, model_generation};
    const auto mit = models_.find(key);
    if (mit == models_.end() || mit->second.snap.released) {
        return false;
    }
    auto & ctx = contexts_[context_id];
    if (ctx.context_id != 0ULL && ctx.attached_to_model) {
        return false;
    }
    ctx.context_id = context_id;
    ctx.session_id = session_id;
    ctx.model_key = key;
    ctx.attached_to_model = true;
    mit->second.context_ids.insert(context_id);
    mit->second.snap.active_context_count = mit->second.context_ids.size();
    return true;
}

bool ModelRootOwnershipLedger::record_context_roots(std::uint64_t context_id,
                                                    std::uint64_t session_id,
                                                    std::vector<RootOwnershipBinding> context_roots) {
    if (context_id == 0ULL) {
        return false;
    }
    std::map<std::uint64_t, RootOwnershipBinding> unique_roots;
    std::map<std::uint32_t, std::uint64_t> bytes_by_pool;
    for (const auto & r : context_roots) {
        if (r.alloc_id == 0ULL || r.scope == AllocRootScope::ModelRoot) {
            return false;
        }
        const auto [it, inserted] = unique_roots.emplace(r.alloc_id, r);
        if (!inserted) {
            if (it->second.mem_pool_id != r.mem_pool_id || it->second.capacity_bytes != r.capacity_bytes) {
                return false;
            }
            continue;
        }
        bytes_by_pool[r.mem_pool_id] = sat_add_u64(bytes_by_pool[r.mem_pool_id], r.capacity_bytes);
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto & ctx = contexts_[context_id];
    ctx.context_id = context_id;
    if (session_id != 0ULL) {
        ctx.session_id = session_id;
    }
    ctx.context_roots.clear();
    ctx.context_roots.reserve(unique_roots.size());
    for (auto & [aid, rb] : unique_roots) {
        (void) aid;
        ctx.context_roots.push_back(std::move(rb));
    }
    ctx.bytes_by_pool = std::move(bytes_by_pool);
    return true;
}

bool ModelRootOwnershipLedger::add_async_ref(std::uint64_t model_handle_id, std::uint64_t model_generation) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto mit = models_.find(ModelKey{model_handle_id, model_generation});
    if (mit == models_.end() || mit->second.snap.released) {
        return false;
    }
    ++mit->second.snap.async_inflight_refs;
    return true;
}

bool ModelRootOwnershipLedger::release_async_ref(std::uint64_t model_handle_id, std::uint64_t model_generation) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto mit = models_.find(ModelKey{model_handle_id, model_generation});
    if (mit == models_.end() || mit->second.snap.released || mit->second.snap.async_inflight_refs == 0u) {
        return false;
    }
    --mit->second.snap.async_inflight_refs;
    try_finalize_model_release_locked(mit->second);
    return true;
}

bool ModelRootOwnershipLedger::release_explicit_model_holder(std::uint64_t model_handle_id,
                                                             std::uint64_t model_generation) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto mit = models_.find(ModelKey{model_handle_id, model_generation});
    if (mit == models_.end() || mit->second.snap.released || !mit->second.snap.explicit_holder_active) {
        return false;
    }
    mit->second.snap.explicit_holder_active = false;
    mit->second.snap.retention_reason.clear();
    try_finalize_model_release_locked(mit->second);
    return true;
}

void ModelRootOwnershipLedger::try_finalize_model_release_locked(ModelEntry & entry) noexcept {
    if (entry.snap.released) {
        return;
    }
    if (entry.context_ids.empty() &&
        !entry.snap.explicit_holder_active &&
        entry.snap.async_inflight_refs == 0u) {
        entry.snap.released = true;
        entry.snap.release_count += 1u;
        entry.snap.active_context_count = 0u;
    }
}

bool ModelRootOwnershipLedger::release_context(std::uint64_t context_id) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto cit = contexts_.find(context_id);
    if (cit == contexts_.end()) {
        return false;
    }
    const bool was_attached = cit->second.attached_to_model;
    const ModelKey mkey = cit->second.model_key;
    contexts_.erase(cit);
    if (was_attached) {
        const auto mit = models_.find(mkey);
        if (mit != models_.end()) {
            mit->second.context_ids.erase(context_id);
            mit->second.snap.active_context_count = mit->second.context_ids.size();
            try_finalize_model_release_locked(mit->second);
        }
    }
    return true;
}

bool ModelRootOwnershipLedger::abort_context(std::uint64_t context_id) {
    // Only drops the failed context's exclusive ContextRoots and detaches its pending model ref.
    return release_context(context_id);
}

std::uint64_t ModelRootOwnershipLedger::active_model_root_bytes(
    std::uint32_t mem_pool_id, bool include_baseline_reflected) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::uint64_t total = 0ULL;
    for (const auto & [k, entry] : models_) {
        (void) k;
        if (entry.snap.released) {
            continue;
        }
        if (!include_baseline_reflected && entry.snap.reflected_in_baseline) {
            continue;
        }
        if (const auto it = entry.snap.bytes_by_pool.find(mem_pool_id); it != entry.snap.bytes_by_pool.end()) {
            total = sat_add_u64(total, it->second);
        }
    }
    return total;
}

std::uint64_t ModelRootOwnershipLedger::active_context_root_bytes(std::uint32_t mem_pool_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::uint64_t total = 0ULL;
    for (const auto & [cid, ctx] : contexts_) {
        (void) cid;
        if (const auto it = ctx.bytes_by_pool.find(mem_pool_id); it != ctx.bytes_by_pool.end()) {
            total = sat_add_u64(total, it->second);
        }
    }
    return total;
}

std::uint64_t ModelRootOwnershipLedger::active_total_billed_bytes(
    std::uint32_t mem_pool_id, bool include_baseline_reflected) const {
    return sat_add_u64(
        active_model_root_bytes(mem_pool_id, include_baseline_reflected),
        active_context_root_bytes(mem_pool_id));
}

std::size_t ModelRootOwnershipLedger::active_live_model_generation_count(std::uint64_t model_handle_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::size_t cnt = 0u;
    for (const auto & [k, entry] : models_) {
        if (k.handle_id == model_handle_id && !entry.snap.released) {
            ++cnt;
        }
    }
    return cnt;
}

std::optional<ModelRootOwnershipSnapshot> ModelRootOwnershipLedger::snapshot_model(
    std::uint64_t model_handle_id, std::uint64_t model_generation) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = models_.find(ModelKey{model_handle_id, model_generation});
    if (it == models_.end()) {
        return std::nullopt;
    }
    return it->second.snap;
}

bool verify_model_reuse_proof(
    const ModelReuseProof & proof,
    bool model_reuse_compat_verified,
    std::uint64_t target_session_id,
    std::uint32_t target_attempt_id,
    const std::string & expected_model_identity,
    const std::vector<std::string> & expected_stable_device_ids,
    const std::vector<DeviceLayerPlacement> & expected_layer_placement,
    const ModelRootOwnershipLedger * model_ledger,
    const std::map<std::uint32_t, std::uint64_t> * remaining_pool_caps,
    std::vector<LedgerFinding> & out_findings) {
    bool ok = true;
    auto fail_g4 = [&](std::string rule_id, std::string subject,
                       std::string expected, std::string actual, std::string detail) {
        add_finding(out_findings, LedgerFindingSeverity::Error,
                    "reload_required", std::move(rule_id), std::move(subject),
                    std::move(expected), std::move(actual), std::move(detail));
        ok = false;
    };

    if (proof.from_published_context_receipt || proof.source_published_session_id != 0ULL) {
        fail_g4("post_load_g4_misused_context_reuse_proof",
                "model_reuse_proof",
                "independent_object_bound_model_proof",
                "from_published_context_receipt=true,source_session=" +
                std::to_string(proof.source_published_session_id),
                "cross-session context rebuild cannot reuse an old published instance context receipt; verify model identity independently or trigger full model reload");
        return false;
    }
    if (!model_reuse_compat_verified || !proof.proof_populated) {
        fail_g4("g5_model_reload_required",
                "model_reuse_proof",
                "model_reuse_compat_verified=true && proof_populated=true",
                "compat_verified=" + std::string(model_reuse_compat_verified ? "true" : "false") +
                ",proof_populated=" + std::string(proof.proof_populated ? "true" : "false"),
                "a bare boolean without an object-bound compatibility proof is insufficient for cross-session model reuse");
        return false;
    }
    if (proof.target_session_id == 0ULL || proof.target_session_id != target_session_id ||
        proof.target_attempt_id != target_attempt_id) {
        fail_g4("post_load_g4_proof_target_mismatch",
                "model_reuse_proof.target",
                "session=" + std::to_string(target_session_id) + ",attempt=" + std::to_string(target_attempt_id),
                "session=" + std::to_string(proof.target_session_id) + ",attempt=" + std::to_string(proof.target_attempt_id),
                "model reuse proof must bind strictly to the target session_id and attempt_id");
    }
    if (proof.retained_model_handle_id == 0ULL || proof.retained_model_generation == 0ULL) {
        fail_g4("g5_model_reload_required",
                "model_reuse_proof.model_handle",
                "non_zero_handle_and_generation",
                "handle=" + std::to_string(proof.retained_model_handle_id) +
                ",gen=" + std::to_string(proof.retained_model_generation),
                "model reuse proof omitted retained model handle or generation");
    }
    if (proof.model_identity.empty() ||
        (!expected_model_identity.empty() && proof.model_identity != expected_model_identity)) {
        fail_g4("g5_model_reload_required",
                "model_reuse_proof.model_identity",
                expected_model_identity.empty() ? std::string("<non-empty>") : expected_model_identity,
                proof.model_identity.empty() ? std::string("<empty>") : proof.model_identity,
                "retained model identity does not match target model identity");
    }
    if (proof.weight_source_fingerprint.empty() || proof.mapping_mode.empty() || proof.shared_scope.empty()) {
        fail_g4("g5_model_reload_required",
                "model_reuse_proof.metadata",
                "non_empty_weight_source_mapping_and_shared_scope",
                "weight_source=" + proof.weight_source_fingerprint +
                ",mapping_mode=" + proof.mapping_mode +
                ",shared_scope=" + proof.shared_scope,
                "model reuse proof must record weight source, mapping mode, and shared scope");
    }
    if (proof.model_roots.empty()) {
        fail_g4("g5_model_reload_required",
                "model_reuse_proof.model_roots",
                "non_empty_model_roots",
                "empty",
                "model reuse proof must bind concrete ModelRoot ownership records");
    } else {
        for (const auto & rb : proof.model_roots) {
            if (rb.alloc_id == 0ULL || rb.scope != AllocRootScope::ModelRoot ||
                rb.owner_id != proof.retained_model_handle_id ||
                rb.generation != proof.retained_model_generation) {
                fail_g4("g5_model_reload_required",
                        "model_reuse_proof.root:" + std::to_string(rb.alloc_id),
                        "scope=model_root,owner=" + std::to_string(proof.retained_model_handle_id) +
                        ",gen=" + std::to_string(proof.retained_model_generation),
                        "scope=" + std::string(alloc_root_scope_name(rb.scope)) +
                        ",owner=" + std::to_string(rb.owner_id) +
                        ",gen=" + std::to_string(rb.generation),
                        "model reuse proof root entry does not match retained model scope, owner, or generation");
            }
        }
    }

    // Verify stable physical device IDs (logical ordinal equality alone is never sufficient).
    if (!expected_stable_device_ids.empty()) {
        std::vector<std::string> exp_ids = expected_stable_device_ids;
        std::vector<std::string> act_ids = proof.stable_device_ids;
        std::sort(exp_ids.begin(), exp_ids.end());
        exp_ids.erase(std::unique(exp_ids.begin(), exp_ids.end()), exp_ids.end());
        std::sort(act_ids.begin(), act_ids.end());
        act_ids.erase(std::unique(act_ids.begin(), act_ids.end()), act_ids.end());
        if (act_ids != exp_ids) {
            fail_g4("g5_model_reload_required",
                    "model_reuse_proof.stable_device_ids",
                    "matching_stable_device_set",
                    "mismatched_stable_device_set",
                    "retained model physical stable device IDs do not match target devices");
        }
    }

    auto verify_placement_equal = [&](const std::vector<DeviceLayerPlacement> & exp_pl,
                                      const std::vector<DeviceLayerPlacement> & act_pl,
                                      const char * subject_label) {
        std::map<std::string, std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>> exp_map;
        std::map<std::string, std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>> act_map;
        for (const auto & p : exp_pl) {
            if (p.stable_device_id.empty()) {
                fail_g4("g5_model_reload_required", subject_label, "non_empty_stable_device_id", "<empty>",
                        "layer placement check requires non-empty stable_device_id");
                return;
            }
            bool dup_r = false, dup_p = false;
            auto r = sorted_dedup_layers(p.resident_layer_ids, dup_r);
            auto pg = sorted_dedup_layers(p.paged_layer_ids, dup_p);
            exp_map[p.stable_device_id] = {std::move(r), std::move(pg)};
        }
        for (const auto & p : act_pl) {
            if (p.stable_device_id.empty()) {
                fail_g4("g5_model_reload_required", subject_label, "non_empty_stable_device_id", "<empty>",
                        "proof layer placement entry omitted stable_device_id");
                return;
            }
            bool dup_r = false, dup_p = false;
            auto r = sorted_dedup_layers(p.resident_layer_ids, dup_r);
            auto pg = sorted_dedup_layers(p.paged_layer_ids, dup_p);
            if (dup_r || dup_p || !layers_disjoint(r, pg)) {
                fail_g4("g5_model_reload_required", subject_label, "disjoint_unique_layers", p.stable_device_id,
                        "proof layer placement contains duplicate or overlapping resident/paged layer IDs");
                return;
            }
            act_map[p.stable_device_id] = {std::move(r), std::move(pg)};
        }
        if (exp_map != act_map) {
            fail_g4("g5_model_reload_required", subject_label,
                    "exact_per_stable_device_layer_sets", "layer_placement_mismatch",
                    "retained model per-device physical layer placement does not match exact target placement");
        }
    };

    if (!expected_layer_placement.empty()) {
        verify_placement_equal(expected_layer_placement, proof.layer_placement, "model_reuse_proof.layer_placement");
    }

    if (model_ledger != nullptr) {
        const auto snap_opt = model_ledger->snapshot_model(
            proof.retained_model_handle_id, proof.retained_model_generation);
        if (!snap_opt.has_value() || snap_opt->released) {
            fail_g4("g5_model_reload_required",
                    "model_reuse_proof.live_model",
                    "active_unreleased_model_root",
                    snap_opt.has_value() ? "released" : "missing",
                    "retained model handle/generation is not live in the model ownership ledger");
        } else {
            const ModelRootOwnershipSnapshot & snap = *snap_opt;
            if (snap.model_identity != proof.model_identity ||
                snap.weight_source != proof.weight_source_fingerprint ||
                snap.sidecar_source != proof.sidecar_source_fingerprint ||
                snap.mapping_mode != proof.mapping_mode) {
                fail_g4("g5_model_reload_required",
                        "model_reuse_proof.live_metadata",
                        snap.model_identity + "|" + snap.weight_source + "|" + snap.mapping_mode,
                        proof.model_identity + "|" + proof.weight_source_fingerprint + "|" + proof.mapping_mode,
                        "proof metadata does not match live retained model root record");
            }
            if (!snap.stable_device_ids.empty()) {
                std::vector<std::string> p_ids = proof.stable_device_ids;
                std::sort(p_ids.begin(), p_ids.end());
                p_ids.erase(std::unique(p_ids.begin(), p_ids.end()), p_ids.end());
                if (p_ids != snap.stable_device_ids) {
                    fail_g4("g5_model_reload_required",
                            "model_reuse_proof.live_stable_devices",
                            "matching_live_stable_devices", "mismatched_live_stable_devices",
                            "proof stable_device_ids do not match live retained model devices");
                }
            }
            if (!snap.layer_placement.empty()) {
                verify_placement_equal(snap.layer_placement, proof.layer_placement, "model_reuse_proof.live_layer_placement");
            }
            std::map<std::uint64_t, RootOwnershipBinding> live_roots;
            for (const auto & r : snap.roots) {
                live_roots[r.alloc_id] = r;
            }
            if (proof.model_roots.size() != live_roots.size()) {
                fail_g4("g5_model_reload_required",
                        "model_reuse_proof.live_roots",
                        "root_count=" + std::to_string(live_roots.size()),
                        "root_count=" + std::to_string(proof.model_roots.size()),
                        "proof model root set count does not match live retained model roots");
            } else {
                for (const auto & rb : proof.model_roots) {
                    const auto lit = live_roots.find(rb.alloc_id);
                    if (lit == live_roots.end() ||
                        lit->second.mem_pool_id != rb.mem_pool_id ||
                        lit->second.capacity_bytes != rb.capacity_bytes ||
                        lit->second.owner_id != rb.owner_id ||
                        lit->second.generation != rb.generation) {
                        fail_g4("g5_model_reload_required",
                                "model_reuse_proof.live_root:" + std::to_string(rb.alloc_id),
                                "matching_live_model_root", "mismatched_or_missing_root",
                                "proof model root binding does not match live retained model root");
                    }
                }
            }
        }
    }

    if (remaining_pool_caps != nullptr) {
        for (const auto & [pid, demand] : proof.new_candidate_pool_demands) {
            if (demand == 0ULL) {
                continue;
            }
            const auto it = remaining_pool_caps->find(pid);
            if (it == remaining_pool_caps->end() || demand > it->second) {
                add_finding(out_findings, LedgerFindingSeverity::Error,
                            "hard_conflict", "post_load_g4_new_candidate_budget_exceeded",
                            "mem_pool_id=" + std::to_string(pid),
                            it != remaining_pool_caps->end()
                                ? ("remaining_cap=" + std::to_string(it->second))
                                : std::string("known_pool_cap"),
                            "demand=" + std::to_string(demand),
                            "new candidate incremental context resource demand exceeds remaining authorized pool budget");
                ok = false;
            }
        }
    }

    return ok;
}

bool verify_g5_reload_generation(
    const ModelIdentityReceipt & model_receipt,
    std::uint64_t prior_model_generation,
    const std::vector<std::uint64_t> & prior_model_root_alloc_ids,
    const std::vector<AllocViewTag> & actual_views,
    const std::vector<AllocRootRecord> & actual_roots,
    const ModelReuseProof * stale_proof,
    const ModelRootOwnershipLedger * model_ledger,
    const std::map<std::uint32_t, std::uint64_t> * pool_caps,
    std::vector<LedgerFinding> & out_findings) {
    bool ok = true;
    if (model_receipt.model_generation == 0ULL ||
        (prior_model_generation > 0ULL && model_receipt.model_generation <= prior_model_generation)) {
        add_finding(out_findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_g5_stale_model_generation",
                    "model_receipt.model_generation",
                    "generation>" + std::to_string(prior_model_generation),
                    "generation=" + std::to_string(model_receipt.model_generation),
                    "full model reload must allocate a strictly newer model generation");
        ok = false;
    }
    if (stale_proof != nullptr && stale_proof->proof_populated) {
        add_finding(out_findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_g5_rejected_stale_reuse_proof",
                    "model_reuse_proof",
                    "no_prior_model_reuse_proof",
                    "retained_model_generation=" + std::to_string(stale_proof->retained_model_generation),
                    "full model reload must not accept a reuse proof from a prior model generation");
        ok = false;
    }

    std::set<std::uint64_t> prior_ids(prior_model_root_alloc_ids.begin(), prior_model_root_alloc_ids.end());
    for (const auto & v : actual_views) {
        if (v.root_scope == AllocRootScope::ModelRoot && v.alloc_id != 0ULL && prior_ids.count(v.alloc_id) > 0u) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_g5_reused_old_model_root",
                        "alloc_id=" + std::to_string(v.alloc_id),
                        "fresh_model_root_alloc_id",
                        "prior_root_alloc_id=" + std::to_string(v.alloc_id),
                        "full model reload view reused a physical ModelRoot alloc_id from the prior generation");
            ok = false;
        }
        if (prior_model_generation > 0ULL &&
            v.root_scope == AllocRootScope::ModelRoot &&
            v.root_generation > 0ULL &&
            v.root_generation <= prior_model_generation) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_g5_stale_view_generation",
                        "alloc_id=" + std::to_string(v.alloc_id),
                        "generation>" + std::to_string(prior_model_generation),
                        "generation=" + std::to_string(v.root_generation),
                        "full model reload view references a stale prior model generation");
            ok = false;
        }
    }
    for (const auto & r : actual_roots) {
        if (r.scope == AllocRootScope::ModelRoot && r.alloc_id != 0ULL && prior_ids.count(r.alloc_id) > 0u) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_g5_reused_old_model_root",
                        "alloc_id=" + std::to_string(r.alloc_id),
                        "fresh_model_root_alloc_id",
                        "prior_root_alloc_id=" + std::to_string(r.alloc_id),
                        "full model reload root reused an alloc_id from the prior generation");
            ok = false;
        }
        if (prior_model_generation > 0ULL &&
            r.scope == AllocRootScope::ModelRoot &&
            r.generation > 0ULL &&
            r.generation <= prior_model_generation) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_g5_stale_root_generation",
                        "alloc_id=" + std::to_string(r.alloc_id),
                        "generation>" + std::to_string(prior_model_generation),
                        "generation=" + std::to_string(r.generation),
                        "full model reload root carries a stale prior model generation");
            ok = false;
        }
    }

    if (model_ledger != nullptr && pool_caps != nullptr) {
        std::map<std::uint32_t, std::uint64_t> new_by_pool;
        if (!actual_roots.empty()) {
            const auto rsum = verify_alloc_roots_and_views(actual_roots, {});
            new_by_pool = rsum.incremental_new_bytes_by_pool;
        } else {
            const auto psum = account_alloc_views_by_pool(actual_views);
            for (const auto & pb : psum.per_pool) {
                new_by_pool[pb.mem_pool_id] = pb.incremental_new_bytes;
            }
        }
        for (const auto & [pid, new_bytes] : new_by_pool) {
            const std::uint64_t live_old_bytes = model_ledger->active_total_billed_bytes(pid, /*include_baseline_reflected=*/true);
            const std::uint64_t peak = sat_add_u64(live_old_bytes, new_bytes);
            const auto cap_it = pool_caps->find(pid);
            if (cap_it == pool_caps->end() || peak > cap_it->second) {
                add_finding(out_findings, LedgerFindingSeverity::Error,
                            "hard_conflict", "post_load_g5_concurrent_reload_peak_exceeded",
                            "mem_pool_id=" + std::to_string(pid),
                            cap_it != pool_caps->end()
                                ? ("pool_cap=" + std::to_string(cap_it->second))
                                : std::string("known_pool_cap"),
                            "concurrent_old_plus_new_peak=" + std::to_string(peak) +
                            " (old=" + std::to_string(live_old_bytes) + ",new=" + std::to_string(new_bytes) + ")",
                            "concurrent old and new model roots exceed authorized physical pool capacity during reload");
                ok = false;
            }
        }
    }
    return ok;
}

bool verify_binding_contracts(
    const std::vector<ExactLayoutCommitment> & exact_commitments,
    const std::vector<DeviceMoEReceipt> & device_moe_receipts,
    const std::vector<AuthorizedRangeCommitment> & range_commitments,
    const std::map<std::string, std::int64_t> & actual_range_values,
    const std::vector<AuthorizedSetCommitment> & set_commitments,
    const std::map<std::string, std::string> & actual_set_values,
    const std::vector<ReservedDynamicPathCommitment> & dynamic_commitments,
    const std::vector<ReservedDynamicPathReceipt> & actual_dynamic_paths,
    const std::vector<PredictionVsObservationRecord> & observation_records,
    std::vector<LedgerFinding> & out_findings) {
    bool ok = true;

    // 1. Exact layout commitments: strict per-stable-device layer-ID set equality (zero tolerance).
    for (const auto & exp : exact_commitments) {
        const DeviceMoEReceipt * matched = nullptr;
        for (const auto & act : device_moe_receipts) {
            if (!exp.stable_device_id.empty()) {
                if (act.stable_device_id == exp.stable_device_id) {
                    matched = &act;
                    break;
                }
            } else if (act.device_idx == exp.device_idx) {
                matched = &act;
                break;
            }
        }
        const std::string dev_label = !exp.stable_device_id.empty()
            ? exp.stable_device_id
            : ("device_idx=" + std::to_string(exp.device_idx));
        if (!matched) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_exact_device_receipt_missing",
                        dev_label, "device_moe_receipt", "missing",
                        "post-load receipt omitted exact MoE layout evidence for committed stable device");
            ok = false;
            continue;
        }
        bool dup_er = false, dup_ep = false, dup_ar = false, dup_ap = false;
        const auto exp_res = sorted_dedup_layers(exp.expected_resident_layer_ids, dup_er);
        const auto exp_pag = sorted_dedup_layers(exp.expected_paged_layer_ids, dup_ep);
        const auto act_res = sorted_dedup_layers(matched->resident_layer_ids, dup_ar);
        const auto act_pag = sorted_dedup_layers(matched->paged_layer_ids, dup_ap);
        if (dup_ar || dup_ap || !layers_disjoint(act_res, act_pag)) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_exact_layer_set_invalid",
                        dev_label, "disjoint_unique_layer_sets",
                        "resident=" + format_layer_set(act_res) + ",paged=" + format_layer_set(act_pag),
                        "actual device MoE receipt reported duplicate or overlapping resident and paged layer IDs");
            ok = false;
        }
        if (act_res != exp_res) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_exact_layer_set_mismatch",
                        dev_label + ":resident_layers",
                        format_layer_set(exp_res),
                        format_layer_set(act_res),
                        "actual resident physical layer ID set does not strictly match exact commitment");
            ok = false;
        }
        if (act_pag != exp_pag) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_exact_layer_set_mismatch",
                        dev_label + ":paged_layers",
                        format_layer_set(exp_pag),
                        format_layer_set(act_pag),
                        "actual paged physical layer ID set does not strictly match exact commitment");
            ok = false;
        }
        if (exp.expected_vram_policy.has_value() &&
            matched->effective_vram_policy != *exp.expected_vram_policy) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_vram_policy_mismatch",
                        dev_label + ":vram_policy",
                        *exp.expected_vram_policy,
                        matched->effective_vram_policy.empty() ? std::string("<empty>") : matched->effective_vram_policy,
                        "actual effective VRAM replacement policy does not match commitment");
            ok = false;
        }
    }

    // 2. Authorized range commitments: actual bound value must exist, fit within [min, max] and hard locks.
    for (const auto & rc : range_commitments) {
        if (rc.min_value > rc.max_value) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_invalid_range_contract",
                        rc.field_name, "min<=max",
                        "[" + std::to_string(rc.min_value) + "," + std::to_string(rc.max_value) + "]",
                        "authorized range contract has inverted bounds");
            ok = false;
            continue;
        }
        const auto it = actual_range_values.find(rc.field_name);
        if (it == actual_range_values.end()) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_range_actual_missing",
                        rc.field_name,
                        "[" + std::to_string(rc.min_value) + "," + std::to_string(rc.max_value) + "]",
                        "<missing>",
                        "post-load receipt omitted exact bound value for authorized range commitment");
            ok = false;
            continue;
        }
        const std::int64_t val = it->second;
        if (val < rc.min_value || val > rc.max_value) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_range_out_of_bounds",
                        rc.field_name,
                        "[" + std::to_string(rc.min_value) + "," + std::to_string(rc.max_value) + "]",
                        std::to_string(val),
                        "actual bound value lies outside authorized range");
            ok = false;
        }
        if ((rc.hard_lock_min.has_value() && val < *rc.hard_lock_min) ||
            (rc.hard_lock_max.has_value() && val > *rc.hard_lock_max)) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_range_hard_lock_violation",
                        rc.field_name,
                        "hard_lock_bounds",
                        std::to_string(val),
                        "actual bound value violated hard-lock constraint on authorized range");
            ok = false;
        }
    }

    // 3. Authorized discrete set commitments.
    for (const auto & sc : set_commitments) {
        const auto it = actual_set_values.find(sc.field_name);
        if (it == actual_set_values.end() || it->second.empty()) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_set_actual_missing",
                        sc.field_name, "member_of_allowed_set", "<missing>",
                        "post-load receipt omitted exact bound value for authorized set commitment");
            ok = false;
            continue;
        }
        const std::string & val = it->second;
        if (std::find(sc.allowed_values.begin(), sc.allowed_values.end(), val) == sc.allowed_values.end()) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_set_value_not_allowed",
                        sc.field_name, "member_of_allowed_set", val,
                        "actual bound value is not in the authorized finite set");
            ok = false;
        }
        if (sc.hard_lock_value.has_value() && val != *sc.hard_lock_value) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_set_hard_lock_violation",
                        sc.field_name, *sc.hard_lock_value, val,
                        "actual bound value violated hard-lock constraint");
            ok = false;
        }
    }

    // 4. Reserved dynamic path commitments.
    for (const auto & dc : dynamic_commitments) {
        const ReservedDynamicPathReceipt * rec = nullptr;
        for (const auto & ar : actual_dynamic_paths) {
            if (ar.path_name == dc.path_name) {
                rec = &ar;
                break;
            }
        }
        if (!rec) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_dynamic_path_receipt_missing",
                        dc.path_name, "bound_dynamic_path_receipt", "<missing>",
                        "post-load receipt omitted binding status for reserved dynamic path");
            ok = false;
            continue;
        }
        if (!dc.allowed_paths.empty() &&
            std::find(dc.allowed_paths.begin(), dc.allowed_paths.end(), rec->active_path) == dc.allowed_paths.end()) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_dynamic_path_disallowed",
                        dc.path_name, "member_of_allowed_paths", rec->active_path,
                        "dynamic path activated a branch outside the authorized path set");
            ok = false;
        }
        if (rec->action_enabled && dc.requires_reserved_resources && !rec->resources_bound) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_unreserved_dynamic_path",
                        dc.path_name, "resources_bound=true", "action_enabled=true,resources_bound=false",
                        "runtime dynamic action cannot be enabled when required branch resources were not reserved and bound");
            ok = false;
        }
        if (!dc.expected_initial_state.empty() && rec->initial_state != dc.expected_initial_state) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_dynamic_path_initial_state_mismatch",
                        dc.path_name, dc.expected_initial_state, rec->initial_state,
                        "dynamic path initial state diverged from planned commitment");
            ok = false;
        }
    }

    // 5. Prediction vs observation separation.
    for (const auto & rec : observation_records) {
        if (rec.used_as_actual_receipt) {
            add_finding(out_findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_prediction_forged_as_actual",
                        rec.metric_name, "measured_actual_receipt", "used_as_actual_receipt=true",
                        "pre-load prediction or estimate cannot be used to forge an actual post-load receipt");
            ok = false;
        }
    }

    return ok;
}

bool verify_capability_receipts(
    const std::vector<CapabilityProviderReceipt> & receipts,
    std::vector<LedgerFinding> & out_findings) {
    bool ok = true;
    for (const auto & r : receipts) {
        switch (r.state) {
            case ReceiptVerifyState::NotApplicable:
                // Explicitly inapplicable on this path: valid without masquerading as Supported.
                break;
            case ReceiptVerifyState::Unverified:
                if (r.critical) {
                    add_finding(out_findings, LedgerFindingSeverity::Error,
                                "hard_conflict", "post_load_critical_capability_unverified",
                                r.cap_name, "supported", "unverified",
                                "critical capability left unverified cannot be published as supported");
                    ok = false;
                } else {
                    add_finding(out_findings, LedgerFindingSeverity::Warn,
                                "advisory_warn", "post_load_capability_unverified",
                                r.cap_name, "verified", "unverified",
                                "non-critical capability was not verified during post-load inspection");
                }
                break;
            case ReceiptVerifyState::Unsupported:
                if (r.critical) {
                    add_finding(out_findings, LedgerFindingSeverity::Error,
                                "hard_conflict", "post_load_critical_capability_unsupported",
                                r.cap_name, "supported", "unsupported",
                                "required critical capability reported unsupported at post-load verification");
                    ok = false;
                }
                break;
            case ReceiptVerifyState::Supported:
                if (r.actual_provider.empty()) {
                    add_finding(out_findings, LedgerFindingSeverity::Error,
                                "hard_conflict", "post_load_capability_provider_missing",
                                r.cap_name, "non_empty_actual_provider", "<empty>",
                                "supported capability receipt must name its actual provider");
                    ok = false;
                }
                if (r.required_min_abi_version > 0u && r.actual_abi_version < r.required_min_abi_version) {
                    add_finding(out_findings, LedgerFindingSeverity::Error,
                                "hard_conflict", "post_load_capability_abi_too_old",
                                r.cap_name,
                                "abi>=" + std::to_string(r.required_min_abi_version),
                                "abi=" + std::to_string(r.actual_abi_version),
                                "capability provider ABI version is below the required minimum");
                    ok = false;
                }
                break;
        }
    }
    return ok;
}

ShadowLedgerAuditReport verify_post_load_ledger_shadow(
    const RequestedConfig & request,
    const ExecutionFacts & facts,
    const CandidatePlan & candidate,
    const PostLoadLedger & ledger,
    const ModelRootOwnershipLedger * model_ledger,
    bool strict_minimum_receipt) {
    (void) request;
    ShadowLedgerAuditReport report{};
    report.build_identity = ledger.has_build_identity ? ledger.build_identity : sample_binary_build_identity();
    report.reuse_kind = ledger.reuse_kind;

    // 1. Receipt triple identity verification.
    ++report.checked_categories;
    if ((candidate.session_id != 0u || ledger.session_id != 0u) &&
        ledger.session_id != candidate.session_id) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "stale_or_mismatched_receipt",
                    "session_id", std::to_string(candidate.session_id), std::to_string(ledger.session_id),
                    "receipt session_id does not match active candidate");
    }
    if (ledger.attempt_id != candidate.attempt_id) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_attempt_id_mismatch",
                    "attempt_id", std::to_string(candidate.attempt_id), std::to_string(ledger.attempt_id),
                    "receipt attempt_id does not match active candidate");
    }
    if ((!candidate.candidate_id.empty() || !ledger.candidate_id.empty()) &&
        ledger.candidate_id != candidate.candidate_id) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "stale_or_mismatched_receipt",
                    "candidate_id", candidate.candidate_id, ledger.candidate_id,
                    "receipt candidate_id does not match active candidate");
    }

    // 2. Binary build identity & compile-time ExtCaps cross-check.
    ++report.checked_categories;
    const BinaryBuildIdentity compiled_id = sample_binary_build_identity();
    if (ledger.has_build_identity) {
        if (!ext_caps_equal(ledger.build_identity.ext_caps, compiled_id.ext_caps) ||
            (!ledger.build_identity.ext_profile.empty() &&
             ledger.build_identity.ext_profile != compiled_id.ext_profile)) {
            add_finding(report.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_build_identity_ext_caps_mismatch",
                        "build_identity.ext_caps",
                        compiled_id.ext_profile,
                        ledger.build_identity.ext_profile,
                        "receipt compile-time ExtCaps or ext_profile disagrees with binary build identity");
        }
    } else if (strict_minimum_receipt) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_build_identity_missing",
                    "build_identity", "has_build_identity=true", "has_build_identity=false",
                    "minimum post-load receipt requires binary build identity");
    }

    // 3. Physical allocation roots & views accounting and integrity.
    ++report.checked_categories;
    if (ledger.actual_usage_forged_from_prediction) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_prediction_forged_as_actual",
                    "actual_alloc_views", "measured_allocations", "forged_from_prediction=true",
                    "predicted usage cannot be reported as verified actual allocation evidence");
    }
    const PoolAccountingSummary view_sum = account_alloc_views_by_pool(ledger.actual_alloc_views);
    for (const auto & pb : view_sum.per_pool) {
        if (pb.model_root_physical_bytes > 0ULL) {
            report.model_root_bytes_by_pool[pb.mem_pool_id] = pb.model_root_physical_bytes;
        }
        if (pb.context_root_physical_bytes > 0ULL) {
            report.context_root_bytes_by_pool[pb.mem_pool_id] = pb.context_root_physical_bytes;
        }
        if (pb.unspecified_root_physical_bytes > 0ULL) {
            report.unspecified_root_bytes_by_pool[pb.mem_pool_id] = pb.unspecified_root_physical_bytes;
        }
    }
    if (view_sum.cross_pool_alloc_id_conflict) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_pool_accounting_error",
                    "actual_alloc_views", "unique_pool_per_alloc_id", "cross_pool_alloc_id_conflict=true",
                    "duplicate non-zero alloc_id appeared across distinct physical pools");
    }
    if (view_sum.has_invalid_interval_overflow || view_sum.has_view_exceeds_alloc_real_size ||
        view_sum.has_alloc_real_size_conflict) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_pool_accounting_error",
                    "actual_alloc_views", "valid_bounded_root_intervals", "bounds_or_size_conflict",
                    "allocation view interval or real backing size violated root bounds");
    }
    if (view_sum.has_alignment_violation) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_alloc_alignment_violation",
                    "actual_alloc_views", "aligned_view_offsets", "has_alignment_violation=true",
                    "allocation view offset violated declared root alignment");
    }
    if (view_sum.has_illegal_overlap) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_alloc_illegal_overlap",
                    "actual_alloc_views", "disjoint_views", "has_illegal_overlap=true",
                    "overlapping views reported on a disjoint-required allocation root");
    }
    if (view_sum.has_root_scope_conflict || view_sum.has_root_generation_conflict || view_sum.has_root_owner_conflict) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_alloc_root_metadata_conflict",
                    "actual_alloc_views", "consistent_scope_owner_generation", "metadata_conflict=true",
                    "views referencing the same allocation root reported conflicting scope, owner, or generation");
    }
    for (const auto & v : ledger.actual_alloc_views) {
        if (v.accounting_kind == AllocAccountingKind::VirtualMapping && v.view_size_bytes > 0ULL) {
            add_finding(report.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_virtual_mapping_as_actual",
                        "alloc_id=" + std::to_string(v.alloc_id),
                        "actual_allocated_or_lazy_working_set", "virtual_mapping",
                        "virtual address mapping size cannot be submitted as a billed actual allocation view");
        }
    }
    if (!ledger.actual_alloc_roots.empty() || !ledger.actual_alloc_sub_views.empty()) {
        const RootViewAuditResult rv = verify_alloc_roots_and_views(
            ledger.actual_alloc_roots, ledger.actual_alloc_sub_views);
        report.findings.insert(report.findings.end(), rv.findings.begin(), rv.findings.end());
        if (report.model_root_bytes_by_pool.empty()) {
            report.model_root_bytes_by_pool = rv.model_root_bytes_by_pool;
        }
        if (report.context_root_bytes_by_pool.empty()) {
            report.context_root_bytes_by_pool = rv.context_root_bytes_by_pool;
        }
    }

    // 4. Three reuse contracts (SameSessionContextRetry / CrossSessionModelReuseG4 / ModelReloadG5).
    ++report.checked_categories;
    std::vector<std::string> exp_stable_ids;
    for (const auto & d : facts.topology.devices) {
        if (!d.stable_device_id.empty()) {
            exp_stable_ids.push_back(d.stable_device_id);
        }
    }
    std::map<std::uint32_t, std::uint64_t> rem_caps;
    for (const auto & pb : candidate.pool_budgets) {
        if (pb.capacity_known) {
            rem_caps[pb.mem_pool_id] = pb.remaining_bytes;
        }
    }
    const std::string expected_trunk_id = compute_expected_trunk_identity(facts);

    if (ledger.reuse_kind == ReceiptReuseKind::SameSessionContextRetry || ledger.context_reused) {
        if (ledger.reuse_kind == ReceiptReuseKind::CrossSessionModelReuseG4) {
            add_finding(report.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_g4_misused_context_reuse_proof",
                        "reuse_kind", "separate_g4_model_proof", "context_reused=true+reuse_kind=g4",
                        "cross-session G4 rebuild cannot combine same-session context reuse with G4 model reuse");
        }
        if (ledger.source_context_was_published) {
            add_finding(report.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_context_reuse_from_published_rejected",
                        "source_context_was_published", "false", "true",
                        "same-session context retry only accepts an unpublished context");
        }
        if (!ledger.context_reuse_compat_verified ||
            ledger.reused_from_attempt_id >= ledger.attempt_id) {
            add_finding(report.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_context_reuse_unverified",
                        "context_reuse", "compat_verified=true && reused_from < attempt_id",
                        "compat_verified=" + std::string(ledger.context_reuse_compat_verified ? "true" : "false") +
                        ",reused_from=" + std::to_string(ledger.reused_from_attempt_id) +
                        ",attempt_id=" + std::to_string(ledger.attempt_id),
                        "same-session context retry requires verified compatibility and strictly increasing attempt_id");
        }
    } else if (ledger.reuse_kind == ReceiptReuseKind::CrossSessionModelReuseG4 ||
               ledger.model_reuse_compat_verified ||
               ledger.model_reuse_proof.proof_populated) {
        std::vector<DeviceLayerPlacement> exp_placement;
        for (const auto & c : candidate.exact_layout_commitments) {
            DeviceLayerPlacement p{};
            p.device_idx = c.device_idx;
            p.stable_device_id = c.stable_device_id;
            p.resident_layer_ids = c.expected_resident_layer_ids;
            p.paged_layer_ids = c.expected_paged_layer_ids;
            exp_placement.push_back(std::move(p));
        }
        (void) verify_model_reuse_proof(
            ledger.model_reuse_proof,
            ledger.model_reuse_compat_verified,
            ledger.session_id,
            ledger.attempt_id,
            expected_trunk_id,
            exp_stable_ids,
            exp_placement,
            model_ledger,
            rem_caps.empty() ? nullptr : &rem_caps,
            report.findings);
    } else if (ledger.reuse_kind == ReceiptReuseKind::ModelReloadG5) {
        const std::uint64_t eff_prior_gen = (ledger.prior_model_generation > 0ULL)
            ? ledger.prior_model_generation
            : candidate.expected_prior_model_generation;
        std::map<std::uint32_t, std::uint64_t> pool_caps;
        for (const auto & pb : candidate.pool_budgets) {
            if (pb.capacity_known) {
                pool_caps[pb.mem_pool_id] = pb.pool_cap_d_bytes;
            }
        }
        (void) verify_g5_reload_generation(
            ledger.model_receipt,
            eff_prior_gen,
            ledger.prior_model_root_alloc_ids,
            ledger.actual_alloc_views,
            ledger.actual_alloc_roots,
            ledger.model_reuse_proof.proof_populated ? &ledger.model_reuse_proof : nullptr,
            model_ledger,
            pool_caps.empty() ? nullptr : &pool_caps,
            report.findings);
    }

    // 5. Binding contracts (exact / authorized range / finite set / reserved dynamic paths / predictions).
    ++report.checked_categories;
    (void) verify_binding_contracts(
        candidate.exact_layout_commitments,
        ledger.device_moe_receipts,
        candidate.authorized_range_commitments,
        ledger.actual_range_values,
        candidate.authorized_set_commitments,
        ledger.actual_set_values,
        candidate.reserved_dynamic_paths,
        ledger.actual_dynamic_paths,
        ledger.observation_records,
        report.findings);

    // 6. Capability provider & ABI receipts.
    ++report.checked_categories;
    (void) verify_capability_receipts(ledger.capability_receipts, report.findings);

    // 7. Streaming fits_in_cs consistency against effective n_ctx_seq and aligned CS.
    ++report.checked_categories;
    if (ledger.actual_kv_path == "streaming_qsa") {
        if (ledger.actual_n_ctx_seq > 0u && ledger.actual_streaming_cs_tokens > 0u) {
            const bool real_fits = compute_fits_in_cs(ledger.actual_n_ctx_seq, ledger.actual_streaming_cs_tokens);
            if (real_fits || ledger.actual_fits_in_cs) {
                add_finding(report.findings, LedgerFindingSeverity::Error,
                            "hard_conflict", "post_load_streaming_fits_in_cs_inconsistent",
                            "streaming_qsa",
                            "aligned_cs_tokens < effective_n_ctx_seq && actual_fits_in_cs=false",
                            "cs_tokens=" + std::to_string(ledger.actual_streaming_cs_tokens) +
                            ",n_ctx_seq=" + std::to_string(ledger.actual_n_ctx_seq) +
                            ",fits_in_cs=" + std::string(ledger.actual_fits_in_cs ? "true" : "false"),
                            "streaming KV cannot be active when aligned CS covers the effective sequence context");
            }
        }
    } else if (ledger.actual_fits_in_cs &&
               ledger.actual_n_ctx_seq > 0u &&
               ledger.actual_aligned_cs_tokens > 0u &&
               !compute_fits_in_cs(ledger.actual_n_ctx_seq, ledger.actual_aligned_cs_tokens)) {
        add_finding(report.findings, LedgerFindingSeverity::Error,
                    "hard_conflict", "post_load_fits_in_cs_mismatch",
                    "fits_in_cs",
                    "aligned_cs_tokens >= effective_n_ctx_seq",
                    "aligned_cs_tokens=" + std::to_string(ledger.actual_aligned_cs_tokens) +
                    ",n_ctx_seq=" + std::to_string(ledger.actual_n_ctx_seq),
                    "receipt claimed fits_in_cs=true despite aligned CS being smaller than effective n_ctx_seq");
    }

    // 8. Per-instance frozen OpsTable binding verification (when receipt is supplied).
    ++report.checked_categories;
    if (ledger.instance_dispatch_receipt.populated) {
        (void) verify_instance_dispatch_receipt(
            candidate.declared_instance_dispatch,
            ledger.instance_dispatch_receipt,
            &ledger.device_moe_receipts,
            report.findings);
    }

    // 9. Minimum receipt completeness check when strict mode is requested.
    if (strict_minimum_receipt) {
        if (ledger.model_receipt.model_identity.empty() || ledger.model_receipt.model_generation == 0ULL) {
            add_finding(report.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_model_receipt_incomplete",
                        "model_receipt", "non_empty_identity_and_generation",
                        "identity=" + ledger.model_receipt.model_identity +
                        ",gen=" + std::to_string(ledger.model_receipt.model_generation),
                        "minimum post-load receipt requires model identity and generation");
        }
        if (ledger.actual_n_ctx_seq == 0u || ledger.actual_n_seq_eff == 0u) {
            add_finding(report.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_context_dims_missing",
                        "context_dims", "n_ctx_seq>0 && n_seq_eff>0",
                        "n_ctx_seq=" + std::to_string(ledger.actual_n_ctx_seq) +
                        ",n_seq_eff=" + std::to_string(ledger.actual_n_seq_eff),
                        "minimum post-load receipt requires effective n_ctx_seq and n_seq_eff");
        }
        if (facts.topology.ppr_experts_enabled && facts.model.is_moe &&
            !facts.topology.devices.empty() && facts.topology.backend != BackendKind::Cpu &&
            ledger.device_moe_receipts.empty()) {
            add_finding(report.findings, LedgerFindingSeverity::Error,
                        "hard_conflict", "post_load_device_moe_receipt_missing",
                        "device_moe_receipts", "non_empty", "empty",
                        "GPU MoE execution with paged experts requires per-device resident/paged layer and slot receipts");
        }
    }

    bool any_error = false;
    for (const auto & f : report.findings) {
        if (f.severity == LedgerFindingSeverity::Error) {
            any_error = true;
            break;
        }
    }
    report.strict_ok = !any_error;
    report.shadow_ok = !any_error;
    return report;
}

std::string serialize_shadow_ledger_audit_json(const ShadowLedgerAuditReport & report) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "{"
       << "\"strict_ok\":" << (report.strict_ok ? "true" : "false")
       << ",\"shadow_ok\":" << (report.shadow_ok ? "true" : "false")
       << ",\"checked_categories\":" << report.checked_categories
       << ",\"reuse_kind\":" << json_escape_local(receipt_reuse_kind_name(report.reuse_kind))
       << ",\"build_identity\":{"
       << "\"engine_commit\":" << json_escape_local(report.build_identity.engine_commit)
       << ",\"engine_tree\":" << json_escape_local(report.build_identity.engine_tree)
       << ",\"adapter_patch_sha256\":" << json_escape_local(report.build_identity.adapter_patch_sha256)
       << ",\"build_target\":" << json_escape_local(report.build_identity.build_target)
       << ",\"ext_request\":" << json_escape_local(report.build_identity.ext_request)
       << ",\"ext_default_table_version\":" << json_escape_local(report.build_identity.ext_default_table_version)
       << ",\"ext_profile\":" << json_escape_local(report.build_identity.ext_profile)
       << ",\"any_ext_enabled\":" << (report.build_identity.ext_caps.any_enabled() ? "true" : "false")
       << "}"
       << ",\"model_root_bytes_by_pool\":{";
    bool first = true;
    for (const auto & [pid, bytes] : report.model_root_bytes_by_pool) {
        if (!first) os << ",";
        first = false;
        os << "\"" << pid << "\":" << bytes;
    }
    os << "},\"context_root_bytes_by_pool\":{";
    first = true;
    for (const auto & [pid, bytes] : report.context_root_bytes_by_pool) {
        if (!first) os << ",";
        first = false;
        os << "\"" << pid << "\":" << bytes;
    }
    os << "},\"findings\":[";
    for (std::size_t i = 0; i < report.findings.size(); ++i) {
        if (i > 0u) os << ",";
        const auto & f = report.findings[i];
        os << "{\"severity\":" << json_escape_local(ledger_finding_severity_name(f.severity))
           << ",\"code\":" << json_escape_local(f.code)
           << ",\"rule_id\":" << json_escape_local(f.rule_id)
           << ",\"subject\":" << json_escape_local(f.subject)
           << ",\"expected\":" << json_escape_local(f.expected)
           << ",\"actual\":" << json_escape_local(f.actual)
           << ",\"detail\":" << json_escape_local(f.detail)
           << "}";
    }
    os << "]}";
    return os.str();
}

} // namespace ppr
