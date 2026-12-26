#include "ppr/instance_dispatch.hpp"

#include "ppr/execution_ledger.hpp"

#include <algorithm>
#include <atomic>

namespace ppr {

namespace {

std::atomic<std::uint64_t> g_next_context_instance_id{1u};

void add_dispatch_finding(std::vector<LedgerFinding> & out,
                          LedgerFindingSeverity severity,
                          const char * code,
                          const char * rule_id,
                          const std::string & subject,
                          const std::string & expected,
                          const std::string & actual,
                          const std::string & detail) {
    LedgerFinding f{};
    f.severity = severity;
    f.code     = code ? code : "";
    f.rule_id  = rule_id ? rule_id : "";
    f.subject  = subject;
    f.expected = expected;
    f.actual   = actual;
    f.detail   = detail;
    out.push_back(std::move(f));
}

bool dual_branch_never(const MoeTransferOps * /*self*/,
                       bool /*has_dual_graph*/,
                       bool /*use_layer_async_h2d*/,
                       bool /*is_decode_step*/,
                       bool /*has_hits*/,
                       bool /*has_misses*/) noexcept {
    return false;
}

bool dual_branch_when_partial_hit(const MoeTransferOps * self,
                                  bool has_dual_graph,
                                  bool use_layer_async_h2d,
                                  bool is_decode_step,
                                  bool has_hits,
                                  bool has_misses) noexcept {
    return self != nullptr &&
           self->dual_branch_enabled &&
           has_dual_graph &&
           use_layer_async_h2d &&
           is_decode_step &&
           has_hits &&
           has_misses;
}

std::uint32_t scatter_rows_disabled(const KvStreamMoveOps * /*self*/,
                                    std::uint32_t /*stage_cap_rows*/,
                                    std::uint32_t /*cnt*/,
                                    std::uint32_t /*n_sel*/) noexcept {
    return 0u;
}

std::uint32_t scatter_rows_packed_h2d(const KvStreamMoveOps * /*self*/,
                                      std::uint32_t stage_cap_rows,
                                      std::uint32_t cnt,
                                      std::uint32_t n_sel) noexcept {
    if (stage_cap_rows == 0u) {
        return 0u;
    }
    const std::uint64_t eff_cnt = std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(cnt));
    const std::uint64_t base_sel = std::max<std::uint64_t>(static_cast<std::uint64_t>(n_sel), 256ULL);
    const std::uint64_t rem = base_sel % 256ULL;
    const std::uint64_t per_tok = (rem == 0ULL) ? base_sel : (base_sel + (256ULL - rem));
    const std::uint64_t cap = static_cast<std::uint64_t>(stage_cap_rows);
    if (per_tok >= cap || eff_cnt > cap / per_tok) {
        return stage_cap_rows;
    }
    return static_cast<std::uint32_t>(eff_cnt * per_tok);
}

bool packed_scatter_disabled(const KvStreamMoveOps * /*self*/,
                             std::uint32_t /*scatter_n*/,
                             bool /*has_upload_backend*/) noexcept {
    return false;
}

bool packed_scatter_enabled(const KvStreamMoveOps * self,
                            std::uint32_t scatter_n,
                            bool has_upload_backend) noexcept {
    return self != nullptr &&
           self->gpu_scatter_enabled &&
           scatter_n > 0u &&
           has_upload_backend;
}

bool warm_gather_never_gpu(const KvWarmGatherOps * /*self*/,
                           std::uint32_t /*warm_pages*/) noexcept {
    return false;
}

bool warm_gather_on_gpu_when_active(const KvWarmGatherOps * self,
                                    std::uint32_t warm_pages) noexcept {
    return self != nullptr && self->gpu_lag1_enabled && warm_pages > 0u;
}

bool warm_uses_quant_ext_false(const KvWarmGatherOps * /*self*/) noexcept {
    return false;
}

bool warm_uses_quant_ext_true(const KvWarmGatherOps * self) noexcept {
    return self != nullptr && self->quant_ext_fused_enabled;
}

} // namespace

std::uint64_t allocate_context_instance_id() noexcept {
    std::uint64_t id = g_next_context_instance_id.fetch_add(1u, std::memory_order_relaxed);
    if (id == 0u) {
        id = g_next_context_instance_id.fetch_add(1u, std::memory_order_relaxed);
    }
    return id;
}

std::string canonical_moe_evict_ops_id(std::string_view raw) noexcept {
    if (raw == "freq" || raw == "2q" || raw == "freq_2q") {
        return "freq_2q";
    }
    if (raw == "lru") {
        return "lru";
    }
    if (raw == "auto") {
        return "auto";
    }
    if (raw == "mock") {
        return "mock";
    }
    if (raw == "none" || raw.empty()) {
        return "none";
    }
    return std::string(raw);
}

bool is_valid_moe_evict_ops_id(std::string_view id) noexcept {
    return id == "none" || id == "lru" || id == "freq_2q" || id == "mock";
}

bool is_valid_moe_transfer_ops_id(std::string_view id) noexcept {
    return id == "sync_ordinary" ||
           id == "single_stream_async_h2d" ||
           id == "dual_branch_ordinary_add" ||
           id == "dual_branch_sched_skip" ||
           id == "mock";
}

bool is_valid_kv_stream_move_ops_id(std::string_view id) noexcept {
    return id == "disabled" ||
           id == "packed_h2d_gpu_scatter" ||
           id == "direct_merged_copy" ||
           id == "metal_shared_direct" ||
           id == "mock";
}

bool is_valid_kv_warm_gather_ops_id(std::string_view id) noexcept {
    return id == "warm_none" ||
           id == "warm_host_s2a" ||
           id == "warm_gpu_f16_q8_lag1" ||
           id == "warm_gpu_quant_ext_fused" ||
           id == "mock";
}

MoeTransferOps make_builtin_moe_transfer_ops(std::string_view strategy_id) noexcept {
    MoeTransferOps ops{};
    if (strategy_id == "dual_branch_sched_skip") {
        ops.strategy_id               = "dual_branch_sched_skip";
        ops.async_h2d_enabled         = true;
        ops.dual_branch_enabled       = true;
        ops.sched_skip_enabled        = true;
        ops.should_engage_dual_branch = &dual_branch_when_partial_hit;
        return ops;
    }
    if (strategy_id == "dual_branch_ordinary_add") {
        ops.strategy_id               = "dual_branch_ordinary_add";
        ops.async_h2d_enabled         = true;
        ops.dual_branch_enabled       = true;
        ops.sched_skip_enabled        = false;
        ops.should_engage_dual_branch = &dual_branch_when_partial_hit;
        return ops;
    }
    if (strategy_id == "single_stream_async_h2d") {
        ops.strategy_id               = "single_stream_async_h2d";
        ops.async_h2d_enabled         = true;
        ops.dual_branch_enabled       = false;
        ops.sched_skip_enabled        = false;
        ops.should_engage_dual_branch = &dual_branch_never;
        return ops;
    }
    ops.strategy_id               = "sync_ordinary";
    ops.async_h2d_enabled         = false;
    ops.dual_branch_enabled       = false;
    ops.sched_skip_enabled        = false;
    ops.should_engage_dual_branch = &dual_branch_never;
    return ops;
}

KvStreamMoveOps make_builtin_kv_stream_move_ops(std::string_view strategy_id) noexcept {
    KvStreamMoveOps ops{};
    if (strategy_id == "packed_h2d_gpu_scatter") {
        ops.strategy_id               = "packed_h2d_gpu_scatter";
        ops.gpu_scatter_enabled       = true;
        ops.metal_direct_enabled      = false;
        ops.compute_scatter_rows      = &scatter_rows_packed_h2d;
        ops.should_use_packed_scatter = &packed_scatter_enabled;
        return ops;
    }
    if (strategy_id == "direct_merged_copy") {
        ops.strategy_id               = "direct_merged_copy";
        ops.gpu_scatter_enabled       = false;
        ops.metal_direct_enabled      = false;
        ops.compute_scatter_rows      = &scatter_rows_disabled;
        ops.should_use_packed_scatter = &packed_scatter_disabled;
        return ops;
    }
    if (strategy_id == "metal_shared_direct") {
        ops.strategy_id               = "metal_shared_direct";
        ops.gpu_scatter_enabled       = false;
        ops.metal_direct_enabled      = true;
        ops.compute_scatter_rows      = &scatter_rows_disabled;
        ops.should_use_packed_scatter = &packed_scatter_disabled;
        return ops;
    }
    ops.strategy_id               = "disabled";
    ops.gpu_scatter_enabled       = false;
    ops.metal_direct_enabled      = false;
    ops.compute_scatter_rows      = &scatter_rows_disabled;
    ops.should_use_packed_scatter = &packed_scatter_disabled;
    return ops;
}

KvWarmGatherOps make_builtin_kv_warm_gather_ops(std::string_view strategy_id) noexcept {
    KvWarmGatherOps ops{};
    if (strategy_id == "warm_gpu_quant_ext_fused") {
        ops.strategy_id                 = "warm_gpu_quant_ext_fused";
        ops.host_warm_enabled           = false;
        ops.gpu_lag1_enabled            = true;
        ops.quant_ext_fused_enabled     = true;
        ops.should_gather_on_gpu        = &warm_gather_on_gpu_when_active;
        ops.uses_quant_ext_fused_gather = &warm_uses_quant_ext_true;
        return ops;
    }
    if (strategy_id == "warm_gpu_f16_q8_lag1") {
        ops.strategy_id                 = "warm_gpu_f16_q8_lag1";
        ops.host_warm_enabled           = false;
        ops.gpu_lag1_enabled            = true;
        ops.quant_ext_fused_enabled     = false;
        ops.should_gather_on_gpu        = &warm_gather_on_gpu_when_active;
        ops.uses_quant_ext_fused_gather = &warm_uses_quant_ext_false;
        return ops;
    }
    if (strategy_id == "warm_host_s2a") {
        ops.strategy_id                 = "warm_host_s2a";
        ops.host_warm_enabled           = true;
        ops.gpu_lag1_enabled            = false;
        ops.quant_ext_fused_enabled     = false;
        ops.should_gather_on_gpu        = &warm_gather_never_gpu;
        ops.uses_quant_ext_fused_gather = &warm_uses_quant_ext_false;
        return ops;
    }
    ops.strategy_id                 = "warm_none";
    ops.host_warm_enabled           = false;
    ops.gpu_lag1_enabled            = false;
    ops.quant_ext_fused_enabled     = false;
    ops.should_gather_on_gpu        = &warm_gather_never_gpu;
    ops.uses_quant_ext_fused_gather = &warm_uses_quant_ext_false;
    return ops;
}

InstanceDispatchTable::InstanceDispatchTable(std::uint64_t instance_id) noexcept
    : instance_id_(instance_id != 0u ? instance_id : allocate_context_instance_id()),
      moe_transfer_(make_builtin_moe_transfer_ops("sync_ordinary")),
      kv_stream_move_(make_builtin_kv_stream_move_ops("disabled")),
      kv_warm_gather_(make_builtin_kv_warm_gather_ops("warm_none")) {}

bool InstanceDispatchTable::bind_moe_evict(const MoeEvictOps & ops) noexcept {
    if (frozen_) {
        return false;
    }
    moe_evict_ = ops;
    return true;
}

bool InstanceDispatchTable::bind_device_moe_evict(std::int32_t device_idx, const MoeEvictOps & ops) {
    if (frozen_) {
        return false;
    }
    for (auto & kv : per_device_moe_evict_) {
        if (kv.first == device_idx) {
            kv.second = ops;
            return true;
        }
    }
    per_device_moe_evict_.emplace_back(device_idx, ops);
    std::sort(per_device_moe_evict_.begin(), per_device_moe_evict_.end(),
              [](const auto & a, const auto & b) noexcept { return a.first < b.first; });
    return true;
}

bool InstanceDispatchTable::bind_moe_transfer(const MoeTransferOps & ops) noexcept {
    if (frozen_) {
        return false;
    }
    moe_transfer_ = ops;
    return true;
}

bool InstanceDispatchTable::bind_kv_stream_move(const KvStreamMoveOps & ops) noexcept {
    if (frozen_) {
        return false;
    }
    kv_stream_move_ = ops;
    return true;
}

bool InstanceDispatchTable::bind_kv_warm_gather(const KvWarmGatherOps & ops) noexcept {
    if (frozen_) {
        return false;
    }
    kv_warm_gather_ = ops;
    return true;
}

bool InstanceDispatchTable::bind_kernel_tuning_flags(std::uint32_t flags) noexcept {
    if (frozen_) {
        return false;
    }
    kernel_tuning_flags_ = flags;
    return true;
}

const MoeEvictOps * InstanceDispatchTable::find_device_moe_evict(std::int32_t device_idx) const noexcept {
    for (const auto & kv : per_device_moe_evict_) {
        if (kv.first == device_idx) {
            return &kv.second;
        }
    }
    return nullptr;
}

BoundInstanceDispatchReceipt InstanceDispatchTable::export_receipt() const {
    BoundInstanceDispatchReceipt r{};
    r.populated           = true;
    r.frozen              = frozen_;
    r.context_instance_id = instance_id_;
    r.moe_evict_bound     = moe_evict_.strategy_id ? moe_evict_.strategy_id : "none";
    for (const auto & kv : per_device_moe_evict_) {
        r.per_device_evict_bound.emplace_back(
            kv.first,
            kv.second.strategy_id ? std::string(kv.second.strategy_id) : std::string("none"));
    }
    r.moe_transfer_bound        = moe_transfer_.strategy_id ? moe_transfer_.strategy_id : "sync_ordinary";
    r.kv_stream_move_bound      = kv_stream_move_.strategy_id ? kv_stream_move_.strategy_id : "disabled";
    r.kv_warm_gather_bound      = kv_warm_gather_.strategy_id ? kv_warm_gather_.strategy_id : "warm_none";
    r.kernel_tuning_bound_flags = kernel_tuning_flags_;
    return r;
}

bool verify_instance_dispatch_receipt(
    const DeclaredInstanceDispatch & declared,
    const BoundInstanceDispatchReceipt & bound,
    const std::vector<DeviceMoEReceipt> * device_moe_receipts,
    std::vector<LedgerFinding> & out_findings) {
    bool ok = true;

    if (!bound.populated) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_missing",
                             "instance_dispatch", "populated=true", "populated=false",
                             "post-load instance dispatch receipt is missing");
        return false;
    }
    if (!bound.frozen) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_unfrozen",
                             "instance_dispatch.frozen", "true", "false",
                             "instance dispatch table must be frozen before context publication");
        ok = false;
    }
    if (bound.context_instance_id == 0u) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_missing_id",
                             "instance_dispatch.context_instance_id", ">0", "0",
                             "instance dispatch receipt must carry a non-zero context_instance_id");
        ok = false;
    }

    const std::string decl_evict  = canonical_moe_evict_ops_id(declared.moe_evict_policy);
    const std::string bound_evict = canonical_moe_evict_ops_id(bound.moe_evict_bound);
    if (!is_valid_moe_evict_ops_id(bound_evict)) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_invalid_id",
                             "instance_dispatch.moe_evict", "none|lru|freq_2q|mock", bound.moe_evict_bound,
                             "bound moe_evict strategy identifier is invalid");
        ok = false;
    } else if (decl_evict != "auto" && decl_evict != "none") {
        // When actual runtime has no paged layers (all-resident), bound "none" is legal.
        const bool all_resident_bypass = (bound_evict == "none");
        if (!all_resident_bypass && bound_evict != decl_evict) {
            add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                                 "hard_conflict", "post_load_instance_dispatch_mismatch",
                                 "instance_dispatch.moe_evict", decl_evict, bound_evict,
                                 "bound moe_evict OpsTable disagrees with declared eviction policy");
            ok = false;
        }
    }

    if (device_moe_receipts != nullptr && !bound.per_device_evict_bound.empty()) {
        for (const auto & dmr : *device_moe_receipts) {
            if (dmr.paged_layer_ids.empty() || dmr.paged_slots == 0u) {
                continue;
            }
            const std::string expected_dev_ops = canonical_moe_evict_ops_id(dmr.effective_vram_policy);
            for (const auto & kv : bound.per_device_evict_bound) {
                if (kv.first == dmr.device_idx) {
                    const std::string actual_dev_ops = canonical_moe_evict_ops_id(kv.second);
                    if (actual_dev_ops != expected_dev_ops && actual_dev_ops != "mock") {
                        add_dispatch_finding(
                            out_findings, LedgerFindingSeverity::Error,
                            "hard_conflict", "post_load_instance_evict_device_mismatch",
                            "instance_dispatch.device[" + std::to_string(dmr.device_idx) + "].moe_evict",
                            expected_dev_ops, actual_dev_ops,
                            "per-device frozen MoeEvictOps disagrees with DeviceMoEReceipt effective_vram_policy");
                        ok = false;
                    }
                    break;
                }
            }
        }
    }

    bool all_devices_resident = false;
    if (device_moe_receipts != nullptr && !device_moe_receipts->empty()) {
        all_devices_resident = true;
        for (const auto & dmr : *device_moe_receipts) {
            if (!dmr.paged_layer_ids.empty() || dmr.paged_slots > 0u) {
                all_devices_resident = false;
                break;
            }
        }
    }

    if (!is_valid_moe_transfer_ops_id(bound.moe_transfer_bound)) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_invalid_id",
                             "instance_dispatch.moe_transfer",
                             "sync_ordinary|single_stream_async_h2d|dual_branch_ordinary_add|dual_branch_sched_skip|mock",
                             bound.moe_transfer_bound,
                             "bound moe_transfer strategy identifier is invalid");
        ok = false;
    } else if (declared.moe_transfer_mode == "auto_async_h2d") {
        if (!all_devices_resident && bound.moe_transfer_bound == "sync_ordinary") {
            add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                                 "hard_conflict", "post_load_instance_dispatch_mismatch",
                                 "instance_dispatch.moe_transfer",
                                 "single_stream_async_h2d|dual_branch_ordinary_add|dual_branch_sched_skip",
                                 bound.moe_transfer_bound,
                                 "async H2D declared active for paged MoE but bound moe_transfer OpsTable fell back to sync_ordinary");
            ok = false;
        }
    } else if (!declared.moe_transfer_mode.empty() &&
               declared.moe_transfer_mode != "auto" &&
               !(all_devices_resident && bound.moe_transfer_bound == "sync_ordinary") &&
               bound.moe_transfer_bound != declared.moe_transfer_mode) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_mismatch",
                             "instance_dispatch.moe_transfer",
                             declared.moe_transfer_mode, bound.moe_transfer_bound,
                             "bound moe_transfer OpsTable disagrees with declared transfer mode");
        ok = false;
    }

    if (!is_valid_kv_stream_move_ops_id(bound.kv_stream_move_bound)) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_invalid_id",
                             "instance_dispatch.kv_stream_move",
                             "disabled|packed_h2d_gpu_scatter|direct_merged_copy|metal_shared_direct|mock",
                             bound.kv_stream_move_bound,
                             "bound kv_stream_move strategy identifier is invalid");
        ok = false;
    } else if (declared.kv_stream_move_mode == "auto_streaming") {
        if (bound.kv_stream_move_bound == "disabled") {
            add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                                 "hard_conflict", "post_load_instance_dispatch_mismatch",
                                 "instance_dispatch.kv_stream_move",
                                 "packed_h2d_gpu_scatter|direct_merged_copy|metal_shared_direct",
                                 bound.kv_stream_move_bound,
                                 "streaming KV declared active but bound kv_stream_move OpsTable is disabled");
            ok = false;
        }
    } else if (!declared.kv_stream_move_mode.empty() &&
               bound.kv_stream_move_bound != declared.kv_stream_move_mode) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_mismatch",
                             "instance_dispatch.kv_stream_move",
                             declared.kv_stream_move_mode, bound.kv_stream_move_bound,
                             "bound kv_stream_move OpsTable disagrees with declared streaming KV mode");
        ok = false;
    }

    if (!is_valid_kv_warm_gather_ops_id(bound.kv_warm_gather_bound)) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_invalid_id",
                             "instance_dispatch.kv_warm_gather",
                             "warm_none|warm_host_s2a|warm_gpu_f16_q8_lag1|warm_gpu_quant_ext_fused|mock",
                             bound.kv_warm_gather_bound,
                             "bound kv_warm_gather strategy identifier is invalid");
        ok = false;
    } else if (!declared.kv_warm_gather_mode.empty() &&
               declared.kv_warm_gather_mode != "auto" &&
               bound.kv_warm_gather_bound != declared.kv_warm_gather_mode) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_instance_dispatch_mismatch",
                             "instance_dispatch.kv_warm_gather",
                             declared.kv_warm_gather_mode, bound.kv_warm_gather_bound,
                             "bound kv_warm_gather OpsTable disagrees with declared KV warm gather mode");
        ok = false;
    }

    if (declared.kernel_tuning_flags_enforced &&
        bound.kernel_tuning_bound_flags != declared.kernel_tuning_flags) {
        add_dispatch_finding(out_findings, LedgerFindingSeverity::Error,
                             "hard_conflict", "post_load_kernel_tuning_mismatch",
                             "instance_dispatch.kernel_tuning_flags",
                             std::to_string(declared.kernel_tuning_flags),
                             std::to_string(bound.kernel_tuning_bound_flags),
                             "bound backend kernel tuning flags disagree with declared tuning configuration");
        ok = false;
    }

    return ok;
}

} // namespace ppr
