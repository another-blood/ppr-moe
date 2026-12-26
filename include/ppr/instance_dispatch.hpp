#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ppr {

struct DeviceMoEReceipt;
struct LedgerFinding;

// Per-instance frozen kernel tuning bitmask (consumed by backend OpBridge).
// Correctness fixes are unconditional once compiled in and never controlled by tuning bits.
enum KernelTuningFlag : std::uint32_t {
    kKernelTuneDefaultZero            = 0u,
    kKernelTuneHipRdna3MmvqMaxBatch   = 1u << 0,
    kKernelTuneHipRdna3MmvqRowsPerBlk = 1u << 1,
    kKernelTuneVkInkling2Fusion       = 1u << 8,
    kKernelTuneVkMmidSmallBatch       = 1u << 9,
};

// Allocates a process-wide unique non-zero identifier for a single inference context instance.
std::uint64_t allocate_context_instance_id() noexcept;

// Canonical strategy identifier normalization helpers.
std::string canonical_moe_evict_ops_id(std::string_view raw) noexcept;
bool is_valid_moe_evict_ops_id(std::string_view id) noexcept;
bool is_valid_moe_transfer_ops_id(std::string_view id) noexcept;
bool is_valid_kv_stream_move_ops_id(std::string_view id) noexcept;
bool is_valid_kv_warm_gather_ops_id(std::string_view id) noexcept;

// Per-device frozen strategy table for MoE VRAM cache promotion and victim selection.
struct MoeEvictOps {
    const char * strategy_id = "none";
    void (*on_hit_promote)(void * owner,
                           std::size_t dev_idx,
                           std::size_t class_idx,
                           std::size_t slot,
                           std::size_t il,
                           std::size_t expert) = nullptr;
    std::size_t (*select_victim)(void * owner,
                                 std::size_t dev_idx,
                                 std::size_t class_idx,
                                 std::size_t il,
                                 bool allow_grace_override,
                                 bool * out_overrode_grace,
                                 bool * out_cold_recycled) = nullptr;
    void (*on_prefill_to_decode)(void * owner) noexcept = nullptr;
    void * user_ctx = nullptr;
};

// Per-instance frozen strategy table for MoE async H2D and dual-branch orchestration.
struct MoeTransferOps {
    const char * strategy_id         = "sync_ordinary";
    bool         async_h2d_enabled   = false;
    bool         dual_branch_enabled = false;
    bool         sched_skip_enabled  = false;
    bool (*should_engage_dual_branch)(const MoeTransferOps * self,
                                      bool has_dual_graph,
                                      bool use_layer_async_h2d,
                                      bool is_decode_step,
                                      bool has_hits,
                                      bool has_misses) noexcept = nullptr;
    void (*upload_role)(void * backend,
                        void * bank,
                        const void * src,
                        std::size_t offset,
                        std::size_t nbytes,
                        bool is_metal_uma,
                        bool already_direct,
                        bool use_async_h2d) noexcept = nullptr;
    void (*sync_to_compute)(void * backend, bool use_async_h2d) noexcept = nullptr;
    void (*set_branch_skip)(void * sched, const void * node, bool skip) noexcept = nullptr;
    void * user_ctx = nullptr;
};

// Per-instance frozen strategy table for native sparse Streaming KV row movement & scatter.
struct KvStreamMoveOps {
    const char * strategy_id          = "disabled";
    bool         gpu_scatter_enabled  = false;
    bool         metal_direct_enabled = false;
    std::uint32_t (*compute_scatter_rows)(const KvStreamMoveOps * self,
                                          std::uint32_t stage_cap_rows,
                                          std::uint32_t cnt,
                                          std::uint32_t n_sel) noexcept = nullptr;
    bool (*should_use_packed_scatter)(const KvStreamMoveOps * self,
                                      std::uint32_t scatter_n,
                                      bool has_upload_backend) noexcept = nullptr;
    void * user_ctx = nullptr;
};

// Per-instance frozen strategy table for paged KV Warm cache lookup and gather mode.
struct KvWarmGatherOps {
    const char * strategy_id             = "warm_none";
    bool         host_warm_enabled       = false;
    bool         gpu_lag1_enabled        = false;
    bool         quant_ext_fused_enabled = false;
    bool (*should_gather_on_gpu)(const KvWarmGatherOps * self,
                                 std::uint32_t warm_pages) noexcept = nullptr;
    bool (*uses_quant_ext_fused_gather)(const KvWarmGatherOps * self) noexcept = nullptr;
    void * user_ctx = nullptr;
};

// Built-in pure strategy table constructors (no heap allocation, zero global mutable state).
MoeTransferOps  make_builtin_moe_transfer_ops(std::string_view strategy_id) noexcept;
KvStreamMoveOps make_builtin_kv_stream_move_ops(std::string_view strategy_id) noexcept;
KvWarmGatherOps make_builtin_kv_warm_gather_ops(std::string_view strategy_id) noexcept;

// Planner-declared instance dispatch expectations (computed prior to resource binding).
struct DeclaredInstanceDispatch {
    std::string   moe_evict_policy    = "none";          // "none"|"auto"|"lru"|"freq_2q"
    std::string   moe_transfer_mode   = "sync_ordinary"; // "sync_ordinary"|"single_stream_async_h2d"|"dual_branch_ordinary_add"|"dual_branch_sched_skip"
    std::string   kv_stream_move_mode = "disabled";      // "disabled"|"auto_streaming"|"packed_h2d_gpu_scatter"|"direct_merged_copy"|"metal_shared_direct"
    std::string   kv_warm_gather_mode = "warm_none";     // "warm_none"|"warm_host_s2a"|"warm_gpu_f16_q8_lag1"|"warm_gpu_quant_ext_fused"
    std::uint32_t kernel_tuning_flags = kKernelTuneDefaultZero;
    bool          kernel_tuning_flags_enforced = false;
};

// Post-load receipt for AoS sidecar activation and startup auto-pack outcome.
struct AosSidecarReceipt {
    bool          populated        = false;
    std::string   status           = "not_active";
    std::string   path;
    std::uint64_t pack_elapsed_ms  = 0u;
    std::uint64_t packed_experts   = 0u;
    bool          direct_io_active = false;
    std::string   detail;
};

// Actual post-bind dispatch receipt collected from a frozen inference context instance.
struct BoundInstanceDispatchReceipt {
    bool          populated           = false;
    bool          frozen              = false;
    std::uint64_t context_instance_id = 0u;
    std::string   moe_evict_bound     = "none";
    std::vector<std::pair<std::int32_t, std::string>> per_device_evict_bound;
    std::string   moe_transfer_bound   = "sync_ordinary";
    std::string   kv_stream_move_bound = "disabled";
    std::string   kv_warm_gather_bound = "warm_none";
    std::uint32_t kernel_tuning_bound_flags = kKernelTuneDefaultZero;
    AosSidecarReceipt aos_receipt{};
};

// Per-instance immutable-once-frozen dispatch container owned by a single inference context.
class InstanceDispatchTable {
public:
    explicit InstanceDispatchTable(std::uint64_t instance_id = 0u) noexcept;

    std::uint64_t instance_id() const noexcept { return instance_id_; }
    bool is_frozen() const noexcept { return frozen_; }

    // Mutators succeed only before freeze(); calls after freeze() return false without mutation.
    bool bind_moe_evict(const MoeEvictOps & ops) noexcept;
    bool bind_device_moe_evict(std::int32_t device_idx, const MoeEvictOps & ops);
    bool bind_moe_transfer(const MoeTransferOps & ops) noexcept;
    bool bind_kv_stream_move(const KvStreamMoveOps & ops) noexcept;
    bool bind_kv_warm_gather(const KvWarmGatherOps & ops) noexcept;
    bool bind_kernel_tuning_flags(std::uint32_t flags) noexcept;

    // Irreversibly freezes this dispatch table for the lifetime of the owning context.
    void freeze() noexcept { frozen_ = true; }

    const MoeEvictOps &     moe_evict() const noexcept { return moe_evict_; }
    const MoeTransferOps &  moe_transfer() const noexcept { return moe_transfer_; }
    const KvStreamMoveOps & kv_stream_move() const noexcept { return kv_stream_move_; }
    const KvWarmGatherOps & kv_warm_gather() const noexcept { return kv_warm_gather_; }
    std::uint32_t           kernel_tuning_flags() const noexcept { return kernel_tuning_flags_; }

    const MoeEvictOps * find_device_moe_evict(std::int32_t device_idx) const noexcept;
    BoundInstanceDispatchReceipt export_receipt() const;

private:
    std::uint64_t instance_id_ = 0u;
    bool          frozen_      = false;
    MoeEvictOps     moe_evict_{};
    std::vector<std::pair<std::int32_t, MoeEvictOps>> per_device_moe_evict_;
    MoeTransferOps  moe_transfer_{};
    KvStreamMoveOps kv_stream_move_{};
    KvWarmGatherOps kv_warm_gather_{};
    std::uint32_t   kernel_tuning_flags_ = kKernelTuneDefaultZero;
};

// Verifies that actual per-instance frozen bindings match the planner declaration and device receipts.
bool verify_instance_dispatch_receipt(
    const DeclaredInstanceDispatch & declared,
    const BoundInstanceDispatchReceipt & bound,
    const std::vector<DeviceMoEReceipt> * device_moe_receipts,
    std::vector<LedgerFinding> & out_findings);

} // namespace ppr
