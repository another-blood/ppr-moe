#pragma once

#include "ppr/aos_sidecar.hpp"

#include "ggml.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

struct gguf_context;

namespace ppr {

enum class Role { gate, up, down };
inline constexpr std::array<Role, 3> roles{Role::gate, Role::up, Role::down};
const char * role_name(Role role);

enum class IoDirectMode : std::uint8_t { off = 0, all = 1, prefill_only = 2, auto_select = 3 };

enum class ExpertLayout : std::uint8_t {
    none = 0,               // Dense (non-MoE) layer with no routed experts
    split_3role = 1,        // Separate ffn_gate_exps + ffn_up_exps + ffn_down_exps
    fused_gate_up_2role = 2,// Fused ffn_gate_up_exps (in Role::gate slot) + ffn_down_exps
    ungated_2role = 3,      // Non-gated ffn_up_exps + ffn_down_exps (no gate)
};
const char * expert_layout_name(ExpertLayout layout) noexcept;

enum class Failure {
    unsupported, invalid_metadata, out_of_range, io, short_read, source_changed, invalid_payload,
    insufficient_budget, allocation, busy, invalid_group, compute
};
const char * failure_name(Failure failure);

struct Error : std::runtime_error {
    Failure failure;
    std::size_t bytes_read;
    int system_error;
    std::uint64_t offset;

    Error(Failure failure, const std::string & message, std::size_t bytes_read = 0,
          int system_error = 0, std::uint64_t offset = 0);
};

struct FileIdentity {
    std::uint64_t device, inode, size;
    std::int64_t mtime_s, mtime_ns, ctime_s, ctime_ns;
    bool operator==(const FileIdentity & other) const;
};

struct ExpertBlock {
    ggml_type type;
    std::array<std::int64_t, 2> shape;
    std::uint64_t offset;
    std::size_t row_bytes;
    std::size_t bytes;
    std::uint32_t shard = 0;
};

enum class ScaleKind : std::uint8_t {
    weight = 0,
    input = 1,
};

struct ExpertScaleInfo {
    bool present = false;
    std::int64_t ne0 = 0;
    std::int64_t ne1 = 0;
    // 0 = per-tensor scalar [1]; 1 = per-expert [n_expert]; n_out = per-channel-per-expert [n_out, n_expert]
    std::size_t rows_per_expert = 0;
    std::uint64_t offset = 0;
    std::size_t bytes = 0;
    std::uint32_t shard = 0;

    bool is_scalar() const noexcept { return present && rows_per_expert == 0; }
    bool is_per_expert() const noexcept { return present && rows_per_expert > 0; }
};

struct ExpertArchProfile {
    std::string_view name;
    std::string_view key_prefix;
    bool has_shared_expert = false;
};

const ExpertArchProfile * find_expert_arch_profile(std::string_view architecture) noexcept;

class ExpertSource {
public:
    static std::shared_ptr<const ExpertSource> open(const char * path);
    static std::shared_ptr<const ExpertSource> open(const std::vector<std::string> & paths);
    static std::shared_ptr<const ExpertSource> open(FILE * file);
    static std::shared_ptr<const ExpertSource> open(const std::vector<FILE *> & files);
    // Read-only metadata-only open for pre-load fingerprinting & size estimation (skips sidecar I/O & O_DIRECT).
    static std::shared_ptr<const ExpertSource> open_metadata_only(const std::vector<std::string> & paths);
    // Clones an existing read-only ExpertSource (duplicating shard fds) and attaches a validated
    // PPRAOS01 v2 sidecar without mutating the shared base instance. Returns nullptr on mismatch.
    static std::shared_ptr<const ExpertSource> open_with_aos_sidecar_path(
        const ExpertSource & base,
        const std::string & sidecar_path,
        bool allow_direct_probe = true);
    ~ExpertSource();
    ExpertSource(const ExpertSource &) = delete;
    ExpertSource & operator=(const ExpertSource &) = delete;

    const std::string & architecture() const { return architecture_; }
    bool has_shared_expert() const { return has_shared_expert_; }
    bool has_expert_bias() const { return has_expert_bias_; }
    bool has_expert_scale() const { return has_expert_scale_; }
    bool has_expert_input_scale() const { return has_expert_input_scale_; }
    bool has_scaled_quant_experts() const { return has_scaled_quant_experts_; }
    bool role_prec_a4_disabled(std::size_t layer, Role role) const noexcept {
        if (layer >= role_prec_a4_disabled_.size()) {
            return false;
        }
        return role_prec_a4_disabled_[layer][static_cast<std::size_t>(role)];
    }
    std::uint64_t expert_scale_bytes() const { return expert_scale_bytes_; }
    ExpertScaleInfo scale_info(std::size_t layer, Role role, ScaleKind kind = ScaleKind::weight) const;
    const float * scale_data(std::size_t layer, Role role, ScaleKind kind = ScaleKind::weight) const;
    const float * expert_scale_ptr(std::size_t layer, std::size_t expert, Role role,
                                   ScaleKind kind = ScaleKind::weight) const;
    std::size_t shard_count() const { return shards_.size(); }
    const FileIdentity & identity() const { return shards_[0].identity; }
    const FileIdentity & shard_identity(std::size_t shard) const;
    std::size_t layers() const { return layers_.size(); }
    std::size_t moe_layer_count() const { return moe_layer_count_; }
    ExpertLayout layer_layout(std::size_t layer) const;
    bool is_moe_layer(std::size_t layer) const;
    bool has_role(std::size_t layer, Role role) const;
    std::size_t active_role_count(std::size_t layer) const;
    Role primary_role(std::size_t layer) const;
    const char * role_display_name(std::size_t layer, Role role) const;
    std::size_t experts() const { return experts_; }
    std::size_t layer_experts(std::size_t layer) const;
    std::size_t top_k() const { return top_k_; }
    std::size_t layer_top_k(std::size_t layer) const;
    std::uint32_t embedding_length() const { return embedding_length_; }
    std::uint32_t expert_ffn_length() const { return expert_ffn_length_; }
    std::uint32_t layer_ffn_length(std::size_t layer) const;
    std::uint32_t kv_head_dim_k() const noexcept { return kv_head_dim_k_; }
    std::uint32_t kv_head_dim_v() const noexcept { return kv_head_dim_v_; }
    const std::vector<std::uint32_t> & layer_kv_heads() const noexcept { return layer_kv_heads_; }
    std::uint64_t tensor_count() const { return tensor_count_; }
    std::uint64_t expert_bytes() const { return expert_bytes_; }
    std::uint64_t resident_tensor_bytes() const { return resident_tensor_bytes_; }
    std::uint64_t gpu_resident_non_expert_bytes() const noexcept { return gpu_resident_non_expert_bytes_; }
    std::uint64_t host_lookup_table_bytes() const noexcept { return host_lookup_table_bytes_; }
    std::uint64_t nextn_mtp_tensor_bytes() const noexcept { return nextn_mtp_tensor_bytes_; }
    std::uint64_t shared_expert_bytes() const { return shared_expert_bytes_; }
    std::uint64_t router_bytes() const { return router_bytes_; }
    std::size_t mapped_weight_window() const { return mapped_weight_window_; }
    bool fadv_random_applied() const { return fadv_random_applied_; }
    bool fadv_dontneed_enabled() const { return fadv_dontneed_enabled_; }
    std::uint64_t fadv_dontneed_calls() const { return fadv_dontneed_calls_.load(std::memory_order_relaxed); }
    std::uint64_t fadv_dontneed_bytes() const { return fadv_dontneed_bytes_.load(std::memory_order_relaxed); }
    std::uint64_t fadv_dontneed_failed() const { return fadv_dontneed_failed_.load(std::memory_order_relaxed); }
    std::uint64_t fadv_dontneed_skipped() const { return fadv_dontneed_skipped_.load(std::memory_order_relaxed); }
    // Per-source expert read counters. pread_calls counts expert read requests
    // (excluding GGUF metadata reads); fstat_calls counts every identity stat
    // on the expert fds, including the open-time stats.
    std::uint64_t pread_calls() const { return pread_calls_.load(std::memory_order_relaxed); }
    std::uint64_t fstat_calls() const { return fstat_calls_.load(std::memory_order_relaxed); }
    std::uint64_t merged_reads() const { return merged_reads_.load(std::memory_order_relaxed); }
    std::uint64_t merged_blocks() const { return merged_blocks_.load(std::memory_order_relaxed); }
    std::uint64_t io_uring_submits() const { return io_uring_submits_.load(std::memory_order_relaxed); }
    std::uint64_t io_uring_reqs() const { return io_uring_reqs_.load(std::memory_order_relaxed); }
    std::uint64_t io_uring_cqe_retries() const { return io_uring_cqe_retries_.load(std::memory_order_relaxed); }
    std::uint64_t io_uring_fixed_buf_reqs() const { return io_uring_fixed_buf_reqs_.load(std::memory_order_relaxed); }
    int fd() const { return shards_[0].fd; }
    int direct_fd() const { return shards_[0].direct_fd; }
    const std::string & model_path() const noexcept { return model_path_; }
    int shard_fd(std::size_t shard) const;
    int shard_direct_fd(std::size_t shard) const;
    bool has_direct_io() const;
    IoDirectMode direct_io_mode() const noexcept { return direct_io_mode_; }
    // Estimates total KV cache bytes across all attention layers for early EnvClass / VRAM classification.
    std::uint64_t estimate_kv_cache_bytes(std::uint64_t n_ctx,
                                          std::uint32_t n_seq_max = 1,
                                          ggml_type type_k = GGML_TYPE_F16,
                                          ggml_type type_v = GGML_TYPE_F16) const noexcept;
    std::vector<int> all_fds() const;
    std::vector<int> all_direct_fds() const;
    std::uint64_t page_size() const { return page_size_; }

    // Optional offline 4 KiB-aligned AoS ([gate|up|down]) sidecar cache (PPRAOS01).
    bool has_aos_cache() const noexcept {
        return aos_fd_ >= 0 && !aos_dir_.empty() &&
               !aos_runtime_disabled_.load(std::memory_order_acquire);
    }
    const std::string & aos_cache_path() const noexcept { return aos_cache_path_; }
    const std::string & aos_cache_origin() const noexcept { return aos_cache_origin_; }
    bool aos_direct_io_active() const noexcept {
        return has_aos_cache() && aos_direct_fd_ >= 0;
    }
    std::size_t aos_packed_experts() const noexcept { return aos_packed_experts_; }
    std::uint32_t aos_align_bytes() const noexcept { return aos_align_bytes_; }
    int aos_fd() const noexcept { return aos_fd_; }
    int aos_direct_fd() const noexcept { return aos_direct_fd_; }
    bool has_aos_expert(std::size_t layer, std::size_t expert) const noexcept;
    const AosDirEntry * aos_entry_ptr(std::size_t layer, std::size_t expert) const noexcept;
    bool verify_aos_role_payload(std::size_t layer, std::size_t expert, std::size_t role_idx,
                                 const void * data, std::size_t bytes) const noexcept;
    void disable_aos_runtime(const char * reason) const noexcept;
    std::array<std::uint8_t, 32> aos_model_fingerprint() const;
    std::uint64_t aos_reads() const noexcept { return aos_reads_.load(std::memory_order_relaxed); }
    std::uint64_t aos_direct_reads() const noexcept { return aos_direct_reads_.load(std::memory_order_relaxed); }
    std::uint64_t aos_bytes() const noexcept { return aos_bytes_.load(std::memory_order_relaxed); }
    void record_aos_read(std::uint64_t reqs, std::uint64_t bytes, bool direct = false) const noexcept;
    void verify_aos_identity() const;
    std::size_t read_aos_expert(std::size_t layer, std::size_t expert,
                                void * gate_dst, void * up_dst, void * down_dst,
                                bool use_direct, std::uint64_t & bytes_read_out,
                                void * aligned_bounce = nullptr,
                                std::size_t aligned_bounce_capacity = 0,
                                bool verify_block_identity = true) const;

    ExpertBlock block(std::size_t layer, std::size_t expert, Role role) const;
    void verify_identity() const;
    void verify_shard_identity(std::uint32_t shard) const;
    // Shared pre-read / post-read helpers used by both pread and io_uring backends
    // so identity checks, ggml payload validation, fadvise, and read stats stay identical.
    void check_pre_read_identity(std::uint64_t offset, std::size_t total_bytes,
                                 std::uint32_t shard = 0) const;
    void record_read_request(std::size_t count) const;
    void record_uring_submit(std::uint64_t submits, std::uint64_t reqs) const;
    void record_uring_cqe_retry() const;
    void record_uring_fixed_buf_req() const;
    void validate_and_advise_extent(std::size_t layer, std::size_t first_expert, std::size_t count,
                                    Role role, const void * destination, std::size_t total_bytes,
                                    bool verify_block_identity, bool apply_fadv_dontneed) const;
    std::size_t read(std::size_t layer, std::size_t expert, Role role,
                     void * destination, std::size_t capacity) const;
    // Reads count consecutive experts of one layer and role from one contiguous
    // file extent (within that role's shard) into one contiguous destination.
    // With verify_block_identity the pre/post file identity checks cover the
    // whole extent; otherwise the caller must perform an equivalent group-level
    // check around the read.
    std::size_t read_contiguous(std::size_t layer, std::size_t first_expert, std::size_t count,
                                Role role, void * destination, std::size_t capacity,
                                bool verify_block_identity = true,
                                bool use_direct = false) const;

private:
    struct ShardHandle {
        int fd = -1;
        int direct_fd = -1;
        FileIdentity identity{};
    };

    ExpertSource(std::vector<ShardHandle> shards, bool fadv_random_applied,
                 IoDirectMode requested_direct_mode,
                 const ::gguf_context * pre_parsed_shard0 = nullptr,
                 std::string model_path = {},
                 bool allow_aos_direct_probe = true,
                 bool probe_sidecar = true);
    ExpertSource(const ExpertSource & base,
                 std::vector<ShardHandle> dup_shards,
                 const std::string & sidecar_path,
                 bool allow_direct_probe);
    FileIdentity current_identity(std::uint32_t shard) const;
    void try_open_aos_sidecar(bool allow_direct_probe) noexcept;
    bool try_load_aos_sidecar_file(const std::string & cand_path,
                                   bool explicit_mode,
                                   bool allow_direct_probe,
                                   bool quiet_enoent,
                                   const char * origin_tag) noexcept;

    std::string model_path_;
    std::vector<ShardHandle> shards_;
    std::string architecture_;
    bool has_shared_expert_ = false;
    bool has_expert_bias_ = false;
    bool has_expert_scale_ = false;
    bool has_expert_input_scale_ = false;
    bool has_scaled_quant_experts_ = false;
    std::uint64_t expert_scale_bytes_ = 0;
    std::vector<std::array<bool, 3>> role_prec_a4_disabled_;
    std::vector<std::array<std::array<ExpertScaleInfo, 2>, 3>> layer_scales_;
    std::vector<std::array<std::array<std::vector<float>, 2>, 3>> layer_scale_values_;
    std::uint64_t page_size_ = 4096;
    bool fadv_random_applied_ = false;
    bool fadv_dontneed_enabled_ = false;
    IoDirectMode direct_io_mode_ = IoDirectMode::off;
    std::uint32_t kv_head_dim_k_ = 0;
    std::uint32_t kv_head_dim_v_ = 0;
    std::vector<std::uint32_t> layer_kv_heads_;
    mutable std::atomic<std::uint64_t> fadv_dontneed_calls_{0};
    mutable std::atomic<std::uint64_t> fadv_dontneed_bytes_{0};
    mutable std::atomic<std::uint64_t> fadv_dontneed_failed_{0};
    mutable std::atomic<std::uint64_t> fadv_dontneed_skipped_{0};
    mutable std::atomic<std::uint64_t> pread_calls_{0};
    mutable std::atomic<std::uint64_t> fstat_calls_{0};
    mutable std::atomic<std::uint64_t> merged_reads_{0};
    mutable std::atomic<std::uint64_t> merged_blocks_{0};
    mutable std::atomic<std::uint64_t> io_uring_submits_{0};
    mutable std::atomic<std::uint64_t> io_uring_reqs_{0};
    mutable std::atomic<std::uint64_t> io_uring_cqe_retries_{0};
    mutable std::atomic<std::uint64_t> io_uring_fixed_buf_reqs_{0};
    std::size_t experts_ = 0;
    std::size_t top_k_ = 0;
    std::size_t moe_layer_count_ = 0;
    std::uint32_t embedding_length_ = 0;
    std::uint32_t expert_ffn_length_ = 0;
    std::uint64_t tensor_count_ = 0;
    std::uint64_t expert_bytes_ = 0;
    std::uint64_t resident_tensor_bytes_ = 0;
    std::uint64_t gpu_resident_non_expert_bytes_ = 0;
    std::uint64_t host_lookup_table_bytes_ = 0;
    std::uint64_t nextn_mtp_tensor_bytes_ = 0;
    std::uint64_t shared_expert_bytes_ = 0;
    std::uint64_t router_bytes_ = 0;
    std::size_t mapped_weight_window_ = 0;
    std::vector<ExpertLayout> layer_layouts_;
    std::vector<std::uint32_t> layer_ffn_lengths_;
    std::vector<std::size_t> layer_top_ks_;
    std::vector<std::size_t> layer_experts_;
    std::vector<std::array<ExpertBlock, 3>> layers_;

    // Optional offline AoS sidecar state (read-only, fail-safe fallback to GGUF).
    std::string aos_cache_path_;
    std::string aos_cache_origin_;
    int aos_fd_ = -1;
    int aos_direct_fd_ = -1;
    FileIdentity aos_identity_{};
    std::uint32_t aos_align_bytes_ = kAosDefaultAlign;
    std::size_t aos_packed_experts_ = 0;
    std::vector<AosDirEntry> aos_dir_;
    mutable std::atomic<bool> aos_runtime_disabled_{false};
    mutable std::atomic<std::uint64_t> aos_reads_{0};
    mutable std::atomic<std::uint64_t> aos_direct_reads_{0};
    mutable std::atomic<std::uint64_t> aos_bytes_{0};
};

} // namespace ppr
