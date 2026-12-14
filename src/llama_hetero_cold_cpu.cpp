// HeteroExperts Cold-CPU cooperative executor and custom-op branch.
#include "llama_hetero_internal.hpp"

namespace ppr {
using namespace hetero_detail;

// Default ColdExpertExecutor: zero-copy AVX-512/NEON quantized FFN directly over Host HS SlotPool.
class CpuColdExecutor final : public ColdExpertExecutor {
public:
    CpuColdExecutor(std::shared_ptr<const ExpertSource> source,
                    std::size_t max_pool_slots,
                    int threads,
                    std::size_t max_batch_tokens = 1)
        : source_(std::move(source)),
          threads_(std::max(1, threads)),
          max_batch_tokens_(std::clamp<std::size_t>(max_batch_tokens, 1, HeteroExperts::kMaxColdCpuBatchTokens)),
          graph_ctx_(nullptr, &ggml_free),
          threadpool_(nullptr, &ggml_threadpool_free) {
        constexpr std::size_t kGraphNodes = 32;
        constexpr std::size_t kTensorAlign = 64;
        const std::size_t ctx_bytes = ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(kGraphNodes, false);
        graph_ctx_.reset(ggml_init({ctx_bytes, nullptr, true}));
        if (!graph_ctx_) {
            throw Error(Failure::allocation, "CpuColdExecutor failed to create ggml_context");
        }

        auto tp_params = ggml_threadpool_params_default(threads_);
        tp_params.poll = 0; // Sleep cleanly between cold layers (zero spin against GPU driver / io_uring).
        threadpool_.reset(ggml_threadpool_new(&tp_params));
        if (!threadpool_) {
            throw Error(Failure::allocation, "CpuColdExecutor failed to create ggml_threadpool");
        }

        // Measure worst-case tensor & compute workspace sizes across all MoE layers for up to max_batch_tokens_.
        std::size_t max_tensor_bytes = 0;
        std::size_t max_work_bytes = 0;
        for (std::size_t l = 0; l < source_->layers(); ++l) {
            if (!source_->is_moe_layer(l)) {
                continue;
            }
            const auto layout = source_->layer_layout(l);
            const std::size_t top_k = source_->layer_top_k(l);
            ggml_reset(graph_ctx_.get());
            std::array<ggml_tensor *, 3> exps{nullptr, nullptr, nullptr};
            for (const auto role : roles) {
                if (!source_->has_role(l, role)) {
                    continue;
                }
                const auto blk = source_->block(l, 0, role);
                if (!cpu_supports_expert_type(blk.type)) {
                    throw Error(Failure::unsupported,
                                std::string("CpuColdExecutor does not support expert block type ") +
                                ggml_type_name(blk.type));
                }
                exps[static_cast<std::size_t>(role)] = ggml_new_tensor_3d(
                    graph_ctx_.get(), blk.type, blk.shape[0], blk.shape[1],
                    static_cast<std::int64_t>(max_pool_slots));
            }
            const auto scales = build_scale_tensors(graph_ctx_.get(), l, max_pool_slots, nullptr);
            ggml_tensor * in_ref = exps[0] ? exps[0] : exps[1];
            auto * x = ggml_new_tensor_3d(graph_ctx_.get(), GGML_TYPE_F32, in_ref->ne[0], 1,
                                          static_cast<std::int64_t>(max_batch_tokens_));
            auto * ids = ggml_new_tensor_2d(graph_ctx_.get(), GGML_TYPE_I32,
                                            static_cast<std::int64_t>(top_k),
                                            static_cast<std::int64_t>(max_batch_tokens_));
            std::size_t need_t = align_up_sz(ggml_nbytes(ids), kTensorAlign);
            auto make_mmid = [&](std::size_t r, ggml_tensor * cur_x) -> ggml_tensor * {
                auto * res = ggml_mul_mat_id_ext(graph_ctx_.get(), exps[r], cur_x, ids, scales[r][0], scales[r][1]);
                if (exps[r]->type == GGML_TYPE_NVFP4) {
                    ggml_prec_set_acc(res, GGML_PREC_BF16);
                }
                if (source_->role_prec_a4_disabled(l, static_cast<Role>(r))) {
                    ggml_prec_set_src(res, GGML_PREC_Q8, 1);
                }
                return res;
            };
            ggml_tensor * act = nullptr;
            if (layout == ExpertLayout::fused_gate_up_2role) {
                auto * gate_up = make_mmid(0, x);
                const std::int64_t n_ff = gate_up->ne[0] / 2;
                auto * gate = ggml_view_3d(graph_ctx_.get(), gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                           gate_up->nb[1], gate_up->nb[2], 0);
                auto * up = ggml_view_3d(graph_ctx_.get(), gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                         gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
                act = ggml_swiglu_split(graph_ctx_.get(), gate, up);
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(gate_up), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(act), kTensorAlign));
            } else if (layout == ExpertLayout::ungated_2role) {
                auto * up = make_mmid(1, x);
                auto * relu = ggml_relu(graph_ctx_.get(), up);
                act = ggml_sqr(graph_ctx_.get(), relu);
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(up), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(relu), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(act), kTensorAlign));
            } else {
                auto * gate = make_mmid(0, x);
                auto * up = make_mmid(1, x);
                act = ggml_swiglu_split(graph_ctx_.get(), gate, up);
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(gate), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(up), kTensorAlign));
                need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(act), kTensorAlign));
            }
            auto * out = make_mmid(2, act);
            need_t = capacity_add(need_t, align_up_sz(ggml_nbytes(out), kTensorAlign));
            max_tensor_bytes = std::max(max_tensor_bytes, need_t);

            auto * gf = ggml_new_graph_custom(graph_ctx_.get(), kGraphNodes, false);
            ggml_build_forward_expand(gf, out);
            const auto plan = ggml_graph_plan(gf, threads_, threadpool_.get());
            max_work_bytes = std::max(max_work_bytes, plan.work_size);
        }

        const std::size_t t_alloc = align_up_sz(capacity_add(max_tensor_bytes, 4096), 4096);
        const std::size_t w_alloc = align_up_sz(capacity_add(max_work_bytes, 65536), 4096);
        ledger_ = AllocationLedger::create(capacity_add(capacity_add(t_alloc, w_alloc), 65536));
        tensor_memory_ = ledger_->allocate(t_alloc);
        work_memory_ = ledger_->allocate(w_alloc);
    }

    ~CpuColdExecutor() override {
        // Join threadpool workers BEFORE freeing tensor_memory_ / work_memory_.
        threadpool_.reset();
    }

    int threads() const noexcept override { return threads_; }
    std::size_t max_batch_tokens() const noexcept override { return max_batch_tokens_; }

    void execute_subset(std::size_t layer,
                        const void * input_f32,
                        const SlotPool::DecodeLease & lease,
                        const std::int32_t * phys_slots,
                        const std::uint8_t * target_ranks,
                        std::size_t count,
                        void * output_f32,
                        std::size_t output_row_stride) override {
        if (count == 0) {
            return;
        }
        constexpr std::size_t kGraphNodes = 32;
        constexpr std::size_t kTensorAlign = 64;
        auto * ctx = graph_ctx_.get();
        ggml_reset(ctx);

        const auto layout = source_->layer_layout(layer);
        const auto & ptrs = lease.pool_role_ptrs();
        std::array<ggml_tensor *, 3> exps{nullptr, nullptr, nullptr};
        for (const auto role : roles) {
            if (!source_->has_role(layer, role)) {
                continue;
            }
            const auto blk = source_->block(layer, 0, role);
            auto * t = ggml_new_tensor_3d(ctx, blk.type, blk.shape[0], blk.shape[1],
                                          static_cast<std::int64_t>(lease.class_slots()));
            if (t->nb[1] != blk.row_bytes || t->nb[2] != blk.bytes) {
                throw Error(Failure::unsupported, "CpuColdExecutor tensor layout mismatch");
            }
            t->data = const_cast<void *>(ptrs[static_cast<std::size_t>(role)]);
            exps[static_cast<std::size_t>(role)] = t;
        }
        const auto scales = build_scale_tensors(ctx, layer, lease.class_slots(), &lease);

        ggml_tensor * in_ref = exps[0] ? exps[0] : exps[1];
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in_ref->ne[0], 1, 1);
        x->data = const_cast<void *>(input_f32);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, static_cast<std::int64_t>(count), 1);

        std::size_t off = 0;
        auto alloc_scratch = [&](ggml_tensor * t) {
            const std::size_t bytes = ggml_nbytes(t);
            if (off > tensor_memory_.size() || bytes > tensor_memory_.size() - off) {
                throw Error(Failure::insufficient_budget, "CpuColdExecutor tensor scratch exhausted");
            }
            t->data = static_cast<unsigned char *>(tensor_memory_.data()) + off;
            off += align_up_sz(bytes, kTensorAlign);
        };
        alloc_scratch(ids);

        auto make_mmid = [&](std::size_t r, ggml_tensor * cur_x) -> ggml_tensor * {
            auto * res = ggml_mul_mat_id_ext(ctx, exps[r], cur_x, ids, scales[r][0], scales[r][1]);
            if (exps[r]->type == GGML_TYPE_NVFP4) {
                ggml_prec_set_acc(res, GGML_PREC_BF16);
            }
            if (source_->role_prec_a4_disabled(layer, static_cast<Role>(r))) {
                ggml_prec_set_src(res, GGML_PREC_Q8, 1);
            }
            return res;
        };

        ggml_tensor * act = nullptr;
        if (layout == ExpertLayout::fused_gate_up_2role) {
            auto * gate_up = make_mmid(0, x);
            alloc_scratch(gate_up);
            const std::int64_t n_ff = gate_up->ne[0] / 2;
            auto * gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                       gate_up->nb[1], gate_up->nb[2], 0);
            auto * up = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                     gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            act = ggml_swiglu_split(ctx, gate, up);
            alloc_scratch(act);
        } else if (layout == ExpertLayout::ungated_2role) {
            auto * up = make_mmid(1, x);
            alloc_scratch(up);
            auto * relu = ggml_relu(ctx, up);
            alloc_scratch(relu);
            act = ggml_sqr(ctx, relu);
            alloc_scratch(act);
        } else {
            auto * gate = make_mmid(0, x);
            auto * up = make_mmid(1, x);
            act = ggml_swiglu_split(ctx, gate, up);
            alloc_scratch(gate);
            alloc_scratch(up);
            alloc_scratch(act);
        }
        auto * out = make_mmid(2, act);
        alloc_scratch(out);

        std::memcpy(ids->data, phys_slots, count * sizeof(std::int32_t));

        auto * gf = ggml_new_graph_custom(ctx, kGraphNodes, false);
        ggml_build_forward_expand(gf, out);

        auto plan = ggml_graph_plan(gf, threads_, threadpool_.get());
        if (plan.work_size > work_memory_.size()) {
            throw Error(Failure::insufficient_budget, "CpuColdExecutor work buffer exhausted");
        }
        plan.work_data = static_cast<std::uint8_t *>(work_memory_.data());
        if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
            throw Error(Failure::compute, "CpuColdExecutor ggml_graph_compute failed");
        }

        const std::size_t row_bytes = static_cast<std::size_t>(exps[2]->ne[1]) * sizeof(float);
        auto * dst = static_cast<unsigned char *>(output_f32);
        const auto * src = static_cast<const unsigned char *>(out->data);
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(dst + static_cast<std::size_t>(target_ranks[i]) * output_row_stride,
                        src + i * out->nb[1], row_bytes);
        }
    }

    void execute(std::size_t layer,
                 const void * input_f32,
                 const SlotPool::DecodeLease & lease,
                 const std::int32_t * phys_slot_for_rank,
                 std::size_t top_k,
                 void * output_f32,
                 std::size_t output_row_stride) override {
        const auto blk_down = source_->block(layer, 0, Role::down);
        const std::size_t row_bytes = static_cast<std::size_t>(blk_down.shape[1]) * sizeof(float);
        auto * dst = static_cast<unsigned char *>(output_f32);
        std::vector<std::int32_t> slots;
        std::vector<std::uint8_t> ranks;
        slots.reserve(top_k);
        ranks.reserve(top_k);
        for (std::size_t r = 0; r < top_k; ++r) {
            if (phys_slot_for_rank[r] >= 0) {
                slots.push_back(phys_slot_for_rank[r]);
                ranks.push_back(static_cast<std::uint8_t>(r));
            } else {
                std::memset(dst + r * output_row_stride, 0, row_bytes);
            }
        }
        execute_subset(layer, input_f32, lease, slots.data(), ranks.data(), slots.size(),
                       output_f32, output_row_stride);
    }

    void execute_batch_subset(std::size_t layer,
                              const void * input_f32,
                              std::size_t n_tokens,
                              std::size_t input_row_stride,
                              const SlotPool::DecodeLease & lease,
                              const std::int32_t * phys_slot_matrix,
                              std::size_t top_k,
                              void * output_f32,
                              std::size_t output_rank_stride,
                              std::size_t output_token_stride) override {
        if (n_tokens == 0 || top_k == 0 || !phys_slot_matrix) {
            return;
        }
        if (n_tokens > max_batch_tokens_) {
            throw Error(Failure::invalid_group,
                        "CpuColdExecutor::execute_batch_subset n_tokens exceeds max_batch_tokens");
        }
        const std::size_t total_entries = n_tokens * top_k;
        bool any_active = false;
        for (std::size_t i = 0; i < total_entries; ++i) {
            if (phys_slot_matrix[i] >= 0) {
                any_active = true;
                break;
            }
        }
        if (!any_active) {
            return;
        }

        constexpr std::size_t kGraphNodes = 32;
        constexpr std::size_t kTensorAlign = 64;
        auto * ctx = graph_ctx_.get();
        ggml_reset(ctx);

        const auto layout = source_->layer_layout(layer);
        const auto & ptrs = lease.pool_role_ptrs();
        std::array<ggml_tensor *, 3> exps{nullptr, nullptr, nullptr};
        for (const auto role : roles) {
            if (!source_->has_role(layer, role)) {
                continue;
            }
            const auto blk = source_->block(layer, 0, role);
            auto * t = ggml_new_tensor_3d(ctx, blk.type, blk.shape[0], blk.shape[1],
                                          static_cast<std::int64_t>(lease.class_slots()));
            if (t->nb[1] != blk.row_bytes || t->nb[2] != blk.bytes) {
                throw Error(Failure::unsupported, "CpuColdExecutor tensor layout mismatch");
            }
            t->data = const_cast<void *>(ptrs[static_cast<std::size_t>(role)]);
            exps[static_cast<std::size_t>(role)] = t;
        }
        const auto scales = build_scale_tensors(ctx, layer, lease.class_slots(), &lease);

        ggml_tensor * in_ref = exps[0] ? exps[0] : exps[1];
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in_ref->ne[0], 1,
                                      static_cast<std::int64_t>(n_tokens));
        x->nb[2] = input_row_stride;
        x->nb[3] = x->nb[2] * static_cast<std::size_t>(n_tokens);
        x->data = const_cast<void *>(input_f32);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,
                                        static_cast<std::int64_t>(top_k),
                                        static_cast<std::int64_t>(n_tokens));

        std::size_t off = 0;
        auto alloc_scratch = [&](ggml_tensor * t) {
            const std::size_t bytes = ggml_nbytes(t);
            if (off > tensor_memory_.size() || bytes > tensor_memory_.size() - off) {
                throw Error(Failure::insufficient_budget, "CpuColdExecutor batch tensor scratch exhausted");
            }
            t->data = static_cast<unsigned char *>(tensor_memory_.data()) + off;
            off += align_up_sz(bytes, kTensorAlign);
        };
        alloc_scratch(ids);

        auto make_mmid = [&](std::size_t r, ggml_tensor * cur_x) -> ggml_tensor * {
            auto * res = ggml_mul_mat_id_ext(ctx, exps[r], cur_x, ids, scales[r][0], scales[r][1]);
            if (exps[r]->type == GGML_TYPE_NVFP4) {
                ggml_prec_set_acc(res, GGML_PREC_BF16);
            }
            if (source_->role_prec_a4_disabled(layer, static_cast<Role>(r))) {
                ggml_prec_set_src(res, GGML_PREC_Q8, 1);
            }
            return res;
        };

        ggml_tensor * act = nullptr;
        if (layout == ExpertLayout::fused_gate_up_2role) {
            auto * gate_up = make_mmid(0, x);
            alloc_scratch(gate_up);
            const std::int64_t n_ff = gate_up->ne[0] / 2;
            auto * gate = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                       gate_up->nb[1], gate_up->nb[2], 0);
            auto * up = ggml_view_3d(ctx, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2],
                                     gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            act = ggml_swiglu_split(ctx, gate, up);
            alloc_scratch(act);
        } else if (layout == ExpertLayout::ungated_2role) {
            auto * up = make_mmid(1, x);
            alloc_scratch(up);
            auto * relu = ggml_relu(ctx, up);
            alloc_scratch(relu);
            act = ggml_sqr(ctx, relu);
            alloc_scratch(act);
        } else {
            auto * gate = make_mmid(0, x);
            auto * up = make_mmid(1, x);
            act = ggml_swiglu_split(ctx, gate, up);
            alloc_scratch(gate);
            alloc_scratch(up);
            alloc_scratch(act);
        }
        auto * out = make_mmid(2, act);
        alloc_scratch(out);

        std::memcpy(ids->data, phys_slot_matrix, total_entries * sizeof(std::int32_t));

        auto * gf = ggml_new_graph_custom(ctx, kGraphNodes, false);
        ggml_build_forward_expand(gf, out);

        auto plan = ggml_graph_plan(gf, threads_, threadpool_.get());
        if (plan.work_size > work_memory_.size()) {
            throw Error(Failure::insufficient_budget, "CpuColdExecutor batch work buffer exhausted");
        }
        plan.work_data = static_cast<std::uint8_t *>(work_memory_.data());
        if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
            throw Error(Failure::compute, "CpuColdExecutor batch ggml_graph_compute failed");
        }

        const std::size_t row_bytes = static_cast<std::size_t>(exps[2]->ne[1]) * sizeof(float);
        auto * dst = static_cast<unsigned char *>(output_f32);
        const auto * src = static_cast<const unsigned char *>(out->data);
        for (std::size_t t = 0; t < n_tokens; ++t) {
            for (std::size_t r = 0; r < top_k; ++r) {
                if (phys_slot_matrix[t * top_k + r] >= 0) {
                    std::memcpy(dst + t * output_token_stride + r * output_rank_stride,
                                src + t * out->nb[2] + r * out->nb[1],
                                row_bytes);
                }
            }
        }
    }

private:
    std::array<std::array<ggml_tensor *, 2>, 3> build_scale_tensors(
        ggml_context * ctx,
        std::size_t layer,
        std::size_t slots,
        const SlotPool::DecodeLease * lease) {
        std::array<std::array<ggml_tensor *, 2>, 3> out{};
        if (!source_->has_expert_scale() && !source_->has_expert_input_scale()) {
            return out;
        }
        for (const auto role : roles) {
            if (!source_->has_role(layer, role)) {
                continue;
            }
            const auto r = static_cast<std::size_t>(role);
            for (const auto kind : {ScaleKind::weight, ScaleKind::input}) {
                const auto k = static_cast<std::size_t>(kind);
                const auto sinfo = source_->scale_info(layer, role, kind);
                if (!sinfo.present) {
                    continue;
                }
                ggml_tensor * st = nullptr;
                if (sinfo.is_scalar()) {
                    st = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                    if (lease) {
                        st->data = const_cast<float *>(source_->scale_data(layer, role, kind));
                    }
                } else {
                    const std::size_t rows = sinfo.rows_per_expert;
                    st = (rows == 1)
                        ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(slots))
                        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                             static_cast<std::int64_t>(rows),
                                             static_cast<std::int64_t>(slots));
                    if (lease) {
                        auto & buf = slot_scale_scratch_[r][k];
                        const std::size_t need = slots * rows;
                        if (buf.size() < need) {
                            buf.resize(need, 0.0f);
                        }
                        for (std::size_t i = 0; i < lease->count(); ++i) {
                            const std::size_t ps = lease->physical_slot(i);
                            const std::size_t eid = static_cast<std::size_t>(lease->expert_id(i));
                            const float * sp = source_->expert_scale_ptr(layer, eid, role, kind);
                            std::memcpy(buf.data() + ps * rows, sp, rows * sizeof(float));
                        }
                        st->data = buf.data();
                    }
                }
                out[r][k] = st;
            }
        }
        return out;
    }

    std::shared_ptr<const ExpertSource> source_;
    int threads_ = 1;
    std::size_t max_batch_tokens_ = 1;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> graph_ctx_;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> threadpool_;
    std::shared_ptr<AllocationLedger> ledger_;
    AllocationLedger::Allocation tensor_memory_;
    AllocationLedger::Allocation work_memory_;
    std::array<std::array<std::vector<float>, 2>, 3> slot_scale_scratch_;
};

std::unique_ptr<ColdExpertExecutor> create_cpu_cold_executor(
    std::shared_ptr<const ExpertSource> source,
    std::size_t max_pool_slots,
    int threads,
    std::size_t max_batch_tokens) {
    return std::make_unique<CpuColdExecutor>(
        std::move(source), max_pool_slots, threads, max_batch_tokens);
}

ggml_tensor * HeteroExperts::build_cold_branch(ggml_context * ctx,
                                               ggml_tensor * cur_2d,
                                               ggml_tensor * slots_2d,
                                               std::size_t layer) {
    const std::size_t phys = resolve_phys_layer(layer);
    if (!ggml_is_contiguous(cur_2d)) {
        cur_2d = ggml_cont(ctx, cur_2d);
    }
    // Depend ONLY on cur_2d (computed in the previous split before GET_ROWS + hot MUL_MAT_ID),
    // NOT on slots_2d (written by the current GPU split). llama-graph.cpp expands `experts`
    // before calling build_cold_branch(), so ggml_backend_sched strictly orders the GPU hot
    // split (and on_copy_slot_map) before this CPU split while prefetching cur_2d via
    // ggml_backend_sched_prefetch_inputs() — enabling true 3-way concurrency:
    //   GPU hot MUL_MAT_ID / H2D  ||  CPU Phase-1 Cold-CPU  ||  io_uring Phase-2 NVMe
    // and eliminating redundant slots_2d D2H + GPU stream syncs (0 ggml/ diff).
    return ggml_ext::SchedBridge::build_cold_custom_op(
        ctx, cur_2d, slots_2d, phys, &HeteroExperts::cold_cpu_callback, this);
}

ggml_tensor * HeteroExperts::merge_cold_branch(ggml_context * ctx,
                                               ggml_backend_sched_t sched,
                                               ggml_backend_t backend_cpu,
                                               ggml_tensor * cur_2d,
                                               ggml_tensor * slots_2d,
                                               ggml_tensor * experts,
                                               std::size_t layer,
                                               ggml_tensor ** out_cold_tensor) {
    sched_ = sched;
    const std::size_t phys = resolve_phys_layer(layer);
    if (!ggml_is_contiguous(cur_2d)) {
        cur_2d = ggml_cont(ctx, cur_2d);
    }
    ggml_backend_t owner_gpu = gpu_backend_for_layer(layer);
    const auto nodes = ggml_ext::SchedBridge::build_and_merge_cold_branch(
        ctx, sched, backend_cpu, cur_2d, slots_2d, experts, phys,
        &HeteroExperts::cold_cpu_callback, this, owner_gpu);
    if (out_cold_tensor) {
        *out_cold_tensor = nodes.cold_out;
    }
    if constexpr (ggml_ext::SchedBridge::has_conditional_skip_node()) {
        register_cold_branch(layer, nodes.cold_out, nodes.merged);
    }
    return nodes.merged;
}

void HeteroExperts::cold_cpu_callback(ggml_tensor * output, int thread, int /*threads*/,
                                      void * userdata) noexcept {
    if (thread != 0 || !userdata || !output) {
        return;
    }
    auto & self = *static_cast<HeteroExperts *>(userdata);
    const auto layer = static_cast<std::size_t>(
        output->op_params[GGML_MAX_OP_PARAMS / sizeof(std::int32_t) - 1]);
    self.evaluate_cold_cpu(output, layer);
}

void HeteroExperts::evaluate_cold_cpu(ggml_tensor * output, std::size_t layer) noexcept {
    auto clear_cold_state = [&]() noexcept {
        cold_lease_.reset();
        cold_pending_layer_ = kMissing;
        cold_pending_count_ = 0;
        cold_pending_n_tokens_ = 0;
        cold_pending_top_k_ = 0;
        cold_p1_slots_.clear();
        cold_p1_ranks_.clear();
        cold_p2_slots_.clear();
        cold_p2_ranks_.clear();
        cold_p1_matrix_.clear();
        cold_p2_matrix_.clear();
        cold_p1_active_count_ = 0;
        cold_p2_active_count_ = 0;
    };
    try {
        if (!cold_executor_ || !cold_lease_.has_value() || cold_pending_layer_ != layer ||
            cold_pending_count_ == 0 || !output->src[0] || !output->src[0]->data) {
            wait_cold_nvme_wave(/*rethrow=*/true);
            std::memset(output->data, 0, ggml_nbytes(output));
            clear_cold_state();
            return;
        }

        // Two-phase Cold-CPU / NVMe overlap (0 ggml/ diff, strictly disjoint SlotPool physical slots):
        //   Phase 1: compute already-ready Host HS cold experts IMMEDIATELY while background NVMe
        //            reads for Phase 2 experts are still in flight!
        //   Phase 2: wait for NVMe wave completion, then compute only the newly loaded experts.
        // Single-token decode keeps the compact 1-token fast path untouched; small-batch decode
        // (2 <= n_tokens <= max_cold_batch_tokens_) uses ggml_mul_mat_id native batch grouping.
        std::memset(output->data, 0, ggml_nbytes(output));

        const bool is_multi_tok = (cold_pending_n_tokens_ > 1);
        std::uint64_t total_exec_ns = 0;
        std::uint64_t total_stage_ns = 0;
        const bool has_p1 = is_multi_tok ? (cold_p1_active_count_ > 0) : !cold_p1_slots_.empty();
        if (has_p1) {
            const auto t0 = Clock::now();
            const std::uint64_t t0_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
            RoctxScope roctx_cold1(roctx_range_push_fn_, roctx_range_pop_fn_,
                                   roctx_enabled_ ? "ppr:cold_cpu_exec_p1_hs" : nullptr);
            if (!is_multi_tok) {
                cold_executor_->execute_subset(
                    layer, output->src[0]->data, *cold_lease_,
                    cold_p1_slots_.data(), cold_p1_ranks_.data(), cold_p1_slots_.size(),
                    output->data, output->nb[1]);
            } else {
                cold_executor_->execute_batch_subset(
                    layer, output->src[0]->data, cold_pending_n_tokens_, output->src[0]->nb[1],
                    *cold_lease_, cold_p1_matrix_.data(), cold_pending_top_k_,
                    output->data, output->nb[1], output->nb[2]);
            }
            const std::uint64_t dt_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
            total_exec_ns += dt_ns;
            if (stage_trace_enabled_) {
                const std::uint64_t t1_ns = steady_now_ns();
                total_stage_ns += (t1_ns >= t0_ns ? (t1_ns - t0_ns) : dt_ns);
                record_trace_event("cold_cpu_exec_p1", t0_ns, t1_ns, layer,
                                   is_multi_tok ? cold_p1_active_count_ : cold_p1_slots_.size(), true);
            }
        }

        wait_cold_nvme_wave(/*rethrow=*/true);

        const bool has_p2 = is_multi_tok ? (cold_p2_active_count_ > 0) : !cold_p2_slots_.empty();
        if (has_p2) {
            const auto t0 = Clock::now();
            const std::uint64_t t0_ns = stage_trace_enabled_ ? steady_now_ns() : 0;
            RoctxScope roctx_cold2(roctx_range_push_fn_, roctx_range_pop_fn_,
                                   roctx_enabled_ ? "ppr:cold_cpu_exec_p2_nvme" : nullptr);
            if (!is_multi_tok) {
                cold_executor_->execute_subset(
                    layer, output->src[0]->data, *cold_lease_,
                    cold_p2_slots_.data(), cold_p2_ranks_.data(), cold_p2_slots_.size(),
                    output->data, output->nb[1]);
            } else {
                cold_executor_->execute_batch_subset(
                    layer, output->src[0]->data, cold_pending_n_tokens_, output->src[0]->nb[1],
                    *cold_lease_, cold_p2_matrix_.data(), cold_pending_top_k_,
                    output->data, output->nb[1], output->nb[2]);
            }
            const std::uint64_t dt_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
            total_exec_ns += dt_ns;
            if (stage_trace_enabled_) {
                const std::uint64_t t1_ns = steady_now_ns();
                total_stage_ns += (t1_ns >= t0_ns ? (t1_ns - t0_ns) : dt_ns);
                record_trace_event("cold_cpu_exec_p2", t0_ns, t1_ns, layer,
                                   is_multi_tok ? cold_p2_active_count_ : cold_p2_slots_.size(), true);
            }
        }

        cold_lease_->commit();
        stats_.cold_cpu_experts += cold_pending_count_;
        stats_.cold_cpu_ns += total_exec_ns;
        if (layer < layer_owner_.size()) {
            const auto & owner_dev = devices_[layer_owner_[layer]];
            if (layer < owner_dev.pool_plan.layers.size()) {
                const std::size_t cid = owner_dev.pool_plan.layers[layer].class_id;
                if (cid < owner_dev.classes.size()) {
                    cold_cpu_bytes_total_ += cold_pending_count_ * owner_dev.classes[cid].stride;
                }
            }
        }
        if (layer < layer_decode_stats_.size()) {
            layer_decode_stats_[layer].cold_cpu_experts += cold_pending_count_;
        }
        if (stage_trace_enabled_) {
            stats_.stage_decode.cold_cpu_exec_ns += total_stage_ns;
        }
        if (layer < layer_owner_.size()) {
            auto & dst_dev = devices_[layer_owner_[layer]].dev_stats;
            dst_dev.cold_cpu_experts += cold_pending_count_;
            dst_dev.cold_cpu_ns += total_exec_ns;
        }
        clear_cold_state();
    } catch (const Error & err) {
        wait_cold_nvme_wave(/*rethrow=*/false);
        clear_cold_state();
        has_failure_ = true;
        last_failure_ = err.failure;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR in cold CPU compute at layer %zu: %s\n",
                     layer, last_error_.c_str());
        std::memset(output->data, 0, ggml_nbytes(output));
    } catch (const std::exception & err) {
        ggml_ext::SchedBridge::signal_copy_abort(sched_);
        wait_cold_nvme_wave(/*rethrow=*/false);
        clear_cold_state();
        has_failure_ = true;
        last_failure_ = Failure::compute;
        last_error_ = err.what();
        ++stats_.groups_failed;
        std::fprintf(stderr, "[ppr-hetero] ERROR in cold CPU compute at layer %zu: %s\n",
                     layer, last_error_.c_str());
        std::memset(output->data, 0, ggml_nbytes(output));
    } catch (...) {
        wait_cold_nvme_wave(/*rethrow=*/false);
        clear_cold_state();
        has_failure_ = true;
        last_failure_ = Failure::compute;
        last_error_ = "unknown exception in cold CPU compute";
        ++stats_.groups_failed;
        std::memset(output->data, 0, ggml_nbytes(output));
    }
}


} // namespace ppr
