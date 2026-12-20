#include "ppr/device_backend.hpp"
#include "ppr/device_slot_pool.hpp"
#include "ppr/elastic_kv_tail.hpp"
#include "ppr/kv_budget_broker.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

void check(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_desktop_headroom_and_host_broker() {
    check(ppr::kDefaultVramSafetyHeadroomBytes == (1536ULL << 20), "Linux desktop headroom == 1536 MiB");
    check(ppr::kMacosUmaVramSafetyHeadroomBytes == (512ULL << 20), "macOS UMA headroom == 512 MiB");

    ppr::HostBudgetPlanInput hpin;
    hpin.initial_avail_host_bytes = 64ULL << 30;
    hpin.desktop_active = true;
    hpin.ppr_active = true;
    hpin.has_prompt_cache = true;
    hpin.kv_mode = ppr::KvOffloadMode::auto_select;
    hpin.expert_hs_enabled = true;
    hpin.expert_hs_overflow_bytes = 24ULL << 30;
    const auto hplan = ppr::plan_host_budgets(hpin);
    check(hplan.feasible, "64 GiB host budget plan feasible");
    check(hplan.expert_hs_budget_bytes >= (20ULL << 30), "allocates adequate Host HS");
}

void test_kv_auto_planner_alignment_and_warm() {
    // Non-32-aligned K/V geometry must skip Q4_0, Q3_K, q3_ppr, q2_ppr cleanly.
    ppr::KvAutoPlanInput in;
    in.env_class = ppr::EnvClass::type_c;
    in.live_free_pre_kv_bytes = 8ULL << 30;
    in.safety_headroom_bytes = 1536ULL << 20;
    in.host_avail_bytes = 64ULL << 30;
    in.paged_expert_bytes = 20ULL << 30;
    in.n_ctx = 65536;
    in.n_kv_layers = 32;
    in.full_kv_bytes = 6ULL << 30;
    in.f16_equiv_kv_bytes = 6ULL << 30;
    in.f16_equiv_k_bytes = 3ULL << 30;
    in.b2_eligible = true;
    in.b1_eligible = true;
    for (int i = 0; i < 32; ++i) {
        in.layer_kv_geoms.push_back({80u, 80u}); // not divisible by 32
    }
    const auto res = ppr::VramPlacementPlanner::plan_kv_auto(in);
    check(res.cold_dtype == ppr::KvB3ColdDtype::off, "non-32-aligned geometry never selects Q4_0/Q3_K/q3_ppr/q2_ppr");

    // Shared resolve_effective_warm_pages clamps W >= topk + sink + 4 under lag1
    const auto w = ppr::resolve_effective_warm_pages(
        /*requested_pages=*/4, /*requested_lag1=*/true, /*sparse_enabled=*/true,
        /*total_pages=*/256, /*topk_pages=*/8, /*sink_pages=*/2);
    check(w.lag1_enabled && w.effective_pages == 14 && w.min_lag1_pages == 14,
          "Lag-1 warm pages clamped to topk+sink+4 == 14");

    // Stage 3 warm dtype resolution priority: quant_ext > f16
    check(ppr::resolve_kv_b3_warm_dtype(ppr::KvB3WarmDtype::auto_select, true, true) == ppr::KvB3WarmDtype::quant_ext,
          "auto warm dtype picks quant_ext when supported");
    check(ppr::resolve_kv_b3_warm_dtype(ppr::KvB3WarmDtype::auto_select, false, true) == ppr::KvB3WarmDtype::f16,
          "auto warm dtype picks f16 when quant_ext unavailable");
}

void test_elastic_kv_tail_slices_and_hysteresis() {
    ppr::ElasticKvTailConfig cfg;
    cfg.mode = ppr::ElasticKvBorrowMode::on;
    cfg.floor_pct = 20;
    cfg.step_pct = 5;
    cfg.headroom_pct = 5;
    cfg.reclaim_hyst_pct = 15;
    cfg.reclaim_hold_ms = 1000;

    std::vector<ppr::ElasticKvTensorDesc> tensors;
    for (std::uint32_t l = 0; l < 16; ++l) {
        for (int is_v = 0; is_v < 2; ++is_v) {
            ppr::ElasticKvTensorDesc td;
            td.kv_layer_idx = l;
            td.is_v = (is_v != 0);
            td.device_index = 0;
            td.row_stride_bytes = 2048; // 1024 F16 elems
            td.n_ctx = 65536;
            td.buffer_alignment = 256;
            tensors.push_back(td);
        }
    }
    ppr::ElasticExpertSlotGeom g;
    g.class_id = 0;
    g.device_index = 0;
    g.total_slot_bytes = 1ULL << 20; // 1 MiB/expert

    ppr::ElasticKvTailManager mgr;
    check(mgr.init(cfg, tensors, g, /*v_trans=*/false, /*n_stream=*/1,
                   /*has_paged_experts=*/true, /*is_all_resident=*/false, /*base_l1_slots=*/256),
          "ElasticKvTailManager initializes cleanly");
    const auto st0 = mgr.stats();
    check(st0.active && st0.total_slices > 0 && st0.borrowed_slices_now == st0.total_slices,
          "all tail slices start borrowed");

    // Demand KV expansion past floor_row -> must yield slices and bump generation
    int sync_calls = 0;
    int inv_calls = 0;
    const std::uint32_t yielded = mgr.commit_yield_at_batch_entry(
        st0.floor_row + 4096,
        [&]() { ++sync_calls; },
        [&](std::uint32_t) { ++inv_calls; });
    check(yielded > 0 && sync_calls == 1 && inv_calls == static_cast<int>(yielded),
          "yielded slices when KV demand exceeds floor");
    const auto st1 = mgr.stats();
    check(st1.borrowed_slices_now < st0.borrowed_slices_now, "borrowed count decreased after yield");
}

} // namespace

int main() {
    test_desktop_headroom_and_host_broker();
    test_kv_auto_planner_alignment_and_warm();
    test_elastic_kv_tail_slices_and_hysteresis();
    std::cout << "PASS: ppr_test_kv_budget_and_elastic\n";
    return 0;
}
