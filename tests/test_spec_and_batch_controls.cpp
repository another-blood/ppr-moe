#include "ppr/slot_microbatch_sched.hpp"
#include "ppr/spec_adaptive_draft.hpp"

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

void test_spec_concurrency_gate() {
    using ppr::SpecConcurrencyGateInput;
    using ppr::SpecConcurrencyGateMode;
    using ppr::evaluate_spec_concurrency_gate;

    // S=1: full pass-through
    SpecConcurrencyGateInput in1;
    in1.mode = SpecConcurrencyGateMode::auto_select;
    in1.active_gen_slots = 1;
    in1.n_expert = 128;
    in1.has_ngram = true;
    in1.has_model_draft = true;
    in1.user_n_max = 8;
    in1.user_n_max_model = 3;
    auto r1 = evaluate_spec_concurrency_gate(in1);
    check(!r1.gated && !r1.skipped && r1.n_max == 8, "S=1 auto pass-through");

    // S=2: caps to <= 2 when user_n_max > 2
    SpecConcurrencyGateInput in2 = in1;
    in2.active_gen_slots = 2;
    in2.n_expert = 256;
    auto r2 = evaluate_spec_concurrency_gate(in2);
    check(r2.gated && !r2.skipped && r2.n_max == 2 && r2.n_max_ngram == 2 && r2.n_max_model == 2,
          "S=2 auto caps <= 2");

    // S=2 with user_n_max <= 2 and inherit (-1): must NOT false-positive gated=true
    SpecConcurrencyGateInput in2s = in2;
    in2s.user_n_max = 2;
    in2s.user_n_max_ngram = -1;
    in2s.user_n_max_model = -1;
    auto r2_small = evaluate_spec_concurrency_gate(in2s);
    check(!r2_small.gated && !r2_small.skipped && r2_small.n_max == 2,
          "S=2 user_n_max<=2 not false-positive gated");

    // S>=3: skip new drafts
    SpecConcurrencyGateInput in3 = in2;
    in3.active_gen_slots = 3;
    auto r3 = evaluate_spec_concurrency_gate(in3);
    check(r3.gated && r3.skipped && r3.n_max == 0, "S=3 auto skips");

    SpecConcurrencyGateInput in4 = in2;
    in4.active_gen_slots = 4;
    auto r4 = evaluate_spec_concurrency_gate(in4);
    check(r4.gated && r4.skipped && r4.n_max == 0, "S=4 auto skips");

    // Non-sparse model (n_expert < 32): auto bypasses, explicit on forces
    SpecConcurrencyGateInput indense = in4;
    indense.n_expert = 8;
    auto rdense_auto = evaluate_spec_concurrency_gate(indense);
    check(!rdense_auto.gated && !rdense_auto.skipped, "n_expert<32 auto bypasses");

    indense.mode = SpecConcurrencyGateMode::on;
    auto rdense_on = evaluate_spec_concurrency_gate(indense);
    check(rdense_on.gated && rdense_on.skipped, "explicit on forces gating");

    // Explicit off bypasses
    SpecConcurrencyGateInput inoff = in4;
    inoff.mode = SpecConcurrencyGateMode::off;
    auto roff = evaluate_spec_concurrency_gate(inoff);
    check(!roff.gated && !roff.skipped, "explicit off bypasses");
}

void test_mixed_batch_prefill_cap() {
    using ppr::compute_mixed_batch_prefill_limit;

    // Signature: (mode_str, n_batch, n_ubatch, current_batch_size, has_active_decode)
    check(compute_mixed_batch_prefill_limit("auto", 2048, 512, 0, false) == 2048, "pure prefill uses n_batch");
    check(compute_mixed_batch_prefill_limit("auto", 2048, 512, 3, true) == 512, "mixed batch auto caps to n_ubatch");
    check(compute_mixed_batch_prefill_limit("auto", 2048, 512, 600, true) == 1112, "current>=ubatch caps to current+ubatch");
    check(compute_mixed_batch_prefill_limit("auto", 2048, 512, 1800, true) == 2048, "clamped to n_batch");
    check(compute_mixed_batch_prefill_limit("off", 2048, 512, 3, true) == 2048, "off disables cap");
    check(compute_mixed_batch_prefill_limit("256", 2048, 512, 3, true) == 259, "explicit 256 cap adds to current_batch_size");
    check(compute_mixed_batch_prefill_limit("4096", 2048, 512, 3, true) == 2048, "explicit > n_batch clamped");
}

void test_adaptive_draft_sleep_and_eagle3() {
    ppr::SpecAdaptiveDraftConfig cfg;
    cfg.mode = ppr::SpecAdaptiveDraftMode::on;
    cfg.sleep_mode = ppr::SpecSleepMode::on;
    cfg.user_max_d = 8;
    ppr::SpecAdaptiveDraftController ctrl;
    ctrl.configure(cfg);
    ctrl.update_residency(0.35);

    for (int i = 0; i < 12; ++i) {
        ctrl.observe_verify_batch(4, 16, 32ULL << 20, 4, 0.25);
        ctrl.observe_slot_accept(0, 3, 0);
        ctrl.observe_slot_committed_tokens(0, 1);
    }
    const auto d0 = ctrl.decide_slot(0, 8);
    check(d0.action == ppr::SpecDraftAction::skip_draft ||
          (d0.action == ppr::SpecDraftAction::cap_d && d0.max_d <= 2),
          "low acceptance triggers throttling or D=0 sleep");
    ctrl.observe_slot_probe_empty(0);
    ctrl.reset_slot(0);

    // EAGLE-3 compatibility gate & metadata-driven VRAM estimator
    ppr::Eagle3TargetMeta tgt;
    tgt.arch = "qwen3moe";
    tgt.n_layer = 48;
    tgt.n_embd = 2048;
    tgt.n_vocab = 151936;
    tgt.arch_supports_layer_inp = true;
    tgt.arch_supports_final_nextn = true;

    ppr::Eagle3DraftMeta dft;
    dft.is_eagle3 = true;
    dft.block_count = 1;
    dft.n_embd = 2048;
    dft.n_vocab = 151936;
    dft.has_target_hidden_size = true;
    dft.target_hidden_size = 2048;
    dft.target_layers = {2, 24, 45};
    dft.fc_checked = true;
    dft.has_fc = true;
    dft.fc_dim0 = 6144;
    dft.fc_dim1 = 2048;
    dft.has_own_tok_embd = true;
    dft.own_tok_embd_dim0 = 2048;
    dft.own_tok_embd_rows = 151936;
    dft.has_own_output = true;
    dft.own_output_dim0 = 2048;
    dft.own_output_rows = 151936;
    dft.n_head = 16;
    dft.n_head_kv = 4;
    dft.head_dim_k = 128;
    dft.head_dim_v = 128;
    dft.n_rot = 128;

    const auto compat_ok = ppr::validate_eagle3_draft_compat(dft, tgt);
    check(compat_ok.compatible, "valid EAGLE-3 passes compat gate");

    auto bad_dft = dft;
    bad_dft.target_layers = {2, 24, 49}; // > n_layer (48 == final hidden state t_h_nextn)
    const auto compat_bad = ppr::validate_eagle3_draft_compat(bad_dft, tgt);
    check(!compat_bad.compatible, "out-of-range target_layer rejected fail-closed");

    ppr::ExternalDraftVramEstimateInput vin;
    vin.file_bytes = 600ULL << 20;
    vin.n_gpu_layers = 99;
    vin.draft_n_layer = 1;
    vin.draft_n_ctx = 32768;
    vin.draft_n_head_kv = 4;
    vin.draft_head_dim_k = 128;
    vin.draft_head_dim_v = 128;
    vin.is_eagle3 = true;
    vin.has_own_output = true;
    vin.eagle3_distinct_target_layers = 3;
    vin.draft_n_vocab = 151936;
    vin.target_n_embd = 2048;
    vin.target_n_ubatch = 512;
    const auto vest = ppr::estimate_external_draft_vram(vin);
    check(vest.total_same_device_bytes > (600ULL << 20), "EAGLE-3 VRAM estimate accounts for weights + KV + logits");
}

void test_slot_microbatch_scheduler() {
    ppr::SlotMicrobatchConfig cfg;
    cfg.mode = ppr::SlotMicrobatchMode::auto_select;
    cfg.max_decode_batch = 2;
    cfg.max_slot_wait = 2;
    ppr::SlotMicrobatchScheduler sched(cfg);

    check(!sched.is_enabled(/*is_paged_moe=*/false, 4), "auto disables on non-paged MoE");
    check(sched.is_enabled(/*is_paged_moe=*/true, 4), "auto enables on paged MoE -np 4");

    std::vector<ppr::SlotCandidate> cands = {
        {0, true, 0x1111, 128},
        {1, true, 0x2222, 128},
        {2, true, 0x1111, 128},
        {3, false, 0x3333, 512},
    };
    auto plan = sched.plan(cands, true, 4);
    check(plan.active && plan.run_decode && !plan.run_prefill, "decode-first phase separation");
    check(plan.decode_slot_ids.size() == 2, "respects max_decode_batch=2");
    sched.reconcile_admitted_slots(plan.decode_slot_ids);
}

} // namespace

int main() {
    test_spec_concurrency_gate();
    test_mixed_batch_prefill_cap();
    test_adaptive_draft_sleep_and_eagle3();
    test_slot_microbatch_scheduler();
    std::cout << "PASS: ppr_test_spec_and_batch_controls\n";
    return 0;
}
