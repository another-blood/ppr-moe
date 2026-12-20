#include "ppr/runtime_config.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void check(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char * k, const char * v) : key(k) {
        if (const char * prev = std::getenv(k)) {
            had_old = true;
            old_val = prev;
        }
        if (v) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }
    ~ScopedEnv() {
        if (had_old) {
            setenv(key.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char * tag) {
        static std::atomic<std::uint64_t> seq{0};
        const std::uint64_t id = seq.fetch_add(1u, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               (std::string("ppr_test_rc_") + tag + "_" + std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void test_defaults_and_presets() {
    ScopedEnv e1("PPR_PRESET", nullptr);
    ScopedEnv e2("PPR_SPEC_AUTO", nullptr);
    ScopedEnv e3("PPR_SPEC_CONCURRENCY_GATE", nullptr);
    ScopedEnv e4("PPR_MIXED_PREFILL_CAP", nullptr);
    ScopedEnv e5("PPR_MIXED_BATCH_PREFILL_CAP", nullptr);
    ScopedEnv e6("PPR_SLOT_SCHED_EXPERT_AWARE", nullptr);
    ScopedEnv e7("PPR_HIP_PINNED_SYNC", nullptr);
    ScopedEnv e8("PPR_CUDA_PINNED_SYNC", nullptr);

    // Default-constructed ResolvedRuntimeConfig must agree with resolve_runtime_config().
    ppr::ResolvedRuntimeConfig def_ctor;
    const auto resolved_def = ppr::resolve_runtime_config(ppr::RuntimeOptions{}, false);
    check(def_ctor.slot_sched_expert_aware == "off", "default ctor slot_sched_expert_aware == off");
    check(resolved_def.slot_sched_expert_aware == "off", "resolved default slot_sched_expert_aware == off");
    check(resolved_def.spec_concurrency_gate == "auto", "default spec_concurrency_gate == auto");
    check(resolved_def.mixed_batch_prefill_cap == "auto", "default mixed_batch_prefill_cap == auto");

    // exact preset sets spec_concurrency_gate=off and mixed_batch_prefill_cap=off
    ppr::RuntimeOptions exact_opts;
    exact_opts.ppr_preset = ppr::PprPresetMode::exact;
    const auto resolved_exact = ppr::resolve_runtime_config(exact_opts, false);
    check(resolved_exact.spec_concurrency_gate == "off", "exact preset disables spec_concurrency_gate");
    check(resolved_exact.mixed_batch_prefill_cap == "off", "exact preset disables mixed_batch_prefill_cap");
    check(resolved_exact.kv_auto_exact, "exact preset sets kv_auto_exact");

    // balanced preset sets auto for spec_auto, spec_concurrency_gate, mixed_batch_prefill_cap
    ppr::RuntimeOptions bal_opts;
    bal_opts.ppr_preset = ppr::PprPresetMode::balanced;
    const auto resolved_bal = ppr::resolve_runtime_config(bal_opts, false);
    check(resolved_bal.spec_auto == "auto", "balanced sets spec_auto=auto");
    check(resolved_bal.spec_concurrency_gate == "auto", "balanced sets spec_concurrency_gate=auto");
    check(resolved_bal.mixed_batch_prefill_cap == "auto", "balanced sets mixed_batch_prefill_cap=auto");
}

void test_env_precedence_and_alias_conflicts() {
    ScopedEnv e_gate("PPR_SPEC_CONCURRENCY_GATE", "bogus_invalid");
    ScopedEnv e_cap("PPR_MIXED_PREFILL_CAP", "bogus_invalid");
    ScopedEnv e_hip("PPR_HIP_PINNED_SYNC", "bogus_invalid");

    // Higher-precedence CLI skips invalid lower-precedence env vars!
    ppr::RuntimeOptions cli;
    cli.spec_concurrency_gate = "off";
    cli.mixed_batch_prefill_cap = "256";
    cli.pinned_sync = true;
    const auto rt = ppr::resolve_runtime_config(cli, false);
    check(rt.spec_concurrency_gate == "off", "CLI overrides bogus PPR_SPEC_CONCURRENCY_GATE");
    check(rt.mixed_batch_prefill_cap == "256", "CLI overrides bogus PPR_MIXED_PREFILL_CAP");
    check(rt.pinned_sync, "CLI overrides bogus PPR_HIP_PINNED_SYNC");

    // Conflicting same-layer alias env vars must fail closed.
    {
        ScopedEnv e_g_clear("PPR_SPEC_CONCURRENCY_GATE", nullptr);
        ScopedEnv e_h_clear("PPR_HIP_PINNED_SYNC", nullptr);
        ScopedEnv e_p1("PPR_MIXED_PREFILL_CAP", "256");
        ScopedEnv e_p2("PPR_MIXED_BATCH_PREFILL_CAP", "512");
        bool threw = false;
        try {
            (void) ppr::resolve_runtime_config(ppr::RuntimeOptions{}, false);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "conflicting PPR_MIXED_PREFILL_CAP vs PPR_MIXED_BATCH_PREFILL_CAP throws");
    }
    {
        ScopedEnv e_g_clear("PPR_SPEC_CONCURRENCY_GATE", nullptr);
        ScopedEnv e_c_clear("PPR_MIXED_PREFILL_CAP", nullptr);
        ScopedEnv e_h("PPR_HIP_PINNED_SYNC", "1");
        ScopedEnv e_cu("PPR_CUDA_PINNED_SYNC", "0");
        bool threw = false;
        try {
            (void) ppr::resolve_runtime_config(ppr::RuntimeOptions{}, false);
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "conflicting PPR_HIP_PINNED_SYNC vs PPR_CUDA_PINNED_SYNC throws");
    }
}

void test_cli_preprocessor_and_profile_match() {
    ScopedEnv e1("PPR_PRESET", nullptr);
    ScopedEnv e2("PPR_SPEC_CONCURRENCY_GATE", nullptr);
    ScopedEnv e3("PPR_MIXED_PREFILL_CAP", nullptr);
    ScopedEnv e4("PPR_MIXED_BATCH_PREFILL_CAP", nullptr);
    ScopedEnv e5("PPR_HIP_PINNED_SYNC", nullptr);
    ScopedEnv e6("PPR_CUDA_PINNED_SYNC", nullptr);

    // 1. Upstream separate-value flags (--alias --config, --prompt --spec-auto) & `--` terminator
    std::vector<std::string> raw_args = {
        "llama-server",
        "--alias", "--config",
        "--prompt", "--spec-auto",
        "--spec-concurrency-gate", "on",
        "--mixed-batch-prefill-cap=384",
        "--",
        "--ppr-preset", "bogus_after_dashdash"
    };
    std::vector<char *> argv;
    for (auto & s : raw_args) argv.push_back(&s[0]);

    auto res = ppr::preprocess_ppr_cli_args(static_cast<int>(argv.size()), argv.data(), false);
    check(!res.help_requested, "help_requested == false");
    check(res.boot_config.spec_concurrency_gate == "on", "extracted spec_concurrency_gate=on");
    check(res.boot_config.mixed_batch_prefill_cap == "384", "extracted mixed_batch_prefill_cap=384");
    // filtered_argv must retain: llama-server, --alias, --config, --prompt, --spec-auto, --, --ppr-preset, bogus_after_dashdash, nullptr
    check(res.filtered_argv.size() == 9, "filtered_argv preserves upstream values and post-dashdash args");
    check(std::string(res.filtered_argv[2]) == "--config", "--alias value '--config' not hijacked");
    check(std::string(res.filtered_argv[4]) == "--spec-auto", "--prompt value '--spec-auto' not hijacked");
    check(std::string(res.filtered_argv[6]) == "--ppr-preset", "post-dashdash '--ppr-preset' preserved");

    const std::string boot_summary = ppr::format_ppr_boot_summary(res.boot_config);
    check(boot_summary.find("spec_concurrency_gate=on") != std::string::npos, "boot summary includes spec_concurrency_gate");
    check(boot_summary.find("mixed_prefill_cap=384") != std::string::npos, "boot summary includes mixed_prefill_cap");

    // 2. --help suppresses config loading (even with nonexistent --config path!)
    std::vector<std::string> help_args = {"llama-server", "--config", "/nonexistent_ppr_file.cfg", "--help"};
    std::vector<char *> hargv;
    for (auto & s : help_args) hargv.push_back(&s[0]);
    auto hres = ppr::preprocess_ppr_cli_args(static_cast<int>(hargv.size()), hargv.data(), false);
    check(hres.help_requested, "help_requested detected");
    check(ppr::ppr_cli_usage_text() != nullptr && std::strstr(ppr::ppr_cli_usage_text(), "--spec-concurrency-gate") != nullptr,
          "usage text lists PPR flags");

    // 3. profile-match-* fail-closed validation through server layers
    TempDir td("pm");
    const auto cfg_path = td.path / "strict.cfg";
    {
        std::ofstream ofs(cfg_path);
        ofs << "profile-match-arch = qwen3moe\n"
            << "profile-match-layers = 94\n"
            << "spec-concurrency-gate = on\n";
    }
    std::vector<std::string> pm_args = {"llama-server", "--config", cfg_path.string()};
    std::vector<char *> pargv;
    for (auto & s : pm_args) pargv.push_back(&s[0]);
    auto pm_res = ppr::preprocess_ppr_cli_args(static_cast<int>(pargv.size()), pargv.data(), true);
    check(pm_res.layers.profile_matches.size() == 1, "collected 1 profile_match spec");

    ppr::ProfileValidationContext ok_ctx;
    ok_ctx.arch = "qwen3moe";
    ok_ctx.layers = 94;
    ppr::validate_server_profile_matches(ok_ctx); // must not throw

    ppr::ProfileValidationContext bad_ctx;
    bad_ctx.arch = "qwen3moe";
    bad_ctx.layers = 48;
    bool threw_mismatch = false;
    try {
        ppr::validate_server_profile_matches(bad_ctx);
    } catch (const std::exception &) {
        threw_mismatch = true;
    }
    check(threw_mismatch, "mismatched profile-match-layers fails closed");
    ppr::clear_server_runtime_layers();
}

void test_all_shipped_example_configs() {
    const std::filesystem::path ex_dir = std::filesystem::path(PPR_SOURCE_DIR) / "docs" / "examples";
    if (!std::filesystem::exists(ex_dir)) {
        std::cout << "[test_runtime_config] standalone public repo (no example .cfg dir) OK\n";
        return;
    }
    int cfg_count = 0;
    for (const auto & entry : std::filesystem::recursive_directory_iterator(ex_dir)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".cfg") {
            continue;
        }
        ++cfg_count;
        ppr::LayeredRuntimeOptions opts;
        ppr::ProfileMatchSpec match_spec;
        const std::string fstr = entry.path().string();
        ppr::load_config_file(entry.path(), [&](std::string_view k, std::string_view v) {
            return opts.parse_option_from_file(k, v, fstr);
        }, &match_spec);
    }
    check(cfg_count >= 8, "parsed at least 8 shipped example .cfg files cleanly");
    std::cout << "[test_runtime_config] parsed " << cfg_count << " shipped .cfg files OK\n";
}

} // namespace

int main() {
    test_defaults_and_presets();
    test_env_precedence_and_alias_conflicts();
    test_cli_preprocessor_and_profile_match();
    test_all_shipped_example_configs();
    std::cout << "PASS: ppr_test_runtime_config\n";
    return 0;
}
