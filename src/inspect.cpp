#include "cli.hpp"
#include "ppr/execution_facts.hpp"
#include "ppr/pass_joint_solver.hpp"
#include "ppr/slot_pool.hpp"
#include "ppr/startup_capacity.hpp"

#include <iostream>
#include <set>
#include <vector>

namespace {

ppr::Role parse_role(std::string_view name) {
    if (name == "gate_up") {
        return ppr::Role::gate;
    }
    for (const auto role : ppr::roles) {
        if (name == ppr::role_name(role)) {
            return role;
        }
    }
    throw std::invalid_argument("expected gate, gate_up, up or down");
}

void describe(const ppr::ExpertBlock & block) {
    std::cout << "{\"type\":\"" << ggml_type_name(block.type) << "\",\"shape\":["
              << block.shape[0] << ',' << block.shape[1] << "],\"shard\":" << block.shard
              << ",\"offset\":" << block.offset
              << ",\"row_bytes\":" << block.row_bytes << ",\"bytes\":" << block.bytes << '}';
}

void describe_capacity(int argc, char ** argv) {
    const auto profile = ppr::parse_memory_profile(argv[2]);
    const auto domain = ppr::parse_memory_domain(argv[3]);
    const auto limit = ppr::parse_integer<std::size_t>(argv[4]);
    std::size_t weights = 0, kv = 0, bank = 0, runtime = 0, planned_extra = 0;
    std::size_t calibrated = 0, reserve = 0, granularity = 4096;
    std::size_t cs_stride = 0, hs_stride = 0, cs_limit = SIZE_MAX;
    std::set<std::string_view> seen;
    for (int i = 5; i < argc; i += 2) {
        const std::string_view key = argv[i];
        if (i + 1 == argc || !seen.insert(key).second) {
            throw std::invalid_argument("missing or duplicate capacity option: " + std::string(key));
        }
        const auto value = ppr::parse_integer<std::size_t>(argv[i + 1]);
        if (key == "--weights-bytes") {
            weights = value;
        } else if (key == "--kv-bytes") {
            kv = value;
        } else if (key == "--bank-bytes") {
            bank = value;
        } else if (key == "--runtime-bytes") {
            runtime = value;
        } else if (key == "--planned-extra-bytes") {
            planned_extra = value;
        } else if (key == "--calibrated-bytes") {
            calibrated = value;
        } else if (key == "--reserve-bytes") {
            reserve = value;
        } else if (key == "--granularity-bytes") {
            granularity = value;
        } else if (key == "--cs-slot-bytes") {
            cs_stride = value;
        } else if (key == "--hs-slot-bytes") {
            hs_stride = value;
        } else if (key == "--cs-max-slots") {
            cs_limit = value;
        } else {
            throw std::invalid_argument("unknown capacity option: " + std::string(key));
        }
    }
    const auto estimate = ppr::capacity_add(ppr::capacity_add(weights, kv), ppr::capacity_add(bank, runtime));
    const auto quote = ppr::quote_domain(estimate, calibrated, ppr::capacity_add(estimate, planned_extra),
                                         reserve, granularity, limit);
    const auto budget = ppr::divide_domain_budget(profile, domain, quote.discretionary());
    std::cout << "{\"profile\":\"" << ppr::memory_profile_name(profile) << "\",\"domain\":\""
              << ppr::memory_domain_name(domain) << "\",\"quote\":" << quote.json()
              << ",\"weights_bytes\":" << weights << ",\"kv_bytes\":" << kv
              << ",\"bank_bytes\":" << bank << ",\"runtime_bytes\":" << runtime
              << ",\"budgets\":{\"cs_bytes\":" << budget.cs << ",\"hs_bytes\":" << budget.hs
              << ",\"host_residency_bytes\":" << budget.host_residency
              << ",\"upload_ahead_bytes\":" << budget.upload_ahead
              << ",\"unassigned_bytes\":" << budget.unassigned
              << ",\"prefetch_slot_limit\":" << budget.prefetch_slot_limit << '}'
              << ",\"cs_slots\":" << ppr::budget_slots(budget.cs, cs_stride, cs_limit)
              << ",\"hs_slots\":" << (quote.prediction_fits() ?
                                         ppr::budget_slots(budget.hs, hs_stride, budget.prefetch_slot_limit) : 0)
              << '}';
}

} // namespace

int main(int argc, char ** argv) {
    try {
        const std::string_view action = argc > 1 ? argv[1] : "";
        if (action == "capacity" && argc >= 5) {
            describe_capacity(argc, argv);
            std::cout << '\n';
            return std::cout ? 0 : 1;
        }
        if (action == "classes" && argc >= 3) {
            const auto source = ppr::ExpertSource::open(argv[2]);
            std::size_t cs_budget = 0;
            std::vector<double> weights;
            for (int i = 3; i < argc; i += 2) {
                const std::string_view key = argv[i];
                if (i + 1 == argc) {
                    throw std::invalid_argument("missing value for option: " + std::string(key));
                }
                if (key == "--cs-budget") {
                    cs_budget = ppr::parse_integer<std::size_t>(argv[i + 1]);
                } else if (key == "--class-weights") {
                    weights = ppr::parse_slot_class_weights(argv[i + 1]);
                } else {
                    throw std::invalid_argument("unknown classes option: " + std::string(key));
                }
            }
            if (cs_budget == 0) {
                // Default inspect budget = full expert payload to show all BankClasses cleanly.
                cs_budget = source->expert_bytes();
            }
            ppr::SlotPoolConfig cfg;
            cfg.residency.policy = ppr::CsPolicy::shared;
            cfg.residency.budget = cs_budget;
            cfg.class_weights = std::move(weights);
            const auto plan = ppr::plan_slot_pool(*source, cfg);
            std::cout << ppr::slot_pool_plan_json(plan) << '\n';
            return std::cout ? 0 : 1;
        }
        if (!((action == "model" && argc == 3) || (action == "block" && argc == 6))) {
            std::cerr << "Usage: ppr-inspect model MODEL | block MODEL LAYER EXPERT gate|up|down\n"
                         "       ppr-inspect classes MODEL [--cs-budget BYTES] [--class-weights w0,w1,...]\n"
                         "       ppr-inspect capacity PROFILE DOMAIN LIMIT_BYTES [--weights-bytes N] [--kv-bytes N]"
                         " [--bank-bytes N] [--runtime-bytes N] [--calibrated-bytes N] [--reserve-bytes N]"
                         " [--planned-extra-bytes N] [--granularity-bytes N]"
                         " [--cs-slot-bytes N] [--hs-slot-bytes N] [--cs-max-slots N]\n";
            return 2;
        }
        const auto source = ppr::ExpertSource::open(argv[2]);
        if (action == "block") {
            describe(source->block(ppr::parse_integer<std::size_t>(argv[3]),
                                   ppr::parse_integer<std::size_t>(argv[4]), parse_role(argv[5])));
        } else {
            std::cout << "{\"architecture\":\"" << source->architecture() << "\",\"shards\":"
                      << source->shard_count() << ",\"source\":";
            ppr::write_identity(std::cout, source->identity());
            std::cout << ",\"layers\":" << source->layers() << ",\"experts\":" << source->experts()
                      << ",\"top_k\":" << source->top_k()
                      << ",\"embedding_length\":" << source->embedding_length()
                      << ",\"expert_ffn_length\":" << source->expert_ffn_length()
                      << ",\"tensor_count\":" << source->tensor_count()
                      << ",\"expert_payload_bytes\":" << source->expert_bytes()
                      << ",\"other_tensor_payload_bytes\":" << source->resident_tensor_bytes()
                      << ",\"shared_expert_payload_bytes\":" << source->shared_expert_bytes()
                      << ",\"router_payload_bytes\":" << source->router_bytes()
                      << ",\"mapped_weight_window_bytes\":" << source->mapped_weight_window()
                      << ",\"layer_layouts\":[";
            for (std::size_t layer = 0; layer < source->layers(); ++layer) {
                std::cout << (layer ? ",{" : "{") << "\"layer\":" << layer
                          << ",\"layout\":\"" << ppr::expert_layout_name(source->layer_layout(layer)) << "\"";
                for (const auto role : ppr::roles) {
                    if (!source->has_role(layer, role)) {
                        continue;
                    }
                    std::cout << ",\"" << source->role_display_name(layer, role) << "\":";
                    describe(source->block(layer, 0, role));
                }
                std::cout << '}';
            }
            ppr::SharedPreLoadProbeInput probe_in{};
            probe_in.model_path = argv[2];
            probe_in.entrypoint = ppr::EntrypointKind::ProbeTool;
            probe_in.n_gpu_layers = 0;
            ppr::ExecutionFacts shared_facts{};
            std::vector<std::string> probe_shards;
            std::string probe_err;
            const bool shared_ok = ppr::build_shared_preload_execution_facts(
                probe_in, shared_facts, probe_shards, probe_err);
            ppr::ModelTraits model_traits{};
            std::string arch_tag;
            ppr::sample_model_traits_from_expert_source(*source, model_traits, &arch_tag);
            const auto & host_facts = shared_ok
                ? shared_facts.host
                : [&]() {
                      ppr::HostEnvProbeOptions ho{};
                      ho.model_path = argv[2];
                      return ppr::sample_host_env_facts(ho);
                  }();
            const auto & ext_caps = shared_ok
                ? shared_facts.topology.ext_caps
                : ppr::sample_compile_time_ext_caps();
            std::cout << "],\"execution_facts\":{\"arch_tag\":";
            ppr::json_string(std::cout, arch_tag);
            std::cout << ",\"is_moe\":" << (model_traits.is_moe ? "true" : "false")
                      << ",\"sparsity_class\":";
            ppr::json_string(std::cout, ppr::sparsity_class_name(model_traits.sparsity_class));
            std::cout << ",\"expert_layout\":";
            ppr::json_string(std::cout, ppr::expert_layout_name(model_traits.expert_layout));
            std::cout << ",\"has_mixed_expert_layouts\":" << (model_traits.has_mixed_expert_layouts ? "true" : "false")
                      << ",\"has_scaled_quant_experts\":" << (model_traits.has_scaled_quant_experts ? "true" : "false")
                      << ",\"has_bf16_down_weight\":" << (model_traits.has_bf16_down_weight ? "true" : "false")
                      << ",\"expert_quant_mask\":" << model_traits.expert_quant_mask
                      << ",\"estimated_kv_bytes\":" << (shared_ok ? shared_facts.estimated_kv_bytes : 0ULL)
                      << ",\"compute_workspace_bytes\":" << (shared_ok ? shared_facts.compute_workspace_bytes : 0ULL)
                      << ",\"host_ram_total_bytes\":" << host_facts.host_ram_total_bytes
                      << ",\"host_ram_avail_bytes\":" << host_facts.host_ram_avail_bytes
                      << ",\"desktop_compositor\":" << (host_facts.has_desktop_compositor ? "true" : "false")
                      << ",\"ggml_ext_any_enabled\":" << (ext_caps.any_enabled() ? "true" : "false")
                      << ",\"common_sched_abi\":" << static_cast<unsigned>(ext_caps.common_sched_abi)
                      << "}}";
        }
        std::cout << '\n';
        return std::cout ? 0 : 1;
    } catch (const ppr::Error & error) {
        ppr::write_error(std::cerr, error);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
