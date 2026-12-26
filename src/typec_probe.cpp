#include "cli.hpp"
#include "ppr/cuda_device_backend.hpp"
#include "ppr/device_backend.hpp"
#include "ppr/device_slot_pool.hpp"
#include "ppr/execution_facts.hpp"
#include "ppr/expert_buffer.hpp"
#include "ppr/expert_source.hpp"
#include "ppr/hip_device_backend.hpp"
#include "ppr/pass_joint_solver.hpp"
#include "ppr/pinned_ring.hpp"
#include "ppr/slot_pool.hpp"
#include "ppr/vulkan_device_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::size_t max_expert_stride(const ppr::ExpertSource & source) {
    std::size_t max_stride = 0;
    for (std::size_t l = 0; l < source.layers(); ++l) {
        if (!source.is_moe_layer(l)) {
            continue;
        }
        std::size_t s = 0;
        for (const auto role : ppr::roles) {
            if (source.has_role(l, role)) {
                s += source.block(l, 0, role).bytes;
            }
        }
        max_stride = std::max(max_stride, s);
    }
    return max_stride;
}

bool verify_d2h_expert(const ppr::ExpertSource & source,
                       ppr::DeviceSlotBackend & backend,
                       std::size_t layer, std::size_t expert,
                       const std::array<ppr::DeviceChunk, 3> & chunks,
                       const std::array<std::size_t, 3> & offsets) {
    for (std::size_t r = 0; r < 3; ++r) {
        if (!source.has_role(layer, ppr::roles[r])) {
            continue;
        }
        const auto blk = source.block(layer, expert, ppr::roles[r]);
        std::vector<unsigned char> ref(blk.bytes);
        std::vector<unsigned char> got(blk.bytes, 0);
        if (source.read(layer, expert, ppr::roles[r], ref.data(), ref.size()) != blk.bytes) {
            return false;
        }
        backend.copy_d2h_async(got.data(), chunks[r], offsets[r], blk.bytes,
                               ppr::DeviceStreamKind::transfer_d2h);
        const auto f = backend.record_fence(ppr::DeviceStreamKind::transfer_d2h);
        if (!backend.wait_fence_host(f, 0)) {
            return false;
        }
        if (std::memcmp(ref.data(), got.data(), blk.bytes) != 0) {
            return false;
        }
    }
    return true;
}

void print_usage() {
    std::cerr << "Usage: ppr-typec-probe --model MODEL_GGUF [--backend cuda|hip|vulkan|mock] [--device N]\n"
                 "       [--desktop-guard auto|on|off] [--vram-budget-mib N] [--headroom-mib N]\n"
                 "       [--host-hs-mib N] [--ring-slots N] [--sample-layers N] [--verify-bitexact]\n";
}

} // namespace

int main(int argc, char ** argv) {
    try {
        std::string model_path;
        std::string backend_name =
            ppr::cuda_device_backend_available()
                ? "cuda"
                : (ppr::hip_device_backend_available()
                       ? "hip"
                       : (ppr::vulkan_device_backend_available() ? "vulkan" : "mock"));
        std::int32_t device_index = -1;
        ppr::DesktopVramGuardMode desktop_guard = ppr::DesktopVramGuardMode::auto_detect;
        std::uint64_t vram_cap_mib = 0;
        std::uint64_t headroom_mib = 0; // 0 = auto from desktop-guard
        std::uint64_t host_hs_mib = 512;
        std::size_t ring_slots = 4;
        std::size_t sample_layers = 4;
        bool verify_bitexact = false;

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            auto need_val = [&]() -> const char * {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for " + std::string(arg));
                }
                return argv[++i];
            };
            if (arg == "--model") {
                model_path = need_val();
            } else if (arg == "--backend") {
                backend_name = need_val();
            } else if (arg == "--device") {
                device_index = static_cast<std::int32_t>(ppr::parse_integer<std::size_t>(need_val()));
            } else if (arg == "--desktop-guard") {
                desktop_guard = ppr::parse_desktop_vram_guard_mode(need_val());
            } else if (arg == "--vram-budget-mib") {
                vram_cap_mib = ppr::parse_integer<std::uint64_t>(need_val());
            } else if (arg == "--headroom-mib") {
                headroom_mib = ppr::parse_integer<std::uint64_t>(need_val());
            } else if (arg == "--host-hs-mib") {
                host_hs_mib = ppr::parse_integer<std::uint64_t>(need_val());
            } else if (arg == "--ring-slots") {
                ring_slots = ppr::parse_integer<std::size_t>(need_val());
            } else if (arg == "--sample-layers") {
                sample_layers = ppr::parse_integer<std::size_t>(need_val());
            } else if (arg == "--verify-bitexact") {
                verify_bitexact = true;
            } else {
                print_usage();
                return 2;
            }
        }
        if (model_path.empty()) {
            print_usage();
            return 2;
        }

        const auto source = ppr::ExpertSource::open(model_path.c_str());

        std::shared_ptr<ppr::DeviceSlotBackend> backend;
        if (backend_name == "cuda") {
            ppr::CudaDeviceConfig ccfg;
            ccfg.device_index = device_index >= 0 ? device_index : 0;
            ccfg.desktop_guard = desktop_guard;
            backend = ppr::create_cuda_device_backend(ccfg);
        } else if (backend_name == "hip") {
            ppr::HipDeviceConfig hcfg;
            hcfg.device_index = device_index >= 0 ? device_index : 0;
            hcfg.desktop_guard = desktop_guard;
            backend = ppr::create_hip_device_backend(hcfg);
        } else if (backend_name == "vulkan") {
            ppr::VulkanDeviceConfig vcfg;
            vcfg.device_index = device_index;
            vcfg.desktop_guard = desktop_guard;
            backend = ppr::create_vulkan_device_backend(vcfg);
        } else if (backend_name == "mock") {
            ppr::HostMockDeviceConfig mcfg;
            mcfg.total_vram_bytes = 20ULL * 1024 * 1024 * 1024;
            mcfg.initial_used_vram_bytes = 2ULL * 1024 * 1024 * 1024;
            mcfg.async_transfer_thread = true;
            backend = std::make_shared<ppr::HostMockDeviceBackend>(mcfg);
        } else {
            throw std::invalid_argument("unknown backend: " + backend_name);
        }

        const auto dev_info = backend->query_device_info();
        const auto dev_display_probe = ppr::probe_device_display_for_device_info(dev_info, device_index);
        ppr::DeviceVramBudgetOptions vopt;
        vopt.desktop_guard = desktop_guard;
        vopt.safety_headroom_bytes = headroom_mib * 1024ULL * 1024ULL;
        vopt.cs_budget_cap_bytes = vram_cap_mib * 1024ULL * 1024ULL;
        vopt.device_display_probe = dev_display_probe;
        vopt.is_primary_display_device = dev_display_probe.requires_default_protection();
        const auto vbudget = ppr::plan_device_vram_budget(dev_info, *source, vopt);
        if (!vbudget.fits) {
            std::cerr << "{\"ok\":false,\"budget\":" << vbudget.json() << "}\n";
            return 1;
        }

        // Sample Pre-Load ExecutionFacts strictly BEFORE allocating DeviceSlotPool, PinnedRing, or Host HS!
        ppr::DeviceFactsProbeOptions df_opts{};
        df_opts.display_probe = dev_display_probe;
        const auto dev_facts = ppr::sample_device_facts_from_info(dev_info, 0, 0u, df_opts);
        ppr::SharedPreLoadProbeInput probe_in{};
        probe_in.model_path = model_path;
        probe_in.entrypoint = ppr::EntrypointKind::ProbeTool;
        probe_in.devices = {dev_facts};
        probe_in.primary_device_idx = 0;
        probe_in.ppr_experts_enabled = true;
        probe_in.n_gpu_layers = 999;
        probe_in.guard_active_override = vbudget.desktop_guard.guard_active;
        ppr::ExecutionFacts preload_facts{};
        std::vector<std::string> probe_shards;
        std::string probe_err;
        const bool preload_ok = ppr::build_shared_preload_execution_facts(
            probe_in, preload_facts, probe_shards, probe_err);
        ppr::ModelTraits model_traits{};
        std::string arch_tag;
        ppr::sample_model_traits_from_expert_source(*source, model_traits, &arch_tag);
        const auto host_facts = preload_ok
            ? preload_facts.host
            : [&]() {
                  ppr::HostEnvProbeOptions ho{};
                  ho.guard_active_override = vbudget.desktop_guard.guard_active;
                  ho.model_path = model_path;
                  return ppr::sample_host_env_facts(ho);
              }();
        const auto ext_caps = preload_ok
            ? preload_facts.topology.ext_caps
            : ppr::sample_compile_time_ext_caps();

        ppr::DeviceSlotPoolConfig dcfg;
        dcfg.vram_cs_budget_bytes = vbudget.available_for_cs_bytes;
        const auto dplan = ppr::plan_device_slot_pool(*source, dev_info, dcfg);

        const auto t_alloc0 = Clock::now();
        ppr::DeviceSlotPool dev_pool(dplan, backend);
        const std::size_t stride = max_expert_stride(*source);
        ppr::PinnedRing ring(backend, ring_slots, stride, 4096);
        const double alloc_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_alloc0).count();

        std::unique_ptr<ppr::SlotPool> host_hs;
        if (host_hs_mib > 0) {
            const std::size_t hs_bytes = static_cast<std::size_t>(host_hs_mib * 1024ULL * 1024ULL);
            auto ledger = ppr::AllocationLedger::create(hs_bytes + 64ULL * 1024 * 1024);
            ppr::SlotPoolConfig hs_cfg;
            hs_cfg.residency.policy = ppr::CsPolicy::shared;
            hs_cfg.residency.budget = hs_bytes;
            hs_cfg.domain = ppr::SlotMemoryDomain::host_hs;
            host_hs = std::make_unique<ppr::SlotPool>(ppr::plan_slot_pool(*source, hs_cfg), ledger, false);
        }

        // Exercise cold multi-shard/qwen3next staging + warm Host HS -> VRAM re-staging + bit-exact verify
        std::vector<std::size_t> moe_layers;
        for (std::size_t l = 0; l < source->layers(); ++l) {
            if (source->is_moe_layer(l)) {
                moe_layers.push_back(l);
            }
        }
        const std::size_t test_layers = std::min(sample_layers, moe_layers.size());

        const auto t_stage0 = Clock::now();
        bool all_exact = true;
        for (std::size_t i = 0; i < test_layers; ++i) {
            // Spread sampled layers across the full model depth (covering cross-shard layers on 235B)
            const std::size_t idx = (test_layers == 1)
                ? 0
                : (i * (moe_layers.size() - 1)) / (test_layers - 1);
            const std::size_t layer = moe_layers[idx];
            const std::size_t test_k = std::min<std::size_t>(source->layer_top_k(layer), 4);
            std::vector<std::int32_t> ids(test_k);
            for (std::size_t k = 0; k < test_k; ++k) {
                ids[k] = static_cast<std::int32_t>(k);
            }
            auto lease = dev_pool.acquire_decode_group(layer, ids.data(), ids.size());
            std::uint64_t fence = 0;
            for (std::size_t k = 0; k < ids.size(); ++k) {
                if (!lease.already_ready()[k]) {
                    fence = dev_pool.stage_expert_async(
                        *source, ring, host_hs.get(), layer, static_cast<std::size_t>(ids[k]),
                        lease.role_chunks(), lease.slot_byte_offsets(k));
                }
            }
            if (fence != 0 && !backend->wait_fence_stream(ppr::DeviceStreamKind::compute, fence)) {
                throw ppr::Error(ppr::Failure::compute, "wait_fence_stream failed");
            }
            backend->synchronize_stream(ppr::DeviceStreamKind::compute);
            if (verify_bitexact) {
                if (!verify_d2h_expert(*source, *backend, layer, static_cast<std::size_t>(ids[0]),
                                       lease.role_chunks(), lease.slot_byte_offsets(0))) {
                    all_exact = false;
                }
            }
            lease.commit(fence);
        }
        const double stage_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_stage0).count();

        const auto st = dev_pool.stats();
        const auto free_after = backend->query_free_vram_bytes();
        std::cout << "{\"ok\":" << (all_exact ? "true" : "false")
                  << ",\"backend\":\"" << dev_info.backend_name << "\""
                  << ",\"device\":\"" << dev_info.device_name << "\""
                  << ",\"topology\":\"" << ppr::device_topology_name(dev_info.topology) << "\""
                  << ",\"arch\":\"" << dev_info.arch_name << "\""
                  << ",\"pci_bus_id\":\"" << dev_info.pci_bus_id << "\""
                  << ",\"model_arch\":\"" << source->architecture() << "\""
                  << ",\"shards\":" << source->shard_count()
                  << ",\"layers\":" << source->layers()
                  << ",\"experts\":" << source->experts()
                  << ",\"top_k\":" << source->top_k()
                  << ",\"alloc_ms\":" << alloc_ms
                  << ",\"stage_ms\":" << stage_ms
                  << ",\"free_vram_before\":" << dev_info.free_vram_bytes
                  << ",\"free_vram_after\":" << free_after
                  << ",\"bitexact_checked\":" << (verify_bitexact ? "true" : "false")
                  << ",\"bitexact_ok\":" << (all_exact ? "true" : "false")
                  << ",\"budget\":" << vbudget.json()
                  << ",\"pool_plan\":" << dplan.json()
                  << ",\"stats\":{\"requests\":" << st.requests
                  << ",\"hits\":" << st.hits
                  << ",\"host_hs_hits\":" << st.host_hs_hits
                  << ",\"nvme_reads\":" << st.nvme_reads
                  << ",\"h2d_bytes\":" << st.h2d_bytes
                  << ",\"fence_stream_waits\":" << st.fence_stream_waits
                  << "}";
        if (backend_name == "cuda") {
            const auto devs = ppr::enumerate_cuda_devices();
            std::cout << ",\"cuda_devices\":[";
            for (std::size_t i = 0; i < devs.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << "{\"index\":" << devs[i].info.device_index
                          << ",\"name\":\"" << devs[i].info.device_name << "\""
                          << ",\"arch\":\"" << devs[i].info.arch_name << "\""
                          << ",\"sm_count\":" << devs[i].info.compute_units
                          << ",\"bw_gbps\":" << devs[i].approx_mem_bandwidth_gbps
                          << ",\"free_vram\":" << devs[i].info.free_vram_bytes
                          << ",\"total_vram\":" << devs[i].info.total_vram_bytes << "}";
            }
            std::cout << "],\"cuda_p2p\":[";
            bool first_pair = true;
            for (std::size_t i = 0; i < devs.size(); ++i) {
                for (std::size_t j = 0; j < devs.size(); ++j) {
                    if (i == j) continue;
                    if (!first_pair) std::cout << ',';
                    first_pair = false;
                    const bool ok = ppr::cuda_can_access_peer(devs[i].info.device_index, devs[j].info.device_index);
                    std::cout << "{\"src\":" << devs[i].info.device_index
                              << ",\"dst\":" << devs[j].info.device_index
                              << ",\"can_access_peer\":" << (ok ? "true" : "false") << "}";
                }
            }
            std::cout << "]";
        }
        std::cout << ",\"execution_facts\":{\"backend\":";
        ppr::json_string(std::cout, ppr::backend_kind_name(dev_facts.resolved_backend.value_or(ppr::BackendKind::Cpu)));
        std::cout << ",\"topology\":";
        ppr::json_string(std::cout, ppr::physical_topology_name(ppr::from_device_topology_class(dev_info.topology)));
        std::cout << ",\"gpu_arch\":";
        ppr::json_string(std::cout, dev_facts.gpu_arch);
        std::cout << ",\"is_primary_display\":" << (dev_facts.is_primary_display ? "true" : "false")
                  << ",\"has_pinned_dma\":" << (dev_facts.has_pinned_dma ? "true" : "false")
                  << ",\"vram_total_bytes\":" << dev_facts.vram_total_bytes
                  << ",\"vram_free_bytes\":" << dev_facts.vram_free_bytes
                  << ",\"model_arch_tag\":";
        ppr::json_string(std::cout, arch_tag);
        std::cout << ",\"is_moe\":" << (model_traits.is_moe ? "true" : "false")
                  << ",\"sparsity_class\":";
        ppr::json_string(std::cout, ppr::sparsity_class_name(model_traits.sparsity_class));
        std::cout << ",\"host_ram_total_bytes\":" << host_facts.host_ram_total_bytes
                  << ",\"host_ram_avail_bytes\":" << host_facts.host_ram_avail_bytes
                  << ",\"desktop_reserve_active\":" << (host_facts.desktop_reserve_active ? "true" : "false")
                  << ",\"ggml_ext_any_enabled\":" << (ext_caps.any_enabled() ? "true" : "false")
                  << "}";
        std::cout << "}\n";
        return all_exact ? 0 : 1;
    } catch (const ppr::Error & err) {
        ppr::write_error(std::cerr, err);
    } catch (const std::exception & err) {
        std::cerr << err.what() << '\n';
    }
    return 1;
}
