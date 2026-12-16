#include "cli.hpp"
#include "ppr/aos_sidecar.hpp"
#include "ppr/expert_source.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void print_usage(const char * prog) {
    std::cerr << "Usage: " << prog << " -m <model.gguf> -o <out.ppr-aos> [--layers L0-L1[,L2-L3...]]\n"
                 "\n"
                 "Packs MoE expert weights from a read-only GGUF model (single or multi-shard)\n"
                 "into an optional 4 KiB-aligned AoS ([gate|up|down]) PPRAOS01 sidecar cache.\n"
                 "\n"
                 "Options:\n"
                 "  -m, --model  <path>     Input GGUF model path (first shard for split models)\n"
                 "  -o, --output <path>     Output .ppr-aos sidecar path (written atomically)\n"
                 "  --layers     <spec>     Optional inclusive layer range(s), e.g. 0-7 or 0-7,16-23\n"
                 "  -h, --help              Show this help\n";
}

std::vector<std::pair<std::size_t, std::size_t>> parse_layer_ranges(std::string_view spec) {
    if (spec.empty() || spec.back() == ',') {
        throw std::invalid_argument("empty or trailing-comma --layers specification");
    }
    std::vector<std::pair<std::size_t, std::size_t>> out;
    std::size_t pos = 0;
    while (pos < spec.size()) {
        std::size_t comma = spec.find(',', pos);
        if (comma == std::string_view::npos) {
            comma = spec.size();
        }
        const std::string_view token = spec.substr(pos, comma - pos);
        if (token.empty()) {
            throw std::invalid_argument("empty range item in --layers");
        }
        const std::size_t dash = token.find('-');
        if (dash == std::string_view::npos) {
            const auto l = ppr::parse_integer<std::size_t>(token);
            out.emplace_back(l, l);
        } else {
            if (token.find('-', dash + 1) != std::string_view::npos) {
                throw std::invalid_argument("invalid range in --layers: " + std::string(token));
            }
            const auto l0 = ppr::parse_integer<std::size_t>(token.substr(0, dash));
            const auto l1 = ppr::parse_integer<std::size_t>(token.substr(dash + 1));
            if (l0 > l1) {
                throw std::invalid_argument("descending range in --layers: " + std::string(token));
            }
            out.emplace_back(l0, l1);
        }
        pos = (comma < spec.size()) ? (comma + 1) : spec.size();
    }
    return out;
}

std::string hex_digest(const std::array<std::uint8_t, 32> & fp) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (std::size_t i = 0; i < 32; ++i) {
        out[2 * i] = kHex[(fp[i] >> 4) & 0xFU];
        out[2 * i + 1] = kHex[fp[i] & 0xFU];
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    try {
        std::string model_path;
        std::string out_path;
        std::string layers_spec;

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            }
            if (arg == "-m" || arg == "--model") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for " + std::string(arg));
                }
                model_path = argv[++i];
            } else if (arg == "-o" || arg == "--output") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for " + std::string(arg));
                }
                out_path = argv[++i];
            } else if (arg == "--layers") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for --layers");
                }
                layers_spec = argv[++i];
            } else {
                throw std::invalid_argument("unknown argument: " + std::string(arg));
            }
        }

        if (model_path.empty() || out_path.empty()) {
            print_usage(argv[0]);
            return 2;
        }

        // Disable auto-loading any pre-existing sidecar while opening the read-only source GGUF.
        ::setenv("PPR_AOS_CACHE", "off", 1);

        const auto t0 = std::chrono::steady_clock::now();
        const auto source = ppr::ExpertSource::open(model_path.c_str());

        ppr::AosPackOptions opts;
        opts.max_ram_bytes = 128ULL << 20;
        if (!layers_spec.empty()) {
            opts.layer_ranges = parse_layer_ranges(layers_spec);
        }

        std::fprintf(stderr,
                     "[ppr-pack-aos] model='%s' arch=%s shards=%zu layers=%zu (moe=%zu) experts=%zu\n",
                     model_path.c_str(), source->architecture().c_str(), source->shard_count(),
                     source->layers(), source->moe_layer_count(), source->experts());

        opts.progress_cb = [&](std::size_t done, std::size_t total, std::uint64_t bytes) {
            const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
            const auto now = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(now - t0).count();
            const double mib_s = sec > 1e-6 ? (mib / sec) : 0.0;
            std::fprintf(stderr,
                         "[ppr-pack-aos] progress: %zu/%zu layers (%.1f MiB written, %.1f MiB/s)\n",
                         done, total, mib, mib_s);
        };

        const auto stats = ppr::pack_aos_sidecar(*source, out_path, opts);
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const double final_gib = static_cast<double>(stats.final_file_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double bw_gibs = elapsed_s > 1e-6 ? (final_gib / elapsed_s) : 0.0;

        std::fprintf(stderr,
                     "[ppr-pack-aos] done: out='%s' layers=%zu/%zu (skipped_scaled=%zu) "
                     "experts=%zu size=%.3f GiB (%.2f s, %.2f GiB/s) fp=%s\n",
                     out_path.c_str(), stats.packed_layers, stats.total_moe_layers,
                     stats.skipped_scaled_layers, stats.packed_experts,
                     final_gib, elapsed_s, bw_gibs, hex_digest(stats.model_fingerprint).c_str());
        return 0;
    } catch (const ppr::Error & error) {
        ppr::write_error(std::cerr, error);
    } catch (const std::exception & error) {
        std::cerr << "error: " << error.what() << '\n';
    }
    return 1;
}
