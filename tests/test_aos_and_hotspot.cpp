#include "ppr/aos_sidecar.hpp"
#include "ppr/hotspot_profile.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char * tag) {
        static std::atomic<std::uint64_t> seq{0};
        const std::uint64_t id = seq.fetch_add(1u, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               (std::string("ppr_test_ah_") + tag + "_" + std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void test_aos_serialization_and_xxh64() {
    const char payload[] = "PPR_AOS_ROLE_PAYLOAD_V2";
    const auto h1 = ppr::aos_hash_role_bytes(payload, sizeof(payload) - 1);
    const auto h2 = ppr::aos_hash_role_bytes(payload, sizeof(payload) - 1);
    check(h1 != 0 && h1 == h2, "XXH64 role hash deterministic & non-zero");

    ppr::AosHeader hdr;
    hdr.n_layers = 48;
    hdr.n_experts = 128;
    hdr.dir_entries = 48 * 128;
    hdr.n_shards = 2;
    hdr.pack_start_ns = 1234567890LL;
    hdr.packed_payload_bytes = 4096ULL * 100;
    std::uint8_t raw_hdr[ppr::kAosHeaderBytes]{};
    ppr::encode_aos_header(hdr, raw_hdr);
    ppr::AosHeader dec_hdr;
    check(ppr::decode_aos_header(raw_hdr, dec_hdr), "AosHeader roundtrip decode");
    check(dec_hdr.version == ppr::kAosVersion && dec_hdr.n_layers == 48 && dec_hdr.n_experts == 128 &&
          dec_hdr.n_shards == 2 && dec_hdr.pack_start_ns == 1234567890LL, "AosHeader fields exact");

    // Flip magic -> decode_aos_header must reject fail-closed
    raw_hdr[0] = 'X';
    ppr::AosHeader bad_hdr;
    check(!ppr::decode_aos_header(raw_hdr, bad_hdr), "bad magic AosHeader rejected");

    ppr::AosDirEntry ent;
    ent.file_offset = 65536;
    ent.role_off[0] = 0; ent.role_size[0] = 1024; ent.role_hash[0] = h1;
    ent.role_off[1] = 1024; ent.role_size[1] = 1024; ent.role_hash[1] = h1 ^ 1ULL;
    ent.role_off[2] = 2048; ent.role_size[2] = 2048; ent.role_hash[2] = h1 ^ 2ULL;
    ent.total_aligned_bytes = 4096;
    std::uint8_t raw_ent[ppr::kAosDirEntryBytes]{};
    ppr::encode_aos_dir_entry(ent, raw_ent);
    ppr::AosDirEntry dec_ent;
    ppr::decode_aos_dir_entry(raw_ent, dec_ent);
    check(dec_ent.file_offset == 65536 && dec_ent.role_hash[0] == h1 && dec_ent.total_aligned_bytes == 4096,
          "AosDirEntry roundtrip exact");
}

void test_hotspot_profile_roundtrip_and_tamper() {
    TempDir td("hot");
    const std::string path = (td.path / "profile.pprhot").string();

    std::array<std::uint8_t, 32> fp{};
    for (std::size_t i = 0; i < fp.size(); ++i) fp[i] = static_cast<std::uint8_t>(i + 1);

    std::vector<std::vector<std::uint16_t>> freq(4, std::vector<std::uint16_t>(16, 0));
    freq[0][3] = 50; freq[0][7] = 20;
    freq[2][1] = 90; freq[2][15] = 10;

    auto prof = ppr::build_hotspot_profile_from_freq(fp, freq, 8);
    check(prof.n_layers == 4 && prof.total_entries() == 4, "built hotspot profile");
    std::string err;
    check(ppr::save_hotspot_profile(path, prof, &err), "save_hotspot_profile succeeded");

    ppr::HotspotProfile loaded;
    const std::vector<std::size_t> exp_counts = {16, 16, 16, 16};
    check(ppr::load_hotspot_profile(path, fp, exp_counts, loaded, &err), "load_hotspot_profile succeeded");
    check(loaded.total_entries() == 4 && loaded.layers[0][0].expert_id == 3 && loaded.layers[2][0].expert_id == 1,
          "hotspot profile entries exact");

    // Wrong fingerprint -> fail-closed
    auto bad_fp = fp;
    bad_fp[0] ^= 0xFFu;
    ppr::HotspotProfile bad_loaded;
    check(!ppr::load_hotspot_profile(path, bad_fp, exp_counts, bad_loaded, &err),
          "wrong fingerprint fails closed");

    // Corrupt 1 byte in file -> SHA-256 tamper check fails closed
    {
        std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekp(10);
        char b = 0;
        fs.read(&b, 1);
        b ^= 0x01;
        fs.seekp(10);
        fs.write(&b, 1);
    }
    check(!ppr::load_hotspot_profile(path, fp, exp_counts, bad_loaded, &err),
          "1-byte tampered hotspot profile fails closed");
}

} // namespace

int main() {
    test_aos_serialization_and_xxh64();
    test_hotspot_profile_roundtrip_and_tamper();
    std::cout << "PASS: ppr_test_aos_and_hotspot\n";
    return 0;
}
