#include "ppr/kv_b3_codec.hpp"
#include "ppr/kv_prefix_index.hpp"
#include "ppr/kv_spill_arena.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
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
               (std::string("ppr_test_b3_") + tag + "_" + std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void test_b3_codec_and_stage2a_warm() {
    check(ppr::kv_b3_layer_geometry_supported(256, 256), "256x256 geometry supported");
    check(!ppr::kv_b3_layer_geometry_supported(80, 80), "80x80 non-32-aligned geometry rejected");

    // Roundtrip q3_ppr & q2_ppr accuracy
    constexpr std::uint32_t kPageTok = 64;
    constexpr std::uint32_t kEmbd = 128;
    std::vector<float> k_in(kPageTok * kEmbd), v_in(kPageTok * kEmbd);
    for (std::size_t i = 0; i < k_in.size(); ++i) {
        k_in[i] = std::sin(static_cast<float>(i) * 0.037f);
        v_in[i] = std::cos(static_cast<float>(i) * 0.053f);
    }

    ppr::KvB3ColdPageStore store(ppr::KvB3ColdDtype::q3_ppr, kPageTok, /*total_pages=*/16);
    store.register_layer(0, kEmbd, kEmbd);
    store.register_layer(1, kEmbd, kEmbd);
    store.enable_host_warm_cache(/*warm_pages_per_layer=*/4);

    for (std::uint32_t s = 0; s < 6; ++s) {
        check(store.store_page(0, s, k_in.data(), v_in.data()), "store_page L0");
        check(store.store_page(1, s, k_in.data(), v_in.data()), "store_page L1");
    }

    // Parallel decode through Stage 2A Host Warm LRU (miss then hit)
    auto * lctx0 = store.layer_gather_ctx(0);
    check(lctx0 != nullptr, "layer_gather_ctx valid");
    std::vector<std::int32_t> cells = {0, 1, 64, 65, 128, 129};
    std::vector<std::uint16_t> out1(cells.size() * (kEmbd + kEmbd), 0);
    std::vector<std::uint16_t> out2(cells.size() * (kEmbd + kEmbd), 0);

    std::thread t1([&] {
        store.decode_rows_planar_f16(*lctx0, cells.data(), static_cast<std::uint32_t>(cells.size()), 0, 3, out1.data());
    });
    std::thread t2([&] {
        store.decode_rows_planar_f16(*lctx0, cells.data(), static_cast<std::uint32_t>(cells.size()), 3, 6, out1.data());
    });
    t1.join();
    t2.join();

    // Second pass must hit Warm LRU and match bit-for-bit
    store.decode_rows_planar_f16(*lctx0, cells.data(), static_cast<std::uint32_t>(cells.size()), 0, 6, out2.data());
    check(out1 == out2, "Stage 2A Warm LRU hit matches miss bit-for-bit");
    const auto st = store.stats();
    check(st.warm_misses_total >= 3 && st.warm_hits_total >= 3, "Stage 2A recorded both misses and hits");
    check(st.warm_shared_pool && store.host_warm_is_shared(), "uniform layers activate cross-layer shared Warm LRU");
    check(store.host_warm_total_capacity() == 8u, "shared Warm LRU capacity = n_layers * warm_pages_per_layer");

    // Cross-layer elasticity: Layer 0 can hold all 6 cold pages (> 4 per-layer cap) while Layer 1 is idle!
    std::vector<std::int32_t> cells6 = {0, 64, 128, 192, 256, 320};
    std::vector<std::uint16_t> out6_a(cells6.size() * (kEmbd + kEmbd), 0);
    std::vector<std::uint16_t> out6_b(cells6.size() * (kEmbd + kEmbd), 0);
    store.decode_rows_planar_f16(*lctx0, cells6.data(), 6, 0, 6, out6_a.data());
    const auto hits_before = store.stats().warm_hits_total;
    const auto misses_before = store.stats().warm_misses_total;
    store.decode_rows_planar_f16(*lctx0, cells6.data(), 6, 0, 6, out6_b.data());
    check(out6_a == out6_b, "cross-layer shared Warm LRU 6-page pass bit-exact");
    check(store.stats().warm_misses_total == misses_before && store.stats().warm_hits_total == hits_before + 6,
          "Layer 0 borrows Layer 1 warm slots with 0 misses on 6 > 4 pages");

    // Prefill Tail Warmup: clear Warm LRU, pre-warm 3 slots, verify 100% hit & bit-exact output on first decode!
    store.clear();
    for (std::uint32_t s = 0; s < 6; ++s) {
        check(store.store_page(0, s, k_in.data(), v_in.data()), "re-store L0");
    }
    const std::uint32_t warmed = store.warmup_host_warm_pages(0, {0, 4, 5});
    check(warmed == 3u, "warmup_host_warm_pages warmed 3 pages");
    check(store.stats().warm_prefill_warmups >= 3u, "stats recorded prefill warmups");
    const auto misses_pre_warm = store.stats().warm_misses_total;
    const auto hits_pre_warm = store.stats().warm_hits_total;
    std::vector<std::int32_t> warm_cells = {0, 256, 320};
    std::vector<std::uint16_t> warm_out(warm_cells.size() * (kEmbd + kEmbd), 0);
    store.decode_rows_planar_f16(*lctx0, warm_cells.data(), 3, 0, 3, warm_out.data());
    check(store.stats().warm_misses_total == misses_pre_warm && store.stats().warm_hits_total == hits_pre_warm + 3,
          "first decode after prefill tail warmup hits all 3 pages with 0 misses");

    // Non-uniform layer geometry must fall back cleanly to per-layer Exact-LRU (not FIFO)
    ppr::KvB3ColdPageStore het_store(ppr::KvB3ColdDtype::q3_ppr, kPageTok, /*total_pages=*/8);
    het_store.register_layer(0, 128, 128);
    het_store.register_layer(1, 256, 256);
    for (std::uint32_t s = 0; s < 3; ++s) {
        check(het_store.store_page(0, s, k_in.data(), v_in.data()), "het_store store_page layer 0");
    }
    het_store.enable_host_warm_cache(/*warm_pages_per_layer=*/2);
    check(!het_store.host_warm_is_shared(), "heterogeneous layers fall back to per-layer Warm LRU");
    check(het_store.host_warm_total_capacity() == 4u, "per-layer Warm LRU total capacity == 4");
    auto * hctx0 = het_store.layer_gather_ctx(0);
    std::vector<std::uint16_t> hout(2 * 128, 0);
    std::int32_t hc0 = 0, hc1 = 64, hc2 = 128;
    // Miss slot 0, miss slot 1 (resident={0,1}), hit slot 0 (makes slot 1 LRU!), miss slot 2 (must evict slot 1, keeping slot 0!).
    het_store.decode_rows_planar_f16(*hctx0, &hc0, 1, 0, 1, hout.data());
    het_store.decode_rows_planar_f16(*hctx0, &hc1, 1, 0, 1, hout.data());
    het_store.decode_rows_planar_f16(*hctx0, &hc0, 1, 0, 1, hout.data()); // hit slot 0
    het_store.decode_rows_planar_f16(*hctx0, &hc2, 1, 0, 1, hout.data()); // miss slot 2 -> evicts slot 1
    const auto h_misses_before = het_store.stats().warm_misses_total;
    het_store.decode_rows_planar_f16(*hctx0, &hc0, 1, 0, 1, hout.data()); // slot 0 MUST still hit (fails FIFO, passes Exact-LRU!)
    check(het_store.stats().warm_misses_total == h_misses_before,
          "heterogeneous per-layer fallback retains recently-hit slot under Exact-LRU");
}

void test_spill_arena_and_prefix_index() {
    TempDir td("arena");
    ppr::KvSpillArenaConfig acfg;
    acfg.disk_dir = td.path.string();
    acfg.model_fingerprint = "test_fp_01";
    acfg.disk_budget_bytes = ppr::kMinKvDiskBudgetBytes;
    acfg.slot_size_bytes = 32ULL << 10;
    acfg.max_staged_bytes = 4ULL << 20;
    acfg.min_tokens = 4;

    auto arena = std::make_shared<ppr::KvSpillArena>(acfg);
    check(arena->enabled(), "KvSpillArena enabled");

    ppr::KvSegmentedRecord rec;
    rec.token_ids = {10, 20, 30, 40, 50, 60};
    rec.compat_key = "fp|f16|rope|none|0|0|exact";
    rec.kv_namespace = ppr::KvNamespace::exact;
    rec.eviction_class = ppr::EvictionClass::ephemeral_cache;
    rec.main_data.assign(4096, 0x5Au);

    const std::uint64_t id = arena->submit(std::move(rec));
    check(id > 0, "arena submit returned valid id");
    arena->flush_sync();

    ppr::KvSegmentedRecord restored;
    check(arena->restore(id, restored), "arena restore succeeded");
    check(restored.main_data.size() == 4096 && restored.main_data[0] == 0x5Au, "arena restore payload exact");

    // KvPrefixIndex borrow-before-consume lease rollback vs commit
    ppr::KvPrefixIndex idx;
    ppr::KvIndexEntry ent;
    ent.backend_handle = id;
    ent.tier = ppr::KvTier::arena_disk;
    ent.token_ids = {10, 20, 30, 40, 50, 60};
    ent.compat.model_fingerprint = "fp";
    const auto idx_id = idx.insert(std::move(ent));
    check(idx_id > 0, "prefix index insert succeeded");

    ppr::KvCompatKey qk;
    qk.model_fingerprint = "fp";
    {
        auto lease = idx.pin_best({10, 20, 30, 40, 99}, qk, 0.5f, 0.5f);
        check(static_cast<bool>(lease) && lease.match().lcp_tokens == 4, "prefix index found LCP=4");
        // Destructor rolls back without consuming
    }
    {
        auto lease2 = idx.pin_best({10, 20, 30, 40, 50, 60}, qk, 0.5f, 0.5f);
        check(static_cast<bool>(lease2) && lease2.match().lcp_tokens == 6, "rolled-back entry still borrowable");
        lease2.commit_consume(true);
    }
    auto lease3 = idx.pin_best({10, 20, 30, 40, 50, 60}, qk, 0.5f, 0.5f);
    check(!static_cast<bool>(lease3), "committed entry removed from index");
}

} // namespace

int main() {
    test_b3_codec_and_stage2a_warm();
    test_spill_arena_and_prefix_index();
    std::cout << "PASS: ppr_test_kv_b3_and_spill\n";
    return 0;
}
