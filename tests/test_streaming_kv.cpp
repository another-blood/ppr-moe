#include "ppr/kv_streaming_pool.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

void check(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_streaming_sizing_and_granularity() {
    const std::uint32_t min_slots = ppr::min_streaming_single_query_slots(/*kpool=*/4, /*top_k=*/2048);
    check(min_slots >= 513, "min single query slots covers top_k/kpool + tail");

    ppr::KvStreamingEnvConfig env;
    env.enabled = true;
    env.granularity = ppr::KvStreamingGranularity::low;
    env.cs_tokens = 32768;
    env.cs_tokens_explicit = true;

    ppr::KvStreamingGranularity resolved_g = ppr::KvStreamingGranularity::low;
    bool clamped = false;
    const std::uint32_t cs = ppr::compute_streaming_cs_size(131072, env, 4, 2048, &resolved_g, &clamped);
    check(cs == 32768 && resolved_g == ppr::KvStreamingGranularity::low && !clamped,
          "128K -> CS=32K G=4 exact");

    // Tiny CS requests must respect minimum distinct-page floor
    env.cs_tokens = 1024;
    const std::uint32_t cs_small = ppr::compute_streaming_cs_size(65536, env, 4, 2048, &resolved_g, &clamped);
    check(cs_small >= 4096, "tiny CS raised to safe distinct-page floor");
}

void test_streaming_pool_host_hs_and_invalidation() {
    ppr::KvStreamingConfig cfg;
    cfg.kv_size = 8192;
    cfg.cs_size = 4352;
    cfg.page_tokens = 4;
    cfg.native_block_tokens = 4;
    cfg.indexer_top_k = 512;
    cfg.granularity = ppr::KvStreamingGranularity::low;
    cfg.profile_enabled = false;
    cfg.profile_explicit = true;

    ppr::KvStreamingLayerDesc ld;
    ld.il = 0;
    ld.k_row_bytes = 512;
    ld.v_row_bytes = 512;

    ppr::StreamingKvPool pool(cfg, {ld});
    check(pool.is_valid(), "StreamingKvPool initialized cleanly");
    check(pool.has_layer(0), "layer 0 registered");
    check(pool.safe_attn_q_subchunk(8) >= 1, "safe_attn_q_subchunk positive");

    // Write & read linear Host HS range (native snapshot roundtrip path)
    std::uint8_t * wk = nullptr;
    std::size_t wk_bytes = 0;
    check(pool.write_host_k_range(0, 100, 16, wk, wk_bytes), "write_host_k_range succeeded");
    check(wk != nullptr && wk_bytes == 16 * 512, "write_host_k_range exact size");
    std::memset(wk, 0x3Cu, wk_bytes);

    const std::uint8_t * rk = nullptr;
    std::size_t rk_bytes = 0;
    check(pool.read_host_k_range(0, 100, 16, rk, rk_bytes), "read_host_k_range succeeded");
    check(rk != nullptr && rk_bytes == wk_bytes && rk[0] == 0x3Cu && rk[wk_bytes - 1] == 0x3Cu,
          "read_host_k_range matches written bytes");

    // Zero & invalidate cells cleanly
    pool.zero_host_cell_range(0, 100, 116);
    check(pool.read_host_k_range(0, 100, 16, rk, rk_bytes) && rk[0] == 0, "zero_host_cell_range cleared data");

    std::vector<std::uint32_t> cells = {100, 101, 102, 103};
    pool.invalidate_cells(cells.data(), cells.size());
    pool.clear_all(/*zero_host_data=*/true);
    pool.drain_workers();
    check(!pool.has_step_error(), "no step error");

    // Multi-seq unified KV mode: fragmentation-safe subchunking stays active across clear_all()
    ppr::KvStreamingConfig mcfg = cfg;
    mcfg.kv_size = 65536;
    mcfg.cs_size = 16384;
    mcfg.indexer_top_k = 512;
    mcfg.multi_seq = false;
    ppr::StreamingKvPool single_pool(mcfg, {ld});
    mcfg.multi_seq = true;
    ppr::StreamingKvPool multi_pool(mcfg, {ld});
    check(single_pool.is_valid() && multi_pool.is_valid(), "single & multi-seq pools valid");
    const std::uint32_t q_single = single_pool.safe_attn_q_subchunk(8);
    const std::uint32_t q_multi = multi_pool.safe_attn_q_subchunk(8);
    check(q_multi >= 1 && q_multi < q_single, "multi_seq enforces stricter fragmentation-safe q_sub");
    multi_pool.clear_all(false);
    check(multi_pool.safe_attn_q_subchunk(8) == q_multi, "multi_seq fragmentation guard preserved after clear_all");
}

} // namespace

int main() {
    test_streaming_sizing_and_granularity();
    test_streaming_pool_host_hs_and_invalidation();
    std::cout << "PASS: ppr_test_streaming_kv\n";
    return 0;
}
