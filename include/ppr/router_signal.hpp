#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace ppr {

enum class RouterSignalKind : std::uint8_t {
    none = 0,
    raw_logits = 1,
    biased_logits = 2,
    probs_only = 3,
};

inline const char * router_signal_kind_name(RouterSignalKind kind) noexcept {
    switch (kind) {
        case RouterSignalKind::raw_logits: return "raw_logits";
        case RouterSignalKind::biased_logits: return "biased_logits";
        case RouterSignalKind::probs_only: return "probs_only";
        case RouterSignalKind::none:
        default: return "none";
    }
}

enum RouterExpertTierMask : std::uint8_t {
    kTierVramHit = 1U << 0,
    kTierHsHit = 1U << 1,
    kTierNvmeMiss = 1U << 2,
};

struct RouterSignalDesc {
    std::size_t virt_layer = 0;
    std::size_t n_experts = 0;
    RouterSignalKind kind = RouterSignalKind::none;
    const void * tensor = nullptr; // opaque engine tensor pointer (e.g., const ggml_tensor *)
};

struct RouterSignalEvent {
    std::uint64_t pos = 0;
    std::int32_t token_id = -1;
    std::size_t virt_layer = 0;
    std::size_t phys_layer = 0;
    std::size_t n_experts = 0;
    std::size_t top_k = 0;
    RouterSignalKind kind = RouterSignalKind::none;
    const float * signal = nullptr;               // length n_tokens * n_experts (row-major [t][e])
    const std::int32_t * selected = nullptr;      // length n_tokens * top_k (row-major [t][r])
    const std::uint8_t * selected_tier = nullptr; // length top_k (optional bitmask for single-token capture)
    const std::uint8_t * resident_mask = nullptr; // optional packed bitmask ((n_experts+7)/8 bytes): 1 if in VRAM or Host HS pre-load
    std::size_t resident_mask_bytes = 0;
    // Multi-stream decode batch metadata (n_tokens == 1 uses pos/token_id when pointers are null).
    std::size_t n_tokens = 1;
    const std::int32_t * seq_ids = nullptr;       // length n_tokens (nullable -> seq_id 0)
    const std::uint64_t * positions = nullptr;    // length n_tokens (nullable -> pos)
    const std::int32_t * token_ids = nullptr;     // length n_tokens (nullable -> token_id)
};

class RouterSignalObserver {
public:
    virtual ~RouterSignalObserver() = default;
    virtual void on_decode_token_begin(std::uint64_t /*pos*/, std::int32_t /*token_id*/) {}
    virtual void on_decode_batch_begin(const std::int32_t * seq_ids,
                                       const std::uint64_t * positions,
                                       const std::int32_t * token_ids,
                                       std::size_t n_tokens) {
        (void) seq_ids;
        if (n_tokens == 1 && positions) {
            on_decode_token_begin(positions[0], token_ids ? token_ids[0] : -1);
        }
    }
    virtual void on_router_signal(const RouterSignalEvent & event) = 0;
    virtual void on_decode_token_end(std::uint64_t /*pos*/) {}
};

// Unified engine-agnostic router signal chain used by both offline capture
// and online SS->HS prediction so training & inference features are 100% identical.
class RouterSignalTap {
public:
    void clear_bindings() noexcept;
    void bind_signals(const std::vector<RouterSignalDesc> & descs, std::size_t n_virt_layers);
    const RouterSignalDesc * lookup(std::size_t virt_layer) const noexcept;

    void add_observer(RouterSignalObserver * observer);
    void remove_observer(RouterSignalObserver * observer) noexcept;
    bool has_observers() const noexcept { return !observers_.empty(); }
    std::size_t observer_count() const noexcept { return observers_.size(); }

    void notify_token_begin(std::uint64_t pos, std::int32_t token_id);
    void notify_batch_begin(const std::int32_t * seq_ids,
                            const std::uint64_t * positions,
                            const std::int32_t * token_ids,
                            std::size_t n_tokens);
    void notify_signal(const RouterSignalEvent & event);
    void notify_token_end(std::uint64_t pos);

private:
    std::vector<RouterSignalDesc> bound_;
    std::vector<RouterSignalObserver *> observers_;
};

// Compact binary recorder ("PPRRSIG1") for offline dataset capture & gate evaluation.
// Header (32 B): magic[8]="PPRRSIG1", version=1, n_virt_layers, n_experts, top_k, reserved[2]=0.
// Record (24 B head + payload): pos(u64), token_id(i32), virt_layer(u16), phys_layer(u16),
//         signal_kind(u8), top_k(u8), n_experts(u16), flags(u32),
//         selected[top_k](i32), selected_tier[top_k](u8), signal[n_experts](f32).
class RouterSignalFileRecorder final : public RouterSignalObserver {
public:
    RouterSignalFileRecorder(std::string path,
                             std::uint32_t n_virt_layers,
                             std::uint32_t n_experts,
                             std::uint32_t top_k);
    ~RouterSignalFileRecorder() override;

    RouterSignalFileRecorder(const RouterSignalFileRecorder &) = delete;
    RouterSignalFileRecorder & operator=(const RouterSignalFileRecorder &) = delete;

    void on_router_signal(const RouterSignalEvent & event) override;
    void on_decode_token_end(std::uint64_t pos) override;

    std::uint64_t records_written() const noexcept { return records_written_; }
    const std::string & path() const noexcept { return path_; }
    void flush();

private:
    std::string path_;
    std::ofstream out_;
    std::uint32_t n_virt_layers_ = 0;
    std::uint32_t n_experts_ = 0;
    std::uint32_t top_k_ = 0;
    std::uint64_t records_written_ = 0;
    std::vector<std::uint8_t> tier_scratch_;
};

} // namespace ppr
