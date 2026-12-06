#include "ppr/router_signal.hpp"
#include "ppr/expert_source.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>

namespace ppr {

void RouterSignalTap::clear_bindings() noexcept {
    bound_.clear();
}

void RouterSignalTap::bind_signals(const std::vector<RouterSignalDesc> & descs, std::size_t n_virt_layers) {
    bound_.assign(n_virt_layers, RouterSignalDesc{});
    for (const auto & d : descs) {
        if (d.virt_layer < bound_.size() && d.tensor != nullptr && d.kind != RouterSignalKind::none) {
            bound_[d.virt_layer] = d;
        }
    }
}

const RouterSignalDesc * RouterSignalTap::lookup(std::size_t virt_layer) const noexcept {
    if (virt_layer >= bound_.size()) {
        return nullptr;
    }
    const auto & d = bound_[virt_layer];
    return (d.tensor != nullptr && d.kind != RouterSignalKind::none) ? &d : nullptr;
}

void RouterSignalTap::add_observer(RouterSignalObserver * observer) {
    if (!observer) {
        return;
    }
    if (std::find(observers_.begin(), observers_.end(), observer) == observers_.end()) {
        observers_.push_back(observer);
    }
}

void RouterSignalTap::remove_observer(RouterSignalObserver * observer) noexcept {
    observers_.erase(std::remove(observers_.begin(), observers_.end(), observer), observers_.end());
}

void RouterSignalTap::notify_token_begin(std::uint64_t pos, std::int32_t token_id) {
    for (auto * obs : observers_) {
        obs->on_decode_token_begin(pos, token_id);
    }
}

void RouterSignalTap::notify_batch_begin(const std::int32_t * seq_ids,
                                         const std::uint64_t * positions,
                                         const std::int32_t * token_ids,
                                         std::size_t n_tokens) {
    if (n_tokens == 0) {
        return;
    }
    for (auto * obs : observers_) {
        obs->on_decode_batch_begin(seq_ids, positions, token_ids, n_tokens);
    }
}

void RouterSignalTap::notify_signal(const RouterSignalEvent & event) {
    for (auto * obs : observers_) {
        obs->on_router_signal(event);
    }
}

void RouterSignalTap::notify_token_end(std::uint64_t pos) {
    for (auto * obs : observers_) {
        obs->on_decode_token_end(pos);
    }
}

RouterSignalFileRecorder::RouterSignalFileRecorder(std::string path,
                                                   std::uint32_t n_virt_layers,
                                                   std::uint32_t n_experts,
                                                   std::uint32_t top_k)
    : path_(std::move(path)),
      n_virt_layers_(n_virt_layers),
      n_experts_(n_experts),
      top_k_(top_k) {
    if (path_.empty()) {
        throw Error(Failure::invalid_metadata, "RouterSignalFileRecorder: empty output path");
    }
    const std::filesystem::path p(path_);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    out_.open(path_, std::ios::binary | std::ios::trunc);
    if (!out_.is_open()) {
        throw Error(Failure::io, "RouterSignalFileRecorder: cannot open output file: " + path_);
    }
    static constexpr char kMagic[8] = {'P', 'P', 'R', 'R', 'S', 'I', 'G', '1'};
    const std::uint32_t hdr[6] = {
        1U,
        n_virt_layers_,
        n_experts_,
        top_k_,
        1U, // flags: bit 0 = records may carry resident_mask
        0U,
    };
    out_.write(kMagic, sizeof(kMagic));
    out_.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
    if (!out_.good()) {
        throw Error(Failure::io, "RouterSignalFileRecorder: failed writing header to " + path_);
    }
}

RouterSignalFileRecorder::~RouterSignalFileRecorder() {
    if (out_.is_open()) {
        out_.flush();
        out_.close();
    }
}

void RouterSignalFileRecorder::on_router_signal(const RouterSignalEvent & event) {
    if (!out_.is_open() || !event.signal || !event.selected || event.n_experts == 0 || event.top_k == 0) {
        return;
    }
    if (event.virt_layer > UINT16_MAX || event.phys_layer > UINT16_MAX ||
        event.n_experts > UINT16_MAX || event.top_k > UINT8_MAX) {
        throw Error(Failure::out_of_range, "RouterSignalFileRecorder: record dimensions out of range");
    }
    struct RecordHead {
        std::uint64_t pos;
        std::int32_t token_id;
        std::uint16_t virt_layer;
        std::uint16_t phys_layer;
        std::uint8_t signal_kind;
        std::uint8_t top_k;
        std::uint16_t n_experts;
        std::uint32_t flags;
    };
    static_assert(sizeof(RecordHead) == 24, "RecordHead must be 24 bytes");
    const std::size_t n_tokens = std::max<std::size_t>(1, event.n_tokens);
    const std::size_t expected_mask_bytes = (event.n_experts + 7U) / 8U;
    const bool has_mask = (event.resident_mask != nullptr && event.resident_mask_bytes >= expected_mask_bytes);
    for (std::size_t t = 0; t < n_tokens; ++t) {
        const std::uint64_t rec_pos = event.positions ? event.positions[t] : event.pos;
        const std::int32_t rec_tok = event.token_ids ? event.token_ids[t] : event.token_id;
        const RecordHead head{
            rec_pos,
            rec_tok,
            static_cast<std::uint16_t>(event.virt_layer),
            static_cast<std::uint16_t>(event.phys_layer),
            static_cast<std::uint8_t>(event.kind),
            static_cast<std::uint8_t>(event.top_k),
            static_cast<std::uint16_t>(event.n_experts),
            has_mask ? 1U : 0U,
        };
        out_.write(reinterpret_cast<const char *>(&head), sizeof(head));
        out_.write(reinterpret_cast<const char *>(event.selected + t * event.top_k),
                   static_cast<std::streamsize>(event.top_k * sizeof(std::int32_t)));
        if (event.selected_tier && n_tokens == 1) {
            out_.write(reinterpret_cast<const char *>(event.selected_tier),
                       static_cast<std::streamsize>(event.top_k * sizeof(std::uint8_t)));
        } else {
            tier_scratch_.assign(event.top_k, 0U);
            out_.write(reinterpret_cast<const char *>(tier_scratch_.data()),
                       static_cast<std::streamsize>(tier_scratch_.size()));
        }
        if (has_mask) {
            out_.write(reinterpret_cast<const char *>(event.resident_mask),
                       static_cast<std::streamsize>(expected_mask_bytes));
        }
        out_.write(reinterpret_cast<const char *>(event.signal + t * event.n_experts),
                   static_cast<std::streamsize>(event.n_experts * sizeof(float)));
        if (!out_.good()) {
            throw Error(Failure::io, "RouterSignalFileRecorder: write failed for " + path_);
        }
        ++records_written_;
    }
}

void RouterSignalFileRecorder::on_decode_token_end(std::uint64_t /*pos*/) {
    if (out_.is_open()) {
        out_.flush();
    }
}

void RouterSignalFileRecorder::flush() {
    if (out_.is_open()) {
        out_.flush();
    }
}

} // namespace ppr
