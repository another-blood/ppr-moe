#include "ppr/tiny_gru.hpp"

#ifdef PPR_PORTABLE_SHA256
#include "sha256_port.hpp"
#else
#include <openssl/evp.h>
#endif

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ppr {
namespace {

std::string hex(std::string_view text) {
    constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(2 * text.size());
    for (const unsigned char byte : text) {
        out.push_back(digits[byte >> 4]);
        out.push_back(digits[byte & 15]);
    }
    return out;
}

void list(std::ostream & out, const std::vector<std::size_t> & values) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        out << (i ? "," : "") << values[i];
    }
}

std::string header(const TinyGru & model) {
    const auto & spec = model.spec();
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\"__metadata__\":{\"ppr_contract\":\"tiny-gru-reset-after-rzn-two-bias-mean-skip-tied-f32-v1\","
        << "\"model_hex\":\"" << hex(spec.routes.model) << "\",\"site_experts\":\"";
    list(out, spec.routes.experts);
    out << "\",\"site_top_k\":\"";
    list(out, spec.routes.top_k);
    out << "\"}";
    for (const auto & tensor : model.tensors()) {
        out << ",\"" << tensor.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        list(out, tensor.shape);
        out << "],\"data_offsets\":[" << tensor.offset * 4 << ',' << (tensor.offset + tensor.count) * 4 << "]}";
    }
    out << '}';
    auto text = out.str();
    text.resize((text.size() + 7) & ~std::size_t(7), ' ');
    return text;
}

void little_endian() {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const std::uint32_t one = 1;
    if (*reinterpret_cast<const unsigned char *>(&one) != 1) {
        throw std::runtime_error("Tiny-GRU artifact requires a little-endian host");
    }
}

} // namespace

void TinyGru::save(const std::filesystem::path & path) const {
    little_endian();
    const auto text = header(*this);
    const auto length = static_cast<std::uint64_t>(text.size());
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char *>(&length), sizeof(length));
    file.write(text.data(), text.size());
    file.write(reinterpret_cast<const char *>(weights_.data()), weights_.size() * sizeof(float));
    file.close();
}

TinyGru TinyGru::load(const std::filesystem::path & path, const GruSpec & expected) {
    little_endian();
    const auto count = expected.parameters();
    TinyGru model(expected, std::vector<float>(count));
    const auto canonical = header(model);
    std::ifstream file(path, std::ios::binary);
    std::uint64_t length = 0;
    if (!file.read(reinterpret_cast<char *>(&length), sizeof(length)) || length != canonical.size()) {
        throw std::runtime_error("unsupported Tiny-GRU Safetensors header size");
    }
    std::string text(length, '\0');
    if (!file.read(text.data(), text.size()) || text != canonical) {
        throw std::runtime_error("Tiny-GRU Safetensors contract, model mapping or layout mismatch");
    }
    if (!file.read(reinterpret_cast<char *>(model.weights_.data()), count * sizeof(float)) ||
        file.peek() != std::char_traits<char>::eof() ||
        !std::all_of(model.weights_.begin(), model.weights_.end(), [](float f) { return std::isfinite(f); })) {
        throw std::runtime_error("invalid Tiny-GRU Safetensors payload");
    }
    return model;
}

std::string TinyGru::identity() const {
    little_endian();
    const auto text = header(*this);
#ifdef PPR_PORTABLE_SHA256
    std::array<unsigned char, 32> digest{};
    Sha256 hash;
    hash.update(text.data(), text.size());
    hash.update(weights_.data(), weights_.size() * sizeof(float));
    hash.finish(digest.data());
    return hex({reinterpret_cast<const char *>(digest.data()), digest.size()});
#else
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int size = 0;
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1 ||
        EVP_DigestUpdate(hash.get(), text.data(), text.size()) != 1 ||
        EVP_DigestUpdate(hash.get(), weights_.data(), weights_.size() * sizeof(float)) != 1 ||
        EVP_DigestFinal_ex(hash.get(), digest.data(), &size) != 1) {
        throw std::runtime_error("cannot compute Tiny-GRU identity");
    }
    return hex({reinterpret_cast<const char *>(digest.data()), size});
#endif
}

} // namespace ppr
