#pragma once

#include <cstddef>
#include <cstdint>

namespace ppr {

// Portable RFC 6234 SHA-256 implementation for targets without OpenSSL (e.g. Android).
class Sha256 {
public:
    Sha256();
    void update(const void * data, std::size_t size);
    void finish(unsigned char out[32]);

private:
    void block(const unsigned char * chunk);
    std::uint32_t state_[8];
    std::uint64_t length_ = 0;
    unsigned char buffer_[64];
    std::size_t fill_ = 0;
};

} // namespace ppr
