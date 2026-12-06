#include "training_files.hpp"

#ifdef PPR_PORTABLE_SHA256
#include "sha256_port.hpp"
#else
#include <openssl/evp.h>
#endif

#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#ifdef __ANDROID__
#ifdef __linux__
#include <linux/fs.h>
#include <sys/syscall.h>
#endif
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE 1
#endif
#endif
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace ppr::training_files {
namespace {

constexpr std::size_t max_positions = 1024;

void put(std::string & output, std::uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
        output.push_back(static_cast<char>(value & 255));
        value >>= 8;
    }
}

std::uint64_t get(std::string_view & input, unsigned width) {
    if (input.size() < width) {
        throw std::runtime_error("truncated route shard");
    }
    std::uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i) {
        value |= static_cast<std::uint64_t>(static_cast<unsigned char>(input[i])) << (i * 8);
    }
    input.remove_prefix(width);
    return value;
}

void sync_file(const std::filesystem::path & path, int flags) {
    const auto fd = open(path.c_str(), flags | O_CLOEXEC);
    if (fd == -1) {
        throw std::system_error(errno, std::generic_category(), "open training store path");
    }
    const auto result = fsync(fd);
    const auto error = errno;
    close(fd);
    if (result != 0) {
        throw std::system_error(error, std::generic_category(), "sync training store path");
    }
}

} // namespace

bool identifier(std::string_view value) {
    return !value.empty() && value.size() <= 160 &&
        value.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_:.") == value.npos &&
        value != "." && value != "..";
}

std::string digest(std::string_view contents) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
#ifdef PPR_PORTABLE_SHA256
    unsigned char bytes[32];
    Sha256 hash;
    hash.update(contents.data(), contents.size());
    hash.finish(bytes);
    constexpr unsigned length = sizeof(bytes);
#else
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned length;
    if (EVP_Digest(contents.data(), contents.size(), bytes, &length, EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("cannot compute shard digest");
    }
#endif
    for (unsigned i = 0; i < length; ++i) {
        result.push_back(hex[bytes[i] >> 4]);
        result.push_back(hex[bytes[i] & 15]);
    }
    return result;
}

std::string encode(const RouteLayout & layout, const std::vector<RoutePosition> & positions) {
    if (positions.empty() || positions.size() > max_positions) {
        throw std::invalid_argument("invalid route shard length");
    }
    std::string output = "PPRR1";
    put(output, positions.size(), 4);
    put(output, layout.experts.size(), 4);
    std::optional<std::uint64_t> previous;
    for (const auto & position : positions) {
        if (position.sites.size() != layout.experts.size() || position.position > INT64_MAX ||
            (previous && position.position <= *previous) ||
            (position.phase != RoutePhase::prefill && position.phase != RoutePhase::decode)) {
            throw std::invalid_argument("invalid route shard position");
        }
        put(output, position.position, 8);
        put(output, static_cast<std::uint8_t>(position.phase), 1);
        for (std::size_t site = 0; site < position.sites.size(); ++site) {
            auto ids = position.sites[site];
            if (!ids) {
                put(output, 0, 2);
                continue;
            }
            canonicalize(*ids, layout.experts[site], layout.top_k[site]);
            put(output, ids->size(), 2);
            for (const auto id : *ids) {
                put(output, id, 2);
            }
        }
        previous = position.position;
    }
    return output;
}

std::vector<RoutePosition> decode(const RouteLayout & layout, std::string_view bytes) {
    if (bytes.substr(0, 5) != "PPRR1") {
        throw std::runtime_error("unknown route shard format");
    }
    bytes.remove_prefix(5);
    const auto count = get(bytes, 4);
    const auto sites = get(bytes, 4);
    if (!count || count > max_positions || sites != layout.experts.size()) {
        throw std::runtime_error("route shard mapping mismatch");
    }
    std::vector<RoutePosition> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto position = get(bytes, 8);
        const auto phase = get(bytes, 1);
        if (position > INT64_MAX || phase > 1 || (i && position <= result.back().position)) {
            throw std::runtime_error("invalid route shard position");
        }
        RoutePosition row{position, static_cast<RoutePhase>(phase), {}};
        row.sites.resize(sites);
        for (std::size_t site = 0; site < sites; ++site) {
            const auto n = get(bytes, 2);
            if (n > layout.top_k[site]) {
                throw std::runtime_error("route shard expert count out of range");
            }
            if (n) {
                auto & ids = row.sites[site].emplace();
                for (std::size_t j = 0; j < n; ++j) {
                    ids.push_back(static_cast<ExpertId>(get(bytes, 2)));
                }
                canonicalize(ids, layout.experts[site], layout.top_k[site]);
            }
        }
        result.push_back(std::move(row));
    }
    if (!bytes.empty()) {
        throw std::runtime_error("route shard has trailing bytes");
    }
    return result;
}

std::string read(const std::filesystem::path & path, std::size_t maximum) {
    const auto bytes = std::filesystem::file_size(path);
    if (bytes > maximum) {
        throw std::runtime_error("training store object exceeds its read bound");
    }
    std::string result(bytes, '\0');
    std::ifstream input(path, std::ios::binary);
    if (!input.read(result.data(), result.size()) || input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("cannot read complete training store object");
    }
    return result;
}

void publish(const std::filesystem::path & path,
             const std::function<void(const std::filesystem::path &)> & write) {
    auto name = (path.parent_path() / ".pending-XXXXXX").string();
    const auto fd = mkstemp(name.data());
    if (fd == -1) {
        throw std::system_error(errno, std::generic_category(), "create temporary training object");
    }
    close(fd);
    try {
        write(name);
        sync_file(name, O_RDONLY);
        if (link(name.c_str(), path.c_str()) != 0 && errno != EEXIST) {
#ifdef __ANDROID__
            // Android shell domains can deny hard links under /data/local/tmp;
            // prefer renameat2(RENAME_NOREPLACE) so existing immutable objects are never overwritten.
            if (errno == EACCES || errno == EPERM || errno == ENOSYS) {
                bool published = false;
#ifdef __NR_renameat2
                if (syscall(__NR_renameat2, AT_FDCWD, name.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE) == 0 ||
                    errno == EEXIST) {
                    published = true;
                } else if (errno != ENOSYS && errno != EINVAL) {
                    throw std::system_error(errno, std::generic_category(), "publish immutable training object");
                }
#endif
                if (!published) {
                    if (std::rename(name.c_str(), path.c_str()) != 0) {
                        throw std::system_error(errno, std::generic_category(), "publish immutable training object");
                    }
                }
            } else {
                throw std::system_error(errno, std::generic_category(), "publish immutable training object");
            }
#else
            throw std::system_error(errno, std::generic_category(), "publish immutable training object");
#endif
        }
        if (unlink(name.c_str()) != 0 && errno != ENOENT) {
            throw std::system_error(errno, std::generic_category(), "unlink temporary training object");
        }
        sync_file(path.parent_path(), O_RDONLY | O_DIRECTORY);
    } catch (...) {
        unlink(name.c_str());
        throw;
    }
}

void publish(const std::filesystem::path & path, std::string_view bytes) {
    publish(path, [&](const auto & temp) {
        std::ofstream output;
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.open(temp, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), bytes.size());
        output.close();
    });
}

} // namespace ppr::training_files
