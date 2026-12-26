#include "ppr/expert_source.hpp"
#include "ppr/runtime_config.hpp"
#include "ppr/startup_capacity.hpp"
#include "sha256_port.hpp"

#include "gguf.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <tuple>
#include <unistd.h>
#ifdef __APPLE__
#include <limits.h>
#endif
#include <unordered_set>
#include <utility>

namespace ppr {
namespace {

static_assert(sizeof(off_t) >= 8, "64-bit off_t required");

constexpr std::array<ExpertArchProfile, 2> kArchProfiles = {{
    {"qwen3moe", "qwen3moe", false},
    {"qwen3next", "qwen3next", true},
}};

bool env_flag_enabled(const char * name) {
    const char * value = std::getenv(name);
    if (!value || *value == '\0' || std::strcmp(value, "0") == 0) {
        return false;
    }
    if (std::strcmp(value, "1") == 0) {
        return true;
    }
    throw Error(Failure::invalid_group, std::string("invalid boolean env flag ") + name + " (expected 0 or 1)");
}

enum class DirectOpenMode : std::uint8_t {
    off = 0,
    strict = 1,
    auto_probe = 2,
};

IoDirectMode env_io_direct_mode_requested() {
    const char * value = std::getenv("PPR_DIRECT_IO");
    if (!value || *value == '\0') {
        value = std::getenv("PPR_IO_URING_DIRECT");
    }
    if (!value || *value == '\0' || std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0) {
        return IoDirectMode::off;
    }
    if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0) {
        return IoDirectMode::all;
    }
    if (std::strcmp(value, "prefill") == 0) {
        return IoDirectMode::prefill_only;
    }
    if (std::strcmp(value, "auto") == 0) {
        return IoDirectMode::auto_select;
    }
    throw Error(Failure::invalid_group,
                std::string("invalid PPR_DIRECT_IO/PPR_IO_URING_DIRECT='") + value +
                    "' (expected 0/off, 1/on, prefill, or auto)");
}

bool resolve_fadv_random() {
    if (const auto opts = active_local_or_server_explicit_options(); opts && opts->expert_fadv_random.has_value()) {
        return *opts->expert_fadv_random;
    }
    return env_flag_enabled("PPR_EXPERT_FADV_RANDOM");
}

bool resolve_fadv_dontneed() {
    if (const auto opts = active_local_or_server_explicit_options(); opts && opts->expert_fadv_dontneed.has_value()) {
        return *opts->expert_fadv_dontneed;
    }
    return env_flag_enabled("PPR_EXPERT_FADV_DONTNEED");
}

std::optional<IoDirectMode> resolve_explicit_direct_io_mode() {
    if (const auto opts = active_local_or_server_explicit_options(); opts && opts->io_uring_direct.has_value()) {
        return *opts->io_uring_direct;
    }
    const char * value = std::getenv("PPR_DIRECT_IO");
    if (!value || *value == '\0') {
        value = std::getenv("PPR_IO_URING_DIRECT");
    }
    if (!value || *value == '\0') {
        return std::nullopt;
    }
    return env_io_direct_mode_requested();
}

DirectOpenMode resolve_direct_open_mode(std::optional<IoDirectMode> explicit_requested) {
    DirectOpenMode mode = DirectOpenMode::off;
    if (!explicit_requested.has_value()) {
        // Unset by user: non-fatally probe O_DIRECT fd so HeteroExperts auto-preset
        // can engage O_DIRECT on true over-RAM Disk-Bound models (v0.6.4 Probe 3A),
        // while keeping ExpertSource::direct_io_mode() == off unless activated.
        mode = DirectOpenMode::auto_probe;
    } else {
        switch (*explicit_requested) {
            case IoDirectMode::off: mode = DirectOpenMode::off; break;
            case IoDirectMode::all:
            case IoDirectMode::prefill_only: mode = DirectOpenMode::strict; break;
            case IoDirectMode::auto_select: mode = DirectOpenMode::auto_probe; break;
        }
    }
    bool prefetch_direct = false;
    if (const auto opts = active_local_or_server_explicit_options(); opts && opts->prefetch_direct.has_value()) {
        prefetch_direct = *opts->prefetch_direct;
    } else {
        prefetch_direct = env_flag_enabled("PPR_PREFETCH_DIRECT");
    }
    if (prefetch_direct) {
        return DirectOpenMode::strict;
    }
    return mode;
}

class FileDescriptor {
public:
    FileDescriptor() = default;
    explicit FileDescriptor(int fd) : fd_(fd) {}
    ~FileDescriptor() { reset(); }
    FileDescriptor(FileDescriptor && other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    FileDescriptor & operator=(FileDescriptor && other) noexcept {
        if (this != &other) {
            reset();
            fd_ = std::exchange(other.fd_, -1);
        }
        return *this;
    }
    FileDescriptor(const FileDescriptor &) = delete;
    FileDescriptor & operator=(const FileDescriptor &) = delete;

    int get() const noexcept { return fd_; }
    int release() noexcept { return std::exchange(fd_, -1); }
    void reset(int fd = -1) noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = fd;
    }

private:
    int fd_ = -1;
};

struct OwnedShard {
    FileDescriptor fd;
    FileDescriptor direct_fd;
    FileIdentity identity{};
};

struct ReadResult {
    std::size_t bytes = 0;
    int error = 0;
};

ReadResult pread_all(int fd, void * destination, std::uint64_t offset, std::size_t bytes) {
    ReadResult result;
    auto * data = static_cast<unsigned char *>(destination);
    while (result.bytes < bytes) {
        constexpr std::size_t max_read = 0x7ffff000; // Linux read(2) limit
        const auto count = ::pread(fd, data + result.bytes,
                                   std::min(bytes - result.bytes, max_read),
                                   static_cast<off_t>(offset + result.bytes));
        if (count > 0) {
            result.bytes += static_cast<std::size_t>(count);
        } else if (count == 0) {
            break;
        } else if (errno != EINTR) {
            result.error = errno;
            break;
        }
    }
    return result;
}

struct ThreadDirectBounce {
    void * ptr = nullptr;
    std::size_t capacity = 0;
    std::size_t alignment = 0;

    ~ThreadDirectBounce() {
        std::free(ptr);
    }

    unsigned char * ensure(std::size_t bytes, std::size_t align) {
        if (bytes <= capacity && align <= alignment && ptr != nullptr) {
            return static_cast<unsigned char *>(ptr);
        }
        void * next = nullptr;
        const std::size_t alloc_bytes = ((bytes + align - 1) / align) * align;
        if (::posix_memalign(&next, align, std::max(alloc_bytes, align)) != 0 || next == nullptr) {
            return nullptr;
        }
        std::free(ptr);
        ptr = next;
        capacity = std::max(alloc_bytes, align);
        alignment = align;
        return static_cast<unsigned char *>(ptr);
    }
};

ReadResult pread_direct_aligned(int direct_fd, std::uint64_t page_size,
                                void * destination, std::uint64_t offset, std::size_t bytes) {
    const std::size_t align = std::max<std::size_t>(static_cast<std::size_t>(page_size), 4096);
    const std::uint64_t mask = static_cast<std::uint64_t>(align - 1);
    const std::uint64_t aligned_off = offset & ~mask;
    const std::size_t lead = static_cast<std::size_t>(offset - aligned_off);
    const std::size_t aligned_len = ((lead + bytes + align - 1) / align) * align;

    thread_local ThreadDirectBounce bounce;
    unsigned char * buf = bounce.ensure(aligned_len, align);
    if (!buf) {
        return {0, ENOMEM};
    }
    const auto raw = pread_all(direct_fd, buf, aligned_off, aligned_len);
    ReadResult out;
    out.error = raw.error;
    if (raw.bytes > lead) {
        out.bytes = std::min(raw.bytes - lead, bytes);
        if (out.bytes > 0) {
            std::memcpy(destination, buf + lead, out.bytes);
        }
    }
    return out;
}

FileIdentity get_identity(int fd) {
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int code = errno;
        throw Error(Failure::io, "fstat on model source failed", 0, code);
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        throw Error(Failure::invalid_metadata, "expected a regular GGUF file");
    }
#ifdef __APPLE__
    return {static_cast<std::uint64_t>(st.st_dev), static_cast<std::uint64_t>(st.st_ino),
            static_cast<std::uint64_t>(st.st_size),
            st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec,
            st.st_ctimespec.tv_sec, st.st_ctimespec.tv_nsec};
#else
    return {static_cast<std::uint64_t>(st.st_dev), static_cast<std::uint64_t>(st.st_ino),
            static_cast<std::uint64_t>(st.st_size),
            st.st_mtim.tv_sec, st.st_mtim.tv_nsec, st.st_ctim.tv_sec, st.st_ctim.tv_nsec};
#endif
}

struct MetadataReader {
    static constexpr std::size_t kBufSize = 65536;
    int fd;
    std::uint64_t size;
    int error = 0;
    std::array<unsigned char, kBufSize> buf{};
    std::uint64_t buf_start = 0;
    std::size_t buf_len = 0;
};

std::size_t read_metadata(void * userdata, void * output, std::uint64_t offset, std::size_t bytes) {
    auto & reader = *static_cast<MetadataReader *>(userdata);
    if (offset > reader.size || bytes > reader.size - offset) {
        return 0;
    }
    if (bytes == 0) {
        return 0;
    }
    auto * dst = static_cast<unsigned char *>(output);
    std::size_t remaining = bytes;
    std::uint64_t cur = offset;
    while (remaining > 0) {
        if (cur >= reader.buf_start && cur < reader.buf_start + reader.buf_len) {
            const std::size_t buf_off = static_cast<std::size_t>(cur - reader.buf_start);
            const std::size_t avail = reader.buf_len - buf_off;
            const std::size_t take = std::min(remaining, avail);
            std::memcpy(dst, reader.buf.data() + buf_off, take);
            dst += take;
            cur += take;
            remaining -= take;
            continue;
        }
        if (remaining >= MetadataReader::kBufSize) {
            const auto result = pread_all(reader.fd, dst, cur, remaining);
            if (result.error != 0) {
                reader.error = result.error;
            }
            cur += result.bytes;
            remaining -= result.bytes;
            return bytes - remaining;
        }
        const std::size_t to_read = static_cast<std::size_t>(
            std::min<std::uint64_t>(MetadataReader::kBufSize, reader.size - cur));
        const auto result = pread_all(reader.fd, reader.buf.data(), cur, to_read);
        if (result.error != 0) {
            reader.error = result.error;
        }
        reader.buf_start = cur;
        reader.buf_len = result.bytes;
        if (result.bytes == 0) {
            return bytes - remaining;
        }
    }
    return bytes;
}

using GgufPtr = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

GgufPtr parse_gguf_header(int fd, std::uint64_t file_size) {
    if (file_size == 0) {
        throw Error(Failure::invalid_metadata, "empty GGUF source");
    }
    MetadataReader reader{fd, file_size};
    GgufPtr gguf(gguf_init_from_callback(read_metadata, &reader, 0, file_size, {true, nullptr}),
                 gguf_free);
    if (reader.error != 0) {
        throw Error(Failure::io, "GGUF metadata read failed", 0, reader.error);
    }
    if (!gguf) {
        throw Error(Failure::invalid_metadata, "cannot parse GGUF metadata");
    }
    return gguf;
}

std::uint32_t metadata_u32(const gguf_context * gguf, const std::string & key) {
    const auto i = gguf_find_key(gguf, key.c_str());
    if (i < 0) {
        throw Error(Failure::invalid_metadata, "expected uint32 metadata " + key);
    }
    const auto t = gguf_get_kv_type(gguf, i);
    if (t == GGUF_TYPE_UINT32) {
        return gguf_get_val_u32(gguf, i);
    }
    if (t == GGUF_TYPE_INT32) {
        const std::int32_t v = gguf_get_val_i32(gguf, i);
        if (v < 0) {
            throw Error(Failure::invalid_metadata, "negative int32 metadata " + key);
        }
        return static_cast<std::uint32_t>(v);
    }
    throw Error(Failure::invalid_metadata, "expected uint32/int32 metadata " + key);
}

std::vector<std::uint32_t> metadata_u32_or_array_optional(const gguf_context * gguf,
                                                          const std::string & key,
                                                          std::size_t layer_count,
                                                          bool required) {
    const auto i = gguf_find_key(gguf, key.c_str());
    if (i < 0) {
        if (!required) {
            return std::vector<std::uint32_t>(layer_count, 0);
        }
        throw Error(Failure::invalid_metadata, "expected uint32 or uint32[] metadata " + key);
    }
    const auto t = gguf_get_kv_type(gguf, i);
    if (t == GGUF_TYPE_UINT32) {
        return std::vector<std::uint32_t>(layer_count, gguf_get_val_u32(gguf, i));
    }
    if (t == GGUF_TYPE_INT32) {
        const std::int32_t v = gguf_get_val_i32(gguf, i);
        if (v < 0) {
            throw Error(Failure::invalid_metadata, "negative int32 metadata " + key);
        }
        return std::vector<std::uint32_t>(layer_count, static_cast<std::uint32_t>(v));
    }
    if (t == GGUF_TYPE_ARRAY) {
        const auto at = gguf_get_arr_type(gguf, i);
        const auto n = gguf_get_arr_n(gguf, i);
        if (n < layer_count) {
            throw Error(Failure::invalid_metadata,
                        "metadata array " + key + " shorter than block_count (" +
                        std::to_string(n) + " < " + std::to_string(layer_count) + ")");
        }
        if (at == GGUF_TYPE_UINT32) {
            const auto * data = static_cast<const std::uint32_t *>(gguf_get_arr_data(gguf, i));
            return std::vector<std::uint32_t>(data, data + layer_count);
        }
        if (at == GGUF_TYPE_INT32) {
            const auto * data = static_cast<const std::int32_t *>(gguf_get_arr_data(gguf, i));
            std::vector<std::uint32_t> out(layer_count);
            for (std::size_t k = 0; k < layer_count; ++k) {
                if (data[k] < 0) {
                    throw Error(Failure::invalid_metadata, "negative int32[] metadata " + key);
                }
                out[k] = static_cast<std::uint32_t>(data[k]);
            }
            return out;
        }
    }
    throw Error(Failure::invalid_metadata, "expected uint32/int32 or array metadata " + key);
}

std::uint16_t read_split_count_meta(const gguf_context * gguf) {
    const auto key = gguf_find_key(gguf, "split.count");
    if (key < 0) {
        return 1;
    }
    if (gguf_get_kv_type(gguf, key) != GGUF_TYPE_UINT16) {
        throw Error(Failure::invalid_metadata, "expected uint16 metadata split.count");
    }
    const auto count = gguf_get_val_u16(gguf, key);
    if (count == 0) {
        throw Error(Failure::invalid_metadata, "invalid split.count == 0");
    }
    return count;
}

std::uint16_t read_split_no_meta(const gguf_context * gguf, std::uint16_t split_count) {
    const auto key = gguf_find_key(gguf, "split.no");
    if (key < 0) {
        if (split_count == 1) {
            return 0;
        }
        throw Error(Failure::invalid_metadata, "missing uint16 metadata split.no in multi-shard GGUF");
    }
    if (gguf_get_kv_type(gguf, key) != GGUF_TYPE_UINT16) {
        throw Error(Failure::invalid_metadata, "expected uint16 metadata split.no");
    }
    return gguf_get_val_u16(gguf, key);
}

bool read_optional_split_tensor_count(const gguf_context * gguf, std::uint64_t & out) {
    const auto key = gguf_find_key(gguf, "split.tensors.count");
    if (key < 0) {
        return false;
    }
    switch (gguf_get_kv_type(gguf, key)) {
        case GGUF_TYPE_INT32: {
            const auto v = gguf_get_val_i32(gguf, key);
            if (v < 0) {
                throw Error(Failure::invalid_metadata, "negative split.tensors.count");
            }
            out = static_cast<std::uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_UINT32:
            out = gguf_get_val_u32(gguf, key);
            return true;
        case GGUF_TYPE_INT64: {
            const auto v = gguf_get_val_i64(gguf, key);
            if (v < 0) {
                throw Error(Failure::invalid_metadata, "negative split.tensors.count");
            }
            out = static_cast<std::uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_UINT64:
            out = gguf_get_val_u64(gguf, key);
            return true;
        default:
            throw Error(Failure::invalid_metadata, "unexpected type for split.tensors.count");
    }
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    if (b > UINT64_MAX - a) {
        throw Error(Failure::invalid_metadata, "GGUF byte offset overflow");
    }
    return a + b;
}

std::string format_split_suffix(std::uint16_t index_1based, std::uint16_t split_count) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "-%05u-of-%05u.gguf",
                  static_cast<unsigned>(index_1based), static_cast<unsigned>(split_count));
    return std::string(buf);
}

std::vector<std::string> resolve_split_paths(const std::string & first_path, std::uint16_t split_count) {
    const std::string expected_suffix = format_split_suffix(1, split_count);
    if (first_path.size() <= expected_suffix.size() ||
        first_path.compare(first_path.size() - expected_suffix.size(),
                           expected_suffix.size(), expected_suffix) != 0) {
        throw Error(Failure::invalid_metadata,
                    "multi-shard GGUF path '" + first_path +
                    "' does not match standard " + expected_suffix +
                    " naming; pass explicit ordered shard paths");
    }
    const std::string prefix = first_path.substr(0, first_path.size() - expected_suffix.size());
    std::vector<std::string> paths;
    paths.reserve(split_count);
    for (std::uint16_t i = 1; i <= split_count; ++i) {
        paths.push_back(prefix + format_split_suffix(i, split_count));
    }
    return paths;
}

bool parse_blk_layer(std::string_view name, std::size_t & out_layer, std::string_view & out_rest) {
    if (name.size() <= 5 || name.compare(0, 4, "blk.") != 0) {
        return false;
    }
    const auto dot = name.find('.', 4);
    if (dot == std::string_view::npos || dot == 4) {
        return false;
    }
    std::size_t layer = 0;
    const auto parsed = std::from_chars(name.data() + 4, name.data() + dot, layer);
    if (parsed.ec != std::errc{} || parsed.ptr != name.data() + dot) {
        return false;
    }
    out_layer = layer;
    out_rest = name.substr(dot + 1);
    return true;
}

bool parse_expert_role_suffix(std::string_view rest, Role & out_role, bool & out_fused_gate_up) {
    out_fused_gate_up = false;
    if (rest == "ffn_gate_exps.weight") {
        out_role = Role::gate;
        return true;
    }
    if (rest == "ffn_gate_up_exps.weight") {
        out_role = Role::gate;
        out_fused_gate_up = true;
        return true;
    }
    if (rest == "ffn_up_exps.weight") {
        out_role = Role::up;
        return true;
    }
    if (rest == "ffn_down_exps.weight") {
        out_role = Role::down;
        return true;
    }
    return false;
}

bool is_host_lookup_table_tensor_name(std::string_view name) noexcept {
    return name.find("per_layer_token_embd") != std::string_view::npos ||
           name.find("ple_embd") != std::string_view::npos ||
           name.find("engram") != std::string_view::npos;
}

bool is_shared_expert_suffix(std::string_view rest) {
    return rest.find("ffn_") == 0 && rest.find("_shexp") != std::string_view::npos;
}

bool is_expert_bias_suffix(std::string_view rest) {
    return rest == "ffn_gate_exps.bias" ||
           rest == "ffn_up_exps.bias" ||
           rest == "ffn_down_exps.bias" ||
           rest == "ffn_gate_up_exps.bias";
}

// Returns 0=gate, 1=up, 2=down, 3=gate_up, or -1 if not an expert scale suffix.
int parse_expert_scale_suffix(std::string_view rest, ScaleKind & out_kind) {
    if (rest == "ffn_gate_exps.scale")          { out_kind = ScaleKind::weight; return 0; }
    if (rest == "ffn_up_exps.scale")            { out_kind = ScaleKind::weight; return 1; }
    if (rest == "ffn_down_exps.scale")          { out_kind = ScaleKind::weight; return 2; }
    if (rest == "ffn_gate_up_exps.scale")       { out_kind = ScaleKind::weight; return 3; }
    if (rest == "ffn_gate_exps.input_scale")    { out_kind = ScaleKind::input;  return 0; }
    if (rest == "ffn_up_exps.input_scale")      { out_kind = ScaleKind::input;  return 1; }
    if (rest == "ffn_down_exps.input_scale")    { out_kind = ScaleKind::input;  return 2; }
    if (rest == "ffn_gate_up_exps.input_scale") { out_kind = ScaleKind::input;  return 3; }
    return -1;
}

bool is_unsupported_expert_aux_suffix(std::string_view rest) {
    constexpr std::string_view prefixes[] = {
        "ffn_gate_exps.",
        "ffn_up_exps.",
        "ffn_down_exps.",
        "ffn_gate_up_exps.",
    };
    for (const auto prefix : prefixes) {
        if (rest.size() > prefix.size() && rest.substr(0, prefix.size()) == prefix) {
            const auto tail = rest.substr(prefix.size());
            return tail != "weight" && tail != "bias";
        }
    }
    constexpr std::string_view unsupported_prefixes[] = {
        "ffn_norm_exps.",
        "ffn_gate_chexps.",
        "ffn_up_chexps.",
        "ffn_down_chexps.",
        "ffn_gate_up_chexps.",
    };
    for (const auto prefix : unsupported_prefixes) {
        if (rest.size() >= prefix.size() && rest.substr(0, prefix.size()) == prefix) {
            return true;
        }
    }
    return false;
}

int open_direct_clone(int base_fd, DirectOpenMode mode) {
    if (mode == DirectOpenMode::off) {
        return -1;
    }
    const bool strict = (mode == DirectOpenMode::strict);
#if defined(__linux__) && defined(O_DIRECT)
    struct stat orig_st{};
    if (::fstat(base_fd, &orig_st) != 0) {
        if (!strict) {
            return -1;
        }
        throw Error(Failure::io, "fstat on base model fd failed before O_DIRECT reopen", 0, errno);
    }
    const std::string proc_path = "/proc/self/fd/" + std::to_string(base_fd);
    const int direct = ::open(proc_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (direct < 0) {
        if (!strict) {
            return -1;
        }
        const int code = errno;
        const Failure kind =
            (code == EINVAL || code == ENOTSUP || code == EPERM || code == EACCES)
                ? Failure::unsupported
                : Failure::io;
        throw Error(kind, "cannot reopen O_DIRECT expert file handle via /proc/self/fd", 0, code);
    }
    FileDescriptor guard(direct);
    struct stat new_st{};
    if (::fstat(direct, &new_st) != 0) {
        if (!strict) {
            return -1;
        }
        throw Error(Failure::io, "fstat on O_DIRECT expert fd failed", 0, errno);
    }
    if (new_st.st_dev != orig_st.st_dev || new_st.st_ino != orig_st.st_ino) {
        throw Error(Failure::source_changed, "O_DIRECT expert fd identity does not match model fd");
    }
    if (!strict && orig_st.st_size > 0) {
        // Verify O_DIRECT read actually succeeds on this FS/sandbox (e.g. FUSE/SAF/overlayfs).
        const long ps = ::sysconf(_SC_PAGESIZE);
        const std::size_t align = (ps > 0) ? std::max<std::size_t>(static_cast<std::size_t>(ps), 4096) : 4096;
        void * probe_buf = nullptr;
        if (::posix_memalign(&probe_buf, align, align) != 0 || !probe_buf) {
            return -1;
        }
        const ssize_t rc = ::pread(direct, probe_buf, align, 0);
        std::free(probe_buf);
        if (rc <= 0) {
            return -1;
        }
    }
    return guard.release();
#elif defined(__APPLE__) && defined(F_NOCACHE)
    struct stat orig_st{};
    if (::fstat(base_fd, &orig_st) != 0) {
        if (!strict) {
            return -1;
        }
        throw Error(Failure::io, "fstat on base model fd failed before F_NOCACHE reopen", 0, errno);
    }
    char pathbuf[PATH_MAX]{};
    if (::fcntl(base_fd, F_GETPATH, pathbuf) != 0 || pathbuf[0] == '\0') {
        if (!strict) {
            return -1;
        }
        throw Error(Failure::io, "fcntl(F_GETPATH) failed before F_NOCACHE reopen", 0, errno);
    }
    const int direct = ::open(pathbuf, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (direct < 0) {
        if (!strict) {
            return -1;
        }
        throw Error(Failure::io, "cannot reopen F_NOCACHE expert file handle on macOS", 0, errno);
    }
    FileDescriptor guard(direct);
    struct stat new_st{};
    if (::fstat(direct, &new_st) != 0) {
        if (!strict) {
            return -1;
        }
        throw Error(Failure::io, "fstat on F_NOCACHE expert fd failed", 0, errno);
    }
    if (!S_ISREG(new_st.st_mode) || new_st.st_dev != orig_st.st_dev || new_st.st_ino != orig_st.st_ino) {
        throw Error(Failure::source_changed, "F_NOCACHE expert fd identity does not match model fd");
    }
    const int dflags = ::fcntl(direct, F_GETFL);
    if (dflags >= 0 && (dflags & O_NONBLOCK)) {
        (void) ::fcntl(direct, F_SETFL, dflags & ~O_NONBLOCK);
    }
    if (::fcntl(direct, F_NOCACHE, 1) != 0) {
        if (!strict) {
            return -1;
        }
        const int code = errno;
        const Failure kind = (code == EINVAL || code == ENOTSUP || code == EPERM)
            ? Failure::unsupported
            : Failure::io;
        throw Error(kind, "fcntl(F_NOCACHE, 1) failed on macOS expert fd", 0, code);
    }
#ifdef F_RDAHEAD
    (void) ::fcntl(direct, F_RDAHEAD, 0);
#endif
    if (!strict && orig_st.st_size > 0) {
        const long ps = ::sysconf(_SC_PAGESIZE);
        const std::size_t align = (ps > 0) ? std::max<std::size_t>(static_cast<std::size_t>(ps), 4096) : 4096;
        void * probe_buf = nullptr;
        if (::posix_memalign(&probe_buf, align, align) != 0 || !probe_buf) {
            return -1;
        }
        const std::size_t probe_len = std::min<std::size_t>(align, static_cast<std::size_t>(orig_st.st_size));
        const ssize_t rc = ::pread(direct, probe_buf, probe_len, 0);
        std::free(probe_buf);
        if (rc <= 0) {
            return -1;
        }
    }
    return guard.release();
#else
    (void) base_fd;
    if (!strict) {
        return -1;
    }
    throw Error(Failure::unsupported, "O_DIRECT / F_NOCACHE expert handles are not supported on this platform");
#endif
}

OwnedShard open_shard_path(const char * path, bool fadv_random, DirectOpenMode direct_mode) {
    if (!path || *path == '\0') {
        throw Error(Failure::invalid_metadata, "empty model source path");
    }
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        throw Error(Failure::io, std::string("cannot open model source ") + path, 0, errno);
    }
    OwnedShard shard;
    shard.fd.reset(fd);
    if (fadv_random) {
#ifdef POSIX_FADV_RANDOM
        const int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        if (rc != 0) {
            throw Error(Failure::io, "posix_fadvise(POSIX_FADV_RANDOM) failed", 0, rc);
        }
#elif defined(__APPLE__) && defined(F_RDAHEAD)
        if (::fcntl(fd, F_RDAHEAD, 0) != 0) {
            throw Error(Failure::io, "fcntl(F_RDAHEAD, 0) failed", 0, errno);
        }
#endif
    }
    if (direct_mode != DirectOpenMode::off) {
        shard.direct_fd.reset(open_direct_clone(fd, direct_mode));
    }
    shard.identity = get_identity(fd);
    return shard;
}

OwnedShard open_shard_file(FILE * file, bool fadv_random, DirectOpenMode direct_mode) {
    if (!file || ::ftello(file) != 0) {
        throw Error(Failure::unsupported, "expected GGUF starting at file offset zero");
    }
    const int original = ::fileno(file);
    const int flags = ::fcntl(original, F_GETFL);
    if (flags < 0) {
        throw Error(Failure::io, "cannot inspect model file handle", 0, errno);
    }
    if ((flags & O_ACCMODE) != O_RDONLY) {
        throw Error(Failure::unsupported, "model source handle must be read-only");
    }
    OwnedShard shard;
    if (fadv_random) {
        struct stat orig_st{};
        if (::fstat(original, &orig_st) != 0) {
            throw Error(Failure::io, "fstat on original model fd failed", 0, errno);
        }
#ifdef __APPLE__
        char pathbuf[PATH_MAX]{};
        if (::fcntl(original, F_GETPATH, pathbuf) != 0 || pathbuf[0] == '\0') {
            throw Error(Failure::io, "cannot resolve model file path via F_GETPATH", 0, errno);
        }
        const int fd = ::open(pathbuf, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) {
            throw Error(Failure::io, "cannot reopen independent expert file handle on macOS", 0, errno);
        }
#else
        const std::string proc_path = "/proc/self/fd/" + std::to_string(original);
        const int fd = ::open(proc_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw Error(Failure::io, "cannot reopen independent expert file handle via /proc/self/fd", 0, errno);
        }
#endif
        shard.fd.reset(fd);
        struct stat new_st{};
        if (::fstat(fd, &new_st) != 0) {
            throw Error(Failure::io, "fstat on reopened expert fd failed", 0, errno);
        }
        if (!S_ISREG(new_st.st_mode) || new_st.st_dev != orig_st.st_dev || new_st.st_ino != orig_st.st_ino) {
            throw Error(Failure::source_changed, "reopened expert fd identity does not match original model fd");
        }
#ifdef __APPLE__
        const int rflags = ::fcntl(fd, F_GETFL);
        if (rflags >= 0 && (rflags & O_NONBLOCK)) {
            (void) ::fcntl(fd, F_SETFL, rflags & ~O_NONBLOCK);
        }
#endif
#ifdef POSIX_FADV_RANDOM
        const int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        if (rc != 0) {
            throw Error(Failure::io, "posix_fadvise(POSIX_FADV_RANDOM) failed", 0, rc);
        }
#elif defined(__APPLE__) && defined(F_RDAHEAD)
        if (::fcntl(fd, F_RDAHEAD, 0) != 0) {
            throw Error(Failure::io, "fcntl(F_RDAHEAD, 0) failed", 0, errno);
        }
#endif
    } else {
        const int fd = ::fcntl(original, F_DUPFD_CLOEXEC, 0);
        if (fd < 0) {
            throw Error(Failure::io, "cannot duplicate model file handle", 0, errno);
        }
        shard.fd.reset(fd);
    }
    if (direct_mode != DirectOpenMode::off) {
        shard.direct_fd.reset(open_direct_clone(shard.fd.get(), direct_mode));
    }
    shard.identity = get_identity(shard.fd.get());
    return shard;
}

} // namespace

const ExpertArchProfile * find_expert_arch_profile(std::string_view architecture) noexcept {
    for (const auto & profile : kArchProfiles) {
        if (profile.name == architecture) {
            return &profile;
        }
    }
    return nullptr;
}

const char * role_name(Role role) {
    switch (role) {
        case Role::gate: return "gate";
        case Role::up: return "up";
        case Role::down: return "down";
    }
    throw Error(Failure::out_of_range, "invalid expert role");
}

const char * expert_layout_name(ExpertLayout layout) noexcept {
    switch (layout) {
        case ExpertLayout::none: return "none";
        case ExpertLayout::split_3role: return "split_3role";
        case ExpertLayout::fused_gate_up_2role: return "fused_gate_up_2role";
        case ExpertLayout::ungated_2role: return "ungated_2role";
    }
    return "unknown";
}

const char * failure_name(Failure failure) {
    switch (failure) {
        case Failure::unsupported: return "unsupported";
        case Failure::invalid_metadata: return "invalid_metadata";
        case Failure::out_of_range: return "out_of_range";
        case Failure::io: return "io";
        case Failure::short_read: return "short_read";
        case Failure::source_changed: return "source_changed";
        case Failure::invalid_payload: return "invalid_payload";
        case Failure::insufficient_budget: return "insufficient_budget";
        case Failure::allocation: return "allocation";
        case Failure::busy: return "busy";
        case Failure::invalid_group: return "invalid_group";
        case Failure::compute: return "compute";
    }
    return "unknown";
}

Error::Error(Failure kind, const std::string & message, std::size_t bytes,
             int code, std::uint64_t file_offset)
    : std::runtime_error(message + (code != 0 ? ": " + std::system_category().message(code) : "")),
      failure(kind), bytes_read(bytes), system_error(code), offset(file_offset) {}

bool FileIdentity::operator==(const FileIdentity & other) const {
    return std::tie(device, inode, size, mtime_s, mtime_ns, ctime_s, ctime_ns) ==
           std::tie(other.device, other.inode, other.size, other.mtime_s, other.mtime_ns,
                    other.ctime_s, other.ctime_ns);
}

std::shared_ptr<const ExpertSource> ExpertSource::open(const char * path) {
    const bool fadv_random = resolve_fadv_random();
    const auto explicit_direct = resolve_explicit_direct_io_mode();
    const IoDirectMode requested_direct = explicit_direct.value_or(IoDirectMode::off);
    const DirectOpenMode direct_mode = resolve_direct_open_mode(explicit_direct);

    std::vector<OwnedShard> owned;
    owned.push_back(open_shard_path(path, fadv_random, direct_mode));

    // Peek shard 0 split.count to auto-discover standard sibling shards when split.count > 1.
    const auto gguf0 = parse_gguf_header(owned[0].fd.get(), owned[0].identity.size);
    const std::uint16_t split_count = read_split_count_meta(gguf0.get());
    if (split_count > 1) {
        const std::uint16_t split_no = read_split_no_meta(gguf0.get(), split_count);
        if (split_no != 0) {
            throw Error(Failure::invalid_metadata,
                        "multi-shard GGUF must be opened with the first shard (split.no == 0)");
        }
        const auto paths = resolve_split_paths(path, split_count);
        owned.reserve(split_count);
        for (std::size_t s = 1; s < paths.size(); ++s) {
            owned.push_back(open_shard_path(paths[s].c_str(), fadv_random, direct_mode));
        }
    }

    std::vector<ShardHandle> handles;
    handles.reserve(owned.size());
    for (auto & s : owned) {
        handles.push_back({s.fd.release(), s.direct_fd.release(), s.identity});
    }
    return std::unique_ptr<ExpertSource>(new ExpertSource(
        std::move(handles), fadv_random, requested_direct, gguf0.get(),
        path ? std::string(path) : std::string{},
        direct_mode != DirectOpenMode::off));
}

std::shared_ptr<const ExpertSource> ExpertSource::open(const std::vector<std::string> & paths) {
    if (paths.empty()) {
        throw Error(Failure::invalid_metadata, "expected at least one GGUF shard path");
    }
    if (paths.size() == 1) {
        return open(paths[0].c_str());
    }
    const bool fadv_random = resolve_fadv_random();
    const auto explicit_direct = resolve_explicit_direct_io_mode();
    const IoDirectMode requested_direct = explicit_direct.value_or(IoDirectMode::off);
    const DirectOpenMode direct_mode = resolve_direct_open_mode(explicit_direct);
    std::vector<OwnedShard> owned;
    owned.reserve(paths.size());
    for (const auto & p : paths) {
        owned.push_back(open_shard_path(p.c_str(), fadv_random, direct_mode));
    }
    std::vector<ShardHandle> handles;
    handles.reserve(owned.size());
    for (auto & s : owned) {
        handles.push_back({s.fd.release(), s.direct_fd.release(), s.identity});
    }
    return std::unique_ptr<ExpertSource>(new ExpertSource(
        std::move(handles), fadv_random, requested_direct, nullptr, paths[0],
        direct_mode != DirectOpenMode::off));
}

std::shared_ptr<const ExpertSource> ExpertSource::open(FILE * file) {
    return open(std::vector<FILE *>{file});
}

std::shared_ptr<const ExpertSource> ExpertSource::open(const std::vector<FILE *> & files) {
    if (files.empty()) {
        throw Error(Failure::invalid_metadata, "expected at least one GGUF FILE* handle");
    }
    const bool fadv_random = resolve_fadv_random();
    const auto explicit_direct = resolve_explicit_direct_io_mode();
    const IoDirectMode requested_direct = explicit_direct.value_or(IoDirectMode::off);
    const DirectOpenMode direct_mode = resolve_direct_open_mode(explicit_direct);
    std::vector<OwnedShard> owned;
    owned.reserve(files.size());
    for (FILE * f : files) {
        owned.push_back(open_shard_file(f, fadv_random, direct_mode));
    }
    std::vector<ShardHandle> handles;
    handles.reserve(owned.size());
    for (auto & s : owned) {
        handles.push_back({s.fd.release(), s.direct_fd.release(), s.identity});
    }
    return std::unique_ptr<ExpertSource>(new ExpertSource(
        std::move(handles), fadv_random, requested_direct, nullptr, {},
        direct_mode != DirectOpenMode::off));
}

std::shared_ptr<const ExpertSource> ExpertSource::open_metadata_only(const std::vector<std::string> & paths) {
    if (paths.empty()) {
        throw Error(Failure::invalid_metadata, "expected at least one GGUF shard path");
    }
    std::vector<OwnedShard> owned;
    owned.reserve(paths.size());
    for (const auto & p : paths) {
        owned.push_back(open_shard_path(p.c_str(), /*fadv_random=*/false, DirectOpenMode::off));
    }
    std::vector<ShardHandle> handles;
    handles.reserve(owned.size());
    for (auto & s : owned) {
        handles.push_back({s.fd.release(), s.direct_fd.release(), s.identity});
    }
    return std::unique_ptr<ExpertSource>(new ExpertSource(
        std::move(handles), /*fadv_random_applied=*/false, IoDirectMode::off,
        nullptr, paths[0], /*allow_aos_direct_probe=*/false, /*probe_sidecar=*/false));
}

std::shared_ptr<const ExpertSource> ExpertSource::open_with_aos_sidecar_path(
    const ExpertSource & base,
    const std::string & sidecar_path,
    bool allow_direct_probe) {
    if (sidecar_path.empty() || base.shards_.empty()) {
        return nullptr;
    }
    std::vector<ShardHandle> dup_shards;
    dup_shards.reserve(base.shards_.size());
    auto close_all = [&]() noexcept {
        for (auto & sh : dup_shards) {
            if (sh.direct_fd >= 0) {
                ::close(sh.direct_fd);
                sh.direct_fd = -1;
            }
            if (sh.fd >= 0) {
                ::close(sh.fd);
                sh.fd = -1;
            }
        }
        dup_shards.clear();
    };
    try {
        for (const auto & src_sh : base.shards_) {
            ShardHandle sh{};
            sh.identity = src_sh.identity;
            sh.fd = ::fcntl(src_sh.fd, F_DUPFD_CLOEXEC, 0);
            if (sh.fd < 0) {
                close_all();
                return nullptr;
            }
            if (src_sh.direct_fd >= 0) {
                sh.direct_fd = ::fcntl(src_sh.direct_fd, F_DUPFD_CLOEXEC, 0);
                if (sh.direct_fd < 0) {
                    ::close(sh.fd);
                    close_all();
                    return nullptr;
                }
            }
            dup_shards.push_back(sh);
        }
        std::shared_ptr<ExpertSource> cloned(
            new ExpertSource(base, std::move(dup_shards), sidecar_path, allow_direct_probe));
        if (!cloned->has_aos_cache()) {
            return nullptr;
        }
        return cloned;
    } catch (...) {
        close_all();
        return nullptr;
    }
}

ExpertSource::ExpertSource(const ExpertSource & base,
                           std::vector<ShardHandle> dup_shards,
                           const std::string & sidecar_path,
                           bool allow_direct_probe)
    : model_path_(base.model_path_),
      shards_(std::move(dup_shards)),
      architecture_(base.architecture_),
      has_shared_expert_(base.has_shared_expert_),
      has_expert_bias_(base.has_expert_bias_),
      has_expert_scale_(base.has_expert_scale_),
      has_expert_input_scale_(base.has_expert_input_scale_),
      has_scaled_quant_experts_(base.has_scaled_quant_experts_),
      expert_scale_bytes_(base.expert_scale_bytes_),
      role_prec_a4_disabled_(base.role_prec_a4_disabled_),
      layer_scales_(base.layer_scales_),
      layer_scale_values_(base.layer_scale_values_),
      page_size_(base.page_size_),
      fadv_random_applied_(base.fadv_random_applied_),
      fadv_dontneed_enabled_(base.fadv_dontneed_enabled_),
      direct_io_mode_(base.direct_io_mode_),
      kv_head_dim_k_(base.kv_head_dim_k_),
      kv_head_dim_v_(base.kv_head_dim_v_),
      layer_kv_heads_(base.layer_kv_heads_),
      experts_(base.experts_),
      top_k_(base.top_k_),
      moe_layer_count_(base.moe_layer_count_),
      embedding_length_(base.embedding_length_),
      expert_ffn_length_(base.expert_ffn_length_),
      tensor_count_(base.tensor_count_),
      expert_bytes_(base.expert_bytes_),
      resident_tensor_bytes_(base.resident_tensor_bytes_),
      gpu_resident_non_expert_bytes_(base.gpu_resident_non_expert_bytes_),
      host_lookup_table_bytes_(base.host_lookup_table_bytes_),
      nextn_mtp_tensor_bytes_(base.nextn_mtp_tensor_bytes_),
      shared_expert_bytes_(base.shared_expert_bytes_),
      router_bytes_(base.router_bytes_),
      mapped_weight_window_(base.mapped_weight_window_),
      layer_layouts_(base.layer_layouts_),
      layer_ffn_lengths_(base.layer_ffn_lengths_),
      layer_top_ks_(base.layer_top_ks_),
      layer_experts_(base.layer_experts_),
      layers_(base.layers_) {
    (void) try_load_aos_sidecar_file(
        sidecar_path, /*explicit_mode=*/true, allow_direct_probe,
        /*quiet_enoent=*/false, "auto_packed");
}

ExpertSource::ExpertSource(std::vector<ShardHandle> shards, bool fadv_random_applied,
                           IoDirectMode requested_direct_mode,
                           const ::gguf_context * pre_parsed_shard0,
                           std::string model_path,
                           bool allow_aos_direct_probe,
                           bool probe_sidecar)
    : model_path_(std::move(model_path)),
      shards_(std::move(shards)),
      fadv_random_applied_(fadv_random_applied),
      fadv_dontneed_enabled_(resolve_fadv_dontneed()),
      direct_io_mode_(requested_direct_mode) {
    if (!has_direct_io()) {
        direct_io_mode_ = IoDirectMode::off;
    }
    try {
        if (shards_.empty()) {
            throw Error(Failure::invalid_metadata, "ExpertSource requires at least one shard");
        }
        fstat_calls_.store(shards_.size(), std::memory_order_relaxed);
        const long ps = ::sysconf(_SC_PAGESIZE);
        if (ps <= 0 || (static_cast<std::uint64_t>(ps) & (static_cast<std::uint64_t>(ps) - 1)) != 0) {
            throw Error(Failure::unsupported, "invalid system page size");
        }
        page_size_ = static_cast<std::uint64_t>(ps);

        // Reject duplicate shard files (same device + inode).
        for (std::size_t i = 0; i < shards_.size(); ++i) {
            if (shards_[i].identity.size == 0) {
                throw Error(Failure::invalid_metadata, "empty GGUF shard " + std::to_string(i));
            }
            for (std::size_t j = i + 1; j < shards_.size(); ++j) {
                if (shards_[i].identity.device == shards_[j].identity.device &&
                    shards_[i].identity.inode == shards_[j].identity.inode) {
                    throw Error(Failure::invalid_metadata,
                                "duplicate GGUF shard file at indices " + std::to_string(i) +
                                " and " + std::to_string(j));
                }
            }
        }

        // Parse shard 0 metadata (reusing caller-parsed shard 0 when available) and validate architecture + split count.
        std::vector<GgufPtr> owned_ggufs;
        std::vector<const gguf_context *> metas;
        owned_ggufs.reserve(shards_.size());
        metas.reserve(shards_.size());
        if (pre_parsed_shard0 != nullptr) {
            metas.push_back(pre_parsed_shard0);
        } else {
            owned_ggufs.push_back(parse_gguf_header(shards_[0].fd, shards_[0].identity.size));
            metas.push_back(owned_ggufs.back().get());
        }
        const auto * meta0 = metas[0];

        const auto arch_key = gguf_find_key(meta0, "general.architecture");
        if (arch_key < 0 || gguf_get_kv_type(meta0, arch_key) != GGUF_TYPE_STRING) {
            throw Error(Failure::unsupported, "missing string general.architecture");
        }
        const std::string_view arch_sv(gguf_get_val_str(meta0, arch_key));
        if (arch_sv.empty()) {
            throw Error(Failure::unsupported, "empty general.architecture");
        }
        architecture_ = std::string(arch_sv);
        const ExpertArchProfile * profile = find_expert_arch_profile(arch_sv);
        has_shared_expert_ = profile ? profile->has_shared_expert : false;
        has_expert_bias_ = false;

        const std::uint16_t split_count = read_split_count_meta(meta0);
        if (shards_.size() != split_count) {
            throw Error(split_count > 1 && shards_.size() == 1 ? Failure::unsupported : Failure::invalid_metadata,
                        "expected " + std::to_string(split_count) + " GGUF shards, got " +
                        std::to_string(shards_.size()));
        }
        const std::uint16_t split_no0 = read_split_no_meta(meta0, split_count);
        if (split_no0 != 0) {
            throw Error(Failure::invalid_metadata, "first GGUF shard must have split.no == 0");
        }
        std::uint64_t expected_split_tensors = 0;
        const bool has_split_tensor_count = read_optional_split_tensor_count(meta0, expected_split_tensors);

        for (std::size_t s = 1; s < shards_.size(); ++s) {
            owned_ggufs.push_back(parse_gguf_header(shards_[s].fd, shards_[s].identity.size));
            const auto * meta = owned_ggufs.back().get();
            metas.push_back(meta);
            const std::uint16_t sc = read_split_count_meta(meta);
            const std::uint16_t sn = read_split_no_meta(meta, sc);
            if (sc != split_count || sn != static_cast<std::uint16_t>(s)) {
                throw Error(Failure::invalid_metadata,
                            "mismatched GGUF shard header at index " + std::to_string(s) +
                            " (split.no=" + std::to_string(sn) + ", split.count=" + std::to_string(sc) + ")");
            }
        }

        const std::string prefix(profile ? profile->key_prefix : arch_sv);
        const auto block_count = metadata_u32(meta0, prefix + ".block_count");
        if (block_count == 0) {
            throw Error(Failure::invalid_metadata, "invalid block_count == 0 for " + architecture_);
        }
        std::uint32_t nextn_layers = 0;
        const std::string nextn_key = prefix + ".nextn_predict_layers";
        if (gguf_find_key(meta0, nextn_key.c_str()) >= 0) {
            nextn_layers = metadata_u32(meta0, nextn_key);
        }
        if (nextn_layers >= block_count) {
            throw Error(Failure::invalid_metadata,
                        "invalid nextn_predict_layers >= block_count for " + architecture_);
        }
        if (nextn_layers > 0 && (architecture_ == "deepseek4" || architecture_ == "deepseek41")) {
            // Mirrors llama_model_deepseek4::load_arch_hparams: trunk-only GGUF resets n_layer_nextn to 0.
            const std::string mtp_probe =
                "blk." + std::to_string(block_count - nextn_layers) + ".nextn.eh_proj.weight";
            bool has_mtp_tensor = false;
            for (const auto * g : metas) {
                if (gguf_find_tensor(g, mtp_probe.c_str()) >= 0) {
                    has_mtp_tensor = true;
                    break;
                }
            }
            if (!has_mtp_tensor) {
                nextn_layers = 0;
            }
        }
        const auto layer_count = block_count - nextn_layers;
        if (gguf_find_key(meta0, (prefix + ".expert_count").c_str()) < 0) {
            throw Error(Failure::unsupported, "model architecture '" + architecture_ + "' has no expert_count (not MoE)");
        }
        experts_ = metadata_u32(meta0, prefix + ".expert_count");
        const auto top_k_arr = metadata_u32_or_array_optional(meta0, prefix + ".expert_used_count", layer_count, true);
        embedding_length_ = metadata_u32(meta0, prefix + ".embedding_length");
        layer_ffn_lengths_ = metadata_u32_or_array_optional(meta0, prefix + ".expert_feed_forward_length", layer_count, false);
        layer_top_ks_.resize(layer_count);
        layer_experts_.assign(layer_count, 0);
        top_k_ = 0;
        expert_ffn_length_ = 0;
        for (std::size_t l = 0; l < layer_count; ++l) {
            layer_top_ks_[l] = top_k_arr[l];
            top_k_ = std::max(top_k_, layer_top_ks_[l]);
            if (expert_ffn_length_ == 0 && layer_ffn_lengths_[l] > 0) {
                expert_ffn_length_ = layer_ffn_lengths_[l];
            }
        }

        // Parse optional attention KV geometry for early n_ctx KV cache estimation (EnvClass Type A/C).
        {
            const auto n_head_arr = metadata_u32_or_array_optional(meta0, prefix + ".attention.head_count", layer_count, false);
            auto n_head_kv_arr = metadata_u32_or_array_optional(meta0, prefix + ".attention.head_count_kv", layer_count, false);
            bool any_kv_heads = false;
            for (const auto h : n_head_kv_arr) {
                if (h > 0) {
                    any_kv_heads = true;
                    break;
                }
            }
            if (!any_kv_heads) {
                n_head_kv_arr = n_head_arr;
            }
            layer_kv_heads_ = std::move(n_head_kv_arr);
            std::uint32_t max_head = 0;
            for (const auto h : n_head_arr) {
                max_head = std::max(max_head, h);
            }
            const std::uint32_t default_head_dim =
                (max_head > 0 && embedding_length_ >= max_head) ? (embedding_length_ / max_head) : 0;
            const auto key_len_arr = metadata_u32_or_array_optional(meta0, prefix + ".attention.key_length", 1, false);
            const auto val_len_arr = metadata_u32_or_array_optional(meta0, prefix + ".attention.value_length", 1, false);
            kv_head_dim_k_ = (!key_len_arr.empty() && key_len_arr[0] > 0) ? key_len_arr[0] : default_head_dim;
            kv_head_dim_v_ = (!val_len_arr.empty() && val_len_arr[0] > 0) ? val_len_arr[0] : kv_head_dim_k_;
        }

        tensor_count_ = 0;
        for (const auto * g : metas) {
            tensor_count_ = checked_add(tensor_count_, static_cast<std::uint64_t>(gguf_get_n_tensors(g)));
        }

        role_prec_a4_disabled_.assign(layer_count, {false, false, false});
        {
            const std::int64_t name_kid = gguf_find_key(meta0, "general.tensor_extra.name");
            const std::int64_t a4_kid = gguf_find_key(meta0, "general.tensor_extra.prec_a4");
            if (name_kid >= 0 && a4_kid >= 0 &&
                gguf_get_kv_type(meta0, name_kid) == GGUF_TYPE_ARRAY &&
                gguf_get_arr_type(meta0, name_kid) == GGUF_TYPE_STRING &&
                gguf_get_kv_type(meta0, a4_kid) == GGUF_TYPE_ARRAY &&
                gguf_get_arr_type(meta0, a4_kid) == GGUF_TYPE_BOOL) {
                const std::size_t n_names = gguf_get_arr_n(meta0, name_kid);
                const std::size_t n_vals = gguf_get_arr_n(meta0, a4_kid);
                if (n_names == n_vals) {
                    const auto * vals = static_cast<const std::int8_t *>(gguf_get_arr_data(meta0, a4_kid));
                    for (std::size_t i = 0; i < n_names; ++i) {
                        if (vals[i] != 0) {
                            continue;
                        }
                        const char * tname = gguf_get_arr_str(meta0, name_kid, i);
                        if (!tname) {
                            continue;
                        }
                        std::size_t blk_layer = 0;
                        std::string_view blk_rest;
                        Role role = Role::gate;
                        bool fused_gate_up = false;
                        if (parse_blk_layer(tname, blk_layer, blk_rest) &&
                            blk_layer < layer_count &&
                            parse_expert_role_suffix(blk_rest, role, fused_gate_up)) {
                            role_prec_a4_disabled_[blk_layer][static_cast<std::size_t>(role)] = true;
                        }
                    }
                }
            }
        }
        if (has_split_tensor_count && tensor_count_ != expected_split_tensors) {
            throw Error(Failure::invalid_metadata,
                        "combined GGUF shard tensor count (" + std::to_string(tensor_count_) +
                        ") does not match split.tensors.count (" + std::to_string(expected_split_tensors) + ")");
        }
        if (experts_ == 0 || top_k_ == 0 || top_k_ > experts_ || experts_ > INT32_MAX ||
            embedding_length_ == 0) {
            throw Error(Failure::invalid_metadata, "invalid MoE dimensions for " + architecture_);
        }

        layers_.resize(layer_count);
        layer_layouts_.assign(layer_count, ExpertLayout::none);
        struct ScaleDim {
            std::int64_t ne0 = 0;
            std::int64_t ne1 = 0;
            std::uint64_t offset = 0;
            std::size_t bytes = 0;
            std::uint32_t shard = 0;
            bool present = false;
        };
        std::vector<std::array<bool, 3>> role_found(layer_count, {false, false, false});
        std::vector<std::array<std::int64_t, 3>> role_ne2(layer_count, {0, 0, 0});
        std::vector<bool> layer_fused_gate_up(layer_count, false);
        std::vector<std::array<std::array<ScaleDim, 2>, 4>> layer_exps_scales(layer_count);
        std::vector<std::size_t> layer_windows(layer_count, 0);
        layer_scales_.assign(layer_count, {});
        layer_scale_values_.assign(layer_count, {});
        const auto page = static_cast<std::size_t>(page_size_);

        std::unordered_set<std::string> seen_tensors;
        seen_tensors.reserve(static_cast<std::size_t>(tensor_count_));
        std::uint64_t total_tensor_bytes = 0;

        for (std::size_t s = 0; s < metas.size(); ++s) {
            const auto * meta = metas[s];
            const auto n_tensors = static_cast<std::uint64_t>(gguf_get_n_tensors(meta));
            const auto data_offset = gguf_get_data_offset(meta);
            const auto alignment = gguf_get_alignment(meta);
            const auto shard_size = shards_[s].identity.size;

            for (std::uint64_t i = 0; i < n_tensors; ++i) {
                const char * raw_name = gguf_get_tensor_name(meta, i);
                if (!raw_name || *raw_name == '\0') {
                    throw Error(Failure::invalid_metadata, "empty tensor name in GGUF shard " + std::to_string(s));
                }
                const std::string_view name(raw_name);
                if (!seen_tensors.emplace(name).second) {
                    throw Error(Failure::invalid_metadata,
                                "duplicate tensor name across shards: " + std::string(name));
                }
                const auto relative = gguf_get_tensor_offset(meta, i);
                const auto extent = gguf_get_tensor_size(meta, i);
                const auto abs_offset = checked_add(data_offset, relative);
                const auto end = checked_add(abs_offset, extent);
                if (extent == 0 || (alignment > 0 && relative % alignment != 0) || end > shard_size) {
                    throw Error(Failure::invalid_metadata,
                                "invalid file extent for " + std::string(name) +
                                " in shard " + std::to_string(s));
                }
                total_tensor_bytes = checked_add(total_tensor_bytes, extent);

                std::size_t blk_layer = 0;
                std::string_view blk_rest;
                Role role = Role::gate;
                bool fused_gate_up = false;
                const bool is_blk_tensor = parse_blk_layer(name, blk_layer, blk_rest);
                const bool is_nextn_tensor =
                    (is_blk_tensor && blk_layer >= layer_count) ||
                    (name.find("nextn") != std::string_view::npos);
                if (is_nextn_tensor) {
                    nextn_mtp_tensor_bytes_ = checked_add(nextn_mtp_tensor_bytes_, extent);
                    continue;
                }
                ScaleKind scale_kind = ScaleKind::weight;
                const int scale_slot = (is_blk_tensor && blk_layer < layer_count)
                    ? parse_expert_scale_suffix(blk_rest, scale_kind)
                    : -1;
                if (scale_slot >= 0) {
                    const auto * ne = gguf_get_tensor_ne(meta, i);
                    const auto type = gguf_get_tensor_type(meta, i);
                    if (type != GGML_TYPE_F32 || ne[0] <= 0 || ne[1] <= 0 || ne[2] != 1 || ne[3] != 1) {
                        throw Error(Failure::unsupported,
                                    "unsupported expert scale tensor (expected F32 scalar/1D/2D): " +
                                    std::string(name));
                    }
                    const std::uint64_t expected_elems =
                        static_cast<std::uint64_t>(ne[0]) * static_cast<std::uint64_t>(ne[1]);
                    if (expected_elems > SIZE_MAX / sizeof(float) ||
                        expected_elems * sizeof(float) != extent) {
                        throw Error(Failure::invalid_metadata,
                                    "expert scale tensor byte size mismatch: " + std::string(name));
                    }
                    const auto k_idx = static_cast<std::size_t>(scale_kind);
                    layer_exps_scales[blk_layer][static_cast<std::size_t>(scale_slot)][k_idx] = {
                        ne[0], ne[1], abs_offset, static_cast<std::size_t>(extent),
                        static_cast<std::uint32_t>(s), true
                    };
                    if (scale_kind == ScaleKind::weight) {
                        has_expert_scale_ = true;
                    } else {
                        has_expert_input_scale_ = true;
                    }
                    expert_scale_bytes_ = checked_add(expert_scale_bytes_, extent);
                    continue;
                } else if (is_blk_tensor && blk_layer < layer_count && is_unsupported_expert_aux_suffix(blk_rest)) {
                    throw Error(Failure::unsupported,
                                "unsupported auxiliary expert tensor (scales/post-norm): " +
                                std::string(name));
                }
                if (is_blk_tensor && blk_layer < layer_count && is_expert_bias_suffix(blk_rest)) {
                    has_expert_bias_ = true;
                }
                if (is_blk_tensor && blk_layer < layer_count &&
                    parse_expert_role_suffix(blk_rest, role, fused_gate_up)) {
                    const auto r = static_cast<std::size_t>(role);
                    if (role_found[blk_layer][r]) {
                        throw Error(Failure::invalid_metadata,
                                    "duplicate expert role tensor: " + std::string(name));
                    }
                    const auto * ne = gguf_get_tensor_ne(meta, i);
                    if (ne[0] <= 0 || ne[1] <= 0 || ne[2] <= 0 ||
                        ne[2] > static_cast<std::int64_t>(experts_) || ne[3] != 1) {
                        throw Error(Failure::unsupported,
                                    "unsupported expert axes for " + std::string(name));
                    }
                    const auto type = gguf_get_tensor_type(meta, i);
                    const auto block_elements = ggml_blck_size(type);
                    const auto block_bytes = ggml_type_size(type);
                    if (block_elements <= 0 || block_bytes == 0 || ne[0] % block_elements != 0 ||
                        static_cast<std::uint64_t>(ne[0]) > SIZE_MAX / block_bytes) {
                        throw Error(Failure::invalid_metadata,
                                    "invalid quantization row for " + std::string(name));
                    }
                    const auto row = ggml_row_size(type, ne[0]);
                    const auto n1 = static_cast<std::size_t>(ne[1]);
                    const auto n_exp_layer = static_cast<std::size_t>(ne[2]);
                    if (row == 0 || n1 > SIZE_MAX / row || n_exp_layer > SIZE_MAX / (row * n1)) {
                        throw Error(Failure::invalid_metadata,
                                    "expert byte size overflow for " + std::string(name));
                    }
                    const auto bytes = row * n1;
                    if (bytes * n_exp_layer != extent) {
                        throw Error(Failure::unsupported,
                                    "non-contiguous expert layout for " + std::string(name));
                    }
                    layers_[blk_layer][r] = {
                        type, {ne[0], ne[1]}, abs_offset, row, bytes, static_cast<std::uint32_t>(s)
                    };
                    role_found[blk_layer][r] = true;
                    role_ne2[blk_layer][r] = ne[2];
                    if (fused_gate_up) {
                        layer_fused_gate_up[blk_layer] = true;
                    }
                    expert_bytes_ = checked_add(expert_bytes_, extent);
                    continue;
                }

                // Non-expert resident tensor accounting and mapped window estimation.
                if (is_host_lookup_table_tensor_name(name)) {
                    host_lookup_table_bytes_ = checked_add(host_lookup_table_bytes_, extent);
                }
                const auto span = capacity_add(static_cast<std::size_t>(abs_offset % page),
                                               static_cast<std::size_t>(extent));
                const auto tail = span % page;
                const auto mapped = tail ? capacity_add(span, page - tail) : span;
                if (is_blk_tensor && blk_layer < layer_count) {
                    layer_windows[blk_layer] = capacity_add(layer_windows[blk_layer], mapped);
                    mapped_weight_window_ = std::max(mapped_weight_window_, layer_windows[blk_layer]);
                    if (is_shared_expert_suffix(blk_rest)) {
                        has_shared_expert_ = true;
                        shared_expert_bytes_ = checked_add(shared_expert_bytes_, extent);
                    } else if (blk_rest == "ffn_gate_inp.weight") {
                        router_bytes_ = checked_add(router_bytes_, extent);
                    }
                } else {
                    mapped_weight_window_ = std::max(mapped_weight_window_, mapped);
                }
            }
        }

        moe_layer_count_ = 0;
        for (std::size_t layer = 0; layer < layer_count; ++layer) {
            const bool has_gate_slot = role_found[layer][static_cast<std::size_t>(Role::gate)];
            const bool has_up        = role_found[layer][static_cast<std::size_t>(Role::up)];
            const bool has_down      = role_found[layer][static_cast<std::size_t>(Role::down)];
            const bool is_fused      = layer_fused_gate_up[layer];

            if (!has_gate_slot && !has_up && !has_down) {
                for (std::size_t sc = 0; sc < 4; ++sc) {
                    for (std::size_t k = 0; k < 2; ++k) {
                        if (layer_exps_scales[layer][sc][k].present) {
                            throw Error(Failure::unsupported,
                                        "unexpected expert scale tensor on non-MoE layer " + std::to_string(layer));
                        }
                    }
                }
                layer_layouts_[layer] = ExpertLayout::none;
                continue;
            }
            if (!has_down) {
                throw Error(Failure::unsupported,
                            "missing ffn_down_exps.weight on MoE layer " + std::to_string(layer));
            }
            const auto & down_blk = layers_[layer][static_cast<std::size_t>(Role::down)];
            const std::int64_t ffn_dim = down_blk.shape[0];
            const std::int64_t in_dim  = down_blk.shape[1];
            const std::int64_t n_exp_l = role_ne2[layer][static_cast<std::size_t>(Role::down)];

            if (is_fused) {
                if (has_up) {
                    throw Error(Failure::invalid_metadata,
                                "mixed fused ffn_gate_up_exps and separate ffn_up_exps on layer " +
                                std::to_string(layer));
                }
                const auto & gu_blk = layers_[layer][static_cast<std::size_t>(Role::gate)];
                if (gu_blk.shape[0] != in_dim || gu_blk.shape[1] != ffn_dim * 2 ||
                    role_ne2[layer][static_cast<std::size_t>(Role::gate)] != n_exp_l) {
                    throw Error(Failure::unsupported,
                                "inconsistent fused expert axes on layer " + std::to_string(layer));
                }
                layers_[layer][static_cast<std::size_t>(Role::up)] = {};
                layer_layouts_[layer] = ExpertLayout::fused_gate_up_2role;
                ++moe_layer_count_;
            } else if (has_gate_slot && has_up) {
                const auto & g_blk = layers_[layer][static_cast<std::size_t>(Role::gate)];
                const auto & u_blk = layers_[layer][static_cast<std::size_t>(Role::up)];
                if (g_blk.shape[0] != in_dim || g_blk.shape[1] != ffn_dim ||
                    u_blk.shape[0] != in_dim || u_blk.shape[1] != ffn_dim ||
                    role_ne2[layer][static_cast<std::size_t>(Role::gate)] != n_exp_l ||
                    role_ne2[layer][static_cast<std::size_t>(Role::up)] != n_exp_l) {
                    throw Error(Failure::unsupported,
                                "inconsistent split expert axes on layer " + std::to_string(layer));
                }
                layer_layouts_[layer] = ExpertLayout::split_3role;
                ++moe_layer_count_;
            } else if (!has_gate_slot && has_up) {
                const auto & u_blk = layers_[layer][static_cast<std::size_t>(Role::up)];
                if (u_blk.shape[0] != in_dim || u_blk.shape[1] != ffn_dim ||
                    role_ne2[layer][static_cast<std::size_t>(Role::up)] != n_exp_l) {
                    throw Error(Failure::unsupported,
                                "inconsistent ungated expert axes on layer " + std::to_string(layer));
                }
                layers_[layer][static_cast<std::size_t>(Role::gate)] = {};
                layer_layouts_[layer] = ExpertLayout::ungated_2role;
                ++moe_layer_count_;
            } else {
                throw Error(Failure::unsupported,
                            "incomplete expert tensor set on layer " + std::to_string(layer));
            }

            if (layer_ffn_lengths_[layer] == 0) {
                layer_ffn_lengths_[layer] = static_cast<std::uint32_t>(ffn_dim);
            } else if (static_cast<std::int64_t>(layer_ffn_lengths_[layer]) != ffn_dim) {
                throw Error(Failure::unsupported,
                            "expert tensor ffn dim differs from metadata on layer " + std::to_string(layer));
            }
            if (expert_ffn_length_ == 0) {
                expert_ffn_length_ = static_cast<std::uint32_t>(ffn_dim);
            }
            layer_experts_[layer] = static_cast<std::size_t>(n_exp_l);
            for (std::size_t sc = 0; sc < 4; ++sc) {
                for (std::size_t k = 0; k < 2; ++k) {
                    const auto & sd = layer_exps_scales[layer][sc][k];
                    if (!sd.present) {
                        continue;
                    }
                    const auto layout = layer_layouts_[layer];
                    bool role_ok = false;
                    std::size_t r_idx = 0;
                    if (sc == 0) { role_ok = (layout == ExpertLayout::split_3role); r_idx = 0; }
                    else if (sc == 1) { role_ok = (layout == ExpertLayout::split_3role || layout == ExpertLayout::ungated_2role); r_idx = 1; }
                    else if (sc == 2) { role_ok = true; r_idx = 2; }
                    else if (sc == 3) { role_ok = (layout == ExpertLayout::fused_gate_up_2role); r_idx = 0; }
                    if (!role_ok) {
                        throw Error(Failure::unsupported,
                                    "orphan expert scale tensor for absent role on layer " + std::to_string(layer));
                    }
                    const auto & wblk = layers_[layer][r_idx];
                    const bool is_scalar = (sd.ne0 == 1 && sd.ne1 == 1);
                    const bool is_per_exp = (sd.ne0 == n_exp_l && sd.ne1 == 1);
                    const bool is_per_ch_exp = (k == 0) && (sd.ne0 == wblk.shape[1] && sd.ne1 == n_exp_l);
                    if (!is_scalar && !is_per_exp && !is_per_ch_exp) {
                        throw Error(Failure::unsupported,
                                    "mismatched expert scale dims [" + std::to_string(sd.ne0) + "," +
                                    std::to_string(sd.ne1) + "] on layer " + std::to_string(layer));
                    }
                    const std::size_t rows_per_exp =
                        is_scalar ? 0 : (is_per_exp ? 1 : static_cast<std::size_t>(wblk.shape[1]));
                    ExpertScaleInfo info;
                    info.present = true;
                    info.ne0 = sd.ne0;
                    info.ne1 = sd.ne1;
                    info.rows_per_expert = rows_per_exp;
                    info.offset = sd.offset;
                    info.bytes = sd.bytes;
                    info.shard = sd.shard;
                    layer_scales_[layer][r_idx][k] = info;

                    // Preload immutable F32 scale payload into host memory and validate finiteness.
                    const std::size_t n_floats = sd.bytes / sizeof(float);
                    auto & vals = layer_scale_values_[layer][r_idx][k];
                    vals.resize(n_floats);
                    const int sfd = shards_[sd.shard].fd;
                    std::size_t done = 0;
                    auto * dst = reinterpret_cast<unsigned char *>(vals.data());
                    while (done < sd.bytes) {
                        const ssize_t n = ::pread(
                            sfd, dst + done, sd.bytes - done,
                            static_cast<off_t>(sd.offset + done));
                        if (n < 0) {
                            if (errno == EINTR) continue;
                            throw Error(Failure::io, "failed to read expert scale tensor on layer " +
                                        std::to_string(layer), done, errno, sd.offset + done);
                        }
                        if (n == 0) {
                            throw Error(Failure::short_read, "short read on expert scale tensor on layer " +
                                        std::to_string(layer), done, 0, sd.offset + done);
                        }
                        done += static_cast<std::size_t>(n);
                    }
                    for (std::size_t fi = 0; fi < n_floats; ++fi) {
                        if (!std::isfinite(vals[fi])) {
                            throw Error(Failure::invalid_payload,
                                        "non-finite expert scale value on layer " + std::to_string(layer) +
                                        " role " + role_name(roles[r_idx]));
                        }
                    }
                }
            }
            for (const Role rr : {Role::gate, Role::up, Role::down}) {
                if (!has_role(layer, rr)) {
                    continue;
                }
                const auto r_idx = static_cast<std::size_t>(rr);
                const auto & wblk = layers_[layer][r_idx];
                if (ggml_needs_scale(wblk.type)) {
                    has_scaled_quant_experts_ = true;
                    if (!layer_scales_[layer][r_idx][static_cast<std::size_t>(ScaleKind::weight)].present) {
                        throw Error(Failure::invalid_metadata,
                                    std::string("scaled quant type ") + ggml_type_name(wblk.type) +
                                    " on layer " + std::to_string(layer) + " role " + role_name(rr) +
                                    " is missing required .scale tensor");
                    }
                }
            }
            if (layer_top_ks_[layer] == 0 || layer_top_ks_[layer] > layer_experts_[layer]) {
                throw Error(Failure::invalid_metadata,
                            "invalid expert_used_count on MoE layer " + std::to_string(layer));
            }
        }
        if (moe_layer_count_ == 0) {
            throw Error(Failure::unsupported, "no MoE expert layers found in model " + architecture_);
        }
        const std::uint64_t non_gpu_trunk_bytes = checked_add(
            checked_add(expert_bytes_, expert_scale_bytes_),
            checked_add(host_lookup_table_bytes_, nextn_mtp_tensor_bytes_));
        gpu_resident_non_expert_bytes_ = (total_tensor_bytes >= non_gpu_trunk_bytes)
            ? (total_tensor_bytes - non_gpu_trunk_bytes)
            : 0ULL;
        resident_tensor_bytes_ = gpu_resident_non_expert_bytes_;
        verify_identity();
        if (probe_sidecar) {
            try_open_aos_sidecar(allow_aos_direct_probe);
        }
    } catch (...) {
        if (aos_direct_fd_ >= 0) {
            ::close(aos_direct_fd_);
            aos_direct_fd_ = -1;
        }
        if (aos_fd_ >= 0) {
            ::close(aos_fd_);
            aos_fd_ = -1;
        }
        for (auto & s : shards_) {
            if (s.direct_fd >= 0) {
                ::close(s.direct_fd);
                s.direct_fd = -1;
            }
            if (s.fd >= 0) {
                ::close(s.fd);
                s.fd = -1;
            }
        }
        throw;
    }
}

ExpertSource::~ExpertSource() {
    if (aos_direct_fd_ >= 0) {
        ::close(aos_direct_fd_);
    }
    if (aos_fd_ >= 0) {
        ::close(aos_fd_);
    }
    for (auto & s : shards_) {
        if (s.direct_fd >= 0) {
            ::close(s.direct_fd);
        }
        if (s.fd >= 0) {
            ::close(s.fd);
        }
    }
}

const FileIdentity & ExpertSource::shard_identity(std::size_t shard) const {
    if (shard >= shards_.size()) {
        throw Error(Failure::out_of_range, "shard index is outside the model shards");
    }
    return shards_[shard].identity;
}

int ExpertSource::shard_fd(std::size_t shard) const {
    if (shard >= shards_.size()) {
        throw Error(Failure::out_of_range, "shard index is outside the model shards");
    }
    return shards_[shard].fd;
}

int ExpertSource::shard_direct_fd(std::size_t shard) const {
    if (shard >= shards_.size()) {
        throw Error(Failure::out_of_range, "shard index is outside the model shards");
    }
    return shards_[shard].direct_fd;
}

bool ExpertSource::has_direct_io() const {
    for (const auto & s : shards_) {
        if (s.direct_fd < 0) {
            return false;
        }
    }
    return !shards_.empty();
}

std::uint64_t ExpertSource::estimate_kv_cache_bytes(std::uint64_t n_ctx,
                                                    std::uint32_t n_seq_max,
                                                    ggml_type type_k,
                                                    ggml_type type_v) const noexcept {
    if (n_ctx == 0 || n_seq_max == 0 || kv_head_dim_k_ == 0 || layer_kv_heads_.empty()) {
        return 0;
    }
    const std::uint64_t total_slots =
        (n_ctx > UINT64_MAX / n_seq_max) ? UINT64_MAX : (n_ctx * static_cast<std::uint64_t>(n_seq_max));
    std::uint64_t per_token_bytes = 0;
    for (const std::uint32_t h_kv : layer_kv_heads_) {
        if (h_kv == 0) {
            continue;
        }
        const std::int64_t k_ne0 = static_cast<std::int64_t>(h_kv) * static_cast<std::int64_t>(kv_head_dim_k_);
        const std::int64_t v_ne0 = static_cast<std::int64_t>(h_kv) * static_cast<std::int64_t>(kv_head_dim_v_);
        const std::uint64_t k_row = static_cast<std::uint64_t>(ggml_row_size(type_k, k_ne0));
        const std::uint64_t v_row = static_cast<std::uint64_t>(ggml_row_size(type_v, v_ne0));
        const std::uint64_t layer_row = (k_row > UINT64_MAX - v_row) ? UINT64_MAX : (k_row + v_row);
        per_token_bytes = (per_token_bytes > UINT64_MAX - layer_row) ? UINT64_MAX : (per_token_bytes + layer_row);
    }
    if (per_token_bytes == 0) {
        return 0;
    }
    if (total_slots > UINT64_MAX / per_token_bytes) {
        return UINT64_MAX;
    }
    return total_slots * per_token_bytes;
}

std::vector<int> ExpertSource::all_fds() const {
    std::vector<int> out;
    out.reserve(shards_.size());
    for (const auto & s : shards_) {
        out.push_back(s.fd);
    }
    return out;
}

std::vector<int> ExpertSource::all_direct_fds() const {
    std::vector<int> out;
    out.reserve(shards_.size());
    for (const auto & s : shards_) {
        if (s.direct_fd >= 0) {
            out.push_back(s.direct_fd);
        }
    }
    return out;
}

ExpertLayout ExpertSource::layer_layout(std::size_t layer) const {
    if (layer >= layers_.size()) {
        throw Error(Failure::out_of_range, "layer index is outside the model");
    }
    return layer_layouts_[layer];
}

ExpertScaleInfo ExpertSource::scale_info(std::size_t layer, Role role, ScaleKind kind) const {
    if (layer >= layer_scales_.size()) {
        throw Error(Failure::out_of_range, "layer index is outside the model");
    }
    return layer_scales_[layer][static_cast<std::size_t>(role)][static_cast<std::size_t>(kind)];
}

const float * ExpertSource::scale_data(std::size_t layer, Role role, ScaleKind kind) const {
    if (layer >= layer_scale_values_.size()) {
        throw Error(Failure::out_of_range, "layer index is outside the model");
    }
    const auto & vals = layer_scale_values_[layer][static_cast<std::size_t>(role)][static_cast<std::size_t>(kind)];
    return vals.empty() ? nullptr : vals.data();
}

const float * ExpertSource::expert_scale_ptr(std::size_t layer, std::size_t expert, Role role, ScaleKind kind) const {
    if (layer >= layer_scales_.size()) {
        throw Error(Failure::out_of_range, "layer index is outside the model");
    }
    const auto r = static_cast<std::size_t>(role);
    const auto k = static_cast<std::size_t>(kind);
    const auto & info = layer_scales_[layer][r][k];
    if (!info.present) {
        return nullptr;
    }
    const auto & vals = layer_scale_values_[layer][r][k];
    if (info.is_scalar()) {
        return vals.data();
    }
    if (expert >= layer_experts_[layer]) {
        throw Error(Failure::out_of_range, "expert index is outside the layer");
    }
    return vals.data() + expert * info.rows_per_expert;
}

bool ExpertSource::is_moe_layer(std::size_t layer) const {
    return layer < layer_layouts_.size() && layer_layouts_[layer] != ExpertLayout::none;
}

bool ExpertSource::has_role(std::size_t layer, Role role) const {
    if (layer >= layer_layouts_.size()) {
        return false;
    }
    switch (layer_layouts_[layer]) {
        case ExpertLayout::none: return false;
        case ExpertLayout::split_3role: return true;
        case ExpertLayout::fused_gate_up_2role: return role == Role::gate || role == Role::down;
        case ExpertLayout::ungated_2role: return role == Role::up || role == Role::down;
    }
    return false;
}

std::size_t ExpertSource::active_role_count(std::size_t layer) const {
    if (layer >= layer_layouts_.size()) {
        throw Error(Failure::out_of_range, "layer index is outside the model");
    }
    switch (layer_layouts_[layer]) {
        case ExpertLayout::none: return 0;
        case ExpertLayout::split_3role: return 3;
        case ExpertLayout::fused_gate_up_2role:
        case ExpertLayout::ungated_2role: return 2;
    }
    return 0;
}

Role ExpertSource::primary_role(std::size_t layer) const {
    if (layer >= layer_layouts_.size() || layer_layouts_[layer] == ExpertLayout::none) {
        throw Error(Failure::out_of_range, "layer is not a valid MoE layer");
    }
    return layer_layouts_[layer] == ExpertLayout::ungated_2role ? Role::up : Role::gate;
}

const char * ExpertSource::role_display_name(std::size_t layer, Role role) const {
    if (layer < layer_layouts_.size() &&
        layer_layouts_[layer] == ExpertLayout::fused_gate_up_2role &&
        role == Role::gate) {
        return "gate_up";
    }
    return role_name(role);
}

std::size_t ExpertSource::layer_top_k(std::size_t layer) const {
    if (layer >= layer_top_ks_.size()) {
        throw Error(Failure::out_of_range, "layer index is outside the model");
    }
    return layer_top_ks_[layer];
}

std::uint32_t ExpertSource::layer_ffn_length(std::size_t layer) const {
    if (layer >= layer_ffn_lengths_.size()) {
        throw Error(Failure::out_of_range, "layer index is outside the model");
    }
    return layer_ffn_lengths_[layer];
}

std::size_t ExpertSource::layer_experts(std::size_t layer) const {
    if (layer >= layer_experts_.size()) {
        throw Error(Failure::out_of_range, "layer index is outside the model");
    }
    return layer_experts_[layer];
}

ExpertBlock ExpertSource::block(std::size_t layer, std::size_t expert, Role role) const {
    const auto index = static_cast<std::size_t>(role);
    if (layer >= layers() || expert >= layer_experts_[layer] || index >= roles.size() || !has_role(layer, role)) {
        throw Error(Failure::out_of_range, "expert, layer or role is outside the index");
    }
    auto result = layers_[layer][index];
    result.offset += expert * result.bytes; // The complete tensor extent was checked at construction.
    return result;
}

FileIdentity ExpertSource::current_identity(std::uint32_t shard) const {
    if (shard >= shards_.size()) {
        throw Error(Failure::out_of_range, "shard index is outside the model shards");
    }
    fstat_calls_.fetch_add(1, std::memory_order_relaxed);
    return get_identity(shards_[shard].fd);
}

void ExpertSource::verify_shard_identity(std::uint32_t shard) const {
    if (shard >= shards_.size()) {
        throw Error(Failure::out_of_range, "shard index is outside the model shards");
    }
    if (!(shards_[shard].identity == current_identity(shard))) {
        throw Error(Failure::source_changed,
                    "model file identity changed on shard " + std::to_string(shard));
    }
}

void ExpertSource::verify_identity() const {
    for (std::size_t s = 0; s < shards_.size(); ++s) {
        verify_shard_identity(static_cast<std::uint32_t>(s));
    }
    if (aos_fd_ >= 0) {
        verify_aos_identity();
    }
}

void ExpertSource::check_pre_read_identity(std::uint64_t offset, std::size_t total_bytes,
                                           std::uint32_t shard) const {
    if (shard >= shards_.size()) {
        throw Error(Failure::out_of_range, "shard index is outside the model shards");
    }
    const auto & expected = shards_[shard].identity;
    const auto current = current_identity(shard);
    // If truncation cuts this extent, let the read report its actual short count.
    const auto available = current.size > offset ? current.size - offset : 0;
    const bool cuts_extent = current.size < expected.size && total_bytes > available;
    if (!(current == expected) && !cuts_extent) {
        throw Error(Failure::source_changed, "model file identity changed", 0, 0, offset);
    }
}

void ExpertSource::record_read_request(std::size_t count) const {
    pread_calls_.fetch_add(1, std::memory_order_relaxed);
    if (count > 1) {
        merged_reads_.fetch_add(1, std::memory_order_relaxed);
        merged_blocks_.fetch_add(count, std::memory_order_relaxed);
    }
}

void ExpertSource::record_uring_submit(std::uint64_t submits, std::uint64_t reqs) const {
    if (submits) {
        io_uring_submits_.fetch_add(submits, std::memory_order_relaxed);
    }
    if (reqs) {
        io_uring_reqs_.fetch_add(reqs, std::memory_order_relaxed);
    }
}

void ExpertSource::record_uring_cqe_retry() const {
    io_uring_cqe_retries_.fetch_add(1, std::memory_order_relaxed);
}

void ExpertSource::record_uring_fixed_buf_req() const {
    io_uring_fixed_buf_reqs_.fetch_add(1, std::memory_order_relaxed);
}

void ExpertSource::validate_and_advise_extent(std::size_t layer, std::size_t first_expert,
                                              std::size_t count, Role role,
                                              const void * destination, std::size_t total_bytes,
                                              bool verify_block_identity,
                                              bool apply_fadv_dontneed) const {
    const auto range = block(layer, first_expert, role);
    const auto range_end = range.offset + total_bytes;
    if (verify_block_identity) {
        try {
            verify_shard_identity(range.shard);
        } catch (const Error & error) {
            throw Error(error.failure, error.what(), total_bytes, error.system_error, range.offset);
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!ggml_validate_row_data(range.type,
                                    static_cast<const unsigned char *>(destination) + i * range.bytes,
                                    range.bytes)) {
            throw Error(Failure::invalid_payload, "invalid quantized expert payload for layer " +
                        std::to_string(layer) + ", expert " +
                        std::to_string(first_expert + i) + ", role " + role_name(role),
                        total_bytes, 0, range.offset + i * range.bytes);
        }
    }
    if (apply_fadv_dontneed && fadv_dontneed_enabled_) {
#ifdef POSIX_FADV_DONTNEED
        const std::uint64_t mask = page_size_ - 1;
        const std::uint64_t aligned_start = (range.offset + mask) & ~mask;
        const std::uint64_t aligned_end = range_end & ~mask;
        if (aligned_end > aligned_start) {
            const std::uint64_t len = aligned_end - aligned_start;
            const int rc = ::posix_fadvise(shards_[range.shard].fd,
                                           static_cast<off_t>(aligned_start),
                                           static_cast<off_t>(len), POSIX_FADV_DONTNEED);
            if (rc != 0) {
                fadv_dontneed_failed_.fetch_add(1, std::memory_order_relaxed);
            } else {
                fadv_dontneed_calls_.fetch_add(1, std::memory_order_relaxed);
                fadv_dontneed_bytes_.fetch_add(len, std::memory_order_relaxed);
            }
        } else {
            fadv_dontneed_skipped_.fetch_add(1, std::memory_order_relaxed);
        }
#else
        (void) range_end;
        fadv_dontneed_skipped_.fetch_add(1, std::memory_order_relaxed);
#endif
    }
}

std::size_t ExpertSource::read(std::size_t layer, std::size_t expert, Role role,
                               void * destination, std::size_t capacity) const {
    return read_contiguous(layer, expert, 1, role, destination, capacity);
}

std::size_t ExpertSource::read_contiguous(std::size_t layer, std::size_t first_expert,
                                          std::size_t count, Role role, void * destination,
                                          std::size_t capacity, bool verify_block_identity,
                                          bool use_direct) const {
    // The constructor accepted this role only when bytes * experts_ equals the
    // tensor extent and the expert axis is the contiguous outer dimension within
    // one shard, so adjacent expert IDs map to adjacent offsets in range.shard.
    const auto range = block(layer, first_expert, role);
    if (count == 0 || count > layer_experts_[layer] - first_expert) {
        throw Error(Failure::out_of_range, "expert range is outside the index");
    }
    if (destination == nullptr || count > SIZE_MAX / range.bytes || capacity < count * range.bytes) {
        throw Error(Failure::out_of_range, "destination cannot hold the expert range");
    }
    const auto total_bytes = count * range.bytes;
    if (verify_block_identity) {
        check_pre_read_identity(range.offset, total_bytes, range.shard);
    }
    record_read_request(count);
    const bool direct_read = use_direct && shards_[range.shard].direct_fd >= 0;
    const auto result = direct_read
        ? pread_direct_aligned(shards_[range.shard].direct_fd, page_size_, destination,
                               range.offset, total_bytes)
        : pread_all(shards_[range.shard].fd, destination, range.offset, total_bytes);
    if (result.error != 0 || result.bytes != total_bytes) {
        const auto failed_index = std::min(result.bytes / range.bytes, count - 1);
        const auto failed_expert = first_expert + failed_index;
        const auto failed_offset = range.offset + failed_index * range.bytes;
        const auto failed_bytes = result.bytes - failed_index * range.bytes;
        throw Error(result.error ? Failure::io : Failure::short_read,
                    "expert block read failed for layer " + std::to_string(layer) +
                    ", expert " + std::to_string(failed_expert) + ", role " + role_name(role),
                    failed_bytes, result.error, failed_offset);
    }
    validate_and_advise_extent(layer, first_expert, count, role, destination, result.bytes,
                               verify_block_identity, !direct_read);
    return result.bytes;
}

void ExpertSource::try_open_aos_sidecar(bool allow_direct_probe) noexcept {
    try {
        std::string cache_setting;
        std::string cache_dir_opt;
        if (const auto local_rt = active_local_or_server_explicit_options(); local_rt) {
            if (local_rt->aos_cache.has_value()) {
                cache_setting = *local_rt->aos_cache;
            }
            if (local_rt->aos_cache_dir.has_value()) {
                cache_dir_opt = *local_rt->aos_cache_dir;
            }
        }
        if (cache_setting.empty()) {
            if (const char * env_val = std::getenv("PPR_AOS_CACHE"); env_val && *env_val) {
                cache_setting = env_val;
            }
        }
        std::string cache_lc;
        cache_lc.reserve(cache_setting.size());
        for (unsigned char c : cache_setting) {
            if (!std::isspace(c)) {
                cache_lc.push_back(static_cast<char>(std::tolower(c)));
            }
        }
        if (cache_lc == "off" || cache_lc == "0" ||
            cache_lc == "none" || cache_lc == "false") {
            return;
        }
        if (cache_lc.empty() || cache_lc == "auto" ||
            cache_lc == "auto_pack" || cache_lc == "auto-pack") {
            if (model_path_.empty()) {
                return;
            }
            // Priority 1: adjacent offline `<model>.ppr-aos` sidecar.
            if (try_load_aos_sidecar_file(model_path_ + ".ppr-aos",
                                          /*explicit_mode=*/false,
                                          allow_direct_probe,
                                          /*quiet_enoent=*/true,
                                          "reused_adjacent")) {
                return;
            }
            // Priority 2: read-only probe of deterministic cache directory path.
            const std::string resolved_dir = resolve_default_aos_cache_dir(cache_dir_opt);
            if (!resolved_dir.empty()) {
                const std::string fp16 = format_aos_fingerprint_hex16(compute_aos_model_fingerprint(*this));
                const std::string cached_path = build_aos_cache_target_path(resolved_dir, model_path_, fp16);
                if (!cached_path.empty()) {
                    (void) try_load_aos_sidecar_file(cached_path,
                                                     /*explicit_mode=*/false,
                                                     allow_direct_probe,
                                                     /*quiet_enoent=*/true,
                                                     "reused_cache_dir");
                }
            }
            return;
        }
        (void) try_load_aos_sidecar_file(cache_setting,
                                         /*explicit_mode=*/true,
                                         allow_direct_probe,
                                         /*quiet_enoent=*/false,
                                         "explicit");
    } catch (const std::exception & ex) {
        std::fprintf(stderr,
                     "[ppr-aos] warning: exception while probing AoS sidecar (%s); "
                     "falling back to original GGUF\n", ex.what());
    } catch (...) {
        std::fprintf(stderr,
                     "[ppr-aos] warning: unknown error while probing AoS sidecar; "
                     "falling back to original GGUF\n");
    }
}

bool ExpertSource::try_load_aos_sidecar_file(const std::string & cand_path,
                                             bool explicit_mode,
                                             bool allow_direct_probe,
                                             bool quiet_enoent,
                                             const char * origin_tag) noexcept {
    try {
        if (cand_path.empty()) {
            return false;
        }
        auto warn_fallback = [&](const std::string & reason) {
            std::fprintf(stderr,
                         "[ppr-aos] warning: failed to load %s AoS sidecar '%s' (%s); "
                         "falling back to original GGUF\n",
                         explicit_mode ? "explicit" : "auto",
                         cand_path.c_str(), reason.c_str());
        };

        const int raw_fd = ::open(cand_path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (raw_fd < 0) {
            const int err = errno;
            if (quiet_enoent && err == ENOENT) {
                return false;
            }
            warn_fallback(std::string("open failed: ") + std::strerror(err));
            return false;
        }
        FileDescriptor guard(raw_fd);

        struct stat st{};
        if (::fstat(raw_fd, &st) != 0) {
            warn_fallback(std::string("fstat failed: ") + std::strerror(errno));
            return false;
        }
        if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kAosHeaderBytes + kAosTrailerBytes)) {
            warn_fallback("not a regular file or too small");
            return false;
        }
        const FileIdentity ident = get_identity(raw_fd);
        const std::uint64_t file_size = ident.size;

        std::uint8_t hdr_raw[kAosHeaderBytes];
        const auto hr = pread_all(raw_fd, hdr_raw, 0, sizeof(hdr_raw));
        if (hr.error != 0 || hr.bytes != sizeof(hdr_raw)) {
            warn_fallback("short or failed header read");
            return false;
        }

        AosHeader hdr{};
        if (!decode_aos_header(hdr_raw, hdr)) {
            warn_fallback("bad magic (expected PPRAOS01)");
            return false;
        }
        if (hdr.version != kAosVersion) {
            warn_fallback("unsupported version " + std::to_string(hdr.version) +
                          " (expected v" + std::to_string(kAosVersion) + "; re-pack with ppr-pack-aos)");
            return false;
        }
        if (hdr.align_bytes < kAosDefaultAlign || (hdr.align_bytes & (hdr.align_bytes - 1U)) != 0U) {
            warn_fallback("invalid align_bytes " + std::to_string(hdr.align_bytes));
            return false;
        }
        if (hdr.n_layers != layers_.size() || hdr.n_experts != experts_ || hdr.n_shards != shards_.size()) {
            warn_fallback("model geometry or shard count mismatch");
            return false;
        }
        const std::uint64_t expected_entries =
            static_cast<std::uint64_t>(hdr.n_layers) * static_cast<std::uint64_t>(hdr.n_experts);
        const std::uint64_t shard_table_bytes =
            static_cast<std::uint64_t>(hdr.n_shards) * kAosShardIdentBytes;
        const std::uint64_t expected_dir_offset = kAosHeaderBytes + shard_table_bytes;
        if (static_cast<std::uint64_t>(hdr.dir_offset) != expected_dir_offset ||
            static_cast<std::uint64_t>(hdr.dir_entries) != expected_entries) {
            warn_fallback("invalid directory offset or entry count");
            return false;
        }

        const auto expected_fp = compute_aos_model_fingerprint(*this);
        if (hdr.model_fingerprint != expected_fp) {
            warn_fallback("model_fingerprint mismatch (sidecar belongs to a different GGUF)");
            return false;
        }

        const std::uint64_t dir_bytes = expected_entries * kAosDirEntryBytes;
        const std::uint64_t align_u64 = static_cast<std::uint64_t>(hdr.align_bytes);
        const std::uint64_t raw_after_dir = static_cast<std::uint64_t>(hdr.dir_offset) + dir_bytes;
        const std::uint64_t rem = raw_after_dir % align_u64;
        const std::uint64_t data_start = rem == 0 ? raw_after_dir : (raw_after_dir + (align_u64 - rem));
        if (file_size < data_start + kAosTrailerBytes) {
            warn_fallback("truncated file (smaller than header + shard table + directory + trailer)");
            return false;
        }

        std::vector<std::uint8_t> shard_raw(static_cast<std::size_t>(shard_table_bytes));
        if (!shard_raw.empty()) {
            const auto sr = pread_all(raw_fd, shard_raw.data(), kAosHeaderBytes, shard_raw.size());
            if (sr.error != 0 || sr.bytes != shard_raw.size()) {
                warn_fallback("short or failed shard identity table read");
                return false;
            }
        }

        std::vector<std::uint8_t> dir_raw(static_cast<std::size_t>(dir_bytes));
        if (!dir_raw.empty()) {
            const auto dr = pread_all(raw_fd, dir_raw.data(), hdr.dir_offset, dir_raw.size());
            if (dr.error != 0 || dr.bytes != dir_raw.size()) {
                warn_fallback("short or failed directory read");
                return false;
            }
        }

        std::uint8_t trailer_disk[kAosTrailerBytes];
        const auto tr = pread_all(raw_fd, trailer_disk, file_size - kAosTrailerBytes, sizeof(trailer_disk));
        if (tr.error != 0 || tr.bytes != sizeof(trailer_disk)) {
            warn_fallback("short or failed trailer SHA-256 read");
            return false;
        }

        Sha256 sha;
        sha.update(hdr_raw, sizeof(hdr_raw));
        if (!shard_raw.empty()) {
            sha.update(shard_raw.data(), shard_raw.size());
        }
        if (!dir_raw.empty()) {
            sha.update(dir_raw.data(), dir_raw.size());
        }
        std::uint8_t trailer_calc[kAosTrailerBytes];
        sha.finish(trailer_calc);
        std::uint8_t diff = 0;
        for (std::size_t i = 0; i < kAosTrailerBytes; ++i) {
            diff |= static_cast<std::uint8_t>(trailer_disk[i] ^ trailer_calc[i]);
        }
        if (diff != 0) {
            warn_fallback("SHA-256 integrity check failed (corrupted or truncated sidecar)");
            return false;
        }

        std::vector<AosShardIdent> stored_shards(hdr.n_shards);
        for (std::size_t s = 0; s < hdr.n_shards; ++s) {
            decode_aos_shard_ident(shard_raw.data() + s * kAosShardIdentBytes, stored_shards[s]);
        }

        const std::uint64_t data_end = file_size - kAosTrailerBytes;
        std::vector<AosDirEntry> dir(static_cast<std::size_t>(expected_entries));
        std::uint64_t max_end = data_start;
        std::uint64_t sum_payload_bytes = 0;
        std::size_t packed_count = 0;

        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const bool moe = is_moe_layer(l);
            bool has_any_scale = false;
            if (moe) {
                for (const auto role : roles) {
                    if (has_role(l, role) &&
                        (scale_info(l, role, ScaleKind::weight).present ||
                         scale_info(l, role, ScaleKind::input).present)) {
                        has_any_scale = true;
                        break;
                    }
                }
            }
            for (std::size_t e = 0; e < experts_; ++e) {
                const std::size_t idx = l * experts_ + e;
                AosDirEntry ent{};
                decode_aos_dir_entry(dir_raw.data() + idx * kAosDirEntryBytes, ent);
                if (!ent.packed()) {
                    if (ent.file_offset != 0 || ent.role_size[0] != 0 ||
                        ent.role_size[1] != 0 || ent.role_size[2] != 0 ||
                        ent.role_hash[0] != 0 || ent.role_hash[1] != 0 || ent.role_hash[2] != 0) {
                        warn_fallback("malformed unpacked directory entry");
                        return false;
                    }
                    dir[idx] = ent;
                    continue;
                }
                if (!moe || e >= layer_experts_[l] || has_any_scale) {
                    warn_fallback("directory entry marks non-MoE, out-of-range, or scaled expert as packed");
                    return false;
                }
                if (ent.file_offset < data_start ||
                    (ent.file_offset % align_u64) != 0 ||
                    (static_cast<std::uint64_t>(ent.total_aligned_bytes) % align_u64) != 0 ||
                    ent.file_offset > data_end ||
                    static_cast<std::uint64_t>(ent.total_aligned_bytes) > data_end - ent.file_offset) {
                    warn_fallback("directory entry offset/length unaligned or out of bounds");
                    return false;
                }
                for (std::size_t r = 0; r < 3; ++r) {
                    if (has_role(l, roles[r])) {
                        const std::size_t expect_sz = layers_[l][r].bytes;
                        if (ent.role_size[r] != expect_sz ||
                            static_cast<std::uint64_t>(ent.role_off[r]) +
                            static_cast<std::uint64_t>(ent.role_size[r]) > ent.total_aligned_bytes) {
                            warn_fallback("directory role offset/size mismatch with GGUF");
                            return false;
                        }
                        sum_payload_bytes += ent.role_size[r];
                    } else if (ent.role_size[r] != 0 || ent.role_hash[r] != 0) {
                        warn_fallback("directory contains unexpected inactive role");
                        return false;
                    }
                }
                for (std::size_t i = 0; i < 3; ++i) {
                    if (ent.role_size[i] == 0) continue;
                    const std::uint64_t a0 = ent.role_off[i];
                    const std::uint64_t a1 = a0 + ent.role_size[i];
                    for (std::size_t j = i + 1; j < 3; ++j) {
                        if (ent.role_size[j] == 0) continue;
                        const std::uint64_t b0 = ent.role_off[j];
                        const std::uint64_t b1 = b0 + ent.role_size[j];
                        if (!(a1 <= b0 || b1 <= a0)) {
                            warn_fallback("overlapping role ranges in directory entry");
                            return false;
                        }
                    }
                }
                max_end = std::max(max_end, ent.file_offset + static_cast<std::uint64_t>(ent.total_aligned_bytes));
                dir[idx] = ent;
                ++packed_count;
            }
        }

        if (packed_count == 0) {
            warn_fallback("sidecar contains 0 packed experts");
            return false;
        }
        if (data_end != max_end || sum_payload_bytes != hdr.packed_payload_bytes) {
            warn_fallback("file size or payload total does not match directory bounds");
            return false;
        }

        bool force_full_verify = false;
        std::string verify_raw;
        if (const auto local_rt = active_local_or_server_explicit_options();
            local_rt && local_rt->aos_verify.has_value()) {
            verify_raw = *local_rt->aos_verify;
        } else if (const char * v_env = std::getenv("PPR_AOS_VERIFY"); v_env && *v_env) {
            verify_raw = v_env;
        }
        if (!verify_raw.empty()) {
            std::string vs;
            vs.reserve(verify_raw.size());
            for (unsigned char c : verify_raw) {
                if (!std::isspace(c)) {
                    vs.push_back(static_cast<char>(std::tolower(c)));
                }
            }
            if (vs == "full" || vs == "strict" || vs == "1" || vs == "true") {
                force_full_verify = true;
            } else if (vs != "auto" && vs != "0" && vs != "off" && vs != "false") {
                std::fprintf(stderr,
                             "[ppr-aos] warning: ignoring unknown PPR_AOS_VERIFY='%s' "
                             "(expected auto or full); defaulting to auto\n",
                             verify_raw.c_str());
            }
        }

        constexpr std::int64_t kRacyWindowNs = 2000000000LL;
        auto to_ns = [](std::int64_t sec, std::int64_t nsec) noexcept -> std::int64_t {
            if (sec > (std::numeric_limits<std::int64_t>::max() / 1000000000LL) - 2LL) {
                return std::numeric_limits<std::int64_t>::max();
            }
            return sec * 1000000000LL + nsec;
        };
        bool all_shards_trusted = (hdr.pack_start_ns > 0);
        if (all_shards_trusted) {
            for (std::size_t s = 0; s < shards_.size(); ++s) {
                AosShardIdent live_sid{};
                if (!capture_aos_shard_ident_fd(shards_[s].fd, live_sid) || live_sid != stored_shards[s]) {
                    all_shards_trusted = false;
                    break;
                }
                const std::int64_t m_ns = to_ns(live_sid.mtime_sec, live_sid.mtime_nsec);
                const std::int64_t c_ns = to_ns(live_sid.ctime_sec, live_sid.ctime_nsec);
                // Kernel-maintained ctime must strictly precede pack_start_ns by >= kRacyWindowNs.
                // Preserved mtime from cross-host copies (e.g. adb push / tar -p) may sit ahead of
                // the local clock; reject mtime inside +/- kRacyWindowNs around pack_start_ns while
                // enforcing exact (dev, ino, size, mtime, ctime) identity match above.
                const bool ctime_racy = (hdr.pack_start_ns <= c_ns) ||
                                        ((hdr.pack_start_ns - c_ns) < kRacyWindowNs);
                const bool mtime_in_racy_window =
                    (m_ns <= hdr.pack_start_ns)
                        ? ((hdr.pack_start_ns - m_ns) < kRacyWindowNs)
                        : ((m_ns - hdr.pack_start_ns) < kRacyWindowNs);
                if (ctime_racy || mtime_in_racy_window) {
                    all_shards_trusted = false;
                    break;
                }
            }
        }

        constexpr std::uint64_t kAutoFullVerifyMaxBytes = 256ULL << 20;
        const bool can_auto_verify = (hdr.packed_payload_bytes <= kAutoFullVerifyMaxBytes);

        auto verify_packed_stream = [&](bool from_source_gguf, const char * label) -> bool {
            Sha256 psha;
            static constexpr char kPayloadDomain[] = "PPRAOS01-PAYLOAD-V2";
            psha.update(kPayloadDomain, sizeof(kPayloadDomain));
            auto put_u32 = [&](std::uint32_t v) {
                std::uint8_t b[4] = {
                    static_cast<std::uint8_t>(v & 0xFFU),
                    static_cast<std::uint8_t>((v >> 8) & 0xFFU),
                    static_cast<std::uint8_t>((v >> 16) & 0xFFU),
                    static_cast<std::uint8_t>((v >> 24) & 0xFFU),
                };
                psha.update(b, 4);
            };
            std::vector<std::uint8_t> vbuf;
            for (std::size_t l = 0; l < layers_.size(); ++l) {
                for (std::size_t e = 0; e < experts_; ++e) {
                    const auto & ent = dir[l * experts_ + e];
                    if (!ent.packed()) {
                        continue;
                    }
                    for (std::size_t r = 0; r < 3; ++r) {
                        const std::size_t rsz = ent.role_size[r];
                        if (rsz == 0) {
                            continue;
                        }
                        if (vbuf.size() < rsz) {
                            vbuf.resize(rsz);
                        }
                        ReadResult rr{};
                        if (from_source_gguf) {
                            const auto blk = block(l, e, roles[r]);
                            rr = pread_all(shards_[blk.shard].fd, vbuf.data(), blk.offset, rsz);
                        } else {
                            rr = pread_all(raw_fd, vbuf.data(), ent.file_offset + ent.role_off[r], rsz);
                        }
                        if (rr.error != 0 || rr.bytes != rsz) {
                            warn_fallback(std::string(label) + " read failed during integrity verification");
                            return false;
                        }
                        if (aos_hash_role_bytes(vbuf.data(), rsz) != ent.role_hash[r]) {
                            warn_fallback(std::string(label) + " per-role checksum mismatch (layer=" +
                                          std::to_string(l) + ", expert=" + std::to_string(e) + ")");
                            return false;
                        }
                        put_u32(static_cast<std::uint32_t>(l));
                        put_u32(static_cast<std::uint32_t>(e));
                        const std::uint8_t rb = static_cast<std::uint8_t>(r);
                        psha.update(&rb, 1);
                        put_u32(static_cast<std::uint32_t>(rsz));
                        psha.update(vbuf.data(), rsz);
                    }
                }
            }
            std::array<std::uint8_t, 32> calc{};
            psha.finish(calc.data());
            if (calc != hdr.packed_payload_sha256) {
                warn_fallback(std::string(label) + " packed payload SHA-256 mismatch");
                return false;
            }
            return true;
        };

        if (!all_shards_trusted || force_full_verify) {
            if (!can_auto_verify && !force_full_verify) {
                warn_fallback("source GGUF shard identity changed or within racy timestamp window; "
                              "re-pack sidecar or set PPR_AOS_VERIFY=full to verify large sidecar");
                return false;
            }
            if (!verify_packed_stream(/*from_source_gguf=*/true, "source GGUF")) {
                return false;
            }
        }
        if (can_auto_verify || force_full_verify) {
            if (!verify_packed_stream(/*from_source_gguf=*/false, "AoS sidecar")) {
                return false;
            }
        }

        if (fadv_random_applied_) {
#ifdef POSIX_FADV_RANDOM
            (void) ::posix_fadvise(raw_fd, 0, 0, POSIX_FADV_RANDOM);
#elif defined(__APPLE__) && defined(F_RDAHEAD)
            (void) ::fcntl(raw_fd, F_RDAHEAD, 0);
#endif
        }

        int direct_fd = -1;
#if defined(__APPLE__) && defined(F_NOCACHE)
        const bool aos_direct_align_ok =
            (hdr.align_bytes >= kAosDefaultAlign && (hdr.align_bytes % kAosDefaultAlign) == 0);
#else
        const bool aos_direct_align_ok =
            (hdr.align_bytes >= page_size_ && (hdr.align_bytes % page_size_) == 0);
#endif
        if (allow_direct_probe && aos_direct_align_ok) {
            direct_fd = open_direct_clone(raw_fd, DirectOpenMode::auto_probe);
        }

        aos_fd_ = guard.release();
        aos_direct_fd_ = direct_fd;
        aos_identity_ = ident;
        aos_cache_path_ = cand_path;
        aos_cache_origin_ = origin_tag ? std::string(origin_tag) : std::string("explicit");
        aos_align_bytes_ = hdr.align_bytes;
        aos_packed_experts_ = packed_count;
        aos_dir_ = std::move(dir);

        std::fprintf(stderr,
                     "[ppr-aos] loaded sidecar '%s' (origin=%s, packed_experts=%zu, direct_io=%d, size=%.1f MiB)\n",
                     aos_cache_path_.c_str(), aos_cache_origin_.c_str(), aos_packed_experts_,
                     aos_direct_fd_ >= 0 ? 1 : 0,
                     static_cast<double>(file_size) / (1024.0 * 1024.0));
        return true;
    } catch (const std::exception & ex) {
        std::fprintf(stderr,
                     "[ppr-aos] warning: exception while loading AoS sidecar (%s); "
                     "falling back to original GGUF\n", ex.what());
        return false;
    } catch (...) {
        std::fprintf(stderr,
                     "[ppr-aos] warning: unknown error while loading AoS sidecar; "
                     "falling back to original GGUF\n");
        return false;
    }
}

bool ExpertSource::has_aos_expert(std::size_t layer, std::size_t expert) const noexcept {
    const auto * ent = aos_entry_ptr(layer, expert);
    return ent != nullptr && ent->packed();
}

const AosDirEntry * ExpertSource::aos_entry_ptr(std::size_t layer, std::size_t expert) const noexcept {
    if (!has_aos_cache() || layer >= layers_.size() || expert >= experts_) {
        return nullptr;
    }
    const std::size_t idx = layer * experts_ + expert;
    if (idx >= aos_dir_.size()) {
        return nullptr;
    }
    return &aos_dir_[idx];
}

bool ExpertSource::verify_aos_role_payload(std::size_t layer, std::size_t expert, std::size_t role_idx,
                                           const void * data, std::size_t bytes) const noexcept {
    if (role_idx >= 3 || data == nullptr || layer >= layers_.size() || expert >= experts_) {
        return false;
    }
    const std::size_t idx = layer * experts_ + expert;
    if (idx >= aos_dir_.size()) {
        return false;
    }
    const auto & ent = aos_dir_[idx];
    if (!ent.packed() || ent.role_size[role_idx] != bytes) {
        return false;
    }
    return aos_hash_role_bytes(data, bytes) == ent.role_hash[role_idx];
}

void ExpertSource::disable_aos_runtime(const char * reason) const noexcept {
    const bool was_disabled = aos_runtime_disabled_.exchange(true, std::memory_order_acq_rel);
    if (!was_disabled) {
        std::fprintf(stderr,
                     "[ppr-aos] ERROR: %s; disabling AoS sidecar '%s' and falling back to original GGUF\n",
                     reason ? reason : "payload verification failed",
                     aos_cache_path_.c_str());
    }
}

std::array<std::uint8_t, 32> ExpertSource::aos_model_fingerprint() const {
    return compute_aos_model_fingerprint(*this);
}

void ExpertSource::record_aos_read(std::uint64_t reqs, std::uint64_t bytes, bool direct) const noexcept {
    if (reqs) {
        aos_reads_.fetch_add(reqs, std::memory_order_relaxed);
        if (direct) {
            aos_direct_reads_.fetch_add(reqs, std::memory_order_relaxed);
        }
    }
    if (bytes) {
        aos_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
}

void ExpertSource::verify_aos_identity() const {
    if (aos_fd_ < 0) {
        return;
    }
    fstat_calls_.fetch_add(1, std::memory_order_relaxed);
    if (!(aos_identity_ == get_identity(aos_fd_))) {
        throw Error(Failure::source_changed, "AoS sidecar file identity changed");
    }
}

std::size_t ExpertSource::read_aos_expert(std::size_t layer, std::size_t expert,
                                          void * gate_dst, void * up_dst, void * down_dst,
                                          bool use_direct, std::uint64_t & bytes_read_out,
                                          void * aligned_bounce,
                                          std::size_t aligned_bounce_capacity,
                                          bool verify_block_identity) const {
    bytes_read_out = 0;
    const auto * ent = aos_entry_ptr(layer, expert);
    if (!ent || !ent->packed()) {
        throw Error(Failure::out_of_range,
                    "expert is not packed in AoS sidecar (layer=" + std::to_string(layer) +
                    ", expert=" + std::to_string(expert) + ")");
    }
    void * dsts[3] = {gate_dst, up_dst, down_dst};
    std::size_t payload_bytes = 0;
    std::size_t payload_span = 0;
    int first_role = -1;
    for (std::size_t r = 0; r < 3; ++r) {
        if (ent->role_size[r] == 0) {
            continue;
        }
        if (dsts[r] == nullptr) {
            throw Error(Failure::out_of_range,
                        "null destination buffer for AoS role " + std::string(role_name(roles[r])));
        }
        if (first_role < 0 && ent->role_off[r] == 0) {
            first_role = static_cast<int>(r);
        }
        payload_bytes += ent->role_size[r];
        payload_span = std::max<std::size_t>(
            payload_span, static_cast<std::size_t>(ent->role_off[r]) + ent->role_size[r]);
    }
    if (payload_bytes == 0 || payload_span == 0) {
        throw Error(Failure::invalid_metadata, "empty AoS directory entry");
    }

    if (verify_block_identity) {
        verify_aos_identity();
    }

    const bool direct_read = use_direct && aos_direct_fd_ >= 0;
    const int fd = direct_read ? aos_direct_fd_ : aos_fd_;
#if defined(__APPLE__) && defined(F_NOCACHE)
    const std::size_t align = std::max<std::size_t>(
        kAosDefaultAlign, static_cast<std::size_t>(aos_align_bytes_));
#else
    const std::size_t align = std::max<std::size_t>(
        static_cast<std::size_t>(page_size_), static_cast<std::size_t>(aos_align_bytes_));
#endif
    const std::size_t aligned_len = static_cast<std::size_t>(ent->total_aligned_bytes);

    // Check whether destination pointers form one contiguous [role0 | role1 | role2] region.
    bool dsts_contiguous = (first_role >= 0);
    unsigned char * contig_base = dsts_contiguous
        ? static_cast<unsigned char *>(dsts[first_role])
        : nullptr;
    if (dsts_contiguous) {
        for (std::size_t r = 0; r < 3; ++r) {
            if (ent->role_size[r] == 0) continue;
            if (static_cast<unsigned char *>(dsts[r]) != contig_base + ent->role_off[r]) {
                dsts_contiguous = false;
                break;
            }
        }
    }

    record_read_request(1);
    ReadResult res{};
    std::size_t read_len = 0;
    bool zero_bounce = false;

    if (!direct_read && dsts_contiguous) {
        // Buffered 0-bounce fast path: read exact contiguous payload directly into caller buffer.
        read_len = payload_span;
        res = pread_all(fd, contig_base, ent->file_offset, read_len);
        zero_bounce = true;
    } else if (direct_read && dsts_contiguous &&
               aligned_bounce != nullptr && aligned_bounce == contig_base &&
               aligned_bounce_capacity >= aligned_len &&
               (reinterpret_cast<std::uintptr_t>(contig_base) & (align - 1U)) == 0) {
        // O_DIRECT 0-bounce fast path: caller explicitly provided a 4K-aligned staging buffer
        // with >= total_aligned_bytes capacity.
        read_len = aligned_len;
        res = pread_all(fd, contig_base, ent->file_offset, read_len);
        zero_bounce = true;
    } else {
        read_len = direct_read ? aligned_len : payload_span;
        unsigned char * buf = nullptr;
        if (aligned_bounce != nullptr && aligned_bounce_capacity >= read_len &&
            (!direct_read || (reinterpret_cast<std::uintptr_t>(aligned_bounce) & (align - 1U)) == 0)) {
            buf = static_cast<unsigned char *>(aligned_bounce);
        } else {
            thread_local ThreadDirectBounce bounce;
            buf = bounce.ensure(std::max(read_len, align), align);
            if (!buf) {
                throw Error(Failure::allocation, "failed to allocate AoS aligned bounce buffer", 0, ENOMEM);
            }
        }
        res = pread_all(fd, buf, ent->file_offset, read_len);
        if (res.error == 0 && res.bytes >= payload_span) {
            for (std::size_t r = 0; r < 3; ++r) {
                if (ent->role_size[r] == 0) continue;
                std::memcpy(dsts[r], buf + ent->role_off[r], ent->role_size[r]);
            }
        }
    }
    (void) zero_bounce;

    if (res.error != 0 || res.bytes < (direct_read ? aligned_len : payload_span)) {
        throw Error(res.error ? Failure::io : Failure::short_read,
                    "AoS expert read failed for layer " + std::to_string(layer) +
                    ", expert " + std::to_string(expert),
                    res.bytes, res.error, ent->file_offset);
    }

    bytes_read_out = res.bytes;
    record_aos_read(1, res.bytes, direct_read);

    if (verify_block_identity) {
        verify_aos_identity();
    }
    // P1-1: Verify per-role XXH64 content digest BEFORE returning to caller.
    // On any mismatch or invalid quantized row, discard ALL AoS bytes for this expert,
    // disable AoS for the remainder of the process, and transparently re-read from intact GGUF.
    bool aos_payload_ok = true;
    for (std::size_t r = 0; r < 3; ++r) {
        if (ent->role_size[r] == 0) continue;
        const auto & blk = layers_[layer][r];
        if (!verify_aos_role_payload(layer, expert, r, dsts[r], ent->role_size[r]) ||
            !ggml_validate_row_data(blk.type, dsts[r], ent->role_size[r])) {
            aos_payload_ok = false;
            break;
        }
    }
    if (!aos_payload_ok) {
        disable_aos_runtime("runtime AoS expert payload checksum mismatch");
        std::size_t fallback_total = 0;
        for (std::size_t r = 0; r < 3; ++r) {
            if (ent->role_size[r] == 0) continue;
            const std::size_t got = read_contiguous(
                layer, expert, 1, roles[r], dsts[r], ent->role_size[r],
                /*verify_block_identity=*/true, /*use_direct=*/false);
            fallback_total += got;
        }
        bytes_read_out = fallback_total;
        return fallback_total;
    }
    if (!direct_read && fadv_dontneed_enabled_) {
#ifdef POSIX_FADV_DONTNEED
        const int rc = ::posix_fadvise(aos_fd_,
                                       static_cast<off_t>(ent->file_offset),
                                       static_cast<off_t>(ent->total_aligned_bytes),
                                       POSIX_FADV_DONTNEED);
        if (rc != 0) {
            fadv_dontneed_failed_.fetch_add(1, std::memory_order_relaxed);
        } else {
            fadv_dontneed_calls_.fetch_add(1, std::memory_order_relaxed);
            fadv_dontneed_bytes_.fetch_add(ent->total_aligned_bytes, std::memory_order_relaxed);
        }
#endif
    }
    return payload_bytes;
}

} // namespace ppr
