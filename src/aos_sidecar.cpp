#include "ppr/aos_sidecar.hpp"
#include "ppr/expert_source.hpp"
#include "sha256_port.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

namespace ppr {
namespace {

void write_u16_le(std::uint8_t * p, std::uint16_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
}

void write_u32_le(std::uint8_t * p, std::uint32_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFU);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFU);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFU);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFU);
}

void write_u64_le(std::uint8_t * p, std::uint64_t v) noexcept {
    for (std::size_t i = 0; i < 8; ++i) {
        p[i] = static_cast<std::uint8_t>((v >> (i * 8U)) & 0xFFU);
    }
}

std::uint16_t read_u16_le(const std::uint8_t * p) noexcept {
    return static_cast<std::uint16_t>(p[0]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8U);
}

std::uint32_t read_u32_le(const std::uint8_t * p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) |
           (static_cast<std::uint32_t>(p[3]) << 24U);
}

std::uint64_t read_u64_le(const std::uint8_t * p) noexcept {
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(p[i]) << (i * 8U);
    }
    return v;
}

void hash_u8(Sha256 & sha, std::uint8_t v) {
    sha.update(&v, 1);
}

void hash_u32(Sha256 & sha, std::uint32_t v) {
    std::uint8_t buf[4];
    write_u32_le(buf, v);
    sha.update(buf, sizeof(buf));
}

void hash_u64(Sha256 & sha, std::uint64_t v) {
    std::uint8_t buf[8];
    write_u64_le(buf, v);
    sha.update(buf, sizeof(buf));
}

void hash_i64(Sha256 & sha, std::int64_t v) {
    hash_u64(sha, static_cast<std::uint64_t>(v));
}

std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t a) {
    if (a == 0) {
        return v;
    }
    const std::uint64_t rem = v % a;
    if (rem == 0) {
        return v;
    }
    const std::uint64_t pad = a - rem;
    if (pad > std::numeric_limits<std::uint64_t>::max() - v) {
        throw Error(Failure::invalid_metadata, "AoS sidecar offset overflow");
    }
    return v + pad;
}

bool write_all_fd(int fd, const void * data, std::size_t bytes, int & err_out) noexcept {
    const auto * p = static_cast<const std::uint8_t *>(data);
    std::size_t done = 0;
    while (done < bytes) {
        constexpr std::size_t kMaxChunk = 0x7ffff000ULL;
        const ssize_t n = ::write(fd, p + done, std::min(bytes - done, kMaxChunk));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            err_out = (n < 0) ? errno : EIO;
            return false;
        }
    }
    return true;
}

bool layer_has_scales(const ExpertSource & source, std::size_t layer) {
    for (const auto role : roles) {
        if (!source.has_role(layer, role)) {
            continue;
        }
        if (source.scale_info(layer, role, ScaleKind::weight).present ||
            source.scale_info(layer, role, ScaleKind::input).present) {
            return true;
        }
    }
    return false;
}

void fsync_parent_dir_best_effort(const std::string & path) noexcept {
    const auto slash = path.find_last_of('/');
    const std::string dir = (slash == std::string::npos)
        ? std::string(".")
        : (slash == 0 ? std::string("/") : path.substr(0, slash));
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void) ::fsync(dfd);
        ::close(dfd);
    }
}

bool pread_exact_fd(int fd, void * dst, std::size_t bytes, std::uint64_t offset) noexcept {
    if (fd < 0) {
        return false;
    }
    auto * p = static_cast<std::uint8_t *>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
        if (n > 0) {
            done += static_cast<std::size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

std::atomic<std::uint64_t> g_tmp_seq{0};

} // namespace

std::array<std::uint8_t, 32> compute_aos_model_fingerprint(const ExpertSource & source) {
    Sha256 sha;
    static constexpr char kDomain[] = "PPRAOS01-FP-V2";
    sha.update(kDomain, sizeof(kDomain));

    const auto & arch = source.architecture();
    hash_u32(sha, static_cast<std::uint32_t>(arch.size()));
    if (!arch.empty()) {
        sha.update(arch.data(), arch.size());
    }

    hash_u64(sha, static_cast<std::uint64_t>(source.shard_count()));
    for (std::size_t s = 0; s < source.shard_count(); ++s) {
        hash_u64(sha, source.shard_identity(s).size);
    }

    hash_u32(sha, static_cast<std::uint32_t>(source.layers()));
    hash_u32(sha, static_cast<std::uint32_t>(source.experts()));
    hash_u64(sha, source.tensor_count());
    hash_u64(sha, source.expert_bytes());

    for (std::size_t l = 0; l < source.layers(); ++l) {
        hash_u8(sha, static_cast<std::uint8_t>(source.layer_layout(l)));
        const std::size_t n_exp = source.layer_experts(l);
        hash_u32(sha, static_cast<std::uint32_t>(n_exp));
        if (!source.is_moe_layer(l)) {
            continue;
        }
        for (const auto role : roles) {
            const bool present = source.has_role(l, role);
            hash_u8(sha, present ? 1U : 0U);
            if (!present) {
                continue;
            }
            const auto blk0 = source.block(l, 0, role);
            hash_u32(sha, static_cast<std::uint32_t>(blk0.type));
            hash_i64(sha, blk0.shape[0]);
            hash_i64(sha, blk0.shape[1]);
            hash_u64(sha, static_cast<std::uint64_t>(blk0.row_bytes));
            hash_u64(sha, static_cast<std::uint64_t>(blk0.bytes));
            hash_u32(sha, blk0.shard);
            hash_u64(sha, blk0.offset);
            const auto sw = source.scale_info(l, role, ScaleKind::weight);
            const auto si = source.scale_info(l, role, ScaleKind::input);
            hash_u8(sha, sw.present ? 1U : 0U);
            hash_u8(sha, si.present ? 1U : 0U);
        }
    }

    // P1-2: Hash deterministic weight payload samples (first & last MoE block slices per shard,
    // plus shard header/tail 4 KiB) so replacing a GGUF with a same-shape/same-quant fine-tune
    // can never alias an existing PPRAOS01 sidecar.
    constexpr std::size_t kSampleBytes = 4096;
    std::uint8_t sample_buf[kSampleBytes];
    struct ShardSpan {
        bool has_blk = false;
        std::uint64_t first_off = 0;
        std::size_t first_len = 0;
        std::uint64_t last_off = 0;
        std::size_t last_len = 0;
    };
    std::vector<ShardSpan> spans(source.shard_count());
    for (std::size_t l = 0; l < source.layers(); ++l) {
        if (!source.is_moe_layer(l) || source.layer_experts(l) == 0) {
            continue;
        }
        const std::size_t last_e = source.layer_experts(l) - 1;
        for (const auto role : roles) {
            if (!source.has_role(l, role)) {
                continue;
            }
            const auto b0 = source.block(l, 0, role);
            const auto b1 = source.block(l, last_e, role);
            if (b0.shard < spans.size()) {
                auto & sp = spans[b0.shard];
                if (!sp.has_blk || b0.offset < sp.first_off) {
                    sp.first_off = b0.offset;
                    sp.first_len = std::min<std::size_t>(b0.bytes, kSampleBytes);
                }
                const std::uint64_t end0 = b0.offset + b0.bytes;
                if (!sp.has_blk || end0 > sp.last_off + sp.last_len) {
                    sp.last_len = std::min<std::size_t>(b0.bytes, kSampleBytes);
                    sp.last_off = end0 - sp.last_len;
                }
                sp.has_blk = true;
            }
            if (b1.shard < spans.size()) {
                auto & sp = spans[b1.shard];
                if (!sp.has_blk || b1.offset < sp.first_off) {
                    sp.first_off = b1.offset;
                    sp.first_len = std::min<std::size_t>(b1.bytes, kSampleBytes);
                }
                const std::uint64_t end1 = b1.offset + b1.bytes;
                if (!sp.has_blk || end1 > sp.last_off + sp.last_len) {
                    sp.last_len = std::min<std::size_t>(b1.bytes, kSampleBytes);
                    sp.last_off = end1 - sp.last_len;
                }
                sp.has_blk = true;
            }
        }
    }
    for (std::size_t s = 0; s < source.shard_count(); ++s) {
        const int sfd = source.shard_fd(s);
        const std::uint64_t ssz = source.shard_identity(s).size;
        const std::size_t hdr_n = static_cast<std::size_t>(std::min<std::uint64_t>(ssz, kSampleBytes));
        hash_u64(sha, hdr_n);
        if (hdr_n > 0 && pread_exact_fd(sfd, sample_buf, hdr_n, 0)) {
            sha.update(sample_buf, hdr_n);
        }
        const auto & sp = spans[s];
        hash_u8(sha, sp.has_blk ? 1U : 0U);
        if (sp.has_blk) {
            hash_u64(sha, sp.first_off);
            hash_u64(sha, sp.first_len);
            if (sp.first_len > 0 && pread_exact_fd(sfd, sample_buf, sp.first_len, sp.first_off)) {
                sha.update(sample_buf, sp.first_len);
            }
            hash_u64(sha, sp.last_off);
            hash_u64(sha, sp.last_len);
            if (sp.last_len > 0 && pread_exact_fd(sfd, sample_buf, sp.last_len, sp.last_off)) {
                sha.update(sample_buf, sp.last_len);
            }
        }
    }

    std::array<std::uint8_t, 32> digest{};
    sha.finish(digest.data());
    return digest;
}

void encode_aos_header(const AosHeader & hdr, std::uint8_t out[kAosHeaderBytes]) noexcept {
    std::memcpy(out, hdr.magic.data(), 8);
    write_u16_le(out + 8, hdr.version);
    write_u16_le(out + 10, hdr.flags);
    write_u32_le(out + 12, hdr.align_bytes);
    write_u32_le(out + 16, hdr.n_layers);
    write_u32_le(out + 20, hdr.n_experts);
    write_u32_le(out + 24, hdr.dir_offset);
    write_u32_le(out + 28, hdr.dir_entries);
    std::memcpy(out + 32, hdr.model_fingerprint.data(), 32);
}

bool decode_aos_header(const std::uint8_t in[kAosHeaderBytes], AosHeader & out) noexcept {
    std::memcpy(out.magic.data(), in, 8);
    out.version = read_u16_le(in + 8);
    out.flags = read_u16_le(in + 10);
    out.align_bytes = read_u32_le(in + 12);
    out.n_layers = read_u32_le(in + 16);
    out.n_experts = read_u32_le(in + 20);
    out.dir_offset = read_u32_le(in + 24);
    out.dir_entries = read_u32_le(in + 28);
    std::memcpy(out.model_fingerprint.data(), in + 32, 32);
    return out.magic == kAosMagic;
}

void encode_aos_dir_entry(const AosDirEntry & ent, std::uint8_t out[kAosDirEntryBytes]) noexcept {
    write_u64_le(out + 0, ent.file_offset);
    write_u32_le(out + 8, ent.role_off[0]);
    write_u32_le(out + 12, ent.role_off[1]);
    write_u32_le(out + 16, ent.role_off[2]);
    write_u32_le(out + 20, ent.role_size[0]);
    write_u32_le(out + 24, ent.role_size[1]);
    write_u32_le(out + 28, ent.role_size[2]);
    write_u32_le(out + 32, ent.total_aligned_bytes);
    write_u32_le(out + 36, ent.flags);
}

void decode_aos_dir_entry(const std::uint8_t in[kAosDirEntryBytes], AosDirEntry & out) noexcept {
    out.file_offset = read_u64_le(in + 0);
    out.role_off[0] = read_u32_le(in + 8);
    out.role_off[1] = read_u32_le(in + 12);
    out.role_off[2] = read_u32_le(in + 16);
    out.role_size[0] = read_u32_le(in + 20);
    out.role_size[1] = read_u32_le(in + 24);
    out.role_size[2] = read_u32_le(in + 28);
    out.total_aligned_bytes = read_u32_le(in + 32);
    out.flags = read_u32_le(in + 36);
}

AosPackStats pack_aos_sidecar(const ExpertSource & source,
                              const std::string & out_path,
                              const AosPackOptions & options) {
    if (out_path.empty()) {
        throw Error(Failure::invalid_metadata, "empty AoS sidecar output path");
    }
    // P1-3: Never allow overwriting any read-only input GGUF shard in place.
    if (out_path == source.model_path()) {
        throw Error(Failure::invalid_metadata,
                    "AoS sidecar output path must not overwrite the input GGUF file");
    }
    {
        struct stat out_st{};
        if (::stat(out_path.c_str(), &out_st) == 0) {
            for (std::size_t s = 0; s < source.shard_count(); ++s) {
                const auto sid = source.shard_identity(s);
                if (static_cast<std::uint64_t>(out_st.st_dev) == sid.device &&
                    static_cast<std::uint64_t>(out_st.st_ino) == sid.inode) {
                    throw Error(Failure::invalid_metadata,
                                "AoS sidecar output path resolves to input GGUF shard " +
                                std::to_string(s) + "; refusing to overwrite read-only model");
                }
            }
        }
    }
    const std::uint32_t align = options.align_bytes;
    if (align < kAosDefaultAlign || (align & (align - 1U)) != 0U) {
        throw Error(Failure::invalid_metadata,
                    "AoS sidecar align_bytes must be a power of 2 >= 4096");
    }
    const std::size_t n_layers = source.layers();
    const std::size_t n_experts = source.experts();
    if (n_layers == 0 || n_experts == 0 ||
        n_layers > std::numeric_limits<std::uint32_t>::max() ||
        n_experts > std::numeric_limits<std::uint32_t>::max() ||
        n_layers > std::numeric_limits<std::uint32_t>::max() / n_experts) {
        throw Error(Failure::invalid_metadata, "model dimensions exceed PPRAOS01 directory bounds");
    }

    std::vector<bool> pack_layer(n_layers, false);
    if (options.layer_ranges.empty()) {
        for (std::size_t l = 0; l < n_layers; ++l) {
            if (source.is_moe_layer(l)) {
                pack_layer[l] = true;
            }
        }
    } else {
        for (const auto & [l0, l1] : options.layer_ranges) {
            if (l0 > l1 || l1 >= n_layers) {
                throw Error(Failure::out_of_range,
                            "AoS --layers range [" + std::to_string(l0) + "-" + std::to_string(l1) +
                            "] is out of bounds for model with " + std::to_string(n_layers) + " layers");
            }
            for (std::size_t l = l0; l <= l1; ++l) {
                if (source.is_moe_layer(l)) {
                    pack_layer[l] = true;
                }
            }
        }
    }

    const std::size_t dir_entries = n_layers * n_experts;
    const std::uint64_t dir_bytes = static_cast<std::uint64_t>(dir_entries) * kAosDirEntryBytes;
    const std::uint64_t data_start = align_up_u64(kAosHeaderBytes + dir_bytes, align);

    AosPackStats stats{};
    stats.model_fingerprint = compute_aos_model_fingerprint(source);

    std::vector<AosDirEntry> dir(dir_entries);
    std::uint64_t cur_off = data_start;
    bool is_partial = false;

    std::vector<std::size_t> layers_to_pack;
    layers_to_pack.reserve(n_layers);

    for (std::size_t l = 0; l < n_layers; ++l) {
        if (!source.is_moe_layer(l)) {
            continue;
        }
        ++stats.total_moe_layers;
        if (!pack_layer[l]) {
            is_partial = true;
            continue;
        }
        if (layer_has_scales(source, l)) {
            ++stats.skipped_scaled_layers;
            is_partial = true;
            continue;
        }

        std::uint32_t role_off[3] = {0, 0, 0};
        std::uint32_t role_size[3] = {0, 0, 0};
        std::uint32_t role_mask = 0;
        std::uint64_t cursor = 0;
        bool fits_u32 = true;
        for (std::size_t r = 0; r < 3; ++r) {
            if (!source.has_role(l, roles[r])) {
                continue;
            }
            const auto blk = source.block(l, 0, roles[r]);
            if (blk.bytes > std::numeric_limits<std::uint32_t>::max() ||
                cursor > std::numeric_limits<std::uint32_t>::max() - blk.bytes) {
                fits_u32 = false;
                break;
            }
            role_off[r] = static_cast<std::uint32_t>(cursor);
            role_size[r] = static_cast<std::uint32_t>(blk.bytes);
            cursor += blk.bytes;
            role_mask |= (1U << r);
        }
        const std::uint64_t aligned_blk = align_up_u64(cursor, align);
        if (!fits_u32 || cursor == 0 || aligned_blk > std::numeric_limits<std::uint32_t>::max()) {
            is_partial = true;
            continue;
        }

        const std::size_t n_exp_l = source.layer_experts(l);
        for (std::size_t e = 0; e < n_exp_l; ++e) {
            AosDirEntry ent{};
            ent.file_offset = cur_off;
            for (std::size_t r = 0; r < 3; ++r) {
                ent.role_off[r] = role_off[r];
                ent.role_size[r] = role_size[r];
            }
            ent.total_aligned_bytes = static_cast<std::uint32_t>(aligned_blk);
            ent.flags = role_mask;
            dir[l * n_experts + e] = ent;

            if (aligned_blk > std::numeric_limits<std::uint64_t>::max() - cur_off) {
                throw Error(Failure::invalid_metadata, "AoS sidecar total file size overflow");
            }
            cur_off += aligned_blk;
            ++stats.packed_experts;
            stats.payload_bytes += cursor;
            stats.aligned_data_bytes += aligned_blk;
        }
        layers_to_pack.push_back(l);
        ++stats.packed_layers;
    }

    if (stats.packed_experts == 0) {
        throw Error(Failure::invalid_metadata,
                    "no packable unscaled MoE experts selected for AoS sidecar (0 experts)");
    }

    AosHeader hdr{};
    hdr.magic = kAosMagic;
    hdr.version = kAosVersion;
    hdr.flags = is_partial ? kAosHeaderFlagPartialLayers : 0U;
    hdr.align_bytes = align;
    hdr.n_layers = static_cast<std::uint32_t>(n_layers);
    hdr.n_experts = static_cast<std::uint32_t>(n_experts);
    hdr.dir_offset = static_cast<std::uint32_t>(kAosHeaderBytes);
    hdr.dir_entries = static_cast<std::uint32_t>(dir_entries);
    hdr.model_fingerprint = stats.model_fingerprint;

    std::uint8_t hdr_raw[kAosHeaderBytes];
    encode_aos_header(hdr, hdr_raw);

    std::vector<std::uint8_t> dir_raw(static_cast<std::size_t>(dir_bytes));
    for (std::size_t i = 0; i < dir_entries; ++i) {
        encode_aos_dir_entry(dir[i], dir_raw.data() + i * kAosDirEntryBytes);
    }

    // Compute trailing SHA-256 over Header || Directory Table.
    Sha256 trailer_sha;
    trailer_sha.update(hdr_raw, sizeof(hdr_raw));
    if (!dir_raw.empty()) {
        trailer_sha.update(dir_raw.data(), dir_raw.size());
    }
    std::uint8_t trailer_digest[kAosTrailerBytes];
    trailer_sha.finish(trailer_digest);

    const std::uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path =
        out_path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) +
        (seq > 0 ? ("." + std::to_string(seq)) : std::string{});

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) {
        throw Error(Failure::io, "cannot create temporary AoS sidecar " + tmp_path, 0, errno);
    }

    bool committed = false;
    struct TmpCleanup {
        int & fd_ref;
        const std::string & path_ref;
        bool & committed_ref;
        ~TmpCleanup() {
            if (fd_ref >= 0) {
                ::close(fd_ref);
                fd_ref = -1;
            }
            if (!committed_ref) {
                (void) ::unlink(path_ref.c_str());
            }
        }
    } cleanup{fd, tmp_path, committed};

    auto fail_write = [&](int err, const char * stage) {
        throw Error(Failure::io, std::string("failed writing AoS sidecar ") + stage, 0, err);
    };

    int werr = 0;
    if (!write_all_fd(fd, hdr_raw, sizeof(hdr_raw), werr)) {
        fail_write(werr, "header");
    }
    if (!dir_raw.empty() && !write_all_fd(fd, dir_raw.data(), dir_raw.size(), werr)) {
        fail_write(werr, "directory");
    }
    const std::size_t pad_bytes = static_cast<std::size_t>(data_start - (kAosHeaderBytes + dir_bytes));
    if (pad_bytes > 0) {
        std::vector<std::uint8_t> zeros(pad_bytes, 0);
        if (!write_all_fd(fd, zeros.data(), zeros.size(), werr)) {
            fail_write(werr, "header padding");
        }
    }

    // Stream layer-by-layer with bounded RAM (read_buf + write_buf <= max_ram_bytes).
    const std::size_t ram_cap = std::max<std::size_t>(options.max_ram_bytes, 8ULL << 20);
    const std::size_t half_ram = ram_cap / 2U;
    std::vector<std::uint8_t> read_buf;
    std::vector<std::uint8_t> write_buf;
    std::uint64_t bytes_written = data_start;

    for (std::size_t li = 0; li < layers_to_pack.size(); ++li) {
        const std::size_t l = layers_to_pack[li];
        const std::size_t n_exp_l = source.layer_experts(l);
        const auto & ent0 = dir[l * n_experts];
        const std::size_t blk_aligned = ent0.total_aligned_bytes;

        std::size_t max_role_sz = 0;
        for (std::size_t r = 0; r < 3; ++r) {
            max_role_sz = std::max<std::size_t>(max_role_sz, ent0.role_size[r]);
        }
        // Choose chunk_exps so both write_buf (chunk * blk_aligned) and read_buf (chunk * max_role_sz)
        // stay strictly within half_ram (total <= max_ram_bytes).
        const std::size_t max_by_write = std::max<std::size_t>(1, half_ram / std::max<std::size_t>(1, blk_aligned));
        const std::size_t max_by_read = std::max<std::size_t>(1, half_ram / std::max<std::size_t>(1, max_role_sz));
        const std::size_t chunk_exps = std::min<std::size_t>(n_exp_l, std::min(max_by_write, max_by_read));

        if (write_buf.size() < chunk_exps * blk_aligned) {
            write_buf.resize(chunk_exps * blk_aligned);
        }
        if (read_buf.size() < chunk_exps * max_role_sz) {
            read_buf.resize(chunk_exps * max_role_sz);
        }

        for (std::size_t e0 = 0; e0 < n_exp_l; e0 += chunk_exps) {
            const std::size_t count = std::min(chunk_exps, n_exp_l - e0);
            const std::size_t out_chunk_bytes = count * blk_aligned;
            std::memset(write_buf.data(), 0, out_chunk_bytes);

            for (std::size_t r = 0; r < 3; ++r) {
                const std::size_t rsz = ent0.role_size[r];
                if (rsz == 0) {
                    continue;
                }
                const std::size_t roff = ent0.role_off[r];
                const std::size_t need = count * rsz;
                const std::size_t got = source.read_contiguous(
                    l, e0, count, roles[r], read_buf.data(), need,
                    /*verify_block_identity=*/true, /*use_direct=*/false);
                if (got != need) {
                    throw Error(Failure::short_read,
                                "short read while packing layer " + std::to_string(l) +
                                " role " + role_name(roles[r]), got);
                }
                for (std::size_t i = 0; i < count; ++i) {
                    std::memcpy(write_buf.data() + i * blk_aligned + roff,
                                read_buf.data() + i * rsz, rsz);
                }
            }

            if (!write_all_fd(fd, write_buf.data(), out_chunk_bytes, werr)) {
                fail_write(werr, "expert payload");
            }
            bytes_written += out_chunk_bytes;
        }

        if (options.progress_cb) {
            options.progress_cb(li + 1, layers_to_pack.size(), bytes_written);
        }
    }

    if (!write_all_fd(fd, trailer_digest, sizeof(trailer_digest), werr)) {
        fail_write(werr, "SHA-256 trailer");
    }
    bytes_written += sizeof(trailer_digest);
    stats.final_file_bytes = bytes_written;

    if (::fsync(fd) != 0) {
        throw Error(Failure::io, "fsync failed on temporary AoS sidecar " + tmp_path, 0, errno);
    }
    if (::close(fd) != 0) {
        fd = -1;
        throw Error(Failure::io, "close failed on temporary AoS sidecar " + tmp_path, 0, errno);
    }
    fd = -1;

    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        throw Error(Failure::io,
                    "atomic rename failed from " + tmp_path + " to " + out_path, 0, errno);
    }
    committed = true;
    fsync_parent_dir_best_effort(out_path);
    return stats;
}

} // namespace ppr
