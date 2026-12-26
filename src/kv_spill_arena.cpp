#include "ppr/kv_spill_arena.hpp"

#include "sha256_port.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#endif

namespace ppr {
namespace {

constexpr std::uint64_t kArenaHeaderMagic = 0x505052414B563032ULL; // "PPRAKV02"
constexpr std::uint32_t kArenaVersion = 2;
constexpr std::size_t kHeaderSize = 128;
constexpr std::size_t kCkptSubHdrSize = 48;
constexpr std::size_t kMaxArenaPwritevBytes = 1ULL << 30; // 1 GiB contiguous cap (below Linux 2 GiB MAX_RW_COUNT)
constexpr std::size_t kAtomicFileChunkBytes = 16ULL << 20; // 16 MiB chunks for atomic slot save
constexpr std::size_t kDirectIoChunkBytes   = 16ULL << 20; // 16 MiB aligned bounce cap for O_DIRECT
constexpr std::size_t kMaxIovBatch = 512;

std::size_t align_up_sz(std::size_t v, std::size_t align) noexcept {
    if (align <= 1) {
        return v;
    }
    const std::size_t rem = v % align;
    return rem == 0 ? v : (v + (align - rem));
}

struct AlignedDirectBuf {
    std::uint8_t * ptr = nullptr;
    std::size_t    cap = 0;
    std::size_t    align = 4096;

    AlignedDirectBuf() = default;
    AlignedDirectBuf(const AlignedDirectBuf &) = delete;
    AlignedDirectBuf & operator=(const AlignedDirectBuf &) = delete;
    ~AlignedDirectBuf() { release(); }

    void release() noexcept {
        if (ptr) {
#ifdef _WIN32
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0;
        }
    }

    bool ensure(std::size_t bytes, std::size_t req_align) noexcept {
        if (bytes == 0) {
            return true;
        }
        const std::size_t eff_align = std::max<std::size_t>(4096, req_align);
        const std::size_t aligned_bytes = align_up_sz(bytes, eff_align);
        if (ptr && cap >= aligned_bytes && align >= eff_align) {
            return true;
        }
        void * new_p = nullptr;
#ifdef _WIN32
        new_p = _aligned_malloc(aligned_bytes, eff_align);
        if (!new_p) {
            return false;
        }
#else
        if (::posix_memalign(&new_p, eff_align, aligned_bytes) != 0 || !new_p) {
            return false;
        }
#endif
        release();
        ptr = static_cast<std::uint8_t *>(new_p);
        cap = aligned_bytes;
        align = eff_align;
        return true;
    }
};

// Fixed 4 KiB zero buffer used only for zero-copy slot-boundary padding between adjacent records.
alignas(64) constexpr std::uint8_t kZeroPadBuf[4096] = {};

void set_thread_idle_ioprio() noexcept {
#if defined(__linux__) && defined(SYS_ioprio_set)
    constexpr int kWhoProcess = 1;
    constexpr int kClassIdle = 3;
    constexpr int kShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, 0, (kClassIdle << kShift) | 0);
#endif
}

void drop_file_page_cache(int fd, std::uint64_t offset, std::uint64_t len) noexcept {
    if (fd < 0 || len == 0) {
        return;
    }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    (void) ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
#else
    (void) offset;
#endif
}

void configure_fd_nocache(int fd) noexcept {
#if defined(__APPLE__) && defined(F_NOCACHE)
    (void) ::fcntl(fd, F_NOCACHE, 1);
#else
    (void) fd;
#endif
}

void configure_fd_nocow(int fd) noexcept {
#if defined(__linux__) && defined(FS_IOC_GETFLAGS) && defined(FS_IOC_SETFLAGS) && defined(FS_NOCOW_FL)
    if (fd < 0) {
        return;
    }
    long flags = 0;
    if (::ioctl(fd, FS_IOC_GETFLAGS, &flags) == 0) {
        flags |= static_cast<long>(FS_NOCOW_FL);
        (void) ::ioctl(fd, FS_IOC_SETFLAGS, &flags);
    }
#else
    (void) fd;
#endif
}

// Opt 4b: Process-wide per-physical-device background write in-flight budget ledger.
// Arenas on the same physical block device share max_device_inflight_bytes; arenas on
// separate physical devices operate with independent full budgets.
class DeviceIoBudgetRegistry {
public:
    static DeviceIoBudgetRegistry & instance() {
        static DeviceIoBudgetRegistry reg;
        return reg;
    }

    std::uint64_t acquire(const std::string & dev_id,
                          std::uint64_t req_bytes,
                          std::uint64_t cap_bytes,
                          const std::atomic<bool> & stop_flag,
                          bool & waited_out) {
        waited_out = false;
        if (dev_id.empty() || req_bytes == 0 || cap_bytes == 0) {
            return 0;
        }
        const std::uint64_t grant = std::min(req_bytes, cap_bytes);
        auto slot = get_slot(dev_id);
        std::unique_lock<std::mutex> lk(slot->mu);
        while (!stop_flag.load(std::memory_order_acquire) &&
               slot->inflight_bytes + grant > cap_bytes) {
            waited_out = true;
            slot->cv.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                return stop_flag.load(std::memory_order_acquire) ||
                       slot->inflight_bytes + grant <= cap_bytes;
            });
        }
        if (stop_flag.load(std::memory_order_acquire)) {
            return 0;
        }
        slot->inflight_bytes += grant;
        return grant;
    }

    void release(const std::string & dev_id, std::uint64_t granted_bytes) {
        if (dev_id.empty() || granted_bytes == 0) {
            return;
        }
        auto slot = get_slot(dev_id);
        {
            std::lock_guard<std::mutex> lk(slot->mu);
            slot->inflight_bytes = (slot->inflight_bytes >= granted_bytes)
                ? (slot->inflight_bytes - granted_bytes) : 0ULL;
        }
        slot->cv.notify_all();
    }

private:
    struct DeviceSlot {
        std::mutex mu;
        std::condition_variable cv;
        std::uint64_t inflight_bytes = 0;
    };

    std::shared_ptr<DeviceSlot> get_slot(const std::string & dev_id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto & ptr = slots_[dev_id];
        if (!ptr) {
            ptr = std::make_shared<DeviceSlot>();
        }
        return ptr;
    }

    std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<DeviceSlot>> slots_;
};

bool preallocate_zero_write(int fd, std::uint64_t bytes, bool set_logical_size = false) noexcept {
    if (fd < 0 || bytes == 0) {
        return false;
    }
#if defined(__linux__)
    // Reserve contiguous unwritten extents without writing zeros to storage.
    // For O_DIRECT arenas, omit FALLOC_FL_KEEP_SIZE so logical file size matches exact_arena_bytes
    // and 4K-aligned tail preads never hit short EOF.
    const int mode = set_logical_size ? 0 : FALLOC_FL_KEEP_SIZE;
    if (::fallocate(fd, mode, 0, static_cast<off_t>(bytes)) == 0) {
        return true;
    }
    // Fallback for filesystems without fallocate support (e.g. tmpfs/older FS):
    // set sparse logical size; write-time ENOSPC is handled explicitly fail-closed.
    return ::ftruncate(fd, static_cast<off_t>(bytes)) == 0;
#elif defined(__APPLE__)
    (void) set_logical_size;
    fstore_t store{};
    store.fst_flags = F_ALLOCATECONTIG;
    store.fst_posmode = F_PEOFPOSMODE;
    store.fst_offset = 0;
    store.fst_length = static_cast<off_t>(bytes);
    if (::fcntl(fd, F_PREALLOCATE, &store) != 0) {
        store.fst_flags = F_ALLOCATEALL;
        (void) ::fcntl(fd, F_PREALLOCATE, &store);
    }
    return ::ftruncate(fd, static_cast<off_t>(bytes)) == 0;
#else
    (void) set_logical_size;
    return ::ftruncate(fd, static_cast<off_t>(bytes)) == 0;
#endif
}

#if defined(__linux__) && defined(O_DIRECT)
bool probe_fd_direct_io(int fd, std::size_t align) noexcept {
    if (fd < 0 || align < 4096) {
        return false;
    }
    AlignedDirectBuf buf;
    if (!buf.ensure(align, align)) {
        return false;
    }
    std::memset(buf.ptr, 0, align);
    struct iovec iv{};
    iv.iov_base = buf.ptr;
    iv.iov_len = align;
    ssize_t w = -1;
    do {
        w = ::pwritev(fd, &iv, 1, 0);
    } while (w < 0 && errno == EINTR);
    if (w != static_cast<ssize_t>(align)) {
        return false;
    }
    ssize_t r = -1;
    do {
        r = ::pread(fd, buf.ptr, align, 0);
    } while (r < 0 && errno == EINTR);
    return r == static_cast<ssize_t>(align);
}
#endif

void put_u64_le(std::uint8_t * dst, std::uint64_t v) noexcept {
    std::memcpy(dst, &v, sizeof(v));
}

void put_u32_le(std::uint8_t * dst, std::uint32_t v) noexcept {
    std::memcpy(dst, &v, sizeof(v));
}

void put_i64_le(std::uint8_t * dst, std::int64_t v) noexcept {
    std::memcpy(dst, &v, sizeof(v));
}

void put_i32_le(std::uint8_t * dst, std::int32_t v) noexcept {
    std::memcpy(dst, &v, sizeof(v));
}

std::uint64_t get_u64_le(const std::uint8_t * src) noexcept {
    std::uint64_t v = 0;
    std::memcpy(&v, src, sizeof(v));
    return v;
}

std::uint32_t get_u32_le(const std::uint8_t * src) noexcept {
    std::uint32_t v = 0;
    std::memcpy(&v, src, sizeof(v));
    return v;
}

std::int64_t get_i64_le(const std::uint8_t * src) noexcept {
    std::int64_t v = 0;
    std::memcpy(&v, src, sizeof(v));
    return v;
}

std::int32_t get_i32_le(const std::uint8_t * src) noexcept {
    std::int32_t v = 0;
    std::memcpy(&v, src, sizeof(v));
    return v;
}

int compute_lcp(const std::vector<std::int32_t> & a, const std::vector<std::int32_t> & b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return static_cast<int>(i);
}

bool is_strict_prefix(const std::vector<std::int32_t> & shorter,
                      const std::vector<std::int32_t> & longer) noexcept {
    if (shorter.size() >= longer.size()) {
        return false;
    }
    for (std::size_t i = 0; i < shorter.size(); ++i) {
        if (shorter[i] != longer[i]) {
            return false;
        }
    }
    return true;
}

bool is_power_of_two(std::uint64_t v) noexcept {
    return v != 0 && (v & (v - 1)) == 0;
}

bool pread_all_fd(int fd, std::uint8_t * dst, std::size_t len, std::uint64_t offset) noexcept {
    std::size_t done = 0;
    while (done < len) {
        const ssize_t rc = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (rc == 0) {
            return false;
        }
        done += static_cast<std::size_t>(rc);
    }
    return true;
}

bool pwritev_all_contiguous(int fd,
                            std::uint64_t offset,
                            const std::vector<WriteSpan> & spans,
                            std::size_t max_bytes_per_call,
                            std::size_t & syscalls_out,
                            std::uint64_t & bytes_written_out,
                            int * err_out = nullptr) noexcept {
    std::size_t idx = 0;
    std::size_t span_off = 0;
    std::uint64_t file_off = offset;
    std::vector<struct iovec> iovs;
    iovs.reserve(kMaxIovBatch);

    while (idx < spans.size()) {
        iovs.clear();
        std::size_t batch_bytes = 0;
        std::size_t cur_idx = idx;
        std::size_t cur_off = span_off;

        while (cur_idx < spans.size() && iovs.size() < kMaxIovBatch && batch_bytes < max_bytes_per_call) {
            const auto & sp = spans[cur_idx];
            if (sp.size == 0 || cur_off >= sp.size) {
                ++cur_idx;
                cur_off = 0;
                continue;
            }
            const std::size_t rem = sp.size - cur_off;
            const std::size_t take = std::min(rem, max_bytes_per_call - batch_bytes);
            struct iovec iv{};
            iv.iov_base = const_cast<void *>(
                static_cast<const void *>(static_cast<const std::uint8_t *>(sp.data) + cur_off));
            iv.iov_len = take;
            iovs.push_back(iv);
            batch_bytes += take;
            cur_off += take;
            if (cur_off >= sp.size) {
                ++cur_idx;
                cur_off = 0;
            }
        }
        if (iovs.empty()) {
            break;
        }

        const ssize_t rc = ::pwritev(fd, iovs.data(), static_cast<int>(iovs.size()), static_cast<off_t>(file_off));
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (err_out) {
                *err_out = errno;
            }
            return false;
        }
        if (rc == 0) {
            if (err_out) {
                *err_out = EIO;
            }
            return false;
        }
        ++syscalls_out;
        const std::size_t wrote = static_cast<std::size_t>(rc);
        bytes_written_out += wrote;
        file_off += wrote;

        // Advance (idx, span_off) by exact `wrote` bytes (handles partial pwritev safely).
        std::size_t adv = wrote;
        while (adv > 0 && idx < spans.size()) {
            const std::size_t rem = (spans[idx].size > span_off) ? (spans[idx].size - span_off) : 0;
            if (rem == 0) {
                ++idx;
                span_off = 0;
                continue;
            }
            const std::size_t step = std::min(adv, rem);
            span_off += step;
            adv -= step;
            if (span_off >= spans[idx].size) {
                ++idx;
                span_off = 0;
            }
        }
    }
    return true;
}

bool pwritev_all_direct(int fd,
                        std::uint64_t offset,
                        const std::vector<WriteSpan> & spans,
                        std::size_t align,
                        std::size_t max_chunk_bytes,
                        AlignedDirectBuf & bounce,
                        std::size_t & syscalls_out,
                        std::uint64_t & bytes_written_out,
                        int * err_out = nullptr) noexcept {
    if (align < 4096 || (offset % align) != 0) {
        if (err_out) *err_out = EINVAL;
        return false;
    }
    const std::size_t req_chunk = (max_chunk_bytes >= align) ? max_chunk_bytes : kDirectIoChunkBytes;
    const std::size_t max_chunk = (req_chunk / align) * align;
    std::size_t idx = 0;
    std::size_t span_off = 0;
    std::uint64_t file_off = offset;

    while (idx < spans.size()) {
        std::size_t chunk_bytes = 0;
        {
            std::size_t ci = idx;
            std::size_t co = span_off;
            while (ci < spans.size() && chunk_bytes < max_chunk) {
                const std::size_t rem = (spans[ci].size > co) ? (spans[ci].size - co) : 0;
                if (rem == 0) {
                    ++ci;
                    co = 0;
                    continue;
                }
                const std::size_t take = std::min(rem, max_chunk - chunk_bytes);
                chunk_bytes += take;
                co += take;
                if (co >= spans[ci].size) {
                    ++ci;
                    co = 0;
                }
            }
        }
        if (chunk_bytes == 0) {
            break;
        }
        const std::size_t aligned_len = align_up_sz(chunk_bytes, align);
        if (!bounce.ensure(aligned_len, align)) {
            if (err_out) *err_out = ENOMEM;
            return false;
        }

        std::size_t dst_off = 0;
        while (dst_off < chunk_bytes && idx < spans.size()) {
            const std::size_t rem = (spans[idx].size > span_off) ? (spans[idx].size - span_off) : 0;
            if (rem == 0) {
                ++idx;
                span_off = 0;
                continue;
            }
            const std::size_t take = std::min(rem, chunk_bytes - dst_off);
            std::memcpy(bounce.ptr + dst_off,
                        static_cast<const std::uint8_t *>(spans[idx].data) + span_off,
                        take);
            dst_off += take;
            span_off += take;
            if (span_off >= spans[idx].size) {
                ++idx;
                span_off = 0;
            }
        }
        if (aligned_len > chunk_bytes) {
            std::memset(bounce.ptr + chunk_bytes, 0, aligned_len - chunk_bytes);
        }

        std::size_t written = 0;
        while (written < aligned_len) {
            struct iovec iv{};
            iv.iov_base = bounce.ptr + written;
            iv.iov_len = aligned_len - written;
            const ssize_t rc = ::pwritev(fd, &iv, 1, static_cast<off_t>(file_off));
            if (rc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (err_out) *err_out = errno;
                return false;
            }
            if (rc == 0) {
                if (err_out) *err_out = EIO;
                return false;
            }
            ++syscalls_out;
            const std::size_t step = static_cast<std::size_t>(rc);
            written += step;
            file_off += step;
            bytes_written_out += step;
            if (written < aligned_len && (step % align) != 0) {
                if (err_out) *err_out = EIO;
                return false;
            }
        }
    }
    return true;
}

void append_zero_pad_spans(std::vector<WriteSpan> & out, std::uint64_t pad_bytes) {
    while (pad_bytes > 0) {
        const std::size_t chunk = static_cast<std::size_t>(
            std::min<std::uint64_t>(pad_bytes, sizeof(kZeroPadBuf)));
        out.push_back(WriteSpan{ kZeroPadBuf, chunk });
        pad_bytes -= chunk;
    }
}

struct PreparedRecordSpans {
    std::vector<std::uint8_t> header;
    std::vector<std::array<std::uint8_t, kCkptSubHdrSize>> ckpt_hdrs;
    std::vector<WriteSpan> logical_spans; // header + raw segments (zero copy!)
    std::uint64_t total_bytes = 0;
};

// Builds zero-copy WriteSpan list + streaming SHA-256 directly over move-only record segments.
PreparedRecordSpans prepare_record_spans_zero_copy(std::uint64_t entry_id,
                                                   std::uint64_t slot_epoch,
                                                   const KvSegmentedRecord & rec) {
    PreparedRecordSpans prep;
    prep.header.resize(kHeaderSize, 0);
    prep.ckpt_hdrs.resize(rec.checkpoints.size());
    prep.logical_spans.reserve(8 + rec.checkpoints.size() * 4);

    // Build checkpoint subheaders & compute streaming SHA-256 over variable payload.
    Sha256 sha;
    std::uint64_t payload_bytes = 0;

    auto feed_span = [&](const void * p, std::size_t n) {
        if (n > 0) {
            sha.update(p, n);
            payload_bytes += n;
        }
    };

    const std::size_t tok_bytes = rec.token_ids.size() * sizeof(std::int32_t);
    feed_span(rec.token_ids.data(), tok_bytes);
    feed_span(rec.tokens_meta.data(), rec.tokens_meta.size());
    feed_span(rec.lora_key.data(), rec.lora_key.size());
    feed_span(rec.compat_key.data(), rec.compat_key.size());
    feed_span(rec.main_data.data(), rec.main_data.size());
    feed_span(rec.drft_data.data(), rec.drft_data.size());

    for (std::size_t i = 0; i < rec.checkpoints.size(); ++i) {
        const auto & ck = rec.checkpoints[i];
        auto & h = prep.ckpt_hdrs[i];
        put_i64_le(h.data() + 0, ck.n_tokens);
        put_i32_le(h.data() + 8, ck.pos_min);
        put_i32_le(h.data() + 12, ck.pos_max);
        put_u64_le(h.data() + 16, ck.data_tgt.size());
        put_u64_le(h.data() + 24, ck.data_dft.size());
        put_u64_le(h.data() + 32, ck.data_spec.size());
        put_u64_le(h.data() + 40, 0ULL); // reserved

        feed_span(h.data(), h.size());
        feed_span(ck.data_tgt.data(), ck.data_tgt.size());
        feed_span(ck.data_dft.data(), ck.data_dft.size());
        feed_span(ck.data_spec.data(), ck.data_spec.size());
    }

    std::array<std::uint8_t, 32> digest{};
    sha.finish(digest.data());

    // Populate 128-byte fixed record header
    std::uint8_t * hdr = prep.header.data();
    put_u64_le(hdr + 0, kArenaHeaderMagic);
    put_u32_le(hdr + 8, kArenaVersion);
    hdr[12] = static_cast<std::uint8_t>(rec.eviction_class);
    hdr[13] = static_cast<std::uint8_t>(rec.kv_namespace);
    hdr[14] = 0;
    hdr[15] = 0;
    put_u64_le(hdr + 16, entry_id);
    put_u64_le(hdr + 24, slot_epoch);
    put_u64_le(hdr + 32, payload_bytes);
    put_u64_le(hdr + 40, rec.token_ids.size());
    put_u64_le(hdr + 48, rec.tokens_meta.size());
    put_u64_le(hdr + 56, rec.lora_key.size());
    put_u64_le(hdr + 64, rec.compat_key.size());
    put_u64_le(hdr + 72, rec.main_data.size());
    put_u64_le(hdr + 80, rec.drft_data.size());
    put_u64_le(hdr + 88, rec.checkpoints.size());
    std::memcpy(hdr + 96, digest.data(), 32);

    // Assemble scatter-gather WriteSpans (zero copy!)
    prep.logical_spans.push_back(WriteSpan{ prep.header.data(), prep.header.size() });
    if (tok_bytes > 0) prep.logical_spans.push_back(WriteSpan{ rec.token_ids.data(), tok_bytes });
    if (!rec.tokens_meta.empty()) prep.logical_spans.push_back(WriteSpan{ rec.tokens_meta.data(), rec.tokens_meta.size() });
    if (!rec.lora_key.empty()) prep.logical_spans.push_back(WriteSpan{ rec.lora_key.data(), rec.lora_key.size() });
    if (!rec.compat_key.empty()) prep.logical_spans.push_back(WriteSpan{ rec.compat_key.data(), rec.compat_key.size() });
    if (!rec.main_data.empty()) prep.logical_spans.push_back(WriteSpan{ rec.main_data.data(), rec.main_data.size() });
    if (!rec.drft_data.empty()) prep.logical_spans.push_back(WriteSpan{ rec.drft_data.data(), rec.drft_data.size() });
    for (std::size_t i = 0; i < rec.checkpoints.size(); ++i) {
        const auto & ck = rec.checkpoints[i];
        prep.logical_spans.push_back(WriteSpan{ prep.ckpt_hdrs[i].data(), prep.ckpt_hdrs[i].size() });
        if (!ck.data_tgt.empty()) prep.logical_spans.push_back(WriteSpan{ ck.data_tgt.data(), ck.data_tgt.size() });
        if (!ck.data_dft.empty()) prep.logical_spans.push_back(WriteSpan{ ck.data_dft.data(), ck.data_dft.size() });
        if (!ck.data_spec.empty()) prep.logical_spans.push_back(WriteSpan{ ck.data_spec.data(), ck.data_spec.size() });
    }
    prep.total_bytes = kHeaderSize + payload_bytes;
    return prep;
}

struct PhysicalRun {
    std::uint64_t offset = 0;
    std::uint64_t length = 0;
    std::vector<WriteSpan> spans;
};

// Slices one record's logical WriteSpans across its assigned physical SlotExtents (zero copy!).
void slice_record_into_physical_runs(const std::vector<WriteSpan> & logical_spans,
                                     std::uint64_t logical_total_bytes,
                                     const std::vector<SlotExtent> & extents,
                                     std::uint64_t slot_size_bytes,
                                     std::vector<PhysicalRun> & out_runs) {
    std::size_t sp_idx = 0;
    std::size_t sp_off = 0;
    std::uint64_t remaining_logical = logical_total_bytes;

    for (const auto & ext : extents) {
        if (remaining_logical == 0) {
            break;
        }
        const std::uint64_t ext_cap = static_cast<std::uint64_t>(ext.count) * slot_size_bytes;
        const std::uint64_t take_from_ext = std::min(remaining_logical, ext_cap);

        PhysicalRun run;
        run.offset = static_cast<std::uint64_t>(ext.start_slot) * slot_size_bytes;
        run.length = take_from_ext;

        std::uint64_t need = take_from_ext;
        while (need > 0 && sp_idx < logical_spans.size()) {
            const auto & sp = logical_spans[sp_idx];
            const std::size_t rem = (sp.size > sp_off) ? (sp.size - sp_off) : 0;
            if (rem == 0) {
                ++sp_idx;
                sp_off = 0;
                continue;
            }
            const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(need, rem));
            run.spans.push_back(WriteSpan{
                static_cast<const std::uint8_t *>(sp.data) + sp_off, chunk
            });
            sp_off += chunk;
            need -= chunk;
            if (sp_off >= sp.size) {
                ++sp_idx;
                sp_off = 0;
            }
        }
        remaining_logical -= take_from_ext;
        out_runs.push_back(std::move(run));
    }
}

bool deserialize_verified_record(const std::vector<std::uint8_t> & buf,
                                 std::uint64_t expected_entry_id,
                                 std::uint64_t expected_slot_epoch,
                                 KvSegmentedRecord & out_rec,
                                 bool & checksum_failed_out) {
    checksum_failed_out = false;
    if (buf.size() < kHeaderSize) {
        checksum_failed_out = true;
        return false;
    }
    const std::uint8_t * hdr = buf.data();
    const std::uint64_t magic = get_u64_le(hdr + 0);
    const std::uint32_t ver = get_u32_le(hdr + 8);
    const auto ev_class = static_cast<EvictionClass>(hdr[12]);
    const auto kv_ns = static_cast<KvNamespace>(hdr[13]);
    const std::uint64_t entry_id = get_u64_le(hdr + 16);
    const std::uint64_t slot_epoch = get_u64_le(hdr + 24);
    const std::uint64_t payload_bytes = get_u64_le(hdr + 32);
    const std::uint64_t token_count = get_u64_le(hdr + 40);
    const std::uint64_t tokens_meta_bytes = get_u64_le(hdr + 48);
    const std::uint64_t lora_bytes = get_u64_le(hdr + 56);
    const std::uint64_t compat_bytes = get_u64_le(hdr + 64);
    const std::uint64_t main_bytes = get_u64_le(hdr + 72);
    const std::uint64_t drft_bytes = get_u64_le(hdr + 80);
    const std::uint64_t ckpt_count = get_u64_le(hdr + 88);

    if (magic != kArenaHeaderMagic || ver != kArenaVersion ||
        entry_id != expected_entry_id || slot_epoch != expected_slot_epoch ||
        payload_bytes != buf.size() - kHeaderSize) {
        checksum_failed_out = true;
        return false;
    }

    // Full SHA-256 verification before trusting ANY payload byte!
    Sha256 sha;
    if (payload_bytes > 0) {
        sha.update(buf.data() + kHeaderSize, static_cast<std::size_t>(payload_bytes));
    }
    std::array<std::uint8_t, 32> actual_digest{};
    sha.finish(actual_digest.data());
    if (std::memcmp(actual_digest.data(), hdr + 96, 32) != 0) {
        checksum_failed_out = true;
        return false;
    }

    const std::uint8_t * cur = buf.data() + kHeaderSize;
    const std::uint8_t * end = buf.data() + buf.size();
    auto take_bytes = [&](std::uint64_t n, void * dst) -> bool {
        if (n > static_cast<std::uint64_t>(end - cur)) {
            return false;
        }
        if (n > 0) {
            std::memcpy(dst, cur, static_cast<std::size_t>(n));
            cur += n;
        }
        return true;
    };

    KvSegmentedRecord rec;
    rec.eviction_class = ev_class;
    rec.kv_namespace = kv_ns;

    if (token_count > (std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t))) {
        checksum_failed_out = true;
        return false;
    }
    rec.token_ids.resize(static_cast<std::size_t>(token_count));
    if (!take_bytes(token_count * sizeof(std::int32_t), rec.token_ids.data())) {
        checksum_failed_out = true;
        return false;
    }
    rec.tokens_meta.resize(static_cast<std::size_t>(tokens_meta_bytes));
    if (!take_bytes(tokens_meta_bytes, rec.tokens_meta.data())) {
        checksum_failed_out = true;
        return false;
    }
    rec.lora_key.resize(static_cast<std::size_t>(lora_bytes));
    if (!take_bytes(lora_bytes, rec.lora_key.data())) {
        checksum_failed_out = true;
        return false;
    }
    rec.compat_key.resize(static_cast<std::size_t>(compat_bytes));
    if (!take_bytes(compat_bytes, rec.compat_key.data())) {
        checksum_failed_out = true;
        return false;
    }
    rec.main_data.resize(static_cast<std::size_t>(main_bytes));
    if (!take_bytes(main_bytes, rec.main_data.data())) {
        checksum_failed_out = true;
        return false;
    }
    rec.drft_data.resize(static_cast<std::size_t>(drft_bytes));
    if (!take_bytes(drft_bytes, rec.drft_data.data())) {
        checksum_failed_out = true;
        return false;
    }

    if (ckpt_count > 100000ULL) {
        checksum_failed_out = true;
        return false;
    }
    rec.checkpoints.reserve(static_cast<std::size_t>(ckpt_count));
    for (std::uint64_t i = 0; i < ckpt_count; ++i) {
        if (static_cast<std::size_t>(end - cur) < kCkptSubHdrSize) {
            checksum_failed_out = true;
            return false;
        }
        KvSegmentedCheckpoint ck;
        ck.n_tokens = get_i64_le(cur + 0);
        ck.pos_min = get_i32_le(cur + 8);
        ck.pos_max = get_i32_le(cur + 12);
        const std::uint64_t tgt_sz = get_u64_le(cur + 16);
        const std::uint64_t dft_sz = get_u64_le(cur + 24);
        const std::uint64_t spec_sz = get_u64_le(cur + 32);
        cur += kCkptSubHdrSize;

        ck.data_tgt.resize(static_cast<std::size_t>(tgt_sz));
        if (!take_bytes(tgt_sz, ck.data_tgt.data())) {
            checksum_failed_out = true;
            return false;
        }
        ck.data_dft.resize(static_cast<std::size_t>(dft_sz));
        if (!take_bytes(dft_sz, ck.data_dft.data())) {
            checksum_failed_out = true;
            return false;
        }
        ck.data_spec.resize(static_cast<std::size_t>(spec_sz));
        if (!take_bytes(spec_sz, ck.data_spec.data())) {
            checksum_failed_out = true;
            return false;
        }
        rec.checkpoints.push_back(std::move(ck));
    }

    if (cur != end) {
        checksum_failed_out = true;
        return false;
    }
    out_rec = std::move(rec);
    return true;
}

std::atomic<std::uint64_t> g_arena_seq{1};
std::atomic<std::uint64_t> g_atomic_write_seq{1};

} // namespace

// ============================================================================
// KvSegmentedCheckpoint & KvSegmentedRecord
// ============================================================================

KvSegmentedCheckpoint KvSegmentedCheckpoint::clone() const {
    KvSegmentedCheckpoint c;
    c.n_tokens = n_tokens;
    c.pos_min = pos_min;
    c.pos_max = pos_max;
    c.data_tgt = data_tgt;
    c.data_dft = data_dft;
    c.data_spec = data_spec;
    return c;
}

std::size_t KvSegmentedCheckpoint::serialized_bytes() const noexcept {
    return kCkptSubHdrSize + data_tgt.size() + data_dft.size() + data_spec.size();
}

std::size_t KvSegmentedCheckpoint::ram_footprint_bytes() const noexcept {
    return sizeof(KvSegmentedCheckpoint) + data_tgt.size() + data_dft.size() + data_spec.size();
}

KvSegmentedRecord KvSegmentedRecord::clone() const {
    KvSegmentedRecord r;
    r.token_ids = token_ids;
    r.tokens_meta = tokens_meta;
    r.lora_key = lora_key;
    r.compat_key = compat_key;
    r.kv_namespace = kv_namespace;
    r.eviction_class = eviction_class;
    r.main_data = main_data;
    r.drft_data = drft_data;
    r.checkpoints.reserve(checkpoints.size());
    for (const auto & ck : checkpoints) {
        r.checkpoints.push_back(ck.clone());
    }
    return r;
}

std::size_t KvSegmentedRecord::payload_bytes() const noexcept {
    std::size_t n = token_ids.size() * sizeof(std::int32_t) +
                    tokens_meta.size() +
                    lora_key.size() +
                    compat_key.size() +
                    main_data.size() +
                    drft_data.size();
    for (const auto & ck : checkpoints) {
        n += ck.serialized_bytes();
    }
    return n;
}

std::size_t KvSegmentedRecord::ram_footprint_bytes() const noexcept {
    std::size_t n = sizeof(KvSegmentedRecord) +
                    token_ids.size() * sizeof(std::int32_t) +
                    tokens_meta.size() +
                    lora_key.size() +
                    compat_key.size() +
                    main_data.size() +
                    drft_data.size();
    for (const auto & ck : checkpoints) {
        n += ck.ram_footprint_bytes();
    }
    return n;
}

// ============================================================================
// P0IoProbe
// ============================================================================

P0IoProbe::P0IoProbe(std::function<bool()> fn) : fn_(std::move(fn)) {}

bool P0IoProbe::is_busy() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!alive_ || !fn_) {
        return false;
    }
    try {
        return fn_();
    } catch (...) {
        return false;
    }
}

void P0IoProbe::detach() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    alive_ = false;
    fn_ = nullptr;
}

bool P0IoProbe::is_alive() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return alive_;
}

// ============================================================================
// ArenaExtentAllocator (ordered coalescing extent free-list)
// ============================================================================

ArenaExtentAllocator::ArenaExtentAllocator(std::uint32_t total_slots, std::uint64_t slot_size_bytes)
    : total_slots_(total_slots), free_slots_(total_slots), slot_size_bytes_(slot_size_bytes) {
    if (total_slots_ > 0) {
        free_extents_[0] = total_slots_;
    }
}

bool ArenaExtentAllocator::allocate(std::uint32_t need_slots,
                                    std::vector<SlotExtent> & out,
                                    std::uint64_t & out_epoch) {
    out.clear();
    if (need_slots == 0 || need_slots > free_slots_) {
        return false;
    }

    if (need_slots == 1) {
        // Granularity B2 fast path: take 1 slot from the smallest free extent (tail)
        // so single-page allocations never split large contiguous runs.
        auto best = free_extents_.end();
        for (auto it = free_extents_.begin(); it != free_extents_.end(); ++it) {
            if (best == free_extents_.end() || it->second < best->second) {
                best = it;
                if (best->second == 1) {
                    break;
                }
            }
        }
        if (best == free_extents_.end()) {
            return false;
        }
        const std::uint32_t slot = best->first + best->second - 1;
        if (best->second == 1) {
            free_extents_.erase(best);
        } else {
            best->second -= 1;
        }
        free_slots_ -= 1;
        out.push_back(SlotExtent{ slot, 1 });
        out_epoch = next_epoch_++;
        return true;
    }

    // Granularity A multi-slot path: contiguous-run first (best-fit single extent).
    auto best_single = free_extents_.end();
    for (auto it = free_extents_.begin(); it != free_extents_.end(); ++it) {
        if (it->second >= need_slots) {
            if (best_single == free_extents_.end() || it->second < best_single->second) {
                best_single = it;
                if (best_single->second == need_slots) {
                    break;
                }
            }
        }
    }

    if (best_single != free_extents_.end()) {
        const std::uint32_t start = best_single->first;
        const std::uint32_t rem = best_single->second - need_slots;
        free_extents_.erase(best_single);
        if (rem > 0) {
            free_extents_[start + need_slots] = rem;
        }
        free_slots_ -= need_slots;
        out.push_back(SlotExtent{ start, need_slots });
        out_epoch = next_epoch_++;
        return true;
    }

    // Fallback: no single run fits -> greedily gather largest runs to minimize extent count.
    std::vector<SlotExtent> candidates;
    candidates.reserve(free_extents_.size());
    for (const auto & kv : free_extents_) {
        candidates.push_back(SlotExtent{ kv.first, kv.second });
    }
    std::sort(candidates.begin(), candidates.end(), [](const SlotExtent & a, const SlotExtent & b) {
        if (a.count != b.count) return a.count > b.count;
        return a.start_slot < b.start_slot;
    });

    std::uint32_t rem_need = need_slots;
    for (const auto & c : candidates) {
        if (rem_need == 0) {
            break;
        }
        const std::uint32_t take = std::min(rem_need, c.count);
        auto it = free_extents_.find(c.start_slot);
        if (it == free_extents_.end()) {
            continue;
        }
        const std::uint32_t left = it->second - take;
        free_extents_.erase(it);
        if (left > 0) {
            free_extents_[c.start_slot + take] = left;
        }
        out.push_back(SlotExtent{ c.start_slot, take });
        rem_need -= take;
    }
    if (rem_need != 0) {
        // Should never happen because need_slots <= free_slots_, rollback safely.
        release(out);
        out.clear();
        return false;
    }

    std::sort(out.begin(), out.end(), [](const SlotExtent & a, const SlotExtent & b) {
        return a.start_slot < b.start_slot;
    });
    free_slots_ -= need_slots;
    out_epoch = next_epoch_++;
    return true;
}

void ArenaExtentAllocator::release(const std::vector<SlotExtent> & extents) {
    for (const auto & ext : extents) {
        if (ext.count == 0) {
            continue;
        }
        std::uint32_t start = ext.start_slot;
        std::uint32_t count = ext.count;
        free_slots_ += count;

        auto next = free_extents_.lower_bound(start);
        // Merge with immediate right neighbor if contiguous
        if (next != free_extents_.end() && start + count == next->first) {
            count += next->second;
            next = free_extents_.erase(next);
        }
        // Merge with immediate left neighbor if contiguous
        if (next != free_extents_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == start) {
                prev->second += count;
                continue;
            }
        }
        free_extents_[start] = count;
    }
}

// ============================================================================
// build_kv_spill_arena_config
// ============================================================================

std::string resolve_physical_disk_id(const std::string & path) {
    if (path.empty()) {
        return "";
    }
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    std::error_code ec;
    std::filesystem::path probe(path);
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        auto parent = probe.parent_path();
        if (parent == probe) {
            break;
        }
        probe = std::move(parent);
    }
    struct stat st{};
    if (probe.empty() || ::stat(probe.c_str(), &st) != 0) {
        return "";
    }
#if defined(__linux__)
    const unsigned int maj = major(st.st_dev);
    const unsigned int min = minor(st.st_dev);
    if (maj > 0) {
        const std::filesystem::path sys_dev =
            std::filesystem::path("/sys/dev/block") / (std::to_string(maj) + ":" + std::to_string(min));
        std::error_code sec;
        const auto canon = std::filesystem::canonical(sys_dev, sec);
        if (!sec && !canon.empty()) {
            if (std::filesystem::exists(canon / "partition", sec)) {
                const auto disk_name = canon.parent_path().filename().string();
                if (!disk_name.empty()) {
                    return disk_name;
                }
            }
            const auto dev_name = canon.filename().string();
            if (!dev_name.empty()) {
                return dev_name;
            }
        }
    }
    return "dev:" + std::to_string(maj) + ":" + std::to_string(min);
#else
    return "dev:" + std::to_string(static_cast<std::uint64_t>(st.st_dev));
#endif
#else
    return "";
#endif
}

bool parse_kv_spill_direct_io_env(bool default_val) noexcept {
    if (const char * env_dio = std::getenv("PPR_KV_SPILL_DIRECT_IO"); env_dio && *env_dio) {
        std::string v;
        for (const unsigned char * p = reinterpret_cast<const unsigned char *>(env_dio); *p != '\0'; ++p) {
            if (!std::isspace(*p)) {
                v.push_back(static_cast<char>(std::tolower(*p)));
            }
        }
        if (v == "1" || v == "on" || v == "true" || v == "yes" || v == "auto") {
            return true;
        }
        if (v == "0" || v == "off" || v == "false" || v == "no") {
            return false;
        }
        if (!v.empty()) {
            std::fprintf(stderr,
                         "[ppr-kv-spill] warning: ignoring invalid PPR_KV_SPILL_DIRECT_IO='%s' "
                         "(expected 0|1|on|off|true|false|auto)\n",
                         env_dio);
        }
    }
    return default_val;
}

std::optional<KvSpillArenaConfig> build_kv_spill_arena_config(const ResolvedRuntimeConfig & rt,
                                                              std::string model_fingerprint,
                                                              std::uint64_t budget_override_bytes) {
    if (rt.kv_disk_dir.empty()) {
        return std::nullopt;
    }
    if (rt.kv_disk_budget < kMinKvDiskBudgetBytes) {
        throw std::runtime_error("PPR_KV_DISK_BUDGET must be >= 16 MiB");
    }
    const std::uint64_t effective_budget =
        (budget_override_bytes > 0ULL) ? std::min(budget_override_bytes, rt.kv_disk_budget) : rt.kv_disk_budget;
    if (effective_budget < (2ULL << 20)) {
        return std::nullopt;
    }
    KvSpillArenaConfig cfg;
    cfg.disk_dir = rt.kv_disk_dir;
    std::error_code ec;
    if (!model_fingerprint.empty() && std::filesystem::exists(model_fingerprint, ec)) {
        cfg.p0_device_ref_path = model_fingerprint;
    }
    cfg.model_fingerprint = std::move(model_fingerprint);
    cfg.disk_budget_bytes = effective_budget;
    const std::uint64_t req_coalesce = static_cast<std::uint64_t>(rt.kv_disk_coalesce_mib) << 20;
    const std::uint64_t max_coalesce = std::max<std::uint64_t>(1ULL << 20, cfg.disk_budget_bytes / 2ULL);
    cfg.coalesce_bytes = std::min(req_coalesce, max_coalesce);
    cfg.min_tokens = rt.kv_disk_min_tokens;
    cfg.flush_on_exit = rt.kv_disk_flush_on_exit;
    cfg.direct_io = rt.kv_spill_direct_io;
    return cfg;
}

// ============================================================================
// KvSpillArena implementation
// ============================================================================

std::size_t KvSpillArena::HashKeyHash::operator()(const HashKey & k) const noexcept {
    std::size_t v = 0;
    std::memcpy(&v, k.data(), sizeof(v));
    return v;
}

KvSpillArena::HashKey KvSpillArena::compute_content_hash(const std::string & model_fp,
                                                         KvNamespace kv_namespace,
                                                         const std::string & lora_key,
                                                         const std::string & compat_key,
                                                         const std::vector<std::int32_t> & token_ids) {
    Sha256 h;
    const std::uint8_t ns_b = static_cast<std::uint8_t>(kv_namespace);
    const std::uint64_t mlen = model_fp.size();
    const std::uint64_t llen = lora_key.size();
    const std::uint64_t clen = compat_key.size();
    const std::uint64_t tlen = token_ids.size();
    h.update(&ns_b, 1);
    h.update(&mlen, sizeof(mlen));
    if (!model_fp.empty()) h.update(model_fp.data(), model_fp.size());
    h.update(&llen, sizeof(llen));
    if (!lora_key.empty()) h.update(lora_key.data(), lora_key.size());
    h.update(&clen, sizeof(clen));
    if (!compat_key.empty()) h.update(compat_key.data(), compat_key.size());
    h.update(&tlen, sizeof(tlen));
    if (!token_ids.empty()) h.update(token_ids.data(), token_ids.size() * sizeof(std::int32_t));
    HashKey out{};
    h.finish(out.data());
    return out;
}

void KvSpillArena::cleanup_stale_arena_files_locked() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const pid_t my_pid = ::getpid();
    for (const auto & ent : fs::directory_iterator(cfg_.disk_dir, ec)) {
        if (ec) {
            break;
        }
        const std::string name = ent.path().filename().string();
        constexpr std::string_view kPrefix = "ppr_kv_spill.";
        constexpr std::string_view kSuffix = ".arena";
        if (name.size() <= kPrefix.size() + kSuffix.size()) continue;
        if (name.compare(0, kPrefix.size(), kPrefix) != 0) continue;
        if (name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;

        const std::string middle = name.substr(kPrefix.size(), name.size() - kPrefix.size() - kSuffix.size());
        const auto dot = middle.find('.');
        if (dot == std::string::npos || dot == 0) continue;
        const std::string pid_str = middle.substr(0, dot);
        char * endp = nullptr;
        const long parsed = std::strtol(pid_str.c_str(), &endp, 10);
        if (!endp || *endp != '\0' || parsed <= 0 || parsed == static_cast<long>(my_pid)) {
            continue;
        }
        // Only unlink if owning PID is confirmed dead (ESRCH) -> never touch live peer processes!
        if (::kill(static_cast<pid_t>(parsed), 0) == -1 && errno == ESRCH) {
            (void) ::unlink(ent.path().c_str());
        }
    }
}

KvSpillArena::KvSpillArena(KvSpillArenaConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.disk_dir.empty()) {
        enabled_ = false;
        stats_.enabled = false;
        return;
    }

    if (cfg_.slot_size_bytes < 4096 || !is_power_of_two(cfg_.slot_size_bytes)) {
        throw std::runtime_error("KvSpillArena: slot_size_bytes must be a power of 2 >= 4096");
    }
    if (cfg_.disk_budget_bytes < cfg_.slot_size_bytes * 2ULL) {
        throw std::runtime_error("KvSpillArena: disk_budget_bytes too small for at least 2 slots");
    }
    if (cfg_.coalesce_bytes == 0) {
        cfg_.coalesce_bytes = 64ULL << 20;
    }
    if (cfg_.coalesce_bytes > cfg_.disk_budget_bytes / 2ULL) {
        cfg_.coalesce_bytes = std::max<std::uint64_t>(cfg_.slot_size_bytes, cfg_.disk_budget_bytes / 2ULL);
    }
    if (cfg_.max_staged_bytes < cfg_.coalesce_bytes) {
        cfg_.max_staged_bytes = cfg_.coalesce_bytes * 2ULL;
    }

    std::error_code ec;
    std::filesystem::create_directories(cfg_.disk_dir, ec);
    if (ec) {
        throw std::runtime_error("KvSpillArena: failed to create disk_dir '" + cfg_.disk_dir + "': " + ec.message());
    }

    if (cfg_.cleanup_stale_arenas) {
        cleanup_stale_arena_files_locked();
    }

    const std::uint64_t total_slots_u64 = cfg_.disk_budget_bytes / cfg_.slot_size_bytes;
    if (total_slots_u64 == 0 || total_slots_u64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("KvSpillArena: slot count out of range");
    }
    const std::uint32_t total_slots = static_cast<std::uint32_t>(total_slots_u64);
    const std::uint64_t exact_arena_bytes = static_cast<std::uint64_t>(total_slots) * cfg_.slot_size_bytes;

    const std::uint64_t seq = g_arena_seq.fetch_add(1, std::memory_order_relaxed);
    arena_path_ = (std::filesystem::path(cfg_.disk_dir) /
                   ("ppr_kv_spill." + std::to_string(::getpid()) + "." + std::to_string(seq) + ".arena")).string();

    direct_io_align_bytes_ = 4096;
    direct_io_active_ = false;
#if defined(__linux__) && defined(O_DIRECT)
    if (cfg_.direct_io) {
        fd_ = ::open(arena_path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
        if (fd_ >= 0) {
            configure_fd_nocow(fd_);
            if (probe_fd_direct_io(fd_, direct_io_align_bytes_) &&
                ::ftruncate(fd_, 0) == 0 &&
                preallocate_zero_write(fd_, exact_arena_bytes, /*set_logical_size=*/true)) {
                direct_io_active_ = true;
            } else {
                ::close(fd_);
                fd_ = -1;
                (void) ::unlink(arena_path_.c_str());
            }
        }
    }
#endif
    if (fd_ < 0) {
        fd_ = ::open(arena_path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd_ < 0) {
            throw std::runtime_error("KvSpillArena: failed to create arena file '" + arena_path_ +
                                     "': " + std::strerror(errno));
        }
        configure_fd_nocow(fd_);
        configure_fd_nocache(fd_);
        if (!preallocate_zero_write(fd_, exact_arena_bytes, /*set_logical_size=*/false)) {
            const int err = errno;
            ::close(fd_);
            fd_ = -1;
            ::unlink(arena_path_.c_str());
            throw std::runtime_error("KvSpillArena: failed to preallocate arena file (" +
                                     std::to_string(exact_arena_bytes) + " B): " + std::strerror(err));
        }
    }

    if (direct_io_active_) {
        // P2-3: Bound the persistent O_DIRECT aligned write bounce buffer strictly within a
        // quarter of max_staged_bytes (capped at 4 MiB, aligned to direct_io_align_bytes_)
        // so staged + in_flight + aligned copy never exceed the planned staging budget.
        const std::uint64_t align_u64 = static_cast<std::uint64_t>(direct_io_align_bytes_);
        const std::uint64_t half_cap = std::max<std::uint64_t>(align_u64, cfg_.max_staged_bytes / 2ULL);
        const std::uint64_t quarter = cfg_.max_staged_bytes / 4ULL;
        const std::uint64_t raw_cap = std::min<std::uint64_t>(
            std::min<std::uint64_t>(4ULL << 20, half_cap),
            std::max<std::uint64_t>(align_u64, quarter));
        direct_write_chunk_cap_bytes_ = std::max<std::uint64_t>(align_u64, (raw_cap / align_u64) * align_u64);
    } else {
        direct_write_chunk_cap_bytes_ = 0ULL;
    }
    stats_.live_direct_bounce_bytes = direct_write_chunk_cap_bytes_;

    allocator_ = std::make_unique<ArenaExtentAllocator>(total_slots, cfg_.slot_size_bytes);
    physical_device_id_ = resolve_physical_disk_id(cfg_.disk_dir);
    same_disk_as_p0_ = true;
    if (!cfg_.p0_device_ref_path.empty() && !physical_device_id_.empty()) {
        const std::string p0_dev = resolve_physical_disk_id(cfg_.p0_device_ref_path);
        if (!p0_dev.empty()) {
            same_disk_as_p0_ = (p0_dev == physical_device_id_);
        }
    }
    enabled_ = true;
    stats_.enabled = true;
    stats_.direct_io_active = direct_io_active_;
    stats_.direct_io_align_bytes = direct_io_align_bytes_;
    stats_.physical_device_id = physical_device_id_;
    stats_.same_disk_as_p0 = same_disk_as_p0_;
    stats_.total_slots = total_slots;
    stats_.free_extent_count = allocator_->free_extent_count();
    writer_thread_ = std::thread(&KvSpillArena::writer_loop, this);
}

KvSpillArena::~KvSpillArena() {
    stop_and_join();
}

void KvSpillArena::stop_and_join() noexcept {
    // Detach P0IoProbe FIRST before joining writer so ctx_tgt is guaranteed unreachable immediately!
    if (cfg_.p0_io_probe) {
        cfg_.p0_io_probe->detach();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_) {
            return;
        }
        stop_ = true;
        stop_atomic_.store(true, std::memory_order_release);
        if (cfg_.flush_on_exit && !staged_queue_.empty()) {
            flush_requested_ = true;
        }
        cv_.notify_all();
    }
    if (writer_thread_.joinable()) {
        writer_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopped_ = true;
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (!arena_path_.empty()) {
            (void) ::unlink(arena_path_.c_str());
        }
    }
}

void KvSpillArena::release_extents_if_idle_locked(Entry & e, bool allow_clear_disk_full) {
    if (!e.extents.empty() && e.in_flight_refs == 0) {
        allocator_->release(e.extents);
        e.extents.clear();
        e.deferred_free_extents = false;
        if (allow_clear_disk_full) {
            pinned_disk_full_ = false;
        }
    } else if (!e.extents.empty()) {
        e.deferred_free_extents = true;
    }
}

void KvSpillArena::remove_entry_locked(Entry & e, bool free_disk_now) {
    if (e.state == KvEntryState::staged) {
        stats_.live_staged_bytes = (stats_.live_staged_bytes >= e.ram_bytes)
            ? (stats_.live_staged_bytes - e.ram_bytes) : 0;
        staged_queue_.remove(e.id);
    } else if (e.state == KvEntryState::in_flight) {
        // Keep ram_bytes accounted until writer releases in_flight; mark invalid so writer discards on completion.
    }
    if (e.in_lru) {
        lru_order_.erase(e.lru_it);
        e.in_lru = false;
    }
    auto hit = hash_to_id_.find(e.content_hash);
    if (hit != hash_to_id_.end() && hit->second == e.id) {
        hash_to_id_.erase(hit);
    }
    stats_.live_index_bytes = (stats_.live_index_bytes >= e.index_bytes)
        ? (stats_.live_index_bytes - e.index_bytes) : 0;
    if (e.state != KvEntryState::in_flight) {
        e.ram_payload.reset();
    }
    e.state = KvEntryState::invalid;
    if (free_disk_now) {
        release_extents_if_idle_locked(e);
    }
}

bool KvSpillArena::evict_ephemeral_for_slots_locked(std::uint32_t need_slots) {
    if (!allocator_) {
        return false;
    }
    if (allocator_->free_slots() >= need_slots) {
        return true;
    }
    // Walk LRU from oldest (back) to newest (front), evicting ONLY committed ephemeral_cache
    // entries that have zero active readers/writers (in_flight_refs == 0).
    // NEVER evict pinned_live!
    for (auto rit = lru_order_.rbegin(); rit != lru_order_.rend() && allocator_->free_slots() < need_slots;) {
        const std::uint64_t id = *rit;
        auto it = entries_.find(id);
        if (it == entries_.end()) {
            ++rit;
            continue;
        }
        Entry & e = *it->second;
        if (e.eviction_class == EvictionClass::pinned_live) {
            ++stats_.pinned_evict_refusals;
            ++rit;
            continue;
        }
        if (e.state != KvEntryState::committed || e.in_flight_refs > 0) {
            ++rit;
            continue;
        }
        // Safe to evict: advance reverse iterator before erasing from lru_order_
        auto fwd_it = std::next(rit).base();
        auto prev_fwd = std::next(fwd_it);
        remove_entry_locked(e, /*free_disk_now=*/true);
        entries_.erase(it);
        ++stats_.entries_evicted;
        rit = std::make_reverse_iterator(prev_fwd);
    }
    return allocator_->free_slots() >= need_slots;
}

std::uint64_t KvSpillArena::submit(KvSegmentedRecord && record) {
    if (!enabled_) {
        return 0;
    }
    const bool is_pinned = (record.eviction_class == EvictionClass::pinned_live);
    if (!is_pinned && record.token_ids.size() < cfg_.min_tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.entries_dropped_small;
        return 0;
    }

    const std::uint64_t payload_b = record.payload_bytes();
    const std::uint64_t disk_total = kHeaderSize + payload_b;
    const std::uint64_t ram_b = record.ram_footprint_bytes();
    const std::uint64_t need_slots_u64 = (disk_total + cfg_.slot_size_bytes - 1) / cfg_.slot_size_bytes;
    if (need_slots_u64 == 0 || need_slots_u64 > allocator_->total_slots()) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.entries_dropped_oversize;
        return 0;
    }
    const std::uint64_t eff_max_staged = (cfg_.max_staged_bytes > direct_write_chunk_cap_bytes_)
        ? (cfg_.max_staged_bytes - direct_write_chunk_cap_bytes_)
        : cfg_.max_staged_bytes;
    if (!is_pinned && ram_b > eff_max_staged) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.entries_dropped_oversize;
        return 0;
    }

    const HashKey h = compute_content_hash(
        cfg_.model_fingerprint, record.kv_namespace, record.lora_key, record.compat_key, record.token_ids);

    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || stopped_) {
        return 0;
    }
    ++stats_.entries_submitted;

    // 1. Content-hash dedup across staged / in_flight / committed
    if (auto hit = hash_to_id_.find(h); hit != hash_to_id_.end()) {
        auto eit = entries_.find(hit->second);
        if (eit != entries_.end() && eit->second->state != KvEntryState::invalid) {
            ++stats_.entries_deduplicated;
            if (eit->second->in_lru) {
                lru_order_.splice(lru_order_.begin(), lru_order_, eit->second->lru_it);
            }
            return eit->second->id;
        }
        hash_to_id_.erase(hit);
    }

    // 2. Same-session in-place overwrite absorption: if an existing staged ephemeral_cache entry
    // with identical (namespace, lora, compat) is a strict prefix of this new record, replace it
    // in-place so the superseded shorter prefix is never written to disk!
    // Enforce max_staged_bytes on the net byte delta BEFORE overwriting;
    // if still over budget after evicting other staged ephemeral entries, keep original intact.
    if (!is_pinned) {
        std::uint64_t absorb_id = 0;
        for (const std::uint64_t sid : staged_queue_) {
            auto sit = entries_.find(sid);
            if (sit == entries_.end()) continue;
            Entry & se = *sit->second;
            if (se.state != KvEntryState::staged || se.eviction_class != EvictionClass::ephemeral_cache) continue;
            if (se.kv_namespace != record.kv_namespace ||
                se.lora_key != record.lora_key ||
                se.compat_key != record.compat_key) continue;
            if (is_strict_prefix(se.token_ids, record.token_ids)) {
                absorb_id = sid;
                break;
            }
        }
        if (absorb_id != 0) {
            auto sit = entries_.find(absorb_id);
            if (sit != entries_.end()) {
                Entry & se = *sit->second;
                auto projected_bytes = [&]() noexcept -> std::uint64_t {
                    const std::uint64_t without_old = (stats_.live_staged_bytes >= se.ram_bytes)
                        ? (stats_.live_staged_bytes - se.ram_bytes) : 0ULL;
                    return without_old + stats_.live_in_flight_bytes + ram_b;
                };
                while (projected_bytes() > eff_max_staged) {
                    bool dropped_any = false;
                    for (auto qit = staged_queue_.begin(); qit != staged_queue_.end(); ++qit) {
                        if (*qit == absorb_id) continue;
                        auto eit = entries_.find(*qit);
                        if (eit != entries_.end() &&
                            eit->second->state == KvEntryState::staged &&
                            eit->second->eviction_class == EvictionClass::ephemeral_cache) {
                            Entry & victim = *eit->second;
                            remove_entry_locked(victim, /*free_disk_now=*/false);
                            entries_.erase(eit);
                            ++stats_.entries_dropped_pressure;
                            dropped_any = true;
                            break;
                        }
                    }
                    if (!dropped_any) {
                        // Cannot fit enlarged prefix within max_staged_bytes: preserve existing snapshot.
                        ++stats_.entries_dropped_pressure;
                        return 0;
                    }
                }

                // Absorb in-place: transfer staged + index byte accounting cleanly
                const std::uint64_t new_index_b =
                    sizeof(Entry) + record.token_ids.size() * sizeof(std::int32_t) +
                    record.lora_key.size() + record.compat_key.size();
                stats_.live_staged_bytes = (stats_.live_staged_bytes >= se.ram_bytes)
                    ? (stats_.live_staged_bytes - se.ram_bytes) : 0;
                stats_.live_index_bytes = (stats_.live_index_bytes >= se.index_bytes)
                    ? (stats_.live_index_bytes - se.index_bytes) : 0;
                hash_to_id_.erase(se.content_hash);

                se.content_hash = h;
                se.token_ids = record.token_ids;
                se.ram_bytes = ram_b;
                se.index_bytes = new_index_b;
                se.payload_bytes = payload_b;
                se.disk_total_bytes = disk_total;
                se.ram_payload = std::make_shared<KvSegmentedRecord>(std::move(record));

                stats_.live_staged_bytes += ram_b;
                stats_.live_index_bytes += new_index_b;
                hash_to_id_[h] = se.id;
                ++stats_.entries_absorbed_in_place;
                if (stats_.live_staged_bytes >= cfg_.coalesce_bytes) {
                    cv_.notify_one();
                }
                return se.id;
            }
        }
    }

    // 3. Enforce max_staged_bytes budget (staged + in_flight) by dropping oldest staged ephemeral_cache.
    // NEVER drop pinned_live or in_flight entries!
    // A3 / P1-02: When background writer is halted due to a persistent write fault (e.g. ENOSPC / repeated EIO),
    // reject new pinned_live submissions cleanly so callers keep old RAM pages readable and fail closed
    // on new admissions instead of accumulating unbounded staged buffers.
    // Once staged_queue_ is empty and the cooldown window (fault_recovery_probe_ms) has elapsed, allow ONE
    // time-bounded recovery probe so first-spill ENOSPC (0 committed pages on disk) can recover automatically
    // after disk space is freed without reintroducing high-frequency retries.
    if (is_pinned && write_fault_halted_) {
        const auto now_tp = std::chrono::steady_clock::now();
        const bool probe_due = (cfg_.fault_recovery_probe_ms > 0) &&
                               staged_queue_.empty() &&
                               !writer_busy_ &&
                               (next_fault_probe_at_ != std::chrono::steady_clock::time_point{}) &&
                               (now_tp >= next_fault_probe_at_);
        if (probe_due) {
            write_fault_halted_ = false;
            stats_.write_fault_halted = false;
            pinned_disk_full_ = false;
            consecutive_write_failures_ = 0;
            next_write_retry_at_ = {};
            next_fault_probe_at_ = now_tp + std::chrono::milliseconds(cfg_.fault_recovery_probe_ms);
        } else {
            ++stats_.entries_dropped_pressure;
            return 0;
        }
    }
    if (!is_pinned) {
        while (!staged_queue_.empty() &&
               stats_.live_staged_bytes + stats_.live_in_flight_bytes + ram_b > eff_max_staged) {
            bool dropped_any = false;
            for (auto qit = staged_queue_.begin(); qit != staged_queue_.end(); ++qit) {
                auto eit = entries_.find(*qit);
                if (eit != entries_.end() &&
                    eit->second->state == KvEntryState::staged &&
                    eit->second->eviction_class == EvictionClass::ephemeral_cache) {
                    Entry & victim = *eit->second;
                    remove_entry_locked(victim, /*free_disk_now=*/false);
                    entries_.erase(eit);
                    ++stats_.entries_dropped_pressure;
                    dropped_any = true;
                    break;
                }
            }
            if (!dropped_any) {
                // Only in_flight or pinned_live remain; skip this ephemeral submission cleanly.
                ++stats_.entries_dropped_pressure;
                return 0;
            }
        }
        // Final budget guard when staged_queue_ is empty (e.g. only in_flight bytes remain or ram_b > cap).
        if (stats_.live_staged_bytes + stats_.live_in_flight_bytes + ram_b > eff_max_staged) {
            ++stats_.entries_dropped_pressure;
            return 0;
        }
    }

    auto e = std::make_unique<Entry>();
    e->id = next_id_++;
    e->content_hash = h;
    e->token_ids = record.token_ids;
    e->lora_key = record.lora_key;
    e->compat_key = record.compat_key;
    e->kv_namespace = record.kv_namespace;
    e->eviction_class = record.eviction_class;
    e->state = KvEntryState::staged;
    e->ram_bytes = ram_b;
    e->index_bytes = sizeof(Entry) + record.token_ids.size() * sizeof(std::int32_t) +
                     record.lora_key.size() + record.compat_key.size();
    e->payload_bytes = payload_b;
    e->disk_total_bytes = disk_total;
    e->staged_since_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    e->ram_payload = std::make_shared<KvSegmentedRecord>(std::move(record)); // zero-copy move!

    const std::uint64_t id = e->id;
    stats_.live_staged_bytes += e->ram_bytes;
    stats_.live_index_bytes += e->index_bytes;
    hash_to_id_[h] = id;
    if (is_pinned) {
        staged_queue_.push_front(id); // pinned_live prioritized ahead of ephemeral cache
    } else {
        staged_queue_.push_back(id);
    }
    entries_[id] = std::move(e);

    if (is_pinned || stats_.live_staged_bytes >= cfg_.coalesce_bytes) {
        cv_.notify_one();
    }
    return id;
}

std::optional<KvArenaMatch> KvSpillArena::find_best_lcp(const std::vector<std::int32_t> & query_tokens,
                                                        KvNamespace kv_namespace,
                                                        const std::string & lora_key,
                                                        const std::string & compat_key,
                                                        int min_lcp) const {
    if (!enabled_ || query_tokens.empty()) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lk(mu_);
    std::optional<KvArenaMatch> best;
    for (const auto & kv : entries_) {
        const Entry & e = *kv.second;
        if (e.state == KvEntryState::invalid) continue;
        // Strict namespace, LoRA, and compat isolation
        if (e.kv_namespace != kv_namespace) continue;
        if (e.lora_key != lora_key) continue;
        if (e.compat_key != compat_key) continue;

        const int lcp = compute_lcp(query_tokens, e.token_ids);
        if (lcp < min_lcp) continue;
        if (!best.has_value() || lcp > best->lcp_tokens ||
            (lcp == best->lcp_tokens && e.state != KvEntryState::committed && best->state == KvEntryState::committed)) {
            best = KvArenaMatch{ e.id, lcp, e.state, e.token_ids.size() };
        }
    }
    return best;
}

std::optional<KvArenaMatch> KvSpillArena::find_better(const std::vector<std::int32_t> & query_tokens,
                                                      KvNamespace kv_namespace,
                                                      const std::string & lora_key,
                                                      const std::string & compat_key,
                                                      float base_f_keep,
                                                      float base_f_sim) const {
    if (!enabled_ || query_tokens.empty()) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lk(mu_);
    float best_f_keep = base_f_keep;
    float best_f_sim = base_f_sim;
    std::optional<KvArenaMatch> best;

    for (const auto & kv : entries_) {
        const Entry & e = *kv.second;
        if (e.state == KvEntryState::invalid || e.token_ids.empty()) continue;
        if (e.kv_namespace != kv_namespace) continue;
        if (e.lora_key != lora_key) continue;
        if (e.compat_key != compat_key) continue;

        const int lcp = compute_lcp(query_tokens, e.token_ids);
        if (lcp <= 0) continue;
        const float f_keep = static_cast<float>(lcp) / static_cast<float>(e.token_ids.size());
        const float f_sim = static_cast<float>(lcp) / static_cast<float>(query_tokens.size());
        if (f_keep < 0.25f) continue;
        if (best_f_keep < f_keep && best_f_sim < f_sim) {
            best_f_keep = f_keep;
            best_f_sim = f_sim;
            best = KvArenaMatch{ e.id, lcp, e.state, e.token_ids.size() };
        }
    }
    return best;
}

std::string KvSpillArena::summary_line() const {
    const auto s = stats();
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "[ppr-kv] arena summary enabled=%d direct_io=%d submitted=%llu dedup=%llu absorbed=%llu drop_small=%llu "
        "staged_ram_hits=%llu in_flight_ram_hits=%llu disk_hits=%llu batches=%llu entries_written=%llu "
        "write_syscalls=%llu written_mib=%.2f read_mib=%.2f p0_yields=%llu read_yields=%llu "
        "evicted=%llu corrupt_pruned=%llu checksum_err=%llu io_err=%llu last_errno=%d halted=%d slots=%u/%u",
        s.enabled ? 1 : 0,
        s.direct_io_active ? 1 : 0,
        static_cast<unsigned long long>(s.entries_submitted),
        static_cast<unsigned long long>(s.entries_deduplicated),
        static_cast<unsigned long long>(s.entries_absorbed_in_place),
        static_cast<unsigned long long>(s.entries_dropped_small),
        static_cast<unsigned long long>(s.staged_ram_hits),
        static_cast<unsigned long long>(s.in_flight_ram_hits),
        static_cast<unsigned long long>(s.disk_hits),
        static_cast<unsigned long long>(s.batches_flushed),
        static_cast<unsigned long long>(s.entries_written),
        static_cast<unsigned long long>(s.write_syscalls),
        static_cast<double>(s.bytes_written) / (1024.0 * 1024.0),
        static_cast<double>(s.bytes_read) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(s.p0_yields),
        static_cast<unsigned long long>(s.read_priority_yields),
        static_cast<unsigned long long>(s.entries_evicted),
        static_cast<unsigned long long>(s.corrupt_entries_pruned),
        static_cast<unsigned long long>(s.checksum_errors),
        static_cast<unsigned long long>(s.io_errors),
        s.last_write_errno,
        s.write_fault_halted ? 1 : 0,
        s.used_slots, s.total_slots);
    return std::string(buf);
}

bool KvSpillArena::restore(std::uint64_t entry_id,
                           KvSegmentedRecord & out_record,
                           bool * from_ram_out,
                           bool consume_ephemeral) {
    if (!enabled_ || entry_id == 0) {
        return false;
    }
    // Tier-1 I/O priority: signal active read so background writer yields immediately,
    // and wake the writer immediately upon completion instead of making it sleep 5ms (Opt 4a).
    struct ActiveReadGuard {
        std::atomic<std::uint32_t> & counter;
        std::atomic<bool> & writer_waiting;
        std::mutex & mu;
        std::condition_variable & cv;
        ActiveReadGuard(std::atomic<std::uint32_t> & c,
                        std::atomic<bool> & ww,
                        std::mutex & m,
                        std::condition_variable & v)
            : counter(c), writer_waiting(ww), mu(m), cv(v) {
            counter.fetch_add(1, std::memory_order_acq_rel);
        }
        ~ActiveReadGuard() {
            if (counter.fetch_sub(1, std::memory_order_acq_rel) == 1u &&
                writer_waiting.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mu);
                cv.notify_one();
            }
        }
    } read_guard(active_reads_, writer_waiting_for_read_, mu_, cv_);

    std::uint64_t snap_epoch = 0;
    std::uint64_t snap_disk_total = 0;
    std::vector<SlotExtent> snap_extents;
    std::shared_ptr<KvSegmentedRecord> in_flight_ram_ref;

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(entry_id);
        if (it == entries_.end() || it->second->state == KvEntryState::invalid) {
            return false;
        }
        Entry & e = *it->second;

        // 1. Staged RAM hit -> cancel disk write completely (0 disk write, 0 disk read, 0 copy when consumed!)
        if (e.state == KvEntryState::staged && e.ram_payload) {
            ++stats_.staged_ram_hits;
            if (from_ram_out) *from_ram_out = true;
            if (consume_ephemeral && e.eviction_class == EvictionClass::ephemeral_cache) {
                auto payload = std::move(e.ram_payload);
                remove_entry_locked(e, /*free_disk_now=*/false);
                entries_.erase(it);
                out_record = std::move(*payload);
            } else {
                out_record = e.ram_payload->clone();
            }
            return true;
        }

        // 2. In-flight RAM hit -> grab shared_ptr directly from RAM (0 disk read, ZERO blackout window!)
        if (e.state == KvEntryState::in_flight && e.ram_payload) {
            in_flight_ram_ref = e.ram_payload;
            ++stats_.in_flight_ram_hits;
            if (from_ram_out) *from_ram_out = true;
        } else if (e.state == KvEntryState::committed && !e.extents.empty()) {
            // 3. Committed on disk -> pin in_flight_refs so extents cannot be evicted/reused during pread!
            ++e.in_flight_refs;
            snap_epoch = e.slot_epoch;
            snap_disk_total = e.disk_total_bytes;
            snap_extents = e.extents;
            stats_.live_readback_bytes += snap_disk_total;
        } else {
            return false;
        }
    }

    if (in_flight_ram_ref) {
        out_record = in_flight_ram_ref->clone();
        return true;
    }

    // Track readback_bytes cleanly on every exit path
    struct ReadbackTicketGuard {
        std::mutex & mu;
        KvSpillArenaStats & stats;
        std::uint64_t bytes;
        ~ReadbackTicketGuard() {
            std::lock_guard<std::mutex> lk(mu);
            stats.live_readback_bytes = (stats.live_readback_bytes >= bytes)
                ? (stats.live_readback_bytes - bytes) : 0;
        }
    } rb_guard{ mu_, stats_, snap_disk_total };

    // Read extents from disk outside lock
    std::vector<std::uint8_t> raw_buf(static_cast<std::size_t>(snap_disk_total));
    bool io_ok = true;
    std::size_t copied = 0;
    const std::uint64_t slot_sz = cfg_.slot_size_bytes;
    AlignedDirectBuf direct_read_buf;
    for (const auto & ext : snap_extents) {
        if (copied >= raw_buf.size()) break;
        const std::uint64_t ext_bytes = static_cast<std::uint64_t>(ext.count) * slot_sz;
        const std::size_t to_read = static_cast<std::size_t>(
            std::min<std::uint64_t>(ext_bytes, raw_buf.size() - copied));
        const std::uint64_t off = static_cast<std::uint64_t>(ext.start_slot) * slot_sz;
        if (direct_io_active_) {
            const std::size_t max_chunk = align_up_sz(16ULL << 20, direct_io_align_bytes_);
            const std::size_t total_aligned = align_up_sz(to_read, direct_io_align_bytes_);
            if (total_aligned > ext_bytes) {
                io_ok = false;
                break;
            }
            std::size_t ext_done = 0;
            while (ext_done < to_read) {
                const std::size_t rem_valid = to_read - ext_done;
                const std::size_t chunk_valid = std::min(rem_valid, max_chunk);
                const std::size_t chunk_aligned = align_up_sz(chunk_valid, direct_io_align_bytes_);
                if (ext_done + chunk_aligned > ext_bytes ||
                    !direct_read_buf.ensure(chunk_aligned, direct_io_align_bytes_) ||
                    !pread_all_fd(fd_, direct_read_buf.ptr, chunk_aligned, off + ext_done)) {
                    io_ok = false;
                    break;
                }
                std::memcpy(raw_buf.data() + copied + ext_done, direct_read_buf.ptr, chunk_valid);
                ext_done += chunk_valid;
            }
            if (!io_ok) {
                break;
            }
        } else {
            if (!pread_all_fd(fd_, raw_buf.data() + copied, to_read, off)) {
                io_ok = false;
                break;
            }
            drop_file_page_cache(fd_, off, to_read);
        }
        copied += to_read;
    }

    bool checksum_failed = false;
    KvSegmentedRecord parsed;
    const bool ok = io_ok && copied == raw_buf.size() &&
                    deserialize_verified_record(raw_buf, entry_id, snap_epoch, parsed, checksum_failed);

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(entry_id);
        if (it != entries_.end()) {
            Entry & e = *it->second;
            if (e.in_flight_refs > 0) {
                --e.in_flight_refs;
            }
            if (!ok) {
                // Fail-closed instant corrupt-entry pruning (by exact entry_id + slot_epoch)!
                if (checksum_failed) {
                    ++stats_.checksum_errors;
                } else {
                    ++stats_.io_errors;
                }
                if (e.slot_epoch == snap_epoch && e.state != KvEntryState::invalid) {
                    remove_entry_locked(e, /*free_disk_now=*/true);
                    ++stats_.corrupt_entries_pruned;
                    if (e.in_flight_refs == 0) {
                        entries_.erase(it);
                    }
                } else if (e.deferred_free_extents && e.in_flight_refs == 0) {
                    release_extents_if_idle_locked(e);
                    if (e.state == KvEntryState::invalid) {
                        entries_.erase(it);
                    }
                }
                return false;
            }

            // Valid readback!
            stats_.bytes_read += snap_disk_total;
            ++stats_.disk_hits;
            if (e.deferred_free_extents && e.in_flight_refs == 0) {
                release_extents_if_idle_locked(e);
                if (e.state == KvEntryState::invalid) {
                    entries_.erase(it);
                }
            } else if (e.in_lru) {
                lru_order_.splice(lru_order_.begin(), lru_order_, e.lru_it);
            }
        } else if (!ok) {
            if (checksum_failed) ++stats_.checksum_errors;
            else ++stats_.io_errors;
            return false;
        }
    }

    if (from_ram_out) *from_ram_out = false;
    out_record = std::move(parsed);
    return true;
}

bool KvSpillArena::unpin_and_erase(std::uint64_t entry_id) {
    if (!enabled_ || entry_id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(entry_id);
    if (it == entries_.end()) {
        return false;
    }
    Entry & e = *it->second;
    const bool in_flight = (e.state == KvEntryState::in_flight);
    const bool freed_disk_slots = (!e.extents.empty() && e.in_flight_refs == 0);
    remove_entry_locked(e, /*free_disk_now=*/true);
    if (!in_flight && e.in_flight_refs == 0) {
        entries_.erase(it);
    }
    // A3: Only clear write_fault_halted_ when actual committed disk extents were reclaimed.
    // Erasing a failed staged entry (0 disk extents) must NOT defeat the write-fault halt latch.
    if (freed_disk_slots && (write_fault_halted_ || pinned_disk_full_)) {
        write_fault_halted_ = false;
        stats_.write_fault_halted = false;
        pinned_disk_full_ = false;
        consecutive_write_failures_ = 0;
        next_write_retry_at_ = {};
        next_fault_probe_at_ = {};
    }
    if (!pinned_disk_full_ && !write_fault_halted_ && !staged_queue_.empty()) {
        cv_.notify_one();
    }
    return true;
}

void KvSpillArena::flush_sync() {
    if (!enabled_) {
        return;
    }
    std::unique_lock<std::mutex> lk(mu_);
    if (stop_ || stopped_) {
        return;
    }
    // A3: If the writer is already idle with an empty staged queue (e.g. after an ephemeral-only
    // write fault whose failed entries were dropped), an explicit flush_sync() acts as a clean
    // fault-reset probe so subsequent pinned_live submits are not permanently locked out.
    if (staged_queue_.empty() && !writer_busy_ && (write_fault_halted_ || pinned_disk_full_)) {
        write_fault_halted_ = false;
        stats_.write_fault_halted = false;
        pinned_disk_full_ = false;
        consecutive_write_failures_ = 0;
        next_write_retry_at_ = {};
        next_fault_probe_at_ = {};
        return;
    }
    flush_requested_ = true;
    cv_.notify_one();
    flush_done_cv_.wait(lk, [&]() {
        return stop_ || (!writer_busy_ && (!flush_requested_ || staged_queue_.empty()));
    });
}

bool KvSpillArena::is_committed(std::uint64_t entry_id) const noexcept {
    if (!enabled_ || entry_id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(entry_id);
    return it != entries_.end() && it->second->state == KvEntryState::committed;
}

KvSpillArenaStats KvSpillArena::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    KvSpillArenaStats s = stats_;
    s.live_entries = 0;
    for (const auto & kv : entries_) {
        if (kv.second->state != KvEntryState::invalid) {
            ++s.live_entries;
        }
    }
    if (allocator_) {
        s.total_slots = allocator_->total_slots();
        s.used_slots = allocator_->used_slots();
        s.free_extent_count = allocator_->free_extent_count();
    }
    return s;
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> KvSpillArena::debug_entry_byte_ranges(std::uint64_t entry_id) const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(entry_id);
    if (it == entries_.end() || it->second->state != KvEntryState::committed) {
        return out;
    }
    for (const auto & ext : it->second->extents) {
        out.emplace_back(
            static_cast<std::uint64_t>(ext.start_slot) * cfg_.slot_size_bytes,
            static_cast<std::uint64_t>(ext.count) * cfg_.slot_size_bytes);
    }
    return out;
}

void KvSpillArena::set_test_write_fault(int err_no, bool simulate_short_write, std::uint32_t remaining_faults) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (err_no == 0 || remaining_faults == 0u) {
        test_write_fault_errno_ = 0;
        test_write_fault_short_write_ = false;
        test_write_fault_remaining_ = 0u;
    } else {
        test_write_fault_errno_ = err_no;
        test_write_fault_short_write_ = simulate_short_write;
        test_write_fault_remaining_ = remaining_faults;
    }
}

void KvSpillArena::writer_loop() {
    set_thread_idle_ioprio();

    struct InFlightJob {
        std::uint64_t id = 0;
        std::uint64_t slot_epoch = 0;
        std::uint64_t ram_bytes = 0;
        std::uint64_t disk_total_bytes = 0;
        EvictionClass eviction_class = EvictionClass::ephemeral_cache;
        std::vector<SlotExtent> extents;
        std::shared_ptr<KvSegmentedRecord> payload;
    };

    AlignedDirectBuf direct_write_buf;
    std::uint32_t consecutive_yields = 0;
    while (true) {
        std::vector<InFlightJob> jobs;
        {
            std::unique_lock<std::mutex> lk(mu_);
            auto has_pinned_staged = [&]() -> bool {
                for (const std::uint64_t id : staged_queue_) {
                    auto it = entries_.find(id);
                    if (it != entries_.end() && it->second->eviction_class == EvictionClass::pinned_live) {
                        return true;
                    }
                }
                return false;
            };

            auto has_ready_staged = [&]() -> bool {
                return !staged_queue_.empty() &&
                       (stats_.live_staged_bytes >= cfg_.coalesce_bytes || has_pinned_staged());
            };

            auto has_auto_work = [&]() -> bool {
                return !pinned_disk_full_ && !write_fault_halted_ && has_ready_staged();
            };

            // P2-4: Allow time-bounded cooldown recovery probing even when staged_queue_ holds
            // only ephemeral_cache records (e.g. llama-server prompt cache after initial ENOSPC).
            auto fault_probe_armed = [&]() -> bool {
                return write_fault_halted_ &&
                       cfg_.fault_recovery_probe_ms > 0 &&
                       next_fault_probe_at_ != std::chrono::steady_clock::time_point{} &&
                       has_ready_staged();
            };

            // A3 / P2-4: Wait without busy-looping; use wait_until for transient backoff or fault cooldown probe.
            while (!stop_ && !flush_requested_) {
                if (has_auto_work()) {
                    const auto now_tp = std::chrono::steady_clock::now();
                    if (next_write_retry_at_ > now_tp) {
                        cv_.wait_until(lk, next_write_retry_at_, [&]() {
                            return stop_ || flush_requested_ ||
                                   std::chrono::steady_clock::now() >= next_write_retry_at_;
                        });
                        continue;
                    }
                    break;
                }
                if (fault_probe_armed()) {
                    const auto now_tp = std::chrono::steady_clock::now();
                    if (now_tp < next_fault_probe_at_) {
                        cv_.wait_until(lk, next_fault_probe_at_, [&]() {
                            return stop_ || flush_requested_ || has_auto_work() ||
                                   !fault_probe_armed() ||
                                   std::chrono::steady_clock::now() >= next_fault_probe_at_;
                        });
                        continue;
                    }
                    // Cooldown elapsed: allow one bounded recovery probe batch.
                    // If the write still fails with ENOSPC/EIO, write_fault_halted_ and
                    // next_fault_probe_at_ are immediately re-armed after the failed batch.
                    write_fault_halted_ = false;
                    stats_.write_fault_halted = false;
                    pinned_disk_full_ = false;
                    consecutive_write_failures_ = 0;
                    next_write_retry_at_ = {};
                    next_fault_probe_at_ = now_tp + std::chrono::milliseconds(cfg_.fault_recovery_probe_ms);
                    break;
                }
                cv_.wait(lk, [&]() {
                    return stop_ || flush_requested_ || has_auto_work() || fault_probe_armed();
                });
            }

            if (stop_ && (!cfg_.flush_on_exit || staged_queue_.empty() ||
                          write_fault_halted_ || pinned_disk_full_ || consecutive_write_failures_ > 0)) {
                writer_busy_ = false;
                flush_done_cv_.notify_all();
                break;
            }
            if (staged_queue_.empty()) {
                flush_requested_ = false;
                writer_busy_ = false;
                flush_done_cv_.notify_all();
                if (stop_) break;
                continue;
            }

            // Compute oldest staged entry wait time (Opt 4a observability + starvation guard).
            const std::int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            double oldest_wait_ms = 0.0;
            for (std::uint64_t id : staged_queue_) {
                auto it = entries_.find(id);
                if (it != entries_.end() && it->second->state == KvEntryState::staged && it->second->staged_since_ns > 0) {
                    const double w_ms = static_cast<double>(now_ns - it->second->staged_since_ns) / 1e6;
                    if (w_ms > oldest_wait_ms) {
                        oldest_wait_ms = w_ms;
                    }
                }
            }
            if (oldest_wait_ms > stats_.max_staged_wait_ms) {
                stats_.max_staged_wait_ms = oldest_wait_ms;
            }

            // Tier-1 live read & P0 MoE I/O yield before starting disk batch,
            // with immediate read-completion wakeup and bounded starvation guard for urgent RAM-release writes.
            if (!stop_) {
                const bool urgent_write = flush_requested_ || has_pinned_staged();
                const bool starvation_guard = urgent_write && (consecutive_yields >= 4u || oldest_wait_ms >= 20.0);
                if (active_reads_.load(std::memory_order_acquire) > 0) {
                    if (starvation_guard) {
                        ++stats_.starvation_guard_grants;
                        consecutive_yields = 0;
                    } else {
                        ++stats_.read_priority_yields;
                        ++consecutive_yields;
                        writer_waiting_for_read_.store(true, std::memory_order_release);
                        cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                            return stop_ || active_reads_.load(std::memory_order_acquire) == 0;
                        });
                        writer_waiting_for_read_.store(false, std::memory_order_release);
                        if (!stop_ && active_reads_.load(std::memory_order_acquire) == 0) {
                            ++stats_.read_wakeups;
                        }
                        continue;
                    }
                } else if (same_disk_as_p0_ && cfg_.p0_io_probe && cfg_.p0_io_probe->is_busy()) {
                    if (starvation_guard) {
                        ++stats_.starvation_guard_grants;
                        consecutive_yields = 0;
                    } else {
                        ++stats_.p0_yields;
                        ++consecutive_yields;
                        cv_.wait_for(lk, std::chrono::milliseconds(2), [&]() { return stop_; });
                        continue;
                    }
                }
            }
            consecutive_yields = 0;

            writer_busy_ = true;

            // Opt 4b: Cap single background write batch so giant flushes don't monopolize the SSD queue.
            std::uint64_t effective_batch_cap = cfg_.max_batch_bytes;
            if (same_disk_as_p0_ && cfg_.p0_io_probe && cfg_.p0_io_probe->is_busy()) {
                constexpr std::uint64_t kContendedBatchCap = 4ULL << 20;
                effective_batch_cap = (effective_batch_cap == 0)
                    ? kContendedBatchCap
                    : std::min<std::uint64_t>(effective_batch_cap, kContendedBatchCap);
            }
            std::uint64_t batch_disk_bytes = 0;

            // Transition staged -> in_flight with atomic budget ticket transfer & extent allocation!
            std::list<std::uint64_t> remaining_staged;
            while (!staged_queue_.empty()) {
                const std::uint64_t id = staged_queue_.front();
                auto it = entries_.find(id);
                if (it == entries_.end() || it->second->state != KvEntryState::staged || !it->second->ram_payload) {
                    staged_queue_.pop_front();
                    continue;
                }
                Entry & e = *it->second;
                if (effective_batch_cap > 0 && !jobs.empty() &&
                    batch_disk_bytes + e.disk_total_bytes > effective_batch_cap) {
                    ++stats_.batch_cap_splits;
                    while (!staged_queue_.empty()) {
                        remaining_staged.push_back(staged_queue_.front());
                        staged_queue_.pop_front();
                    }
                    break;
                }
                staged_queue_.pop_front();
                const std::uint32_t need_slots = static_cast<std::uint32_t>(
                    (e.disk_total_bytes + cfg_.slot_size_bytes - 1) / cfg_.slot_size_bytes);

                std::vector<SlotExtent> exts;
                std::uint64_t epoch = 0;
                if (!evict_ephemeral_for_slots_locked(need_slots) ||
                    !allocator_->allocate(need_slots, exts, epoch)) {
                    if (e.eviction_class == EvictionClass::pinned_live) {
                        // NEVER drop sole live RAM copy! Keep staged & report I/O pressure fail-closed.
                        ++stats_.io_errors;
                        pinned_disk_full_ = true;
                        remaining_staged.push_back(id);
                        continue;
                    }
                    // Ephemeral cache cannot fit even after evicting -> drop cleanly.
                    remove_entry_locked(e, /*free_disk_now=*/false);
                    entries_.erase(it);
                    ++stats_.entries_dropped_pressure;
                    continue;
                }

                // Atomic ticket transfer: staged_bytes -> in_flight_bytes (total stays invariant!)
                stats_.live_staged_bytes = (stats_.live_staged_bytes >= e.ram_bytes)
                    ? (stats_.live_staged_bytes - e.ram_bytes) : 0;
                stats_.live_in_flight_bytes += e.ram_bytes;
                e.state = KvEntryState::in_flight;
                e.slot_epoch = epoch;
                e.extents = exts;
                ++e.in_flight_refs;
                batch_disk_bytes += e.disk_total_bytes;

                jobs.push_back(InFlightJob{
                    e.id, epoch, e.ram_bytes, e.disk_total_bytes, e.eviction_class,
                    std::move(exts), e.ram_payload
                });
            }
            staged_queue_ = std::move(remaining_staged);
            if (jobs.empty()) {
                flush_requested_ = false;
                writer_busy_ = false;
                flush_done_cv_.notify_all();
                if (stop_) break;
                continue;
            }
        }

        // ---- Outside lock: acquire shared per-physical-device in-flight I/O budget (Opt 4b) ----
        std::uint64_t req_inflight_bytes = 0;
        for (const auto & job : jobs) {
            req_inflight_bytes += job.disk_total_bytes;
        }
        std::uint64_t granted_device_bytes = 0;
        bool waited_device_budget = false;
        if (cfg_.share_device_budget && cfg_.max_device_inflight_bytes > 0 && !physical_device_id_.empty()) {
            granted_device_bytes = DeviceIoBudgetRegistry::instance().acquire(
                physical_device_id_, req_inflight_bytes, cfg_.max_device_inflight_bytes,
                stop_atomic_, waited_device_budget);
        }
        struct DeviceBudgetGuard {
            std::string dev_id;
            std::uint64_t granted = 0;
            ~DeviceBudgetGuard() {
                if (granted > 0) {
                    DeviceIoBudgetRegistry::instance().release(dev_id, granted);
                }
            }
        } dev_budget_guard{ physical_device_id_, granted_device_bytes };

        // ---- Outside lock: zero-copy scatter-gather preparation + contiguous-run pwritev ----
        std::vector<PreparedRecordSpans> preps;
        preps.reserve(jobs.size());
        std::vector<PhysicalRun> runs;
        runs.reserve(jobs.size() * 2);

        for (const auto & job : jobs) {
            preps.push_back(prepare_record_spans_zero_copy(job.id, job.slot_epoch, *job.payload));
            slice_record_into_physical_runs(
                preps.back().logical_spans, preps.back().total_bytes,
                job.extents, cfg_.slot_size_bytes, runs);
        }

        // Sort runs by physical file offset and coalesce adjacent runs (inserting zero-copy slot-boundary pad)
        // so physically adjacent entries flush in a single contiguous pwritev syscall!
        std::sort(runs.begin(), runs.end(), [](const PhysicalRun & a, const PhysicalRun & b) {
            return a.offset < b.offset;
        });

        std::vector<PhysicalRun> merged_runs;
        merged_runs.reserve(runs.size());
        for (auto & r : runs) {
            if (!merged_runs.empty()) {
                auto & prev = merged_runs.back();
                const std::uint64_t prev_end = prev.offset + prev.length;
                if (r.offset >= prev_end && (r.offset - prev_end) < cfg_.slot_size_bytes) {
                    const std::uint64_t gap = r.offset - prev_end;
                    if (gap > 0) {
                        append_zero_pad_spans(prev.spans, gap);
                        prev.length += gap;
                    }
                    prev.spans.insert(prev.spans.end(), r.spans.begin(), r.spans.end());
                    prev.length += r.length;
                    continue;
                }
            }
            merged_runs.push_back(std::move(r));
        }

        bool batch_ok = true;
        int batch_err_no = 0;
        std::size_t batch_syscalls = 0;
        std::uint64_t batch_bytes_written = 0;
        int injected_fault_errno = 0;
        bool injected_short_write = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (test_write_fault_remaining_ > 0u && test_write_fault_errno_ != 0) {
                injected_fault_errno = test_write_fault_errno_;
                injected_short_write = test_write_fault_short_write_;
                --test_write_fault_remaining_;
                if (test_write_fault_remaining_ == 0u) {
                    test_write_fault_errno_ = 0;
                    test_write_fault_short_write_ = false;
                }
            }
        }
        for (const auto & mr : merged_runs) {
            if (injected_fault_errno != 0) {
                if (injected_short_write && !direct_io_active_ && !mr.spans.empty() && mr.spans[0].size > 0) {
                    const std::size_t partial_len = std::min<std::size_t>(
                        mr.spans[0].size, std::max<std::size_t>(1u, static_cast<std::size_t>(mr.length / 2u)));
                    std::vector<WriteSpan> partial_spans{ WriteSpan{ mr.spans[0].data, partial_len } };
                    int ignored_err = 0;
                    (void) pwritev_all_contiguous(fd_, mr.offset, partial_spans, kMaxArenaPwritevBytes,
                                                  batch_syscalls, batch_bytes_written, &ignored_err);
                }
                batch_ok = false;
                batch_err_no = injected_fault_errno;
                break;
            }
            int err_no = 0;
            if (direct_io_active_) {
                if (!pwritev_all_direct(fd_, mr.offset, mr.spans, direct_io_align_bytes_,
                                        static_cast<std::size_t>(direct_write_chunk_cap_bytes_),
                                        direct_write_buf, batch_syscalls, batch_bytes_written, &err_no)) {
                    batch_ok = false;
                    batch_err_no = err_no;
                    break;
                }
            } else {
                if (!pwritev_all_contiguous(fd_, mr.offset, mr.spans, kMaxArenaPwritevBytes,
                                            batch_syscalls, batch_bytes_written, &err_no)) {
                    batch_ok = false;
                    batch_err_no = err_no;
                    break;
                }
                drop_file_page_cache(fd_, mr.offset, mr.length);
            }
        }

        // ---- Re-acquire lock: commit in_flight -> committed (or rollback cleanly on error) ----
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (waited_device_budget) {
                ++stats_.device_budget_waits;
            }
            if (batch_ok) {
                ++stats_.batches_flushed;
                stats_.write_syscalls += batch_syscalls;
                stats_.bytes_written += batch_bytes_written;
                consecutive_write_failures_ = 0;
                write_fault_halted_ = false;
                pinned_disk_full_ = false;
                next_write_retry_at_ = {};
                next_fault_probe_at_ = {};
                stats_.last_write_errno = 0;
                stats_.write_fault_halted = false;
            } else {
                ++stats_.io_errors;
                stats_.last_write_errno = batch_err_no;
                ++consecutive_write_failures_;
                const bool fatal_space_or_ro =
                    (batch_err_no == ENOSPC || batch_err_no == EDQUOT ||
                     batch_err_no == EROFS  || batch_err_no == EFBIG  ||
                     batch_err_no == EBADF);
                constexpr std::uint32_t kMaxConsecutiveWriteRetries = 3u;
                if (fatal_space_or_ro || consecutive_write_failures_ >= kMaxConsecutiveWriteRetries) {
                    write_fault_halted_ = true;
                    stats_.write_fault_halted = true;
                    if (fatal_space_or_ro) {
                        pinned_disk_full_ = true;
                    }
                    next_write_retry_at_ = {};
                    next_fault_probe_at_ = (cfg_.fault_recovery_probe_ms > 0)
                        ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.fault_recovery_probe_ms))
                        : std::chrono::steady_clock::time_point{};
                } else {
                    const std::uint64_t delay_ms = (consecutive_write_failures_ == 1u) ? 10ULL : 40ULL;
                    next_write_retry_at_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms);
                    ++stats_.write_retry_backoffs;
                }
            }

            for (auto & job : jobs) {
                stats_.live_in_flight_bytes = (stats_.live_in_flight_bytes >= job.ram_bytes)
                    ? (stats_.live_in_flight_bytes - job.ram_bytes) : 0;
                auto it = entries_.find(job.id);
                if (it == entries_.end()) {
                    continue;
                }
                Entry & e = *it->second;
                if (e.in_flight_refs > 0) {
                    --e.in_flight_refs;
                }

                if (batch_ok && e.state == KvEntryState::in_flight) {
                    e.state = KvEntryState::committed;
                    e.ram_payload.reset(); // Release Host RAM copy ONLY AFTER disk commit!
                    lru_order_.push_front(e.id);
                    e.lru_it = lru_order_.begin();
                    e.in_lru = true;
                    ++stats_.entries_written;
                } else if (!batch_ok && e.state == KvEntryState::in_flight) {
                    // I/O failure rollback: release physical extents without clearing pinned_disk_full_!
                    release_extents_if_idle_locked(e, /*allow_clear_disk_full=*/false);
                    if (e.eviction_class == EvictionClass::pinned_live) {
                        // Roll back pinned_live to staged so sole Host RAM copy is NEVER lost!
                        e.state = KvEntryState::staged;
                        stats_.live_staged_bytes += e.ram_bytes;
                        staged_queue_.push_front(e.id);
                    } else {
                        remove_entry_locked(e, /*free_disk_now=*/true);
                        if (e.in_flight_refs == 0) {
                            entries_.erase(it);
                        }
                    }
                } else {
                    // Entry was invalidated concurrently while in_flight
                    e.ram_payload.reset();
                    release_extents_if_idle_locked(e, /*allow_clear_disk_full=*/batch_ok);
                    if (e.in_flight_refs == 0) {
                        entries_.erase(it);
                    }
                }
            }

            if (staged_queue_.empty() || !batch_ok || pinned_disk_full_ || write_fault_halted_) {
                flush_requested_ = false;
            }
            writer_busy_ = false;
            flush_done_cv_.notify_all();
        }
    }
}

// ============================================================================
// atomic_write_file_coalesced
// ============================================================================

bool atomic_write_file_coalesced(const std::string & filepath,
                                 const std::vector<WriteSpan> & spans,
                                 std::size_t * bytes_written_out,
                                 std::size_t * syscalls_out,
                                 std::string * error_out,
                                 bool fsync_durable) {
    if (bytes_written_out) *bytes_written_out = 0;
    if (syscalls_out) *syscalls_out = 0;

    std::size_t expected_total = 0;
    for (const auto & sp : spans) {
        expected_total += sp.size;
    }

    const std::uint64_t seq = g_atomic_write_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path = filepath + ".pprtmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) {
        if (error_out) *error_out = std::string("open tmp failed: ") + std::strerror(errno);
        return false;
    }
    configure_fd_nocache(fd);

    std::size_t calls = 0;
    std::uint64_t written = 0;
    int err_no = 0;
    const bool ok = pwritev_all_contiguous(fd, 0, spans, kAtomicFileChunkBytes, calls, written, &err_no);
    if (!ok || written != expected_total) {
        ::close(fd);
        (void) ::unlink(tmp_path.c_str());
        if (error_out) {
            *error_out = std::string("pwritev failed: ") + std::strerror(err_no ? err_no : EIO);
        }
        return false;
    }

    if (fsync_durable) {
        if (::fsync(fd) != 0) {
            const int e = errno;
            ::close(fd);
            (void) ::unlink(tmp_path.c_str());
            if (error_out) *error_out = std::string("fsync tmp failed: ") + std::strerror(e);
            return false;
        }
    }
    drop_file_page_cache(fd, 0, written);
    if (::close(fd) != 0) {
        const int e = errno;
        (void) ::unlink(tmp_path.c_str());
        if (error_out) *error_out = std::string("close tmp failed: ") + std::strerror(e);
        return false;
    }

    if (::rename(tmp_path.c_str(), filepath.c_str()) != 0) {
        const int e = errno;
        (void) ::unlink(tmp_path.c_str());
        if (error_out) *error_out = std::string("atomic rename failed: ") + std::strerror(e);
        return false;
    }

    if (fsync_durable) {
        const auto parent = std::filesystem::path(filepath).parent_path();
        if (!parent.empty()) {
            const int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (dfd >= 0) {
                (void) ::fsync(dfd);
                ::close(dfd);
            }
        }
    }

    if (bytes_written_out) *bytes_written_out = static_cast<std::size_t>(written);
    if (syscalls_out) *syscalls_out = calls;
    return true;
}

bool read_file_snapshot_single_open(const std::string & filepath,
                                    std::vector<std::uint8_t> & out_bytes,
                                    std::string * error_out) {
    out_bytes.clear();
    const int fd = ::open(filepath.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (error_out) *error_out = std::string("open snapshot failed: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        const int e = errno;
        ::close(fd);
        if (error_out) *error_out = std::string("fstat snapshot failed or non-regular file: ") + std::strerror(e);
        return false;
    }
    configure_fd_nocache(fd);
    const std::size_t total = static_cast<std::size_t>(st.st_size);
    out_bytes.resize(total);
    if (total > 0 && !pread_all_fd(fd, out_bytes.data(), total, 0)) {
        const int e = errno;
        ::close(fd);
        out_bytes.clear();
        if (error_out) *error_out = std::string("pread snapshot failed: ") + std::strerror(e ? e : EIO);
        return false;
    }
    drop_file_page_cache(fd, 0, total);
    ::close(fd);
    return true;
}

} // namespace ppr
