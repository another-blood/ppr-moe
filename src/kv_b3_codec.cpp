#include "ppr/kv_b3_codec.hpp"
#include "ppr/kv_spill_arena.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define PPR_B3_X86_RUNTIME_DISPATCH 1
#include <immintrin.h>
#else
#define PPR_B3_X86_RUNTIME_DISPATCH 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define PPR_B3_ARM64_NEON 1
#include <arm_neon.h>
#else
#define PPR_B3_ARM64_NEON 0
#endif

namespace ppr {
namespace {

constexpr std::uint32_t kB3BlobMagic = 0x50505233u; // "PPR3"
constexpr std::uint16_t kB3BlobVersion = 1u;

struct B3BlobHeader {
    std::uint32_t magic = kB3BlobMagic;
    std::uint16_t version = kB3BlobVersion;
    std::uint8_t  k_bits = 3;
    std::uint8_t  v_bits = 3;
    std::uint32_t page_tokens = 0;
    std::uint32_t n_embd_k = 0;
    std::uint32_t n_embd_v = 0;
    std::uint32_t k_bytes = 0;
    std::uint32_t v_bytes = 0;
};

std::size_t group_encoded_bytes(KvB3QuantSpec spec) noexcept {
    return 4u + (static_cast<std::size_t>(spec.group_size) * spec.bits) / 8u;
}

// ============================================================================
// Portable exact IEEE-754 binary16 <-> float32 scalar conversions
// (Bit-exact round-to-nearest-even with hardware F16C & ARMv8.0 vcvt_f16_f32!)
// ============================================================================

inline std::uint16_t f32_to_f16_scalar(float x) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp  = (bits >> 23) & 0xFFu;
    const std::uint32_t frac = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        return static_cast<std::uint16_t>(sign | 0x7C00u | (frac ? 0x0200u : 0u));
    }
    int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t sig = frac | 0x00800000u;
        const int shift = 14 - new_exp; // 14..24
        const std::uint32_t half = 1u << (shift - 1);
        const std::uint32_t rem = sig & ((1u << shift) - 1u);
        std::uint32_t mant = sig >> shift;
        if (rem > half || (rem == half && (mant & 1u))) {
            ++mant;
        }
        return static_cast<std::uint16_t>(sign | mant);
    }
    const std::uint32_t round_bit = 0x00001000u;
    std::uint32_t rounded = frac + round_bit - 1u + ((frac >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++new_exp;
        if (new_exp >= 31) {
            return static_cast<std::uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(new_exp) << 10) | (rounded >> 13));
}

inline float f16_to_f32_scalar(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1Fu;
    const std::uint32_t frac = h & 0x03FFu;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (frac == 0) {
            out = sign;
        } else {
            int e = -14;
            std::uint32_t f = frac;
            while ((f & 0x0400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x03FFu;
            out = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (frac << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
}

inline void pack_quantized_group(const std::uint8_t * best_q, std::uint32_t g, std::uint8_t bits, std::uint8_t * packed) noexcept {
    if (bits == 2) {
        for (std::uint32_t i = 0; i < g; i += 4) {
            packed[i >> 2] = static_cast<std::uint8_t>(
                (best_q[i + 0] & 3u) |
                ((best_q[i + 1] & 3u) << 2) |
                ((best_q[i + 2] & 3u) << 4) |
                ((best_q[i + 3] & 3u) << 6));
        }
    } else {
        for (std::uint32_t i = 0, o = 0; i < g; i += 8, o += 3) {
            const std::uint32_t w =
                (static_cast<std::uint32_t>(best_q[i + 0] & 7u) << 0) |
                (static_cast<std::uint32_t>(best_q[i + 1] & 7u) << 3) |
                (static_cast<std::uint32_t>(best_q[i + 2] & 7u) << 6) |
                (static_cast<std::uint32_t>(best_q[i + 3] & 7u) << 9) |
                (static_cast<std::uint32_t>(best_q[i + 4] & 7u) << 12) |
                (static_cast<std::uint32_t>(best_q[i + 5] & 7u) << 15) |
                (static_cast<std::uint32_t>(best_q[i + 6] & 7u) << 18) |
                (static_cast<std::uint32_t>(best_q[i + 7] & 7u) << 21);
            packed[o + 0] = static_cast<std::uint8_t>(w & 0xFFu);
            packed[o + 1] = static_cast<std::uint8_t>((w >> 8) & 0xFFu);
            packed[o + 2] = static_cast<std::uint8_t>((w >> 16) & 0xFFu);
        }
    }
}

inline void decode_2bit_lut_f16(const std::uint16_t lut4[4],
                                const std::uint8_t * __restrict packed,
                                std::uint32_t g,
                                std::uint16_t * __restrict out) noexcept {
    std::uint32_t pair_lut[16];
    for (std::uint32_t a = 0; a < 4; ++a) {
        for (std::uint32_t b = 0; b < 4; ++b) {
            pair_lut[a | (b << 2)] = static_cast<std::uint32_t>(lut4[a]) |
                                     (static_cast<std::uint32_t>(lut4[b]) << 16);
        }
    }
    std::uint32_t * __restrict out32 = reinterpret_cast<std::uint32_t *>(out);
    const std::uint32_t n_bytes = g >> 2;
    for (std::uint32_t k = 0; k < n_bytes; ++k) {
        const std::uint8_t byte = packed[k];
        out32[k * 2 + 0] = pair_lut[byte & 0x0Fu];
        out32[k * 2 + 1] = pair_lut[byte >> 4];
    }
}

inline void decode_group_f32_from_params(float lo,
                                         float sc,
                                         const std::uint8_t * __restrict packed,
                                         std::uint32_t g,
                                         std::uint8_t bits,
                                         float * __restrict out) noexcept {
    if (bits == 2) {
        const float lut[4] = { lo, lo + sc, lo + 2.0f * sc, lo + 3.0f * sc };
        for (std::uint32_t i = 0; i < g; i += 4) {
            const std::uint8_t b = packed[i >> 2];
            out[i + 0] = lut[(b >> 0) & 3u];
            out[i + 1] = lut[(b >> 2) & 3u];
            out[i + 2] = lut[(b >> 4) & 3u];
            out[i + 3] = lut[(b >> 6) & 3u];
        }
    } else {
        const float lut[8] = {
            lo, lo + sc, lo + 2.0f * sc, lo + 3.0f * sc,
            lo + 4.0f * sc, lo + 5.0f * sc, lo + 6.0f * sc, lo + 7.0f * sc
        };
        for (std::uint32_t i = 0, o = 0; i < g; i += 8, o += 3) {
            const std::uint32_t w =
                static_cast<std::uint32_t>(packed[o + 0]) |
                (static_cast<std::uint32_t>(packed[o + 1]) << 8) |
                (static_cast<std::uint32_t>(packed[o + 2]) << 16);
            out[i + 0] = lut[(w >> 0) & 7u];
            out[i + 1] = lut[(w >> 3) & 7u];
            out[i + 2] = lut[(w >> 6) & 7u];
            out[i + 3] = lut[(w >> 9) & 7u];
            out[i + 4] = lut[(w >> 12) & 7u];
            out[i + 5] = lut[(w >> 15) & 7u];
            out[i + 6] = lut[(w >> 18) & 7u];
            out[i + 7] = lut[(w >> 21) & 7u];
        }
    }
}

// ============================================================================
// Tier 0: Portable Scalar Kernels (0 AVX / 0 F16C — safe on any CPU / minimal VM)
// ============================================================================

void encode_rows_scalar(const float * src_f32,
                        std::uint32_t n_rows,
                        std::uint32_t row_elems,
                        KvB3QuantSpec spec,
                        std::uint8_t * dst_bytes) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const std::size_t row_bytes = static_cast<std::size_t>(n_groups) * g_bytes;
    const int qmax = (1 << spec.bits) - 1;
    const float qmax_f = static_cast<float>(qmax);
    const float shrinks_3[4] = { 1.00f, 0.90f, 0.80f, 0.72f };
    const float shrinks_2[4] = { 1.00f, 0.84f, 0.70f, 0.58f };
    const float * shrinks = (spec.bits == 3) ? shrinks_3 : shrinks_2;

    alignas(32) float clean[64];
    alignas(32) std::uint8_t best_q[64];
    alignas(32) std::uint8_t cur_q[64];

    for (std::uint32_t r = 0; r < n_rows; ++r) {
        const float * row_in = src_f32 + static_cast<std::size_t>(r) * row_elems;
        std::uint8_t * row_out = dst_bytes + static_cast<std::size_t>(r) * row_bytes;
        for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
            const float * x = row_in + static_cast<std::size_t>(gi) * g;
            std::uint8_t * dst = row_out + static_cast<std::size_t>(gi) * g_bytes;

            float mn = std::isfinite(x[0]) ? x[0] : 0.0f;
            float mx = mn;
            clean[0] = mn;
            for (std::uint32_t i = 1; i < g; ++i) {
                const float v = std::isfinite(x[i]) ? x[i] : 0.0f;
                clean[i] = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if ((mx - mn) < 1e-12f) {
                const std::uint16_t h_min = f32_to_f16_scalar(mn);
                const std::uint16_t h_sc = 0u;
                std::memcpy(dst + 0, &h_min, 2);
                std::memcpy(dst + 2, &h_sc, 2);
                std::memset(dst + 4, 0, (static_cast<std::size_t>(g) * spec.bits) / 8u);
                continue;
            }

            const float mid = 0.5f * (mn + mx);
            const float half = 0.5f * (mx - mn);
            float best_err = std::numeric_limits<float>::infinity();
            std::uint16_t best_hmin = 0;
            std::uint16_t best_hsc = 0;

            for (int si = 0; si < 4; ++si) {
                const float lo = mid - half * shrinks[si];
                const float hi = mid + half * shrinks[si];
                const std::uint16_t h_min = f32_to_f16_scalar(lo);
                const float lo_q = f16_to_f32_scalar(h_min);
                const float sc_raw = (hi - lo_q) / qmax_f;
                const std::uint16_t h_sc = f32_to_f16_scalar(sc_raw > 0.0f ? sc_raw : 0.0f);
                const float sc_q = f16_to_f32_scalar(h_sc);
                const float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;

                float err = 0.0f;
                for (std::uint32_t i = 0; i < g; ++i) {
                    const float v = clean[i];
                    float t = std::nearbyintf((v - lo_q) * inv_sc);
                    if (t < 0.0f) t = 0.0f;
                    if (t > qmax_f) t = qmax_f;
                    const int q = static_cast<int>(t);
                    cur_q[i] = static_cast<std::uint8_t>(q);
                    const float diff = (lo_q + static_cast<float>(q) * sc_q) - v;
                    err += diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_hmin = h_min;
                    best_hsc = h_sc;
                    std::memcpy(best_q, cur_q, g);
                }
            }
            std::memcpy(dst + 0, &best_hmin, 2);
            std::memcpy(dst + 2, &best_hsc, 2);
            pack_quantized_group(best_q, g, spec.bits, dst + 4);
        }
    }
}

void decode_row_f32_scalar(const std::uint8_t * src_row,
                           std::uint32_t row_elems,
                           KvB3QuantSpec spec,
                           float * dst_f32) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
        const std::uint8_t * src = src_row + static_cast<std::size_t>(gi) * g_bytes;
        std::uint16_t h_min = 0, h_sc = 0;
        std::memcpy(&h_min, src + 0, 2);
        std::memcpy(&h_sc,  src + 2, 2);
        decode_group_f32_from_params(f16_to_f32_scalar(h_min), f16_to_f32_scalar(h_sc),
                                     src + 4, g, spec.bits, dst_f32 + static_cast<std::size_t>(gi) * g);
    }
}

void decode_row_f16_scalar(const std::uint8_t * src_row,
                           std::uint32_t row_elems,
                           KvB3QuantSpec spec,
                           std::uint16_t * dst_f16) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
        const std::uint8_t * __restrict src = src_row + static_cast<std::size_t>(gi) * g_bytes;
        std::uint16_t * __restrict out = dst_f16 + static_cast<std::size_t>(gi) * g;
        std::uint16_t h_min = 0, h_sc = 0;
        std::memcpy(&h_min, src + 0, 2);
        std::memcpy(&h_sc,  src + 2, 2);
        const float lo = f16_to_f32_scalar(h_min);
        const float sc = f16_to_f32_scalar(h_sc);
        const std::uint8_t * __restrict packed = src + 4;

        if (spec.bits == 2) {
            const std::uint16_t lut4[4] = {
                h_min,
                f32_to_f16_scalar(lo + sc),
                f32_to_f16_scalar(lo + 2.0f * sc),
                f32_to_f16_scalar(lo + 3.0f * sc)
            };
            decode_2bit_lut_f16(lut4, packed, g, out);
        } else {
            const std::uint16_t lut16[8] = {
                h_min,
                f32_to_f16_scalar(lo + sc),
                f32_to_f16_scalar(lo + 2.0f * sc),
                f32_to_f16_scalar(lo + 3.0f * sc),
                f32_to_f16_scalar(lo + 4.0f * sc),
                f32_to_f16_scalar(lo + 5.0f * sc),
                f32_to_f16_scalar(lo + 6.0f * sc),
                f32_to_f16_scalar(lo + 7.0f * sc)
            };
            for (std::uint32_t i = 0, o = 0; i < g; i += 8, o += 3) {
                const std::uint32_t w =
                    static_cast<std::uint32_t>(packed[o + 0]) |
                    (static_cast<std::uint32_t>(packed[o + 1]) << 8) |
                    (static_cast<std::uint32_t>(packed[o + 2]) << 16);
                const std::uint64_t p0 =
                    static_cast<std::uint64_t>(lut16[(w >> 0) & 7u]) |
                    (static_cast<std::uint64_t>(lut16[(w >> 3) & 7u]) << 16) |
                    (static_cast<std::uint64_t>(lut16[(w >> 6) & 7u]) << 32) |
                    (static_cast<std::uint64_t>(lut16[(w >> 9) & 7u]) << 48);
                const std::uint64_t p1 =
                    static_cast<std::uint64_t>(lut16[(w >> 12) & 7u]) |
                    (static_cast<std::uint64_t>(lut16[(w >> 15) & 7u]) << 16) |
                    (static_cast<std::uint64_t>(lut16[(w >> 18) & 7u]) << 32) |
                    (static_cast<std::uint64_t>(lut16[(w >> 21) & 7u]) << 48);
                std::memcpy(out + i + 0, &p0, 8);
                std::memcpy(out + i + 4, &p1, 8);
            }
        }
    }
}

// ============================================================================
// x86_64 Runtime-Dispatched SIMD Tiers (GCC/Clang per-function target attrs)
//   Tier 1: avx_f16c  (Intel Ivy Bridge exact hit: AVX1 + SSSE3 + F16C, 0 AVX2)
//   Tier 2: avx2      (Restricted VM with AVX2, 0 F16C)
//   Tier 3: avx2_f16c (Haswell+ / Ryzen+: AVX2 + F16C)
// ============================================================================

#if PPR_B3_X86_RUNTIME_DISPATCH

#define PPR_B3_EXTRACT_Q8(w_expr) \
    (static_cast<std::uint64_t>(((w_expr) >> 0) & 7u) | \
    (static_cast<std::uint64_t>(((w_expr) >> 3) & 7u) << 8) | \
    (static_cast<std::uint64_t>(((w_expr) >> 6) & 7u) << 16) | \
    (static_cast<std::uint64_t>(((w_expr) >> 9) & 7u) << 24) | \
    (static_cast<std::uint64_t>(((w_expr) >> 12) & 7u) << 32) | \
    (static_cast<std::uint64_t>(((w_expr) >> 15) & 7u) << 40) | \
    (static_cast<std::uint64_t>(((w_expr) >> 18) & 7u) << 48) | \
    (static_cast<std::uint64_t>(((w_expr) >> 21) & 7u) << 56))

// ---- Tier 1: AVX + F16C (Ivy Bridge, zero AVX2 instructions) ----
__attribute__((target("avx,f16c")))
void encode_rows_avx_f16c(const float * src_f32,
                          std::uint32_t n_rows,
                          std::uint32_t row_elems,
                          KvB3QuantSpec spec,
                          std::uint8_t * dst_bytes) noexcept {
#define PPR_CVT_F32_F16_HW(val_in, out_u16) do { \
        float _x = (val_in); \
        if (std::isfinite(_x)) { \
            if (_x > 65504.0f) _x = 65504.0f; \
            else if (_x < -65504.0f) _x = -65504.0f; \
        } \
        (out_u16) = static_cast<std::uint16_t>(_cvtss_sh(_x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); \
    } while (0)

    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const std::size_t row_bytes = static_cast<std::size_t>(n_groups) * g_bytes;
    const int qmax = (1 << spec.bits) - 1;
    const float qmax_f = static_cast<float>(qmax);
    const float shrinks_3[4] = { 1.00f, 0.90f, 0.80f, 0.72f };
    const float shrinks_2[4] = { 1.00f, 0.84f, 0.70f, 0.58f };
    const float * shrinks = (spec.bits == 3) ? shrinks_3 : shrinks_2;

    alignas(32) float clean[64];
    alignas(32) std::uint8_t best_q[64];
    alignas(32) std::uint8_t cur_q[64];
    alignas(32) std::int32_t qi[8];

    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_qmax = _mm256_set1_ps(qmax_f);

    for (std::uint32_t r = 0; r < n_rows; ++r) {
        const float * row_in = src_f32 + static_cast<std::size_t>(r) * row_elems;
        std::uint8_t * row_out = dst_bytes + static_cast<std::size_t>(r) * row_bytes;
        for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
            const float * x = row_in + static_cast<std::size_t>(gi) * g;
            std::uint8_t * dst = row_out + static_cast<std::size_t>(gi) * g_bytes;

            float mn = std::isfinite(x[0]) ? x[0] : 0.0f;
            float mx = mn;
            clean[0] = mn;
            for (std::uint32_t i = 1; i < g; ++i) {
                const float v = std::isfinite(x[i]) ? x[i] : 0.0f;
                clean[i] = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if ((mx - mn) < 1e-12f) {
                std::uint16_t h_min = 0u;
                PPR_CVT_F32_F16_HW(mn, h_min);
                const std::uint16_t h_sc = 0u;
                std::memcpy(dst + 0, &h_min, 2);
                std::memcpy(dst + 2, &h_sc, 2);
                std::memset(dst + 4, 0, (static_cast<std::size_t>(g) * spec.bits) / 8u);
                continue;
            }

            const float mid = 0.5f * (mn + mx);
            const float half = 0.5f * (mx - mn);
            float best_err = std::numeric_limits<float>::infinity();
            std::uint16_t best_hmin = 0;
            std::uint16_t best_hsc = 0;

            for (int si = 0; si < 4; ++si) {
                const float lo = mid - half * shrinks[si];
                const float hi = mid + half * shrinks[si];
                std::uint16_t h_min = 0u;
                PPR_CVT_F32_F16_HW(lo, h_min);
                const float lo_q = _cvtsh_ss(h_min);
                const float sc_raw = (hi - lo_q) / qmax_f;
                std::uint16_t h_sc = 0u;
                PPR_CVT_F32_F16_HW(sc_raw > 0.0f ? sc_raw : 0.0f, h_sc);
                const float sc_q = _cvtsh_ss(h_sc);
                const float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;

                const __m256 v_lo  = _mm256_set1_ps(lo_q);
                const __m256 v_sc  = _mm256_set1_ps(sc_q);
                const __m256 v_inv = _mm256_set1_ps(inv_sc);
                __m256 v_err = _mm256_setzero_ps();

                for (std::uint32_t i = 0; i < g; i += 8) {
                    const __m256 vx = _mm256_load_ps(clean + i);
                    const __m256 vt = _mm256_mul_ps(_mm256_sub_ps(vx, v_lo), v_inv);
                    const __m256 vr = _mm256_round_ps(vt, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    const __m256 vc = _mm256_min_ps(v_qmax, _mm256_max_ps(v_zero, vr));
                    const __m256i vi = _mm256_cvtps_epi32(vc);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(qi), vi);
                    cur_q[i + 0] = static_cast<std::uint8_t>(qi[0]);
                    cur_q[i + 1] = static_cast<std::uint8_t>(qi[1]);
                    cur_q[i + 2] = static_cast<std::uint8_t>(qi[2]);
                    cur_q[i + 3] = static_cast<std::uint8_t>(qi[3]);
                    cur_q[i + 4] = static_cast<std::uint8_t>(qi[4]);
                    cur_q[i + 5] = static_cast<std::uint8_t>(qi[5]);
                    cur_q[i + 6] = static_cast<std::uint8_t>(qi[6]);
                    cur_q[i + 7] = static_cast<std::uint8_t>(qi[7]);
                    const __m256 vhat = _mm256_add_ps(v_lo, _mm256_mul_ps(vc, v_sc));
                    const __m256 vd = _mm256_sub_ps(vhat, vx);
                    v_err = _mm256_add_ps(v_err, _mm256_mul_ps(vd, vd));
                }
                const __m128 hi128 = _mm256_extractf128_ps(v_err, 1);
                const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(v_err), hi128);
                const __m128 shuf = _mm_movehdup_ps(sum128);
                const __m128 sums = _mm_add_ps(sum128, shuf);
                const float err = _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
                if (err < best_err) {
                    best_err = err;
                    best_hmin = h_min;
                    best_hsc = h_sc;
                    std::memcpy(best_q, cur_q, g);
                }
            }
            std::memcpy(dst + 0, &best_hmin, 2);
            std::memcpy(dst + 2, &best_hsc, 2);
            pack_quantized_group(best_q, g, spec.bits, dst + 4);
        }
    }
}

__attribute__((target("avx,f16c")))
void decode_row_f32_avx_f16c(const std::uint8_t * src_row,
                             std::uint32_t row_elems,
                             KvB3QuantSpec spec,
                             float * dst_f32) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
        const std::uint8_t * src = src_row + static_cast<std::size_t>(gi) * g_bytes;
        std::uint16_t h_min = 0, h_sc = 0;
        std::memcpy(&h_min, src + 0, 2);
        std::memcpy(&h_sc,  src + 2, 2);
        decode_group_f32_from_params(_cvtsh_ss(h_min), _cvtsh_ss(h_sc),
                                     src + 4, g, spec.bits, dst_f32 + static_cast<std::size_t>(gi) * g);
    }
}

__attribute__((target("avx,f16c")))
void decode_row_f16_avx_f16c(const std::uint8_t * src_row,
                             std::uint32_t row_elems,
                             KvB3QuantSpec spec,
                             std::uint16_t * dst_f16) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const __m128i v_one = _mm_set1_epi8(1);
    const __m256 v_idx = _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    const __m256 v_f16_max = _mm256_set1_ps(65504.0f);
    const __m256 v_f16_min = _mm256_set1_ps(-65504.0f);

    for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
        const std::uint8_t * __restrict src = src_row + static_cast<std::size_t>(gi) * g_bytes;
        std::uint16_t * __restrict out = dst_f16 + static_cast<std::size_t>(gi) * g;
        std::uint16_t h_min = 0, h_sc = 0;
        std::memcpy(&h_min, src + 0, 2);
        std::memcpy(&h_sc,  src + 2, 2);
        const float lo = _cvtsh_ss(h_min);
        const float sc = _cvtsh_ss(h_sc);
        const std::uint8_t * __restrict packed = src + 4;

        // Build all 8 F16 LUT entries in ONE hardware F16C instruction (clamped to binary16 finite range).
        const __m256 v_raw = _mm256_add_ps(_mm256_set1_ps(lo), _mm256_mul_ps(v_idx, _mm256_set1_ps(sc)));
        const __m256 v_clamped = _mm256_min_ps(v_f16_max, _mm256_max_ps(v_f16_min, v_raw));
        __m128i v_lut = _mm256_cvtps_ph(v_clamped, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        // Preserve exact h_min bit pattern at lane 0 (handles -0.0 / non-finite consistently).
        v_lut = _mm_insert_epi16(v_lut, static_cast<int>(h_min), 0);

        if (spec.bits == 2) {
            alignas(16) std::uint16_t lut8[8];
            _mm_store_si128(reinterpret_cast<__m128i *>(lut8), v_lut);
            decode_2bit_lut_f16(lut8, packed, g, out);
        } else {
            for (std::uint32_t i = 0, o = 0; i < g; i += 8, o += 3) {
                const std::uint32_t w =
                    static_cast<std::uint32_t>(packed[o + 0]) |
                    (static_cast<std::uint32_t>(packed[o + 1]) << 8) |
                    (static_cast<std::uint32_t>(packed[o + 2]) << 16);
                const std::uint64_t q8 = PPR_B3_EXTRACT_Q8(w);
                const __m128i vq = _mm_cvtsi64_si128(static_cast<long long>(q8));
                const __m128i vq2 = _mm_add_epi8(vq, vq);
                const __m128i vidx = _mm_unpacklo_epi8(vq2, _mm_add_epi8(vq2, v_one));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm_shuffle_epi8(v_lut, vidx));
            }
        }
    }
}

// ---- Tier 2: AVX2 WITHOUT F16C (restricted VM safety: 256-bit SIMD + scalar F16 conversion) ----
__attribute__((target("avx2")))
void encode_rows_avx2(const float * src_f32,
                      std::uint32_t n_rows,
                      std::uint32_t row_elems,
                      KvB3QuantSpec spec,
                      std::uint8_t * dst_bytes) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const std::size_t row_bytes = static_cast<std::size_t>(n_groups) * g_bytes;
    const int qmax = (1 << spec.bits) - 1;
    const float qmax_f = static_cast<float>(qmax);
    const float shrinks_3[4] = { 1.00f, 0.90f, 0.80f, 0.72f };
    const float shrinks_2[4] = { 1.00f, 0.84f, 0.70f, 0.58f };
    const float * shrinks = (spec.bits == 3) ? shrinks_3 : shrinks_2;

    alignas(32) float clean[64];
    alignas(32) std::uint8_t best_q[64];
    alignas(32) std::uint8_t cur_q[64];
    alignas(32) std::int32_t qi[8];

    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_qmax = _mm256_set1_ps(qmax_f);

    for (std::uint32_t r = 0; r < n_rows; ++r) {
        const float * row_in = src_f32 + static_cast<std::size_t>(r) * row_elems;
        std::uint8_t * row_out = dst_bytes + static_cast<std::size_t>(r) * row_bytes;
        for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
            const float * x = row_in + static_cast<std::size_t>(gi) * g;
            std::uint8_t * dst = row_out + static_cast<std::size_t>(gi) * g_bytes;

            float mn = std::isfinite(x[0]) ? x[0] : 0.0f;
            float mx = mn;
            clean[0] = mn;
            for (std::uint32_t i = 1; i < g; ++i) {
                const float v = std::isfinite(x[i]) ? x[i] : 0.0f;
                clean[i] = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if ((mx - mn) < 1e-12f) {
                const std::uint16_t h_min = f32_to_f16_scalar(mn);
                const std::uint16_t h_sc = 0u;
                std::memcpy(dst + 0, &h_min, 2);
                std::memcpy(dst + 2, &h_sc, 2);
                std::memset(dst + 4, 0, (static_cast<std::size_t>(g) * spec.bits) / 8u);
                continue;
            }

            const float mid = 0.5f * (mn + mx);
            const float half = 0.5f * (mx - mn);
            float best_err = std::numeric_limits<float>::infinity();
            std::uint16_t best_hmin = 0;
            std::uint16_t best_hsc = 0;

            for (int si = 0; si < 4; ++si) {
                const float lo = mid - half * shrinks[si];
                const float hi = mid + half * shrinks[si];
                const std::uint16_t h_min = f32_to_f16_scalar(lo);
                const float lo_q = f16_to_f32_scalar(h_min);
                const float sc_raw = (hi - lo_q) / qmax_f;
                const std::uint16_t h_sc = f32_to_f16_scalar(sc_raw > 0.0f ? sc_raw : 0.0f);
                const float sc_q = f16_to_f32_scalar(h_sc);
                const float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;

                const __m256 v_lo  = _mm256_set1_ps(lo_q);
                const __m256 v_sc  = _mm256_set1_ps(sc_q);
                const __m256 v_inv = _mm256_set1_ps(inv_sc);
                __m256 v_err = _mm256_setzero_ps();

                for (std::uint32_t i = 0; i < g; i += 8) {
                    const __m256 vx = _mm256_load_ps(clean + i);
                    const __m256 vt = _mm256_mul_ps(_mm256_sub_ps(vx, v_lo), v_inv);
                    const __m256 vr = _mm256_round_ps(vt, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    const __m256 vc = _mm256_min_ps(v_qmax, _mm256_max_ps(v_zero, vr));
                    const __m256i vi = _mm256_cvtps_epi32(vc);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(qi), vi);
                    cur_q[i + 0] = static_cast<std::uint8_t>(qi[0]);
                    cur_q[i + 1] = static_cast<std::uint8_t>(qi[1]);
                    cur_q[i + 2] = static_cast<std::uint8_t>(qi[2]);
                    cur_q[i + 3] = static_cast<std::uint8_t>(qi[3]);
                    cur_q[i + 4] = static_cast<std::uint8_t>(qi[4]);
                    cur_q[i + 5] = static_cast<std::uint8_t>(qi[5]);
                    cur_q[i + 6] = static_cast<std::uint8_t>(qi[6]);
                    cur_q[i + 7] = static_cast<std::uint8_t>(qi[7]);
                    const __m256 vhat = _mm256_add_ps(v_lo, _mm256_mul_ps(vc, v_sc));
                    const __m256 vd = _mm256_sub_ps(vhat, vx);
                    v_err = _mm256_add_ps(v_err, _mm256_mul_ps(vd, vd));
                }
                const __m128 hi128 = _mm256_extractf128_ps(v_err, 1);
                const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(v_err), hi128);
                const __m128 shuf = _mm_movehdup_ps(sum128);
                const __m128 sums = _mm_add_ps(sum128, shuf);
                const float err = _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
                if (err < best_err) {
                    best_err = err;
                    best_hmin = h_min;
                    best_hsc = h_sc;
                    std::memcpy(best_q, cur_q, g);
                }
            }
            std::memcpy(dst + 0, &best_hmin, 2);
            std::memcpy(dst + 2, &best_hsc, 2);
            pack_quantized_group(best_q, g, spec.bits, dst + 4);
        }
    }
}

__attribute__((target("avx2")))
void decode_row_f16_avx2(const std::uint8_t * src_row,
                         std::uint32_t row_elems,
                         KvB3QuantSpec spec,
                         std::uint16_t * dst_f16) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const __m256i v_one256 = _mm256_set1_epi8(1);

    for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
        const std::uint8_t * __restrict src = src_row + static_cast<std::size_t>(gi) * g_bytes;
        std::uint16_t * __restrict out = dst_f16 + static_cast<std::size_t>(gi) * g;
        std::uint16_t h_min = 0, h_sc = 0;
        std::memcpy(&h_min, src + 0, 2);
        std::memcpy(&h_sc,  src + 2, 2);
        const float lo = f16_to_f32_scalar(h_min);
        const float sc = f16_to_f32_scalar(h_sc);
        const std::uint8_t * __restrict packed = src + 4;

        if (spec.bits == 2) {
            const std::uint16_t lut4[4] = {
                h_min,
                f32_to_f16_scalar(lo + sc),
                f32_to_f16_scalar(lo + 2.0f * sc),
                f32_to_f16_scalar(lo + 3.0f * sc)
            };
            decode_2bit_lut_f16(lut4, packed, g, out);
        } else {
            alignas(16) const std::uint16_t lut16[8] = {
                h_min,
                f32_to_f16_scalar(lo + sc),
                f32_to_f16_scalar(lo + 2.0f * sc),
                f32_to_f16_scalar(lo + 3.0f * sc),
                f32_to_f16_scalar(lo + 4.0f * sc),
                f32_to_f16_scalar(lo + 5.0f * sc),
                f32_to_f16_scalar(lo + 6.0f * sc),
                f32_to_f16_scalar(lo + 7.0f * sc)
            };
            const __m128i v_lut128 = _mm_load_si128(reinterpret_cast<const __m128i *>(lut16));
            const __m256i v_lut256 = _mm256_broadcastsi128_si256(v_lut128);
            for (std::uint32_t i = 0, o = 0; i < g; i += 16, o += 6) {
                const std::uint32_t w0 =
                    static_cast<std::uint32_t>(packed[o + 0]) |
                    (static_cast<std::uint32_t>(packed[o + 1]) << 8) |
                    (static_cast<std::uint32_t>(packed[o + 2]) << 16);
                const std::uint32_t w1 =
                    static_cast<std::uint32_t>(packed[o + 3]) |
                    (static_cast<std::uint32_t>(packed[o + 4]) << 8) |
                    (static_cast<std::uint32_t>(packed[o + 5]) << 16);
                const std::uint64_t q8_0 = PPR_B3_EXTRACT_Q8(w0);
                const std::uint64_t q8_1 = PPR_B3_EXTRACT_Q8(w1);
                const __m256i vq = _mm256_set_epi64x(0, static_cast<long long>(q8_1), 0, static_cast<long long>(q8_0));
                const __m256i vq2 = _mm256_add_epi8(vq, vq);
                const __m256i vidx = _mm256_unpacklo_epi8(vq2, _mm256_add_epi8(vq2, v_one256));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), _mm256_shuffle_epi8(v_lut256, vidx));
            }
        }
    }
}

// ---- Tier 3: AVX2 + F16C (Haswell+ / Ryzen+: 256-bit SIMD + single-instruction F16C LUT) ----
__attribute__((target("avx2,f16c")))
void encode_rows_avx2_f16c(const float * src_f32,
                           std::uint32_t n_rows,
                           std::uint32_t row_elems,
                           KvB3QuantSpec spec,
                           std::uint8_t * dst_bytes) noexcept {

    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const std::size_t row_bytes = static_cast<std::size_t>(n_groups) * g_bytes;
    const int qmax = (1 << spec.bits) - 1;
    const float qmax_f = static_cast<float>(qmax);
    const float shrinks_3[4] = { 1.00f, 0.90f, 0.80f, 0.72f };
    const float shrinks_2[4] = { 1.00f, 0.84f, 0.70f, 0.58f };
    const float * shrinks = (spec.bits == 3) ? shrinks_3 : shrinks_2;

    alignas(32) float clean[64];
    alignas(32) std::uint8_t best_q[64];
    alignas(32) std::uint8_t cur_q[64];
    alignas(32) std::int32_t qi[8];

    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_qmax = _mm256_set1_ps(qmax_f);

    for (std::uint32_t r = 0; r < n_rows; ++r) {
        const float * row_in = src_f32 + static_cast<std::size_t>(r) * row_elems;
        std::uint8_t * row_out = dst_bytes + static_cast<std::size_t>(r) * row_bytes;
        for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
            const float * x = row_in + static_cast<std::size_t>(gi) * g;
            std::uint8_t * dst = row_out + static_cast<std::size_t>(gi) * g_bytes;

            float mn = std::isfinite(x[0]) ? x[0] : 0.0f;
            float mx = mn;
            clean[0] = mn;
            for (std::uint32_t i = 1; i < g; ++i) {
                const float v = std::isfinite(x[i]) ? x[i] : 0.0f;
                clean[i] = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if ((mx - mn) < 1e-12f) {
                std::uint16_t h_min = 0u;
                PPR_CVT_F32_F16_HW(mn, h_min);
                const std::uint16_t h_sc = 0u;
                std::memcpy(dst + 0, &h_min, 2);
                std::memcpy(dst + 2, &h_sc, 2);
                std::memset(dst + 4, 0, (static_cast<std::size_t>(g) * spec.bits) / 8u);
                continue;
            }

            const float mid = 0.5f * (mn + mx);
            const float half = 0.5f * (mx - mn);
            float best_err = std::numeric_limits<float>::infinity();
            std::uint16_t best_hmin = 0;
            std::uint16_t best_hsc = 0;

            for (int si = 0; si < 4; ++si) {
                const float lo = mid - half * shrinks[si];
                const float hi = mid + half * shrinks[si];
                std::uint16_t h_min = 0u;
                PPR_CVT_F32_F16_HW(lo, h_min);
                const float lo_q = _cvtsh_ss(h_min);
                const float sc_raw = (hi - lo_q) / qmax_f;
                std::uint16_t h_sc = 0u;
                PPR_CVT_F32_F16_HW(sc_raw > 0.0f ? sc_raw : 0.0f, h_sc);
                const float sc_q = _cvtsh_ss(h_sc);
                const float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;

                const __m256 v_lo  = _mm256_set1_ps(lo_q);
                const __m256 v_sc  = _mm256_set1_ps(sc_q);
                const __m256 v_inv = _mm256_set1_ps(inv_sc);
                __m256 v_err = _mm256_setzero_ps();

                for (std::uint32_t i = 0; i < g; i += 8) {
                    const __m256 vx = _mm256_load_ps(clean + i);
                    const __m256 vt = _mm256_mul_ps(_mm256_sub_ps(vx, v_lo), v_inv);
                    const __m256 vr = _mm256_round_ps(vt, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    const __m256 vc = _mm256_min_ps(v_qmax, _mm256_max_ps(v_zero, vr));
                    const __m256i vi = _mm256_cvtps_epi32(vc);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(qi), vi);
                    cur_q[i + 0] = static_cast<std::uint8_t>(qi[0]);
                    cur_q[i + 1] = static_cast<std::uint8_t>(qi[1]);
                    cur_q[i + 2] = static_cast<std::uint8_t>(qi[2]);
                    cur_q[i + 3] = static_cast<std::uint8_t>(qi[3]);
                    cur_q[i + 4] = static_cast<std::uint8_t>(qi[4]);
                    cur_q[i + 5] = static_cast<std::uint8_t>(qi[5]);
                    cur_q[i + 6] = static_cast<std::uint8_t>(qi[6]);
                    cur_q[i + 7] = static_cast<std::uint8_t>(qi[7]);
                    const __m256 vhat = _mm256_add_ps(v_lo, _mm256_mul_ps(vc, v_sc));
                    const __m256 vd = _mm256_sub_ps(vhat, vx);
                    v_err = _mm256_add_ps(v_err, _mm256_mul_ps(vd, vd));
                }
                const __m128 hi128 = _mm256_extractf128_ps(v_err, 1);
                const __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(v_err), hi128);
                const __m128 shuf = _mm_movehdup_ps(sum128);
                const __m128 sums = _mm_add_ps(sum128, shuf);
                const float err = _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
                if (err < best_err) {
                    best_err = err;
                    best_hmin = h_min;
                    best_hsc = h_sc;
                    std::memcpy(best_q, cur_q, g);
                }
            }
            std::memcpy(dst + 0, &best_hmin, 2);
            std::memcpy(dst + 2, &best_hsc, 2);
            pack_quantized_group(best_q, g, spec.bits, dst + 4);
        }
    }
}

__attribute__((target("avx2,f16c")))
void decode_row_f16_avx2_f16c(const std::uint8_t * src_row,
                              std::uint32_t row_elems,
                              KvB3QuantSpec spec,
                              std::uint16_t * dst_f16) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const __m256i v_one256 = _mm256_set1_epi8(1);
    const __m256 v_idx = _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);
    const __m256 v_f16_max = _mm256_set1_ps(65504.0f);
    const __m256 v_f16_min = _mm256_set1_ps(-65504.0f);

    for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
        const std::uint8_t * __restrict src = src_row + static_cast<std::size_t>(gi) * g_bytes;
        std::uint16_t * __restrict out = dst_f16 + static_cast<std::size_t>(gi) * g;
        std::uint16_t h_min = 0, h_sc = 0;
        std::memcpy(&h_min, src + 0, 2);
        std::memcpy(&h_sc,  src + 2, 2);
        const float lo = _cvtsh_ss(h_min);
        const float sc = _cvtsh_ss(h_sc);
        const std::uint8_t * __restrict packed = src + 4;

        const __m256 v_raw = _mm256_add_ps(_mm256_set1_ps(lo), _mm256_mul_ps(v_idx, _mm256_set1_ps(sc)));
        const __m256 v_clamped = _mm256_min_ps(v_f16_max, _mm256_max_ps(v_f16_min, v_raw));
        __m128i v_lut128 = _mm256_cvtps_ph(v_clamped, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v_lut128 = _mm_insert_epi16(v_lut128, static_cast<int>(h_min), 0);

        if (spec.bits == 2) {
            alignas(16) std::uint16_t lut8[8];
            _mm_store_si128(reinterpret_cast<__m128i *>(lut8), v_lut128);
            decode_2bit_lut_f16(lut8, packed, g, out);
        } else {
            const __m256i v_lut256 = _mm256_broadcastsi128_si256(v_lut128);
            for (std::uint32_t i = 0, o = 0; i < g; i += 16, o += 6) {
                const std::uint32_t w0 =
                    static_cast<std::uint32_t>(packed[o + 0]) |
                    (static_cast<std::uint32_t>(packed[o + 1]) << 8) |
                    (static_cast<std::uint32_t>(packed[o + 2]) << 16);
                const std::uint32_t w1 =
                    static_cast<std::uint32_t>(packed[o + 3]) |
                    (static_cast<std::uint32_t>(packed[o + 4]) << 8) |
                    (static_cast<std::uint32_t>(packed[o + 5]) << 16);
                const std::uint64_t q8_0 = PPR_B3_EXTRACT_Q8(w0);
                const std::uint64_t q8_1 = PPR_B3_EXTRACT_Q8(w1);
                const __m256i vq = _mm256_set_epi64x(0, static_cast<long long>(q8_1), 0, static_cast<long long>(q8_0));
                const __m256i vq2 = _mm256_add_epi8(vq, vq);
                const __m256i vidx = _mm256_unpacklo_epi8(vq2, _mm256_add_epi8(vq2, v_one256));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), _mm256_shuffle_epi8(v_lut256, vidx));
            }
        }
    }
}

#undef PPR_CVT_F32_F16_HW
#undef PPR_B3_EXTRACT_Q8
#endif // PPR_B3_X86_RUNTIME_DISPATCH

// ============================================================================
// ARM64 (AArch64) Mandatory ARMv8.0-A NEON Kernels
// Uses ONLY mandatory AdvSIMD + vcvt_f16_f32/vcvt_f32_f16 + vqtbl1q_u8.
// Zero dependency on optional ARMv8.2 FEAT_FP16 / asimdhp!
// ============================================================================

#if PPR_B3_ARM64_NEON

inline std::uint16_t neon_f32_to_f16(float x) noexcept {
    if (std::isfinite(x)) {
        if (x > 65504.0f) x = 65504.0f;
        else if (x < -65504.0f) x = -65504.0f;
    }
    const float32x4_t vf = vdupq_n_f32(x);
    const uint16x4_t vh = vreinterpret_u16_f16(vcvt_f16_f32(vf));
    return vget_lane_u16(vh, 0);
}

inline float neon_f16_to_f32(std::uint16_t h) noexcept {
    const uint16x4_t vh = vdup_n_u16(h);
    const float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vh));
    return vgetq_lane_f32(vf, 0);
}

void encode_rows_neon(const float * src_f32,
                      std::uint32_t n_rows,
                      std::uint32_t row_elems,
                      KvB3QuantSpec spec,
                      std::uint8_t * dst_bytes) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const std::size_t row_bytes = static_cast<std::size_t>(n_groups) * g_bytes;
    const int qmax = (1 << spec.bits) - 1;
    const float qmax_f = static_cast<float>(qmax);
    const float shrinks_3[4] = { 1.00f, 0.90f, 0.80f, 0.72f };
    const float shrinks_2[4] = { 1.00f, 0.84f, 0.70f, 0.58f };
    const float * shrinks = (spec.bits == 3) ? shrinks_3 : shrinks_2;

    alignas(16) float clean[64];
    alignas(16) std::uint8_t best_q[64];
    alignas(16) std::uint8_t cur_q[64];
    alignas(16) std::int32_t qi[4];

    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_qmax = vdupq_n_f32(qmax_f);

    for (std::uint32_t r = 0; r < n_rows; ++r) {
        const float * row_in = src_f32 + static_cast<std::size_t>(r) * row_elems;
        std::uint8_t * row_out = dst_bytes + static_cast<std::size_t>(r) * row_bytes;
        for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
            const float * x = row_in + static_cast<std::size_t>(gi) * g;
            std::uint8_t * dst = row_out + static_cast<std::size_t>(gi) * g_bytes;

            float mn = std::isfinite(x[0]) ? x[0] : 0.0f;
            float mx = mn;
            clean[0] = mn;
            for (std::uint32_t i = 1; i < g; ++i) {
                const float v = std::isfinite(x[i]) ? x[i] : 0.0f;
                clean[i] = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if ((mx - mn) < 1e-12f) {
                const std::uint16_t h_min = neon_f32_to_f16(mn);
                const std::uint16_t h_sc = 0u;
                std::memcpy(dst + 0, &h_min, 2);
                std::memcpy(dst + 2, &h_sc, 2);
                std::memset(dst + 4, 0, (static_cast<std::size_t>(g) * spec.bits) / 8u);
                continue;
            }

            const float mid = 0.5f * (mn + mx);
            const float half = 0.5f * (mx - mn);
            float best_err = std::numeric_limits<float>::infinity();
            std::uint16_t best_hmin = 0;
            std::uint16_t best_hsc = 0;

            for (int si = 0; si < 4; ++si) {
                const float lo = mid - half * shrinks[si];
                const float hi = mid + half * shrinks[si];
                const std::uint16_t h_min = neon_f32_to_f16(lo);
                const float lo_q = neon_f16_to_f32(h_min);
                const float sc_raw = (hi - lo_q) / qmax_f;
                const std::uint16_t h_sc = neon_f32_to_f16(sc_raw > 0.0f ? sc_raw : 0.0f);
                const float sc_q = neon_f16_to_f32(h_sc);
                const float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;

                const float32x4_t v_lo  = vdupq_n_f32(lo_q);
                const float32x4_t v_sc  = vdupq_n_f32(sc_q);
                const float32x4_t v_inv = vdupq_n_f32(inv_sc);
                float32x4_t v_err = vdupq_n_f32(0.0f);

                for (std::uint32_t i = 0; i < g; i += 4) {
                    const float32x4_t vx = vld1q_f32(clean + i);
                    const float32x4_t vt = vmulq_f32(vsubq_f32(vx, v_lo), v_inv);
                    const float32x4_t vr = vrndnq_f32(vt);
                    const float32x4_t vc = vminq_f32(v_qmax, vmaxq_f32(v_zero, vr));
                    vst1q_s32(qi, vcvtq_s32_f32(vc));
                    cur_q[i + 0] = static_cast<std::uint8_t>(qi[0]);
                    cur_q[i + 1] = static_cast<std::uint8_t>(qi[1]);
                    cur_q[i + 2] = static_cast<std::uint8_t>(qi[2]);
                    cur_q[i + 3] = static_cast<std::uint8_t>(qi[3]);
                    const float32x4_t vhat = vmlaq_f32(v_lo, vc, v_sc);
                    const float32x4_t vd = vsubq_f32(vhat, vx);
                    v_err = vmlaq_f32(v_err, vd, vd);
                }
                const float err = vaddvq_f32(v_err);
                if (err < best_err) {
                    best_err = err;
                    best_hmin = h_min;
                    best_hsc = h_sc;
                    std::memcpy(best_q, cur_q, g);
                }
            }
            std::memcpy(dst + 0, &best_hmin, 2);
            std::memcpy(dst + 2, &best_hsc, 2);
            pack_quantized_group(best_q, g, spec.bits, dst + 4);
        }
    }
}

void decode_row_f32_neon(const std::uint8_t * src_row,
                         std::uint32_t row_elems,
                         KvB3QuantSpec spec,
                         float * dst_f32) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
        const std::uint8_t * src = src_row + static_cast<std::size_t>(gi) * g_bytes;
        std::uint16_t h_min = 0, h_sc = 0;
        std::memcpy(&h_min, src + 0, 2);
        std::memcpy(&h_sc,  src + 2, 2);
        decode_group_f32_from_params(neon_f16_to_f32(h_min), neon_f16_to_f32(h_sc),
                                     src + 4, g, spec.bits, dst_f32 + static_cast<std::size_t>(gi) * g);
    }
}

void decode_row_f16_neon(const std::uint8_t * src_row,
                         std::uint32_t row_elems,
                         KvB3QuantSpec spec,
                         std::uint16_t * dst_f16) noexcept {
    const std::uint32_t g = spec.group_size;
    const std::uint32_t n_groups = row_elems / g;
    const std::size_t g_bytes = group_encoded_bytes(spec);
    const float32x4_t v_idx0 = { 0.0f, 1.0f, 2.0f, 3.0f };
    const float32x4_t v_idx1 = { 4.0f, 5.0f, 6.0f, 7.0f };
    const float32x4_t v_f16_max = vdupq_n_f32(65504.0f);
    const float32x4_t v_f16_min = vdupq_n_f32(-65504.0f);
    const uint8x8_t v_one = vdup_n_u8(1);

    for (std::uint32_t gi = 0; gi < n_groups; ++gi) {
        const std::uint8_t * __restrict src = src_row + static_cast<std::size_t>(gi) * g_bytes;
        std::uint16_t * __restrict out = dst_f16 + static_cast<std::size_t>(gi) * g;
        std::uint16_t h_min = 0, h_sc = 0;
        std::memcpy(&h_min, src + 0, 2);
        std::memcpy(&h_sc,  src + 2, 2);
        const float lo = neon_f16_to_f32(h_min);
        const float sc = neon_f16_to_f32(h_sc);
        const std::uint8_t * __restrict packed = src + 4;

        const float32x4_t v_lo = vdupq_n_f32(lo);
        const float32x4_t v_sc = vdupq_n_f32(sc);
        const float32x4_t r0 = vminq_f32(v_f16_max, vmaxq_f32(v_f16_min, vmlaq_f32(v_lo, v_idx0, v_sc)));
        uint16x4_t h0 = vreinterpret_u16_f16(vcvt_f16_f32(r0));
        h0 = vset_lane_u16(h_min, h0, 0);

        if (spec.bits == 2) {
            alignas(8) std::uint16_t lut4[4];
            vst1_u16(lut4, h0);
            decode_2bit_lut_f16(lut4, packed, g, out);
        } else {
            const float32x4_t r1 = vminq_f32(v_f16_max, vmaxq_f32(v_f16_min, vmlaq_f32(v_lo, v_idx1, v_sc)));
            const uint16x4_t h1 = vreinterpret_u16_f16(vcvt_f16_f32(r1));
            const uint8x16_t v_lut = vreinterpretq_u8_u16(vcombine_u16(h0, h1));

            for (std::uint32_t i = 0, o = 0; i < g; i += 8, o += 3) {
                const std::uint32_t w =
                    static_cast<std::uint32_t>(packed[o + 0]) |
                    (static_cast<std::uint32_t>(packed[o + 1]) << 8) |
                    (static_cast<std::uint32_t>(packed[o + 2]) << 16);
                const std::uint64_t q8 =
                    static_cast<std::uint64_t>((w >> 0) & 7u) |
                    (static_cast<std::uint64_t>((w >> 3) & 7u) << 8) |
                    (static_cast<std::uint64_t>((w >> 6) & 7u) << 16) |
                    (static_cast<std::uint64_t>((w >> 9) & 7u) << 24) |
                    (static_cast<std::uint64_t>((w >> 12) & 7u) << 32) |
                    (static_cast<std::uint64_t>((w >> 15) & 7u) << 40) |
                    (static_cast<std::uint64_t>((w >> 18) & 7u) << 48) |
                    (static_cast<std::uint64_t>((w >> 21) & 7u) << 56);
                const uint8x8_t vq = vreinterpret_u8_u64(vdup_n_u64(q8));
                const uint8x8_t vq2 = vadd_u8(vq, vq);
                const uint8x8x2_t vz = vzip_u8(vq2, vadd_u8(vq2, v_one));
                const uint8x16_t vidx = vcombine_u8(vz.val[0], vz.val[1]);
                vst1q_u8(reinterpret_cast<std::uint8_t *>(out + i), vqtbl1q_u8(v_lut, vidx));
            }
        }
    }
}

#endif // PPR_B3_ARM64_NEON

// ============================================================================
// Runtime Dispatch Table (initialized ONCE via std::call_once)
// ============================================================================

struct CodecDispatch {
    KvB3SimdTier tier = KvB3SimdTier::scalar;
    void (*encode_rows)(const float *, std::uint32_t, std::uint32_t, KvB3QuantSpec, std::uint8_t *) noexcept = encode_rows_scalar;
    void (*decode_row_f32)(const std::uint8_t *, std::uint32_t, KvB3QuantSpec, float *) noexcept = decode_row_f32_scalar;
    void (*decode_row_f16)(const std::uint8_t *, std::uint32_t, KvB3QuantSpec, std::uint16_t *) noexcept = decode_row_f16_scalar;
};

struct CpuCaps {
    bool has_avx      = false;
    bool has_avx2     = false;
    bool has_f16c     = false;
    bool has_neon     = false;
    CodecDispatch active;
};

const CpuCaps & get_cpu_caps() noexcept {
    static std::once_flag once;
    static CpuCaps caps;
    std::call_once(once, []() {
#if PPR_B3_X86_RUNTIME_DISPATCH
        // Safe OS-aware detection via libgcc/compiler-rt (checks OSXSAVE + XCR0; never raw cpuid).
        __builtin_cpu_init();
        caps.has_avx  = (__builtin_cpu_supports("avx")  != 0);
        caps.has_avx2 = (__builtin_cpu_supports("avx2") != 0);
        caps.has_f16c = (__builtin_cpu_supports("f16c") != 0);

        if (caps.has_avx2 && caps.has_f16c) {
            caps.active.tier = KvB3SimdTier::avx2_f16c;
            caps.active.encode_rows = encode_rows_avx2_f16c;
            caps.active.decode_row_f32 = decode_row_f32_avx_f16c;
            caps.active.decode_row_f16 = decode_row_f16_avx2_f16c;
        } else if (caps.has_avx2) {
            caps.active.tier = KvB3SimdTier::avx2;
            caps.active.encode_rows = encode_rows_avx2;
            caps.active.decode_row_f32 = decode_row_f32_scalar;
            caps.active.decode_row_f16 = decode_row_f16_avx2;
        } else if (caps.has_avx && caps.has_f16c) {
            caps.active.tier = KvB3SimdTier::avx_f16c;
            caps.active.encode_rows = encode_rows_avx_f16c;
            caps.active.decode_row_f32 = decode_row_f32_avx_f16c;
            caps.active.decode_row_f16 = decode_row_f16_avx_f16c;
        } else {
            caps.active.tier = KvB3SimdTier::scalar;
            caps.active.encode_rows = encode_rows_scalar;
            caps.active.decode_row_f32 = decode_row_f32_scalar;
            caps.active.decode_row_f16 = decode_row_f16_scalar;
        }
#elif PPR_B3_ARM64_NEON
        caps.has_neon = true;
        caps.active.tier = KvB3SimdTier::neon;
        caps.active.encode_rows = encode_rows_neon;
        caps.active.decode_row_f32 = decode_row_f32_neon;
        caps.active.decode_row_f16 = decode_row_f16_neon;
#else
        caps.active.tier = KvB3SimdTier::scalar;
        caps.active.encode_rows = encode_rows_scalar;
        caps.active.decode_row_f32 = decode_row_f32_scalar;
        caps.active.decode_row_f16 = decode_row_f16_scalar;
#endif
    });
    return caps;
}

CodecDispatch dispatch_for_tier(KvB3SimdTier tier) noexcept {
    CodecDispatch d;
    if (!kv_b3_simd_tier_supported(tier)) {
        return d; // fail-safe scalar
    }
    switch (tier) {
        case KvB3SimdTier::scalar:
            return d;
#if PPR_B3_X86_RUNTIME_DISPATCH
        case KvB3SimdTier::avx_f16c:
            d.tier = tier;
            d.encode_rows = encode_rows_avx_f16c;
            d.decode_row_f32 = decode_row_f32_avx_f16c;
            d.decode_row_f16 = decode_row_f16_avx_f16c;
            return d;
        case KvB3SimdTier::avx2:
            d.tier = tier;
            d.encode_rows = encode_rows_avx2;
            d.decode_row_f32 = decode_row_f32_scalar;
            d.decode_row_f16 = decode_row_f16_avx2;
            return d;
        case KvB3SimdTier::avx2_f16c:
            d.tier = tier;
            d.encode_rows = encode_rows_avx2_f16c;
            d.decode_row_f32 = decode_row_f32_avx_f16c;
            d.decode_row_f16 = decode_row_f16_avx2_f16c;
            return d;
#endif
#if PPR_B3_ARM64_NEON
        case KvB3SimdTier::neon:
            d.tier = tier;
            d.encode_rows = encode_rows_neon;
            d.decode_row_f32 = decode_row_f32_neon;
            d.decode_row_f16 = decode_row_f16_neon;
            return d;
#endif
        default:
            return d;
    }
}

bool serialize_raw_blob_impl(const KvB3ColdPageStore::LayerStore & ls,
                             std::uint8_t k_bits,
                             std::uint8_t v_bits,
                             std::uint32_t page_tokens,
                             const std::uint8_t * k_ptr,
                             std::size_t k_len,
                             const std::uint8_t * v_ptr,
                             std::size_t v_len,
                             std::vector<std::uint8_t> & blob_out) {
    B3BlobHeader hdr;
    hdr.k_bits = k_bits;
    hdr.v_bits = v_bits;
    hdr.page_tokens = page_tokens;
    hdr.n_embd_k = ls.n_embd_k_gqa;
    hdr.n_embd_v = ls.n_embd_v_gqa;
    hdr.k_bytes = static_cast<std::uint32_t>(k_len);
    hdr.v_bytes = static_cast<std::uint32_t>(v_len);

    blob_out.resize(sizeof(hdr) + hdr.k_bytes + hdr.v_bytes);
    std::memcpy(blob_out.data(), &hdr, sizeof(hdr));
    if (hdr.k_bytes > 0 && k_ptr != nullptr) {
        std::memcpy(blob_out.data() + sizeof(hdr), k_ptr, hdr.k_bytes);
    }
    if (hdr.v_bytes > 0 && v_ptr != nullptr) {
        std::memcpy(blob_out.data() + sizeof(hdr) + hdr.k_bytes, v_ptr, hdr.v_bytes);
    }
    return true;
}

bool serialize_slot_blob_impl(const KvB3ColdPageStore::LayerStore & ls,
                              std::uint8_t k_bits,
                              std::uint8_t v_bits,
                              std::uint32_t page_tokens,
                              std::uint32_t cold_slot,
                              std::vector<std::uint8_t> & blob_out) {
    return serialize_raw_blob_impl(
        ls, k_bits, v_bits, page_tokens,
        ls.k_pages[cold_slot].data(), ls.k_pages[cold_slot].size(),
        ls.v_pages[cold_slot].data(), ls.v_pages[cold_slot].size(),
        blob_out);
}

bool parse_slot_blob_view_impl(const KvB3ColdPageStore::LayerStore & ls,
                               std::uint8_t expected_k_bits,
                               std::uint8_t expected_v_bits,
                               std::uint32_t expected_page_tokens,
                               const std::uint8_t * blob,
                               std::size_t blob_size,
                               const std::uint8_t *& out_k_ptr,
                               std::size_t & out_k_bytes,
                               const std::uint8_t *& out_v_ptr,
                               std::size_t & out_v_bytes) {
    out_k_ptr = nullptr;
    out_k_bytes = 0;
    out_v_ptr = nullptr;
    out_v_bytes = 0;
    if (!blob || blob_size < sizeof(B3BlobHeader)) {
        return false;
    }
    B3BlobHeader hdr;
    std::memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != kB3BlobMagic || hdr.version != kB3BlobVersion ||
        hdr.k_bits != expected_k_bits || hdr.v_bits != expected_v_bits ||
        hdr.page_tokens != expected_page_tokens) {
        return false;
    }
    if (sizeof(hdr) + hdr.k_bytes + hdr.v_bytes != blob_size) {
        return false;
    }
    if (hdr.n_embd_k != ls.n_embd_k_gqa || hdr.n_embd_v != ls.n_embd_v_gqa ||
        hdr.k_bytes != ls.k_page_bytes ||
        (ls.v_page_bytes > 0 && hdr.v_bytes != 0 && hdr.v_bytes != ls.v_page_bytes)) {
        return false;
    }
    out_k_ptr = blob + sizeof(hdr);
    out_k_bytes = hdr.k_bytes;
    if (hdr.v_bytes > 0) {
        out_v_ptr = blob + sizeof(hdr) + hdr.k_bytes;
        out_v_bytes = hdr.v_bytes;
    }
    return true;
}

bool parse_slot_blob_impl(KvB3ColdPageStore::LayerStore & ls,
                          std::uint8_t expected_k_bits,
                          std::uint8_t expected_v_bits,
                          std::uint32_t expected_page_tokens,
                          std::uint32_t cold_slot,
                          const std::uint8_t * blob,
                          std::size_t blob_size) {
    const std::uint8_t * k_ptr = nullptr;
    const std::uint8_t * v_ptr = nullptr;
    std::size_t k_bytes = 0;
    std::size_t v_bytes = 0;
    if (!parse_slot_blob_view_impl(ls, expected_k_bits, expected_v_bits, expected_page_tokens,
                                   blob, blob_size, k_ptr, k_bytes, v_ptr, v_bytes)) {
        return false;
    }
    ls.k_pages[cold_slot].assign(k_ptr, k_ptr + k_bytes);
    if (v_bytes > 0) {
        ls.v_pages[cold_slot].assign(v_ptr, v_ptr + v_bytes);
    } else {
        ls.v_pages[cold_slot].clear();
    }
    return true;
}

} // namespace

KvB3SimdTier kv_b3_active_simd_tier() noexcept {
    return get_cpu_caps().active.tier;
}

const char * kv_b3_simd_tier_name(KvB3SimdTier tier) noexcept {
    switch (tier) {
        case KvB3SimdTier::scalar:    return "scalar";
        case KvB3SimdTier::avx_f16c:  return "avx_f16c";
        case KvB3SimdTier::avx2:      return "avx2";
        case KvB3SimdTier::avx2_f16c: return "avx2_f16c";
        case KvB3SimdTier::neon:      return "neon";
    }
    return "scalar";
}

const char * kv_b3_active_simd_name() noexcept {
    return kv_b3_simd_tier_name(kv_b3_active_simd_tier());
}

bool kv_b3_simd_tier_supported(KvB3SimdTier tier) noexcept {
    const CpuCaps & caps = get_cpu_caps();
    switch (tier) {
        case KvB3SimdTier::scalar:    return true;
        case KvB3SimdTier::avx_f16c:  return caps.has_avx && caps.has_f16c;
        case KvB3SimdTier::avx2:      return caps.has_avx2;
        case KvB3SimdTier::avx2_f16c: return caps.has_avx2 && caps.has_f16c;
        case KvB3SimdTier::neon:      return caps.has_neon;
    }
    return false;
}

std::uint16_t b3_f32_to_f16(float x) noexcept {
    return f32_to_f16_scalar(x);
}

float b3_f16_to_f32(std::uint16_t h) noexcept {
    return f16_to_f32_scalar(h);
}

void b3_fwht_block_inplace(float * x, std::size_t n) noexcept {
    if (!x || n < 2 || (n & (n - 1)) != 0) {
        return;
    }
    for (std::size_t len = 1; len < n; len <<= 1) {
        for (std::size_t i = 0; i < n; i += (len << 1)) {
            for (std::size_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (std::size_t i = 0; i < n; ++i) {
        x[i] *= inv_sqrt;
    }
}

bool kv_b3_row_width_supported(std::uint32_t row_elems) noexcept {
    return row_elems > 0u && (row_elems % 32u) == 0u;
}

bool kv_b3_layer_geometry_supported(std::uint32_t n_embd_k_gqa,
                                    std::uint32_t n_embd_v_gqa) noexcept {
    return kv_b3_row_width_supported(n_embd_k_gqa) &&
           (n_embd_v_gqa == 0u || kv_b3_row_width_supported(n_embd_v_gqa));
}

KvB3QuantSpec kv_b3_default_spec(std::uint8_t bits, std::uint32_t row_elems) noexcept {
    KvB3QuantSpec s;
    s.bits = (bits == 2) ? 2 : 3;
    s.group_size = (row_elems % 64u == 0u) ? 64u : 32u;
    return s;
}

std::uint64_t kv_b3_layer_page_encoded_bytes(KvB3ColdDtype cold,
                                             std::uint32_t page_tokens,
                                             std::uint32_t n_embd_k_gqa,
                                             std::uint32_t n_embd_v_gqa) noexcept {
    if (page_tokens == 0u || (cold != KvB3ColdDtype::q3_ppr && cold != KvB3ColdDtype::q2_ppr) ||
        !kv_b3_layer_geometry_supported(n_embd_k_gqa, n_embd_v_gqa)) {
        return 0ULL;
    }
    const std::uint8_t bits = (cold == KvB3ColdDtype::q2_ppr) ? 2u : 3u;
    const std::uint64_t k_row = static_cast<std::uint64_t>(
        kv_b3_row_encoded_bytes(n_embd_k_gqa, kv_b3_default_spec(bits, n_embd_k_gqa)));
    const std::uint64_t v_row = (n_embd_v_gqa > 0u)
        ? static_cast<std::uint64_t>(kv_b3_row_encoded_bytes(n_embd_v_gqa, kv_b3_default_spec(bits, n_embd_v_gqa)))
        : 0ULL;
    return (k_row + v_row) * static_cast<std::uint64_t>(page_tokens);
}

std::size_t kv_b3_row_encoded_bytes(std::uint32_t row_elems, KvB3QuantSpec spec) noexcept {
    if (row_elems == 0 || spec.group_size == 0 || (row_elems % spec.group_size) != 0u) {
        return 0;
    }
    const std::uint32_t n_groups = row_elems / spec.group_size;
    return static_cast<std::size_t>(n_groups) * group_encoded_bytes(spec);
}

void kv_b3_encode_rows_tier(KvB3SimdTier tier,
                            const float * src_f32,
                            std::uint32_t n_rows,
                            std::uint32_t row_elems,
                            KvB3QuantSpec spec,
                            std::uint8_t * dst_bytes) noexcept {
    if (!src_f32 || !dst_bytes || n_rows == 0 || row_elems == 0) {
        return;
    }
    dispatch_for_tier(tier).encode_rows(src_f32, n_rows, row_elems, spec, dst_bytes);
}

void kv_b3_decode_row_to_f32_tier(KvB3SimdTier tier,
                                  const std::uint8_t * src_row,
                                  std::uint32_t row_elems,
                                  KvB3QuantSpec spec,
                                  float * dst_f32) noexcept {
    if (!src_row || !dst_f32 || row_elems == 0) {
        return;
    }
    dispatch_for_tier(tier).decode_row_f32(src_row, row_elems, spec, dst_f32);
}

void kv_b3_decode_row_to_f16_tier(KvB3SimdTier tier,
                                  const std::uint8_t * src_row,
                                  std::uint32_t row_elems,
                                  KvB3QuantSpec spec,
                                  std::uint16_t * dst_f16) noexcept {
    if (!src_row || !dst_f16 || row_elems == 0) {
        return;
    }
    dispatch_for_tier(tier).decode_row_f16(src_row, row_elems, spec, dst_f16);
}

void kv_b3_encode_rows(const float * src_f32,
                       std::uint32_t n_rows,
                       std::uint32_t row_elems,
                       KvB3QuantSpec spec,
                       std::uint8_t * dst_bytes) noexcept {
    if (!src_f32 || !dst_bytes || n_rows == 0 || row_elems == 0) {
        return;
    }
    get_cpu_caps().active.encode_rows(src_f32, n_rows, row_elems, spec, dst_bytes);
}

void kv_b3_decode_row_to_f32(const std::uint8_t * src_row,
                             std::uint32_t row_elems,
                             KvB3QuantSpec spec,
                             float * dst_f32) noexcept {
    if (!src_row || !dst_f32 || row_elems == 0) {
        return;
    }
    get_cpu_caps().active.decode_row_f32(src_row, row_elems, spec, dst_f32);
}

void kv_b3_decode_row_to_f16(const std::uint8_t * src_row,
                             std::uint32_t row_elems,
                             KvB3QuantSpec spec,
                             std::uint16_t * dst_f16) noexcept {
    if (!src_row || !dst_f16 || row_elems == 0) {
        return;
    }
    get_cpu_caps().active.decode_row_f16(src_row, row_elems, spec, dst_f16);
}

// ============================================================================
// Route 2: Deterministic O(1) Per-Layer Warm LRU Cache
// ============================================================================

KvB3WarmLruLayer::KvB3WarmLruLayer(std::uint32_t capacity) {
    reset(capacity);
}

void KvB3WarmLruLayer::reset(std::uint32_t capacity) {
    capacity_ = capacity;
    ++eviction_gen_;
    warm_to_cold_.assign(capacity_, kInvalidSlot);
    cold_to_warm_.clear();
    cold_to_warm_.reserve(capacity_ * 2 + 1);
    lru_order_.clear();
    warm_pos_.resize(capacity_);
    for (std::uint32_t w = 0; w < capacity_; ++w) {
        lru_order_.push_back(w);
        warm_pos_[w] = std::prev(lru_order_.end());
    }
    scratch_unique_req_.clear();
    scratch_unique_req_.reserve(capacity_);
    scratch_missed_unique_.clear();
    scratch_missed_unique_.reserve(capacity_);
    scratch_protected_epoch_.assign(capacity_, 0ULL);
    scratch_seen_.clear();
    scratch_epoch_ = 0;
}

void KvB3WarmLruLayer::clear() {
    reset(capacity_);
}

bool KvB3WarmLruLayer::lookup(std::uint32_t cold_slot, std::uint32_t & warm_slot_out) const noexcept {
    const auto it = cold_to_warm_.find(cold_slot);
    if (it == cold_to_warm_.end()) {
        return false;
    }
    warm_slot_out = it->second;
    return true;
}

void KvB3WarmLruLayer::invalidate_cold_slot(std::uint32_t cold_slot) {
    const auto it = cold_to_warm_.find(cold_slot);
    if (it == cold_to_warm_.end()) {
        return;
    }
    const std::uint32_t w = it->second;
    cold_to_warm_.erase(it);
    if (w < capacity_) {
        warm_to_cold_[w] = kInvalidSlot;
        lru_order_.splice(lru_order_.end(), lru_order_, warm_pos_[w]); // move freed slot to LRU tail
    }
    ++eviction_gen_;
}

bool KvB3WarmLruLayer::resolve_batch(const std::vector<std::uint32_t> & required_cold_slots,
                                     std::vector<std::uint32_t> & out_warm_slots,
                                     std::vector<Miss> & out_misses,
                                     std::uint64_t * hits_inc,
                                     std::uint64_t * misses_inc) {
    out_warm_slots.clear();
    out_misses.clear();
    if (required_cold_slots.empty()) {
        return true;
    }
    if (capacity_ == 0) {
        return false;
    }

    // P0-2: Deduplicate required cold slots while preserving order with 0 steady-state heap allocations.
    scratch_unique_req_.clear();
    if (required_cold_slots.size() <= 64u) {
        for (std::uint32_t cs : required_cold_slots) {
            bool dup = false;
            for (std::uint32_t prev : scratch_unique_req_) {
                if (prev == cs) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                scratch_unique_req_.push_back(cs);
            }
        }
    } else {
        scratch_seen_.clear();
        for (std::uint32_t cs : required_cold_slots) {
            if (scratch_seen_.insert(cs).second) {
                scratch_unique_req_.push_back(cs);
            }
        }
    }
    if (scratch_unique_req_.size() > capacity_) {
        return false;
    }

    // Pass 1: Protect all warm slots that already hold a cold slot in this batch & mark them MRU.
    if (scratch_protected_epoch_.size() < capacity_) {
        scratch_protected_epoch_.assign(capacity_, 0ULL);
        scratch_epoch_ = 0;
    }
    if (++scratch_epoch_ == 0ULL) {
        std::fill(scratch_protected_epoch_.begin(), scratch_protected_epoch_.end(), 0ULL);
        scratch_epoch_ = 1ULL;
    }
    const std::uint64_t prot_stamp = scratch_epoch_;

    scratch_missed_unique_.clear();
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    for (std::uint32_t cs : scratch_unique_req_) {
        const auto it = cold_to_warm_.find(cs);
        if (it != cold_to_warm_.end()) {
            const std::uint32_t w = it->second;
            scratch_protected_epoch_[w] = prot_stamp;
            lru_order_.splice(lru_order_.begin(), lru_order_, warm_pos_[w]);
            ++hits;
        } else {
            scratch_missed_unique_.push_back(cs);
            ++misses;
        }
    }

    // Pass 2: Allocate free or LRU non-protected warm slots for each missed unique cold slot.
    for (std::uint32_t cs : scratch_missed_unique_) {
        std::uint32_t victim = kInvalidSlot;
        for (auto rit = lru_order_.rbegin(); rit != lru_order_.rend(); ++rit) {
            const std::uint32_t cand = *rit;
            if (scratch_protected_epoch_[cand] != prot_stamp) {
                victim = cand;
                break;
            }
        }
        if (victim == kInvalidSlot) {
            return false;
        }
        const std::uint32_t prev_cold = warm_to_cold_[victim];
        if (prev_cold != kInvalidSlot) {
            cold_to_warm_.erase(prev_cold);
            ++eviction_gen_;
        }
        warm_to_cold_[victim] = cs;
        cold_to_warm_[cs] = victim;
        scratch_protected_epoch_[victim] = prot_stamp;
        lru_order_.splice(lru_order_.begin(), lru_order_, warm_pos_[victim]);
        out_misses.push_back(Miss{cs, victim});
    }

    // Pass 3: Map each requested cold slot (including duplicates) to its resident warm slot.
    out_warm_slots.resize(required_cold_slots.size());
    for (std::size_t i = 0; i < required_cold_slots.size(); ++i) {
        out_warm_slots[i] = cold_to_warm_[required_cold_slots[i]];
    }
    if (hits_inc) *hits_inc += hits;
    if (misses_inc) *misses_inc += misses;
    return true;
}

bool KvB3WarmLruLayer::touch_or_allocate(std::uint32_t cold_slot, std::uint32_t & warm_slot_out, bool & was_hit_out) {
    if (capacity_ == 0) {
        return false;
    }
    const auto it = cold_to_warm_.find(cold_slot);
    if (it != cold_to_warm_.end()) {
        const std::uint32_t w = it->second;
        lru_order_.splice(lru_order_.begin(), lru_order_, warm_pos_[w]);
        warm_slot_out = w;
        was_hit_out = true;
        return true;
    }
    const std::uint32_t victim = lru_order_.back();
    const std::uint32_t prev_cold = warm_to_cold_[victim];
    if (prev_cold != kInvalidSlot) {
        cold_to_warm_.erase(prev_cold);
        ++eviction_gen_;
    }
    warm_to_cold_[victim] = cold_slot;
    cold_to_warm_[cold_slot] = victim;
    lru_order_.splice(lru_order_.begin(), lru_order_, warm_pos_[victim]);
    warm_slot_out = victim;
    was_hit_out = false;
    return true;
}

void KvB3ColdPageStore::SharedWarmLru::reset(std::uint32_t cap) {
    capacity_ = cap;
    warm_to_key_.assign(cap, kInvalidKey);
    key_to_warm_.clear();
    key_to_warm_.reserve(cap * 2u + 1u);
    if (cap > 0u) {
        slot_ticks_ = std::make_unique<std::atomic<std::uint64_t>[]>(cap);
        for (std::uint32_t w = 0; w < cap; ++w) {
            slot_ticks_[w].store(0u, std::memory_order_relaxed);
        }
    } else {
        slot_ticks_.reset();
    }
    lru_clock_.store(0u, std::memory_order_relaxed);
}

void KvB3ColdPageStore::SharedWarmLru::clear() {
    reset(capacity_);
}

bool KvB3ColdPageStore::SharedWarmLru::lookup(std::uint64_t key, std::uint32_t & warm_slot_out) const noexcept {
    const auto it = key_to_warm_.find(key);
    if (it == key_to_warm_.end()) {
        return false;
    }
    warm_slot_out = it->second;
    return true;
}

bool KvB3ColdPageStore::SharedWarmLru::lookup_and_touch_concurrent(
    std::uint64_t key, std::uint32_t & warm_slot_out) const noexcept {
    const auto it = key_to_warm_.find(key);
    if (it == key_to_warm_.end()) {
        return false;
    }
    const std::uint32_t w = it->second;
    warm_slot_out = w;
    if (slot_ticks_) {
        const std::uint64_t tick = lru_clock_.fetch_add(1u, std::memory_order_relaxed) + 1u;
        slot_ticks_[w].store(tick, std::memory_order_relaxed);
    }
    return true;
}

void KvB3ColdPageStore::SharedWarmLru::invalidate(std::uint64_t key) {
    const auto it = key_to_warm_.find(key);
    if (it == key_to_warm_.end()) {
        return;
    }
    const std::uint32_t w = it->second;
    key_to_warm_.erase(it);
    warm_to_key_[w] = kInvalidKey;
    if (slot_ticks_) {
        slot_ticks_[w].store(0u, std::memory_order_relaxed);
    }
}

bool KvB3ColdPageStore::SharedWarmLru::touch_or_allocate(
    std::uint64_t key, std::uint32_t & warm_slot_out, bool & was_hit_out) {
    if (capacity_ == 0u || !slot_ticks_) {
        return false;
    }
    const auto it = key_to_warm_.find(key);
    if (it != key_to_warm_.end()) {
        const std::uint32_t w = it->second;
        const std::uint64_t tick = lru_clock_.fetch_add(1u, std::memory_order_relaxed) + 1u;
        slot_ticks_[w].store(tick, std::memory_order_relaxed);
        warm_slot_out = w;
        was_hit_out = true;
        return true;
    }
    std::uint32_t victim = 0u;
    std::uint64_t min_tick = std::numeric_limits<std::uint64_t>::max();
    for (std::uint32_t w = 0u; w < capacity_; ++w) {
        const std::uint64_t t = slot_ticks_[w].load(std::memory_order_relaxed);
        if (t == 0u) {
            victim = w;
            break;
        }
        if (t < min_tick) {
            min_tick = t;
            victim = w;
        }
    }
    const std::uint64_t prev_key = warm_to_key_[victim];
    if (prev_key != kInvalidKey) {
        key_to_warm_.erase(prev_key);
    }
    warm_to_key_[victim] = key;
    key_to_warm_[key] = victim;
    const std::uint64_t tick = lru_clock_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    slot_ticks_[victim].store(tick, std::memory_order_relaxed);
    warm_slot_out = victim;
    was_hit_out = false;
    return true;
}

void KvB3ColdPageStore::rebuild_host_warm_locked() {
    if (host_warm_pages_ == 0u || layers_.empty()) {
        shared_warm_active_.store(false, std::memory_order_release);
        {
            std::unique_lock<std::shared_mutex> slock(shared_warm_mu_);
            shared_warm_lru_.reset(0u);
            shared_warm_embd_k_ = 0u;
            shared_warm_embd_v_ = 0u;
            std::vector<std::uint16_t>().swap(shared_warm_k_f16_);
            std::vector<std::uint16_t>().swap(shared_warm_v_f16_);
        }
        for (auto & kv : layers_) {
            auto & ls = *kv.second;
            std::unique_lock<std::shared_mutex> wlock(ls.warm_mu);
            ls.warm_lru.reset(0u);
            std::vector<std::uint16_t>().swap(ls.warm_k_f16);
            std::vector<std::uint16_t>().swap(ls.warm_v_f16);
        }
        host_warm_enabled_.store(host_warm_pages_ > 0u, std::memory_order_release);
        return;
    }

    // Check whether all registered layers share identical (n_embd_k_gqa, n_embd_v_gqa).
    const auto & first = *layers_.begin()->second;
    const std::uint32_t ref_k = first.n_embd_k_gqa;
    const std::uint32_t ref_v = first.n_embd_v_gqa;
    bool uniform = true;
    for (const auto & kv : layers_) {
        if (kv.second->n_embd_k_gqa != ref_k || kv.second->n_embd_v_gqa != ref_v) {
            uniform = false;
            break;
        }
    }
    const std::uint64_t total_slots_u64 =
        static_cast<std::uint64_t>(layers_.size()) * static_cast<std::uint64_t>(host_warm_pages_);
    const bool use_shared = uniform && (total_slots_u64 > 0ULL) &&
                            (total_slots_u64 <= static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()));

    if (use_shared) {
        const std::uint32_t total_slots = static_cast<std::uint32_t>(total_slots_u64);
        for (auto & kv : layers_) {
            auto & ls = *kv.second;
            std::unique_lock<std::shared_mutex> wlock(ls.warm_mu);
            ls.warm_lru.reset(0u);
            std::vector<std::uint16_t>().swap(ls.warm_k_f16);
            std::vector<std::uint16_t>().swap(ls.warm_v_f16);
        }
        {
            std::unique_lock<std::shared_mutex> slock(shared_warm_mu_);
            shared_warm_embd_k_ = ref_k;
            shared_warm_embd_v_ = ref_v;
            shared_warm_lru_.reset(total_slots);
            shared_warm_k_f16_.assign(
                static_cast<std::size_t>(total_slots) * page_tokens_ * ref_k, 0u);
            if (ref_v > 0u) {
                shared_warm_v_f16_.assign(
                    static_cast<std::size_t>(total_slots) * page_tokens_ * ref_v, 0u);
            } else {
                std::vector<std::uint16_t>().swap(shared_warm_v_f16_);
            }
        }
        shared_warm_active_.store(true, std::memory_order_release);
    } else {
        shared_warm_active_.store(false, std::memory_order_release);
        {
            std::unique_lock<std::shared_mutex> slock(shared_warm_mu_);
            shared_warm_lru_.reset(0u);
            shared_warm_embd_k_ = 0u;
            shared_warm_embd_v_ = 0u;
            std::vector<std::uint16_t>().swap(shared_warm_k_f16_);
            std::vector<std::uint16_t>().swap(shared_warm_v_f16_);
        }
        for (auto & kv : layers_) {
            auto & ls = *kv.second;
            std::unique_lock<std::shared_mutex> wlock(ls.warm_mu);
            ls.warm_lru.reset(host_warm_pages_);
            ls.warm_k_f16.assign(
                static_cast<std::size_t>(host_warm_pages_) * page_tokens_ * ls.n_embd_k_gqa, 0u);
            if (ls.n_embd_v_gqa > 0u) {
                ls.warm_v_f16.assign(
                    static_cast<std::size_t>(host_warm_pages_) * page_tokens_ * ls.n_embd_v_gqa, 0u);
            } else {
                std::vector<std::uint16_t>().swap(ls.warm_v_f16);
            }
        }
    }
    host_warm_enabled_.store(true, std::memory_order_release);
}

void KvB3ColdPageStore::invalidate_host_warm_slot_locked(LayerStore & ls, std::uint32_t cold_slot) {
    if (host_warm_pages_ == 0u) {
        return;
    }
    if (shared_warm_active_.load(std::memory_order_relaxed)) {
        std::unique_lock<std::shared_mutex> slock(shared_warm_mu_);
        shared_warm_lru_.invalidate(make_shared_warm_key(ls.il, cold_slot));
    } else {
        std::unique_lock<std::shared_mutex> wlock(ls.warm_mu);
        ls.warm_lru.invalidate(static_cast<std::uint64_t>(cold_slot));
    }
}

KvB3ColdPageStore::KvB3ColdPageStore(KvB3ColdDtype cold_dtype,
                                     std::uint32_t page_tokens,
                                     std::uint32_t total_pages)
    : cold_dtype_(cold_dtype),
      page_tokens_(page_tokens),
      total_pages_(total_pages),
      k_bits_(cold_dtype == KvB3ColdDtype::q2_ppr ? 2u : 3u),
      v_bits_(cold_dtype == KvB3ColdDtype::q2_ppr ? 2u : 3u) {}

void KvB3ColdPageStore::register_layer(std::int32_t il,
                                       std::uint32_t n_embd_k_gqa,
                                       std::uint32_t n_embd_v_gqa) {
    if (!kv_b3_layer_geometry_supported(n_embd_k_gqa, n_embd_v_gqa)) {
        throw std::invalid_argument(
            "PPR M3-2 cold KV fail-closed: layer " + std::to_string(il) +
            " has unsupported row width (n_embd_k_gqa=" + std::to_string(n_embd_k_gqa) +
            ", n_embd_v_gqa=" + std::to_string(n_embd_v_gqa) +
            "); q3_ppr/q2_ppr require K > 0 and K/V divisible by 32");
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    auto ls = std::make_unique<LayerStore>();
    ls->il = il;
    ls->n_embd_k_gqa = n_embd_k_gqa;
    ls->n_embd_v_gqa = n_embd_v_gqa;
    ls->k_spec = kv_b3_default_spec(k_bits_, n_embd_k_gqa);
    ls->v_spec = kv_b3_default_spec(v_bits_, n_embd_v_gqa);
    ls->k_row_bytes = kv_b3_row_encoded_bytes(n_embd_k_gqa, ls->k_spec);
    ls->v_row_bytes = kv_b3_row_encoded_bytes(n_embd_v_gqa, ls->v_spec);
    ls->k_page_bytes = ls->k_row_bytes * page_tokens_;
    ls->v_page_bytes = ls->v_row_bytes * page_tokens_;
    ls->k_pages.resize(total_pages_);
    ls->v_pages.resize(total_pages_);
    ls->valid.assign(total_pages_, 0u);
    ls->in_ram.assign(total_pages_, 0u);
    ls->in_fifo.assign(total_pages_, 0u);
    ls->disk_committed_once.assign(total_pages_, 0u);
    ls->disk_handle.assign(total_pages_, 0u);
    ls->slot_gen.assign(total_pages_, 1ULL);
    layers_[il] = std::move(ls);
    if (host_warm_pages_ > 0u) {
        rebuild_host_warm_locked();
    }
}

void KvB3ColdPageStore::enable_disk_spill(std::shared_ptr<KvSpillArena> arena,
                                          std::uint64_t ram_cap_bytes,
                                          std::uint64_t staging_cap_bytes) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    spill_arena_ = std::move(arena);
    ram_cap_bytes_ = ram_cap_bytes;
    staging_cap_bytes_ = staging_cap_bytes;
    const bool active = (spill_arena_ != nullptr && spill_arena_->enabled() && ram_cap_bytes_ > 0ULL);
    spill_enabled_.store(active, std::memory_order_release);
    if (active) {
        // Seed FIFO with any already-resident layer-pages (at most one entry per active page).
        for (auto & kv : layers_) {
            auto & ls = *kv.second;
            for (std::uint32_t s = 0; s < total_pages_; ++s) {
                if (ls.valid[s] && ls.in_ram[s] && !ls.in_fifo[s]) {
                    ls.in_fifo[s] = 1u;
                    resident_fifo_.emplace_back(ls.il, s);
                }
            }
        }
    }
}

void KvB3ColdPageStore::enable_host_warm_cache(std::uint32_t warm_pages_per_layer) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    host_warm_pages_ = warm_pages_per_layer;
    rebuild_host_warm_locked();
}

std::uint32_t KvB3ColdPageStore::host_warm_total_capacity() const noexcept {
    if (!host_warm_enabled_.load(std::memory_order_acquire)) {
        return 0u;
    }
    if (shared_warm_active_.load(std::memory_order_acquire)) {
        std::shared_lock<std::shared_mutex> slock(shared_warm_mu_);
        return shared_warm_lru_.capacity();
    }
    std::shared_lock<std::shared_mutex> lock(mu_);
    std::uint32_t cap = 0u;
    for (const auto & kv : layers_) {
        std::shared_lock<std::shared_mutex> wlock(kv.second->warm_mu);
        cap += kv.second->warm_lru.capacity();
    }
    return cap;
}

std::uint32_t KvB3ColdPageStore::host_warm_resident_count() const noexcept {
    if (!host_warm_enabled_.load(std::memory_order_acquire)) {
        return 0u;
    }
    if (shared_warm_active_.load(std::memory_order_acquire)) {
        std::shared_lock<std::shared_mutex> slock(shared_warm_mu_);
        return shared_warm_lru_.resident_count();
    }
    std::shared_lock<std::shared_mutex> lock(mu_);
    std::uint32_t cnt = 0u;
    for (const auto & kv : layers_) {
        std::shared_lock<std::shared_mutex> wlock(kv.second->warm_mu);
        cnt += kv.second->warm_lru.resident_count();
    }
    return cnt;
}

std::uint32_t KvB3ColdPageStore::warmup_host_warm_pages(
    std::int32_t il,
    const std::vector<std::uint32_t> & cold_slots) const {
    if (!host_warm_enabled_.load(std::memory_order_acquire) || cold_slots.empty()) {
        return 0u;
    }
    LayerStore * ls_ptr = nullptr;
    std::uint32_t embd_k = 0u;
    std::uint32_t embd_v = 0u;
    std::vector<std::uint32_t> valid_slots;
    valid_slots.reserve(cold_slots.size());
    {
        std::shared_lock<std::shared_mutex> slock(mu_);
        auto it = layers_.find(il);
        if (it == layers_.end()) {
            return 0u;
        }
        ls_ptr = it->second.get();
        embd_k = ls_ptr->n_embd_k_gqa;
        embd_v = ls_ptr->n_embd_v_gqa;
        for (std::uint32_t s : cold_slots) {
            if (s < total_pages_ && ls_ptr->valid[s]) {
                valid_slots.push_back(s);
            }
        }
    }
    if (valid_slots.empty() || !ls_ptr) {
        return 0u;
    }
    const bool use_shared = shared_warm_active_.load(std::memory_order_acquire);
    thread_local std::vector<std::uint16_t> tl_warm_k;
    thread_local std::vector<std::uint16_t> tl_warm_v;
    tl_warm_k.resize(static_cast<std::size_t>(page_tokens_) * embd_k);
    if (embd_v > 0u) {
        tl_warm_v.resize(static_cast<std::size_t>(page_tokens_) * embd_v);
    }
    std::uint32_t warmed = 0u;
    for (std::uint32_t slot : valid_slots) {
        bool already_warm = false;
        if (use_shared) {
            const std::uint64_t key = make_shared_warm_key(il, slot);
            std::shared_lock<std::shared_mutex> slock(shared_warm_mu_);
            std::uint32_t wslot = 0u;
            if (shared_warm_lru_.lookup_and_touch_concurrent(key, wslot)) {
                already_warm = true;
            }
        } else {
            std::shared_lock<std::shared_mutex> wlock(ls_ptr->warm_mu);
            std::uint32_t wslot = 0u;
            if (ls_ptr->warm_lru.lookup_and_touch_concurrent(static_cast<std::uint64_t>(slot), wslot)) {
                already_warm = true;
            }
        }
        if (already_warm) {
            continue;
        }
        // Decode outside warm mutex (lock-order safe with mu_).
        if (!decode_page_kv_f16(il, slot, tl_warm_k.data(), embd_v > 0u ? tl_warm_v.data() : nullptr)) {
            continue;
        }
        if (use_shared) {
            const std::uint64_t key = make_shared_warm_key(il, slot);
            std::unique_lock<std::shared_mutex> slock(shared_warm_mu_);
            if (embd_k == shared_warm_embd_k_ && embd_v == shared_warm_embd_v_) {
                std::uint32_t wslot = 0u;
                bool was_hit = false;
                if (shared_warm_lru_.touch_or_allocate(key, wslot, was_hit) && !was_hit) {
                    std::memcpy(shared_warm_k_f16_.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_k,
                                tl_warm_k.data(), tl_warm_k.size() * sizeof(std::uint16_t));
                    if (embd_v > 0u && !shared_warm_v_f16_.empty()) {
                        std::memcpy(shared_warm_v_f16_.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_v,
                                    tl_warm_v.data(), tl_warm_v.size() * sizeof(std::uint16_t));
                    }
                    ++warmed;
                }
            }
        } else {
            std::unique_lock<std::shared_mutex> wlock(ls_ptr->warm_mu);
            std::uint32_t wslot = 0u;
            bool was_hit = false;
            if (ls_ptr->warm_lru.touch_or_allocate(slot, wslot, was_hit) && !was_hit) {
                std::memcpy(ls_ptr->warm_k_f16.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_k,
                            tl_warm_k.data(), tl_warm_k.size() * sizeof(std::uint16_t));
                if (embd_v > 0u && !ls_ptr->warm_v_f16.empty()) {
                    std::memcpy(ls_ptr->warm_v_f16.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_v,
                                tl_warm_v.data(), tl_warm_v.size() * sizeof(std::uint16_t));
                }
                ++warmed;
            }
        }
    }
    if (warmed > 0u) {
        warm_prefill_warmups_.fetch_add(warmed, std::memory_order_relaxed);
    }
    return warmed;
}

bool KvB3ColdPageStore::load_slot_encoded_offlock(LayerStore & ls,
                                                  std::uint32_t slot,
                                                  bool need_v,
                                                  std::vector<std::uint8_t> & scratch_k,
                                                  std::vector<std::uint8_t> & scratch_v,
                                                  KvSegmentedRecord & disk_rec,
                                                  const std::uint8_t *& out_k_ptr,
                                                  const std::uint8_t *& out_v_ptr,
                                                  bool & out_invalid) const {
    out_k_ptr = nullptr;
    out_v_ptr = nullptr;
    out_invalid = false;
    if (slot >= total_pages_) {
        out_invalid = true;
        return false;
    }

    std::uint64_t handle = 0;
    std::uint64_t gen = 0;
    std::shared_ptr<KvSpillArena> arena;
    {
        std::shared_lock<std::shared_mutex> slock(mu_);
        if (!ls.valid[slot]) {
            out_invalid = true;
            return false;
        }
        if (ls.in_ram[slot]) {
            const std::size_t k_need = static_cast<std::size_t>(page_tokens_) * ls.k_row_bytes;
            if (ls.k_pages[slot].size() < k_need) {
                return false;
            }
            scratch_k.assign(ls.k_pages[slot].begin(), ls.k_pages[slot].end());
            out_k_ptr = scratch_k.data();
            if (need_v && ls.n_embd_v_gqa > 0 && !ls.v_pages[slot].empty()) {
                scratch_v.assign(ls.v_pages[slot].begin(), ls.v_pages[slot].end());
                out_v_ptr = scratch_v.data();
            }
            return true;
        }
        handle = ls.disk_handle[slot];
        gen = ls.slot_gen[slot];
        arena = spill_arena_;
    }

    // P0-1: Off-lock disk restore + SHA-256 verification (allows full multi-thread SSD parallelism).
    if (handle == 0 || !arena || !arena->enabled()) {
        return false;
    }
    bool from_ram = false;
    if (!arena->restore(handle, disk_rec, &from_ram, /*consume_ephemeral=*/false)) {
        return false;
    }
    const std::uint8_t * k_ptr = nullptr;
    const std::uint8_t * v_ptr = nullptr;
    std::size_t k_bytes = 0;
    std::size_t v_bytes = 0;
    if (!parse_slot_blob_view_impl(ls, k_bits_, v_bits_, page_tokens_,
                                   disk_rec.main_data.data(), disk_rec.main_data.size(),
                                   k_ptr, k_bytes, v_ptr, v_bytes)) {
        return false;
    }
    if (k_bytes < static_cast<std::size_t>(page_tokens_) * ls.k_row_bytes) {
        return false;
    }
    const std::uint64_t page_bytes = static_cast<std::uint64_t>(k_bytes + v_bytes);

    // Briefly acquire exclusive lock to record stats and optionally cache reloaded compressed page
    // in RAM while strictly preserving A2 (resident_ram_bytes_ <= ram_cap_bytes_ on return).
    {
        std::unique_lock<std::shared_mutex> ulock(mu_);
        disk_reloads_total_.fetch_add(1u, std::memory_order_relaxed);
        if (page_bytes > peak_reload_workspace_bytes_) {
            peak_reload_workspace_bytes_ = page_bytes;
        }
        if (ls.valid[slot] && ls.slot_gen[slot] == gen && !ls.in_ram[slot]) {
            if (ram_cap_bytes_ == 0ULL || page_bytes <= ram_cap_bytes_) {
                ls.k_pages[slot].assign(k_ptr, k_ptr + k_bytes);
                if (v_bytes > 0) {
                    ls.v_pages[slot].assign(v_ptr, v_ptr + v_bytes);
                } else {
                    std::vector<std::uint8_t>().swap(ls.v_pages[slot]);
                }
                ls.in_ram[slot] = 1u;
                resident_ram_bytes_ += page_bytes;
                enqueue_fifo_if_spilling_locked(ls, slot);
                evict_to_disk_if_needed_locked(ls.il, slot);
                release_over_cap_reload_locked(ls, slot, /*was_reloaded=*/true);
            } else {
                // Zero-resident spill-through mode (ram_cap < 1 page): decode directly from disk_rec
                // without exceeding ram_cap_bytes_.
                reload_transient_drops_.fetch_add(1u, std::memory_order_relaxed);
            }
        }
    }

    out_k_ptr = k_ptr;
    out_v_ptr = (need_v && v_ptr && v_bytes >= static_cast<std::size_t>(page_tokens_) * ls.v_row_bytes)
        ? v_ptr : nullptr;
    return true;
}

bool KvB3ColdPageStore::decode_page_kv_f16(std::int32_t il,
                                           std::uint32_t cold_slot,
                                           std::uint16_t * dst_k_f16,
                                           std::uint16_t * dst_v_f16) const {
    if (cold_slot >= total_pages_ || !dst_k_f16) {
        return false;
    }
    const bool check_spill = spill_enabled_.load(std::memory_order_acquire);
    const auto decode_fn = get_cpu_caps().active.decode_row_f16;
    if (check_spill) {
        LayerStore * ls_ptr = nullptr;
        {
            std::shared_lock<std::shared_mutex> slock(mu_);
            auto it = layers_.find(il);
            if (it == layers_.end()) {
                return false;
            }
            ls_ptr = it->second.get();
        }
        auto & ls = *ls_ptr;
        thread_local std::vector<std::uint8_t> tl_k;
        thread_local std::vector<std::uint8_t> tl_v;
        KvSegmentedRecord disk_rec;
        const std::uint8_t * k_ptr = nullptr;
        const std::uint8_t * v_ptr = nullptr;
        bool invalid = false;
        if (!load_slot_encoded_offlock(ls, cold_slot, dst_v_f16 != nullptr && ls.n_embd_v_gqa > 0,
                                       tl_k, tl_v, disk_rec, k_ptr, v_ptr, invalid)) {
            if (!invalid) {
                decode_io_errors_.fetch_add(1u, std::memory_order_release);
            }
            return false;
        }
        const std::size_t embd_k = ls.n_embd_k_gqa;
        const std::size_t embd_v = ls.n_embd_v_gqa;
        const std::size_t k_row_bytes = ls.k_row_bytes;
        const std::size_t v_row_bytes = ls.v_row_bytes;
        for (std::uint32_t t = 0; t < page_tokens_; ++t) {
            decode_fn(k_ptr + static_cast<std::size_t>(t) * k_row_bytes,
                      embd_k, ls.k_spec, dst_k_f16 + static_cast<std::size_t>(t) * embd_k);
            if (dst_v_f16 && embd_v > 0) {
                if (v_ptr) {
                    decode_fn(v_ptr + static_cast<std::size_t>(t) * v_row_bytes,
                              embd_v, ls.v_spec, dst_v_f16 + static_cast<std::size_t>(t) * embd_v);
                } else {
                    std::memset(dst_v_f16 + static_cast<std::size_t>(t) * embd_v, 0, embd_v * sizeof(std::uint16_t));
                }
            }
        }
        decoded_rows_total_.fetch_add(page_tokens_, std::memory_order_relaxed);
        return true;
    }

    // P0-1: Pure RAM-only zero-copy parallel decode under shared_lock (0 heap alloc, 0 memcpy).
    std::shared_lock<std::shared_mutex> slock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end() || !it->second->valid[cold_slot]) {
        return false;
    }
    const auto & ls = *it->second;
    if (ls.k_pages[cold_slot].size() < static_cast<std::size_t>(page_tokens_) * ls.k_row_bytes) {
        return false;
    }
    const std::size_t embd_k = ls.n_embd_k_gqa;
    const std::size_t embd_v = ls.n_embd_v_gqa;
    const std::size_t k_row_bytes = ls.k_row_bytes;
    const std::size_t v_row_bytes = ls.v_row_bytes;
    const std::uint8_t * k_ptr = ls.k_pages[cold_slot].data();
    const std::uint8_t * v_ptr = (dst_v_f16 && embd_v > 0 &&
                                  ls.v_pages[cold_slot].size() >= static_cast<std::size_t>(page_tokens_) * v_row_bytes)
        ? ls.v_pages[cold_slot].data() : nullptr;
    for (std::uint32_t t = 0; t < page_tokens_; ++t) {
        decode_fn(k_ptr + static_cast<std::size_t>(t) * k_row_bytes,
                  embd_k, ls.k_spec, dst_k_f16 + static_cast<std::size_t>(t) * embd_k);
        if (dst_v_f16 && embd_v > 0) {
            if (v_ptr) {
                decode_fn(v_ptr + static_cast<std::size_t>(t) * v_row_bytes,
                          embd_v, ls.v_spec, dst_v_f16 + static_cast<std::size_t>(t) * embd_v);
            } else {
                std::memset(dst_v_f16 + static_cast<std::size_t>(t) * embd_v, 0, embd_v * sizeof(std::uint16_t));
            }
        }
    }
    decoded_rows_total_.fetch_add(page_tokens_, std::memory_order_relaxed);
    return true;
}

bool KvB3ColdPageStore::decode_page_kv_f32(std::int32_t il,
                                           std::uint32_t cold_slot,
                                           float * dst_k_f32,
                                           float * dst_v_f32) const {
    if (cold_slot >= total_pages_ || !dst_k_f32) {
        return false;
    }
    const bool check_spill = spill_enabled_.load(std::memory_order_acquire);
    const auto decode_fn = get_cpu_caps().active.decode_row_f32;
    if (check_spill) {
        LayerStore * ls_ptr = nullptr;
        {
            std::shared_lock<std::shared_mutex> slock(mu_);
            auto it = layers_.find(il);
            if (it == layers_.end()) {
                return false;
            }
            ls_ptr = it->second.get();
        }
        auto & ls = *ls_ptr;
        thread_local std::vector<std::uint8_t> tl_k;
        thread_local std::vector<std::uint8_t> tl_v;
        KvSegmentedRecord disk_rec;
        const std::uint8_t * k_ptr = nullptr;
        const std::uint8_t * v_ptr = nullptr;
        bool invalid = false;
        if (!load_slot_encoded_offlock(ls, cold_slot, dst_v_f32 != nullptr && ls.n_embd_v_gqa > 0,
                                       tl_k, tl_v, disk_rec, k_ptr, v_ptr, invalid)) {
            if (!invalid) {
                decode_io_errors_.fetch_add(1u, std::memory_order_release);
            }
            return false;
        }
        const std::size_t embd_k = ls.n_embd_k_gqa;
        const std::size_t embd_v = ls.n_embd_v_gqa;
        const std::size_t k_row_bytes = ls.k_row_bytes;
        const std::size_t v_row_bytes = ls.v_row_bytes;
        for (std::uint32_t t = 0; t < page_tokens_; ++t) {
            decode_fn(k_ptr + static_cast<std::size_t>(t) * k_row_bytes,
                      embd_k, ls.k_spec, dst_k_f32 + static_cast<std::size_t>(t) * embd_k);
            if (dst_v_f32 && embd_v > 0) {
                if (v_ptr) {
                    decode_fn(v_ptr + static_cast<std::size_t>(t) * v_row_bytes,
                              embd_v, ls.v_spec, dst_v_f32 + static_cast<std::size_t>(t) * embd_v);
                } else {
                    std::memset(dst_v_f32 + static_cast<std::size_t>(t) * embd_v, 0, embd_v * sizeof(float));
                }
            }
        }
        decoded_rows_total_.fetch_add(page_tokens_, std::memory_order_relaxed);
        return true;
    }

    std::shared_lock<std::shared_mutex> slock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end() || !it->second->valid[cold_slot]) {
        return false;
    }
    const auto & ls = *it->second;
    if (ls.k_pages[cold_slot].size() < static_cast<std::size_t>(page_tokens_) * ls.k_row_bytes) {
        return false;
    }
    const std::size_t embd_k = ls.n_embd_k_gqa;
    const std::size_t embd_v = ls.n_embd_v_gqa;
    const std::size_t k_row_bytes = ls.k_row_bytes;
    const std::size_t v_row_bytes = ls.v_row_bytes;
    const std::uint8_t * k_ptr = ls.k_pages[cold_slot].data();
    const std::uint8_t * v_ptr = (dst_v_f32 && embd_v > 0 &&
                                  ls.v_pages[cold_slot].size() >= static_cast<std::size_t>(page_tokens_) * v_row_bytes)
        ? ls.v_pages[cold_slot].data() : nullptr;
    for (std::uint32_t t = 0; t < page_tokens_; ++t) {
        decode_fn(k_ptr + static_cast<std::size_t>(t) * k_row_bytes,
                  embd_k, ls.k_spec, dst_k_f32 + static_cast<std::size_t>(t) * embd_k);
        if (dst_v_f32 && embd_v > 0) {
            if (v_ptr) {
                decode_fn(v_ptr + static_cast<std::size_t>(t) * v_row_bytes,
                          embd_v, ls.v_spec, dst_v_f32 + static_cast<std::size_t>(t) * embd_v);
            } else {
                std::memset(dst_v_f32 + static_cast<std::size_t>(t) * embd_v, 0, embd_v * sizeof(float));
            }
        }
    }
    decoded_rows_total_.fetch_add(page_tokens_, std::memory_order_relaxed);
    return true;
}

bool KvB3ColdPageStore::copy_page_raw_encoded(std::int32_t il,
                                              std::uint32_t cold_slot,
                                              std::uint8_t * dst_k_bytes,
                                              std::uint8_t * dst_v_bytes) const {
    if (cold_slot >= total_pages_ || !dst_k_bytes) {
        return false;
    }
    const bool check_spill = spill_enabled_.load(std::memory_order_acquire);
    if (check_spill) {
        LayerStore * ls_ptr = nullptr;
        {
            std::shared_lock<std::shared_mutex> slock(mu_);
            auto it = layers_.find(il);
            if (it == layers_.end()) {
                return false;
            }
            ls_ptr = it->second.get();
        }
        auto & ls = *ls_ptr;
        thread_local std::vector<std::uint8_t> tl_k;
        thread_local std::vector<std::uint8_t> tl_v;
        KvSegmentedRecord disk_rec;
        const std::uint8_t * k_ptr = nullptr;
        const std::uint8_t * v_ptr = nullptr;
        bool invalid = false;
        const bool need_v = (dst_v_bytes != nullptr && ls.v_row_bytes > 0);
        if (!load_slot_encoded_offlock(ls, cold_slot, need_v,
                                       tl_k, tl_v, disk_rec, k_ptr, v_ptr, invalid)) {
            if (!invalid) {
                decode_io_errors_.fetch_add(1u, std::memory_order_release);
            }
            return false;
        }
        const std::size_t k_page_bytes = static_cast<std::size_t>(page_tokens_) * ls.k_row_bytes;
        const std::size_t v_page_bytes = static_cast<std::size_t>(page_tokens_) * ls.v_row_bytes;
        std::memcpy(dst_k_bytes, k_ptr, k_page_bytes);
        if (need_v) {
            if (v_ptr) {
                std::memcpy(dst_v_bytes, v_ptr, v_page_bytes);
            } else {
                std::memset(dst_v_bytes, 0, v_page_bytes);
            }
        }
        return true;
    }

    std::shared_lock<std::shared_mutex> slock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end() || !it->second->valid[cold_slot]) {
        return false;
    }
    const auto & ls = *it->second;
    const std::size_t k_page_bytes = static_cast<std::size_t>(page_tokens_) * ls.k_row_bytes;
    const std::size_t v_page_bytes = static_cast<std::size_t>(page_tokens_) * ls.v_row_bytes;
    if (ls.k_pages[cold_slot].size() < k_page_bytes) {
        return false;
    }
    std::memcpy(dst_k_bytes, ls.k_pages[cold_slot].data(), k_page_bytes);
    if (dst_v_bytes && v_page_bytes > 0) {
        if (ls.v_pages[cold_slot].size() >= v_page_bytes) {
            std::memcpy(dst_v_bytes, ls.v_pages[cold_slot].data(), v_page_bytes);
        } else {
            std::memset(dst_v_bytes, 0, v_page_bytes);
        }
    }
    return true;
}

bool KvB3ColdPageStore::get_layer_quant_spec(std::int32_t il,
                                             KvB3QuantSpec & k_spec_out,
                                             KvB3QuantSpec & v_spec_out,
                                             std::size_t & k_row_bytes_out,
                                             std::size_t & v_row_bytes_out) const noexcept {
    std::shared_lock<std::shared_mutex> slock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end()) {
        return false;
    }
    const auto & ls = *it->second;
    k_spec_out = ls.k_spec;
    v_spec_out = ls.v_spec;
    k_row_bytes_out = ls.k_row_bytes;
    v_row_bytes_out = ls.v_row_bytes;
    return true;
}

void KvB3ColdPageStore::enqueue_fifo_if_spilling_locked(LayerStore & ls, std::uint32_t slot) const {
    if (!spill_arena_ || !spill_arena_->enabled() || ram_cap_bytes_ == 0ULL) {
        return;
    }
    if (slot < total_pages_ && !ls.in_fifo[slot]) {
        ls.in_fifo[slot] = 1u;
        resident_fifo_.emplace_back(ls.il, slot);
    }
}

void KvB3ColdPageStore::reap_committed_async_locked() const {
    if (!spill_arena_ || pending_async_spills_.empty()) {
        return;
    }
    auto it = pending_async_spills_.begin();
    while (it != pending_async_spills_.end()) {
        bool done = false;
        auto lit = layers_.find(it->il);
        if (lit == layers_.end() || it->slot >= total_pages_) {
            done = true;
        } else {
            const auto & ls = *lit->second;
            if (ls.slot_gen[it->slot] != it->gen || ls.disk_handle[it->slot] != it->handle) {
                done = true; // slot overwritten or cleared
            } else if (spill_arena_->is_committed(it->handle)) {
                done = true; // committed to disk; staged RAM copy released by arena
            }
        }
        if (done) {
            async_inflight_bytes_ = (async_inflight_bytes_ >= it->blob_bytes)
                ? (async_inflight_bytes_ - it->blob_bytes) : 0ULL;
            it = pending_async_spills_.erase(it);
        } else {
            ++it;
        }
    }
}

std::uint64_t KvB3ColdPageStore::effective_staging_cap_locked() const noexcept {
    // Retain space for at least one full encoded layer-page record so eviction can always commit.
    std::uint64_t max_rec = 64ULL << 10;
    for (const auto & kv : layers_) {
        const auto & ls = *kv.second;
        const std::uint64_t lp_rec =
            static_cast<std::uint64_t>(ls.k_page_bytes + ls.v_page_bytes) + kKvB3ColdDiskRecordOverheadBytes;
        if (lp_rec > max_rec) {
            max_rec = lp_rec;
        }
    }
    const std::uint64_t base = (staging_cap_bytes_ > 0ULL)
        ? staging_cap_bytes_
        : std::min<std::uint64_t>(ram_cap_bytes_ / 4ULL, 8ULL << 20);
    return std::max<std::uint64_t>(max_rec, base);
}

void KvB3ColdPageStore::proactive_async_spill_locked(std::int32_t protect_il, std::uint32_t protect_slot) const {
    if (!spill_arena_ || !spill_arena_->enabled() || ram_cap_bytes_ == 0ULL || resident_fifo_.empty()) {
        return;
    }
    reap_committed_async_locked();
    const std::uint64_t soft_watermark = (ram_cap_bytes_ * 3ULL) / 4ULL;
    if (resident_ram_bytes_ < soft_watermark) {
        return;
    }
    // Bound combined staged + in-flight + O_DIRECT aligned bounce workspace to the planner staging cap.
    const std::uint64_t async_budget = effective_staging_cap_locked();
    const auto arena_st0 = spill_arena_->stats();
    const std::uint64_t direct_reserve = arena_st0.live_direct_bounce_bytes;
    std::uint64_t cur_staged_live = std::max<std::uint64_t>(
        async_inflight_bytes_, arena_st0.live_staged_bytes + arena_st0.live_in_flight_bytes) + direct_reserve;
    if (cur_staged_live >= async_budget) {
        return;
    }

    constexpr std::size_t kMaxProactivePerCall = 16;
    constexpr std::size_t kMinBurstPages = 8;
    const std::uint64_t high_watermark = (ram_cap_bytes_ * 7ULL) / 8ULL;

    std::vector<std::pair<std::int32_t, std::uint32_t>> candidates;
    candidates.reserve(kMaxProactivePerCall);
    for (const auto & [cand_il, cand_slot] : resident_fifo_) {
        if (candidates.size() >= kMaxProactivePerCall) {
            break;
        }
        if (cand_il == protect_il && cand_slot == protect_slot) {
            continue;
        }
        auto it = layers_.find(cand_il);
        if (it == layers_.end() || cand_slot >= total_pages_) {
            continue;
        }
        const auto & ls = *it->second;
        if (!ls.valid[cand_slot] || !ls.in_ram[cand_slot] || ls.disk_handle[cand_slot] != 0) {
            continue;
        }
        candidates.emplace_back(cand_il, cand_slot);
    }
    // Wait until a full burst of >= 8 pages is ready (unless near hard cap) so writer_loop
    // coalesces multiple cold pages into a single contiguous pwritev instead of 1-page writes.
    if (candidates.empty() || (candidates.size() < kMinBurstPages && resident_ram_bytes_ < high_watermark)) {
        return;
    }

    for (const auto & [cand_il, cand_slot] : candidates) {
        if (cur_staged_live >= async_budget) {
            break;
        }
        auto it = layers_.find(cand_il);
        if (it == layers_.end() || cand_slot >= total_pages_) {
            continue;
        }
        auto & ls = *it->second;
        if (!ls.valid[cand_slot] || !ls.in_ram[cand_slot] || ls.disk_handle[cand_slot] != 0) {
            continue;
        }
        std::vector<std::uint8_t> blob;
        if (!serialize_slot_blob_impl(ls, k_bits_, v_bits_, page_tokens_, cand_slot, blob)) {
            continue;
        }
        const std::uint64_t blob_bytes = blob.size();
        const std::uint64_t gen = ls.slot_gen[cand_slot];
        std::string compat_key = "g" + std::to_string(gen);
        const std::uint64_t rec_ram_bytes =
            blob_bytes + 2ULL * sizeof(std::int32_t) + compat_key.size();
        // Refresh live arena counter right before submit to stay strictly within staging cap
        // (including KvSegmentedRecord struct overhead and O_DIRECT aligned bounce reserve).
        const auto ast_now = spill_arena_->stats();
        const std::uint64_t live_now =
            ast_now.live_staged_bytes + ast_now.live_in_flight_bytes + ast_now.live_direct_bounce_bytes;
        cur_staged_live = std::max<std::uint64_t>(cur_staged_live, live_now);
        const std::uint64_t full_rec_ram = rec_ram_bytes + sizeof(KvSegmentedRecord);
        if (cur_staged_live + full_rec_ram > async_budget) {
            break; // whole record would breach staging cap; rely on synchronous flush if needed
        }
        KvSegmentedRecord rec;
        rec.token_ids = { static_cast<std::int32_t>(cand_il), static_cast<std::int32_t>(cand_slot) };
        rec.compat_key = std::move(compat_key);
        rec.kv_namespace = KvNamespace::approx_b2;
        rec.eviction_class = EvictionClass::pinned_live;
        rec.main_data = std::move(blob);
        const std::uint64_t handle = spill_arena_->submit(std::move(rec));
        if (handle == 0) {
            break; // arena staging/disk pressure — stop proactive submit cleanly
        }
        ls.disk_handle[cand_slot] = handle;
        async_inflight_bytes_ += rec_ram_bytes;
        cur_staged_live += rec_ram_bytes;
        pending_async_spills_.push_back(PendingAsyncSpill{ cand_il, cand_slot, handle, gen, rec_ram_bytes });
        serialized_bytes_total_.fetch_add(blob_bytes, std::memory_order_relaxed);
        async_writebacks_submitted_.fetch_add(1u, std::memory_order_relaxed);
    }
}

void KvB3ColdPageStore::evict_to_disk_down_to_locked(std::uint64_t target_cap_bytes,
                                                     std::int32_t protect_il,
                                                     std::uint32_t protect_slot) const {
    if (!spill_arena_ || !spill_arena_->enabled() || ram_cap_bytes_ == 0) {
        return;
    }
    reap_committed_async_locked();

    auto release_ram_copy = [&](LayerStore & ls, std::uint32_t slot, bool counted_async_or_reuse) {
        const std::uint64_t freed = ls.k_pages[slot].size() + ls.v_pages[slot].size();
        std::vector<std::uint8_t>().swap(ls.k_pages[slot]);
        std::vector<std::uint8_t>().swap(ls.v_pages[slot]);
        ls.in_ram[slot] = 0u;
        resident_ram_bytes_ = (resident_ram_bytes_ > freed) ? (resident_ram_bytes_ - freed) : 0ULL;
        disk_spilled_pages_.fetch_add(1u, std::memory_order_relaxed);
        if (counted_async_or_reuse) {
            if (ls.disk_committed_once[slot]) {
                disk_copy_reused_evictions_.fetch_add(1u, std::memory_order_relaxed);
            } else {
                ls.disk_committed_once[slot] = 1u;
                async_evictions_zero_wait_.fetch_add(1u, std::memory_order_relaxed);
            }
        } else {
            ls.disk_committed_once[slot] = 1u;
        }
    };

    // Pass 0 (zero-I/O fast pass): release any resident RAM copies that ALREADY have a committed
    // disk copy before attempting any sync disk writeback. This ensures sequential reloads under a
    // full disk never accumulate duplicate RAM copies behind uncommitted FIFO heads.
    if (resident_ram_bytes_ > target_cap_bytes && !resident_fifo_.empty()) {
        std::size_t scan = resident_fifo_.size();
        while (resident_ram_bytes_ > target_cap_bytes && scan-- > 0 && !resident_fifo_.empty()) {
            const auto [ev_il, ev_slot] = resident_fifo_.front();
            resident_fifo_.pop_front();
            auto it = layers_.find(ev_il);
            if (it == layers_.end() || ev_slot >= total_pages_) {
                continue;
            }
            auto & ls = *it->second;
            ls.in_fifo[ev_slot] = 0u;
            if (!ls.valid[ev_slot] || !ls.in_ram[ev_slot]) {
                continue;
            }
            if (!(ev_il == protect_il && ev_slot == protect_slot) &&
                ls.disk_handle[ev_slot] != 0 &&
                spill_arena_->is_committed(ls.disk_handle[ev_slot])) {
                release_ram_copy(ls, ev_slot, /*counted_async_or_reuse=*/true);
                continue;
            }
            ls.in_fifo[ev_slot] = 1u;
            resident_fifo_.emplace_back(ev_il, ev_slot);
        }
    }

    bool hit_disk_full = false;
    std::size_t attempts = resident_fifo_.size();
    while (resident_ram_bytes_ > target_cap_bytes && !resident_fifo_.empty() && attempts-- > 0) {
        const auto [ev_il, ev_slot] = resident_fifo_.front();
        resident_fifo_.pop_front();
        auto it = layers_.find(ev_il);
        if (it == layers_.end() || ev_slot >= total_pages_) {
            continue;
        }
        auto & ls = *it->second;
        ls.in_fifo[ev_slot] = 0u;
        if (ev_il == protect_il && ev_slot == protect_slot) {
            if (ls.valid[ev_slot] && ls.in_ram[ev_slot]) {
                ls.in_fifo[ev_slot] = 1u;
                resident_fifo_.emplace_back(ev_il, ev_slot);
            }
            continue;
        }
        if (!ls.valid[ev_slot] || !ls.in_ram[ev_slot]) {
            continue;
        }

        // Fast path (Opt 1a reuse OR Opt 1b already-committed async writeback): 0 sync stall!
        if (ls.disk_handle[ev_slot] != 0 && spill_arena_->is_committed(ls.disk_handle[ev_slot])) {
            release_ram_copy(ls, ev_slot, /*counted_async_or_reuse=*/true);
            continue;
        }

        // Coalesced sync fallback: gather a small batch of uncommitted victims so ONE flush_sync
        // commits multiple pages together instead of flushing 1 page at a time.
        struct SyncVictim {
            std::int32_t  il = 0;
            std::uint32_t slot = 0;
            std::uint64_t handle = 0;
            std::uint64_t gen = 0;
            bool          newly_submitted = false;
        };
        std::vector<SyncVictim> batch;
        batch.reserve(16);
        const std::uint64_t sync_staging_cap = effective_staging_cap_locked();

        auto try_stage_victim = [&](std::int32_t vil, std::uint32_t vslot) -> bool {
            auto vit = layers_.find(vil);
            if (vit == layers_.end() || vslot >= total_pages_) {
                return false;
            }
            auto & vls = *vit->second;
            if (!vls.valid[vslot] || !vls.in_ram[vslot]) {
                return false;
            }
            if (vls.disk_handle[vslot] != 0) {
                if (spill_arena_->is_committed(vls.disk_handle[vslot])) {
                    release_ram_copy(vls, vslot, /*counted_async_or_reuse=*/true);
                    return true;
                }
                batch.push_back(SyncVictim{ vil, vslot, vls.disk_handle[vslot], vls.slot_gen[vslot], false });
                return true;
            }
            std::vector<std::uint8_t> blob;
            if (!serialize_slot_blob_impl(vls, k_bits_, v_bits_, page_tokens_, vslot, blob)) {
                vls.in_fifo[vslot] = 1u;
                resident_fifo_.emplace_back(vil, vslot);
                return false;
            }
            const std::uint64_t blob_bytes = blob.size();
            const std::uint64_t gen = vls.slot_gen[vslot];
            std::string compat_key = "g" + std::to_string(gen);
            const std::uint64_t rec_ram_bytes =
                blob_bytes + 2ULL * sizeof(std::int32_t) + compat_key.size();
            const auto ast_now = spill_arena_->stats();
            const std::uint64_t arena_live = ast_now.live_staged_bytes + ast_now.live_in_flight_bytes;
            if (arena_live + rec_ram_bytes > sync_staging_cap) {
                if (!batch.empty()) {
                    // Flush current coalesced batch before staging more victims so staged+in_flight stays bounded.
                    vls.in_fifo[vslot] = 1u;
                    resident_fifo_.emplace_front(vil, vslot);
                    return false;
                }
                if (arena_live > 0ULL) {
                    const auto t_pre = std::chrono::steady_clock::now();
                    spill_arena_->flush_sync();
                    evict_sync_wait_ms_ += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_pre).count();
                    sync_evict_flushes_.fetch_add(1u, std::memory_order_relaxed);
                    reap_committed_async_locked();
                }
            }
            KvSegmentedRecord rec;
            rec.token_ids = { static_cast<std::int32_t>(vil), static_cast<std::int32_t>(vslot) };
            rec.compat_key = std::move(compat_key);
            rec.kv_namespace = KvNamespace::approx_b2;
            rec.eviction_class = EvictionClass::pinned_live;
            rec.main_data = std::move(blob);
            const std::uint64_t handle = spill_arena_->submit(std::move(rec));
            if (handle == 0) {
                // ENOSPC / pressure: pinned_live MUST stay in RAM (never drop!)
                vls.in_fifo[vslot] = 1u;
                resident_fifo_.emplace_back(vil, vslot);
                return false;
            }
            vls.disk_handle[vslot] = handle;
            serialized_bytes_total_.fetch_add(blob_bytes, std::memory_order_relaxed);
            batch.push_back(SyncVictim{ vil, vslot, handle, gen, true });
            return true;
        };

        if (!try_stage_victim(ev_il, ev_slot)) {
            hit_disk_full = true;
            break;
        }
        // Pull up to 15 additional uncommitted oldest victims so they coalesce into one pwritev!
        constexpr std::size_t kSyncBatchMax = 16;
        std::uint64_t est_freed = ls.k_pages[ev_slot].size() + ls.v_pages[ev_slot].size();
        const std::uint64_t excess = (resident_ram_bytes_ > target_cap_bytes) ? (resident_ram_bytes_ - target_cap_bytes) : 0ULL;
        const std::uint64_t target_free = excess + (ram_cap_bytes_ / 8ULL);
        while (batch.size() < kSyncBatchMax && est_freed < target_free && !resident_fifo_.empty() && attempts > 0) {
            const auto [nil, nslot] = resident_fifo_.front();
            if (nil == protect_il && nslot == protect_slot) {
                break;
            }
            resident_fifo_.pop_front();
            --attempts;
            auto nit = layers_.find(nil);
            if (nit == layers_.end() || nslot >= total_pages_) {
                continue;
            }
            auto & nls = *nit->second;
            nls.in_fifo[nslot] = 0u;
            if (!nls.valid[nslot] || !nls.in_ram[nslot]) {
                continue;
            }
            const std::uint64_t sz = nls.k_pages[nslot].size() + nls.v_pages[nslot].size();
            if (!try_stage_victim(nil, nslot)) {
                break;
            }
            est_freed += sz;
        }

        if (batch.empty()) {
            continue;
        }

        const auto t_flush = std::chrono::steady_clock::now();
        spill_arena_->flush_sync();
        evict_sync_wait_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_flush).count();
        sync_evict_flushes_.fetch_add(1u, std::memory_order_relaxed);
        reap_committed_async_locked();

        bool any_failed = false;
        for (const auto & v : batch) {
            auto vit = layers_.find(v.il);
            if (vit == layers_.end() || v.slot >= total_pages_) {
                continue;
            }
            auto & vls = *vit->second;
            if (vls.slot_gen[v.slot] != v.gen || vls.disk_handle[v.slot] != v.handle) {
                continue;
            }
            if (!spill_arena_->is_committed(v.handle)) {
                spill_arena_->unpin_and_erase(v.handle);
                vls.disk_handle[v.slot] = 0;
                vls.in_fifo[v.slot] = 1u;
                resident_fifo_.emplace_back(v.il, v.slot);
                any_failed = true;
                continue;
            }
            release_ram_copy(vls, v.slot, /*counted_async_or_reuse=*/false);
        }
        if (any_failed) {
            hit_disk_full = true;
            break; // full disk / I/O error: keep pinned_live in RAM without spinning
        }
    }

    // Proactively start async writebacks for the next oldest pages before RAM cap is hit again
    // (skip when disk just proved full so doomed uncommitted copies do not linger in staging).
    if (!hit_disk_full) {
        proactive_async_spill_locked(protect_il, protect_slot);
    }
}

void KvB3ColdPageStore::evict_to_disk_if_needed_locked(std::int32_t protect_il, std::uint32_t protect_slot) const {
    evict_to_disk_down_to_locked(ram_cap_bytes_, protect_il, protect_slot);
}

bool KvB3ColdPageStore::ensure_ram_headroom_for_store_locked(std::uint64_t additional_bytes,
                                                             std::int32_t protect_il,
                                                             std::uint32_t protect_slot) const {
    if (!spill_arena_ || !spill_arena_->enabled() || ram_cap_bytes_ == 0 || additional_bytes == 0) {
        return true;
    }
    const std::uint64_t target_cap = (ram_cap_bytes_ >= additional_bytes)
        ? (ram_cap_bytes_ - additional_bytes)
        : 0ULL;
    if (resident_ram_bytes_ > target_cap) {
        evict_to_disk_down_to_locked(target_cap, protect_il, protect_slot);
    }
    return resident_ram_bytes_ <= target_cap;
}

bool KvB3ColdPageStore::commit_spill_through_locked(LayerStore & ls,
                                                    std::int32_t il,
                                                    std::uint32_t cold_slot,
                                                    const std::uint8_t * new_k_ptr,
                                                    std::size_t new_k_len,
                                                    const std::uint8_t * new_v_ptr,
                                                    std::size_t new_v_len) {
    if (!spill_arena_ || !spill_arena_->enabled() || ram_cap_bytes_ == 0ULL) {
        return false;
    }
    const std::uint64_t prev_ram = ls.in_ram[cold_slot]
        ? (ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size())
        : 0ULL;
    if (resident_ram_bytes_ > prev_ram) {
        evict_to_disk_down_to_locked(prev_ram, il, cold_slot);
    }
    if (resident_ram_bytes_ > prev_ram) {
        return false;
    }

    std::vector<std::uint8_t> blob;
    if (!serialize_raw_blob_impl(ls, k_bits_, v_bits_, page_tokens_,
                                 new_k_ptr, new_k_len, new_v_ptr, new_v_len, blob)) {
        return false;
    }
    const std::uint64_t blob_bytes = blob.size();
    const std::uint64_t next_gen = ls.slot_gen[cold_slot] + 1ULL;
    std::string compat_key = "g" + std::to_string(next_gen);
    const std::uint64_t rec_ram_bytes =
        blob_bytes + 2ULL * sizeof(std::int32_t) + compat_key.size();

    const std::uint64_t sync_staging_cap = effective_staging_cap_locked();
    const auto ast_now = spill_arena_->stats();
    const std::uint64_t arena_live = ast_now.live_staged_bytes + ast_now.live_in_flight_bytes;
    if (arena_live > 0ULL && arena_live + rec_ram_bytes > sync_staging_cap) {
        const auto t_pre = std::chrono::steady_clock::now();
        spill_arena_->flush_sync();
        evict_sync_wait_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pre).count();
        sync_evict_flushes_.fetch_add(1u, std::memory_order_relaxed);
        reap_committed_async_locked();
    }

    KvSegmentedRecord rec;
    rec.token_ids = { static_cast<std::int32_t>(il), static_cast<std::int32_t>(cold_slot) };
    rec.compat_key = std::move(compat_key);
    rec.kv_namespace = KvNamespace::approx_b2;
    rec.eviction_class = EvictionClass::pinned_live;
    rec.main_data = std::move(blob);

    // Transactional commit-before-swap: keep any existing valid disk_handle / RAM copy
    // completely intact until the replacement generation commits to disk.
    const std::uint64_t new_handle = spill_arena_->submit(std::move(rec));
    if (new_handle == 0) {
        return false;
    }
    const auto t_flush = std::chrono::steady_clock::now();
    spill_arena_->flush_sync();
    evict_sync_wait_ms_ += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_flush).count();
    sync_evict_flushes_.fetch_add(1u, std::memory_order_relaxed);

    if (!spill_arena_->is_committed(new_handle)) {
        spill_arena_->unpin_and_erase(new_handle);
        reap_committed_async_locked();
        return false;
    }

    const std::uint64_t old_handle = ls.disk_handle[cold_slot];
    if (ls.in_ram[cold_slot]) {
        const std::uint64_t sz = ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size();
        resident_ram_bytes_ = (resident_ram_bytes_ > sz) ? (resident_ram_bytes_ - sz) : 0ULL;
        std::vector<std::uint8_t>().swap(ls.k_pages[cold_slot]);
        std::vector<std::uint8_t>().swap(ls.v_pages[cold_slot]);
        ls.in_ram[cold_slot] = 0u;
    }
    ls.disk_handle[cold_slot] = new_handle;
    ls.disk_committed_once[cold_slot] = 1u;
    ls.valid[cold_slot] = 1u;
    ls.slot_gen[cold_slot] = next_gen;
    invalidate_host_warm_slot_locked(ls, cold_slot);
    reap_committed_async_locked();
    serialized_bytes_total_.fetch_add(blob_bytes, std::memory_order_relaxed);
    disk_spilled_pages_.fetch_add(1u, std::memory_order_relaxed);

    if (old_handle != 0 && old_handle != new_handle) {
        spill_arena_->unpin_and_erase(old_handle);
    }
    return true;
}

bool KvB3ColdPageStore::ensure_slot_in_ram_locked(LayerStore & ls,
                                                  std::uint32_t slot,
                                                  bool * was_reloaded_out) const {
    if (was_reloaded_out) {
        *was_reloaded_out = false;
    }
    if (slot >= total_pages_ || !ls.valid[slot]) {
        return false;
    }
    if (ls.in_ram[slot]) {
        return true;
    }
    const std::uint64_t handle = ls.disk_handle[slot];
    if (handle == 0 || !spill_arena_ || !spill_arena_->enabled()) {
        return false;
    }
    KvSegmentedRecord rec;
    bool from_ram = false;
    if (!spill_arena_->restore(handle, rec, &from_ram, /*consume_ephemeral=*/false)) {
        return false;
    }
    if (!parse_slot_blob_impl(ls, k_bits_, v_bits_, page_tokens_, slot,
                              rec.main_data.data(), rec.main_data.size())) {
        return false;
    }
    ls.in_ram[slot] = 1u;
    const std::uint64_t page_bytes = ls.k_pages[slot].size() + ls.v_pages[slot].size();
    resident_ram_bytes_ += page_bytes;
    if (page_bytes > peak_reload_workspace_bytes_) {
        peak_reload_workspace_bytes_ = page_bytes;
    }
    enqueue_fifo_if_spilling_locked(ls, slot);
    disk_reloads_total_.fetch_add(1u, std::memory_order_relaxed);
    if (was_reloaded_out) {
        *was_reloaded_out = true;
    }
    // P1-6: Enforce cold-page RAM budget on disk reload while protecting the currently decoded page.
    evict_to_disk_if_needed_locked(ls.il, slot);
    return true;
}

void KvB3ColdPageStore::release_over_cap_reload_locked(LayerStore & ls,
                                                       std::uint32_t slot,
                                                       bool was_reloaded) const {
    if (!spill_arena_ || !spill_arena_->enabled() || ram_cap_bytes_ == 0ULL) {
        return;
    }
    if (resident_ram_bytes_ <= ram_cap_bytes_) {
        return;
    }
    if (slot >= total_pages_ || !ls.in_ram[slot] || ls.disk_handle[slot] == 0ULL) {
        return;
    }
    // A2: Authoritative copy MUST be committed on disk before releasing the transient RAM buffer!
    if (!spill_arena_->is_committed(ls.disk_handle[slot])) {
        return;
    }
    // Drop the transient over-cap RAM buffer immediately after decode/read completes so
    // resident_ram_bytes_ <= ram_cap_bytes_ holds on return.
    const std::uint64_t sz = ls.k_pages[slot].size() + ls.v_pages[slot].size();
    resident_ram_bytes_ = (resident_ram_bytes_ > sz) ? (resident_ram_bytes_ - sz) : 0ULL;
    std::vector<std::uint8_t>().swap(ls.k_pages[slot]);
    std::vector<std::uint8_t>().swap(ls.v_pages[slot]);
    ls.in_ram[slot] = 0u;
    // Remove matching FIFO tail entry pushed during reload so resident_fifo_ stays clean.
    if (ls.in_fifo[slot] && !resident_fifo_.empty() &&
        resident_fifo_.back().first == ls.il && resident_fifo_.back().second == slot) {
        resident_fifo_.pop_back();
        ls.in_fifo[slot] = 0u;
    }
    if (was_reloaded) {
        reload_transient_drops_.fetch_add(1u, std::memory_order_relaxed);
    }
}

bool KvB3ColdPageStore::encode_page_offlock(std::int32_t il,
                                            const float * k_f32,
                                            const float * v_f32,
                                            EncodedPage & out) const {
    if (!k_f32) {
        return false;
    }
    KvB3QuantSpec k_spec {};
    KvB3QuantSpec v_spec {};
    std::uint32_t n_embd_k = 0;
    std::uint32_t n_embd_v = 0;
    std::size_t k_page_bytes = 0;
    std::size_t v_page_bytes = 0;
    {
        std::shared_lock<std::shared_mutex> slock(mu_);
        auto it = layers_.find(il);
        if (it == layers_.end()) {
            return false;
        }
        const auto & ls = *it->second;
        k_spec = ls.k_spec;
        v_spec = ls.v_spec;
        n_embd_k = ls.n_embd_k_gqa;
        n_embd_v = ls.n_embd_v_gqa;
        k_page_bytes = ls.k_page_bytes;
        v_page_bytes = ls.v_page_bytes;
    }
    out.k_bytes.resize(k_page_bytes);
    kv_b3_encode_rows(k_f32, page_tokens_, n_embd_k, k_spec, out.k_bytes.data());
    if (v_f32 && v_page_bytes > 0) {
        out.v_bytes.resize(v_page_bytes);
        kv_b3_encode_rows(v_f32, page_tokens_, n_embd_v, v_spec, out.v_bytes.data());
        out.has_v = true;
    } else {
        out.v_bytes.clear();
        out.has_v = false;
    }
    return true;
}

bool KvB3ColdPageStore::commit_preencoded_page(std::int32_t il,
                                               std::uint32_t cold_slot,
                                               EncodedPage && encoded) {
    if (cold_slot >= total_pages_) {
        return false;
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end()) {
        return false;
    }
    auto & ls = *it->second;
    if (encoded.k_bytes.size() != ls.k_page_bytes) {
        return false;
    }
    if (encoded.has_v && ls.v_page_bytes > 0 && encoded.v_bytes.size() != ls.v_page_bytes) {
        return false;
    }
    const std::uint64_t new_bytes = encoded.k_bytes.size() +
        ((encoded.has_v && ls.v_page_bytes > 0) ? encoded.v_bytes.size() : 0ULL);
    const std::uint64_t prev_ram = ls.in_ram[cold_slot]
        ? (ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size())
        : 0ULL;
    const bool spill_active = (spill_arena_ && spill_arena_->enabled() && ram_cap_bytes_ > 0ULL);
    const bool spill_through = spill_active && (new_bytes > ram_cap_bytes_);
    // Enforce bounded cold-page RAM budget BEFORE admitting a new page. If both RAM cap
    // and disk arena are full, reject admission while leaving all previously accepted pages intact.
    if (spill_through) {
        const std::uint8_t * new_v_ptr = (encoded.has_v && ls.v_page_bytes > 0) ? encoded.v_bytes.data() : nullptr;
        const std::size_t new_v_len = (encoded.has_v && ls.v_page_bytes > 0) ? encoded.v_bytes.size() : 0u;
        return commit_spill_through_locked(
            ls, il, cold_slot,
            encoded.k_bytes.data(), encoded.k_bytes.size(),
            new_v_ptr, new_v_len);
    }
    const std::uint64_t additional = (new_bytes > prev_ram) ? (new_bytes - prev_ram) : 0ULL;
    if (!ensure_ram_headroom_for_store_locked(additional, il, cold_slot)) {
        return false;
    }
    if (ls.in_ram[cold_slot]) {
        const std::uint64_t prev = ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size();
        resident_ram_bytes_ = (resident_ram_bytes_ > prev) ? (resident_ram_bytes_ - prev) : 0ULL;
    }
    if (ls.disk_handle[cold_slot] != 0 && spill_arena_) {
        spill_arena_->unpin_and_erase(ls.disk_handle[cold_slot]);
        ls.disk_handle[cold_slot] = 0;
    }
    ls.disk_committed_once[cold_slot] = 0u;
    ls.slot_gen[cold_slot] += 1ULL;
    reap_committed_async_locked();

    ls.k_pages[cold_slot] = std::move(encoded.k_bytes);
    if (encoded.has_v && ls.v_page_bytes > 0) {
        ls.v_pages[cold_slot] = std::move(encoded.v_bytes);
    } else {
        std::vector<std::uint8_t>().swap(ls.v_pages[cold_slot]);
    }
    ls.valid[cold_slot] = 1u;
    ls.in_ram[cold_slot] = 1u;
    invalidate_host_warm_slot_locked(ls, cold_slot);
    const std::uint64_t stored_sz = ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size();
    resident_ram_bytes_ += stored_sz;
    enqueue_fifo_if_spilling_locked(ls, cold_slot);
    evict_to_disk_if_needed_locked(il, cold_slot);
    return true;
}

bool KvB3ColdPageStore::store_page(std::int32_t il,
                                   std::uint32_t cold_slot,
                                   const float * k_f32,
                                   const float * v_f32) {
    if (cold_slot >= total_pages_ || !k_f32) {
        return false;
    }
    EncodedPage encoded;
    if (!encode_page_offlock(il, k_f32, v_f32, encoded)) {
        return false;
    }
    return commit_preencoded_page(il, cold_slot, std::move(encoded));
}

bool KvB3ColdPageStore::store_page_k(std::int32_t il,
                                     std::uint32_t cold_slot,
                                     const float * k_f32) {
    if (cold_slot >= total_pages_ || !k_f32) {
        return false;
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end()) {
        return false;
    }
    auto & ls = *it->second;
    const std::uint64_t new_k = ls.k_page_bytes;
    const std::uint64_t prev_ram = ls.in_ram[cold_slot]
        ? (ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size())
        : 0ULL;
    const bool spill_active = (spill_arena_ && spill_arena_->enabled() && ram_cap_bytes_ > 0ULL);
    const bool spill_through_k = spill_active && (new_k > ram_cap_bytes_);
    if (spill_through_k) {
        std::vector<std::uint8_t> new_k_buf(ls.k_page_bytes);
        kv_b3_encode_rows(k_f32, page_tokens_, ls.n_embd_k_gqa, ls.k_spec, new_k_buf.data());
        return commit_spill_through_locked(
            ls, il, cold_slot, new_k_buf.data(), new_k_buf.size(), nullptr, 0u);
    }
    const std::uint64_t additional = (new_k > prev_ram) ? (new_k - prev_ram) : 0ULL;
    if (!ensure_ram_headroom_for_store_locked(additional, il, cold_slot)) {
        return false;
    }
    if (ls.in_ram[cold_slot]) {
        const std::uint64_t prev = ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size();
        resident_ram_bytes_ = (resident_ram_bytes_ > prev) ? (resident_ram_bytes_ - prev) : 0ULL;
    }
    if (ls.disk_handle[cold_slot] != 0 && spill_arena_) {
        spill_arena_->unpin_and_erase(ls.disk_handle[cold_slot]);
        ls.disk_handle[cold_slot] = 0;
    }
    ls.disk_committed_once[cold_slot] = 0u;
    ls.slot_gen[cold_slot] += 1ULL;
    reap_committed_async_locked();
    ls.k_pages[cold_slot].resize(ls.k_page_bytes);
    kv_b3_encode_rows(k_f32, page_tokens_, ls.n_embd_k_gqa, ls.k_spec, ls.k_pages[cold_slot].data());
    std::vector<std::uint8_t>().swap(ls.v_pages[cold_slot]);
    ls.valid[cold_slot] = 1u;
    ls.in_ram[cold_slot] = 1u;
    invalidate_host_warm_slot_locked(ls, cold_slot);
    resident_ram_bytes_ += ls.k_pages[cold_slot].size();
    enqueue_fifo_if_spilling_locked(ls, cold_slot);
    evict_to_disk_if_needed_locked(il, cold_slot);
    return true;
}

bool KvB3ColdPageStore::store_page_v(std::int32_t il,
                                     std::uint32_t cold_slot,
                                     const float * v_f32) {
    if (cold_slot >= total_pages_) {
        return false;
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end()) {
        return false;
    }
    auto & ls = *it->second;
    if (!ls.valid[cold_slot]) {
        return false;
    }
    // If K was already evicted under extreme RAM pressure before V arrived, bring it back so blob has both K & V.
    bool k_was_reloaded = false;
    if (!ls.in_ram[cold_slot] && !ensure_slot_in_ram_locked(ls, cold_slot, &k_was_reloaded)) {
        return false;
    }
    const std::uint64_t new_v = (v_f32 && ls.v_page_bytes > 0) ? ls.v_page_bytes : 0ULL;
    const std::uint64_t cur_k = ls.k_pages[cold_slot].size();
    const std::uint64_t prev_v = ls.v_pages[cold_slot].size();
    const std::uint64_t total_page_bytes = cur_k + new_v;
    const bool spill_active = (spill_arena_ && spill_arena_->enabled() && ram_cap_bytes_ > 0ULL);
    const bool spill_through_kv = spill_active && (total_page_bytes > ram_cap_bytes_);
    if (spill_through_kv) {
        std::vector<std::uint8_t> new_v_buf;
        if (v_f32 && ls.v_page_bytes > 0) {
            new_v_buf.resize(ls.v_page_bytes);
            kv_b3_encode_rows(v_f32, page_tokens_, ls.n_embd_v_gqa, ls.v_spec, new_v_buf.data());
        }
        const bool ok = commit_spill_through_locked(
            ls, il, cold_slot,
            ls.k_pages[cold_slot].data(), ls.k_pages[cold_slot].size(),
            new_v_buf.empty() ? nullptr : new_v_buf.data(), new_v_buf.size());
        if (!ok) {
            release_over_cap_reload_locked(ls, cold_slot, k_was_reloaded);
        }
        return ok;
    }
    const std::uint64_t additional = (new_v > prev_v) ? (new_v - prev_v) : 0ULL;
    if (!ensure_ram_headroom_for_store_locked(additional, il, cold_slot)) {
        release_over_cap_reload_locked(ls, cold_slot, k_was_reloaded);
        return false;
    }
    resident_ram_bytes_ = (resident_ram_bytes_ > prev_v) ? (resident_ram_bytes_ - prev_v) : 0ULL;
    if (ls.disk_handle[cold_slot] != 0 && spill_arena_) {
        spill_arena_->unpin_and_erase(ls.disk_handle[cold_slot]);
        ls.disk_handle[cold_slot] = 0;
    }
    ls.disk_committed_once[cold_slot] = 0u;
    ls.slot_gen[cold_slot] += 1ULL;
    reap_committed_async_locked();
    if (v_f32 && ls.v_page_bytes > 0) {
        ls.v_pages[cold_slot].resize(ls.v_page_bytes);
        kv_b3_encode_rows(v_f32, page_tokens_, ls.n_embd_v_gqa, ls.v_spec, ls.v_pages[cold_slot].data());
    } else {
        std::vector<std::uint8_t>().swap(ls.v_pages[cold_slot]);
    }
    invalidate_host_warm_slot_locked(ls, cold_slot);
    resident_ram_bytes_ += ls.v_pages[cold_slot].size();
    enqueue_fifo_if_spilling_locked(ls, cold_slot);
    evict_to_disk_if_needed_locked(il, cold_slot);
    return true;
}

void KvB3ColdPageStore::decode_rows_planar_f16(const LayerGatherCtx & ctx,
                                               const std::int32_t * cold_cells,
                                               std::uint32_t n_cold_total,
                                               std::uint32_t row_begin,
                                               std::uint32_t row_end,
                                               std::uint16_t * dst_planar_f16) const {
    if (!cold_cells || !dst_planar_f16 || !ctx.layer || row_begin >= row_end) {
        return;
    }
    LayerStore & ls = *ctx.layer;
    const std::size_t embd_k = ls.n_embd_k_gqa;
    const std::size_t embd_v = ls.n_embd_v_gqa;
    std::uint16_t * const k_base = dst_planar_f16;
    std::uint16_t * const v_base = dst_planar_f16 + static_cast<std::size_t>(n_cold_total) * embd_k;
    const bool check_spill = spill_enabled_.load(std::memory_order_acquire);
    const bool use_host_warm = host_warm_enabled_.load(std::memory_order_acquire);
    const auto decode_fn = get_cpu_caps().active.decode_row_f16;

    if (use_host_warm) {
        // Route 2 Stage 2A: Exact Step-t Top-K with Cross-Layer Shared (or per-layer fallback)
        // Host F16 Exact-LRU (lock-order safe: never acquires mu_ while holding warm mutex).
        thread_local std::vector<std::uint16_t> tmp_k;
        thread_local std::vector<std::uint16_t> tmp_v;
        const bool use_shared_warm = shared_warm_active_.load(std::memory_order_acquire);
        std::uint32_t r = row_begin;
        while (r < row_end) {
            const std::int32_t cell = cold_cells[r];
            if (cell < 0) {
                std::memset(k_base + static_cast<std::size_t>(r) * embd_k, 0, embd_k * sizeof(std::uint16_t));
                if (embd_v > 0) std::memset(v_base + static_cast<std::size_t>(r) * embd_v, 0, embd_v * sizeof(std::uint16_t));
                ++r;
                continue;
            }
            const std::uint32_t slot = static_cast<std::uint32_t>(cell) / page_tokens_;
            // Coalesce contiguous rows from the same page to minimize lock acquisitions.
            std::uint32_t r_end_page = r + 1;
            while (r_end_page < row_end && cold_cells[r_end_page] >= 0 &&
                   (static_cast<std::uint32_t>(cold_cells[r_end_page]) / page_tokens_) == slot) {
                ++r_end_page;
            }
            if (slot >= total_pages_ || !ls.valid[slot]) {
                for (std::uint32_t j = r; j < r_end_page; ++j) {
                    std::memset(k_base + static_cast<std::size_t>(j) * embd_k, 0, embd_k * sizeof(std::uint16_t));
                    if (embd_v > 0) std::memset(v_base + static_cast<std::size_t>(j) * embd_v, 0, embd_v * sizeof(std::uint16_t));
                }
                r = r_end_page;
                continue;
            }

            auto copy_span = [&](const std::uint16_t * src_k_page,
                                 const std::uint16_t * src_v_page) {
                const std::uint32_t span = r_end_page - r;
                const std::uint32_t off0 = static_cast<std::uint32_t>(cold_cells[r]) % page_tokens_;
                bool contig = (span > 1u && off0 + span <= page_tokens_);
                if (contig) {
                    const std::int32_t c0 = cold_cells[r];
                    for (std::uint32_t j = 1u; j < span; ++j) {
                        if (cold_cells[r + j] != c0 + static_cast<std::int32_t>(j)) {
                            contig = false;
                            break;
                        }
                    }
                }
                if (contig) {
                    std::memcpy(k_base + static_cast<std::size_t>(r) * embd_k,
                                src_k_page + static_cast<std::size_t>(off0) * embd_k,
                                static_cast<std::size_t>(span) * embd_k * sizeof(std::uint16_t));
                    if (embd_v > 0) {
                        if (src_v_page) {
                            std::memcpy(v_base + static_cast<std::size_t>(r) * embd_v,
                                        src_v_page + static_cast<std::size_t>(off0) * embd_v,
                                        static_cast<std::size_t>(span) * embd_v * sizeof(std::uint16_t));
                        } else {
                            std::memset(v_base + static_cast<std::size_t>(r) * embd_v, 0,
                                        static_cast<std::size_t>(span) * embd_v * sizeof(std::uint16_t));
                        }
                    }
                    return;
                }
                for (std::uint32_t j = r; j < r_end_page; ++j) {
                    const std::uint32_t off = static_cast<std::uint32_t>(cold_cells[j]) % page_tokens_;
                    std::memcpy(k_base + static_cast<std::size_t>(j) * embd_k,
                                src_k_page + static_cast<std::size_t>(off) * embd_k,
                                embd_k * sizeof(std::uint16_t));
                    if (embd_v > 0) {
                        if (src_v_page) {
                            std::memcpy(v_base + static_cast<std::size_t>(j) * embd_v,
                                        src_v_page + static_cast<std::size_t>(off) * embd_v,
                                        embd_v * sizeof(std::uint16_t));
                        } else {
                            std::memset(v_base + static_cast<std::size_t>(j) * embd_v, 0, embd_v * sizeof(std::uint16_t));
                        }
                    }
                }
            };

            bool hit = false;
            if (use_shared_warm) {
                const std::uint64_t key = make_shared_warm_key(ls.il, slot);
                std::shared_lock<std::shared_mutex> slock(shared_warm_mu_);
                std::uint32_t wslot = 0u;
                if (embd_k == shared_warm_embd_k_ && embd_v == shared_warm_embd_v_ &&
                    shared_warm_lru_.lookup_and_touch_concurrent(key, wslot)) {
                    const std::uint16_t * wk_page = shared_warm_k_f16_.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_k;
                    const std::uint16_t * wv_page = (embd_v > 0 && !shared_warm_v_f16_.empty())
                        ? (shared_warm_v_f16_.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_v) : nullptr;
                    copy_span(wk_page, wv_page);
                    hit = true;
                }
            } else {
                std::shared_lock<std::shared_mutex> wlock(ls.warm_mu);
                std::uint32_t wslot = 0;
                if (ls.warm_lru.lookup_and_touch_concurrent(static_cast<std::uint64_t>(slot), wslot)) {
                    const std::uint16_t * wk_page = ls.warm_k_f16.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_k;
                    const std::uint16_t * wv_page = (embd_v > 0 && !ls.warm_v_f16.empty())
                        ? (ls.warm_v_f16.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_v) : nullptr;
                    copy_span(wk_page, wv_page);
                    hit = true;
                }
            }
            if (hit) {
                warm_hits_total_.fetch_add(1, std::memory_order_relaxed);
                r = r_end_page;
                continue;
            }

            // Miss: decode full page outside warm mutex, copy requested rows, then install into warm LRU.
            tmp_k.resize(static_cast<std::size_t>(page_tokens_) * embd_k);
            if (embd_v > 0) tmp_v.resize(static_cast<std::size_t>(page_tokens_) * embd_v);
            if (!decode_page_kv_f16(ls.il, slot, tmp_k.data(), embd_v > 0 ? tmp_v.data() : nullptr)) {
                // P1-3: Valid non-padding cold page failed decode / disk reload -> latch fail-closed error.
                decode_io_errors_.fetch_add(1u, std::memory_order_release);
                for (std::uint32_t j = r; j < r_end_page; ++j) {
                    std::memset(k_base + static_cast<std::size_t>(j) * embd_k, 0, embd_k * sizeof(std::uint16_t));
                    if (embd_v > 0) std::memset(v_base + static_cast<std::size_t>(j) * embd_v, 0, embd_v * sizeof(std::uint16_t));
                }
                r = r_end_page;
                continue;
            }
            copy_span(tmp_k.data(), embd_v > 0 ? tmp_v.data() : nullptr);
            warm_misses_total_.fetch_add(1, std::memory_order_relaxed);
            if (use_shared_warm) {
                const std::uint64_t key = make_shared_warm_key(ls.il, slot);
                std::unique_lock<std::shared_mutex> slock(shared_warm_mu_);
                if (embd_k == shared_warm_embd_k_ && embd_v == shared_warm_embd_v_) {
                    std::uint32_t wslot = 0u;
                    bool was_hit = false;
                    if (shared_warm_lru_.touch_or_allocate(key, wslot, was_hit) && !was_hit) {
                        std::memcpy(shared_warm_k_f16_.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_k,
                                    tmp_k.data(), tmp_k.size() * sizeof(std::uint16_t));
                        if (embd_v > 0 && !shared_warm_v_f16_.empty()) {
                            std::memcpy(shared_warm_v_f16_.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_v,
                                        tmp_v.data(), tmp_v.size() * sizeof(std::uint16_t));
                        }
                    }
                }
            } else {
                std::unique_lock<std::shared_mutex> wlock(ls.warm_mu);
                std::uint32_t wslot = 0;
                bool was_hit = false;
                if (ls.warm_lru.touch_or_allocate(slot, wslot, was_hit) && !was_hit) {
                    std::memcpy(ls.warm_k_f16.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_k,
                                tmp_k.data(), tmp_k.size() * sizeof(std::uint16_t));
                    if (embd_v > 0 && !ls.warm_v_f16.empty()) {
                        std::memcpy(ls.warm_v_f16.data() + static_cast<std::size_t>(wslot) * page_tokens_ * embd_v,
                                    tmp_v.data(), tmp_v.size() * sizeof(std::uint16_t));
                    }
                }
            }
            r = r_end_page;
        }
        return;
    }

    if (check_spill) {
        // Coalesce contiguous rows belonging to the same cold page under a single lock +
        // single disk reload + single over-cap release (avoids 64x reload storm per page).
        std::uint32_t r = row_begin;
        while (r < row_end) {
            const std::int32_t cell = cold_cells[r];
            if (cell < 0) {
                std::memset(k_base + static_cast<std::size_t>(r) * embd_k, 0, embd_k * sizeof(std::uint16_t));
                if (embd_v > 0) std::memset(v_base + static_cast<std::size_t>(r) * embd_v, 0, embd_v * sizeof(std::uint16_t));
                ++r;
                continue;
            }
            const std::uint32_t slot = static_cast<std::uint32_t>(cell) / page_tokens_;
            std::uint32_t r_end_page = r + 1;
            while (r_end_page < row_end && cold_cells[r_end_page] >= 0 &&
                   (static_cast<std::uint32_t>(cold_cells[r_end_page]) / page_tokens_) == slot) {
                ++r_end_page;
            }
            if (slot >= total_pages_) {
                for (std::uint32_t j = r; j < r_end_page; ++j) {
                    std::memset(k_base + static_cast<std::size_t>(j) * embd_k, 0, embd_k * sizeof(std::uint16_t));
                    if (embd_v > 0) std::memset(v_base + static_cast<std::size_t>(j) * embd_v, 0, embd_v * sizeof(std::uint16_t));
                }
                r = r_end_page;
                continue;
            }
            thread_local std::vector<std::uint8_t> tl_k;
            thread_local std::vector<std::uint8_t> tl_v;
            KvSegmentedRecord disk_rec;
            const std::uint8_t * k_ptr = nullptr;
            const std::uint8_t * v_ptr = nullptr;
            bool invalid = false;
            if (!load_slot_encoded_offlock(ls, slot, embd_v > 0, tl_k, tl_v, disk_rec, k_ptr, v_ptr, invalid)) {
                if (!invalid) {
                    // P1-3: Valid non-padding cold page failed disk reload -> latch fail-closed error.
                    decode_io_errors_.fetch_add(1u, std::memory_order_release);
                }
                for (std::uint32_t j = r; j < r_end_page; ++j) {
                    std::memset(k_base + static_cast<std::size_t>(j) * embd_k, 0, embd_k * sizeof(std::uint16_t));
                    if (embd_v > 0) std::memset(v_base + static_cast<std::size_t>(j) * embd_v, 0, embd_v * sizeof(std::uint16_t));
                }
                r = r_end_page;
                continue;
            }
            for (std::uint32_t j = r; j < r_end_page; ++j) {
                const std::uint32_t off = static_cast<std::uint32_t>(cold_cells[j]) % page_tokens_;
                std::uint16_t * out_k = k_base + static_cast<std::size_t>(j) * embd_k;
                std::uint16_t * out_v = v_base + static_cast<std::size_t>(j) * embd_v;
                decode_fn(
                    k_ptr + static_cast<std::size_t>(off) * ls.k_row_bytes,
                    ls.n_embd_k_gqa, ls.k_spec, out_k);
                if (embd_v > 0 && v_ptr) {
                    decode_fn(
                        v_ptr + static_cast<std::size_t>(off) * ls.v_row_bytes,
                        ls.n_embd_v_gqa, ls.v_spec, out_v);
                } else if (embd_v > 0) {
                    std::memset(out_v, 0, embd_v * sizeof(std::uint16_t));
                }
            }
            r = r_end_page;
        }
        decoded_rows_total_.fetch_add(row_end - row_begin, std::memory_order_relaxed);
        return;
    }

    std::shared_lock<std::shared_mutex> slock(mu_);
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        std::uint16_t * out_k = k_base + static_cast<std::size_t>(r) * embd_k;
        std::uint16_t * out_v = v_base + static_cast<std::size_t>(r) * embd_v;
        const std::int32_t cell = cold_cells[r];
        if (cell < 0) {
            std::memset(out_k, 0, embd_k * sizeof(std::uint16_t));
            if (embd_v > 0) std::memset(out_v, 0, embd_v * sizeof(std::uint16_t));
            continue;
        }
        const std::uint32_t slot = static_cast<std::uint32_t>(cell) / page_tokens_;
        const std::uint32_t off  = static_cast<std::uint32_t>(cell) % page_tokens_;
        if (slot >= total_pages_ || !ls.valid[slot] || !ls.in_ram[slot] ||
            ls.k_pages[slot].size() < static_cast<std::size_t>(page_tokens_) * ls.k_row_bytes) {
            std::memset(out_k, 0, embd_k * sizeof(std::uint16_t));
            if (embd_v > 0) std::memset(out_v, 0, embd_v * sizeof(std::uint16_t));
            continue;
        }
        // Fast lock-free path (default RAM-only M3-2)
        decode_fn(
            ls.k_pages[slot].data() + static_cast<std::size_t>(off) * ls.k_row_bytes,
            ls.n_embd_k_gqa, ls.k_spec, out_k);
        if (embd_v > 0 && ls.v_pages[slot].size() >= static_cast<std::size_t>(page_tokens_) * ls.v_row_bytes) {
            decode_fn(
                ls.v_pages[slot].data() + static_cast<std::size_t>(off) * ls.v_row_bytes,
                ls.n_embd_v_gqa, ls.v_spec, out_v);
        } else if (embd_v > 0) {
            std::memset(out_v, 0, embd_v * sizeof(std::uint16_t));
        }
    }
    decoded_rows_total_.fetch_add(row_end - row_begin, std::memory_order_relaxed);
}

void KvB3ColdPageStore::decode_rows_interleaved_f16(std::int32_t il,
                                                    const std::int32_t * cold_cells,
                                                    std::uint32_t row_begin,
                                                    std::uint32_t row_end,
                                                    std::uint16_t * dst_f16_interleaved) const {
    if (!cold_cells || !dst_f16_interleaved || row_begin >= row_end) {
        return;
    }
    LayerStore * ls_ptr = nullptr;
    {
        std::shared_lock<std::shared_mutex> lock(mu_);
        auto it = layers_.find(il);
        if (it == layers_.end()) {
            return;
        }
        ls_ptr = it->second.get();
    }
    LayerStore & ls = *ls_ptr;
    const std::size_t row_stride = static_cast<std::size_t>(ls.n_embd_k_gqa) + ls.n_embd_v_gqa;
    const bool check_spill = spill_enabled_.load(std::memory_order_acquire);

    if (check_spill) {
        // Coalesce contiguous rows belonging to the same cold page; off-lock disk reload & SIMD decode.
        std::uint32_t r = row_begin;
        while (r < row_end) {
            const std::int32_t cell = cold_cells[r];
            if (cell < 0) {
                std::memset(dst_f16_interleaved + static_cast<std::size_t>(r) * row_stride,
                            0, row_stride * sizeof(std::uint16_t));
                ++r;
                continue;
            }
            const std::uint32_t slot = static_cast<std::uint32_t>(cell) / page_tokens_;
            std::uint32_t r_end_page = r + 1;
            while (r_end_page < row_end && cold_cells[r_end_page] >= 0 &&
                   (static_cast<std::uint32_t>(cold_cells[r_end_page]) / page_tokens_) == slot) {
                ++r_end_page;
            }
            if (slot >= total_pages_) {
                for (std::uint32_t j = r; j < r_end_page; ++j) {
                    std::memset(dst_f16_interleaved + static_cast<std::size_t>(j) * row_stride,
                                0, row_stride * sizeof(std::uint16_t));
                }
                r = r_end_page;
                continue;
            }
            thread_local std::vector<std::uint8_t> tl_k;
            thread_local std::vector<std::uint8_t> tl_v;
            KvSegmentedRecord disk_rec;
            const std::uint8_t * k_ptr = nullptr;
            const std::uint8_t * v_ptr = nullptr;
            bool invalid = false;
            if (!load_slot_encoded_offlock(ls, slot, ls.n_embd_v_gqa > 0, tl_k, tl_v, disk_rec, k_ptr, v_ptr, invalid)) {
                if (!invalid) {
                    // P1-3: Valid non-padding cold page failed disk reload -> latch fail-closed error.
                    decode_io_errors_.fetch_add(1u, std::memory_order_release);
                }
                for (std::uint32_t j = r; j < r_end_page; ++j) {
                    std::memset(dst_f16_interleaved + static_cast<std::size_t>(j) * row_stride,
                                0, row_stride * sizeof(std::uint16_t));
                }
                r = r_end_page;
                continue;
            }
            for (std::uint32_t j = r; j < r_end_page; ++j) {
                const std::uint32_t off = static_cast<std::uint32_t>(cold_cells[j]) % page_tokens_;
                std::uint16_t * out_k = dst_f16_interleaved + static_cast<std::size_t>(j) * row_stride;
                std::uint16_t * out_v = out_k + ls.n_embd_k_gqa;
                kv_b3_decode_row_to_f16(
                    k_ptr + static_cast<std::size_t>(off) * ls.k_row_bytes,
                    ls.n_embd_k_gqa, ls.k_spec, out_k);
                if (ls.n_embd_v_gqa > 0 && v_ptr) {
                    kv_b3_decode_row_to_f16(
                        v_ptr + static_cast<std::size_t>(off) * ls.v_row_bytes,
                        ls.n_embd_v_gqa, ls.v_spec, out_v);
                } else if (ls.n_embd_v_gqa > 0) {
                    std::memset(out_v, 0, ls.n_embd_v_gqa * sizeof(std::uint16_t));
                }
            }
            r = r_end_page;
        }
        decoded_rows_total_.fetch_add(row_end - row_begin, std::memory_order_relaxed);
        return;
    }

    std::shared_lock<std::shared_mutex> slock(mu_);
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        std::uint16_t * out_k = dst_f16_interleaved + static_cast<std::size_t>(r) * row_stride;
        std::uint16_t * out_v = out_k + ls.n_embd_k_gqa;
        const std::int32_t cell = cold_cells[r];
        if (cell < 0) {
            std::memset(out_k, 0, row_stride * sizeof(std::uint16_t));
            continue;
        }
        const std::uint32_t slot = static_cast<std::uint32_t>(cell) / page_tokens_;
        const std::uint32_t off  = static_cast<std::uint32_t>(cell) % page_tokens_;
        if (slot >= total_pages_ || !ls.valid[slot] || !ls.in_ram[slot] ||
            ls.k_pages[slot].size() < static_cast<std::size_t>(page_tokens_) * ls.k_row_bytes) {
            std::memset(out_k, 0, row_stride * sizeof(std::uint16_t));
            continue;
        }
        kv_b3_decode_row_to_f16(
            ls.k_pages[slot].data() + static_cast<std::size_t>(off) * ls.k_row_bytes,
            ls.n_embd_k_gqa, ls.k_spec, out_k);
        if (ls.n_embd_v_gqa > 0 && ls.v_pages[slot].size() >= static_cast<std::size_t>(page_tokens_) * ls.v_row_bytes) {
            kv_b3_decode_row_to_f16(
                ls.v_pages[slot].data() + static_cast<std::size_t>(off) * ls.v_row_bytes,
                ls.n_embd_v_gqa, ls.v_spec, out_v);
        } else if (ls.n_embd_v_gqa > 0) {
            std::memset(out_v, 0, ls.n_embd_v_gqa * sizeof(std::uint16_t));
        }
    }
    decoded_rows_total_.fetch_add(row_end - row_begin, std::memory_order_relaxed);
}

bool KvB3ColdPageStore::decode_page_k_f32(std::int32_t il,
                                          std::uint32_t cold_slot,
                                          std::vector<float> & k_f32_out) const {
    if (cold_slot >= total_pages_) {
        return false;
    }
    LayerStore * ls_ptr = nullptr;
    {
        std::shared_lock<std::shared_mutex> slock(mu_);
        auto it = layers_.find(il);
        if (it == layers_.end()) {
            return false;
        }
        ls_ptr = it->second.get();
    }
    auto & ls = *ls_ptr;
    thread_local std::vector<std::uint8_t> tl_k;
    thread_local std::vector<std::uint8_t> tl_v;
    KvSegmentedRecord disk_rec;
    const std::uint8_t * k_ptr = nullptr;
    const std::uint8_t * v_ptr = nullptr;
    bool invalid = false;
    if (!load_slot_encoded_offlock(ls, cold_slot, /*need_v=*/false, tl_k, tl_v, disk_rec, k_ptr, v_ptr, invalid)) {
        return false;
    }
    k_f32_out.resize(static_cast<std::size_t>(page_tokens_) * ls.n_embd_k_gqa);
    for (std::uint32_t t = 0; t < page_tokens_; ++t) {
        kv_b3_decode_row_to_f32(
            k_ptr + static_cast<std::size_t>(t) * ls.k_row_bytes,
            ls.n_embd_k_gqa, ls.k_spec,
            k_f32_out.data() + static_cast<std::size_t>(t) * ls.n_embd_k_gqa);
    }
    return true;
}

bool KvB3ColdPageStore::serialize_page_blob(std::int32_t il,
                                            std::uint32_t cold_slot,
                                            std::vector<std::uint8_t> & blob_out) const {
    std::unique_lock<std::shared_mutex> lock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end() || cold_slot >= total_pages_ || !it->second->valid[cold_slot]) {
        return false;
    }
    auto & ls = *it->second;
    bool was_reloaded = false;
    if (!ensure_slot_in_ram_locked(ls, cold_slot, &was_reloaded)) {
        return false;
    }
    const bool ok = serialize_slot_blob_impl(ls, k_bits_, v_bits_, page_tokens_, cold_slot, blob_out);
    release_over_cap_reload_locked(ls, cold_slot, was_reloaded);
    return ok;
}

bool KvB3ColdPageStore::load_page_blob(std::int32_t il,
                                       std::uint32_t cold_slot,
                                       const std::uint8_t * blob,
                                       std::size_t blob_size) {
    if (cold_slot >= total_pages_) {
        return false;
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    auto it = layers_.find(il);
    if (it == layers_.end()) {
        return false;
    }
    auto & ls = *it->second;
    const std::uint8_t * parsed_k_ptr = nullptr;
    std::size_t parsed_k_len = 0u;
    const std::uint8_t * parsed_v_ptr = nullptr;
    std::size_t parsed_v_len = 0u;
    if (!parse_slot_blob_view_impl(ls, k_bits_, v_bits_, page_tokens_, blob, blob_size,
                                   parsed_k_ptr, parsed_k_len, parsed_v_ptr, parsed_v_len)) {
        return false;
    }
    const std::uint64_t needed_bytes = static_cast<std::uint64_t>(parsed_k_len) +
                                       static_cast<std::uint64_t>(parsed_v_len);
    const bool spill_active = (spill_arena_ && spill_arena_->enabled() && ram_cap_bytes_ > 0ULL);
    if (spill_active && needed_bytes > ram_cap_bytes_) {
        return commit_spill_through_locked(
            ls, il, cold_slot, parsed_k_ptr, parsed_k_len, parsed_v_ptr, parsed_v_len);
    }
    const std::uint64_t prev_ram = ls.in_ram[cold_slot]
        ? (ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size())
        : 0ULL;
    const std::uint64_t additional = (needed_bytes > prev_ram) ? (needed_bytes - prev_ram) : 0ULL;
    if (!ensure_ram_headroom_for_store_locked(additional, il, cold_slot)) {
        return false;
    }
    if (ls.in_ram[cold_slot]) {
        const std::uint64_t prev = ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size();
        resident_ram_bytes_ = (resident_ram_bytes_ > prev) ? (resident_ram_bytes_ - prev) : 0ULL;
        ls.in_ram[cold_slot] = 0u;
    }
    if (ls.disk_handle[cold_slot] != 0 && spill_arena_) {
        spill_arena_->unpin_and_erase(ls.disk_handle[cold_slot]);
        ls.disk_handle[cold_slot] = 0;
    }
    ls.disk_committed_once[cold_slot] = 0u;
    ls.slot_gen[cold_slot] += 1ULL;
    reap_committed_async_locked();
    ls.k_pages[cold_slot].assign(parsed_k_ptr, parsed_k_ptr + parsed_k_len);
    if (parsed_v_len > 0u && parsed_v_ptr != nullptr) {
        ls.v_pages[cold_slot].assign(parsed_v_ptr, parsed_v_ptr + parsed_v_len);
    } else {
        std::vector<std::uint8_t>().swap(ls.v_pages[cold_slot]);
    }
    ls.valid[cold_slot] = 1u;
    ls.in_ram[cold_slot] = 1u;
    invalidate_host_warm_slot_locked(ls, cold_slot);
    const std::uint64_t stored_sz = ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size();
    resident_ram_bytes_ += stored_sz;
    enqueue_fifo_if_spilling_locked(ls, cold_slot);
    evict_to_disk_if_needed_locked(il, cold_slot);
    return true;
}

std::size_t KvB3ColdPageStore::resident_fifo_size() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mu_);
    return resident_fifo_.size();
}

std::uint64_t KvB3ColdPageStore::resident_ram_bytes() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mu_);
    return resident_ram_bytes_;
}

std::uint64_t KvB3ColdPageStore::resident_capacity_bytes() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mu_);
    std::uint64_t cap = 0ULL;
    for (const auto & kv : layers_) {
        const auto & ls = *kv.second;
        for (std::uint32_t s = 0; s < total_pages_; ++s) {
            cap += ls.k_pages[s].capacity() + ls.v_pages[s].capacity();
        }
    }
    return cap;
}

void KvB3ColdPageStore::clear_slot_all_layers(std::uint32_t cold_slot) {
    if (cold_slot >= total_pages_) {
        return;
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    for (auto & kv : layers_) {
        auto & ls = *kv.second;
        if (ls.in_ram[cold_slot]) {
            const std::uint64_t prev = ls.k_pages[cold_slot].size() + ls.v_pages[cold_slot].size();
            resident_ram_bytes_ = (resident_ram_bytes_ > prev) ? (resident_ram_bytes_ - prev) : 0ULL;
            ls.in_ram[cold_slot] = 0u;
        }
        if (ls.disk_handle[cold_slot] != 0 && spill_arena_) {
            spill_arena_->unpin_and_erase(ls.disk_handle[cold_slot]);
            ls.disk_handle[cold_slot] = 0;
        }
        ls.valid[cold_slot] = 0u;
        ls.disk_committed_once[cold_slot] = 0u;
        ls.slot_gen[cold_slot] += 1ULL;
        // P2-01: Release underlying heap capacity (not just .clear()) so freed slots cannot retain
        // unbounded memory past ram_cap_bytes_ across long-running clear/reallocate cycles.
        std::vector<std::uint8_t>().swap(ls.k_pages[cold_slot]);
        std::vector<std::uint8_t>().swap(ls.v_pages[cold_slot]);
        if (host_warm_pages_ > 0u && !shared_warm_active_.load(std::memory_order_relaxed)) {
            std::unique_lock<std::shared_mutex> wlock(ls.warm_mu);
            ls.warm_lru.invalidate(static_cast<std::uint64_t>(cold_slot));
        }
    }
    if (host_warm_pages_ > 0u && shared_warm_active_.load(std::memory_order_relaxed)) {
        std::unique_lock<std::shared_mutex> slock(shared_warm_mu_);
        for (const auto & kv : layers_) {
            shared_warm_lru_.invalidate(make_shared_warm_key(kv.second->il, cold_slot));
        }
    }
}

void KvB3ColdPageStore::clear() {
    std::unique_lock<std::shared_mutex> lock(mu_);
    for (auto & kv : layers_) {
        auto & ls = *kv.second;
        for (std::uint32_t s = 0; s < total_pages_; ++s) {
            if (ls.disk_handle[s] != 0 && spill_arena_) {
                spill_arena_->unpin_and_erase(ls.disk_handle[s]);
                ls.disk_handle[s] = 0;
            }
            ls.disk_committed_once[s] = 0u;
            ls.slot_gen[s] += 1ULL;
            std::vector<std::uint8_t>().swap(ls.k_pages[s]);
            std::vector<std::uint8_t>().swap(ls.v_pages[s]);
        }
        std::fill(ls.valid.begin(), ls.valid.end(), 0u);
        std::fill(ls.in_ram.begin(), ls.in_ram.end(), 0u);
        std::fill(ls.in_fifo.begin(), ls.in_fifo.end(), 0u);
        if (host_warm_pages_ > 0u && !shared_warm_active_.load(std::memory_order_relaxed)) {
            std::unique_lock<std::shared_mutex> wlock(ls.warm_mu);
            ls.warm_lru.clear();
        }
    }
    if (host_warm_pages_ > 0u && shared_warm_active_.load(std::memory_order_relaxed)) {
        std::unique_lock<std::shared_mutex> slock(shared_warm_mu_);
        shared_warm_lru_.clear();
    }
    resident_ram_bytes_ = 0;
    async_inflight_bytes_ = 0;
    resident_fifo_.clear();
    pending_async_spills_.clear();
}

KvB3ColdPageStore::LayerGatherCtx * KvB3ColdPageStore::layer_gather_ctx(std::int32_t il) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    auto it = gather_ctxs_.find(il);
    if (it != gather_ctxs_.end()) {
        return it->second.get();
    }
    auto lit = layers_.find(il);
    if (lit == layers_.end()) {
        return nullptr;
    }
    auto ctx = std::make_unique<LayerGatherCtx>();
    ctx->store = this;
    ctx->layer = lit->second.get();
    ctx->il = il;
    ctx->n_embd_k_gqa = lit->second->n_embd_k_gqa;
    ctx->n_embd_v_gqa = lit->second->n_embd_v_gqa;
    auto * ptr = ctx.get();
    gather_ctxs_[il] = std::move(ctx);
    return ptr;
}

KvB3CodecStats KvB3ColdPageStore::stats() const noexcept {
    std::shared_lock<std::shared_mutex> lock(mu_);
    KvB3CodecStats st;
    st.cold_dtype = cold_dtype_;
    st.k_bits = k_bits_;
    st.v_bits = v_bits_;
    st.decoded_rows_total = decoded_rows_total_.load(std::memory_order_relaxed);
    st.resident_ram_bytes = resident_ram_bytes_;
    st.disk_spilled_pages = disk_spilled_pages_.load(std::memory_order_relaxed);
    st.disk_reloads_total = disk_reloads_total_.load(std::memory_order_relaxed);
    st.disk_copy_reused_evictions = disk_copy_reused_evictions_.load(std::memory_order_relaxed);
    st.serialized_bytes_total = serialized_bytes_total_.load(std::memory_order_relaxed);
    st.async_writebacks_submitted = async_writebacks_submitted_.load(std::memory_order_relaxed);
    st.async_evictions_zero_wait = async_evictions_zero_wait_.load(std::memory_order_relaxed);
    st.sync_evict_flushes = sync_evict_flushes_.load(std::memory_order_relaxed);
    st.evict_sync_wait_ms = evict_sync_wait_ms_;
    st.async_inflight_bytes = async_inflight_bytes_;
    st.reload_transient_drops = reload_transient_drops_.load(std::memory_order_relaxed);
    st.peak_reload_workspace_bytes = peak_reload_workspace_bytes_;
    st.warm_hits_total = warm_hits_total_.load(std::memory_order_relaxed);
    st.warm_misses_total = warm_misses_total_.load(std::memory_order_relaxed);
    st.warm_prefill_warmups = warm_prefill_warmups_.load(std::memory_order_relaxed);
    st.warm_shared_pool = shared_warm_active_.load(std::memory_order_relaxed);
    for (const auto & kv : layers_) {
        const auto & ls = *kv.second;
        const std::uint64_t raw_layer_page =
            static_cast<std::uint64_t>(page_tokens_) *
            (static_cast<std::uint64_t>(ls.n_embd_k_gqa) + ls.n_embd_v_gqa) * sizeof(std::uint16_t);
        const std::uint64_t comp_layer_page = ls.k_page_bytes + ls.v_page_bytes;
        for (std::uint32_t s = 0; s < total_pages_; ++s) {
            if (!ls.valid[s]) {
                continue;
            }
            ++st.stored_layer_pages;
            st.raw_f16_bytes += raw_layer_page;
            st.compressed_bytes += comp_layer_page;
        }
    }
    st.compression_ratio = (st.compressed_bytes > 0)
        ? (static_cast<double>(st.raw_f16_bytes) / static_cast<double>(st.compressed_bytes))
        : 1.0;
    return st;
}

} // namespace ppr
