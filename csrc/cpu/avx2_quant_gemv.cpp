#include "avx2_quant_gemv.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX2__) || defined(_MSC_VER)
#  include <immintrin.h>
#  define ULT_HAVE_AVX2 1
#else
#  define ULT_HAVE_AVX2 0
#endif

namespace ult::cpu {

float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

namespace {

inline void unpack_scales_mins_k4(int j, const uint8_t* sc, uint8_t& d_out, uint8_t& m_out) {
    if (j < 4) {
        d_out = static_cast<uint8_t>(sc[j] & 63u);
        m_out = static_cast<uint8_t>(sc[j + 4] & 63u);
    } else {
        d_out = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        m_out = static_cast<uint8_t>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

inline float dot_w2_g64_scalar(
    const uint8_t*   qs16,
    float            dw,
    float            mw,
    const BlockQ8_1& bq0,
    const BlockQ8_1& bq1
) {
    int32_t dot0 = 0;
    int32_t dot1 = 0;
    for (int i = 0; i < 16; ++i) {
        const uint8_t byte = qs16[i];
        dot0 += static_cast<int32_t>(byte & 0x03u) * static_cast<int32_t>(bq0.qs[i]);
        dot0 += static_cast<int32_t>((byte >> 2) & 0x03u) * static_cast<int32_t>(bq0.qs[16 + i]);
        dot1 += static_cast<int32_t>((byte >> 4) & 0x03u) * static_cast<int32_t>(bq1.qs[i]);
        dot1 += static_cast<int32_t>((byte >> 6) & 0x03u) * static_cast<int32_t>(bq1.qs[16 + i]);
    }
    const float dx0 = f16_to_f32_host(bq0.d_f16);
    const float sx0 = f16_to_f32_host(bq0.s_f16);
    const float dx1 = f16_to_f32_host(bq1.d_f16);
    const float sx1 = f16_to_f32_host(bq1.s_f16);
    const float s_pair = sx0 + sx1;
    const float term_w = dw * (2.0f * (dx0 * static_cast<float>(dot0) + dx1 * static_cast<float>(dot1)) - 3.0f * s_pair);
    return (mw != 0.0f) ? (term_w + mw * s_pair) : term_w;
}

#if ULT_HAVE_AVX2
inline int32_t hsum_epi32_avx2(__m256i v) {
    const __m128i lo  = _mm256_castsi256_si128(v);
    const __m128i hi  = _mm256_extracti128_si256(v, 1);
    __m128i sum       = _mm_add_epi32(lo, hi);
    sum               = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum               = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}

/* Exact 32-lane unsigned-byte x signed-byte dot product using maddubs + madd. */
inline int32_t dot_u8_i8_32_avx2(__m256i u8_vec, __m256i i8_vec, __m256i ones16) {
    const __m256i prod16 = _mm256_maddubs_epi16(u8_vec, i8_vec);
    const __m256i sum32  = _mm256_madd_epi16(prod16, ones16);
    return hsum_epi32_avx2(sum32);
}

inline float dot_w2_g64_avx2(
    const uint8_t*   qs16,
    float            dw,
    float            mw,
    const BlockQ8_1& bq0,
    const BlockQ8_1& bq1,
    __m128i          mask03_128,
    __m256i          ones16
) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs16));
    const __m128i p0 = _mm_and_si128(q, mask03_128);
    const __m128i p1 = _mm_and_si128(_mm_srli_epi16(q, 2), mask03_128);
    const __m128i p2 = _mm_and_si128(_mm_srli_epi16(q, 4), mask03_128);
    const __m128i p3 = _mm_and_si128(_mm_srli_epi16(q, 6), mask03_128);

    const __m256i q0 = _mm256_set_m128i(p1, p0);
    const __m256i q1 = _mm256_set_m128i(p3, p2);
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bq0.qs));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bq1.qs));

    const int32_t dot0 = dot_u8_i8_32_avx2(q0, x0, ones16);
    const int32_t dot1 = dot_u8_i8_32_avx2(q1, x1, ones16);

    const float dx0 = f16_to_f32_host(bq0.d_f16);
    const float sx0 = f16_to_f32_host(bq0.s_f16);
    const float dx1 = f16_to_f32_host(bq1.d_f16);
    const float sx1 = f16_to_f32_host(bq1.s_f16);
    const float s_pair = sx0 + sx1;
    const float dots = std::fma(dx0, static_cast<float>(dot0), dx1 * static_cast<float>(dot1));
    const float term_w = dw * std::fma(2.0f, dots, -3.0f * s_pair);
    return (mw != 0.0f) ? std::fma(mw, s_pair, term_w) : term_w;
}

inline void run_w2_rows_avx2(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    float*              out_f32,
    int                 r_begin,
    int                 r_end,
    int                 n_g128
) {
    const __m128i mask03_128 = _mm_set1_epi8(0x03);
    const __m256i ones16     = _mm256_set1_epi16(1);
    for (int r = r_begin; r < r_end; ++r) {
        const BlockW2_G128* row_w = weights + static_cast<size_t>(r) * static_cast<size_t>(n_g128);
        float acc = 0.0f;
        for (int g = 0; g < n_g128; ++g) {
            const BlockW2_G128& blk = row_w[g];
            const float dw = f16_to_f32_host(blk.d_f16);
            const float mw = f16_to_f32_host(blk.m_f16);
            const BlockQ8_1* x4 = activations + static_cast<size_t>(g) * 4u;
            acc += dot_w2_g64_avx2(blk.qs + 0,  dw, mw, x4[0], x4[1], mask03_128, ones16);
            acc += dot_w2_g64_avx2(blk.qs + 16, dw, mw, x4[2], x4[3], mask03_128, ones16);
        }
        out_f32[r] = acc;
    }
}

inline void run_q4k_rows_avx2(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    float*           out_f32,
    int              r_begin,
    int              r_end,
    int              n_blocks
) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int r = r_begin; r < r_end; ++r) {
        const BlockQ4_K* row_w = weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const BlockQ4_K& blk = row_w[b];
            const float d    = f16_to_f32_host(blk.d);
            const float dmin = f16_to_f32_host(blk.dmin);
            const BlockQ8_1* x8 = activations + static_cast<size_t>(b) * 8u;

            float sum_d = 0.0f;
            float sum_m = 0.0f;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                unpack_scales_mins_k4(2 * c + 0, blk.scales, sc0, mn0);
                unpack_scales_mins_k4(2 * c + 1, blk.scales, sc1, mn1);

                const __m256i v    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + c * 32));
                const __m256i q_lo = _mm256_and_si256(v, mask0f);
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f);

                const BlockQ8_1& bq0 = x8[2 * c + 0];
                const BlockQ8_1& bq1 = x8[2 * c + 1];
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bq0.qs));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bq1.qs));

                const int32_t dot0 = dot_u8_i8_32_avx2(q_lo, x0, ones16);
                const int32_t dot1 = dot_u8_i8_32_avx2(q_hi, x1, ones16);

                const float dx0 = f16_to_f32_host(bq0.d_f16);
                const float sx0 = f16_to_f32_host(bq0.s_f16);
                const float dx1 = f16_to_f32_host(bq1.d_f16);
                const float sx1 = f16_to_f32_host(bq1.s_f16);

                sum_d = std::fma(static_cast<float>(sc0) * dx0, static_cast<float>(dot0), sum_d);
                sum_d = std::fma(static_cast<float>(sc1) * dx1, static_cast<float>(dot1), sum_d);
                sum_m = std::fma(static_cast<float>(mn0), sx0, sum_m);
                sum_m = std::fma(static_cast<float>(mn1), sx1, sum_m);
            }
            acc = std::fma(d, sum_d, std::fma(-dmin, sum_m, acc));
        }
        out_f32[r] = acc;
    }
}
#endif

} /* namespace */

void gemv_w2_g128_scalar(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    float*              out_f32,
    int                 out_features,
    int                 in_features
) {
    const int n_g128 = in_features / 128;
    for (int r = 0; r < out_features; ++r) {
        const BlockW2_G128* row_w = weights + static_cast<size_t>(r) * static_cast<size_t>(n_g128);
        float acc = 0.0f;
        for (int g = 0; g < n_g128; ++g) {
            const BlockW2_G128& blk = row_w[g];
            const float dw = f16_to_f32_host(blk.d_f16);
            const float mw = f16_to_f32_host(blk.m_f16);
            const BlockQ8_1* x4 = activations + static_cast<size_t>(g) * 4u;
            acc += dot_w2_g64_scalar(blk.qs + 0,  dw, mw, x4[0], x4[1]);
            acc += dot_w2_g64_scalar(blk.qs + 16, dw, mw, x4[2], x4[3]);
        }
        out_f32[r] = acc;
    }
}

void gemv_q4k_scalar(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    float*           out_f32,
    int              out_features,
    int              in_features
) {
    const int n_blocks = in_features / 256;
    for (int r = 0; r < out_features; ++r) {
        const BlockQ4_K* row_w = weights + static_cast<size_t>(r) * static_cast<size_t>(n_blocks);
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const BlockQ4_K& blk = row_w[b];
            const float d    = f16_to_f32_host(blk.d);
            const float dmin = f16_to_f32_host(blk.dmin);
            const BlockQ8_1* x8 = activations + static_cast<size_t>(b) * 8u;
            float sum_d = 0.0f;
            float sum_m = 0.0f;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                unpack_scales_mins_k4(2 * c + 0, blk.scales, sc0, mn0);
                unpack_scales_mins_k4(2 * c + 1, blk.scales, sc1, mn1);
                const BlockQ8_1& bq0 = x8[2 * c + 0];
                const BlockQ8_1& bq1 = x8[2 * c + 1];
                int32_t dot0 = 0;
                int32_t dot1 = 0;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t qb = blk.qs[c * 32 + l];
                    dot0 += static_cast<int32_t>(qb & 0x0Fu) * static_cast<int32_t>(bq0.qs[l]);
                    dot1 += static_cast<int32_t>(qb >> 4) * static_cast<int32_t>(bq1.qs[l]);
                }
                const float dx0 = f16_to_f32_host(bq0.d_f16);
                const float sx0 = f16_to_f32_host(bq0.s_f16);
                const float dx1 = f16_to_f32_host(bq1.d_f16);
                const float sx1 = f16_to_f32_host(bq1.s_f16);
                sum_d += static_cast<float>(sc0) * dx0 * static_cast<float>(dot0);
                sum_d += static_cast<float>(sc1) * dx1 * static_cast<float>(dot1);
                sum_m += static_cast<float>(mn0) * sx0;
                sum_m += static_cast<float>(mn1) * sx1;
            }
            acc += d * sum_d - dmin * sum_m;
        }
        out_f32[r] = acc;
    }
}

void gemv_w2_g128_avx2(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    float*              out_f32,
    int                 out_features,
    int                 in_features,
    int                 num_threads
) {
#if ULT_HAVE_AVX2
    const int n_g128 = in_features / 128;
    const int nt = std::max(1, std::min(num_threads, out_features));
    if (nt == 1) {
        run_w2_rows_avx2(weights, activations, out_f32, 0, out_features, n_g128);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt));
    const int chunk = (out_features + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        const int r0 = t * chunk;
        const int r1 = std::min(out_features, r0 + chunk);
        if (r0 >= r1) break;
        threads.emplace_back(run_w2_rows_avx2, weights, activations, out_f32, r0, r1, n_g128);
    }
    for (auto& th : threads) th.join();
#else
    (void)num_threads;
    gemv_w2_g128_scalar(weights, activations, out_f32, out_features, in_features);
#endif
}

void gemv_q4k_avx2(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    float*           out_f32,
    int              out_features,
    int              in_features,
    int              num_threads
) {
#if ULT_HAVE_AVX2
    const int n_blocks = in_features / 256;
    const int nt = std::max(1, std::min(num_threads, out_features));
    if (nt == 1) {
        run_q4k_rows_avx2(weights, activations, out_f32, 0, out_features, n_blocks);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt));
    const int chunk = (out_features + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        const int r0 = t * chunk;
        const int r1 = std::min(out_features, r0 + chunk);
        if (r0 >= r1) break;
        threads.emplace_back(run_q4k_rows_avx2, weights, activations, out_f32, r0, r1, n_blocks);
    }
    for (auto& th : threads) th.join();
#else
    (void)num_threads;
    gemv_q4k_scalar(weights, activations, out_f32, out_features, in_features);
#endif
}

} /* namespace ult::cpu */
