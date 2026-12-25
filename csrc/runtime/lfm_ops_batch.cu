#include "ult/runtime/lfm_ops_batch.cuh"
#include "ult/runtime/fused_norm_vec8.cuh"

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/quant/tcb_m16.cuh"
#include "ult/runtime/kv_q8_helpers.cuh"

#include <cfloat>
#include <cstdint>
#include <cuda_fp16.h>

namespace ult::runtime::ops {

namespace {

constexpr int kGemvThreads   = 128; /* 4 warps/CTA */

using ult::quant::SmemQ8Int4Swiz64;
using ult::quant::SmemQ8Int4Swiz32;

/* Wave 10: Bank-free 16-lane sub-warp Q4_K hoisted-nibble dot (SmallK, n_blocks <= 4) for M=1..4.
 * Computes per-lane partials a0..a3 WITHOUT shuffling so caller reduces once after if/else converges. */
__device__ __forceinline__ void q4k_row_dot_m4_sub16_partials(
    const BlockQ4_K* __restrict__ row_w,
    const SmemQ8Int4Swiz32        s_q8[4],
    int                           n_blocks,
    int                           sl,
    int                           M,
    float&                        a0,
    float&                        a1,
    float&                        a2,
    float&                        a3
) {
    const int b = sl >> 2;
    const int c = sl & 3;
    if (b >= n_blocks) return;
    const BlockQ4_K* blk = row_w + b;
    const float d    = ult::f16_to_f32(__ldg(&blk->d));
    const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
    const int sh0 = (c & 1) * 16;
    const uint32_t dp = (c < 2) ? d03 : d47;
    const uint32_t mp = (c < 2) ? m03 : m47;
    const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
    const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
    const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
    const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
    const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
    const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
    const int32_t q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
    const int32_t q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
    const int32_t q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
    const int32_t q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
    const int32_t q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
    const int32_t q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
    const int32_t q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
    const int32_t q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
    const int i0 = (b << 3) + (2 * c + 0);
    const int i1 = i0 + 1;

    auto eval_m = [&](int m, float& a) {
        int32_t dt0 = 0, dt1 = 0;
        uint4 xa = s_q8[m].load_q4(i0, 0);
        uint4 xb = s_q8[m].load_q4(i1, 0);
        dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), dt0);
        dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), dt1);
        dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
        dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
        dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
        dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
        dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
        dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
        xa = s_q8[m].load_q4(i0, 1);
        xb = s_q8[m].load_q4(i1, 1);
        dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
        dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
        dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
        dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
        dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
        dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
        dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
        dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
        const float sum_d = fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                 sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
        const float sum_m = fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1));
        a = fmaf(d, sum_d, -dmin * sum_m);
    };
    eval_m(0, a0);
    if (M > 1) eval_m(1, a1);
    if (M > 2) eval_m(2, a2);
    if (M > 3) eval_m(3, a3);
}

/* Wave 10: Bank-free 16-lane sub-warp Q6_K_SoA hoisted-weight dot (SmallK, n_blocks <= 4) for M=1..4. */
__device__ __forceinline__ void q6k_soa_row_dot_m4_sub16_partials(
    const uint8_t* __restrict__ row_ptr,
    const SmemQ8Int4Swiz32      s_q8[4],
    int                         n_blocks,
    int                         sl,
    int                         M,
    float&                      a0,
    float&                      a1,
    float&                      a2,
    float&                      a3
) {
    const int b   = sl >> 2;
    const int n   = (sl >> 1) & 1;
    const int sub = sl & 1;
    if (b >= n_blocks) return;
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);
    const int bo = sub * 16, qb = (b << 3) + n * 4;
    const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + bo);
    const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + bo);
    const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64 + n * 32 + bo);
    const int8_t* sc = sc_row + b * 16 + n * 8 + sub;
    const int32_t sc0 = __ldg(sc + 0), sc1 = __ldg(sc + 2), sc2 = __ldg(sc + 4), sc3 = __ldg(sc + 6);
    const float db = ult::f16_to_f32(__ldg(d_row + b));
    const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
    const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
    const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
    const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
    const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
    const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
    const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
    const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
    const int32_t w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
    const int32_t w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
    const int32_t w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
    const int32_t w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
    const int32_t w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
    const int32_t w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
    const int32_t w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
    const int32_t w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
    auto eval_m = [&](int m, float& a) {
        uint4 x = s_q8[m].load_q4(qb + 0, sub);
        int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
        d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
        d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
        d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
        float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
        x = s_q8[m].load_q4(qb + 1, sub);
        d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
        d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
        d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
        d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
        ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
        x = s_q8[m].load_q4(qb + 2, sub);
        d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
        d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
        d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
        d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
        ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
        x = s_q8[m].load_q4(qb + 3, sub);
        d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
        d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
        d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
        d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
        ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
        a = db * ss;
    };
    eval_m(0, a0);
    if (M > 1) eval_m(1, a1);
    if (M > 2) eval_m(2, a2);
    if (M > 3) eval_m(3, a3);
}

/* Wave 9/10: Bank-free SmemQ8Int4Swiz64[4] Q4_K row dot across M in [1..4] tokens (streamed half-0/half-1). */
__device__ __forceinline__ float q4k_row_dot_m4_int4_swiz(
    const BlockQ4_K* __restrict__ row_w,
    const SmemQ8Int4Swiz64        s_q8[4],
    int                           n_blocks,
    int                           lane,
    int                           M
) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n_blocks <= 4) {
        const int b    = lane >> 3;
        const int sub  = lane & 7;
        const int c    = sub >> 1;
        const int half = sub & 1;
        if (b < n_blocks) {
            const BlockQ4_K* blk = row_w + b;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
            const int sh0 = (c & 1) * 16;
            const uint32_t dp = (c < 2) ? d03 : d47;
            const uint32_t mp = (c < 2) ? m03 : m47;
            const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
            const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
            const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
            const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
            const uint4 v = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + half * 16);
            const int i0 = (b << 3) + (2 * c + 0);
            const int i1 = i0 + 1;

            auto eval_m = [&](int m, float& a) {
                const uint4 x0 = s_q8[m].load_q4(i0, half);
                const uint4 x1 = s_q8[m].load_q4(i1, half);
                int32_t dt0 = 0, dt1 = 0;
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0.x), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.x), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0.y), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.y), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0.z), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.z), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0.w), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.w), dt1);
                float r = d * fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                   sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
                if (half == 0) {
                    r = fmaf(-dmin, fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1)), r);
                }
                a = r;
            };
            eval_m(0, acc0);
            if (M > 1) eval_m(1, acc1);
            if (M > 2) eval_m(2, acc2);
            if (M > 3) eval_m(3, acc3);
        }
    } else {
        const int b_lane = lane >> 2;
        const int c      = lane & 3;
        const int sh0    = (c & 1) * 16;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ4_K* blk = row_w + b;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
            const uint32_t dp = (c < 2) ? d03 : d47;
            const uint32_t mp = (c < 2) ? m03 : m47;
            const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
            const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
            const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
            const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
            const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
            const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
            const int i0 = (b << 3) + (2 * c + 0);
            const int i1 = i0 + 1;

            auto eval_m = [&](int m, float& a) {
                int32_t dt0 = 0, dt1 = 0;
                uint4 xa = s_q8[m].load_q4(i0, 0);
                uint4 xb = s_q8[m].load_q4(i1, 0);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1);
                xa = s_q8[m].load_q4(i0, 1);
                xb = s_q8[m].load_q4(i1, 1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1);
                const float sum_d = fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                         sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
                const float sum_m = fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1));
                a += fmaf(d, sum_d, -dmin * sum_m);
            };
            eval_m(0, acc0);
            if (M > 1) eval_m(1, acc1);
            if (M > 2) eval_m(2, acc2);
            if (M > 3) eval_m(3, acc3);
        }
    }
    return ult::warp_reduce_sum_4_exact(acc0, acc1, acc2, acc3, lane);
}

/* Wave 9: Bank-free SmemQ8Int4Swiz64[4] Q6_K_SoA row dot across M in [1..4] tokens (6-shuffle reduce4!). */
__device__ __forceinline__ float q6k_soa_row_dot_m4_int4_swiz(
    const uint8_t* __restrict__ row_ptr,
    const SmemQ8Int4Swiz64      s_q8[4],
    int                         n_blocks,
    int                         lane,
    int                         M
) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

    if (n_blocks <= 4) {
        const int b = lane >> 3, n = (lane >> 2) & 1, sub = (lane >> 1) & 1, hi8 = lane & 1;
        if (b < n_blocks) {
            const int bo = sub * 16 + hi8 * 8;
            const uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + bo));
            const uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + 32 + bo));
            const uint2 qh  = __ldg(reinterpret_cast<const uint2*>(qh_row + b * 64 + n * 32 + bo));
            const int qb = (b << 3) + n * 4;
            const int8_t* sc = sc_row + b * 16 + n * 8 + sub;
            const int32_t sc0 = static_cast<int32_t>(__ldg(sc + 0));
            const int32_t sc1 = static_cast<int32_t>(__ldg(sc + 2));
            const int32_t sc2 = static_cast<int32_t>(__ldg(sc + 4));
            const int32_t sc3 = static_cast<int32_t>(__ldg(sc + 6));
            const float db = ult::f16_to_f32(__ldg(d_row + b));

            auto eval_m = [&](int m, float& a) {
                const uint2 x0 = s_q8[m].load_q2(qb + 0, sub, hi8);
                const uint2 x1 = s_q8[m].load_q2(qb + 1, sub, hi8);
                const uint2 x2 = s_q8[m].load_q2(qb + 2, sub, hi8);
                const uint2 x3 = s_q8[m].load_q2(qb + 3, sub, hi8);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint32_t l0 = ql0.x, l1 = ql1.x, h0 = qh.x;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.x), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.x), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.x), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.x), d3);
                l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.y), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.y), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.y), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.y), d3);
                float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d0);
                ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d1), ss);
                ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d2), ss);
                ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d3), ss);
                a = db * ss;
            };
            eval_m(0, acc0);
            if (M > 1) eval_m(1, acc1);
            if (M > 2) eval_m(2, acc2);
            if (M > 3) eval_m(3, acc3);
        }
    } else {
        const int b_lane = lane >> 2, n = (lane >> 1) & 1, sub = lane & 1;
        const int bo = sub * 16;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + bo);
            const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + bo);
            const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64 + n * 32 + bo);
            const int qb = (b << 3) + n * 4;
            const int8_t* sc = sc_row + b * 16 + n * 8 + sub;
            const int32_t sc0 = static_cast<int32_t>(__ldg(sc + 0));
            const int32_t sc1 = static_cast<int32_t>(__ldg(sc + 2));
            const int32_t sc2 = static_cast<int32_t>(__ldg(sc + 4));
            const int32_t sc3 = static_cast<int32_t>(__ldg(sc + 6));
            const float db = ult::f16_to_f32(__ldg(d_row + b));

            auto eval_m = [&](int m, float& a) {
                const uint4 x0 = s_q8[m].load_q4(qb + 0, sub);
                const uint4 x1 = s_q8[m].load_q4(qb + 1, sub);
                const uint4 x2 = s_q8[m].load_q4(qb + 2, sub);
                const uint4 x3 = s_q8[m].load_q4(qb + 3, sub);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint32_t l0, l1, h0;
                l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.x), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.x), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.x), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.x), d3);
                l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.y), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.y), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.y), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.y), d3);
                l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.z), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.z), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.z), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.z), d3);
                l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
                d0 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(l0, h0)), static_cast<int32_t>(x0.w), d0);
                d1 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(l1, h0)), static_cast<int32_t>(x1.w), d1);
                d2 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(l0, h0)), static_cast<int32_t>(x2.w), d2);
                d3 = ult::quant::dp4a(static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(l1, h0)), static_cast<int32_t>(x3.w), d3);
                float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d0);
                ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d1), ss);
                ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d2), ss);
                ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d3), ss);
                a = fmaf(db, ss, a);
            };
            eval_m(0, acc0);
            if (M > 1) eval_m(1, acc1);
            if (M > 2) eval_m(2, acc2);
            if (M > 3) eval_m(3, acc3);
        }
    }
    return ult::warp_reduce_sum_4_exact(acc0, acc1, acc2, acc3, lane);
}

/* 1. Batched Q6_K_SoA Embedding Lookup (grid.y = token index m in [0..M-1]). */
__global__ __launch_bounds__(128, 8)
void embed_lookup_q6k_soa_batch_kernel(
    const uint8_t* __restrict__ embd_soa,
    const int32_t* __restrict__ d_toks,
    uint16_t*      __restrict__ out_bf16,
    int                         n_embd,
    int                         vocab_size,
    size_t                      row_stride
) {
    const int m  = static_cast<int>(blockIdx.y);
    const int nb = n_embd >> 8;
    int tok = d_toks[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint8_t*  row    = embd_soa + static_cast<size_t>(tok) * row_stride;
    const uint8_t*  ql_row = row;
    const uint8_t*  qh_row = row + nb * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row + nb * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row + nb * 208);
    uint16_t*       dst    = out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(n_embd);

    for (int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
         idx < n_embd; idx += static_cast<int>(gridDim.x) * 128) {
        const int sb   = idx >> 8;
        const int j    = idx & 255;
        const float d  = ult::f16_to_f32(d_row[sb]);
        const int half = j >> 7;
        const int r    = j & 127;
        const int qgrp = r >> 5;
        const int l    = r & 31;
        const int ql_v = (qgrp < 2) ? (ql_row[sb * 128 + half * 64 + (qgrp & 1) * 32 + l] & 0x0F)
                                    : (ql_row[sb * 128 + half * 64 + (qgrp & 1) * 32 + l] >> 4);
        const int qh_v = (qh_row[sb * 64 + half * 32 + l] >> (qgrp * 2)) & 0x03;
        const int q    = (ql_v | (qh_v << 4)) - 32;
        const int sc_i = half * 8 + qgrp * 2 + (l >> 4);
        dst[idx] = ult::f32_to_bf16(d * static_cast<float>(sc_row[sb * 16 + sc_i]) * static_cast<float>(q));
    }
}

/* 2. Batched Fused [PostNorm] + [Residual] + RMSNorm + Q8_1 (grid.x = m in [0..M-1]). */
template <bool FuseResidual, bool FusePostNorm>
__global__ __launch_bounds__(256, 4)
void fused_norm_res_rmsnorm_q8_1_batch_kernel(
    const uint16_t*              a_bf16,
    const uint16_t*              b_bf16,
    const float*    __restrict__ w_post_f32,
    const float*    __restrict__ w_next_f32,
    uint16_t*                    out_resid_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          n_embd,
    float                        eps
) {
    __shared__ float s_x[2048];
    __shared__ float s_red[8];
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lid  = tid & 31;
    const int n_q8 = n_embd >> 5;

    const uint16_t* a_row = a_bf16 + static_cast<size_t>(m) * static_cast<size_t>(n_embd);
    const uint16_t* b_row = FuseResidual ? (b_bf16 + static_cast<size_t>(m) * static_cast<size_t>(n_embd)) : nullptr;
    uint16_t*       o_row = FuseResidual ? (out_resid_bf16 + static_cast<size_t>(m) * static_cast<size_t>(n_embd)) : nullptr;
    BlockQ8_1*      q_row = out_q8 + static_cast<size_t>(m) * static_cast<size_t>(n_q8);

    float inv_post = 1.0f;
    float r0_0 = 0.0f, r0_1 = 0.0f, r0_2 = 0.0f, r0_3 = 0.0f;
    float r1_0 = 0.0f, r1_1 = 0.0f, r1_2 = 0.0f, r1_3 = 0.0f;
    const bool use_reg_p = FusePostNorm && FuseResidual && (n_embd <= 2048) &&
                           ((n_embd & 1) == 0) &&
                           ((reinterpret_cast<uintptr_t>(a_row) & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(b_row) & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(o_row) & 3u) == 0u);
    if constexpr (FusePostNorm) {
        float sqp = 0.0f;
        const bool vec_p = ((n_embd & 1) == 0) &&
                           ((reinterpret_cast<uintptr_t>(b_row) & 3u) == 0u);
        if (vec_p) {
            const uint32_t* b2 = reinterpret_cast<const uint32_t*>(b_row);
            const int n2 = n_embd >> 1;
            int k_it = 0;
            for (int i2 = tid; i2 < n2; i2 += 256, ++k_it) {
                const uint32_t pk = b2[i2];
                const float bv0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(pk & 0xFFFFu)));
                const float bv1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(pk >> 16)));
                if (use_reg_p) {
                    if (k_it == 0)      { r0_0 = bv0; r1_0 = bv1; }
                    else if (k_it == 1) { r0_1 = bv0; r1_1 = bv1; }
                    else if (k_it == 2) { r0_2 = bv0; r1_2 = bv1; }
                    else                { r0_3 = bv0; r1_3 = bv1; }
                } else if (n_embd <= 2048) {
                    s_x[i2 * 2] = bv0; s_x[i2 * 2 + 1] = bv1;
                }
                sqp = fmaf(bv0, bv0, fmaf(bv1, bv1, sqp));
            }
        } else {
            for (int i = tid; i < n_embd; i += 256) {
                const float bv = ult::finite_or_zero(ult::bf16_to_f32(b_row[i]));
                if (n_embd <= 2048) s_x[i] = bv;
                sqp = fmaf(bv, bv, sqp);
            }
        }
        sqp = ult::warp_reduce_sum(sqp);
        if (lid == 0) s_red[wid] = sqp;
        __syncthreads();
        if (wid == 0) {
            float t = (lid < 8) ? s_red[lid] : 0.0f;
            t = ult::warp_reduce_sum(t);
            if (lid == 0) {
                const float denom = t / static_cast<float>(n_embd) + eps;
                s_red[0] = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
            }
        }
        __syncthreads();
        inv_post = s_red[0];
    }

    float sq = 0.0f;
    const bool vec_a = ((n_embd & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(a_row) & 3u) == 0u) &&
                       (!FuseResidual || (((reinterpret_cast<uintptr_t>(b_row) & 3u) == 0u) &&
                                          ((reinterpret_cast<uintptr_t>(o_row) & 3u) == 0u)));
    if (vec_a) {
        const uint32_t* a2 = reinterpret_cast<const uint32_t*>(a_row);
        const uint32_t* b2 = FuseResidual ? reinterpret_cast<const uint32_t*>(b_row) : nullptr;
        uint32_t*       o2 = FuseResidual ? reinterpret_cast<uint32_t*>(o_row) : nullptr;
        const int n2 = n_embd >> 1;
        int k_it = 0;
        for (int i2 = tid; i2 < n2; i2 += 256, ++k_it) {
            const uint32_t ap = a2[i2];
            float v0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(ap & 0xFFFFu)));
            float v1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(ap >> 16)));
            if constexpr (FuseResidual) {
                float bv0, bv1;
                if constexpr (FusePostNorm) {
                    float rb0, rb1;
                    if (use_reg_p) {
                        if (k_it == 0)      { rb0 = r0_0; rb1 = r1_0; }
                        else if (k_it == 1) { rb0 = r0_1; rb1 = r1_1; }
                        else if (k_it == 2) { rb0 = r0_2; rb1 = r1_2; }
                        else                { rb0 = r0_3; rb1 = r1_3; }
                    } else if (n_embd <= 2048) {
                        rb0 = s_x[i2 * 2];
                        rb1 = s_x[i2 * 2 + 1];
                    } else {
                        const uint32_t bp = b2[i2];
                        rb0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bp & 0xFFFFu)));
                        rb1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bp >> 16)));
                    }
                    bv0 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(rb0 * inv_post * ult::finite_or_zero(__ldg(w_post_f32 + i2 * 2)))));
                    bv1 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(rb1 * inv_post * ult::finite_or_zero(__ldg(w_post_f32 + i2 * 2 + 1)))));
                } else {
                    const uint32_t bp = b2[i2];
                    bv0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bp & 0xFFFFu)));
                    bv1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bp >> 16)));
                }
                v0 = ult::finite_or_zero(v0 + bv0);
                v1 = ult::finite_or_zero(v1 + bv1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint32_t vb01 = ult::ptx::cvt_rn_bf16x2_f32(v0, v1);
                const uint16_t vb0 = static_cast<uint16_t>(vb01 & 0xFFFFu);
                const uint16_t vb1 = static_cast<uint16_t>(vb01 >> 16);
                o2[i2] = vb01;
#else
                const uint16_t vb0 = ult::f32_to_bf16(v0);
                const uint16_t vb1 = ult::f32_to_bf16(v1);
                o2[i2] = static_cast<uint32_t>(vb0) | (static_cast<uint32_t>(vb1) << 16);
#endif
                v0 = ult::finite_or_zero(ult::bf16_to_f32(vb0));
                v1 = ult::finite_or_zero(ult::bf16_to_f32(vb1));
            }
            if (n_embd <= 2048) { s_x[i2 * 2] = v0; s_x[i2 * 2 + 1] = v1; }
            sq = fmaf(v0, v0, fmaf(v1, v1, sq));
        }
    } else {
        for (int i = tid; i < n_embd; i += 256) {
            float v = ult::finite_or_zero(ult::bf16_to_f32(a_row[i]));
            if constexpr (FuseResidual) {
                float bv = FusePostNorm
                    ? ((n_embd <= 2048 ? s_x[i] : ult::finite_or_zero(ult::bf16_to_f32(b_row[i])))
                       * inv_post * ult::finite_or_zero(__ldg(w_post_f32 + i)))
                    : ult::finite_or_zero(ult::bf16_to_f32(b_row[i]));
                if constexpr (FusePostNorm) {
                    bv = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(bv)));
                }
                v = ult::finite_or_zero(v + bv);
                const uint16_t vb = ult::f32_to_bf16(v);
                o_row[i] = vb;
                v = ult::finite_or_zero(ult::bf16_to_f32(vb));
            }
            if (n_embd <= 2048) s_x[i] = v;
            sq = fmaf(v, v, sq);
        }
    }
    sq = ult::warp_reduce_sum(sq);
    if (lid == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lid < 8) ? s_red[lid] : 0.0f;
        t = ult::warp_reduce_sum(t);
        if (lid == 0) {
            const float denom = t / static_cast<float>(n_embd) + eps;
            s_red[0] = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    for (int blk = wid; blk < n_q8; blk += 8) {
        const int idx = (blk << 5) + lid;
        const float h = (n_embd <= 2048)
            ? s_x[idx]
            : ult::finite_or_zero(ult::bf16_to_f32(FuseResidual ? o_row[idx] : a_row[idx]));
        const float x = ult::finite_or_zero(h * inv_rms * ult::finite_or_zero(__ldg(w_next_f32 + idx)));
        ult::quant::warp_quantize_q8_1(x, lid, q_row + blk);
    }
}

/* 3. Fused Q + K + V (+ Gate) M=1..4 GEMV (single weight read across M tokens, persistent!).
 *   - SmallK == true  (K <= 1024): SmemQ8Int4Swiz32[4] (5,120 B), 16-lane dual-row (8 rows/CTA-iter)!
 *   - SmallK == false (K <= 2048): SmemQ8Int4Swiz64[4] (10,240 B), 32-lane (4 rows/CTA-iter). */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, SmallK ? 8 : 6)
void fused_qkv_gate_gemv_m4_kernel(
    const BlockQ4_K* __restrict__ wq,
    const BlockQ4_K* __restrict__ wk,
    const void*      __restrict__ wv,
    int                           wv_is_q6k_soa,
    const BlockQ4_K* __restrict__ wgate,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_q,
    uint16_t*        __restrict__ out_k,
    uint16_t*        __restrict__ out_v,
    uint16_t*        __restrict__ out_gate,
    int                           dim_q,
    int                           dim_kv,
    int                           dim_gate,
    int                           n_blocks,
    int                           M
) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int bid   = static_cast<int>(blockIdx.x);
    const int n_q8  = n_blocks << 3;
    const int k_end = dim_q + dim_kv;
    const int v_end = k_end + dim_kv;
    const int t_end = v_end + dim_gate;

    if constexpr (SmallK) {
        __shared__ SmemQ8Int4Swiz32 s_q8[4];
        const int sub_id   = tid >> 4;
        const int sl       = tid & 15;
        const int stride_g = static_cast<int>(gridDim.x) * 8;
        ult::quant::stage_q8_batch_int4_swiz32_tile<4, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, M, tid);
        __syncthreads();

        for (int g_base = bid * 8; g_base < t_end; g_base += stride_g) {
            const int g_row = g_base + sub_id;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint16_t* dst = nullptr;
            int stride = 0;
            if (g_row < dim_q) {
                q4k_row_dot_m4_sub16_partials(wq + static_cast<size_t>(g_row) * n_blocks, s_q8, n_blocks, sl, M, a0, a1, a2, a3);
                dst = out_q + g_row; stride = dim_q;
            } else if (g_row < k_end) {
                const int row = g_row - dim_q;
                q4k_row_dot_m4_sub16_partials(wk + static_cast<size_t>(row) * n_blocks, s_q8, n_blocks, sl, M, a0, a1, a2, a3);
                dst = out_k + row; stride = dim_kv;
            } else if (g_row < v_end) {
                const int row = g_row - k_end;
                if (wv_is_q6k_soa) {
                    const size_t rstride = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
                    q6k_soa_row_dot_m4_sub16_partials(static_cast<const uint8_t*>(wv) + static_cast<size_t>(row) * rstride,
                                                      s_q8, n_blocks, sl, M, a0, a1, a2, a3);
                } else {
                    q4k_row_dot_m4_sub16_partials(static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(row) * n_blocks,
                                                  s_q8, n_blocks, sl, M, a0, a1, a2, a3);
                }
                dst = out_v + row; stride = dim_kv;
            } else if (g_row < t_end) {
                const int row = g_row - v_end;
                q4k_row_dot_m4_sub16_partials(wgate + static_cast<size_t>(row) * n_blocks, s_q8, n_blocks, sl, M, a0, a1, a2, a3);
                dst = out_gate + row; stride = dim_gate;
            }
            const float r = ult::subwarp16_reduce_sum_4_exact(a0, a1, a2, a3, lane);
            if ((sl & 3) == 0 && dst != nullptr) {
                const int m = sl >> 2;
                if (m < M) dst[m * stride] = ult::f32_to_bf16(r);
            }
        }
    } else {
        __shared__ SmemQ8Int4Swiz64 s_q8[4];
        const int warp_id  = tid >> 5;
        const int stride_g = static_cast<int>(gridDim.x) * 4;
        ult::quant::stage_q8_batch_int4_swiz_tile<4, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, M, tid);
        __syncthreads();

        for (int g_row = bid * 4 + warp_id; g_row < t_end; g_row += stride_g) {
            float r = 0.0f;
            uint16_t* dst = nullptr;
            int stride = 0;
            if (g_row < dim_q) {
                r = q4k_row_dot_m4_int4_swiz(wq + static_cast<size_t>(g_row) * n_blocks, s_q8, n_blocks, lane, M);
                dst = out_q + g_row; stride = dim_q;
            } else if (g_row < k_end) {
                const int row = g_row - dim_q;
                r = q4k_row_dot_m4_int4_swiz(wk + static_cast<size_t>(row) * n_blocks, s_q8, n_blocks, lane, M);
                dst = out_k + row; stride = dim_kv;
            } else if (g_row < v_end) {
                const int row = g_row - k_end;
                if (wv_is_q6k_soa) {
                    const size_t rstride = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
                    r = q6k_soa_row_dot_m4_int4_swiz(static_cast<const uint8_t*>(wv) + static_cast<size_t>(row) * rstride,
                                                     s_q8, n_blocks, lane, M);
                } else {
                    r = q4k_row_dot_m4_int4_swiz(static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(row) * n_blocks,
                                                 s_q8, n_blocks, lane, M);
                }
                dst = out_v + row; stride = dim_kv;
            } else {
                const int row = g_row - v_end;
                r = q4k_row_dot_m4_int4_swiz(wgate + static_cast<size_t>(row) * n_blocks, s_q8, n_blocks, lane, M);
                dst = out_gate + row; stride = dim_gate;
            }
            if ((lane & 7) == 0) {
                const int m = lane >> 3;
                if (m < M) dst[m * stride] = ult::f32_to_bf16(r);
            }
        }
    }
}

/* 4. Wave 10: Interleaved Dual-Row + Persistent Fused Q4_K Gate+Up+SwiGLU -> Direct BlockQ8_1 (M in [1..4]).
 * Loads s_q8[m].load_q4() ONCE per token m and shares it across gate & up (50% fewer LDS.128!).
 *   - SmallK == true  (K <= 1024): SmemQ8Int4Swiz32[4] + s_out = 5,632 B, 16-lane (8 sub-warps x 4 rows).
 *   - SmallK == false (K <= 2048): SmemQ8Int4Swiz64[4] + s_out = 10,752 B, 32-lane (4 warps x 8 rows). */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, SmallK ? 6 : 5)
void gemv_q4k_swiglu_q8_1_m4_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks,
    int                           M
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[4];
    __shared__ float s_out[4][32];

    const int tid      = static_cast<int>(threadIdx.x);
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int bid      = static_cast<int>(blockIdx.x);
    const int n_q8     = n_blocks << 3;
    const int n_out_blks = out_features >> 5;

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<4, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, M, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile<4, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, M, tid);
    }
    __syncthreads();

    for (int blk = bid; blk < n_out_blks; blk += static_cast<int>(gridDim.x)) {
        const int base_row = blk << 5;
        if constexpr (SmallK) {
            const int sub_id = tid >> 4;
            const int sl     = tid & 15;
            const int b      = sl >> 2;
            const int c      = sl & 3;
            const int sh0    = (c & 1) * 16;
            const int i0     = (b << 3) + (2 * c + 0);
            const int i1     = i0 + 1;
#pragma unroll 1
            for (int iter = 0; iter < 4; ++iter) {
                const int local_r = sub_id * 4 + iter;
                const int row     = base_row + local_r;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (row < out_features && b < n_blocks) {
                    const size_t woff = static_cast<size_t>(row) * static_cast<size_t>(n_blocks) + b;
                    const BlockQ4_K* bg = w_gate + woff;
                    const BlockQ4_K* bu = w_up + woff;
                    float dg = 0.f, dmg = 0.f, du = 0.f, dmu = 0.f;
                    uint32_t gd03 = 0u, gm03 = 0u, gd47 = 0u, gm47 = 0u;
                    uint32_t ud03 = 0u, um03 = 0u, ud47 = 0u, um47 = 0u;
                    ult::quant::q4k_load_header_u4_cs(bg, dg, dmg, gd03, gm03, gd47, gm47);
                    ult::quant::q4k_load_header_u4_cs(bu, du, dmu, ud03, um03, ud47, um47);
                    const uint32_t gdp = (c < 2) ? gd03 : gd47, gmp = (c < 2) ? gm03 : gm47;
                    const uint32_t udp = (c < 2) ? ud03 : ud47, ump = (c < 2) ? um03 : um47;
                    const float gsc0 = ult::quant::q4k_u8_to_f32_shift(gdp, sh0), gsc1 = ult::quant::q4k_u8_to_f32_shift(gdp, (sh0 + 8));
                    const float gmn0 = ult::quant::q4k_u8_to_f32_shift(gmp, sh0), gmn1 = ult::quant::q4k_u8_to_f32_shift(gmp, (sh0 + 8));
                    const float usc0 = ult::quant::q4k_u8_to_f32_shift(udp, sh0), usc1 = ult::quant::q4k_u8_to_f32_shift(udp, (sh0 + 8));
                    const float umn0 = ult::quant::q4k_u8_to_f32_shift(ump, sh0), umn1 = ult::quant::q4k_u8_to_f32_shift(ump, (sh0 + 8));
                    const uint4 vg0 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32);
                    const uint4 vg1 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32 + 16);
                    const uint4 vu0 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32);
                    const uint4 vu1 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32 + 16);
                    const int32_t g0l_x = static_cast<int32_t>(vg0.x & 0x0F0F0F0Fu);
                    const int32_t g0l_y = static_cast<int32_t>(vg0.y & 0x0F0F0F0Fu);
                    const int32_t g0l_z = static_cast<int32_t>(vg0.z & 0x0F0F0F0Fu);
                    const int32_t g0l_w = static_cast<int32_t>(vg0.w & 0x0F0F0F0Fu);
                    const int32_t g0h_x = static_cast<int32_t>((vg0.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_y = static_cast<int32_t>((vg0.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_z = static_cast<int32_t>((vg0.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_w = static_cast<int32_t>((vg0.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0l_x = static_cast<int32_t>(vu0.x & 0x0F0F0F0Fu);
                    const int32_t u0l_y = static_cast<int32_t>(vu0.y & 0x0F0F0F0Fu);
                    const int32_t u0l_z = static_cast<int32_t>(vu0.z & 0x0F0F0F0Fu);
                    const int32_t u0l_w = static_cast<int32_t>(vu0.w & 0x0F0F0F0Fu);
                    const int32_t u0h_x = static_cast<int32_t>((vu0.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_y = static_cast<int32_t>((vu0.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_z = static_cast<int32_t>((vu0.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_w = static_cast<int32_t>((vu0.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1l_x = static_cast<int32_t>(vg1.x & 0x0F0F0F0Fu);
                    const int32_t g1l_y = static_cast<int32_t>(vg1.y & 0x0F0F0F0Fu);
                    const int32_t g1l_z = static_cast<int32_t>(vg1.z & 0x0F0F0F0Fu);
                    const int32_t g1l_w = static_cast<int32_t>(vg1.w & 0x0F0F0F0Fu);
                    const int32_t g1h_x = static_cast<int32_t>((vg1.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_y = static_cast<int32_t>((vg1.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_z = static_cast<int32_t>((vg1.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_w = static_cast<int32_t>((vg1.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1l_x = static_cast<int32_t>(vu1.x & 0x0F0F0F0Fu);
                    const int32_t u1l_y = static_cast<int32_t>(vu1.y & 0x0F0F0F0Fu);
                    const int32_t u1l_z = static_cast<int32_t>(vu1.z & 0x0F0F0F0Fu);
                    const int32_t u1l_w = static_cast<int32_t>(vu1.w & 0x0F0F0F0Fu);
                    const int32_t u1h_x = static_cast<int32_t>((vu1.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_y = static_cast<int32_t>((vu1.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_z = static_cast<int32_t>((vu1.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_w = static_cast<int32_t>((vu1.w >> 4) & 0x0F0F0F0Fu);
                    auto eval_m = [&](int m, float& ag, float& au) {
                        int32_t dgt0 = 0, dgt1 = 0, dut0 = 0, dut1 = 0;
                        uint4 xa = s_q8[m].load_q4(i0, 0);
                        uint4 xb = s_q8[m].load_q4(i1, 0);
                        dgt0 = ult::quant::dp4a(g0l_x, static_cast<int32_t>(xa.x), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_x, static_cast<int32_t>(xb.x), dgt1);
                        dut0 = ult::quant::dp4a(u0l_x, static_cast<int32_t>(xa.x), dut0);
                        dut1 = ult::quant::dp4a(u0h_x, static_cast<int32_t>(xb.x), dut1);
                        dgt0 = ult::quant::dp4a(g0l_y, static_cast<int32_t>(xa.y), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_y, static_cast<int32_t>(xb.y), dgt1);
                        dut0 = ult::quant::dp4a(u0l_y, static_cast<int32_t>(xa.y), dut0);
                        dut1 = ult::quant::dp4a(u0h_y, static_cast<int32_t>(xb.y), dut1);
                        dgt0 = ult::quant::dp4a(g0l_z, static_cast<int32_t>(xa.z), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_z, static_cast<int32_t>(xb.z), dgt1);
                        dut0 = ult::quant::dp4a(u0l_z, static_cast<int32_t>(xa.z), dut0);
                        dut1 = ult::quant::dp4a(u0h_z, static_cast<int32_t>(xb.z), dut1);
                        dgt0 = ult::quant::dp4a(g0l_w, static_cast<int32_t>(xa.w), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_w, static_cast<int32_t>(xb.w), dgt1);
                        dut0 = ult::quant::dp4a(u0l_w, static_cast<int32_t>(xa.w), dut0);
                        dut1 = ult::quant::dp4a(u0h_w, static_cast<int32_t>(xb.w), dut1);
                        xa = s_q8[m].load_q4(i0, 1);
                        xb = s_q8[m].load_q4(i1, 1);
                        dgt0 = ult::quant::dp4a(g1l_x, static_cast<int32_t>(xa.x), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_x, static_cast<int32_t>(xb.x), dgt1);
                        dut0 = ult::quant::dp4a(u1l_x, static_cast<int32_t>(xa.x), dut0);
                        dut1 = ult::quant::dp4a(u1h_x, static_cast<int32_t>(xb.x), dut1);
                        dgt0 = ult::quant::dp4a(g1l_y, static_cast<int32_t>(xa.y), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_y, static_cast<int32_t>(xb.y), dgt1);
                        dut0 = ult::quant::dp4a(u1l_y, static_cast<int32_t>(xa.y), dut0);
                        dut1 = ult::quant::dp4a(u1h_y, static_cast<int32_t>(xb.y), dut1);
                        dgt0 = ult::quant::dp4a(g1l_z, static_cast<int32_t>(xa.z), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_z, static_cast<int32_t>(xb.z), dgt1);
                        dut0 = ult::quant::dp4a(u1l_z, static_cast<int32_t>(xa.z), dut0);
                        dut1 = ult::quant::dp4a(u1h_z, static_cast<int32_t>(xb.z), dut1);
                        dgt0 = ult::quant::dp4a(g1l_w, static_cast<int32_t>(xa.w), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_w, static_cast<int32_t>(xb.w), dgt1);
                        dut0 = ult::quant::dp4a(u1l_w, static_cast<int32_t>(xa.w), dut0);
                        dut1 = ult::quant::dp4a(u1h_w, static_cast<int32_t>(xb.w), dut1);
                        const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
                        const float sx0 = s_q8[m].load_s(i0), sx1 = s_q8[m].load_s(i1);
                        ag = fmaf(dg, fmaf(gsc0 * dx0, ult::quant::tcb::i32_to_f32_magic(dgt0), gsc1 * dx1 * ult::quant::tcb::i32_to_f32_magic(dgt1)),
                                  -dmg * fmaf(gmn0, sx0, gmn1 * sx1));
                        au = fmaf(du, fmaf(usc0 * dx0, ult::quant::tcb::i32_to_f32_magic(dut0), usc1 * dx1 * ult::quant::tcb::i32_to_f32_magic(dut1)),
                                  -dmu * fmaf(umn0, sx0, umn1 * sx1));
                    };
                    eval_m(0, g0, u0);
                    if (M > 1) eval_m(1, g1, u1);
                    if (M > 2) eval_m(2, g2, u2);
                    if (M > 3) eval_m(3, g3, u3);
                }
                const float g = ult::subwarp16_reduce_sum_4_exact(g0, g1, g2, g3, lane);
                const float u = ult::subwarp16_reduce_sum_4_exact(u0, u1, u2, u3, lane);
                if ((sl & 3) == 0) {
                    const int m = sl >> 2;
                    if (m < M) s_out[m][local_r] = (row < out_features) ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g) * u)) : 0.0f;
                }
            }
        } else {
            const int b_lane = lane >> 2;
            const int c      = lane & 3;
            const int sh0    = (c & 1) * 16;
#pragma unroll 1
            for (int iter = 0; iter < 8; ++iter) {
                const int local_r = wid * 8 + iter;
                const int row     = base_row + local_r;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (row < out_features) {
                    const size_t woff = static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
                    for (int b = b_lane; b < n_blocks; b += 8) {
                        const BlockQ4_K* bg = w_gate + woff + b;
                        const BlockQ4_K* bu = w_up + woff + b;
                        float dg = 0.f, dmg = 0.f, du = 0.f, dmu = 0.f;
                        uint32_t gd03 = 0u, gm03 = 0u, gd47 = 0u, gm47 = 0u;
                        uint32_t ud03 = 0u, um03 = 0u, ud47 = 0u, um47 = 0u;
                        ult::quant::q4k_load_header_u4_cs(bg, dg, dmg, gd03, gm03, gd47, gm47);
                        ult::quant::q4k_load_header_u4_cs(bu, du, dmu, ud03, um03, ud47, um47);
                        const uint32_t gdp = (c < 2) ? gd03 : gd47, gmp = (c < 2) ? gm03 : gm47;
                        const uint32_t udp = (c < 2) ? ud03 : ud47, ump = (c < 2) ? um03 : um47;
                        const float gsc0 = ult::quant::q4k_u8_to_f32_shift(gdp, sh0), gsc1 = ult::quant::q4k_u8_to_f32_shift(gdp, (sh0 + 8));
                        const float gmn0 = ult::quant::q4k_u8_to_f32_shift(gmp, sh0), gmn1 = ult::quant::q4k_u8_to_f32_shift(gmp, (sh0 + 8));
                        const float usc0 = ult::quant::q4k_u8_to_f32_shift(udp, sh0), usc1 = ult::quant::q4k_u8_to_f32_shift(udp, (sh0 + 8));
                        const float umn0 = ult::quant::q4k_u8_to_f32_shift(ump, sh0), umn1 = ult::quant::q4k_u8_to_f32_shift(ump, (sh0 + 8));
                        const uint4 vg0 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32);
                        const uint4 vg1 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32 + 16);
                        const uint4 vu0 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32);
                        const uint4 vu1 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32 + 16);
                        const int i0 = (b << 3) + (2 * c + 0);
                        const int i1 = i0 + 1;
                        auto eval_m = [&](int m, float& ag, float& au) {
                            int32_t dgt0 = 0, dgt1 = 0, dut0 = 0, dut1 = 0;
                            uint4 xa = s_q8[m].load_q4(i0, 0);
                            uint4 xb = s_q8[m].load_q4(i1, 0);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg0.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu0.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg0.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu0.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg0.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu0.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg0.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu0.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dut1);
                            xa = s_q8[m].load_q4(i0, 1);
                            xb = s_q8[m].load_q4(i1, 1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg1.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu1.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg1.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu1.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg1.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu1.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg1.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu1.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dut1);
                            const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
                            const float sx0 = s_q8[m].load_s(i0), sx1 = s_q8[m].load_s(i1);
                            ag += fmaf(dg, fmaf(gsc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dgt0), gsc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dgt1)),
                                       -dmg * fmaf(gmn0, sx0, gmn1 * sx1));
                            au += fmaf(du, fmaf(usc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dut0), usc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dut1)),
                                       -dmu * fmaf(umn0, sx0, umn1 * sx1));
                        };
                        eval_m(0, g0, u0);
                        if (M > 1) eval_m(1, g1, u1);
                        if (M > 2) eval_m(2, g2, u2);
                        if (M > 3) eval_m(3, g3, u3);
                    }
                }
                const float g = ult::warp_reduce_sum_4_exact(g0, g1, g2, g3, lane);
                const float u = ult::warp_reduce_sum_4_exact(u0, u1, u2, u3, lane);
                if ((lane & 7) == 0) {
                    const int m = lane >> 3;
                    if (m < M) s_out[m][local_r] = (row < out_features) ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g) * u)) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (wid < M) {
            ult::quant::warp_quantize_q8_1(s_out[wid][lane], lane, out_q8 + static_cast<size_t>(wid) * n_out_blks + blk);
        }
        if (blk + static_cast<int>(gridDim.x) < n_out_blks) __syncthreads();
    }
}

/* 5. Wave 11: 32-Thread (1 warp = 1 Q8_1 block = 32/64 CTAs across all 28 SMs!)
 * Sequential-Exact Batched ShortConv Ring Buffer + L==3 register-hoisted fast path. */
__global__ __launch_bounds__(32, 16)
void shortconv_gated_q8_1_ring_batch_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv,
    float*          __restrict__ state,
    float*          __restrict__ snap_out,
    float*          __restrict__ bx_out,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          H,
    int                          L,
    int                          M
) {
    const int lid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int i   = (blk << 5) + lid;
    if (L <= 0 || H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const int hist_len = L - 1;
    const int n_q8     = H >> 5;
    const float* wc    = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);

    if (L == 3) {
        float st0 = state[i];
        float st1 = state[static_cast<size_t>(H) + i];
        if (snap_out != nullptr) {
            snap_out[i] = st0;
            snap_out[static_cast<size_t>(H) + i] = st1;
        }
        const float w0 = __ldg(wc + 0), w1 = __ldg(wc + 1), w2 = __ldg(wc + 2);
        for (int m = 0; m < M; ++m) {
            const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * static_cast<size_t>(3 * H);
            const float b_g = ult::bf16_to_f32(__ldg(bcx_m + i));
            const float c_g = ult::bf16_to_f32(__ldg(bcx_m + H + i));
            const float x_v = ult::bf16_to_f32(__ldg(bcx_m + 2 * H + i));
            const float bx  = b_g * x_v;
            if (bx_out != nullptr) {
                bx_out[static_cast<size_t>(m) * static_cast<size_t>(H) + i] = bx;
            }
            const int cur_slot = (base_pos + m) & 1;
            const float t0 = (cur_slot == 0) ? st0 : st1;
            const float t1 = (cur_slot == 0) ? st1 : st0;
            const float acc = fmaf(bx, w2, fmaf(t1, w1, fmaf(t0, w0, 0.0f)));
            if (cur_slot == 0) st0 = bx; else st1 = bx;
            ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
        }
        state[i] = st0;
        state[static_cast<size_t>(H) + i] = st1;
        return;
    }

    if (hist_len > 0 && snap_out != nullptr) {
        for (int k = 0; k < hist_len; ++k) {
            snap_out[static_cast<size_t>(k) * static_cast<size_t>(H) + i] =
                state[static_cast<size_t>(k) * static_cast<size_t>(H) + i];
        }
    }

    for (int m = 0; m < M; ++m) {
        const uint16_t* bcx_m = bcx + static_cast<size_t>(m) * static_cast<size_t>(3 * H);
        const float b_g = ult::bf16_to_f32(__ldg(bcx_m + i));
        const float c_g = ult::bf16_to_f32(__ldg(bcx_m + H + i));
        const float x_v = ult::bf16_to_f32(__ldg(bcx_m + 2 * H + i));
        const float bx  = b_g * x_v;
        if (bx_out != nullptr) {
            bx_out[static_cast<size_t>(m) * static_cast<size_t>(H) + i] = bx;
        }

        float acc = 0.0f;
        if (hist_len > 0) {
            const int pos = base_pos + m;
            const int cur_slot = ((pos % hist_len) + hist_len) % hist_len;
            for (int k = 0; k < hist_len; ++k) {
                const int slot = (cur_slot + k) % hist_len;
                acc = fmaf(state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i], __ldg(wc + k), acc);
            }
            acc = fmaf(bx, __ldg(wc + hist_len), acc);
            state[static_cast<size_t>(cur_slot) * static_cast<size_t>(H) + i] = bx;
        } else {
            acc = bx * __ldg(wc + 0);
        }
        ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + static_cast<size_t>(m) * n_q8 + blk);
    }
}

/* 6. O(1)-launch ShortConv snapshot + k-step replay rollback (proven in SpeculativeKvRollback). */
__global__ __launch_bounds__(256, 4)
void shortconv_rollback_replay_kernel(
    const float* __restrict__ snap_in,
    const float* __restrict__ bx_in,
    float*       __restrict__ state,
    int                       base_pos,
    int                       H,
    int                       L,
    int                       n_accept
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= H || L <= 1) return;
    const int hist_len = L - 1;
    for (int k = 0; k < hist_len; ++k) {
        state[static_cast<size_t>(k) * static_cast<size_t>(H) + i] =
            snap_in[static_cast<size_t>(k) * static_cast<size_t>(H) + i];
    }
    for (int m = 0; m < n_accept; ++m) {
        const int pos = base_pos + m;
        const int cur_slot = ((pos % hist_len) + hist_len) % hist_len;
        state[static_cast<size_t>(cur_slot) * static_cast<size_t>(H) + i] =
            bx_in[static_cast<size_t>(m) * static_cast<size_t>(H) + i];
    }
}

/* 7a. Wave 28 (Prefill V7): Templated 128t (4 heads/CTA -> 0% wasted warps for 20 & 24 heads)
 *     vectorized QK RMSNorm + Precomputed NEOX RoPE LUT + FP16/Q8_0 KV write. */
template <int HD, bool Q8Kv = false, bool KvOnly = false>
__global__ __launch_bounds__(128, 8)
void qk_norm_rope_lut_kv_batch_vec_kernel(
    uint16_t*       __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const float*    __restrict__ q_norm_w,
    const float*    __restrict__ k_norm_w,
    const float2*   __restrict__ rope_lut,
    void*           __restrict__ k_cache_v,
    void*           __restrict__ v_cache_v,
    uint16_t*       __restrict__ k_scale_f16,
    uint16_t*       __restrict__ v_scale_f16,
    int                          base_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    float                        eps,
    int                          kv_cap,
    int                          kv_ring_mask
) {
    static_assert(HD == 64 || HD == 128, "Vectorized QK norm/RoPE supports HD in {64, 128}");
    constexpr int kHalf = HD >> 1;
    const int m   = static_cast<int>(blockIdx.y);
    const int pos = base_pos + m;
    if (pos < 0 || pos >= max_ctx) return;

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int tid = static_cast<int>(threadIdx.x) & 31;
    const int h   = KvOnly ? (n_q + static_cast<int>(blockIdx.x) * 4 + wid)
                           : (static_cast<int>(blockIdx.x) * 4 + wid);
    if (h >= n_q + n_kv) return;

    const float2* cs_row = rope_lut + static_cast<size_t>(pos) * static_cast<size_t>(kHalf);
    auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return ult::ptx::cvt_rn_bf16x2_f32(lo, hi);
#else
        return static_cast<uint32_t>(ult::f32_to_bf16(lo)) |
               (static_cast<uint32_t>(ult::f32_to_bf16(hi)) << 16);
#endif
    };
    auto pack_f16x2 = [](float lo, float hi) -> uint32_t {
        const __half2 h2 = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&h2);
    };
    auto pack_i8x2 = [](int8_t a, int8_t b) -> uint16_t {
        return static_cast<uint16_t>(static_cast<uint8_t>(a)) |
               (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8);
    };

    if constexpr (HD == 128) {
        const int i0 = tid * 2;
        if constexpr (!KvOnly) {
            if (h < n_q) {
                uint16_t* qh = q_bf16 + (static_cast<size_t>(m) * n_q + h) * HD;
                const uint32_t q_lo = *reinterpret_cast<const uint32_t*>(qh + i0);
                const uint32_t q_hi = *reinterpret_cast<const uint32_t*>(qh + 64 + i0);
                const float q0 = ult::bf16_to_f32(static_cast<uint16_t>(q_lo & 0xFFFFu));
                const float q1 = ult::bf16_to_f32(static_cast<uint16_t>(q_lo >> 16));
                const float q2 = ult::bf16_to_f32(static_cast<uint16_t>(q_hi & 0xFFFFu));
                const float q3 = ult::bf16_to_f32(static_cast<uint16_t>(q_hi >> 16));
                float sq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
                sq = ult::warp_reduce_sum(sq);
                const float inv = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
                const float2 w_lo = __ldg(reinterpret_cast<const float2*>(q_norm_w + i0));
                const float2 w_hi = __ldg(reinterpret_cast<const float2*>(q_norm_w + 64 + i0));
                const float4 cs   = __ldg(reinterpret_cast<const float4*>(cs_row) + tid);
                const float x0 = q0 * inv * w_lo.x;
                const float x2 = q2 * inv * w_hi.x;
                const float x1 = q1 * inv * w_lo.y;
                const float x3 = q3 * inv * w_hi.y;
                const float r0 = fmaf(x0, cs.x, -x2 * cs.y);
                const float r2 = fmaf(x0, cs.y,  x2 * cs.x);
                const float r1 = fmaf(x1, cs.z, -x3 * cs.w);
                const float r3 = fmaf(x1, cs.w,  x3 * cs.z);
                *reinterpret_cast<uint32_t*>(qh + i0)      = pack_bf16x2(r0, r1);
                *reinterpret_cast<uint32_t*>(qh + 64 + i0) = pack_bf16x2(r2, r3);
                return;
            }
        }
        {
            const int kv = h - n_q;
            const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
            const int slot = kv_ring_mask ? (pos & kv_ring_mask) : pos;
            const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * HD;
            const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * HD;
            const size_t kv_tok_idx = static_cast<size_t>(kv) * stride_kv + slot;

            const uint32_t k_lo = __ldg(reinterpret_cast<const uint32_t*>(kh + i0));
            const uint32_t k_hi = __ldg(reinterpret_cast<const uint32_t*>(kh + 64 + i0));
            const float k0 = ult::bf16_to_f32(static_cast<uint16_t>(k_lo & 0xFFFFu));
            const float k1 = ult::bf16_to_f32(static_cast<uint16_t>(k_lo >> 16));
            const float k2 = ult::bf16_to_f32(static_cast<uint16_t>(k_hi & 0xFFFFu));
            const float k3 = ult::bf16_to_f32(static_cast<uint16_t>(k_hi >> 16));
            float sq = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
            const float2 w_lo = __ldg(reinterpret_cast<const float2*>(k_norm_w + i0));
            const float2 w_hi = __ldg(reinterpret_cast<const float2*>(k_norm_w + 64 + i0));
            const float4 cs   = __ldg(reinterpret_cast<const float4*>(cs_row) + tid);
            const float x0 = k0 * inv * w_lo.x;
            const float x2 = k2 * inv * w_hi.x;
            const float x1 = k1 * inv * w_lo.y;
            const float x3 = k3 * inv * w_hi.y;
            const float rk0 = fmaf(x0, cs.x, -x2 * cs.y);
            const float rk2 = fmaf(x0, cs.y,  x2 * cs.x);
            const float rk1 = fmaf(x1, cs.z, -x3 * cs.w);
            const float rk3 = fmaf(x1, cs.w,  x3 * cs.z);

            const uint32_t v_lo = __ldg(reinterpret_cast<const uint32_t*>(vh + i0));
            const uint32_t v_hi = __ldg(reinterpret_cast<const uint32_t*>(vh + 64 + i0));
            const float rv0 = ult::bf16_to_f32(static_cast<uint16_t>(v_lo & 0xFFFFu));
            const float rv1 = ult::bf16_to_f32(static_cast<uint16_t>(v_lo >> 16));
            const float rv2 = ult::bf16_to_f32(static_cast<uint16_t>(v_hi & 0xFFFFu));
            const float rv3 = ult::bf16_to_f32(static_cast<uint16_t>(v_hi >> 16));

            if constexpr (!Q8Kv) {
                uint16_t* kd = static_cast<uint16_t*>(k_cache_v) + kv_tok_idx * HD;
                uint16_t* vd = static_cast<uint16_t*>(v_cache_v) + kv_tok_idx * HD;
                *reinterpret_cast<uint32_t*>(kd + i0)      = pack_f16x2(rk0, rk1);
                *reinterpret_cast<uint32_t*>(kd + 64 + i0) = pack_f16x2(rk2, rk3);
                *reinterpret_cast<uint32_t*>(vd + i0)      = pack_f16x2(rv0, rv1);
                *reinterpret_cast<uint32_t*>(vd + 64 + i0) = pack_f16x2(rv2, rv3);
            } else {
                const float k_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1))),
                                          fmaxf(fabsf(ult::finite_or_zero(rk2)), fabsf(ult::finite_or_zero(rk3))));
                const float v_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1))),
                                          fmaxf(fabsf(ult::finite_or_zero(rv2)), fabsf(ult::finite_or_zero(rv3))));
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                int8_t* kdq = static_cast<int8_t*>(k_cache_v) + kv_tok_idx * HD;
                int8_t* vdq = static_cast<int8_t*>(v_cache_v) + kv_tok_idx * HD;
                *reinterpret_cast<uint16_t*>(kdq + i0)      = pack_i8x2(kv_q8_pack_i8(rk0, inv_k), kv_q8_pack_i8(rk1, inv_k));
                *reinterpret_cast<uint16_t*>(kdq + 64 + i0) = pack_i8x2(kv_q8_pack_i8(rk2, inv_k), kv_q8_pack_i8(rk3, inv_k));
                *reinterpret_cast<uint16_t*>(vdq + i0)      = pack_i8x2(kv_q8_pack_i8(rv0, inv_v), kv_q8_pack_i8(rv1, inv_v));
                *reinterpret_cast<uint16_t*>(vdq + 64 + i0) = pack_i8x2(kv_q8_pack_i8(rv2, inv_v), kv_q8_pack_i8(rv3, inv_v));
                if (tid == 0) {
                    k_scale_f16[kv_tok_idx] = ks_u;
                    v_scale_f16[kv_tok_idx] = vs_u;
                }
            }
        }
    } else {
        if constexpr (!KvOnly) {
            if (h < n_q) {
                uint16_t* qh = q_bf16 + (static_cast<size_t>(m) * n_q + h) * HD;
                const float q0 = ult::bf16_to_f32(qh[tid]);
                const float q1 = ult::bf16_to_f32(qh[tid + 32]);
                float sq = fmaf(q0, q0, q1 * q1);
                sq = ult::warp_reduce_sum(sq);
                const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, eps));
                const float x0 = q0 * inv * __ldg(q_norm_w + tid);
                const float x1 = q1 * inv * __ldg(q_norm_w + tid + 32);
                const float2 cs = __ldg(cs_row + tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                qh[tid]      = ult::ptx::cvt_rn_bf16_f32(fmaf(x0, cs.x, -x1 * cs.y));
                qh[tid + 32] = ult::ptx::cvt_rn_bf16_f32(fmaf(x0, cs.y,  x1 * cs.x));
#else
                qh[tid]      = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
                qh[tid + 32] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
#endif
                return;
            }
        }
        {
            const int kv = h - n_q;
            const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
            const int slot = kv_ring_mask ? (pos & kv_ring_mask) : pos;
            const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * HD;
            const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * HD;
            const size_t kv_tok_idx = static_cast<size_t>(kv) * stride_kv + slot;

            const float k0 = ult::bf16_to_f32(__ldg(kh + tid));
            const float k1 = ult::bf16_to_f32(__ldg(kh + tid + 32));
            float sq = fmaf(k0, k0, k1 * k1);
            sq = ult::warp_reduce_sum(sq);
            const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, eps));
            const float x0 = k0 * inv * __ldg(k_norm_w + tid);
            const float x1 = k1 * inv * __ldg(k_norm_w + tid + 32);
            const float2 cs = __ldg(cs_row + tid);
            const float rk0 = fmaf(x0, cs.x, -x1 * cs.y);
            const float rk1 = fmaf(x0, cs.y,  x1 * cs.x);
            const float rv0 = ult::bf16_to_f32(__ldg(vh + tid));
            const float rv1 = ult::bf16_to_f32(__ldg(vh + tid + 32));
            if constexpr (!Q8Kv) {
                uint16_t* kd = static_cast<uint16_t*>(k_cache_v) + kv_tok_idx * HD;
                uint16_t* vd = static_cast<uint16_t*>(v_cache_v) + kv_tok_idx * HD;
                kd[tid]      = ult::f32_to_f16(rk0);
                kd[tid + 32] = ult::f32_to_f16(rk1);
                vd[tid]      = ult::f32_to_f16(rv0);
                vd[tid + 32] = ult::f32_to_f16(rv1);
            } else {
                const float k_loc = fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1)));
                const float v_loc = fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1)));
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                int8_t* kdq = static_cast<int8_t*>(k_cache_v) + kv_tok_idx * HD;
                int8_t* vdq = static_cast<int8_t*>(v_cache_v) + kv_tok_idx * HD;
                kdq[tid]      = kv_q8_pack_i8(rk0, inv_k);
                kdq[tid + 32] = kv_q8_pack_i8(rk1, inv_k);
                vdq[tid]      = kv_q8_pack_i8(rv0, inv_v);
                vdq[tid + 32] = kv_q8_pack_i8(rv1, inv_v);
                if (tid == 0) {
                    k_scale_f16[kv_tok_idx] = ks_u;
                    v_scale_f16[kv_tok_idx] = vs_u;
                }
            }
        }
    }
}

/* 7. Batched QK RMSNorm + Precomputed NEOX RoPE LUT + FP16 KV write V2.
 *    256 threads (8 warps/CTA = 8 heads/CTA), single-pass register-resident path for HD in {64, 128}. */
template <bool Q8Kv = false>
__global__ __launch_bounds__(256, 4)
void qk_norm_rope_lut_kv_batch_kernel(
    uint16_t*       __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const float*    __restrict__ q_norm_w,
    const float*    __restrict__ k_norm_w,
    const float2*   __restrict__ rope_lut,
    void*           __restrict__ k_cache_v,
    void*           __restrict__ v_cache_v,
    uint16_t*       __restrict__ k_scale_f16,
    uint16_t*       __restrict__ v_scale_f16,
    int                          base_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          head_dim,
    float                        eps,
    int                          kv_cap,
    int                          kv_ring_mask
) {
    uint16_t* k_cache_f16 = static_cast<uint16_t*>(k_cache_v);
    uint16_t* v_cache_f16 = static_cast<uint16_t*>(v_cache_v);
    int8_t*   k_cache_q8  = static_cast<int8_t*>(k_cache_v);
    int8_t*   v_cache_q8  = static_cast<int8_t*>(v_cache_v);
    if (head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) return;
    const int m   = static_cast<int>(blockIdx.y);
    const int pos = base_pos + m;
    if (pos < 0 || pos >= max_ctx) return;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int tid  = static_cast<int>(threadIdx.x) & 31;
    const int h    = static_cast<int>(blockIdx.x) * 8 + wid;
    if (h >= n_q + n_kv) return;

    const int half = head_dim >> 1;
    const float2* cs_row = rope_lut + static_cast<size_t>(pos) * static_cast<size_t>(half);

    if (head_dim == 64 || head_dim == 128) {
        if (h < n_q) {
            uint16_t* qh = q_bf16 + (static_cast<size_t>(m) * n_q + h) * head_dim;
            const float q0 = ult::bf16_to_f32(qh[tid]);
            const float q1 = ult::bf16_to_f32(qh[tid + half]);
            float sq = fmaf(q0, q0, 0.0f);
            float q2 = 0.0f, q3 = 0.0f;
            if (head_dim == 128) {
                q2 = ult::bf16_to_f32(qh[tid + 32]);
                q3 = ult::bf16_to_f32(qh[tid + 96]);
                sq = fmaf(q2, q2, sq);
            }
            sq = fmaf(q1, q1, sq);
            if (head_dim == 128) {
                sq = fmaf(q3, q3, sq);
            }
            sq = ult::warp_reduce_sum(sq);
            const float inv_hd = (head_dim == 64) ? (1.0f / 64.0f) : (1.0f / 128.0f);
            const float inv = rsqrtf(fmaf(sq, inv_hd, eps));
            {
                const float x0 = q0 * inv * __ldg(q_norm_w + tid);
                const float x1 = q1 * inv * __ldg(q_norm_w + tid + half);
                const float2 cs = __ldg(cs_row + tid);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                qh[tid]        = ult::ptx::cvt_rn_bf16_f32(fmaf(x0, cs.x, -x1 * cs.y));
                qh[tid + half] = ult::ptx::cvt_rn_bf16_f32(fmaf(x0, cs.y,  x1 * cs.x));
#else
                qh[tid]        = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
                qh[tid + half] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
#endif
            }
            if (head_dim == 128) {
                const float x0 = q2 * inv * __ldg(q_norm_w + tid + 32);
                const float x1 = q3 * inv * __ldg(q_norm_w + tid + 96);
                const float2 cs = __ldg(cs_row + tid + 32);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                qh[tid + 32] = ult::ptx::cvt_rn_bf16_f32(fmaf(x0, cs.x, -x1 * cs.y));
                qh[tid + 96] = ult::ptx::cvt_rn_bf16_f32(fmaf(x0, cs.y,  x1 * cs.x));
#else
                qh[tid + 32] = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
                qh[tid + 96] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
#endif
            }
        } else {
            const int kv = h - n_q;
            const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
            const int slot = kv_ring_mask ? (pos & kv_ring_mask) : pos;
            const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
            const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
            const size_t kv_tok_idx = static_cast<size_t>(kv) * stride_kv + slot;
            uint16_t* kd = k_cache_f16 + kv_tok_idx * head_dim;
            uint16_t* vd = v_cache_f16 + kv_tok_idx * head_dim;

            const float k0 = ult::bf16_to_f32(__ldg(kh + tid));
            const float k1 = ult::bf16_to_f32(__ldg(kh + tid + half));
            float sq = fmaf(k0, k0, 0.0f);
            float k2 = 0.0f, k3 = 0.0f;
            if (head_dim == 128) {
                k2 = ult::bf16_to_f32(__ldg(kh + tid + 32));
                k3 = ult::bf16_to_f32(__ldg(kh + tid + 96));
                sq = fmaf(k2, k2, sq);
            }
            sq = fmaf(k1, k1, sq);
            if (head_dim == 128) {
                sq = fmaf(k3, k3, sq);
            }
            sq = ult::warp_reduce_sum(sq);
            const float inv_hd = (head_dim == 64) ? (1.0f / 64.0f) : (1.0f / 128.0f);
            const float inv = rsqrtf(fmaf(sq, inv_hd, eps));
            const float x0a = k0 * inv * __ldg(k_norm_w + tid);
            const float x1a = k1 * inv * __ldg(k_norm_w + tid + half);
            const float2 csa = __ldg(cs_row + tid);
            const float rk0 = fmaf(x0a, csa.x, -x1a * csa.y);
            const float rk1 = fmaf(x0a, csa.y,  x1a * csa.x);
            const float rv0 = ult::bf16_to_f32(__ldg(vh + tid));
            const float rv1 = ult::bf16_to_f32(__ldg(vh + tid + half));
            float rk2 = 0.0f, rk3 = 0.0f, rv2 = 0.0f, rv3 = 0.0f;
            if (head_dim == 128) {
                const float x0b = k2 * inv * __ldg(k_norm_w + tid + 32);
                const float x1b = k3 * inv * __ldg(k_norm_w + tid + 96);
                const float2 csb = __ldg(cs_row + tid + 32);
                rk2 = fmaf(x0b, csb.x, -x1b * csb.y);
                rk3 = fmaf(x0b, csb.y,  x1b * csb.x);
                rv2 = ult::bf16_to_f32(__ldg(vh + tid + 32));
                rv3 = ult::bf16_to_f32(__ldg(vh + tid + 96));
            }
            if constexpr (!Q8Kv) {
                kd[tid]        = ult::f32_to_f16(rk0);
                kd[tid + half] = ult::f32_to_f16(rk1);
                vd[tid]        = ult::f32_to_f16(rv0);
                vd[tid + half] = ult::f32_to_f16(rv1);
                if (head_dim == 128) {
                    kd[tid + 32] = ult::f32_to_f16(rk2);
                    kd[tid + 96] = ult::f32_to_f16(rk3);
                    vd[tid + 32] = ult::f32_to_f16(rv2);
                    vd[tid + 96] = ult::f32_to_f16(rv3);
                }
            } else {
                const float k_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1))),
                                          fmaxf(fabsf(ult::finite_or_zero(rk2)), fabsf(ult::finite_or_zero(rk3))));
                const float v_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1))),
                                          fmaxf(fabsf(ult::finite_or_zero(rv2)), fabsf(ult::finite_or_zero(rv3))));
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                int8_t* kdq = k_cache_q8 + kv_tok_idx * head_dim;
                int8_t* vdq = v_cache_q8 + kv_tok_idx * head_dim;
                kdq[tid]        = kv_q8_pack_i8(rk0, inv_k);
                kdq[tid + half] = kv_q8_pack_i8(rk1, inv_k);
                vdq[tid]        = kv_q8_pack_i8(rv0, inv_v);
                vdq[tid + half] = kv_q8_pack_i8(rv1, inv_v);
                if (head_dim == 128) {
                    kdq[tid + 32] = kv_q8_pack_i8(rk2, inv_k);
                    kdq[tid + 96] = kv_q8_pack_i8(rk3, inv_k);
                    vdq[tid + 32] = kv_q8_pack_i8(rv2, inv_v);
                    vdq[tid + 96] = kv_q8_pack_i8(rv3, inv_v);
                }
                if (tid == 0) {
                    k_scale_f16[kv_tok_idx] = ks_u;
                    v_scale_f16[kv_tok_idx] = vs_u;
                }
            }
        }
        return;
    }

    if (h < n_q) {
        uint16_t* qh = q_bf16 + (static_cast<size_t>(m) * n_q + h) * head_dim;
        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += 32) {
            const float v = ult::bf16_to_f32(qh[i]);
            sq = fmaf(v, v, sq);
        }
        sq = ult::warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
        for (int i = tid; i < half; i += 32) {
            const float x0 = ult::bf16_to_f32(qh[i]) * inv * q_norm_w[i];
            const float x1 = ult::bf16_to_f32(qh[i + half]) * inv * q_norm_w[i + half];
            const float2 cs = __ldg(cs_row + i);
            qh[i]        = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
            qh[i + half] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
        }
    } else {
        const int kv = h - n_q;
        if (kv >= n_kv) return;
        const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
        const int slot = kv_ring_mask ? (pos & kv_ring_mask) : pos;
        const uint16_t* kh = k_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
        const uint16_t* vh = v_bf16 + (static_cast<size_t>(m) * n_kv + kv) * head_dim;
        const size_t kv_tok_idx = static_cast<size_t>(kv) * stride_kv + slot;
        uint16_t* kd = k_cache_f16 + kv_tok_idx * head_dim;
        uint16_t* vd = v_cache_f16 + kv_tok_idx * head_dim;

        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += 32) {
            const float v = ult::bf16_to_f32(kh[i]);
            sq = fmaf(v, v, sq);
        }
        sq = ult::warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
        if constexpr (!Q8Kv) {
            for (int i = tid; i < half; i += 32) {
                const float x0 = ult::bf16_to_f32(kh[i]) * inv * k_norm_w[i];
                const float x1 = ult::bf16_to_f32(kh[i + half]) * inv * k_norm_w[i + half];
                const float2 cs = __ldg(cs_row + i);
                kd[i]        = ult::f32_to_f16(fmaf(x0, cs.x, -x1 * cs.y));
                kd[i + half] = ult::f32_to_f16(fmaf(x0, cs.y,  x1 * cs.x));
                vd[i]        = ult::f32_to_f16(ult::bf16_to_f32(vh[i]));
                vd[i + half] = ult::f32_to_f16(ult::bf16_to_f32(vh[i + half]));
            }
        } else {
            float k_loc = 0.0f, v_loc = 0.0f;
            for (int i = tid; i < half; i += 32) {
                const float x0 = ult::bf16_to_f32(kh[i]) * inv * k_norm_w[i];
                const float x1 = ult::bf16_to_f32(kh[i + half]) * inv * k_norm_w[i + half];
                const float2 cs = __ldg(cs_row + i);
                k_loc = fmaxf(k_loc, fmaxf(fabsf(ult::finite_or_zero(fmaf(x0, cs.x, -x1 * cs.y))),
                                           fabsf(ult::finite_or_zero(fmaf(x0, cs.y,  x1 * cs.x)))));
                v_loc = fmaxf(v_loc, fmaxf(fabsf(ult::finite_or_zero(ult::bf16_to_f32(vh[i]))),
                                           fabsf(ult::finite_or_zero(ult::bf16_to_f32(vh[i + half])))));
            }
            float inv_k = 0.0f, inv_v = 0.0f;
            const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
            const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
            int8_t* kdq = k_cache_q8 + kv_tok_idx * head_dim;
            int8_t* vdq = v_cache_q8 + kv_tok_idx * head_dim;
            for (int i = tid; i < half; i += 32) {
                const float x0 = ult::bf16_to_f32(kh[i]) * inv * k_norm_w[i];
                const float x1 = ult::bf16_to_f32(kh[i + half]) * inv * k_norm_w[i + half];
                const float2 cs = __ldg(cs_row + i);
                kdq[i]        = kv_q8_pack_i8(fmaf(x0, cs.x, -x1 * cs.y), inv_k);
                kdq[i + half] = kv_q8_pack_i8(fmaf(x0, cs.y,  x1 * cs.x), inv_k);
                vdq[i]        = kv_q8_pack_i8(ult::bf16_to_f32(vh[i]), inv_v);
                vdq[i + half] = kv_q8_pack_i8(ult::bf16_to_f32(vh[i + half]), inv_v);
            }
            if (tid == 0) {
                k_scale_f16[kv_tok_idx] = ks_u;
                v_scale_f16[kv_tok_idx] = vs_u;
            }
        }
    }
}

/* 8. Batched Causal GQA FP16 Attention with SWA + Optional Attn-Gate + Fused Q8_1 Epilogue.
 * Fast path (<HD=64/128>, 256 threads, uint2 4-FP16 lane mapping, choose_active_splits_exact)
 * matches Wave 2A B=1 gqa_splitk_f16_shared_stage1/stage2 BIT-FOR-BIT! */
static constexpr int kBatchMaxAttnSplits = 28;

__device__ __forceinline__ int choose_active_splits_exact_batch(int span, int n_kv) {
    if (n_kv == 4) {
        if (span <= 64)  return 1;
        if (span <= 128) return 2;
        if (span <= 192) return 4;
        if (span <= 384) return 14;
        return 28;
    }
    if (n_kv == 8) {
        if (span <= 64)  return 1;
        if (span <= 128) return 2;
        if (span <= 256) return 4;
        if (span <= 512) return 7;
        return 14;
    }
    if (span <= 64)  return 1;
    if (span <= 192) return 2;
    if (span <= 384) return 4;
    if (span <= 768) return 8;
    return kBatchMaxAttnSplits;
}

__device__ __forceinline__ float subwarp16_reduce_sum_batch(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

template <int HD, bool Q8Kv>
struct BatchSmemQ {
    alignas(16) float s_q[HD];
};
template <int HD>
struct BatchSmemQ<HD, true> {
    alignas(16) uint32_t s_q_i8[(HD == 64) ? 2 : 1][HD / 4];
    float s_q_sc[(HD == 64) ? 2 : 1];
};

template <int HD, bool Q8Kv = false>
__global__ __launch_bounds__(256, (HD == 128) ? 2 : 4)
void gqa_causal_batch_f16_exact_q8_1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_v,
    const void*     __restrict__ v_cache_v,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ v_scale_f16,
    const uint16_t* __restrict__ attn_gate_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          swa_window,
    float                        scale,
    int                          kv_cap,
    int                          kv_ring_mask
) {
    const uint16_t* k_cache_f16 = static_cast<const uint16_t*>(k_cache_v);
    const uint16_t* v_cache_f16 = static_cast<const uint16_t*>(v_cache_v);
    const int8_t*   k_cache_q8  = static_cast<const int8_t*>(k_cache_v);
    const int8_t*   v_cache_q8  = static_cast<const int8_t*>(v_cache_v);
    static_assert(HD == 64 || HD == 128, "Exact batch GQA supports HD in {64, 128}");
    constexpr int kParts = (HD == 64) ? 16 : 8;
    constexpr int kU2Row = HD / 4;

    __shared__ BatchSmemQ<HD, Q8Kv> smem_q;
    __shared__ alignas(16) float s_acc[kParts][HD];
    __shared__ float s_m[kParts];
    __shared__ float s_l[kParts];
    __shared__ float s_sacc[kBatchMaxAttnSplits][HD];
    __shared__ float s_sm[kBatchMaxAttnSplits];
    __shared__ float s_sl[kBatchMaxAttnSplits];

    const int qh = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    if (qh >= n_q || max_ctx <= 0 || base_pos < 0 || base_pos + m >= max_ctx || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;

    if constexpr (!Q8Kv) {
        if (tid < HD) {
            smem_q.s_q[tid] = ult::bf16_to_f32(__ldg(q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD + tid)) * scale;
        }
    } else {
        if (wid == 0) {
            const uint16_t* q_row = q_bf16 + (static_cast<size_t>(m) * n_q + qh) * HD;
            if constexpr (HD == 128) {
                kv_q8_quantize_q_head_subwarp<128>(q_row, scale, lid, smem_q.s_q_i8[0], &smem_q.s_q_sc[0]);
            } else {
                const int sub = lid >> 4;
                kv_q8_quantize_q_head_subwarp<64>(q_row, scale, lid & 15, smem_q.s_q_i8[sub], &smem_q.s_q_sc[sub]);
            }
        }
    }
    __syncthreads();

    const int seq_len = base_pos + m + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits_exact_batch(span, n_kv);
    const int chunk   = (span + active - 1) / active;
    const int kvh     = qh / (n_q / n_kv);
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t kv_tok_base  = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t kv_head_base = kv_tok_base * static_cast<size_t>(HD);
    const uint2*    k_u2 = reinterpret_cast<const uint2*>(k_cache_f16 + kv_head_base);
    const uint2*    v_u2 = reinterpret_cast<const uint2*>(v_cache_f16 + kv_head_base);
    const uint32_t* k_u1 = reinterpret_cast<const uint32_t*>(k_cache_q8 + kv_head_base);
    const uint32_t* v_u1 = reinterpret_cast<const uint32_t*>(v_cache_q8 + kv_head_base);
    const uint16_t* k_sc_head = Q8Kv ? (k_scale_f16 + kv_tok_base) : nullptr;
    const uint16_t* v_sc_head = Q8Kv ? (v_scale_f16 + kv_tok_base) : nullptr;

    for (int sid = 0; sid < active; ++sid) {
        const int lo = t_start + sid * chunk;
        const int hi = min(lo + chunk, seq_len);
        if (lo >= hi) {
            if (tid == 0) { s_sm[sid] = -FLT_MAX; s_sl[sid] = 0.0f; }
            __syncthreads();
            continue;
        }
        if constexpr (HD == 128) {
            float m_val = -FLT_MAX, l_val = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            if constexpr (!Q8Kv) {
                const float4 qv = *reinterpret_cast<const float4*>(&smem_q.s_q[lid * 4]);
                auto step_f16 = [&](const uint2& ku, const uint2& vu) {
                    const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                    const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                    const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                    const float kx1 = __low2float(kh1), ky1 = __high2float(kh1);
                    const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                    const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                    const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                    const float vx1 = __low2float(vh1), vy1 = __high2float(vh1);

                    float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
                    dot = ult::finite_or_zero(ult::warp_reduce_sum(dot));
                    if (dot > m_val) {
                        const float a = __expf(m_val - dot);
                        l_val = fmaf(l_val, a, 1.0f);
                        m_val = dot;
                        o0 = fmaf(o0, a, vx0);
                        o1 = fmaf(o1, a, vy0);
                        o2 = fmaf(o2, a, vx1);
                        o3 = fmaf(o3, a, vy1);
                    } else {
                        const float p = __expf(dot - m_val);
                        l_val += p;
                        o0 = fmaf(p, vx0, o0);
                        o1 = fmaf(p, vy0, o1);
                        o2 = fmaf(p, vx1, o2);
                        o3 = fmaf(p, vy1, o3);
                    }
                };
                if (kv_ring_mask == 0) {
                    const uint2* kp = k_u2 + static_cast<size_t>(lo + wid) * kU2Row + lid;
                    const uint2* vp = v_u2 + static_cast<size_t>(lo + wid) * kU2Row + lid;
#pragma unroll 2
                    for (int t = lo + wid; t < hi; t += 8, kp += 8 * kU2Row, vp += 8 * kU2Row) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_f16(ult::ptx::ldg_u2_cs(kp), ult::ptx::ldg_u2_cs(vp));
#else
                        step_f16(__ldg(kp), __ldg(vp));
#endif
                    }
                } else {
                    for (int t = lo + wid; t < hi; t += 8) {
                        const int ts = t & kv_ring_mask;
                        const size_t u2_off = static_cast<size_t>(ts) * kU2Row + lid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_f16(ult::ptx::ldg_u2_cs(k_u2 + u2_off), ult::ptx::ldg_u2_cs(v_u2 + u2_off));
#else
                        step_f16(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off));
#endif
                    }
                }
            } else {
                const uint32_t q_i8 = smem_q.s_q_i8[0][lid];
                const float    q_sc = smem_q.s_q_sc[0];
                auto step_q8 = [&](uint32_t ku, uint32_t vu, uint16_t k_sc_u, uint16_t v_sc_u) {
                    const float k_sc = ult::f16_to_f32(k_sc_u);
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
                    const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(q_i8), static_cast<int32_t>(ku), 0);
                    const float dot  = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_warp_reduce_sum_s32(dp)) * (q_sc * k_sc));
                    if (dot > m_val) {
                        const float a = kv_q8_fast_ex2(m_val - dot);
                        l_val = fmaf(l_val, a, 1.0f);
                        m_val = dot;
                        o0 = fmaf(o0, a, vf.x);
                        o1 = fmaf(o1, a, vf.y);
                        o2 = fmaf(o2, a, vf.z);
                        o3 = fmaf(o3, a, vf.w);
                    } else {
                        const float p = kv_q8_fast_ex2(dot - m_val);
                        l_val += p;
                        o0 = fmaf(p, vf.x, o0);
                        o1 = fmaf(p, vf.y, o1);
                        o2 = fmaf(p, vf.z, o2);
                        o3 = fmaf(p, vf.w, o3);
                    }
                };
                if (kv_ring_mask == 0) {
                    const uint32_t* kp  = k_u1 + static_cast<size_t>(lo + wid) * kU2Row + lid;
                    const uint32_t* vp  = v_u1 + static_cast<size_t>(lo + wid) * kU2Row + lid;
                    const uint16_t* ksp = k_sc_head + (lo + wid);
                    const uint16_t* vsp = v_sc_head + (lo + wid);
#pragma unroll 2
                    for (int t = lo + wid; t < hi; t += 8, kp += 8 * kU2Row, vp += 8 * kU2Row, ksp += 8, vsp += 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_q8(ult::ptx::ldg_u32_cs(kp), ult::ptx::ldg_u32_cs(vp), __ldg(ksp), __ldg(vsp));
#else
                        step_q8(__ldg(kp), __ldg(vp), __ldg(ksp), __ldg(vsp));
#endif
                    }
                } else {
                    for (int t = lo + wid; t < hi; t += 8) {
                        const int ts = t & kv_ring_mask;
                        const size_t u2_off = static_cast<size_t>(ts) * kU2Row + lid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_q8(ult::ptx::ldg_u32_cs(k_u1 + u2_off), ult::ptx::ldg_u32_cs(v_u1 + u2_off), __ldg(k_sc_head + ts), __ldg(v_sc_head + ts));
#else
                        step_q8(__ldg(k_u1 + u2_off), __ldg(v_u1 + u2_off), __ldg(k_sc_head + ts), __ldg(v_sc_head + ts));
#endif
                    }
                }
            }
            reinterpret_cast<float4*>(s_acc[wid])[lid] = make_float4(o0, o1, o2, o3);
            if (lid == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
            __syncthreads();
            if (wid == 0) {
                float gm = -FLT_MAX;
#pragma unroll
                for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
                float gl = 0.0f, sc[8];
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sc[w] = (s_l[w] > 0.0f)
                        ? (Q8Kv ? kv_q8_fast_ex2(s_m[w] - gm) : __expf(s_m[w] - gm))
                        : 0.0f;
                    gl += s_l[w] * sc[w];
                }
                if (lid == 0) {
                    s_sm[sid] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                    s_sl[sid] = gl;
                }
                for (int d = lid; d < 128; d += 32) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) v = fmaf(s_acc[w][d], sc[w], v);
                    s_sacc[sid][d] = v;
                }
            }
            __syncthreads();
        } else {
            const int sub   = lid >> 4;
            const int sl    = lid & 15;
            const int sw_id = wid * 2 + sub;
            float m_val = -FLT_MAX, l_val = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            if constexpr (!Q8Kv) {
                const float4 qv = *reinterpret_cast<const float4*>(&smem_q.s_q[sl * 4]);
                auto step_f16_hd64 = [&](const uint2& ku, const uint2& vu) {
                    const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                    const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                    const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                    const float kx1 = __low2float(kh1), ky1 = __high2float(kh1);
                    const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                    const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                    const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                    const float vx1 = __low2float(vh1), vy1 = __high2float(vh1);
                    float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
                    dot = ult::finite_or_zero(subwarp16_reduce_sum_batch(dot));
                    if (dot > m_val) {
                        const float a = __expf(m_val - dot);
                        l_val = fmaf(l_val, a, 1.0f);
                        m_val = dot;
                        o0 = fmaf(o0, a, vx0);
                        o1 = fmaf(o1, a, vy0);
                        o2 = fmaf(o2, a, vx1);
                        o3 = fmaf(o3, a, vy1);
                    } else {
                        const float p = __expf(dot - m_val);
                        l_val += p;
                        o0 = fmaf(p, vx0, o0);
                        o1 = fmaf(p, vy0, o1);
                        o2 = fmaf(p, vx1, o2);
                        o3 = fmaf(p, vy1, o3);
                    }
                };
                /* Wave 59C: HD=64 kv_ring_mask==0 pointer-increment fast path (mirrors HD=128). */
                int t_base = lo + wid * 2;
                if (kv_ring_mask == 0) {
                    const uint2* kp = k_u2 + static_cast<size_t>(t_base + sub) * kU2Row + sl;
                    const uint2* vp = v_u2 + static_cast<size_t>(t_base + sub) * kU2Row + sl;
#pragma unroll 2
                    for (; t_base + 1 < hi; t_base += 16, kp += 16 * kU2Row, vp += 16 * kU2Row) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_f16_hd64(ult::ptx::ldg_u2_cs(kp), ult::ptx::ldg_u2_cs(vp));
#else
                        step_f16_hd64(__ldg(kp), __ldg(vp));
#endif
                    }
                } else {
#pragma unroll 2
                    for (; t_base + 1 < hi; t_base += 16) {
                        const int ts = (t_base + sub) & kv_ring_mask;
                        const size_t u2_off = static_cast<size_t>(ts) * kU2Row + sl;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_f16_hd64(ult::ptx::ldg_u2_cs(k_u2 + u2_off), ult::ptx::ldg_u2_cs(v_u2 + u2_off));
#else
                        step_f16_hd64(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off));
#endif
                    }
                }
                if (t_base < hi) {
                    const int t = t_base + sub;
                    const bool valid = (t < hi);
                    float kx0 = 0.0f, ky0 = 0.0f, kx1 = 0.0f, ky1 = 0.0f;
                    float vx0 = 0.0f, vy0 = 0.0f, vx1 = 0.0f, vy1 = 0.0f;
                    if (valid) {
                        const int ts = kv_ring_mask ? (t & kv_ring_mask) : t;
                        const size_t u2_off = static_cast<size_t>(ts) * kU2Row + sl;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        const uint2 ku = ult::ptx::ldg_u2_cs(k_u2 + u2_off);
                        const uint2 vu = ult::ptx::ldg_u2_cs(v_u2 + u2_off);
#else
                        const uint2 ku = __ldg(k_u2 + u2_off);
                        const uint2 vu = __ldg(v_u2 + u2_off);
#endif
                        const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                        const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                        kx0 = __low2float(kh0); ky0 = __high2float(kh0);
                        kx1 = __low2float(kh1); ky1 = __high2float(kh1);
                        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                        vx0 = __low2float(vh0); vy0 = __high2float(vh0);
                        vx1 = __low2float(vh1); vy1 = __high2float(vh1);
                    }
                    float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
                    dot = ult::finite_or_zero(subwarp16_reduce_sum_batch(dot));
                    if (valid) {
                        if (dot > m_val) {
                            const float a = __expf(m_val - dot);
                            l_val = fmaf(l_val, a, 1.0f);
                            m_val = dot;
                            o0 = fmaf(o0, a, vx0);
                            o1 = fmaf(o1, a, vy0);
                            o2 = fmaf(o2, a, vx1);
                            o3 = fmaf(o3, a, vy1);
                        } else {
                            const float p = __expf(dot - m_val);
                            l_val += p;
                            o0 = fmaf(p, vx0, o0);
                            o1 = fmaf(p, vy0, o1);
                            o2 = fmaf(p, vx1, o2);
                            o3 = fmaf(p, vy1, o3);
                        }
                    }
                }
            } else {
                const uint32_t q_i8 = smem_q.s_q_i8[0][sl];
                const float    q_sc = smem_q.s_q_sc[0];
                auto step_q8_hd64 = [&](uint32_t ku, uint32_t vu, uint16_t k_sc_u, uint16_t v_sc_u) {
                    const float k_sc = ult::f16_to_f32(k_sc_u);
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
                    const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(q_i8), static_cast<int32_t>(ku), 0);
                    const float dot  = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp)) * (q_sc * k_sc));
                    if (dot > m_val) {
                        const float a = kv_q8_fast_ex2(m_val - dot);
                        l_val = fmaf(l_val, a, 1.0f);
                        m_val = dot;
                        o0 = fmaf(o0, a, vf.x);
                        o1 = fmaf(o1, a, vf.y);
                        o2 = fmaf(o2, a, vf.z);
                        o3 = fmaf(o3, a, vf.w);
                    } else {
                        const float p = kv_q8_fast_ex2(dot - m_val);
                        l_val += p;
                        o0 = fmaf(p, vf.x, o0);
                        o1 = fmaf(p, vf.y, o1);
                        o2 = fmaf(p, vf.z, o2);
                        o3 = fmaf(p, vf.w, o3);
                    }
                };
                int t_base = lo + wid * 2;
                if (kv_ring_mask == 0) {
                    const int t0 = t_base + sub;
                    const uint32_t* kp  = k_u1 + static_cast<size_t>(t0) * kU2Row + sl;
                    const uint32_t* vp  = v_u1 + static_cast<size_t>(t0) * kU2Row + sl;
                    const uint16_t* ksp = k_sc_head + t0;
                    const uint16_t* vsp = v_sc_head + t0;
#pragma unroll 2
                    for (; t_base + 1 < hi; t_base += 16, kp += 16 * kU2Row, vp += 16 * kU2Row, ksp += 16, vsp += 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_q8_hd64(ult::ptx::ldg_u32_cs(kp), ult::ptx::ldg_u32_cs(vp), __ldg(ksp), __ldg(vsp));
#else
                        step_q8_hd64(__ldg(kp), __ldg(vp), __ldg(ksp), __ldg(vsp));
#endif
                    }
                } else {
#pragma unroll 2
                    for (; t_base + 1 < hi; t_base += 16) {
                        const int ts = (t_base + sub) & kv_ring_mask;
                        const size_t u2_off = static_cast<size_t>(ts) * kU2Row + sl;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_q8_hd64(ult::ptx::ldg_u32_cs(k_u1 + u2_off), ult::ptx::ldg_u32_cs(v_u1 + u2_off), __ldg(k_sc_head + ts), __ldg(v_sc_head + ts));
#else
                        step_q8_hd64(__ldg(k_u1 + u2_off), __ldg(v_u1 + u2_off), __ldg(k_sc_head + ts), __ldg(v_sc_head + ts));
#endif
                    }
                }
                if (t_base < hi) {
                    const int t = t_base + sub;
                    const bool valid = (t < hi);
                    uint32_t ku = 0u, vu = 0u;
                    uint16_t k_sc_u = 0u, v_sc_u = 0u;
                    if (valid) {
                        const int ts = kv_ring_mask ? (t & kv_ring_mask) : t;
                        const size_t u2_off = static_cast<size_t>(ts) * kU2Row + sl;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        ku = ult::ptx::ldg_u32_cs(k_u1 + u2_off);
                        vu = ult::ptx::ldg_u32_cs(v_u1 + u2_off);
#else
                        ku = __ldg(k_u1 + u2_off);
                        vu = __ldg(v_u1 + u2_off);
#endif
                        k_sc_u = __ldg(k_sc_head + ts);
                        v_sc_u = __ldg(v_sc_head + ts);
                    }
                    const float k_sc = ult::f16_to_f32(k_sc_u);
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
                    const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(q_i8), static_cast<int32_t>(ku), 0);
                    const float dot  = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp)) * (q_sc * k_sc));
                    if (valid) {
                        if (dot > m_val) {
                            const float a = kv_q8_fast_ex2(m_val - dot);
                            l_val = fmaf(l_val, a, 1.0f);
                            m_val = dot;
                            o0 = fmaf(o0, a, vf.x);
                            o1 = fmaf(o1, a, vf.y);
                            o2 = fmaf(o2, a, vf.z);
                            o3 = fmaf(o3, a, vf.w);
                        } else {
                            const float p = kv_q8_fast_ex2(dot - m_val);
                            l_val += p;
                            o0 = fmaf(p, vf.x, o0);
                            o1 = fmaf(p, vf.y, o1);
                            o2 = fmaf(p, vf.z, o2);
                            o3 = fmaf(p, vf.w, o3);
                        }
                    }
                }
            }
            if (sl == 0) { s_m[sw_id] = m_val; s_l[sw_id] = l_val; }
            reinterpret_cast<float4*>(s_acc[sw_id])[sl] = make_float4(o0, o1, o2, o3);
            __syncthreads();
            if (wid == 0) {
                float gm = -FLT_MAX;
#pragma unroll
                for (int w = 0; w < 16; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
                float gl = 0.0f, sc[16];
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    sc[w] = (s_l[w] > 0.0f)
                        ? (Q8Kv ? kv_q8_fast_ex2(s_m[w] - gm) : __expf(s_m[w] - gm))
                        : 0.0f;
                    gl += s_l[w] * sc[w];
                }
                if (lid == 0) {
                    s_sm[sid] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                    s_sl[sid] = gl;
                }
                for (int d = lid; d < 64; d += 32) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < 16; ++w) v = fmaf(s_acc[w][d], sc[w], v);
                    s_sacc[sid][d] = v;
                }
            }
            __syncthreads();
        }
    }

    constexpr int n_q8_head = HD >> 5;
    if (wid < n_q8_head) {
        float gm = -FLT_MAX;
        for (int s = 0; s < active; ++s) {
            if (s_sl[s] > 0.0f) gm = fmaxf(gm, s_sm[s]);
        }
        float gl = 0.0f;
        for (int s = 0; s < active; ++s) {
            const float ls = s_sl[s];
            if (ls > 0.0f) gl += ls * __expf(s_sm[s] - gm);
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float gate = 1.0f;
        if (attn_gate_bf16 != nullptr) {
            const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + static_cast<size_t>(m) * n_q + qh));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            gate = ult::ptx::sigmoid_approx_f32(gv);
#else
            gate = 1.0f / (1.0f + __expf(-gv));
#endif
        }
        const float mult = inv_l * gate;
        const int d = (wid << 5) + lid;
        float v = 0.0f;
        for (int s = 0; s < active; ++s) {
            const float ls = s_sl[s];
            if (ls > 0.0f) {
                const float sc = __expf(s_sm[s] - gm);
                v = fmaf(s_sacc[s][d], sc, v);
            }
        }
        const int q8_base = (m * n_q + qh) * n_q8_head + wid;
        ult::quant::warp_quantize_q8_1(v * mult, lid, out_q8 + q8_base);
    }
}

__device__ __forceinline__ int choose_active_splits_batch(int span) {
    if (span <= 64)  return 1;
    if (span <= 192) return 2;
    if (span <= 384) return 4;
    return 8;
}

__global__ __launch_bounds__(128, 4)
void gqa_causal_batch_f16_q8_1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const uint16_t* __restrict__ attn_gate_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    int                          base_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          head_dim,
    int                          swa_window,
    float                        scale,
    int                          kv_cap,
    int                          kv_ring_mask
) {
    __shared__ float s_q[128];
    __shared__ float s_acc[4][128];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_sacc[8][128];
    __shared__ float s_sm[8];
    __shared__ float s_sl[8];

    const int qh = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    if (qh >= n_q || max_ctx <= 0 || base_pos < 0 || base_pos + m >= max_ctx || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 || head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;

    const uint16_t* q_row = q_bf16 + (static_cast<size_t>(m) * n_q + qh) * head_dim;
    for (int d = tid; d < head_dim; d += 128) {
        s_q[d] = ult::bf16_to_f32(q_row[d]) * scale;
    }
    __syncthreads();

    const int seq_len = base_pos + m + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits_batch(span);
    const int chunk   = (span + active - 1) / active;
    const int kvh     = qh / (n_q / n_kv);
    const int d0 = lid, d1 = lid + 32, d2 = lid + 64, d3 = lid + 96;
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t kv_head_base = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv) * static_cast<size_t>(head_dim);

    for (int sid = 0; sid < active; ++sid) {
        const int lo = t_start + sid * chunk;
        const int hi = min(lo + chunk, seq_len);
        if (lo >= hi) {
            if (tid == 0) { s_sm[sid] = -FLT_MAX; s_sl[sid] = 0.0f; }
            __syncthreads();
            continue;
        }
        float m_val = -FLT_MAX;
        float l_val = 0.0f;
        if (head_dim == 64 || head_dim == 128) {
            /* Half2 lane mapping over head-major KV (FP32-equivalent, ~1e-6 vs Wave 2A uint2 split-K). */
            const int d_base = lid * 2;
            const float q0 = s_q[d_base + 0];
            const float q1 = s_q[d_base + 1];
            const float q2 = (head_dim == 128) ? s_q[64 + d_base + 0] : 0.0f;
            const float q3 = (head_dim == 128) ? s_q[64 + d_base + 1] : 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int t = lo + wid; t < hi; t += 4) {
                const int ts = kv_ring_mask ? (t & kv_ring_mask) : t;
                const size_t off = kv_head_base + static_cast<size_t>(ts) * static_cast<size_t>(head_dim);
                const __half2* kp2 = reinterpret_cast<const __half2*>(k_cache_f16 + off);
                const __half2* vp2 = reinterpret_cast<const __half2*>(v_cache_f16 + off);
                const __half2 kh0 = __ldg(kp2 + lid);
                float dot = fmaf(q0, __low2float(kh0), q1 * __high2float(kh0));
                if (head_dim == 128) {
                    const __half2 kh1 = __ldg(kp2 + 32 + lid);
                    dot = fmaf(q2, __low2float(kh1), fmaf(q3, __high2float(kh1), dot));
                }
                dot = ult::finite_or_zero(ult::warp_reduce_sum(dot));

                const float m_new = fmaxf(m_val, dot);
                const float alpha = __expf(m_val - m_new);
                const float p     = __expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                m_val = m_new;

                const __half2 vh0 = __ldg(vp2 + lid);
                o0 = fmaf(o0, alpha, p * __low2float(vh0));
                o1 = fmaf(o1, alpha, p * __high2float(vh0));
                if (head_dim == 128) {
                    const __half2 vh1 = __ldg(vp2 + 32 + lid);
                    o2 = fmaf(o2, alpha, p * __low2float(vh1));
                    o3 = fmaf(o3, alpha, p * __high2float(vh1));
                }
            }
            s_acc[wid][d_base + 0] = o0;
            s_acc[wid][d_base + 1] = o1;
            if (head_dim == 128) {
                s_acc[wid][64 + d_base + 0] = o2;
                s_acc[wid][64 + d_base + 1] = o3;
            }
        } else {
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int t = lo + wid; t < hi; t += 4) {
                const int ts = kv_ring_mask ? (t & kv_ring_mask) : t;
                const size_t off = kv_head_base + static_cast<size_t>(ts) * static_cast<size_t>(head_dim);
                const uint16_t* kp = k_cache_f16 + off;
                const uint16_t* vp = v_cache_f16 + off;

                float dot = 0.0f;
                if (d0 < head_dim) dot = fmaf(s_q[d0], ult::f16_to_f32(__ldg(kp + d0)), dot);
                if (d1 < head_dim) dot = fmaf(s_q[d1], ult::f16_to_f32(__ldg(kp + d1)), dot);
                if (d2 < head_dim) dot = fmaf(s_q[d2], ult::f16_to_f32(__ldg(kp + d2)), dot);
                if (d3 < head_dim) dot = fmaf(s_q[d3], ult::f16_to_f32(__ldg(kp + d3)), dot);
                dot = ult::finite_or_zero(ult::warp_reduce_sum(dot));

                const float m_new = fmaxf(m_val, dot);
                const float alpha = __expf(m_val - m_new);
                const float p     = __expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                m_val = m_new;
                if (d0 < head_dim) o0 = fmaf(o0, alpha, p * ult::f16_to_f32(__ldg(vp + d0)));
                if (d1 < head_dim) o1 = fmaf(o1, alpha, p * ult::f16_to_f32(__ldg(vp + d1)));
                if (d2 < head_dim) o2 = fmaf(o2, alpha, p * ult::f16_to_f32(__ldg(vp + d2)));
                if (d3 < head_dim) o3 = fmaf(o3, alpha, p * ult::f16_to_f32(__ldg(vp + d3)));
            }
            if (d0 < head_dim) s_acc[wid][d0] = o0;
            if (d1 < head_dim) s_acc[wid][d1] = o1;
            if (d2 < head_dim) s_acc[wid][d2] = o2;
            if (d3 < head_dim) s_acc[wid][d3] = o3;
        }
        if (lid == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
        __syncthreads();
        if (wid == 0) {
            float gm = s_m[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) gm = fmaxf(gm, s_m[w]);
            float gl = 0.0f;
            float sc[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                sc[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - gm) : 0.0f;
                gl += s_l[w] * sc[w];
            }
            if (lid == 0) { s_sm[sid] = gm; s_sl[sid] = gl; }
            for (int d = lid; d < head_dim; d += 32) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) v = fmaf(s_acc[w][d], sc[w], v);
                s_sacc[sid][d] = v;
            }
        }
        __syncthreads();
    }

    const int n_q8_head = head_dim >> 5;
    if (wid < n_q8_head) {
        float gm = -FLT_MAX;
        for (int s = 0; s < active; ++s) {
            if (s_sl[s] > 0.0f) gm = fmaxf(gm, s_sm[s]);
        }
        float gl = 0.0f;
        for (int s = 0; s < active; ++s) {
            const float ls = s_sl[s];
            const float sc = (ls > 0.0f) ? __expf(s_sm[s] - gm) : 0.0f;
            gl += ls * sc;
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float gate = 1.0f;
        if (attn_gate_bf16 != nullptr) {
            const float gv = ult::bf16_to_f32(attn_gate_bf16[static_cast<size_t>(m) * n_q + qh]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            gate = ult::ptx::sigmoid_approx_f32(gv);
#else
            gate = 1.0f / (1.0f + __expf(-gv));
#endif
        }
        const float mult = inv_l * gate;
        const int d = (wid << 5) + lid;
        float v = 0.0f;
        for (int s = 0; s < active; ++s) {
            const float ls = s_sl[s];
            if (ls > 0.0f) {
                const float sc = __expf(s_sm[s] - gm);
                v = fmaf(s_sacc[s][d], sc, v);
            }
        }
        const int q8_base = (m * n_q + qh) * n_q8_head + wid;
        ult::quant::warp_quantize_q8_1(v * mult, lid, out_q8 + q8_base);
    }
}

/* 9. Batched BF16 Logits Argmax (grid.x = M, block = 256). Exact smallest-index tie break. */
__global__ __launch_bounds__(256, 4)
void argmax_bf16_batch_kernel(
    const uint16_t* __restrict__ logits_bf16,
    int32_t*        __restrict__ out_toks,
    int                          vocab_size
) {
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];

    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const uint16_t* row = logits_bf16 + static_cast<size_t>(m) * static_cast<size_t>(vocab_size);

    float   bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < vocab_size; i += 256) {
        const float rf = ult::bf16_to_f32(row[i]);
        const float v  = isnan(rf) ? -FLT_MAX : rf;
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lid == 0) { s_v[wid] = bv; s_i[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float   wv = (lid < 8) ? s_v[lid] : -FLT_MAX;
        int32_t wi = (lid < 8) ? s_i[lid] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lid == 0) out_toks[m] = (wi < 0) ? 0 : wi;
    }
}

} /* namespace */

__global__ __launch_bounds__(256, 3)
void embed_lookup_q6k_soa_batch_rmsnorm_q8_1_kernel(
    const uint8_t* __restrict__ embd_soa,
    const int32_t* __restrict__ d_toks,
    const float*   __restrict__ w_next_f32,
    uint16_t*      __restrict__ out_bf16,
    BlockQ8_1*     __restrict__ out_q8,
    int                         n_embd,
    int                         vocab_size,
    size_t                      row_stride,
    float                       eps
) {
    __shared__ float s_x[2048];
    __shared__ float s_wsum[8];
    __shared__ float s_inv;

    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int nb  = n_embd >> 8;

    int tok = d_toks[m];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint8_t*  row    = embd_soa + static_cast<size_t>(tok) * row_stride;
    const uint8_t*  ql_row = row;
    const uint8_t*  qh_row = row + nb * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row + nb * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row + nb * 208);
    uint16_t*       dst    = out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(n_embd);

    auto dequant_elem = [&](int idx) -> uint16_t {
        const int sb   = idx >> 8;
        const int j    = idx & 255;
        const float d  = ult::f16_to_f32(__ldg(d_row + sb));
        const int half = j >> 7;
        const int r    = j & 127;
        const int qgrp = r >> 5;
        const int l    = r & 31;
        const uint8_t qb = __ldg(ql_row + sb * 128 + half * 64 + (qgrp & 1) * 32 + l);
        const int ql_v = (qgrp < 2) ? (qb & 0x0F) : (qb >> 4);
        const int qh_v = (__ldg(qh_row + sb * 64 + half * 32 + l) >> (qgrp * 2)) & 0x03;
        const int q    = (ql_v | (qh_v << 4)) - 32;
        const int sc_i = half * 8 + qgrp * 2 + (l >> 4);
        return ult::f32_to_bf16(d * static_cast<float>(__ldg(sc_row + sb * 16 + sc_i)) * static_cast<float>(q));
    };

    float sq = 0.0f;
    const int n2 = n_embd >> 1;
    for (int i2 = tid; i2 < n2; i2 += 256) {
        const int idx0 = i2 * 2;
        const int idx1 = idx0 + 1;
        const uint16_t vb0 = dequant_elem(idx0);
        const uint16_t vb1 = dequant_elem(idx1);
        dst[idx0] = vb0;
        dst[idx1] = vb1;
        const float v0 = ult::finite_or_zero(ult::bf16_to_f32(vb0));
        const float v1 = ult::finite_or_zero(ult::bf16_to_f32(vb1));
        s_x[idx0] = v0;
        s_x[idx1] = v1;
        sq = fmaf(v0, v0, fmaf(v1, v1, sq));
    }
    sq = ult::warp_reduce_sum(sq);
    if (lid == 0) s_wsum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lid < 8) ? s_wsum[lid] : 0.0f;
        t = ult::warp_reduce_sum(t);
        if (lid == 0) {
            const float denom = t / static_cast<float>(n_embd) + eps;
            s_inv = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    const int n_q8 = n_embd >> 5;
    BlockQ8_1* q8_dst = out_q8 + static_cast<size_t>(m) * static_cast<size_t>(n_q8);
    for (int blk = wid; blk < n_q8; blk += 8) {
        const int i = (blk << 5) + lid;
        const float x = ult::finite_or_zero(s_x[i] * inv * ult::finite_or_zero(__ldg(w_next_f32 + i)));
        ult::quant::warp_quantize_q8_1(x, lid, q8_dst + blk);
    }
}

void launch_embed_lookup_q6k_soa_batch(const uint8_t* embd_soa, const int32_t* d_toks, uint16_t* out_bf16,
                                       int n_embd, int vocab_size, size_t row_stride, int M, cudaStream_t s) {
    const int gx = (n_embd + 127) / 128;
    embed_lookup_q6k_soa_batch_kernel<<<dim3(gx, M), 128, 0, s>>>(embd_soa, d_toks, out_bf16, n_embd, vocab_size, row_stride);
}

void launch_embed_lookup_q6k_soa_batch_rmsnorm_q8_1(
    const uint8_t* embd_soa, const int32_t* d_toks, const float* w_next_f32,
    uint16_t* out_bf16, BlockQ8_1* out_q8,
    int n_embd, int vocab_size, size_t row_stride, float eps, int M, cudaStream_t s
) {
    if (n_embd <= 2048 && (n_embd & 255) == 0 && (n_embd & 31) == 0) {
        embed_lookup_q6k_soa_batch_rmsnorm_q8_1_kernel<<<M, 256, 0, s>>>(
            embd_soa, d_toks, w_next_f32, out_bf16, out_q8, n_embd, vocab_size, row_stride, eps);
    } else {
        launch_embed_lookup_q6k_soa_batch(embd_soa, d_toks, out_bf16, n_embd, vocab_size, row_stride, M, s);
        launch_rmsnorm_f32w_q8_1_batch(out_bf16, w_next_f32, out_q8, n_embd, eps, M, s);
    }
}

void launch_rmsnorm_f32w_q8_1_batch(const uint16_t* x, const float* w, BlockQ8_1* out_q8,
                                    int n, float eps, int M, cudaStream_t s) {
    fused_norm_res_rmsnorm_q8_1_batch_kernel<false, false><<<M, 256, 0, s>>>(x, nullptr, nullptr, w, nullptr, out_q8, n, eps);
}

void launch_res_rmsnorm_f32w_q8_1_batch(const uint16_t* a, const uint16_t* b, const float* w,
                                        uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, int M, cudaStream_t s) {
    if (n == 2048 && fused_norm_vec8_aligned16(a, b, nullptr, w, out_res)) {
        fused_norm_res_rmsnorm_q8_1_vec8_kernel<2048, false><<<M, 256, 0, s>>>(a, b, nullptr, w, out_res, out_q8, eps);
        return;
    }
    if (n == 1024 && fused_norm_vec8_aligned16(a, b, nullptr, w, out_res)) {
        fused_norm_res_rmsnorm_q8_1_vec8_kernel<1024, false><<<M, 128, 0, s>>>(a, b, nullptr, w, out_res, out_q8, eps);
        return;
    }
    fused_norm_res_rmsnorm_q8_1_batch_kernel<true, false><<<M, 256, 0, s>>>(a, b, nullptr, w, out_res, out_q8, n, eps);
}

void launch_postnorm_res_rmsnorm_f32w_q8_1_batch(const uint16_t* a, const uint16_t* b, const float* w_post,
                                                 const float* w_next, uint16_t* out_res, BlockQ8_1* out_q8,
                                                 int n, float eps, int M, cudaStream_t s) {
    if (n == 2048 && fused_norm_vec8_aligned16(a, b, w_post, w_next, out_res)) {
        fused_norm_res_rmsnorm_q8_1_vec8_kernel<2048, true><<<M, 256, 0, s>>>(a, b, w_post, w_next, out_res, out_q8, eps);
        return;
    }
    if (n == 1024 && fused_norm_vec8_aligned16(a, b, w_post, w_next, out_res)) {
        fused_norm_res_rmsnorm_q8_1_vec8_kernel<1024, true><<<M, 128, 0, s>>>(a, b, w_post, w_next, out_res, out_q8, eps);
        return;
    }
    fused_norm_res_rmsnorm_q8_1_batch_kernel<true, true><<<M, 256, 0, s>>>(a, b, w_post, w_next, out_res, out_q8, n, eps);
}

inline int gpu_sm_count_batch();
template <int Tag, typename KernelFn>
inline void enable_max_smem_carveout_once_b(KernelFn fn, size_t dyn_smem_bytes = 0);

void launch_fused_qkv_gate_gemv_m4(const BlockQ4_K* wq, const BlockQ4_K* wk, const void* wv, int wv_is_q6k_soa,
                                   const BlockQ4_K* wgate, const BlockQ8_1* xq, uint16_t* out_q, uint16_t* out_k,
                                   uint16_t* out_v, uint16_t* out_gate, int dim_q, int dim_kv, int dim_gate,
                                   int K, int M, cudaStream_t s) {
    if (M < 1 || M > 4 || K <= 0 || K > 2048 || (K & 255) != 0) return;
    if (wv_is_q6k_soa && (reinterpret_cast<uintptr_t>(wv) & 15u) != 0u) return;
    const int total = dim_q + 2 * dim_kv + dim_gate;
    if (total <= 0) return;
    const int n_blocks = K >> 8;
    const int sms = gpu_sm_count_batch();
    if (n_blocks <= 4) {
        const int raw_gx = (total + 7) / 8;
        const int cap = sms * 8;
        const int gx = (raw_gx < cap) ? raw_gx : cap;
        fused_qkv_gate_gemv_m4_kernel<true><<<gx, kGemvThreads, 0, s>>>(
            wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks, M);
    } else {
        const int raw_gx = (total + 3) / 4;
        const int cap = sms * 6;
        const int gx = (raw_gx < cap) ? raw_gx : cap;
        enable_max_smem_carveout_once_b<4>(fused_qkv_gate_gemv_m4_kernel<false>);
        fused_qkv_gate_gemv_m4_kernel<false><<<gx, kGemvThreads, 0, s>>>(
            wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks, M);
    }
}

/* Reuse shared ult::quant::SmemQ8Int4Swiz64 (2,560 B/tok = 40 B/blk, 1x bank-free LDS.128/LDS.64). */
__device__ __forceinline__ void stage_q8_batch_soa64(
    const BlockQ8_1* __restrict__ src,
    SmemQ8Int4Swiz64              dst[8],
    int                           n_q8,
    int                           M,
    int                           tid
) {
    ult::quant::stage_q8_batch_int4_swiz_tile<8, kGemvThreads>(src, dst, n_q8, 0, n_q8, M, tid);
}

template <int Tag, typename KernelFn>
inline void enable_max_smem_carveout_once_b(KernelFn fn, size_t dyn_smem_bytes) {
    thread_local int cached_dev = -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (dev != cached_dev) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        if (dyn_smem_bytes > 49152u) {
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(dyn_smem_bytes));
        }
        (void)cudaGetLastError();
        cached_dev = dev;
    }
}

/* Wave 8: Dynamic SM count query cached per device (fallback 28 on RTX 3060). */
inline int gpu_sm_count_batch() {
    thread_local int cached_dev = -1;
    thread_local int cached_sms = 28;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 28;
    }
    if (dev != cached_dev) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            (void)cudaGetLastError();
            return 28;
        }
        cached_sms = sms;
        cached_dev = dev;
    }
    return cached_sms;
}

/* Wave 10: Bank-free 16-lane sub-warp Q4_K hoisted-nibble dot (SmallK, n_blocks <= 4) for M=1..8. */
__device__ __forceinline__ void q4k_row_dot_m8_sub16_partials(
    const BlockQ4_K* __restrict__ row_w,
    const SmemQ8Int4Swiz32        s_q8[8],
    int                           n_blocks,
    int                           sl,
    int                           M,
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3
) {
    const int b = sl >> 2;
    const int c = sl & 3;
    if (b >= n_blocks) return;
    const int m0 = (M > 4) ? 4 : M;
    const int m1 = (M > 4) ? (M - 4) : 0;
    const BlockQ4_K* blk = row_w + b;
    const float d = ult::f16_to_f32(__ldg(&blk->d));
    const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
    const int sh0 = (c & 1) * 16;
    const uint32_t dp = (c < 2) ? d03 : d47;
    const uint32_t mp = (c < 2) ? m03 : m47;
    const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
    const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
    const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
    const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
    const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
    const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
    const int32_t q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
    const int32_t q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
    const int32_t q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
    const int32_t q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
    const int32_t q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
    const int32_t q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
    const int32_t q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
    const int32_t q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
    const int i0 = (b << 3) + (2 * c + 0);
    const int i1 = i0 + 1;
    auto eval_m = [&](int m, float& a) {
        int32_t dt0 = 0, dt1 = 0;
        uint4 xa = s_q8[m].load_q4(i0, 0);
        uint4 xb = s_q8[m].load_q4(i1, 0);
        dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), dt0);
        dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), dt1);
        dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
        dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
        dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
        dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
        dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
        dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
        xa = s_q8[m].load_q4(i0, 1);
        xb = s_q8[m].load_q4(i1, 1);
        dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
        dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
        dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
        dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
        dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
        dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
        dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
        dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
        const float sum_d = fmaf(sc0 * s_q8[m].load_d(i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                 sc1 * s_q8[m].load_d(i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
        const float sum_m = fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1));
        a = fmaf(d, sum_d, -dmin * sum_m);
    };
    eval_m(0, a0);
    if (m0 > 1) eval_m(1, a1);
    if (m0 > 2) eval_m(2, a2);
    if (m0 > 3) eval_m(3, a3);
    if (m1 > 0) eval_m(4, b0);
    if (m1 > 1) eval_m(5, b1);
    if (m1 > 2) eval_m(6, b2);
    if (m1 > 3) eval_m(7, b3);
}

/* Wave 10: Bank-free 16-lane sub-warp Q6_K_SoA hoisted-weight dot (SmallK, n_blocks <= 4) for M=1..8. */
__device__ __forceinline__ void q6k_soa_row_dot_m8_sub16_partials(
    const uint8_t* __restrict__ row_ptr,
    const SmemQ8Int4Swiz32      s_q8[8],
    int                         n_blocks,
    int                         sl,
    int                         M,
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3
) {
    const int b   = sl >> 2;
    const int n   = (sl >> 1) & 1;
    const int sub = sl & 1;
    if (b >= n_blocks) return;
    const int m0 = (M > 4) ? 4 : M;
    const int m1 = (M > 4) ? (M - 4) : 0;
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);
    const int bo = sub * 16, qb = (b << 3) + n * 4;
    const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + bo);
    const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + bo);
    const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64 + n * 32 + bo);
    const int8_t* sc = sc_row + b * 16 + n * 8 + sub;
    const int32_t sc0 = __ldg(sc + 0), sc1 = __ldg(sc + 2), sc2 = __ldg(sc + 4), sc3 = __ldg(sc + 6);
    const float db = ult::f16_to_f32(__ldg(d_row + b));
    const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
    const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
    const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
    const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
    const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
    const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
    const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
    const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
    const int32_t w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
    const int32_t w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
    const int32_t w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
    const int32_t w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
    const int32_t w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
    const int32_t w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
    const int32_t w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
    const int32_t w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
    auto eval_m = [&](int m, float& a) {
        uint4 x = s_q8[m].load_q4(qb + 0, sub);
        int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
        d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
        d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
        d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
        float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
        x = s_q8[m].load_q4(qb + 1, sub);
        d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
        d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
        d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
        d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
        ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
        x = s_q8[m].load_q4(qb + 2, sub);
        d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
        d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
        d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
        d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
        ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
        x = s_q8[m].load_q4(qb + 3, sub);
        d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
        d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
        d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
        d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
        ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
        a = db * ss;
    };
    eval_m(0, a0);
    if (m0 > 1) eval_m(1, a1);
    if (m0 > 2) eval_m(2, a2);
    if (m0 > 3) eval_m(3, a3);
    if (m1 > 0) eval_m(4, b0);
    if (m1 > 1) eval_m(5, b1);
    if (m1 > 2) eval_m(6, b2);
    if (m1 > 3) eval_m(7, b3);
}

template <typename SmemT>
__device__ __forceinline__ float q4k_row_dot_m8_soa(
    const BlockQ4_K* __restrict__ row_w,
    const SmemT                   s_q8[8],
    int                           n_blocks,
    int                           lane,
    int                           M
) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const int m0 = (M > 4) ? 4 : M;
    const int m1 = (M > 4) ? (M - 4) : 0;
    if (n_blocks <= 4) {
        const int b = lane >> 3, sub = lane & 7, c = sub >> 1, half = sub & 1;
        if (b < n_blocks) {
            const BlockQ4_K* blk = row_w + b;
            const float d = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
            const int sh0 = (c & 1) * 16;
            const uint32_t dp = (c < 2) ? d03 : d47;
            const uint32_t mp = (c < 2) ? m03 : m47;
            const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
            const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
            const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
            const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
            const uint4 v = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + half * 16);
            const int i0 = (b << 3) + (2 * c + 0);
            const int i1 = (b << 3) + (2 * c + 1);
            auto eval_m = [&](int m, float& a) {
                const uint4 x0 = s_q8[m].load_q4(i0, half);
                const uint4 x1 = s_q8[m].load_q4(i1, half);
                int32_t dt0 = 0, dt1 = 0;
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0.x), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.x), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0.y), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.y), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0.z), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.z), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0.w), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.w), dt1);
                const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
                float r = d * fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0), sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1));
                if (half == 0) r = fmaf(-dmin, fmaf(mn0, s_q8[m].load_s(i0), mn1 * s_q8[m].load_s(i1)), r);
                a = r;
            };
            eval_m(0, a0);
            if (m0 > 1) eval_m(1, a1);
            if (m0 > 2) eval_m(2, a2);
            if (m0 > 3) eval_m(3, a3);
            if (m1 > 0) eval_m(4, b0);
            if (m1 > 1) eval_m(5, b1);
            if (m1 > 2) eval_m(6, b2);
            if (m1 > 3) eval_m(7, b3);
        }
    } else {
        const int b_lane = lane >> 2, c = lane & 3, sh0 = (c & 1) * 16;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ4_K* blk = row_w + b;
            const float d = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
            const uint32_t dp = (c < 2) ? d03 : d47;
            const uint32_t mp = (c < 2) ? m03 : m47;
            const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
            const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
            const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
            const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
            const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
            const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
            const int i0 = (b << 3) + (2 * c + 0);
            const int i1 = (b << 3) + (2 * c + 1);
            auto eval_m = [&](int m, float& a) {
                int32_t dt0 = 0, dt1 = 0;
                uint4 xa = s_q8[m].load_q4(i0, 0);
                uint4 xb = s_q8[m].load_q4(i1, 0);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1);
                xa = s_q8[m].load_q4(i0, 1);
                xb = s_q8[m].load_q4(i1, 1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dt1);
                const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
                const float sx0 = s_q8[m].load_s(i0), sx1 = s_q8[m].load_s(i1);
                const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0), sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1));
                const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
                a += fmaf(d, sum_d, -dmin * sum_m);
            };
            eval_m(0, a0);
            if (m0 > 1) eval_m(1, a1);
            if (m0 > 2) eval_m(2, a2);
            if (m0 > 3) eval_m(3, a3);
            if (m1 > 0) eval_m(4, b0);
            if (m1 > 1) eval_m(5, b1);
            if (m1 > 2) eval_m(6, b2);
            if (m1 > 3) eval_m(7, b3);
        }
    }
    return ult::warp_reduce_sum_8_exact(a0, a1, a2, a3, b0, b1, b2, b3, lane);
}

template <typename SmemT>
__device__ __forceinline__ float q6k_soa_row_dot_m8_soa(
    const uint8_t* __restrict__ row_ptr,
    const SmemT                 s_q8[8],
    int                         n_blocks,
    int                         lane,
    int                         M
) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const int m0 = (M > 4) ? 4 : M;
    const int m1 = (M > 4) ? (M - 4) : 0;
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

    if (n_blocks <= 4) {
        const int b = lane >> 3, n = (lane >> 2) & 1, sub = (lane >> 1) & 1, hi8 = lane & 1;
        if (b < n_blocks) {
            const int bo = sub * 16 + hi8 * 8, qb = (b << 3) + n * 4;
            const uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + bo));
            const uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + 32 + bo));
            const uint2 qh  = __ldg(reinterpret_cast<const uint2*>(qh_row + b * 64 + n * 32 + bo));
            const int8_t* sc = sc_row + b * 16 + n * 8 + sub;
            const int32_t sc0 = __ldg(sc + 0), sc1 = __ldg(sc + 2), sc2 = __ldg(sc + 4), sc3 = __ldg(sc + 6);
            const float db = ult::f16_to_f32(__ldg(d_row + b));
            const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
            const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
            const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
            const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
            const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
            const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
            const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
            const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
            auto eval_m = [&](int m, float& a) {
                const uint2 x0 = s_q8[m].load_q2(qb + 0, sub, hi8);
                const uint2 x1 = s_q8[m].load_q2(qb + 1, sub, hi8);
                const uint2 x2 = s_q8[m].load_q2(qb + 2, sub, hi8);
                const uint2 x3 = s_q8[m].load_q2(qb + 3, sub, hi8);
                int32_t d0 = ult::quant::dp4a(w0_0, static_cast<int32_t>(x0.x), 0);
                int32_t d1 = ult::quant::dp4a(w1_0, static_cast<int32_t>(x1.x), 0);
                int32_t d2 = ult::quant::dp4a(w2_0, static_cast<int32_t>(x2.x), 0);
                int32_t d3 = ult::quant::dp4a(w3_0, static_cast<int32_t>(x3.x), 0);
                d0 = ult::quant::dp4a(w0_1, static_cast<int32_t>(x0.y), d0);
                d1 = ult::quant::dp4a(w1_1, static_cast<int32_t>(x1.y), d1);
                d2 = ult::quant::dp4a(w2_1, static_cast<int32_t>(x2.y), d2);
                d3 = ult::quant::dp4a(w3_1, static_cast<int32_t>(x3.y), d3);
                float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d0);
                ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d1), ss);
                ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d2), ss);
                ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d3), ss);
                a = db * ss;
            };
            eval_m(0, a0);
            if (m0 > 1) eval_m(1, a1);
            if (m0 > 2) eval_m(2, a2);
            if (m0 > 3) eval_m(3, a3);
            if (m1 > 0) eval_m(4, b0);
            if (m1 > 1) eval_m(5, b1);
            if (m1 > 2) eval_m(6, b2);
            if (m1 > 3) eval_m(7, b3);
        }
    } else {
        const int b = lane >> 2, n = (lane >> 1) & 1, sub = lane & 1;
        if (b < n_blocks) {
            const int bo = sub * 16, qb = (b << 3) + n * 4;
            const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + bo);
            const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + bo);
            const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64 + n * 32 + bo);
            const int8_t* sc = sc_row + b * 16 + n * 8 + sub;
            const int32_t sc0 = __ldg(sc + 0), sc1 = __ldg(sc + 2), sc2 = __ldg(sc + 4), sc3 = __ldg(sc + 6);
            const float db = ult::f16_to_f32(__ldg(d_row + b));
            const int32_t w0_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
            const int32_t w1_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
            const int32_t w2_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
            const int32_t w3_0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
            const int32_t w0_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
            const int32_t w1_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
            const int32_t w2_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
            const int32_t w3_1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
            const int32_t w0_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
            const int32_t w1_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
            const int32_t w2_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
            const int32_t w3_2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
            const int32_t w0_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
            const int32_t w1_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
            const int32_t w2_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
            const int32_t w3_3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
            auto eval_m = [&](int m, float& a) {
                uint4 x = s_q8[m].load_q4(qb + 0, sub);
                int32_t d = ult::quant::dp4a(w0_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w0_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w0_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w0_3, static_cast<int32_t>(x.w), d);
                float ss = s_q8[m].load_d(qb + 0) * static_cast<float>(sc0 * d);
                x = s_q8[m].load_q4(qb + 1, sub);
                d = ult::quant::dp4a(w1_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w1_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w1_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w1_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 1), static_cast<float>(sc1 * d), ss);
                x = s_q8[m].load_q4(qb + 2, sub);
                d = ult::quant::dp4a(w2_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w2_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w2_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w2_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 2), static_cast<float>(sc2 * d), ss);
                x = s_q8[m].load_q4(qb + 3, sub);
                d = ult::quant::dp4a(w3_0, static_cast<int32_t>(x.x), 0);
                d = ult::quant::dp4a(w3_1, static_cast<int32_t>(x.y), d);
                d = ult::quant::dp4a(w3_2, static_cast<int32_t>(x.z), d);
                d = ult::quant::dp4a(w3_3, static_cast<int32_t>(x.w), d);
                ss = fmaf(s_q8[m].load_d(qb + 3), static_cast<float>(sc3 * d), ss);
                a = db * ss;
            };
            eval_m(0, a0);
            if (m0 > 1) eval_m(1, a1);
            if (m0 > 2) eval_m(2, a2);
            if (m0 > 3) eval_m(3, a3);
            if (m1 > 0) eval_m(4, b0);
            if (m1 > 1) eval_m(5, b1);
            if (m1 > 2) eval_m(6, b2);
            if (m1 > 3) eval_m(7, b3);
        }
    }
    return ult::warp_reduce_sum_8_exact(a0, a1, a2, a3, b0, b1, b2, b3, lane);
}

/* 4b. Wave 10: Persistent Single-Weight-Read M in [1..8] Fused QKV+Gate GEMV:
 *   - SmallK == true  (K <= 1024): SmemQ8Int4Swiz32[8] (10,240 B), 16-lane dual-row (8 rows/CTA-iter)!
 *   - SmallK == false (K <= 2048): SmemQ8Int4Swiz64[8] (20,480 B), 32-lane (4 rows/CTA-iter, 100 KiB carveout!). */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, SmallK ? 6 : 4)
void fused_qkv_gate_gemv_m8_kernel(
    const BlockQ4_K* __restrict__ wq,
    const BlockQ4_K* __restrict__ wk,
    const void*      __restrict__ wv,
    int                           wv_is_q6k_soa,
    const BlockQ4_K* __restrict__ wgate,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_q,
    uint16_t*        __restrict__ out_k,
    uint16_t*        __restrict__ out_v,
    uint16_t*        __restrict__ out_gate,
    int                           dim_q,
    int                           dim_kv,
    int                           dim_gate,
    int                           n_blocks,
    int                           M
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[8];
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int bid   = static_cast<int>(blockIdx.x);
    const int n_q8  = n_blocks << 3;
    const int k_end = dim_q + dim_kv;
    const int v_end = k_end + dim_kv;
    const int t_end = v_end + dim_gate;

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<8, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, M, tid);
        __syncthreads();
        const int sub_id   = tid >> 4;
        const int sl       = tid & 15;
        const int stride_g = static_cast<int>(gridDim.x) * 8;
        for (int g_base = bid * 8; g_base < t_end; g_base += stride_g) {
            const int g_row = g_base + sub_id;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            uint16_t* dst = nullptr;
            int stride = 0;
            if (g_row < dim_q) {
                q4k_row_dot_m8_sub16_partials(wq + static_cast<size_t>(g_row) * n_blocks, s_q8, n_blocks, sl, M, a0, a1, a2, a3, b0, b1, b2, b3);
                dst = out_q + g_row; stride = dim_q;
            } else if (g_row < k_end) {
                const int row = g_row - dim_q;
                q4k_row_dot_m8_sub16_partials(wk + static_cast<size_t>(row) * n_blocks, s_q8, n_blocks, sl, M, a0, a1, a2, a3, b0, b1, b2, b3);
                dst = out_k + row; stride = dim_kv;
            } else if (g_row < v_end) {
                const int row = g_row - k_end;
                if (wv_is_q6k_soa) {
                    const size_t rstride = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
                    q6k_soa_row_dot_m8_sub16_partials(static_cast<const uint8_t*>(wv) + static_cast<size_t>(row) * rstride,
                                                      s_q8, n_blocks, sl, M, a0, a1, a2, a3, b0, b1, b2, b3);
                } else {
                    q4k_row_dot_m8_sub16_partials(static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(row) * n_blocks,
                                                  s_q8, n_blocks, sl, M, a0, a1, a2, a3, b0, b1, b2, b3);
                }
                dst = out_v + row; stride = dim_kv;
            } else if (g_row < t_end) {
                const int row = g_row - v_end;
                q4k_row_dot_m8_sub16_partials(wgate + static_cast<size_t>(row) * n_blocks, s_q8, n_blocks, sl, M, a0, a1, a2, a3, b0, b1, b2, b3);
                dst = out_gate + row; stride = dim_gate;
            }
            const float r = ult::subwarp16_reduce_sum_8_exact(a0, a1, a2, a3, b0, b1, b2, b3, lane);
            if ((sl & 1) == 0 && dst != nullptr) {
                const int m = sl >> 1;
                if (m < M) dst[m * stride] = ult::f32_to_bf16(r);
            }
        }
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile<8, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, M, tid);
        __syncthreads();
        const int warp_id  = tid >> 5;
        const int stride_g = static_cast<int>(gridDim.x) * 4;
        for (int g_row = bid * 4 + warp_id; g_row < t_end; g_row += stride_g) {
            float r = 0.0f;
            uint16_t* dst = nullptr;
            int stride = 0;
            if (g_row < dim_q) {
                r = q4k_row_dot_m8_soa<SmemT>(wq + static_cast<size_t>(g_row) * n_blocks, s_q8, n_blocks, lane, M);
                dst = out_q + g_row; stride = dim_q;
            } else if (g_row < k_end) {
                const int row = g_row - dim_q;
                r = q4k_row_dot_m8_soa<SmemT>(wk + static_cast<size_t>(row) * n_blocks, s_q8, n_blocks, lane, M);
                dst = out_k + row; stride = dim_kv;
            } else if (g_row < v_end) {
                const int row = g_row - k_end;
                if (wv_is_q6k_soa) {
                    const size_t rstride = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
                    r = q6k_soa_row_dot_m8_soa<SmemT>(static_cast<const uint8_t*>(wv) + static_cast<size_t>(row) * rstride,
                                                      s_q8, n_blocks, lane, M);
                } else {
                    r = q4k_row_dot_m8_soa<SmemT>(static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(row) * n_blocks,
                                                  s_q8, n_blocks, lane, M);
                }
                dst = out_v + row; stride = dim_kv;
            } else {
                const int row = g_row - v_end;
                r = q4k_row_dot_m8_soa<SmemT>(wgate + static_cast<size_t>(row) * n_blocks, s_q8, n_blocks, lane, M);
                dst = out_gate + row; stride = dim_gate;
            }
            if ((lane & 3) == 0) {
                const int m = lane >> 2;
                if (m < M) dst[m * stride] = ult::f32_to_bf16(r);
            }
        }
    }
}

/* 4c. Wave 10: Interleaved Dual-Row + Persistent Fused Q4_K Gate+Up+SwiGLU -> Direct BlockQ8_1 (M in [1..8]).
 * Loads s_q8[m].load_q4() ONCE per token m and shares it across gate & up (50% fewer LDS.128!).
 *   - SmallK == true  (K <= 1024): SmemQ8Int4Swiz32[8] + s_out = 11,264 B, 16-lane (8 sub-warps x 4 rows).
 *   - SmallK == false (K <= 2048): SmemQ8Int4Swiz64[8] + s_out = 21,504 B, 32-lane (4 warps x 8 rows). */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, 4)
void gemv_q4k_swiglu_q8_1_m8_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks,
    int                           M
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[8];
    __shared__ float s_out[8][32];

    const int tid      = static_cast<int>(threadIdx.x);
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int bid      = static_cast<int>(blockIdx.x);
    const int n_q8     = n_blocks << 3;
    const int n_out_blks = out_features >> 5;
    const int m0 = (M > 4) ? 4 : M;
    const int m1 = (M > 4) ? (M - 4) : 0;

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<8, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, M, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile<8, kGemvThreads>(activations, s_q8, n_q8, 0, n_q8, M, tid);
    }
    __syncthreads();

    for (int blk = bid; blk < n_out_blks; blk += static_cast<int>(gridDim.x)) {
        const int base_row = blk << 5;
        if constexpr (SmallK) {
            const int sub_id = tid >> 4;
            const int sl     = tid & 15;
            const int b      = sl >> 2;
            const int c      = sl & 3;
            const int sh0    = (c & 1) * 16;
            const int i0     = (b << 3) + (2 * c + 0);
            const int i1     = i0 + 1;
#pragma unroll 1
            for (int iter = 0; iter < 4; ++iter) {
                const int local_r = sub_id * 4 + iter;
                const int row     = base_row + local_r;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
                if (row < out_features && b < n_blocks) {
                    const size_t woff = static_cast<size_t>(row) * static_cast<size_t>(n_blocks) + b;
                    const BlockQ4_K* bg = w_gate + woff;
                    const BlockQ4_K* bu = w_up + woff;
                    float dg = 0.f, dmg = 0.f, du = 0.f, dmu = 0.f;
                    uint32_t gd03 = 0u, gm03 = 0u, gd47 = 0u, gm47 = 0u;
                    uint32_t ud03 = 0u, um03 = 0u, ud47 = 0u, um47 = 0u;
                    ult::quant::q4k_load_header_u4_cs(bg, dg, dmg, gd03, gm03, gd47, gm47);
                    ult::quant::q4k_load_header_u4_cs(bu, du, dmu, ud03, um03, ud47, um47);
                    const uint32_t gdp = (c < 2) ? gd03 : gd47, gmp = (c < 2) ? gm03 : gm47;
                    const uint32_t udp = (c < 2) ? ud03 : ud47, ump = (c < 2) ? um03 : um47;
                    const float gsc0 = ult::quant::q4k_u8_to_f32_shift(gdp, sh0), gsc1 = ult::quant::q4k_u8_to_f32_shift(gdp, (sh0 + 8));
                    const float gmn0 = ult::quant::q4k_u8_to_f32_shift(gmp, sh0), gmn1 = ult::quant::q4k_u8_to_f32_shift(gmp, (sh0 + 8));
                    const float usc0 = ult::quant::q4k_u8_to_f32_shift(udp, sh0), usc1 = ult::quant::q4k_u8_to_f32_shift(udp, (sh0 + 8));
                    const float umn0 = ult::quant::q4k_u8_to_f32_shift(ump, sh0), umn1 = ult::quant::q4k_u8_to_f32_shift(ump, (sh0 + 8));
                    const uint4 vg0 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32);
                    const uint4 vg1 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32 + 16);
                    const uint4 vu0 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32);
                    const uint4 vu1 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32 + 16);
                    const int32_t g0l_x = static_cast<int32_t>(vg0.x & 0x0F0F0F0Fu);
                    const int32_t g0l_y = static_cast<int32_t>(vg0.y & 0x0F0F0F0Fu);
                    const int32_t g0l_z = static_cast<int32_t>(vg0.z & 0x0F0F0F0Fu);
                    const int32_t g0l_w = static_cast<int32_t>(vg0.w & 0x0F0F0F0Fu);
                    const int32_t g0h_x = static_cast<int32_t>((vg0.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_y = static_cast<int32_t>((vg0.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_z = static_cast<int32_t>((vg0.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_w = static_cast<int32_t>((vg0.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0l_x = static_cast<int32_t>(vu0.x & 0x0F0F0F0Fu);
                    const int32_t u0l_y = static_cast<int32_t>(vu0.y & 0x0F0F0F0Fu);
                    const int32_t u0l_z = static_cast<int32_t>(vu0.z & 0x0F0F0F0Fu);
                    const int32_t u0l_w = static_cast<int32_t>(vu0.w & 0x0F0F0F0Fu);
                    const int32_t u0h_x = static_cast<int32_t>((vu0.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_y = static_cast<int32_t>((vu0.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_z = static_cast<int32_t>((vu0.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_w = static_cast<int32_t>((vu0.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1l_x = static_cast<int32_t>(vg1.x & 0x0F0F0F0Fu);
                    const int32_t g1l_y = static_cast<int32_t>(vg1.y & 0x0F0F0F0Fu);
                    const int32_t g1l_z = static_cast<int32_t>(vg1.z & 0x0F0F0F0Fu);
                    const int32_t g1l_w = static_cast<int32_t>(vg1.w & 0x0F0F0F0Fu);
                    const int32_t g1h_x = static_cast<int32_t>((vg1.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_y = static_cast<int32_t>((vg1.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_z = static_cast<int32_t>((vg1.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_w = static_cast<int32_t>((vg1.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1l_x = static_cast<int32_t>(vu1.x & 0x0F0F0F0Fu);
                    const int32_t u1l_y = static_cast<int32_t>(vu1.y & 0x0F0F0F0Fu);
                    const int32_t u1l_z = static_cast<int32_t>(vu1.z & 0x0F0F0F0Fu);
                    const int32_t u1l_w = static_cast<int32_t>(vu1.w & 0x0F0F0F0Fu);
                    const int32_t u1h_x = static_cast<int32_t>((vu1.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_y = static_cast<int32_t>((vu1.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_z = static_cast<int32_t>((vu1.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_w = static_cast<int32_t>((vu1.w >> 4) & 0x0F0F0F0Fu);
                    auto eval_m = [&](int m, float& ag, float& au) {
                        int32_t dgt0 = 0, dgt1 = 0, dut0 = 0, dut1 = 0;
                        uint4 xa = s_q8[m].load_q4(i0, 0);
                        uint4 xb = s_q8[m].load_q4(i1, 0);
                        dgt0 = ult::quant::dp4a(g0l_x, static_cast<int32_t>(xa.x), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_x, static_cast<int32_t>(xb.x), dgt1);
                        dut0 = ult::quant::dp4a(u0l_x, static_cast<int32_t>(xa.x), dut0);
                        dut1 = ult::quant::dp4a(u0h_x, static_cast<int32_t>(xb.x), dut1);
                        dgt0 = ult::quant::dp4a(g0l_y, static_cast<int32_t>(xa.y), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_y, static_cast<int32_t>(xb.y), dgt1);
                        dut0 = ult::quant::dp4a(u0l_y, static_cast<int32_t>(xa.y), dut0);
                        dut1 = ult::quant::dp4a(u0h_y, static_cast<int32_t>(xb.y), dut1);
                        dgt0 = ult::quant::dp4a(g0l_z, static_cast<int32_t>(xa.z), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_z, static_cast<int32_t>(xb.z), dgt1);
                        dut0 = ult::quant::dp4a(u0l_z, static_cast<int32_t>(xa.z), dut0);
                        dut1 = ult::quant::dp4a(u0h_z, static_cast<int32_t>(xb.z), dut1);
                        dgt0 = ult::quant::dp4a(g0l_w, static_cast<int32_t>(xa.w), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_w, static_cast<int32_t>(xb.w), dgt1);
                        dut0 = ult::quant::dp4a(u0l_w, static_cast<int32_t>(xa.w), dut0);
                        dut1 = ult::quant::dp4a(u0h_w, static_cast<int32_t>(xb.w), dut1);
                        xa = s_q8[m].load_q4(i0, 1);
                        xb = s_q8[m].load_q4(i1, 1);
                        dgt0 = ult::quant::dp4a(g1l_x, static_cast<int32_t>(xa.x), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_x, static_cast<int32_t>(xb.x), dgt1);
                        dut0 = ult::quant::dp4a(u1l_x, static_cast<int32_t>(xa.x), dut0);
                        dut1 = ult::quant::dp4a(u1h_x, static_cast<int32_t>(xb.x), dut1);
                        dgt0 = ult::quant::dp4a(g1l_y, static_cast<int32_t>(xa.y), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_y, static_cast<int32_t>(xb.y), dgt1);
                        dut0 = ult::quant::dp4a(u1l_y, static_cast<int32_t>(xa.y), dut0);
                        dut1 = ult::quant::dp4a(u1h_y, static_cast<int32_t>(xb.y), dut1);
                        dgt0 = ult::quant::dp4a(g1l_z, static_cast<int32_t>(xa.z), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_z, static_cast<int32_t>(xb.z), dgt1);
                        dut0 = ult::quant::dp4a(u1l_z, static_cast<int32_t>(xa.z), dut0);
                        dut1 = ult::quant::dp4a(u1h_z, static_cast<int32_t>(xb.z), dut1);
                        dgt0 = ult::quant::dp4a(g1l_w, static_cast<int32_t>(xa.w), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_w, static_cast<int32_t>(xb.w), dgt1);
                        dut0 = ult::quant::dp4a(u1l_w, static_cast<int32_t>(xa.w), dut0);
                        dut1 = ult::quant::dp4a(u1h_w, static_cast<int32_t>(xb.w), dut1);
                        const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
                        const float sx0 = s_q8[m].load_s(i0), sx1 = s_q8[m].load_s(i1);
                        ag = fmaf(dg, fmaf(gsc0 * dx0, ult::quant::tcb::i32_to_f32_magic(dgt0), gsc1 * dx1 * ult::quant::tcb::i32_to_f32_magic(dgt1)),
                                  -dmg * fmaf(gmn0, sx0, gmn1 * sx1));
                        au = fmaf(du, fmaf(usc0 * dx0, ult::quant::tcb::i32_to_f32_magic(dut0), usc1 * dx1 * ult::quant::tcb::i32_to_f32_magic(dut1)),
                                  -dmu * fmaf(umn0, sx0, umn1 * sx1));
                    };
                    eval_m(0, g0, u0);
                    if (m0 > 1) eval_m(1, g1, u1);
                    if (m0 > 2) eval_m(2, g2, u2);
                    if (m0 > 3) eval_m(3, g3, u3);
                    if (m1 > 0) eval_m(4, g4, u4);
                    if (m1 > 1) eval_m(5, g5, u5);
                    if (m1 > 2) eval_m(6, g6, u6);
                    if (m1 > 3) eval_m(7, g7, u7);
                }
                const float g = ult::subwarp16_reduce_sum_8_exact(g0, g1, g2, g3, g4, g5, g6, g7, lane);
                const float u = ult::subwarp16_reduce_sum_8_exact(u0, u1, u2, u3, u4, u5, u6, u7, lane);
                if ((sl & 1) == 0) {
                    const int m = sl >> 1;
                    if (m < M) s_out[m][local_r] = (row < out_features) ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g) * u)) : 0.0f;
                }
            }
        } else {
            const int b_lane = lane >> 2;
            const int c      = lane & 3;
            const int sh0    = (c & 1) * 16;
#pragma unroll 1
            for (int iter = 0; iter < 8; ++iter) {
                const int local_r = wid * 8 + iter;
                const int row     = base_row + local_r;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
                if (row < out_features) {
                    const size_t woff = static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
                    for (int b = b_lane; b < n_blocks; b += 8) {
                        const BlockQ4_K* bg = w_gate + woff + b;
                        const BlockQ4_K* bu = w_up + woff + b;
                        float dg = 0.f, dmg = 0.f, du = 0.f, dmu = 0.f;
                        uint32_t gd03 = 0u, gm03 = 0u, gd47 = 0u, gm47 = 0u;
                        uint32_t ud03 = 0u, um03 = 0u, ud47 = 0u, um47 = 0u;
                        ult::quant::q4k_load_header_u4_cs(bg, dg, dmg, gd03, gm03, gd47, gm47);
                        ult::quant::q4k_load_header_u4_cs(bu, du, dmu, ud03, um03, ud47, um47);
                        const uint32_t gdp = (c < 2) ? gd03 : gd47, gmp = (c < 2) ? gm03 : gm47;
                        const uint32_t udp = (c < 2) ? ud03 : ud47, ump = (c < 2) ? um03 : um47;
                        const float gsc0 = ult::quant::q4k_u8_to_f32_shift(gdp, sh0), gsc1 = ult::quant::q4k_u8_to_f32_shift(gdp, (sh0 + 8));
                        const float gmn0 = ult::quant::q4k_u8_to_f32_shift(gmp, sh0), gmn1 = ult::quant::q4k_u8_to_f32_shift(gmp, (sh0 + 8));
                        const float usc0 = ult::quant::q4k_u8_to_f32_shift(udp, sh0), usc1 = ult::quant::q4k_u8_to_f32_shift(udp, (sh0 + 8));
                        const float umn0 = ult::quant::q4k_u8_to_f32_shift(ump, sh0), umn1 = ult::quant::q4k_u8_to_f32_shift(ump, (sh0 + 8));
                        const uint4 vg0 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32);
                        const uint4 vg1 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32 + 16);
                        const uint4 vu0 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32);
                        const uint4 vu1 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32 + 16);
                        const int i0 = (b << 3) + (2 * c + 0);
                        const int i1 = i0 + 1;
                        auto eval_m = [&](int m, float& ag, float& au) {
                            int32_t dgt0 = 0, dgt1 = 0, dut0 = 0, dut1 = 0;
                            uint4 xa = s_q8[m].load_q4(i0, 0);
                            uint4 xb = s_q8[m].load_q4(i1, 0);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg0.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu0.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg0.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu0.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg0.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu0.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg0.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu0.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dut1);
                            xa = s_q8[m].load_q4(i0, 1);
                            xb = s_q8[m].load_q4(i1, 1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg1.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu1.x & 0x0F0F0F0Fu), static_cast<int32_t>(xa.x), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.x), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg1.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu1.y & 0x0F0F0F0Fu), static_cast<int32_t>(xa.y), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.y), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg1.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu1.z & 0x0F0F0F0Fu), static_cast<int32_t>(xa.z), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.z), dut1);
                            dgt0 = ult::quant::dp4a(static_cast<int32_t>(vg1.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dgt0);
                            dgt1 = ult::quant::dp4a(static_cast<int32_t>((vg1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dgt1);
                            dut0 = ult::quant::dp4a(static_cast<int32_t>(vu1.w & 0x0F0F0F0Fu), static_cast<int32_t>(xa.w), dut0);
                            dut1 = ult::quant::dp4a(static_cast<int32_t>((vu1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(xb.w), dut1);
                            const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
                            const float sx0 = s_q8[m].load_s(i0), sx1 = s_q8[m].load_s(i1);
                            ag += fmaf(dg, fmaf(gsc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dgt0), gsc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dgt1)),
                                       -dmg * fmaf(gmn0, sx0, gmn1 * sx1));
                            au += fmaf(du, fmaf(usc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dut0), usc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dut1)),
                                       -dmu * fmaf(umn0, sx0, umn1 * sx1));
                        };
                        eval_m(0, g0, u0);
                        if (m0 > 1) eval_m(1, g1, u1);
                        if (m0 > 2) eval_m(2, g2, u2);
                        if (m0 > 3) eval_m(3, g3, u3);
                        if (m1 > 0) eval_m(4, g4, u4);
                        if (m1 > 1) eval_m(5, g5, u5);
                        if (m1 > 2) eval_m(6, g6, u6);
                        if (m1 > 3) eval_m(7, g7, u7);
                    }
                }
                const float g = ult::warp_reduce_sum_8_exact(g0, g1, g2, g3, g4, g5, g6, g7, lane);
                const float u = ult::warp_reduce_sum_8_exact(u0, u1, u2, u3, u4, u5, u6, u7, lane);
                if ((lane & 3) == 0) {
                    const int m = lane >> 2;
                    if (m < M) s_out[m][local_r] = (row < out_features) ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g) * u)) : 0.0f;
                }
            }
        }
        __syncthreads();
        for (int m = wid; m < M; m += 4) {
            ult::quant::warp_quantize_q8_1(s_out[m][lane], lane,
                out_q8 + static_cast<size_t>(m) * n_out_blks + blk);
        }
        if (blk + static_cast<int>(gridDim.x) < n_out_blks) __syncthreads();
    }
}

void launch_q4k_swiglu_q8_1_m4(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq,
                               BlockQ8_1* out_q8, int out_features, int K, int M, cudaStream_t s) {
    if (M < 1 || M > 4 || out_features <= 0 || (out_features & 31) != 0 || K <= 0 || K > 2048 || (K & 255) != 0) return;
    const int n_out_blks = out_features >> 5;
    const int n_blocks = K >> 8;
    const int sms = gpu_sm_count_batch();
    if (n_blocks <= 4) {
        const int cap = sms * 8;
        const int gx = (n_out_blks < cap) ? n_out_blks : cap;
        gemv_q4k_swiglu_q8_1_m4_kernel<true><<<gx, kGemvThreads, 0, s>>>(wg, wu, xq, out_q8, out_features, n_blocks, M);
    } else {
        const int cap = sms * 5;
        const int gx = (n_out_blks < cap) ? n_out_blks : cap;
        enable_max_smem_carveout_once_b<5>(gemv_q4k_swiglu_q8_1_m4_kernel<false>);
        gemv_q4k_swiglu_q8_1_m4_kernel<false><<<gx, kGemvThreads, 0, s>>>(wg, wu, xq, out_q8, out_features, n_blocks, M);
    }
}

void launch_fused_qkv_gate_gemv_m8(const BlockQ4_K* wq, const BlockQ4_K* wk, const void* wv, int wv_is_q6k_soa,
                                   const BlockQ4_K* wgate, const BlockQ8_1* xq, uint16_t* out_q, uint16_t* out_k,
                                   uint16_t* out_v, uint16_t* out_gate, int dim_q, int dim_kv, int dim_gate,
                                   int K, int M, cudaStream_t s) {
    if (M < 1 || M > 8 || K <= 0 || K > 2048 || (K & 255) != 0) return;
    if (dim_q < 0 || dim_kv < 0 || dim_gate < 0) return;
    if (!xq || (dim_q > 0 && (!wq || !out_q)) ||
        (dim_kv > 0 && (!wk || !wv || !out_k || !out_v)) ||
        (dim_gate > 0 && (!wgate || !out_gate))) return;
    if (wv_is_q6k_soa && (reinterpret_cast<uintptr_t>(wv) & 15u) != 0u) return;
    const int total = dim_q + 2 * dim_kv + dim_gate;
    if (total <= 0) return;
    const int n_blocks = K >> 8;
    const int sms = gpu_sm_count_batch();
    if (n_blocks <= 4) {
        const int raw_gx = (total + 7) / 8;
        const int cap = sms * 6;
        const int gx = (raw_gx < cap) ? raw_gx : cap;
        fused_qkv_gate_gemv_m8_kernel<true><<<gx, kGemvThreads, 0, s>>>(
            wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks, M);
    } else {
        const int raw_gx = (total + 3) / 4;
        const int cap = sms * 4;
        const int gx = (raw_gx < cap) ? raw_gx : cap;
        enable_max_smem_carveout_once_b<1>(fused_qkv_gate_gemv_m8_kernel<false>);
        fused_qkv_gate_gemv_m8_kernel<false><<<gx, kGemvThreads, 0, s>>>(
            wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks, M);
    }
}

void launch_q4k_swiglu_q8_1_m8(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq,
                               BlockQ8_1* out_q8, int out_features, int K, int M, cudaStream_t s) {
    if (M < 1 || M > 8 || out_features <= 0 || (out_features & 31) != 0 || K <= 0 || K > 2048 || (K & 255) != 0) return;
    const int n_out_blks = out_features >> 5;
    const int n_blocks = K >> 8;
    const int sms = gpu_sm_count_batch();
    if (n_blocks <= 4) {
        const int cap = sms * 6;
        const int gx = (n_out_blks < cap) ? n_out_blks : cap;
        gemv_q4k_swiglu_q8_1_m8_kernel<true><<<gx, kGemvThreads, 0, s>>>(wg, wu, xq, out_q8, out_features, n_blocks, M);
    } else {
        const int cap = sms * 4;
        const int gx = (n_out_blks < cap) ? n_out_blks : cap;
        enable_max_smem_carveout_once_b<2>(gemv_q4k_swiglu_q8_1_m8_kernel<false>);
        gemv_q4k_swiglu_q8_1_m8_kernel<false><<<gx, kGemvThreads, 0, s>>>(wg, wu, xq, out_q8, out_features, n_blocks, M);
    }
}

void launch_shortconv_gated_q8_1_ring_batch(const uint16_t* bcx, const float* w_conv, float* state,
                                            float* snap_out, float* bx_out, BlockQ8_1* out_q8,
                                            int base_pos, int H, int L, int M, cudaStream_t s) {
    if (H <= 0 || (H & 31) != 0) return;
    shortconv_gated_q8_1_ring_batch_kernel<<<H >> 5, 32, 0, s>>>(bcx, w_conv, state, snap_out, bx_out, out_q8, base_pos, H, L, M);
}

void launch_shortconv_rollback_replay(const float* snap_in, const float* bx_in, float* state,
                                      int base_pos, int H, int L, int n_accept, cudaStream_t s) {
    const int gx = (H + 255) / 256;
    shortconv_rollback_replay_kernel<<<gx, 256, 0, s>>>(snap_in, bx_in, state, base_pos, H, L, n_accept);
}

void launch_qk_norm_rope_lut_kv_batch(uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
                                      const float* q_norm, const float* k_norm, const float2* rope_lut,
                                      uint16_t* k_cache, uint16_t* v_cache, int base_pos, int max_ctx,
                                      int n_q, int n_kv, int hd, float eps, int M, cudaStream_t s,
                                      int kv_cap, int kv_ring_mask) {
    if (hd == 128 &&
        (((reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(k_bf16) |
           reinterpret_cast<uintptr_t>(v_bf16) | reinterpret_cast<uintptr_t>(q_norm) |
           reinterpret_cast<uintptr_t>(k_norm) | reinterpret_cast<uintptr_t>(rope_lut) |
           reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 15u) == 0u)) {
        const int gx = (n_q + n_kv + 3) / 4;
        qk_norm_rope_lut_kv_batch_vec_kernel<128, false><<<dim3(gx, M), 128, 0, s>>>(
            q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache, v_cache, nullptr, nullptr, base_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        return;
    }
    if (hd == 64) {
        const int gx = (n_q + n_kv + 3) / 4;
        qk_norm_rope_lut_kv_batch_vec_kernel<64, false><<<dim3(gx, M), 128, 0, s>>>(
            q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache, v_cache, nullptr, nullptr, base_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        return;
    }
    const int gx = (n_q + n_kv + 7) / 8;
    qk_norm_rope_lut_kv_batch_kernel<false><<<dim3(gx, M), 256, 0, s>>>(
        q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache, v_cache, nullptr, nullptr, base_pos, max_ctx, n_q, n_kv, hd, eps, kv_cap, kv_ring_mask);
}

void launch_qk_norm_rope_lut_kv_batch_q8(uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
                                         const float* q_norm, const float* k_norm, const float2* rope_lut,
                                         int8_t* k_cache_q8, int8_t* v_cache_q8, uint16_t* k_scale, uint16_t* v_scale,
                                         int base_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, int M, cudaStream_t s,
                                         int kv_cap, int kv_ring_mask) {
    if (hd == 128 &&
        (((reinterpret_cast<uintptr_t>(q_bf16) | reinterpret_cast<uintptr_t>(k_bf16) |
           reinterpret_cast<uintptr_t>(v_bf16) | reinterpret_cast<uintptr_t>(q_norm) |
           reinterpret_cast<uintptr_t>(k_norm) | reinterpret_cast<uintptr_t>(rope_lut) |
           reinterpret_cast<uintptr_t>(k_cache_q8) | reinterpret_cast<uintptr_t>(v_cache_q8)) & 15u) == 0u)) {
        const int gx = (n_q + n_kv + 3) / 4;
        qk_norm_rope_lut_kv_batch_vec_kernel<128, true><<<dim3(gx, M), 128, 0, s>>>(
            q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache_q8, v_cache_q8, k_scale, v_scale, base_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        return;
    }
    if (hd == 64) {
        const int gx = (n_q + n_kv + 3) / 4;
        qk_norm_rope_lut_kv_batch_vec_kernel<64, true><<<dim3(gx, M), 128, 0, s>>>(
            q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache_q8, v_cache_q8, k_scale, v_scale, base_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        return;
    }
    const int gx = (n_q + n_kv + 7) / 8;
    qk_norm_rope_lut_kv_batch_kernel<true><<<dim3(gx, M), 256, 0, s>>>(
        q_bf16, k_bf16, v_bf16, q_norm, k_norm, rope_lut, k_cache_q8, v_cache_q8, k_scale, v_scale, base_pos, max_ctx, n_q, n_kv, hd, eps, kv_cap, kv_ring_mask);
}

void launch_kv_norm_rope_lut_batch(const uint16_t* k_bf16, const uint16_t* v_bf16,
                                   const float* k_norm, const float2* rope_lut,
                                   uint16_t* k_cache, uint16_t* v_cache, int base_pos, int max_ctx,
                                   int n_q, int n_kv, int hd, float eps, int M, cudaStream_t s,
                                   int kv_cap, int kv_ring_mask) {
    const int gx = (n_kv + 3) / 4;
    if (hd == 128) {
        qk_norm_rope_lut_kv_batch_vec_kernel<128, false, true><<<dim3(gx, M), 128, 0, s>>>(
            nullptr, k_bf16, v_bf16, nullptr, k_norm, rope_lut, k_cache, v_cache, nullptr, nullptr, base_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
    } else if (hd == 64) {
        qk_norm_rope_lut_kv_batch_vec_kernel<64, false, true><<<dim3(gx, M), 128, 0, s>>>(
            nullptr, k_bf16, v_bf16, nullptr, k_norm, rope_lut, k_cache, v_cache, nullptr, nullptr, base_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
    }
}

void launch_kv_norm_rope_lut_batch_q8(const uint16_t* k_bf16, const uint16_t* v_bf16,
                                      const float* k_norm, const float2* rope_lut,
                                      int8_t* k_cache_q8, int8_t* v_cache_q8, uint16_t* k_scale, uint16_t* v_scale,
                                      int base_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, int M, cudaStream_t s,
                                      int kv_cap, int kv_ring_mask) {
    const int gx = (n_kv + 3) / 4;
    if (hd == 128) {
        qk_norm_rope_lut_kv_batch_vec_kernel<128, true, true><<<dim3(gx, M), 128, 0, s>>>(
            nullptr, k_bf16, v_bf16, nullptr, k_norm, rope_lut, k_cache_q8, v_cache_q8, k_scale, v_scale, base_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
    } else if (hd == 64) {
        qk_norm_rope_lut_kv_batch_vec_kernel<64, true, true><<<dim3(gx, M), 128, 0, s>>>(
            nullptr, k_bf16, v_bf16, nullptr, k_norm, rope_lut, k_cache_q8, v_cache_q8, k_scale, v_scale, base_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
    }
}

void launch_gqa_causal_batch_f16_q8_1(const uint16_t* q_bf16, const uint16_t* k_cache, const uint16_t* v_cache,
                                      const uint16_t* attn_gate_bf16, BlockQ8_1* out_q8, int base_pos, int max_ctx,
                                      int n_q, int n_kv, int hd, int swa_window, float scale, int M, cudaStream_t s,
                                      int kv_cap, int kv_ring_mask) {
    const bool u2_ok = (((reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache)) & 7u) == 0u);
    if (u2_ok && hd == 64) {
        gqa_causal_batch_f16_exact_q8_1_kernel<64, false><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, k_cache, v_cache, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, kv_cap, kv_ring_mask);
        return;
    }
    if (u2_ok && hd == 128) {
        enable_max_smem_carveout_once_b<3>(gqa_causal_batch_f16_exact_q8_1_kernel<128, false>);
        gqa_causal_batch_f16_exact_q8_1_kernel<128, false><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, k_cache, v_cache, nullptr, nullptr, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, kv_cap, kv_ring_mask);
        return;
    }
    gqa_causal_batch_f16_q8_1_kernel<<<dim3(n_q, M), 128, 0, s>>>(
        q_bf16, k_cache, v_cache, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, hd, swa_window, scale, kv_cap, kv_ring_mask);
}

void launch_gqa_causal_batch_q8_q8_1(const uint16_t* q_bf16, const int8_t* k_cache_q8, const int8_t* v_cache_q8,
                                     const uint16_t* k_scale, const uint16_t* v_scale,
                                     const uint16_t* attn_gate_bf16, BlockQ8_1* out_q8, int base_pos, int max_ctx,
                                     int n_q, int n_kv, int hd, int swa_window, float scale, int M, cudaStream_t s,
                                     int kv_cap, int kv_ring_mask) {
    const bool u1_ok = (((reinterpret_cast<uintptr_t>(k_cache_q8) | reinterpret_cast<uintptr_t>(v_cache_q8)) & 3u) == 0u);
    if (u1_ok && hd == 64) {
        gqa_causal_batch_f16_exact_q8_1_kernel<64, true><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, kv_cap, kv_ring_mask);
        return;
    }
    if (u1_ok && hd == 128) {
        enable_max_smem_carveout_once_b<6>(gqa_causal_batch_f16_exact_q8_1_kernel<128, true>);
        gqa_causal_batch_f16_exact_q8_1_kernel<128, true><<<dim3(n_q, M), 256, 0, s>>>(
            q_bf16, k_cache_q8, v_cache_q8, k_scale, v_scale, attn_gate_bf16, out_q8, base_pos, max_ctx, n_q, n_kv, swa_window, scale, kv_cap, kv_ring_mask);
        return;
    }
}

void launch_argmax_bf16_batch(const uint16_t* logits_bf16, int32_t* out_toks, int vocab_size, int M, cudaStream_t s) {
    argmax_bf16_batch_kernel<<<M, 256, 0, s>>>(logits_bf16, out_toks, vocab_size);
}

/* =========================================================================
 * Wave 13: Single-Weight-Read M in [1..16] Fused QKV+Gate & SwiGLU Kernels
 * Bit-exact vs 16x B=1 (exact subwarp16/warp 8-way reductions, 2-pass p=0..1).
 * ========================================================================= */
__device__ __forceinline__ void q6k_soa_unpack_g_batch(
    const uint4& ql0, const uint4& ql1, const uint4& qh, int g,
    int32_t& w0, int32_t& w1, int32_t& w2, int32_t& w3
) {
    if (g == 0) {
        w0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.x, qh.x));
        w1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.y, qh.y));
        w2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.z, qh.z));
        w3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, false>(ql0.w, qh.w));
    } else if (g == 1) {
        w0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.x, qh.x));
        w1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.y, qh.y));
        w2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.z, qh.z));
        w3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, false>(ql1.w, qh.w));
    } else if (g == 2) {
        w0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.x, qh.x));
        w1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.y, qh.y));
        w2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.z, qh.z));
        w3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<0, true>(ql0.w, qh.w));
    } else {
        w0 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.x, qh.x));
        w1 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.y, qh.y));
        w2 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.z, qh.z));
        w3 = static_cast<int32_t>(ult::quant::q6_unpack_iadd3_sub32_i8x4<1, true>(ql1.w, qh.w));
    }
}

/* Wave 16: Hardened Persistent Single-Weight-Read M in [1..16] Fused QKV+Gate GEMV.
 *   - Fixes Wave 13 2x weight re-read bug (loads Q/K/V/Gate weight ONCE across p=0..1!)
 *   - Hoists Q4_K nibble masks once across all 16 tokens (zero LOP3/SHF in inner loop).
 *   - SmallK == true  (K <= 1024): 128t, 4 CTAs/SM, SmemQ8Int4Swiz32[16] = 20,480 B (16-lane, 8 rows/iter).
 *   - SmallK == false (K <= 2048): 256t, 2 CTAs/SM, SmemQ8Int4Swiz64[16] = 40,960 B (32-lane, 8 rows/iter). */
template <bool SmallK>
__global__ __launch_bounds__(SmallK ? 128 : 256, SmallK ? 4 : 2)
void fused_qkv_gate_gemv_m16_kernel(
    const BlockQ4_K* __restrict__ wq,
    const BlockQ4_K* __restrict__ wk,
    const void*      __restrict__ wv,
    int                           wv_is_q6k_soa,
    const BlockQ4_K* __restrict__ wgate,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_q,
    uint16_t*        __restrict__ out_k,
    uint16_t*        __restrict__ out_v,
    uint16_t*        __restrict__ out_gate,
    int                           dim_q,
    int                           dim_kv,
    int                           dim_gate,
    int                           n_blocks,
    int                           M
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[16];
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int bid   = static_cast<int>(blockIdx.x);
    const int n_q8  = n_blocks << 3;
    const int k_end = dim_q + dim_kv;
    const int v_end = k_end + dim_kv;
    const int t_end = v_end + dim_gate;

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<16, 128>(activations, s_q8, n_q8, 0, n_q8, M, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile_256<16>(activations, s_q8, n_q8, 0, n_q8, M, tid);
    }
    __syncthreads();

    const int sub_id   = SmallK ? (tid >> 4) : (tid >> 5);
    const int sl       = SmallK ? (tid & 15) : lane;
    const int b        = sl >> 2;
    const int c        = sl & 3;
    const int sh0      = (c & 1) * 16;
    const int q4_i0    = (b << 3) + (2 * c + 0);
    const int q4_i1    = q4_i0 + 1;
    const int q6_n     = (sl >> 1) & 1;
    const int q6_sub   = sl & 1;
    const int q6_bo    = q6_sub * 16;
    const int q6_qb    = (b << 3) + q6_n * 4;
    const int stride_g = static_cast<int>(gridDim.x) * 8;

    for (int g_base = bid * 8; g_base < t_end; g_base += stride_g) {
        const int g_row = g_base + sub_id;
        uint16_t* dst   = nullptr;
        int stride      = 0;
        bool is_q6k     = false;
        const BlockQ4_K* blk4 = nullptr;
        const uint8_t*   rp6  = nullptr;

        if (g_row < dim_q) {
            blk4 = wq + static_cast<size_t>(g_row) * n_blocks + b;
            dst = out_q + g_row; stride = dim_q;
        } else if (g_row < k_end) {
            const int row = g_row - dim_q;
            blk4 = wk + static_cast<size_t>(row) * n_blocks + b;
            dst = out_k + row; stride = dim_kv;
        } else if (g_row < v_end) {
            const int row = g_row - k_end;
            if (wv_is_q6k_soa) {
                const size_t rstride = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
                rp6 = static_cast<const uint8_t*>(wv) + static_cast<size_t>(row) * rstride;
                is_q6k = true;
            } else {
                blk4 = static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(row) * n_blocks + b;
            }
            dst = out_v + row; stride = dim_kv;
        } else if (g_row < t_end) {
            const int row = g_row - v_end;
            blk4 = wgate + static_cast<size_t>(row) * n_blocks + b;
            dst = out_gate + row; stride = dim_gate;
        }

        const bool active = (dst != nullptr && b < n_blocks);
        float d4 = 0.f, dmin4 = 0.f, sc0 = 0.f, sc1 = 0.f, mn0 = 0.f, mn1 = 0.f;
        int32_t q0l_x = 0, q0l_y = 0, q0l_z = 0, q0l_w = 0;
        int32_t q1l_x = 0, q1l_y = 0, q1l_z = 0, q1l_w = 0;
        int32_t q0h_x = 0, q0h_y = 0, q0h_z = 0, q0h_w = 0;
        int32_t q1h_x = 0, q1h_y = 0, q1h_z = 0, q1h_w = 0;
        uint4 ql0{}, ql1{}, qh{};
        int32_t sc6[4] = {0, 0, 0, 0};
        float db6 = 0.f;

        /* 1x weight load across all 16 tokens (p = 0..1). */
        if (active) {
            if (is_q6k) {
                ql0 = ult::quant::ldg_u4_cs_exact(rp6 + b * 128 + q6_n * 64 + q6_bo);
                ql1 = ult::quant::ldg_u4_cs_exact(rp6 + b * 128 + q6_n * 64 + 32 + q6_bo);
                qh  = ult::quant::ldg_u4_cs_exact(rp6 + n_blocks * 128 + b * 64 + q6_n * 32 + q6_bo);
                ult::quant::q6k_soa_load_sc4_u2_shared(
                    reinterpret_cast<const int8_t*>(rp6 + n_blocks * 192), b, q6_n, q6_sub,
                    sc6[0], sc6[1], sc6[2], sc6[3]);
                db6 = ult::f16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(rp6 + n_blocks * 208) + b));
            } else {
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                uint4 v0{}, v1{};
                if constexpr (SmallK) {
                    ult::quant::q4k_load_header_u4(blk4, d4, dmin4, d03, m03, d47, m47);
                    v0 = ult::quant::ldg_u4_exact(blk4->qs + c * 32);
                    v1 = ult::quant::ldg_u4_exact(blk4->qs + c * 32 + 16);
                } else {
                    ult::quant::q4k_load_header_u4_cs(blk4, d4, dmin4, d03, m03, d47, m47);
                    v0 = ult::quant::ldg_u4_cs_exact(blk4->qs + c * 32);
                    v1 = ult::quant::ldg_u4_cs_exact(blk4->qs + c * 32 + 16);
                }
                const uint32_t dp = (c < 2) ? d03 : d47;
                const uint32_t mp = (c < 2) ? m03 : m47;
                sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
                sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
                mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
                mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
                q0l_x = static_cast<int32_t>(v0.x & 0x0F0F0F0Fu);
                q0l_y = static_cast<int32_t>(v0.y & 0x0F0F0F0Fu);
                q0l_z = static_cast<int32_t>(v0.z & 0x0F0F0F0Fu);
                q0l_w = static_cast<int32_t>(v0.w & 0x0F0F0F0Fu);
                q1l_x = static_cast<int32_t>(v1.x & 0x0F0F0F0Fu);
                q1l_y = static_cast<int32_t>(v1.y & 0x0F0F0F0Fu);
                q1l_z = static_cast<int32_t>(v1.z & 0x0F0F0F0Fu);
                q1l_w = static_cast<int32_t>(v1.w & 0x0F0F0F0Fu);
                q0h_x = static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu);
                q0h_y = static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu);
                q0h_z = static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu);
                q0h_w = static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu);
                q1h_x = static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu);
                q1h_y = static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu);
                q1h_z = static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu);
                q1h_w = static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu);
            }
        }

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int m_base = p * 8;
            float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (active && m_base < M) {
                if (is_q6k) {
                    float ss[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        int32_t w0, w1, w2, w3;
                        q6k_soa_unpack_g_batch(ql0, ql1, qh, g, w0, w1, w2, w3);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int m = m_base + j;
                            if (m < M) {
                                const uint4 x = s_q8[m].load_q4(q6_qb + g, q6_sub);
                                int32_t dt = ult::quant::dp4a(w0, static_cast<int32_t>(x.x), 0);
                                dt = ult::quant::dp4a(w1, static_cast<int32_t>(x.y), dt);
                                dt = ult::quant::dp4a(w2, static_cast<int32_t>(x.z), dt);
                                dt = ult::quant::dp4a(w3, static_cast<int32_t>(x.w), dt);
                                const float dx = s_q8[m].load_d(q6_qb + g);
                                ss[j] = (g == 0) ? (dx * static_cast<float>(sc6[0] * dt))
                                                 : fmaf(dx, static_cast<float>(sc6[g] * dt), ss[j]);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (m_base + j < M) a[j] = db6 * ss[j];
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int m = m_base + j;
                        if (m < M) {
                            uint4 xa = s_q8[m].load_q4(q4_i0, 0);
                            uint4 xb = s_q8[m].load_q4(q4_i1, 0);
                            int32_t dt0 = ult::quant::dp4a(q0l_x, static_cast<int32_t>(xa.x), 0);
                            int32_t dt1 = ult::quant::dp4a(q0h_x, static_cast<int32_t>(xb.x), 0);
                            dt0 = ult::quant::dp4a(q0l_y, static_cast<int32_t>(xa.y), dt0);
                            dt1 = ult::quant::dp4a(q0h_y, static_cast<int32_t>(xb.y), dt1);
                            dt0 = ult::quant::dp4a(q0l_z, static_cast<int32_t>(xa.z), dt0);
                            dt1 = ult::quant::dp4a(q0h_z, static_cast<int32_t>(xb.z), dt1);
                            dt0 = ult::quant::dp4a(q0l_w, static_cast<int32_t>(xa.w), dt0);
                            dt1 = ult::quant::dp4a(q0h_w, static_cast<int32_t>(xb.w), dt1);
                            xa = s_q8[m].load_q4(q4_i0, 1);
                            xb = s_q8[m].load_q4(q4_i1, 1);
                            dt0 = ult::quant::dp4a(q1l_x, static_cast<int32_t>(xa.x), dt0);
                            dt1 = ult::quant::dp4a(q1h_x, static_cast<int32_t>(xb.x), dt1);
                            dt0 = ult::quant::dp4a(q1l_y, static_cast<int32_t>(xa.y), dt0);
                            dt1 = ult::quant::dp4a(q1h_y, static_cast<int32_t>(xb.y), dt1);
                            dt0 = ult::quant::dp4a(q1l_z, static_cast<int32_t>(xa.z), dt0);
                            dt1 = ult::quant::dp4a(q1h_z, static_cast<int32_t>(xb.z), dt1);
                            dt0 = ult::quant::dp4a(q1l_w, static_cast<int32_t>(xa.w), dt0);
                            dt1 = ult::quant::dp4a(q1h_w, static_cast<int32_t>(xb.w), dt1);
                            const float sum_d = fmaf(sc0 * s_q8[m].load_d(q4_i0), ult::quant::q4k_i32_to_f32_magic(dt0),
                                                     sc1 * s_q8[m].load_d(q4_i1) * ult::quant::q4k_i32_to_f32_magic(dt1));
                            const float sum_m = fmaf(mn0, s_q8[m].load_s(q4_i0), mn1 * s_q8[m].load_s(q4_i1));
                            a[j] = fmaf(d4, sum_d, -dmin4 * sum_m);
                        }
                    }
                }
            }
            /* Converged warp reductions AFTER if/else (sub-warps sharing a warp stay lockstep!). */
            if constexpr (SmallK) {
                const float r = ult::subwarp16_reduce_sum_8_exact(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], lane);
                if ((sl & 1) == 0 && dst != nullptr) {
                    const int m = m_base + (sl >> 1);
                    if (m < M) dst[m * stride] = ult::f32_to_bf16(r);
                }
            } else {
                const float r = ult::warp_reduce_sum_8_exact(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], lane);
                if ((lane & 3) == 0 && dst != nullptr) {
                    const int m = m_base + (lane >> 2);
                    if (m < M) dst[m * stride] = ult::f32_to_bf16(r);
                }
            }
        }
    }
}

/* Wave 13: Persistent Single-Weight-Read Fused Q4_K Gate+Up+SwiGLU -> Direct BlockQ8_1 (M in [1..16]).
 *   - SmallK == true  (K <= 1024): 128t, 4 CTAs/SM, SmemQ8Int4Swiz32[16] + s_out[16][32] = 22,528 B (16-lane, 4 rows/sub-warp).
 *   - SmallK == false (K <= 2048): 256t, 2 CTAs/SM, SmemQ8Int4Swiz64[16] + s_out[16][32] = 43,008 B (32-lane, 4 rows/warp). */
template <bool SmallK>
__global__ __launch_bounds__(SmallK ? 128 : 256, SmallK ? 4 : 2)
void gemv_q4k_swiglu_q8_1_m16_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks,
    int                           M
) {
    using SmemT = std::conditional_t<SmallK, SmemQ8Int4Swiz32, SmemQ8Int4Swiz64>;
    __shared__ SmemT s_q8[16];
    __shared__ float s_out[16][32];

    const int tid        = static_cast<int>(threadIdx.x);
    const int wid        = tid >> 5;
    const int lane       = tid & 31;
    const int bid        = static_cast<int>(blockIdx.x);
    const int n_q8       = n_blocks << 3;
    const int n_out_blks = out_features >> 5;

    if constexpr (SmallK) {
        ult::quant::stage_q8_batch_int4_swiz32_tile<16, 128>(activations, s_q8, n_q8, 0, n_q8, M, tid);
    } else {
        ult::quant::stage_q8_batch_int4_swiz_tile_256<16>(activations, s_q8, n_q8, 0, n_q8, M, tid);
    }
    __syncthreads();

    for (int blk = bid; blk < n_out_blks; blk += static_cast<int>(gridDim.x)) {
        const int base_row = blk << 5;
        const int group_id = SmallK ? (tid >> 4) : wid;
        const int gl       = SmallK ? (tid & 15) : lane;
        const int b        = gl >> 2;
        const int c        = gl & 3;
        const int sh0      = (c & 1) * 16;
        const int i0       = (b << 3) + (2 * c + 0);
        const int i1       = i0 + 1;
#pragma unroll 1
        for (int iter = 0; iter < 4; ++iter) {
            const int local_r = group_id * 4 + iter;
            const int row     = base_row + local_r;
            float dg = 0.f, dmg = 0.f, du = 0.f, dmu = 0.f;
            float gsc0 = 0.f, gsc1 = 0.f, gmn0 = 0.f, gmn1 = 0.f;
            float usc0 = 0.f, usc1 = 0.f, umn0 = 0.f, umn1 = 0.f;
            uint4 vg0{}, vg1{}, vu0{}, vu1{};
            const bool active = (row < out_features && b < n_blocks);
            if (active) {
                const size_t woff = static_cast<size_t>(row) * static_cast<size_t>(n_blocks) + b;
                const BlockQ4_K* bg = w_gate + woff;
                const BlockQ4_K* bu = w_up + woff;
                uint32_t gd03 = 0u, gm03 = 0u, gd47 = 0u, gm47 = 0u;
                uint32_t ud03 = 0u, um03 = 0u, ud47 = 0u, um47 = 0u;
                ult::quant::q4k_load_header_u4_cs(bg, dg, dmg, gd03, gm03, gd47, gm47);
                ult::quant::q4k_load_header_u4_cs(bu, du, dmu, ud03, um03, ud47, um47);
                const uint32_t gdp = (c < 2) ? gd03 : gd47, gmp = (c < 2) ? gm03 : gm47;
                const uint32_t udp = (c < 2) ? ud03 : ud47, ump = (c < 2) ? um03 : um47;
                gsc0 = ult::quant::q4k_u8_to_f32_shift(gdp, sh0); gsc1 = ult::quant::q4k_u8_to_f32_shift(gdp, (sh0 + 8));
                gmn0 = ult::quant::q4k_u8_to_f32_shift(gmp, sh0); gmn1 = ult::quant::q4k_u8_to_f32_shift(gmp, (sh0 + 8));
                usc0 = ult::quant::q4k_u8_to_f32_shift(udp, sh0); usc1 = ult::quant::q4k_u8_to_f32_shift(udp, (sh0 + 8));
                umn0 = ult::quant::q4k_u8_to_f32_shift(ump, sh0); umn1 = ult::quant::q4k_u8_to_f32_shift(ump, (sh0 + 8));
                vg0 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32);
                vg1 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32 + 16);
                vu0 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32);
                vu1 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32 + 16);
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int m_base = p * 8;
                float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f, g4 = 0.f, g5 = 0.f, g6 = 0.f, g7 = 0.f;
                float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f, u4 = 0.f, u5 = 0.f, u6 = 0.f, u7 = 0.f;
                if (active && m_base < M) {
                    const int32_t g0l_x = static_cast<int32_t>(vg0.x & 0x0F0F0F0Fu);
                    const int32_t g0l_y = static_cast<int32_t>(vg0.y & 0x0F0F0F0Fu);
                    const int32_t g0l_z = static_cast<int32_t>(vg0.z & 0x0F0F0F0Fu);
                    const int32_t g0l_w = static_cast<int32_t>(vg0.w & 0x0F0F0F0Fu);
                    const int32_t g0h_x = static_cast<int32_t>((vg0.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_y = static_cast<int32_t>((vg0.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_z = static_cast<int32_t>((vg0.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t g0h_w = static_cast<int32_t>((vg0.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0l_x = static_cast<int32_t>(vu0.x & 0x0F0F0F0Fu);
                    const int32_t u0l_y = static_cast<int32_t>(vu0.y & 0x0F0F0F0Fu);
                    const int32_t u0l_z = static_cast<int32_t>(vu0.z & 0x0F0F0F0Fu);
                    const int32_t u0l_w = static_cast<int32_t>(vu0.w & 0x0F0F0F0Fu);
                    const int32_t u0h_x = static_cast<int32_t>((vu0.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_y = static_cast<int32_t>((vu0.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_z = static_cast<int32_t>((vu0.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t u0h_w = static_cast<int32_t>((vu0.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1l_x = static_cast<int32_t>(vg1.x & 0x0F0F0F0Fu);
                    const int32_t g1l_y = static_cast<int32_t>(vg1.y & 0x0F0F0F0Fu);
                    const int32_t g1l_z = static_cast<int32_t>(vg1.z & 0x0F0F0F0Fu);
                    const int32_t g1l_w = static_cast<int32_t>(vg1.w & 0x0F0F0F0Fu);
                    const int32_t g1h_x = static_cast<int32_t>((vg1.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_y = static_cast<int32_t>((vg1.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_z = static_cast<int32_t>((vg1.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t g1h_w = static_cast<int32_t>((vg1.w >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1l_x = static_cast<int32_t>(vu1.x & 0x0F0F0F0Fu);
                    const int32_t u1l_y = static_cast<int32_t>(vu1.y & 0x0F0F0F0Fu);
                    const int32_t u1l_z = static_cast<int32_t>(vu1.z & 0x0F0F0F0Fu);
                    const int32_t u1l_w = static_cast<int32_t>(vu1.w & 0x0F0F0F0Fu);
                    const int32_t u1h_x = static_cast<int32_t>((vu1.x >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_y = static_cast<int32_t>((vu1.y >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_z = static_cast<int32_t>((vu1.z >> 4) & 0x0F0F0F0Fu);
                    const int32_t u1h_w = static_cast<int32_t>((vu1.w >> 4) & 0x0F0F0F0Fu);
                    auto eval_m = [&](int m, float& ag, float& au) {
                        int32_t dgt0 = 0, dgt1 = 0, dut0 = 0, dut1 = 0;
                        uint4 xa = s_q8[m].load_q4(i0, 0);
                        uint4 xb = s_q8[m].load_q4(i1, 0);
                        dgt0 = ult::quant::dp4a(g0l_x, static_cast<int32_t>(xa.x), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_x, static_cast<int32_t>(xb.x), dgt1);
                        dut0 = ult::quant::dp4a(u0l_x, static_cast<int32_t>(xa.x), dut0);
                        dut1 = ult::quant::dp4a(u0h_x, static_cast<int32_t>(xb.x), dut1);
                        dgt0 = ult::quant::dp4a(g0l_y, static_cast<int32_t>(xa.y), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_y, static_cast<int32_t>(xb.y), dgt1);
                        dut0 = ult::quant::dp4a(u0l_y, static_cast<int32_t>(xa.y), dut0);
                        dut1 = ult::quant::dp4a(u0h_y, static_cast<int32_t>(xb.y), dut1);
                        dgt0 = ult::quant::dp4a(g0l_z, static_cast<int32_t>(xa.z), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_z, static_cast<int32_t>(xb.z), dgt1);
                        dut0 = ult::quant::dp4a(u0l_z, static_cast<int32_t>(xa.z), dut0);
                        dut1 = ult::quant::dp4a(u0h_z, static_cast<int32_t>(xb.z), dut1);
                        dgt0 = ult::quant::dp4a(g0l_w, static_cast<int32_t>(xa.w), dgt0);
                        dgt1 = ult::quant::dp4a(g0h_w, static_cast<int32_t>(xb.w), dgt1);
                        dut0 = ult::quant::dp4a(u0l_w, static_cast<int32_t>(xa.w), dut0);
                        dut1 = ult::quant::dp4a(u0h_w, static_cast<int32_t>(xb.w), dut1);
                        xa = s_q8[m].load_q4(i0, 1);
                        xb = s_q8[m].load_q4(i1, 1);
                        dgt0 = ult::quant::dp4a(g1l_x, static_cast<int32_t>(xa.x), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_x, static_cast<int32_t>(xb.x), dgt1);
                        dut0 = ult::quant::dp4a(u1l_x, static_cast<int32_t>(xa.x), dut0);
                        dut1 = ult::quant::dp4a(u1h_x, static_cast<int32_t>(xb.x), dut1);
                        dgt0 = ult::quant::dp4a(g1l_y, static_cast<int32_t>(xa.y), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_y, static_cast<int32_t>(xb.y), dgt1);
                        dut0 = ult::quant::dp4a(u1l_y, static_cast<int32_t>(xa.y), dut0);
                        dut1 = ult::quant::dp4a(u1h_y, static_cast<int32_t>(xb.y), dut1);
                        dgt0 = ult::quant::dp4a(g1l_z, static_cast<int32_t>(xa.z), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_z, static_cast<int32_t>(xb.z), dgt1);
                        dut0 = ult::quant::dp4a(u1l_z, static_cast<int32_t>(xa.z), dut0);
                        dut1 = ult::quant::dp4a(u1h_z, static_cast<int32_t>(xb.z), dut1);
                        dgt0 = ult::quant::dp4a(g1l_w, static_cast<int32_t>(xa.w), dgt0);
                        dgt1 = ult::quant::dp4a(g1h_w, static_cast<int32_t>(xb.w), dgt1);
                        dut0 = ult::quant::dp4a(u1l_w, static_cast<int32_t>(xa.w), dut0);
                        dut1 = ult::quant::dp4a(u1h_w, static_cast<int32_t>(xb.w), dut1);
                        const float dx0 = s_q8[m].load_d(i0), dx1 = s_q8[m].load_d(i1);
                        const float sx0 = s_q8[m].load_s(i0), sx1 = s_q8[m].load_s(i1);
                        ag = fmaf(dg, fmaf(gsc0 * dx0, ult::quant::tcb::i32_to_f32_magic(dgt0), gsc1 * dx1 * ult::quant::tcb::i32_to_f32_magic(dgt1)),
                                  -dmg * fmaf(gmn0, sx0, gmn1 * sx1));
                        au = fmaf(du, fmaf(usc0 * dx0, ult::quant::tcb::i32_to_f32_magic(dut0), usc1 * dx1 * ult::quant::tcb::i32_to_f32_magic(dut1)),
                                  -dmu * fmaf(umn0, sx0, umn1 * sx1));
                    };
                    const int m_rem = M - m_base;
                    if (m_rem > 0) eval_m(m_base + 0, g0, u0);
                    if (m_rem > 1) eval_m(m_base + 1, g1, u1);
                    if (m_rem > 2) eval_m(m_base + 2, g2, u2);
                    if (m_rem > 3) eval_m(m_base + 3, g3, u3);
                    if (m_rem > 4) eval_m(m_base + 4, g4, u4);
                    if (m_rem > 5) eval_m(m_base + 5, g5, u5);
                    if (m_rem > 6) eval_m(m_base + 6, g6, u6);
                    if (m_rem > 7) eval_m(m_base + 7, g7, u7);
                }
                if constexpr (SmallK) {
                    const float g = ult::subwarp16_reduce_sum_8_exact(g0, g1, g2, g3, g4, g5, g6, g7, lane);
                    const float u = ult::subwarp16_reduce_sum_8_exact(u0, u1, u2, u3, u4, u5, u6, u7, lane);
                    if ((gl & 1) == 0) {
                        const int m = m_base + (gl >> 1);
                        if (m < M) s_out[m][local_r] = (row < out_features) ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g) * u)) : 0.0f;
                    }
                } else {
                    const float g = ult::warp_reduce_sum_8_exact(g0, g1, g2, g3, g4, g5, g6, g7, lane);
                    const float u = ult::warp_reduce_sum_8_exact(u0, u1, u2, u3, u4, u5, u6, u7, lane);
                    if ((lane & 3) == 0) {
                        const int m = m_base + (lane >> 2);
                        if (m < M) s_out[m][local_r] = (row < out_features) ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g) * u)) : 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        constexpr int kWarps = SmallK ? 4 : 8;
        for (int m = wid; m < M; m += kWarps) {
            ult::quant::warp_quantize_q8_1(s_out[m][lane], lane,
                out_q8 + static_cast<size_t>(m) * n_out_blks + blk);
        }
        if (blk + static_cast<int>(gridDim.x) < n_out_blks) __syncthreads();
    }
}

/* Wave 35: Warp-Independent s_a_qs-Staged TC-B Q4_K SwiGLU -> Q8_1 M=16 Kernel (K <= 2048).
 *   - SmallK == true  (K <= 1024): 128t (4 warps, 32 rows = 1 BlockQ8_1/CTA), 23,040 B SMEM => 4 CTAs/SM.
 *   - SmallK == false (K <= 2048): 256t (8 warps, 64 rows = 2 BlockQ8_1/CTA), 46,080 B SMEM => 2 CTAs/SM.
 *   - 2-pass #pragma unroll 1 loop shares 100% of MMA regs across Gate & Up (STACK:0, 0-ULP bit-exact). */
template <bool SmallK>
__global__ __launch_bounds__(SmallK ? 128 : 256, SmallK ? 4 : 2)
void gemv_q4k_swiglu_q8_1_m16_tcb_warp_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks,
    int                           M
) {
    constexpr int kWarps    = SmallK ? 4 : 8;
    constexpr int kThreads  = kWarps * 32;
    constexpr int kMaxQ8    = SmallK ? 32 : 64;
    constexpr int kTileRows = kWarps * 8;
    struct SmemLayout {
        uint4 s_a_qs[kMaxQ8][32];
        uint2 s_a_ds[kMaxQ8][8];
        union {
            ult::quant::tcb::TcbQ4kWarpSmem s_w[kWarps];
            float s_out[16][kTileRows];
        } u;
        float s_gate_save[SmallK ? 1 : kWarps][SmallK ? 1 : 128]; /* 4,096 B for !SmallK: keeps g0..g3 out of RF */
    };
    extern __shared__ uint8_t smem_raw[];
    SmemLayout& smem = *reinterpret_cast<SmemLayout*>(smem_raw);
    auto& s_a_qs = smem.s_a_qs;
    auto& s_a_ds = smem.s_a_ds;
    auto& u      = smem.u;

    const int n_q8 = n_blocks << 3;

    ult::quant::tcb::stage_q8_m16_tcb_k32<kMaxQ8, kThreads>(
        activations, n_q8, M, static_cast<int>(threadIdx.x), s_a_qs, s_a_ds);
    __syncthreads();

    const int wid0     = static_cast<int>(threadIdx.x) >> 5;
    const int row_bias = SmallK ? 0 : ((wid0 >= 4) ? (static_cast<int>(gridDim.x) * 32) : 0);
    const int loop_lim = out_features + row_bias;
    const int n_step   = static_cast<int>(gridDim.x) * kTileRows;
    for (int n_base = static_cast<int>(blockIdx.x) * 32 + row_bias + (wid0 & 3) * 8;
         n_base < loop_lim;
         n_base += n_step) {
        const int wid_l  = static_cast<int>(threadIdx.x) >> 5;
        const int lane_l = static_cast<int>(threadIdx.x) & 31;
        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
        float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;

        if (n_base < out_features) {
            const int grp_l = lane_l >> 2;
            const int tig_l = lane_l & 3;
            ult::quant::tcb::TcbQ4kWarpSmem& sm = u.s_w[wid_l];
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const BlockQ4_K* w_ptr = (pass == 0) ? w_gate : w_up;
                auto eval_b = [&](int b, float (&dst)[4][4], bool is_first) {
                    if (b >= n_blocks) {
                        if (is_first) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                dst[c][0] = 0.0f; dst[c][1] = 0.0f; dst[c][2] = 0.0f; dst[c][3] = 0.0f;
                            }
                        }
                        return;
                    }
                    ult::quant::tcb::load_q4k_tile8_warp<!SmallK>(sm, w_ptr, out_features, n_blocks, n_base, b, lane_l);
                    ult::quant::tcb::q4k_tile8_mma_4c_smem<kMaxQ8>(
                        sm, s_a_qs, s_a_ds, b, out_features, n_base, grp_l, tig_l, lane_l, is_first, dst);
                };

                float acc0[4][4];
                if constexpr (SmallK) {
                    float acc1[4][4];
                    eval_b(0, acc0, true); eval_b(2, acc0, false);
                    eval_b(1, acc1, true); eval_b(3, acc1, false);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) acc0[c][k] += acc1[c][k];
                    }
                } else {
                    float acc1[4][4], acc2[4][4];
#pragma unroll 1
                    for (int s = 0; s < 8; ++s) {
                        if (s < 2)      eval_b((s == 0) ? 0 : 4, acc0, s == 0);
                        else if (s < 4) eval_b((s == 2) ? 2 : 6, acc1, s == 2);
                        else if (s < 6) eval_b((s == 4) ? 1 : 5, acc1, s == 4);
                        else            eval_b((s == 6) ? 3 : 7, acc2, s == 6);
                        if (s == 3) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
#pragma unroll
                                for (int k = 0; k < 4; ++k) acc0[c][k] += acc1[c][k];
                            }
                        }
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            acc1[c][k] += acc2[c][k];
                            acc0[c][k] += acc1[c][k];
                        }
                    }
                }

                const float r0 = (acc0[0][0] + acc0[2][0]) + (acc0[1][0] + acc0[3][0]);
                const float r1 = (acc0[0][1] + acc0[2][1]) + (acc0[1][1] + acc0[3][1]);
                const float r2 = (acc0[0][2] + acc0[2][2]) + (acc0[1][2] + acc0[3][2]);
                const float r3 = (acc0[0][3] + acc0[2][3]) + (acc0[1][3] + acc0[3][3]);
                if constexpr (SmallK) {
                    if (pass == 0) {
                        g0 = r0; g1 = r1; g2 = r2; g3 = r3;
                    } else {
                        u0 = r0; u1 = r1; u2 = r2; u3 = r3;
                    }
                } else {
                    if (pass == 0) {
                        smem.s_gate_save[wid_l][lane_l +  0] = r0;
                        smem.s_gate_save[wid_l][lane_l + 32] = r1;
                        smem.s_gate_save[wid_l][lane_l + 64] = r2;
                        smem.s_gate_save[wid_l][lane_l + 96] = r3;
                    }
                    /* Unconditional write breaks SSA loop-carried phi dependency across pass! */
                    u0 = r0; u1 = r1; u2 = r2; u3 = r3;
                }
            }
            if constexpr (!SmallK) {
                g0 = smem.s_gate_save[wid_l][lane_l +  0];
                g1 = smem.s_gate_save[wid_l][lane_l + 32];
                g2 = smem.s_gate_save[wid_l][lane_l + 64];
                g3 = smem.s_gate_save[wid_l][lane_l + 96];
            }
        }

        /* CRITICAL: u.s_out aliases u.s_w across warps! */
        __syncthreads();
        const int n_out_blks = out_features >> 5;
        const int wid  = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int m0   = lane >> 2;
        const int m1   = m0 + 8;
        const int c0_loc = (lane & 3) * 2;
        const int c1_loc = c0_loc + 1;
        const int col0 = wid * 8 + c0_loc;
        const int col1 = col0 + 1;
        const bool ok0 = (n_base + c0_loc < out_features);
        const bool ok1 = (n_base + c1_loc < out_features);
        if (m0 < M) {
            u.s_out[m0][col0] = ok0 ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g0) * u0)) : 0.0f;
            u.s_out[m0][col1] = ok1 ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g1) * u1)) : 0.0f;
        }
        if (m1 < M) {
            u.s_out[m1][col0] = ok0 ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g2) * u2)) : 0.0f;
            u.s_out[m1][col1] = ok1 ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(g3) * u3)) : 0.0f;
        }
        __syncthreads();

        const int ep_blk = n_base >> 5;
        if constexpr (SmallK) {
            for (int m = wid; m < M; m += 4) {
                ult::quant::warp_quantize_q8_1(u.s_out[m][lane], lane,
                    out_q8 + static_cast<size_t>(m) * n_out_blks + ep_blk);
            }
        } else {
            const int ep_sub = wid >> 2;
            if (ep_blk < n_out_blks) {
                for (int m = (wid & 3); m < M; m += 4) {
                    ult::quant::warp_quantize_q8_1(u.s_out[m][ep_sub * 32 + lane], lane,
                        out_q8 + static_cast<size_t>(m) * n_out_blks + ep_blk);
                }
            }
        }
        if (n_base + n_step < loop_lim) __syncthreads();
    }
}

/* Wave 38: Warp-Independent s_a_qs-Staged TC-B Fused QKV+Gate M=16 Kernel (K <= 2048).
 * Requires ((dim_q | dim_kv | dim_gate) & 7) == 0 so each 8-row warp tile is homogeneous.
 *   - SmallK == true  (K <= 1024): 128t (4 warps), 25,152 B dyn SMEM => 4 CTAs/SM.
 *   - SmallK == false (K <= 2048): 256t (8 warps), 50,304 B dyn SMEM => 2 CTAs/SM. */
template <bool SmallK>
__global__ __launch_bounds__(SmallK ? 128 : 256, SmallK ? 4 : 2)
void fused_qkv_gate_gemv_m16_tcb_warp_kernel(
    const BlockQ4_K* __restrict__ wq,
    const BlockQ4_K* __restrict__ wk,
    const void*      __restrict__ wv,
    int                           wv_is_q6k_soa,
    const BlockQ4_K* __restrict__ wgate,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_q,
    uint16_t*        __restrict__ out_k,
    uint16_t*        __restrict__ out_v,
    uint16_t*        __restrict__ out_gate,
    int                           dim_q,
    int                           dim_kv,
    int                           dim_gate,
    int                           n_blocks,
    int                           M
) {
    constexpr int kWarps    = SmallK ? 4 : 8;
    constexpr int kThreads  = kWarps * 32;
    constexpr int kMaxQ8    = SmallK ? 32 : 64;
    constexpr int kTileRows = kWarps * 8;
    struct alignas(16) WarpSmemU {
        union {
            ult::quant::tcb::TcbQ4kWarpSmem q4;
            ult::quant::tcb::TcbQ6kWarpSmem q6;
        };
    };
    struct SmemLayout {
        uint4     s_a_qs[kMaxQ8][32];
        uint2     s_a_ds[kMaxQ8][8];
        WarpSmemU s_w[kWarps];
    };
    extern __shared__ uint8_t smem_raw[];
    SmemLayout& smem = *reinterpret_cast<SmemLayout*>(smem_raw);
    auto& s_a_qs = smem.s_a_qs;
    auto& s_a_ds = smem.s_a_ds;

    const int tid    = static_cast<int>(threadIdx.x);
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int grp_l  = lane >> 2;
    const int tig_l  = lane & 3;
    const int n_q8   = n_blocks << 3;
    const int k_end  = dim_q + dim_kv;
    const int v_end  = k_end + dim_kv;
    const int t_end  = v_end + dim_gate;
    const int step   = static_cast<int>(gridDim.x) * kTileRows;
    const size_t q6_stride = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);

    ult::quant::tcb::stage_q8_m16_tcb_k32<kMaxQ8, kThreads>(
        activations, n_q8, M, tid, s_a_qs, s_a_ds);
    __syncthreads();

    WarpSmemU& sm = smem.s_w[wid];
    const int n_start = SmallK ? ((static_cast<int>(blockIdx.x) * kWarps + wid) * 8)
                               : ((wid * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)) * 8);
    for (int n_base = n_start; n_base < t_end; n_base += step) {
        const BlockQ4_K* w4  = nullptr;
        const uint8_t*   w6  = nullptr;
        uint16_t*        dst = nullptr;
        int seg_n  = 0;
        int local  = 0;
        bool is_q6 = false;
        if (n_base < dim_q) {
            w4 = wq; dst = out_q; seg_n = dim_q; local = n_base;
        } else if (n_base < k_end) {
            w4 = wk; dst = out_k; seg_n = dim_kv; local = n_base - dim_q;
        } else if (n_base < v_end) {
            dst = out_v; seg_n = dim_kv; local = n_base - k_end;
            if (wv_is_q6k_soa) {
                w6 = static_cast<const uint8_t*>(wv);
                is_q6 = true;
            } else {
                w4 = static_cast<const BlockQ4_K*>(wv);
            }
        } else {
            w4 = wgate; dst = out_gate; seg_n = dim_gate; local = n_base - v_end;
        }

        auto eval_b = [&](int b, float (&acc)[4][4], bool is_first) {
            if (b >= n_blocks) {
                if (is_first) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
                    }
                }
                return;
            }
            if (is_q6) {
                ult::quant::tcb::load_q6k_tile8_warp<!SmallK>(sm.q6, w6, q6_stride, seg_n, n_blocks, local, b, lane);
                ult::quant::tcb::q6k_tile8_mma_4c_smem<kMaxQ8>(
                    sm.q6, s_a_qs, s_a_ds, b, seg_n, local, grp_l, tig_l, lane, is_first, acc);
            } else {
                ult::quant::tcb::load_q4k_tile8_warp<!SmallK>(sm.q4, w4, seg_n, n_blocks, local, b, lane);
                ult::quant::tcb::q4k_tile8_mma_4c_smem<kMaxQ8>(
                    sm.q4, s_a_qs, s_a_ds, b, seg_n, local, grp_l, tig_l, lane, is_first, acc);
            }
        };

        float acc0[4][4];
        if constexpr (SmallK) {
            float acc1[4][4];
            eval_b(0, acc0, true); eval_b(2, acc0, false);
            eval_b(1, acc1, true); eval_b(3, acc1, false);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < 4; ++k) acc0[c][k] += acc1[c][k];
            }
        } else {
            float acc1[4][4], acc2[4][4];
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                if (s < 2)      eval_b((s == 0) ? 0 : 4, acc0, s == 0);
                else if (s < 4) eval_b((s == 2) ? 2 : 6, acc1, s == 2);
                else if (s < 6) eval_b((s == 4) ? 1 : 5, acc1, s == 4);
                else            eval_b((s == 6) ? 3 : 7, acc2, s == 6);
                if (s == 3) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) acc0[c][k] += acc1[c][k];
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc1[c][k] += acc2[c][k];
                    acc0[c][k] += acc1[c][k];
                }
            }
        }

        const float r0 = (acc0[0][0] + acc0[2][0]) + (acc0[1][0] + acc0[3][0]);
        const float r1 = (acc0[0][1] + acc0[2][1]) + (acc0[1][1] + acc0[3][1]);
        const float r2 = (acc0[0][2] + acc0[2][2]) + (acc0[1][2] + acc0[3][2]);
        const float r3 = (acc0[0][3] + acc0[2][3]) + (acc0[1][3] + acc0[3][3]);
        const int m0 = grp_l;
        const int m1 = grp_l + 8;
        const int c0 = local + tig_l * 2;
        const int c1 = c0 + 1;
        if (m0 < M) {
            if (c0 < seg_n) dst[static_cast<size_t>(m0) * seg_n + c0] = ult::f32_to_bf16(r0);
            if (c1 < seg_n) dst[static_cast<size_t>(m0) * seg_n + c1] = ult::f32_to_bf16(r1);
        }
        if (m1 < M) {
            if (c0 < seg_n) dst[static_cast<size_t>(m1) * seg_n + c0] = ult::f32_to_bf16(r2);
            if (c1 < seg_n) dst[static_cast<size_t>(m1) * seg_n + c1] = ult::f32_to_bf16(r3);
        }
    }
}

void launch_fused_qkv_gate_gemv_m16(const BlockQ4_K* wq, const BlockQ4_K* wk, const void* wv, int wv_is_q6k_soa,
                                    const BlockQ4_K* wgate, const BlockQ8_1* xq, uint16_t* out_q, uint16_t* out_k,
                                    uint16_t* out_v, uint16_t* out_gate, int dim_q, int dim_kv, int dim_gate,
                                    int K, int M, cudaStream_t s) {
    if (M < 1 || M > 16 || K <= 0 || K > 2048 || (K & 255) != 0) return;
    if (M <= 8) {
        launch_fused_qkv_gate_gemv_m8(wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate,
                                      dim_q, dim_kv, dim_gate, K, M, s);
        return;
    }
    if (dim_q < 0 || dim_kv < 0 || dim_gate < 0) return;
    if (!xq || (dim_q > 0 && (!wq || !out_q)) ||
        (dim_kv > 0 && (!wk || !wv || !out_k || !out_v)) ||
        (dim_gate > 0 && (!wgate || !out_gate))) return;
    if (wv_is_q6k_soa && (reinterpret_cast<uintptr_t>(wv) & 15u) != 0u) return;
    const int total_rows = dim_q + 2 * dim_kv + dim_gate;
    if (total_rows <= 0) return;
    const int n_blocks = K >> 8;
    const int sms = gpu_sm_count_batch();
    const bool use_tcb = (total_rows > 1024) && (((dim_q | dim_kv | dim_gate) & 7) == 0);
    if (n_blocks <= 4) {
        if (use_tcb) {
            constexpr int kDynSmem = 25152; /* 16384 + 2048 + 4 * 1680 */
            const int raw_gx = (total_rows + 31) / 32;
            const int cap = sms * 4;
            const int gx = (raw_gx < cap) ? raw_gx : cap;
            enable_max_smem_carveout_once_b<25>(fused_qkv_gate_gemv_m16_tcb_warp_kernel<true>, kDynSmem);
            fused_qkv_gate_gemv_m16_tcb_warp_kernel<true><<<gx, 128, kDynSmem, s>>>(
                wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks, M);
        } else {
            const int raw_gx = (total_rows + 7) / 8;
            const int cap = sms * 4;
            const int gx = (raw_gx < cap) ? raw_gx : cap;
            enable_max_smem_carveout_once_b<20>(fused_qkv_gate_gemv_m16_kernel<true>);
            fused_qkv_gate_gemv_m16_kernel<true><<<gx, 128, 0, s>>>(
                wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks, M);
        }
    } else {
        if (use_tcb) {
            constexpr int kDynSmem = 50304; /* 32768 + 4096 + 8 * 1680 */
            const int raw_gx8 = (total_rows + 7) / 8;
            const int cap = sms * 2;
            const int gx = (raw_gx8 < cap) ? raw_gx8 : cap;
            enable_max_smem_carveout_once_b<26>(fused_qkv_gate_gemv_m16_tcb_warp_kernel<false>, kDynSmem);
            fused_qkv_gate_gemv_m16_tcb_warp_kernel<false><<<gx, 256, kDynSmem, s>>>(
                wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks, M);
        } else {
            const int raw_gx = (total_rows + 7) / 8;
            const int cap = sms * 2;
            const int gx = (raw_gx < cap) ? raw_gx : cap;
            enable_max_smem_carveout_once_b<21>(fused_qkv_gate_gemv_m16_kernel<false>);
            fused_qkv_gate_gemv_m16_kernel<false><<<gx, 256, 0, s>>>(
                wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks, M);
        }
    }
}

void launch_q4k_swiglu_q8_1_m16(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq,
                                BlockQ8_1* out_q8, int out_features, int K, int M, cudaStream_t s) {
    if (M < 1 || M > 16 || out_features <= 0 || (out_features & 31) != 0 || K <= 0 || K > 2048 || (K & 255) != 0) return;
    if (M <= 8) {
        launch_q4k_swiglu_q8_1_m8(wg, wu, xq, out_q8, out_features, K, M, s);
        return;
    }
    const int n_out_blks = out_features >> 5;
    const int n_blocks = K >> 8;
    const int sms = gpu_sm_count_batch();
    if (n_blocks <= 4) {
        if (out_features >= 1024) {
            constexpr int kDynSmem = 23056; /* 16384 + 2048 + 4608 + 16 */
            const int cap = sms * 4;
            const int gx = (n_out_blks < cap) ? n_out_blks : cap;
            enable_max_smem_carveout_once_b<24>(gemv_q4k_swiglu_q8_1_m16_tcb_warp_kernel<true>, kDynSmem);
            gemv_q4k_swiglu_q8_1_m16_tcb_warp_kernel<true><<<gx, 128, kDynSmem, s>>>(wg, wu, xq, out_q8, out_features, n_blocks, M);
        } else {
            const int cap = sms * 4;
            const int gx = (n_out_blks < cap) ? n_out_blks : cap;
            enable_max_smem_carveout_once_b<22>(gemv_q4k_swiglu_q8_1_m16_kernel<true>);
            gemv_q4k_swiglu_q8_1_m16_kernel<true><<<gx, 128, 0, s>>>(wg, wu, xq, out_q8, out_features, n_blocks, M);
        }
    } else {
        if (out_features >= 1024) {
            constexpr int kDynSmem = 50176; /* 32768 + 4096 + 9216 + 4096 (2x = 100,352 B <= 101,376 B) */
            enable_max_smem_carveout_once_b<27>(gemv_q4k_swiglu_q8_1_m16_tcb_warp_kernel<false>, kDynSmem);
            const int cap = sms * 2;
            const int gx = (n_out_blks < cap) ? n_out_blks : cap;
            gemv_q4k_swiglu_q8_1_m16_tcb_warp_kernel<false><<<gx, 256, kDynSmem, s>>>(wg, wu, xq, out_q8, out_features, n_blocks, M);
        } else {
            const int cap = sms * 2;
            const int gx = (n_out_blks < cap) ? n_out_blks : cap;
            enable_max_smem_carveout_once_b<23>(gemv_q4k_swiglu_q8_1_m16_kernel<false>);
            gemv_q4k_swiglu_q8_1_m16_kernel<false><<<gx, 256, 0, s>>>(wg, wu, xq, out_q8, out_features, n_blocks, M);
        }
    }
}

} /* namespace ult::runtime::ops */
