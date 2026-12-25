#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_types.h"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"
#include "ult/runtime/kv_q8_helpers.cuh"
#include "ult/runtime/fused_norm_vec8.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ult::runtime::ops {

namespace {

constexpr int kGemvThreads    = 128; /* 4 warps/CTA */
constexpr int kMaxAttnSplits  = 28; /* Exact multiple of 28 SMs on RTX 3060 */

/* Dynamic SM count query (cached per device, fallback 28 on RTX 3060). */
inline int ops_gpu_sm_count() {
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

/* Zero-conflict bijective SmemQ8Int4Swiz64[2] helpers (5,120 B, 1x bank-free LDS.128 / LDS.64!).
 * Matches ggml_gemv.cu's exact FP32 accumulation order: fmaf(d, sum_d, -dmin * sum_m). */
__device__ __forceinline__ float q4k_row_dot_int4_swiz(
    const BlockQ4_K* __restrict__        row_w,
    const ult::quant::SmemQ8Int4Swiz64   (&s_q8)[2],
    int                                  n_blocks,
    int                                  lane
) {
    float acc = 0.0f;
    if (n_blocks <= 4) {
        const int b    = lane >> 3;
        const int sub  = lane & 7;
        const int c    = sub >> 1;
        const int half = sub & 1;
        if (b < n_blocks) {
            const BlockQ4_K* blk = row_w + b;
            float d = 0.0f, dmin = 0.0f;
            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::q4k_load_header_u4(blk, d, dmin, d03, m03, d47, m47);
            const int sh0 = (c & 1) * 16;
            const uint32_t dp = (c < 2) ? d03 : d47;
            const uint32_t mp = (c < 2) ? m03 : m47;
            const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
            const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
            const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
            const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
            const uint4 v = ult::quant::ldg_u4_exact(blk->qs + c * 32 + half * 16);
            const int q0 = (b << 3) + (2 * c + 0);
            const int q1 = q0 + 1;
            const uint4 x0 = s_q8[0].load_q4(q0, half);
            const uint4 x1 = s_q8[0].load_q4(q1, half);
            const float dx0 = s_q8[0].load_d(q0), sx0 = s_q8[0].load_s(q0);
            const float dx1 = s_q8[0].load_d(q1), sx1 = s_q8[0].load_s(q1);
            int32_t dt0 = 0, dt1 = 0;
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0.x), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.x), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0.y), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.y), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0.z), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.z), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0.w), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.w), dt1);
            acc = d * fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0),
                           sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1));
            if (half == 0) {
                acc = fmaf(-dmin, fmaf(mn0, sx0, mn1 * sx1), acc);
            }
        }
    } else {
        const int b_lane = lane >> 2;
        const int c      = lane & 3;
        const int sh0    = (c & 1) * 16;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ4_K* blk = row_w + b;
            float d = 0.0f, dmin = 0.0f;
            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::q4k_load_header_u4_cs(blk, d, dmin, d03, m03, d47, m47);
            const uint32_t dp = (c < 2) ? d03 : d47;
            const uint32_t mp = (c < 2) ? m03 : m47;
            const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
            const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
            const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
            const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
            const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
            const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
            const int ch = b >> 3;
            const int q0 = ((b & 7) << 3) + (2 * c + 0);
            const int q1 = q0 + 1;
            const auto& sc = s_q8[ch];
            const uint4 x0a = sc.load_q4(q0, 0);
            const uint4 x1a = sc.load_q4(q1, 0);
            const uint4 x0b = sc.load_q4(q0, 1);
            const uint4 x1b = sc.load_q4(q1, 1);
            const float dx0 = sc.load_d(q0), sx0 = sc.load_s(q0);
            const float dx1 = sc.load_d(q1), sx1 = sc.load_s(q1);
            int32_t dt0 = 0, dt1 = 0;
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), dt1);
            const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0),
                                     sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1));
            const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
            acc += fmaf(d, sum_d, -dmin * sum_m);
        }
    }
    return ult::warp_reduce_sum(acc);
}

__device__ __forceinline__ float q6k_soa_row_dot_int4_swiz(
    const uint8_t* __restrict__          row_ptr,
    const ult::quant::SmemQ8Int4Swiz64   (&s_q8)[2],
    int                                  n_blocks,
    int                                  lane
) {
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

    float acc = 0.0f;
    if (n_blocks <= 4) {
        const int b = lane >> 3, n = (lane >> 2) & 1, sub = (lane >> 1) & 1, hi8 = lane & 1;
        if (b < n_blocks) {
            const int bo = sub * 16 + hi8 * 8;
            const uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + bo));
            const uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + 32 + bo));
            const uint2 qh  = __ldg(reinterpret_cast<const uint2*>(qh_row + b * 64 + n * 32 + bo));
            const int qb = (b << 3) + n * 4;
            const uint2 x0 = s_q8[0].load_q2(qb + 0, sub, hi8);
            const uint2 x1 = s_q8[0].load_q2(qb + 1, sub, hi8);
            const uint2 x2 = s_q8[0].load_q2(qb + 2, sub, hi8);
            const uint2 x3 = s_q8[0].load_q2(qb + 3, sub, hi8);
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
            int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n, sub, sc0, sc1, sc2, sc3);
            float ss = s_q8[0].load_d(qb + 0) * static_cast<float>(sc0 * d0);
            ss = fmaf(s_q8[0].load_d(qb + 1), static_cast<float>(sc1 * d1), ss);
            ss = fmaf(s_q8[0].load_d(qb + 2), static_cast<float>(sc2 * d2), ss);
            ss = fmaf(s_q8[0].load_d(qb + 3), static_cast<float>(sc3 * d3), ss);
            acc = ult::f16_to_f32(__ldg(d_row + b)) * ss;
        }
    } else {
        const int b_lane = lane >> 2, n = (lane >> 1) & 1, sub = lane & 1;
        const int bo = sub * 16;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + bo);
            const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n * 64 + 32 + bo);
            const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64 + n * 32 + bo);
            const int ch = b >> 3;
            const int qb = ((b & 7) << 3) + n * 4;
            const auto& sc_s = s_q8[ch];
            const uint4 x0 = sc_s.load_q4(qb + 0, sub);
            const uint4 x1 = sc_s.load_q4(qb + 1, sub);
            const uint4 x2 = sc_s.load_q4(qb + 2, sub);
            const uint4 x3 = sc_s.load_q4(qb + 3, sub);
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
            int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n, sub, sc0, sc1, sc2, sc3);
            float ss = sc_s.load_d(qb + 0) * static_cast<float>(sc0 * d0);
            ss = fmaf(sc_s.load_d(qb + 1), static_cast<float>(sc1 * d1), ss);
            ss = fmaf(sc_s.load_d(qb + 2), static_cast<float>(sc2 * d2), ss);
            ss = fmaf(sc_s.load_d(qb + 3), static_cast<float>(sc3 * d3), ss);
            acc = fmaf(ult::f16_to_f32(__ldg(d_row + b)), ss, acc);
        }
    }
    return ult::warp_reduce_sum(acc);
}

/* 1. Exact Q6_K_SoA row lookup directly into BF16 (0 duplicate VRAM!). */
__global__ __launch_bounds__(128, 8)
void embed_lookup_q6k_soa_kernel(
    const uint8_t* __restrict__ embd_soa,
    const int32_t* __restrict__ d_tok,
    uint16_t*      __restrict__ out_bf16,
    int                         n_embd,
    int                         vocab_size,
    size_t                      row_stride
) {
    const int nb = n_embd >> 8;
    int tok = *d_tok;
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint8_t*  row    = embd_soa + static_cast<size_t>(tok) * row_stride;
    const uint8_t*  ql_row = row;
    const uint8_t*  qh_row = row + nb * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row + nb * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row + nb * 208);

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
        out_bf16[idx] = ult::f32_to_bf16(d * static_cast<float>(sc_row[sb * 16 + sc_i]) * static_cast<float>(q));
    }
}

/* 2. Fused [Optional Post-Norm] + [Optional Residual Add] + F32-weight RMSNorm + Q8_1 in 1 launch!
 * Intentionally omits __restrict__ on a_bf16, b_bf16, out_resid_bf16 for safe in-place aliasing.
 * Caches up to H=2048 floats in 8 KiB SMEM to eliminate HBM round-trips. */
template <bool FuseResidual, bool FusePostNorm>
__global__ __launch_bounds__(256, 4)
void fused_norm_res_rmsnorm_q8_1_kernel(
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
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;

    float inv_post = 1.0f;
    float r0_0 = 0.0f, r0_1 = 0.0f, r0_2 = 0.0f, r0_3 = 0.0f;
    float r1_0 = 0.0f, r1_1 = 0.0f, r1_2 = 0.0f, r1_3 = 0.0f;
    const bool use_reg_p = FusePostNorm && FuseResidual && (n_embd <= 2048) &&
                           ((n_embd & 1) == 0) &&
                           ((reinterpret_cast<uintptr_t>(a_bf16) & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(b_bf16) & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(out_resid_bf16) & 3u) == 0u);
    if constexpr (FusePostNorm) {
        float sqp = 0.0f;
        const bool vec_p = ((n_embd & 1) == 0) &&
                           ((reinterpret_cast<uintptr_t>(b_bf16) & 3u) == 0u);
        if (vec_p) {
            const uint32_t* b2 = reinterpret_cast<const uint32_t*>(b_bf16);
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
                const float bv = ult::finite_or_zero(ult::bf16_to_f32(b_bf16[i]));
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
                       ((reinterpret_cast<uintptr_t>(a_bf16) & 3u) == 0u) &&
                       (!FuseResidual || (((reinterpret_cast<uintptr_t>(b_bf16) & 3u) == 0u) &&
                                          ((reinterpret_cast<uintptr_t>(out_resid_bf16) & 3u) == 0u)));
    if (vec_a) {
        const uint32_t* a2 = reinterpret_cast<const uint32_t*>(a_bf16);
        const uint32_t* b2 = FuseResidual ? reinterpret_cast<const uint32_t*>(b_bf16) : nullptr;
        uint32_t*       o2 = FuseResidual ? reinterpret_cast<uint32_t*>(out_resid_bf16) : nullptr;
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
                    const float f0 = rb0 * inv_post * ult::finite_or_zero(__ldg(w_post_f32 + i2 * 2));
                    const float f1 = rb1 * inv_post * ult::finite_or_zero(__ldg(w_post_f32 + i2 * 2 + 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const uint32_t bv01 = ult::ptx::cvt_rn_bf16x2_f32(f0, f1);
                    bv0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bv01 & 0xFFFFu)));
                    bv1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bv01 >> 16)));
#else
                    bv0 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(f0)));
                    bv1 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(f1)));
#endif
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
            float v = ult::finite_or_zero(ult::bf16_to_f32(a_bf16[i]));
            if constexpr (FuseResidual) {
                float bv = FusePostNorm
                    ? ((n_embd <= 2048 ? s_x[i] : ult::finite_or_zero(ult::bf16_to_f32(b_bf16[i])))
                       * inv_post * ult::finite_or_zero(__ldg(w_post_f32 + i)))
                    : ult::finite_or_zero(ult::bf16_to_f32(b_bf16[i]));
                if constexpr (FusePostNorm) {
                    bv = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(bv)));
                }
                v = ult::finite_or_zero(v + bv);
                const uint16_t vb = ult::f32_to_bf16(v);
                out_resid_bf16[i] = vb;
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

    /* 1 warp = 1 BlockQ8_1 (32 elems) from SMEM cache (0 HBM re-read!). */
    const int n_q8 = n_embd >> 5;
    for (int blk = wid; blk < n_q8; blk += 8) {
        const int idx = (blk << 5) + lid;
        const float h = (n_embd <= 2048)
            ? s_x[idx]
            : ult::finite_or_zero(ult::bf16_to_f32(FuseResidual ? out_resid_bf16[idx] : a_bf16[idx]));
        const float x = ult::finite_or_zero(h * inv_rms * ult::finite_or_zero(__ldg(w_next_f32 + idx)));
        ult::quant::warp_quantize_q8_1(x, lid, out_q8 + blk);
    }
}

/* 3. Wave 11: 32-Thread (1 warp = 1 Q8_1 block = 32/64 CTAs saturating all 28 SMs!)
 * Coalesced [L-1, H] Ring-Buffer ShortConv + Fused BlockQ8_1 Quantization. */
__global__ __launch_bounds__(32, 16)
void shortconv_gated_q8_1_ring_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv, /* [H, L] */
    float*          __restrict__ state,  /* [L-1, H] coalesced ring buffer */
    BlockQ8_1*      __restrict__ out_q8, /* [H / 32] */
    const int32_t*  __restrict__ d_pos,
    int                          H,
    int                          L
) {
    const int lid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int i   = (blk << 5) + lid;
    if (L <= 0 || H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const float b_g = ult::bf16_to_f32(__ldg(bcx + i));
    const float c_g = ult::bf16_to_f32(__ldg(bcx + H + i));
    const float x_v = ult::bf16_to_f32(__ldg(bcx + 2 * H + i));
    const float bx  = b_g * x_v;

    const int hist_len = L - 1;
    const float* wc = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);
    float acc = 0.0f;

    if (hist_len > 0) {
        const int pos = *d_pos;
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

    ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + blk);
}

/* Wave 33 D4: Fixed-L B=1 ShortConv ring-buffer kernel (eliminates ALL loop-body integer divisions). */
template <int LFixed>
__global__ __launch_bounds__(32, 16)
void shortconv_gated_q8_1_ring_fixed_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv, /* [H, LFixed] */
    float*          __restrict__ state,  /* [LFixed-1, H] coalesced ring buffer */
    BlockQ8_1*      __restrict__ out_q8, /* [H / 32] */
    const int32_t*  __restrict__ d_pos,
    int                          H
) {
    static_assert(LFixed == 3 || LFixed == 7, "Specialized for L in {3, 7}");
    constexpr int kHist = LFixed - 1;
    const int lid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int i   = (blk << 5) + lid;
    if (H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const float b_g = ult::bf16_to_f32(__ldg(bcx + i));
    const float c_g = ult::bf16_to_f32(__ldg(bcx + H + i));
    const float x_v = ult::bf16_to_f32(__ldg(bcx + 2 * H + i));
    const float bx  = b_g * x_v;

    const float* wc = w_conv + static_cast<size_t>(i) * static_cast<size_t>(LFixed);
    const int pos = *d_pos;
    int cur_slot;
    if constexpr (kHist == 2) {
        cur_slot = pos & 1;
    } else {
        cur_slot = ((pos % kHist) + kHist) % kHist;
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kHist; ++k) {
        int slot = cur_slot + k;
        if (slot >= kHist) slot -= kHist;
        acc = fmaf(state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i], __ldg(wc + k), acc);
    }
    acc = fmaf(bx, __ldg(wc + kHist), acc);
    state[static_cast<size_t>(cur_slot) * static_cast<size_t>(H) + i] = bx;

    ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + blk);
}

__device__ __forceinline__ int kv_ring_slot(int t, int ring_mask) {
    return ring_mask ? (t & ring_mask) : t;
}

/* 4. Per-head F32-weight RMSNorm + Precomputed NEOX RoPE LUT + FP16 KV write.
 * Zero powf(), zero __sincosf() at decode time! */
template <bool Q8Kv = false>
__global__ __launch_bounds__(32, 16)
void qk_norm_rope_lut_kv_write_kernel(
    uint16_t*       __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const float*    __restrict__ q_norm_w,
    const float*    __restrict__ k_norm_w,
    const float2*   __restrict__ rope_lut, /* [max_ctx, head_dim/2] (cos, sin) */
    void*           __restrict__ k_cache_v,
    void*           __restrict__ v_cache_v,
    uint16_t*       __restrict__ k_scale_f16,
    uint16_t*       __restrict__ v_scale_f16,
    const int32_t*  __restrict__ d_pos,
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
    const int pos = *d_pos;
    if (pos < 0 || pos >= max_ctx) return;

    const int h    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int half = head_dim >> 1;
    const float2* cs_row = rope_lut + static_cast<size_t>(pos) * static_cast<size_t>(half);

    if (head_dim == 64 || head_dim == 128) {
        if (h < n_q) {
            uint16_t* qh = q_bf16 + h * head_dim;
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
            const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
            {
                const float x0 = q0 * inv * __ldg(q_norm_w + tid);
                const float x1 = q1 * inv * __ldg(q_norm_w + tid + half);
                const float2 cs = __ldg(cs_row + tid);
                qh[tid]        = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
                qh[tid + half] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
            }
            if (head_dim == 128) {
                const float x0 = q2 * inv * __ldg(q_norm_w + tid + 32);
                const float x1 = q3 * inv * __ldg(q_norm_w + tid + 96);
                const float2 cs = __ldg(cs_row + tid + 32);
                qh[tid + 32] = ult::f32_to_bf16(fmaf(x0, cs.x, -x1 * cs.y));
                qh[tid + 96] = ult::f32_to_bf16(fmaf(x0, cs.y,  x1 * cs.x));
            }
        } else {
            const int kv = h - n_q;
            if (kv >= n_kv) return;
            const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
            const int slot = kv_ring_slot(pos, kv_ring_mask);
            const uint16_t* kh = k_bf16 + kv * head_dim;
            const uint16_t* vh = v_bf16 + kv * head_dim;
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
            const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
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
                const float k_amax = kv_q8_warp_max_abs(k_loc);
                const float v_amax = kv_q8_warp_max_abs(v_loc);
                float inv_k = 0.0f, inv_v = 0.0f;
                const uint16_t ks_u = kv_q8_quant_scale(k_amax, inv_k);
                const uint16_t vs_u = kv_q8_quant_scale(v_amax, inv_v);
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
        uint16_t* qh = q_bf16 + h * head_dim;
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
        const int slot = kv_ring_slot(pos, kv_ring_mask);
        const uint16_t* kh = k_bf16 + kv * head_dim;
        const uint16_t* vh = v_bf16 + kv * head_dim;
        const size_t kv_tok_idx = static_cast<size_t>(kv) * stride_kv + slot;
        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += 32) {
            const float v = ult::bf16_to_f32(kh[i]);
            sq = fmaf(v, v, sq);
        }
        sq = ult::warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
        if constexpr (!Q8Kv) {
            uint16_t* kd = k_cache_f16 + kv_tok_idx * head_dim;
            uint16_t* vd = v_cache_f16 + kv_tok_idx * head_dim;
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

/* 4b. Wave 31 (T3): Paired vectorized B=1 QK RMSNorm + NEOX RoPE LUT + FP16/Q8_0 KV write.
 * Uses identical lane order/math to lfm_ops_batch.cu & lfm_ops_tree.cu (kv_diff == 0!). */
template <int HD, bool Q8Kv = false>
__global__ __launch_bounds__(32, 16)
void qk_norm_rope_lut_kv_write_vec_kernel(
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
    const int32_t*  __restrict__ d_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    float                        eps,
    int                          kv_cap,
    int                          kv_ring_mask
) {
    static_assert(HD == 64 || HD == 128, "Vectorized B=1 QK norm/RoPE supports HD in {64, 128}");
    constexpr int kHalf = HD >> 1;
    const int pos = *d_pos;
    if (pos < 0 || pos >= max_ctx) return;

    const int h   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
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
        if (h < n_q) {
            uint16_t* qh = q_bf16 + h * HD;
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
        } else {
            const int kv = h - n_q;
            const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
            const int slot = kv_ring_slot(pos, kv_ring_mask);
            const uint16_t* kh = k_bf16 + kv * HD;
            const uint16_t* vh = v_bf16 + kv * HD;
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
        if (h < n_q) {
            uint16_t* qh = q_bf16 + h * HD;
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
        } else {
            const int kv = h - n_q;
            const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
            const int slot = kv_ring_slot(pos, kv_ring_mask);
            const uint16_t* kh = k_bf16 + kv * HD;
            const uint16_t* vh = v_bf16 + kv * HD;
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

/* 5. GQA-Shared Head-Major Split-KV FP16 Decode Attention (Wave 2A):
 *    - Head-major KV cache [n_kv, max_ctx, head_dim]: 100% contiguous tokens per KV head.
 *    - One CTA per (kvh, sid) shares K/V reads across ALL G = n_q/n_kv Q-heads (4x HBM cut on LFM3, 2x on LFM2!).
 *    - Dynamic active_splits chosen to hit exact multiples of 28 SMs (0% wave tail).
 *    - Fast path A (hd=128, G=4): 32-lane x uint2 (LDG.E.64, 256B coalesced, K+V issued together).
 *    - Fast path B (hd=64,  G=2): 16-lane sub-warp x uint2 (2 tokens/warp = 8 tokens/CTA, uniform warp sync).
 *    - Stage 2 reads d_pos/swa_window/n_kv and scans ONLY active splits (zero dead-split reads, zero sc[] spill). */
__device__ __forceinline__ int choose_active_splits(int span, int n_kv) {
    if (n_kv == 4) {
        if (span <= 64)  return 1;
        if (span <= 128) return 2;
        if (span <= 192) return 4;
        if (span <= 384) return 14; /* 56 CTAs = 2 CTAs/SM (SWA=256 lands here!) */
        return 28;                  /* 112 CTAs = 4 CTAs/SM */
    }
    if (n_kv == 8) {
        if (span <= 64)  return 1;
        if (span <= 128) return 2;
        if (span <= 256) return 4;
        if (span <= 512) return 7;  /* 56 CTAs = 2 CTAs/SM */
        return 14;                  /* 112 CTAs = 4 CTAs/SM */
    }
    if (span <= 64)  return 1;
    if (span <= 192) return 2;
    if (span <= 384) return 4;
    if (span <= 768) return 8;
    return kMaxAttnSplits;
}

__device__ __forceinline__ float subwarp16_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

template <int HD, int G, bool Q8Kv>
struct FastSmemQ {
    alignas(16) float s_q[G][HD];
};
template <int HD, int G>
struct FastSmemQ<HD, G, true> {
    alignas(16) uint32_t s_q_i8[G][HD / 4];
    float s_q_sc[G];
};

template <int HD, int G, bool Q8Kv = false>
__global__ __launch_bounds__(256, 4)
void gqa_splitk_f16_stage1_fast_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_v,
    const void*     __restrict__ v_cache_v,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ v_scale_f16,
    const uint16_t* __restrict__ attn_gate_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    float*          __restrict__ part_acc,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    const int32_t*  __restrict__ d_pos,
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
    static_assert((HD == 64 && G == 2) || (HD == 128 && G == 4), "Unsupported B=1 fast GQA template");
    constexpr int kParts    = (HD == 64) ? 16 : 8;
    constexpr int kOutWarps = HD >> 5;

    __shared__ FastSmemQ<HD, G, Q8Kv> smem_q;
    __shared__ alignas(16) float s_acc[2][kParts][HD]; /* 8,192 B (fits 4 CTAs/SM in default 48 KiB SMEM) */
    __shared__ float             s_m[2][kParts];
    __shared__ float             s_l[2][kParts];

    const int kvh = static_cast<int>(blockIdx.x);
    const int sid = static_cast<int>(blockIdx.y);
    if (kvh >= n_kv || sid >= kMaxAttnSplits || n_kv <= 0 || n_q < n_kv) return;

    const int qh0 = kvh * G;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5; /* 0..7 */
    const int lid = tid & 31;

    const int pos = *d_pos;
    if (pos < 0 || pos >= max_ctx) {
        if (tid == 0) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                part_m[(qh0 + g) * kMaxAttnSplits + sid] = -FLT_MAX;
                part_l[(qh0 + g) * kMaxAttnSplits + sid] = 0.0f;
            }
        }
        return;
    }

    const int seq_len = pos + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits(span, n_kv);
    if (sid >= active) return;

    const int chunk = (span + active - 1) / active;
    const int lo    = t_start + sid * chunk;
    const int hi    = min(lo + chunk, seq_len);
    if (lo >= hi) {
        if (tid == 0) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                part_m[(qh0 + g) * kMaxAttnSplits + sid] = -FLT_MAX;
                part_l[(qh0 + g) * kMaxAttnSplits + sid] = 0.0f;
            }
        }
        return;
    }

    const bool single_split = (active == 1);
    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
    const size_t kv_tok_base  = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);
    const size_t kv_head_base = kv_tok_base * static_cast<size_t>(HD);
    const uint2*    k_u2 = reinterpret_cast<const uint2*>(k_cache_f16 + kv_head_base);
    const uint2*    v_u2 = reinterpret_cast<const uint2*>(v_cache_f16 + kv_head_base);
    const uint32_t* k_u1 = reinterpret_cast<const uint32_t*>(k_cache_q8 + kv_head_base);
    const uint32_t* v_u1 = reinterpret_cast<const uint32_t*>(v_cache_q8 + kv_head_base);
    const uint16_t* k_sc_head = Q8Kv ? (k_scale_f16 + kv_tok_base) : nullptr;
    const uint16_t* v_sc_head = Q8Kv ? (v_scale_f16 + kv_tok_base) : nullptr;

    if constexpr (HD == 128 && G == 4) {
        if constexpr (!Q8Kv) {
            for (int idx = tid; idx < 4 * 128; idx += 256) {
                const int g = idx >> 7;
                const int d = idx & 127;
                smem_q.s_q[g][d] = ult::bf16_to_f32(__ldg(q_bf16 + static_cast<size_t>(qh0 + g) * 128 + d)) * scale;
            }
        } else {
            if (wid < 4) {
                kv_q8_quantize_q_head_subwarp<128>(
                    q_bf16 + static_cast<size_t>(qh0 + wid) * 128u,
                    scale, lid, smem_q.s_q_i8[wid], &smem_q.s_q_sc[wid]);
            }
        }
        __syncthreads();

        float m_g[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
        float l_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o0[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
        float o2[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
        float o3[4]  = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (!Q8Kv) {
            /* Wave 51D: kv_ring_mask==0 pointer-increment fast path + streaming .cs loads (0-ULP). */
            auto step_tok_f16 = [&](const uint2& ku, const uint2& vu) {
                const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                const float kx1 = __low2float(kh1), ky1 = __high2float(kh1);
                const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                const float vx1 = __low2float(vh1), vy1 = __high2float(vh1);

#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 qv = *reinterpret_cast<const float4*>(&smem_q.s_q[g][lid * 4]);
                    float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
                    dot = ult::finite_or_zero(ult::warp_reduce_sum(dot));
                    if (dot > m_g[g]) {
                        const float a = __expf(m_g[g] - dot);
                        l_g[g] = fmaf(l_g[g], a, 1.0f);
                        m_g[g] = dot;
                        o0[g] = fmaf(o0[g], a, vx0);
                        o1[g] = fmaf(o1[g], a, vy0);
                        o2[g] = fmaf(o2[g], a, vx1);
                        o3[g] = fmaf(o3[g], a, vy1);
                    } else {
                        const float p = __expf(dot - m_g[g]);
                        l_g[g] += p;
                        o0[g] = fmaf(p, vx0, o0[g]);
                        o1[g] = fmaf(p, vy0, o1[g]);
                        o2[g] = fmaf(p, vx1, o2[g]);
                        o3[g] = fmaf(p, vy1, o3[g]);
                    }
                }
            };
            if (kv_ring_mask == 0) {
                const uint2* kp = k_u2 + static_cast<size_t>(lo + wid) * 32u + lid;
                const uint2* vp = v_u2 + static_cast<size_t>(lo + wid) * 32u + lid;
#pragma unroll 2
                for (int t = lo + wid; t < hi; t += 8, kp += 256u, vp += 256u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    step_tok_f16(ult::ptx::ldg_u2_cs(kp), ult::ptx::ldg_u2_cs(vp));
#else
                    step_tok_f16(__ldg(kp), __ldg(vp));
#endif
                }
            } else {
                for (int t = lo + wid; t < hi; t += 8) {
                    const int slot = kv_ring_slot(t, kv_ring_mask);
                    const size_t u2_off = static_cast<size_t>(slot) * 32u + lid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    step_tok_f16(ult::ptx::ldg_u2_cs(k_u2 + u2_off), ult::ptx::ldg_u2_cs(v_u2 + u2_off));
#else
                    step_tok_f16(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off));
#endif
                }
            }
        } else {
            /* Wave 25: Bank-free 4B LDS for q_i8 + warp-uniform q_sc broadcast (fits 4 CTAs/SM, STACK:0!),
             * DP4A + REDUX.SUM.S32, 0x4B400000 magic i32->f32, 0x6400 FP16-magic V unpack, log2 EX2. */
            auto step_tok_q8 = [&](uint32_t ku, uint32_t vu, uint16_t k_sc_u, uint16_t v_sc_u) {
                const float k_sc = ult::f16_to_f32(k_sc_u);
                const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t qi = smem_q.s_q_i8[g][lid];
                    const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(qi), static_cast<int32_t>(ku), 0);
                    const int32_t ds = kv_q8_warp_reduce_sum_s32(dp);
                    const float dot  = ult::finite_or_zero(kv_q8_i32_dot_to_f32(ds) * (smem_q.s_q_sc[g] * k_sc));
                    if (dot > m_g[g]) {
                        const float a = kv_q8_fast_ex2(m_g[g] - dot);
                        l_g[g] = fmaf(l_g[g], a, 1.0f);
                        m_g[g] = dot;
                        o0[g] = fmaf(o0[g], a, vf.x);
                        o1[g] = fmaf(o1[g], a, vf.y);
                        o2[g] = fmaf(o2[g], a, vf.z);
                        o3[g] = fmaf(o3[g], a, vf.w);
                    } else {
                        const float p = kv_q8_fast_ex2(dot - m_g[g]);
                        l_g[g] += p;
                        o0[g] = fmaf(p, vf.x, o0[g]);
                        o1[g] = fmaf(p, vf.y, o1[g]);
                        o2[g] = fmaf(p, vf.z, o2[g]);
                        o3[g] = fmaf(p, vf.w, o3[g]);
                    }
                }
            };
            if (kv_ring_mask == 0) {
                int t = lo + wid;
                const uint32_t* kp = k_u1 + static_cast<size_t>(t) * 32u + lid;
                const uint32_t* vp = v_u1 + static_cast<size_t>(t) * 32u + lid;
                const uint16_t* ksp = k_sc_head + t;
                const uint16_t* vsp = v_sc_head + t;
#pragma unroll 2
                for (; t < hi; t += 8, kp += 256, vp += 256, ksp += 8, vsp += 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    step_tok_q8(ult::ptx::ldg_u32_cs(kp), ult::ptx::ldg_u32_cs(vp), __ldg(ksp), __ldg(vsp));
#else
                    step_tok_q8(__ldg(kp), __ldg(vp), __ldg(ksp), __ldg(vsp));
#endif
                }
            } else {
                for (int t = lo + wid; t < hi; t += 8) {
                    const int slot = kv_ring_slot(t, kv_ring_mask);
                    const size_t u2_off = static_cast<size_t>(slot) * 32u + lid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    step_tok_q8(ult::ptx::ldg_u32_cs(k_u1 + u2_off), ult::ptx::ldg_u32_cs(v_u1 + u2_off), __ldg(k_sc_head + slot), __ldg(v_sc_head + slot));
#else
                    step_tok_q8(__ldg(k_u1 + u2_off), __ldg(v_u1 + u2_off), __ldg(k_sc_head + slot), __ldg(v_sc_head + slot));
#endif
                }
            }
        }

        /* 2-pair simultaneous epilogue: cuts barriers 4 -> 2, activates all 8 warps! */
#pragma unroll
        for (int g = 0; g < 4; g += 2) {
            reinterpret_cast<float4*>(s_acc[0][wid])[lid] = make_float4(o0[g], o1[g], o2[g], o3[g]);
            reinterpret_cast<float4*>(s_acc[1][wid])[lid] = make_float4(o0[g + 1], o1[g + 1], o2[g + 1], o3[g + 1]);
            if (lid == 0) {
                s_m[0][wid] = m_g[g];
                s_l[0][wid] = l_g[g];
                s_m[1][wid] = m_g[g + 1];
                s_l[1][wid] = l_g[g + 1];
            }
            __syncthreads();
            const int ep_slot = wid >> 2; /* 0..1 */
            const int ep_w    = wid & 3;  /* 0..3 */
            float gm = -FLT_MAX;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[ep_slot][w] > 0.0f) gm = fmaxf(gm, s_m[ep_slot][w]);
            }
            float gl = 0.0f;
            float sc[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sc[w] = (s_l[ep_slot][w] > 0.0f)
                    ? (Q8Kv ? kv_q8_fast_ex2(s_m[ep_slot][w] - gm) : __expf(s_m[ep_slot][w] - gm))
                    : 0.0f;
                gl += s_l[ep_slot][w] * sc[w];
            }
            const int qh = qh0 + g + ep_slot;
            const int d  = (ep_w << 5) + lid;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) v = fmaf(s_acc[ep_slot][w][d], sc[w], v);
            if (single_split) {
                const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                float gate = 1.0f;
                if (attn_gate_bf16 != nullptr) {
                    const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + qh));
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
                }
                ult::quant::warp_quantize_q8_1(v * (inv_l * gate), lid, out_q8 + qh * kOutWarps + ep_w);
            } else {
                const int meta_idx = qh * kMaxAttnSplits + sid;
                if (ep_w == 0 && lid == 0) {
                    part_m[meta_idx] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                    part_l[meta_idx] = gl;
                }
                part_acc[static_cast<size_t>(meta_idx) * 128u + d] = v;
            }
            if (g == 0) __syncthreads();
        }
    } else {
        /* HD == 64 && G == 2: 16 sub-warps x uint2 (16 tokens/CTA/iter), branch-free unrolled main loop! */
        const int sub   = lid >> 4;        /* 0..1 */
        const int sl    = lid & 15;        /* 0..15 */
        const int sw_id = wid * 2 + sub;   /* 0..15 */
        if constexpr (!Q8Kv) {
            if (tid < 128) {
                const int g = tid >> 6;
                const int d = tid & 63;
                smem_q.s_q[g][d] = ult::bf16_to_f32(__ldg(q_bf16 + static_cast<size_t>(qh0 + g) * 64 + d)) * scale;
            }
        } else {
            if (wid == 0) {
                kv_q8_quantize_q_head_subwarp<64>(
                    q_bf16 + static_cast<size_t>(qh0 + sub) * 64u,
                    scale, sl, smem_q.s_q_i8[sub], &smem_q.s_q_sc[sub]);
            }
        }
        __syncthreads();

        float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
        float o0x = 0.0f, o0y = 0.0f, o0z = 0.0f, o0w = 0.0f;
        float o1x = 0.0f, o1y = 0.0f, o1z = 0.0f, o1w = 0.0f;

        if constexpr (!Q8Kv) {
            /* Wave 51D: kv_ring_mask==0 pointer-increment fast path + streaming .cs loads (0-ULP). */
            const float4 q0v = *reinterpret_cast<const float4*>(&smem_q.s_q[0][sl * 4]);
            const float4 q1v = *reinterpret_cast<const float4*>(&smem_q.s_q[1][sl * 4]);
            auto step_tok_f16_hd64 = [&](const uint2& ku, const uint2& vu) {
                const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                const float kx1 = __low2float(kh1), ky1 = __high2float(kh1);
                const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                const float vx1 = __low2float(vh1), vy1 = __high2float(vh1);

                float d0 = fmaf(q0v.w, ky1, fmaf(q0v.z, kx1, fmaf(q0v.y, ky0, q0v.x * kx0)));
                float d1 = fmaf(q1v.w, ky1, fmaf(q1v.z, kx1, fmaf(q1v.y, ky0, q1v.x * kx0)));
                d0 = ult::finite_or_zero(subwarp16_reduce_sum(d0));
                d1 = ult::finite_or_zero(subwarp16_reduce_sum(d1));

                if (d0 > m0) {
                    const float a = __expf(m0 - d0);
                    l0 = fmaf(l0, a, 1.0f); m0 = d0;
                    o0x = fmaf(o0x, a, vx0); o0y = fmaf(o0y, a, vy0);
                    o0z = fmaf(o0z, a, vx1); o0w = fmaf(o0w, a, vy1);
                } else {
                    const float p = __expf(d0 - m0);
                    l0 += p;
                    o0x = fmaf(p, vx0, o0x); o0y = fmaf(p, vy0, o0y);
                    o0z = fmaf(p, vx1, o0z); o0w = fmaf(p, vy1, o0w);
                }
                if (d1 > m1) {
                    const float a = __expf(m1 - d1);
                    l1 = fmaf(l1, a, 1.0f); m1 = d1;
                    o1x = fmaf(o1x, a, vx0); o1y = fmaf(o1y, a, vy0);
                    o1z = fmaf(o1z, a, vx1); o1w = fmaf(o1w, a, vy1);
                } else {
                    const float p = __expf(d1 - m1);
                    l1 += p;
                    o1x = fmaf(p, vx0, o1x); o1y = fmaf(p, vy0, o1y);
                    o1z = fmaf(p, vx1, o1z); o1w = fmaf(p, vy1, o1w);
                }
            };
            int t_base = lo + wid * 2;
            if (kv_ring_mask == 0) {
                const uint2* kp = k_u2 + static_cast<size_t>(t_base + sub) * 16u + sl;
                const uint2* vp = v_u2 + static_cast<size_t>(t_base + sub) * 16u + sl;
#pragma unroll 2
                for (; t_base + 1 < hi; t_base += 16, kp += 256u, vp += 256u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    step_tok_f16_hd64(ult::ptx::ldg_u2_cs(kp), ult::ptx::ldg_u2_cs(vp));
#else
                    step_tok_f16_hd64(__ldg(kp), __ldg(vp));
#endif
                }
            } else {
#pragma unroll 2
                for (; t_base + 1 < hi; t_base += 16) {
                    const int t = t_base + sub;
                    const int slot = kv_ring_slot(t, kv_ring_mask);
                    const size_t u2_off = static_cast<size_t>(slot) * 16u + sl;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    step_tok_f16_hd64(ult::ptx::ldg_u2_cs(k_u2 + u2_off), ult::ptx::ldg_u2_cs(v_u2 + u2_off));
#else
                    step_tok_f16_hd64(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off));
#endif
                }
            }
            if (t_base < hi) {
                const int t = t_base + sub;
                const bool valid = (t < hi);
                float kx0 = 0.0f, ky0 = 0.0f, kx1 = 0.0f, ky1 = 0.0f;
                float vx0 = 0.0f, vy0 = 0.0f, vx1 = 0.0f, vy1 = 0.0f;
                if (valid) {
                    const int slot = kv_ring_slot(t, kv_ring_mask);
                    const size_t u2_off = static_cast<size_t>(slot) * 16u + sl;
                    const uint2 ku = __ldg(k_u2 + u2_off);
                    const uint2 vu = __ldg(v_u2 + u2_off);
                    const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                    const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                    kx0 = __low2float(kh0); ky0 = __high2float(kh0);
                    kx1 = __low2float(kh1); ky1 = __high2float(kh1);
                    const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                    const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                    vx0 = __low2float(vh0); vy0 = __high2float(vh0);
                    vx1 = __low2float(vh1); vy1 = __high2float(vh1);
                }
                float d0 = fmaf(q0v.w, ky1, fmaf(q0v.z, kx1, fmaf(q0v.y, ky0, q0v.x * kx0)));
                float d1 = fmaf(q1v.w, ky1, fmaf(q1v.z, kx1, fmaf(q1v.y, ky0, q1v.x * kx0)));
                d0 = ult::finite_or_zero(subwarp16_reduce_sum(d0));
                d1 = ult::finite_or_zero(subwarp16_reduce_sum(d1));
                if (valid) {
                    if (d0 > m0) {
                        const float a = __expf(m0 - d0);
                        l0 = fmaf(l0, a, 1.0f); m0 = d0;
                        o0x = fmaf(o0x, a, vx0); o0y = fmaf(o0y, a, vy0);
                        o0z = fmaf(o0z, a, vx1); o0w = fmaf(o0w, a, vy1);
                    } else {
                        const float p = __expf(d0 - m0);
                        l0 += p;
                        o0x = fmaf(p, vx0, o0x); o0y = fmaf(p, vy0, o0y);
                        o0z = fmaf(p, vx1, o0z); o0w = fmaf(p, vy1, o0w);
                    }
                    if (d1 > m1) {
                        const float a = __expf(m1 - d1);
                        l1 = fmaf(l1, a, 1.0f); m1 = d1;
                        o1x = fmaf(o1x, a, vx0); o1y = fmaf(o1y, a, vy0);
                        o1z = fmaf(o1z, a, vx1); o1w = fmaf(o1w, a, vy1);
                    } else {
                        const float p = __expf(d1 - m1);
                        l1 += p;
                        o1x = fmaf(p, vx0, o1x); o1y = fmaf(p, vy0, o1y);
                        o1z = fmaf(p, vx1, o1z); o1w = fmaf(p, vy1, o1w);
                    }
                }
            }
        } else {
            /* Wave 25: Register-preloaded INT8 Q, DP4A + subwarp16 S32 reduce, 0x4B400000 + 0x6400 magic, log2 EX2. */
            const uint32_t q0_i8 = smem_q.s_q_i8[0][sl];
            const uint32_t q1_i8 = smem_q.s_q_i8[1][sl];
            const float q0_sc = smem_q.s_q_sc[0];
            const float q1_sc = smem_q.s_q_sc[1];
            auto step_tok_q8 = [&](uint32_t ku, uint32_t vu, uint16_t k_sc_u, uint16_t v_sc_u) {
                const float k_sc = ult::f16_to_f32(k_sc_u);
                const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
                const int32_t dp0 = kv_q8_dp4a_s32(static_cast<int32_t>(q0_i8), static_cast<int32_t>(ku), 0);
                const int32_t dp1 = kv_q8_dp4a_s32(static_cast<int32_t>(q1_i8), static_cast<int32_t>(ku), 0);
                const float d0 = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp0)) * (q0_sc * k_sc));
                const float d1 = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp1)) * (q1_sc * k_sc));
                if (d0 > m0) {
                    const float a = kv_q8_fast_ex2(m0 - d0);
                    l0 = fmaf(l0, a, 1.0f); m0 = d0;
                    o0x = fmaf(o0x, a, vf.x); o0y = fmaf(o0y, a, vf.y);
                    o0z = fmaf(o0z, a, vf.z); o0w = fmaf(o0w, a, vf.w);
                } else {
                    const float p = kv_q8_fast_ex2(d0 - m0);
                    l0 += p;
                    o0x = fmaf(p, vf.x, o0x); o0y = fmaf(p, vf.y, o0y);
                    o0z = fmaf(p, vf.z, o0z); o0w = fmaf(p, vf.w, o0w);
                }
                if (d1 > m1) {
                    const float a = kv_q8_fast_ex2(m1 - d1);
                    l1 = fmaf(l1, a, 1.0f); m1 = d1;
                    o1x = fmaf(o1x, a, vf.x); o1y = fmaf(o1y, a, vf.y);
                    o1z = fmaf(o1z, a, vf.z); o1w = fmaf(o1w, a, vf.w);
                } else {
                    const float p = kv_q8_fast_ex2(d1 - m1);
                    l1 += p;
                    o1x = fmaf(p, vf.x, o1x); o1y = fmaf(p, vf.y, o1y);
                    o1z = fmaf(p, vf.z, o1z); o1w = fmaf(p, vf.w, o1w);
                }
            };
            int t_base = lo + wid * 2;
            if (kv_ring_mask == 0) {
                const int t0 = t_base + sub;
                const uint32_t* kp  = k_u1 + static_cast<size_t>(t0) * 16u + sl;
                const uint32_t* vp  = v_u1 + static_cast<size_t>(t0) * 16u + sl;
                const uint16_t* ksp = k_sc_head + t0;
                const uint16_t* vsp = v_sc_head + t0;
#pragma unroll 2
                for (; t_base + 1 < hi; t_base += 16, kp += 256, vp += 256, ksp += 16, vsp += 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    step_tok_q8(ult::ptx::ldg_u32_cs(kp), ult::ptx::ldg_u32_cs(vp), __ldg(ksp), __ldg(vsp));
#else
                    step_tok_q8(__ldg(kp), __ldg(vp), __ldg(ksp), __ldg(vsp));
#endif
                }
            } else {
#pragma unroll 2
                for (; t_base + 1 < hi; t_base += 16) {
                    const int slot = kv_ring_slot(t_base + sub, kv_ring_mask);
                    const size_t u2_off = static_cast<size_t>(slot) * 16u + sl;
                    step_tok_q8(__ldg(k_u1 + u2_off), __ldg(v_u1 + u2_off), __ldg(k_sc_head + slot), __ldg(v_sc_head + slot));
                }
            }
            if (t_base < hi) {
                const int t = t_base + sub;
                const bool valid = (t < hi);
                uint32_t ku = 0u, vu = 0u;
                uint16_t k_sc_u = 0u, v_sc_u = 0u;
                if (valid) {
                    const int slot = kv_ring_slot(t, kv_ring_mask);
                    const size_t u2_off = static_cast<size_t>(slot) * 16u + sl;
                    ku = __ldg(k_u1 + u2_off);
                    vu = __ldg(v_u1 + u2_off);
                    k_sc_u = __ldg(k_sc_head + slot);
                    v_sc_u = __ldg(v_sc_head + slot);
                }
                const float k_sc = ult::f16_to_f32(k_sc_u);
                const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
                const int32_t dp0 = kv_q8_dp4a_s32(static_cast<int32_t>(q0_i8), static_cast<int32_t>(ku), 0);
                const int32_t dp1 = kv_q8_dp4a_s32(static_cast<int32_t>(q1_i8), static_cast<int32_t>(ku), 0);
                const float d0 = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp0)) * (q0_sc * k_sc));
                const float d1 = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp1)) * (q1_sc * k_sc));
                if (valid) {
                    if (d0 > m0) {
                        const float a = kv_q8_fast_ex2(m0 - d0);
                        l0 = fmaf(l0, a, 1.0f); m0 = d0;
                        o0x = fmaf(o0x, a, vf.x); o0y = fmaf(o0y, a, vf.y);
                        o0z = fmaf(o0z, a, vf.z); o0w = fmaf(o0w, a, vf.w);
                    } else {
                        const float p = kv_q8_fast_ex2(d0 - m0);
                        l0 += p;
                        o0x = fmaf(p, vf.x, o0x); o0y = fmaf(p, vf.y, o0y);
                        o0z = fmaf(p, vf.z, o0z); o0w = fmaf(p, vf.w, o0w);
                    }
                    if (d1 > m1) {
                        const float a = kv_q8_fast_ex2(m1 - d1);
                        l1 = fmaf(l1, a, 1.0f); m1 = d1;
                        o1x = fmaf(o1x, a, vf.x); o1y = fmaf(o1y, a, vf.y);
                        o1z = fmaf(o1z, a, vf.z); o1w = fmaf(o1w, a, vf.w);
                    } else {
                        const float p = kv_q8_fast_ex2(d1 - m1);
                        l1 += p;
                        o1x = fmaf(p, vf.x, o1x); o1y = fmaf(p, vf.y, o1y);
                        o1z = fmaf(p, vf.z, o1z); o1w = fmaf(p, vf.w, o1w);
                    }
                }
            }
        }

        /* Single-pass 2-pair simultaneous epilogue: 1 barrier total (down from 3)! */
        if (sl == 0) {
            s_m[0][sw_id] = m0; s_l[0][sw_id] = l0;
            s_m[1][sw_id] = m1; s_l[1][sw_id] = l1;
        }
        reinterpret_cast<float4*>(s_acc[0][sw_id])[sl] = make_float4(o0x, o0y, o0z, o0w);
        reinterpret_cast<float4*>(s_acc[1][sw_id])[sl] = make_float4(o1x, o1y, o1z, o1w);
        __syncthreads();
        if (wid < 4) {
            const int ep_slot = wid >> 1; /* 0..1 */
            const int ep_w    = wid & 1;  /* 0..1 */
            float gm = -FLT_MAX;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                if (s_l[ep_slot][w] > 0.0f) gm = fmaxf(gm, s_m[ep_slot][w]);
            }
            float gl = 0.0f, sc[16];
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                sc[w] = (s_l[ep_slot][w] > 0.0f)
                    ? (Q8Kv ? kv_q8_fast_ex2(s_m[ep_slot][w] - gm) : __expf(s_m[ep_slot][w] - gm))
                    : 0.0f;
                gl += s_l[ep_slot][w] * sc[w];
            }
            const int qh = qh0 + ep_slot;
            const int d  = (ep_w << 5) + lid;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) v = fmaf(s_acc[ep_slot][w][d], sc[w], v);
            if (single_split) {
                const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                float gate = 1.0f;
                if (attn_gate_bf16 != nullptr) {
                    const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + qh));
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
                }
                ult::quant::warp_quantize_q8_1(v * (inv_l * gate), lid, out_q8 + qh * kOutWarps + ep_w);
            } else {
                const int meta_idx = qh * kMaxAttnSplits + sid;
                if (ep_w == 0 && lid == 0) {
                    part_m[meta_idx] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                    part_l[meta_idx] = gl;
                }
                part_acc[static_cast<size_t>(meta_idx) * 64u + d] = v;
            }
        }
    }
}

/* =========================================================================
 * Wave 37A: B=1 Single-Launch Attention Mega-Fusion
 *   Fuses QK-RMSNorm + NEOX RoPE + KV Cache Write + Split-KV Stage 1 +
 *   Atomic-Last-CTA Stage 2 -> Q8_1 into ONE kernel launch (-12 LFM2 / -22 LFM3
 *   CUDA Graph nodes per B=1 decode step).
 *   - Union-aliased SMEM: s_cur_kv & s_s2 alias over s_acc (0 extra B + 4 B s_is_last).
 *   - Race-free SWA ring: kv_cap > swa_window guarantees slot(pos) != slot(t) for
 *     all t in [lo, min(hi, pos)); t==pos is folded directly from u_smem.s_cur_kv.
 *   - Coherence: atom.global.acq_rel.gpu.add.u32 + __ldcg() in Stage 2.
 * ========================================================================= */
template <int HD, int G, bool Q8Kv>
__global__ __launch_bounds__(256, 4)
void gqa_splitk_fused_fast_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const float*    __restrict__ q_norm_w,
    const float*    __restrict__ k_norm_w,
    const float2*   __restrict__ rope_lut,
    void*                        k_cache_v,
    void*                        v_cache_v,
    uint16_t*                    k_scale_f16,
    uint16_t*                    v_scale_f16,
    const uint16_t* __restrict__ attn_gate_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    float*                       part_acc,
    float*                       part_m,
    float*                       part_l,
    uint32_t*                    d_attn_done,
    const int32_t*  __restrict__ d_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          swa_window,
    float                        eps,
    float                        scale,
    int                          kv_cap,
    int                          kv_ring_mask
) {
    static_assert((HD == 64 && G == 2) || (HD == 128 && G == 4), "Unsupported B=1 fused GQA template");
    constexpr int kParts    = (HD == 64) ? 16 : 8;
    constexpr int kOutWarps = HD >> 5;

    __shared__ FastSmemQ<HD, G, Q8Kv> smem_q;
    __shared__ union {
        alignas(16) float s_acc[2][kParts][HD]; /* 8,192 B */
        struct {
            alignas(16) uint16_t k_f16[HD];
            alignas(16) uint16_t v_f16[HD];
            alignas(16) int8_t   k_q8[HD];
            alignas(16) int8_t   v_q8[HD];
            alignas(16) uint16_t q_tmp[G][HD];
            uint16_t k_sc;
            uint16_t v_sc;
        } s_cur_kv; /* <= 2,052 B << 8,192 B */
        struct {
            float s_sc[2][kMaxAttnSplits];    /* 224 B */
            float s_l_buf[2][kMaxAttnSplits]; /* 224 B */
            float s_mult[2];                  /* 8 B */
        } s_s2; /* 456 B << 8,192 B */
    } u_smem;
    __shared__ float s_m[2][kParts];
    __shared__ float s_l[2][kParts];
    __shared__ int   s_is_last;
    __shared__ int   s_meta[4]; /* [0]=pos, [1]=lo, [2]=hi, [3]=active */
    __shared__ BlockQ8_1* s_out_base; /* CTA-uniform out_q8 + qh0 * kOutWarps (avoids nvcc CSE STL.64) */

    const int kvh = static_cast<int>(blockIdx.x);
    const int sid = static_cast<int>(blockIdx.y);
    if (kvh >= n_kv || sid >= kMaxAttnSplits || n_kv <= 0 || n_q < n_kv) return;

    const int qh0 = kvh * G;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5; /* 0..7 */
    const int lid = tid & 31;

    const int pos = *d_pos;
    if (pos < 0 || pos >= max_ctx) {
        if (sid == 0 && wid < G * kOutWarps) {
            const int g = wid / kOutWarps;
            const int w = wid - g * kOutWarps;
            ult::quant::warp_quantize_q8_1(0.0f, lid, out_q8 + (qh0 + g) * kOutWarps + w);
        }
        return;
    }

    const int seq_len = pos + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits(span, n_kv);
    if (sid >= active) return;

    const int chunk = (span + active - 1) / active;
    const int lo    = t_start + sid * chunk;
    const int hi    = min(lo + chunk, seq_len);
    const bool skip_compute = (lo >= hi);
    if (tid == 0) {
        s_meta[0] = pos;
        s_meta[1] = lo;
        s_meta[2] = hi;
        s_meta[3] = active;
        s_out_base = out_q8 + qh0 * kOutWarps;
    }
    __syncthreads();

    if (skip_compute) {
        if (tid == 0) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                part_m[(qh0 + g) * kMaxAttnSplits + sid] = -FLT_MAX;
                part_l[(qh0 + g) * kMaxAttnSplits + sid] = 0.0f;
            }
        }
    } else {
        const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;
        const size_t kv_tok_base  = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv);

        /* ---- Scoped Fused QK-RMSNorm + NEOX RoPE + KV Write Prologue ---- */
        {
            const float2* cs_row = rope_lut + static_cast<size_t>(pos) * static_cast<size_t>(HD >> 1);
            auto pack_bf16x2 = [](float lo_f, float hi_f) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                return ult::ptx::cvt_rn_bf16x2_f32(lo_f, hi_f);
#else
                return static_cast<uint32_t>(ult::f32_to_bf16(lo_f)) |
                       (static_cast<uint32_t>(ult::f32_to_bf16(hi_f)) << 16);
#endif
            };
            auto pack_f16x2 = [](float lo_f, float hi_f) -> uint32_t {
                const __half2 h2 = __floats2half2_rn(lo_f, hi_f);
                return *reinterpret_cast<const uint32_t*>(&h2);
            };
            auto pack_i8x2 = [](int8_t a, int8_t b) -> uint16_t {
                return static_cast<uint16_t>(static_cast<uint8_t>(a)) |
                       (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8);
            };
            if constexpr (HD == 128 && G == 4) {
                const int i0 = lid * 2;
                if (wid < 4) {
                    const uint16_t* qh = q_bf16 + static_cast<size_t>(qh0 + wid) * 128u;
                    const uint32_t q_lo = __ldg(reinterpret_cast<const uint32_t*>(qh + i0));
                    const uint32_t q_hi = __ldg(reinterpret_cast<const uint32_t*>(qh + 64 + i0));
                    const float q0 = ult::bf16_to_f32(static_cast<uint16_t>(q_lo & 0xFFFFu));
                    const float q1 = ult::bf16_to_f32(static_cast<uint16_t>(q_lo >> 16));
                    const float q2 = ult::bf16_to_f32(static_cast<uint16_t>(q_hi & 0xFFFFu));
                    const float q3 = ult::bf16_to_f32(static_cast<uint16_t>(q_hi >> 16));
                    float sq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
                    sq = ult::warp_reduce_sum(sq);
                    const float inv = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
                    const float2 w_lo = __ldg(reinterpret_cast<const float2*>(q_norm_w + i0));
                    const float2 w_hi = __ldg(reinterpret_cast<const float2*>(q_norm_w + 64 + i0));
                    const float4 cs   = __ldg(reinterpret_cast<const float4*>(cs_row) + lid);
                    const float x0 = q0 * inv * w_lo.x;
                    const float x2 = q2 * inv * w_hi.x;
                    const float x1 = q1 * inv * w_lo.y;
                    const float x3 = q3 * inv * w_hi.y;
                    const float r0 = fmaf(x0, cs.x, -x2 * cs.y);
                    const float r2 = fmaf(x0, cs.y,  x2 * cs.x);
                    const float r1 = fmaf(x1, cs.z, -x3 * cs.w);
                    const float r3 = fmaf(x1, cs.w,  x3 * cs.z);
                    if constexpr (!Q8Kv) {
                        const uint32_t b01 = pack_bf16x2(r0, r1);
                        const uint32_t b23 = pack_bf16x2(r2, r3);
                        smem_q.s_q[wid][i0]      = ult::bf16_to_f32(static_cast<uint16_t>(b01 & 0xFFFFu)) * scale;
                        smem_q.s_q[wid][i0 + 1]  = ult::bf16_to_f32(static_cast<uint16_t>(b01 >> 16)) * scale;
                        smem_q.s_q[wid][64 + i0] = ult::bf16_to_f32(static_cast<uint16_t>(b23 & 0xFFFFu)) * scale;
                        smem_q.s_q[wid][65 + i0] = ult::bf16_to_f32(static_cast<uint16_t>(b23 >> 16)) * scale;
                    } else {
                        *reinterpret_cast<uint32_t*>(&u_smem.s_cur_kv.q_tmp[wid][i0])      = pack_bf16x2(r0, r1);
                        *reinterpret_cast<uint32_t*>(&u_smem.s_cur_kv.q_tmp[wid][64 + i0]) = pack_bf16x2(r2, r3);
                        __syncwarp();
                        kv_q8_quantize_q_head_subwarp<128, false>(
                            u_smem.s_cur_kv.q_tmp[wid], scale, lid,
                            smem_q.s_q_i8[wid], &smem_q.s_q_sc[wid]);
                    }
                } else if (wid == 4) {
                    const uint16_t* kh = k_bf16 + static_cast<size_t>(kvh) * 128u;
                    const uint16_t* vh = v_bf16 + static_cast<size_t>(kvh) * 128u;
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
                    const float4 cs   = __ldg(reinterpret_cast<const float4*>(cs_row) + lid);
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
                    const int slot_pos = kv_ring_slot(pos, kv_ring_mask);
                    const size_t kv_tok_idx = kv_tok_base + static_cast<size_t>(slot_pos);
                    if constexpr (!Q8Kv) {
                        const uint32_t kp0 = pack_f16x2(rk0, rk1);
                        const uint32_t kp1 = pack_f16x2(rk2, rk3);
                        const uint32_t vp0 = pack_f16x2(rv0, rv1);
                        const uint32_t vp1 = pack_f16x2(rv2, rv3);
                        *reinterpret_cast<uint32_t*>(u_smem.s_cur_kv.k_f16 + i0)      = kp0;
                        *reinterpret_cast<uint32_t*>(u_smem.s_cur_kv.k_f16 + 64 + i0) = kp1;
                        *reinterpret_cast<uint32_t*>(u_smem.s_cur_kv.v_f16 + i0)      = vp0;
                        *reinterpret_cast<uint32_t*>(u_smem.s_cur_kv.v_f16 + 64 + i0) = vp1;
                        if (sid == 0) {
                            uint16_t* kd = static_cast<uint16_t*>(k_cache_v) + kv_tok_idx * 128u;
                            uint16_t* vd = static_cast<uint16_t*>(v_cache_v) + kv_tok_idx * 128u;
                            *reinterpret_cast<uint32_t*>(kd + i0)      = kp0;
                            *reinterpret_cast<uint32_t*>(kd + 64 + i0) = kp1;
                            *reinterpret_cast<uint32_t*>(vd + i0)      = vp0;
                            *reinterpret_cast<uint32_t*>(vd + 64 + i0) = vp1;
                        }
                    } else {
                        const float k_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1))),
                                                  fmaxf(fabsf(ult::finite_or_zero(rk2)), fabsf(ult::finite_or_zero(rk3))));
                        const float v_loc = fmaxf(fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1))),
                                                  fmaxf(fabsf(ult::finite_or_zero(rv2)), fabsf(ult::finite_or_zero(rv3))));
                        float inv_k = 0.0f, inv_v = 0.0f;
                        const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                        const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                        const uint16_t kp0 = pack_i8x2(kv_q8_pack_i8(rk0, inv_k), kv_q8_pack_i8(rk1, inv_k));
                        const uint16_t kp1 = pack_i8x2(kv_q8_pack_i8(rk2, inv_k), kv_q8_pack_i8(rk3, inv_k));
                        const uint16_t vp0 = pack_i8x2(kv_q8_pack_i8(rv0, inv_v), kv_q8_pack_i8(rv1, inv_v));
                        const uint16_t vp1 = pack_i8x2(kv_q8_pack_i8(rv2, inv_v), kv_q8_pack_i8(rv3, inv_v));
                        *reinterpret_cast<uint16_t*>(u_smem.s_cur_kv.k_q8 + i0)      = kp0;
                        *reinterpret_cast<uint16_t*>(u_smem.s_cur_kv.k_q8 + 64 + i0) = kp1;
                        *reinterpret_cast<uint16_t*>(u_smem.s_cur_kv.v_q8 + i0)      = vp0;
                        *reinterpret_cast<uint16_t*>(u_smem.s_cur_kv.v_q8 + 64 + i0) = vp1;
                        if (lid == 0) {
                            u_smem.s_cur_kv.k_sc = ks_u;
                            u_smem.s_cur_kv.v_sc = vs_u;
                        }
                        if (sid == 0) {
                            int8_t* kdq = static_cast<int8_t*>(k_cache_v) + kv_tok_idx * 128u;
                            int8_t* vdq = static_cast<int8_t*>(v_cache_v) + kv_tok_idx * 128u;
                            *reinterpret_cast<uint16_t*>(kdq + i0)      = kp0;
                            *reinterpret_cast<uint16_t*>(kdq + 64 + i0) = kp1;
                            *reinterpret_cast<uint16_t*>(vdq + i0)      = vp0;
                            *reinterpret_cast<uint16_t*>(vdq + 64 + i0) = vp1;
                            if (lid == 0) {
                                k_scale_f16[kv_tok_idx] = ks_u;
                                v_scale_f16[kv_tok_idx] = vs_u;
                            }
                        }
                    }
                }
            } else {
                /* HD == 64, G == 2 */
                if (wid < 2) {
                    const uint16_t* qh = q_bf16 + static_cast<size_t>(qh0 + wid) * 64u;
                    const float q0 = ult::bf16_to_f32(__ldg(qh + lid));
                    const float q1 = ult::bf16_to_f32(__ldg(qh + lid + 32));
                    float sq = fmaf(q0, q0, q1 * q1);
                    sq = ult::warp_reduce_sum(sq);
                    const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, eps));
                    const float x0 = q0 * inv * __ldg(q_norm_w + lid);
                    const float x1 = q1 * inv * __ldg(q_norm_w + lid + 32);
                    const float2 cs = __ldg(cs_row + lid);
                    const uint32_t b01 = pack_bf16x2(fmaf(x0, cs.x, -x1 * cs.y), fmaf(x0, cs.y, x1 * cs.x));
                    const uint16_t b0 = static_cast<uint16_t>(b01 & 0xFFFFu);
                    const uint16_t b1 = static_cast<uint16_t>(b01 >> 16);
                    if constexpr (!Q8Kv) {
                        smem_q.s_q[wid][lid]      = ult::bf16_to_f32(b0) * scale;
                        smem_q.s_q[wid][lid + 32] = ult::bf16_to_f32(b1) * scale;
                    } else {
                        u_smem.s_cur_kv.q_tmp[wid][lid]      = b0;
                        u_smem.s_cur_kv.q_tmp[wid][lid + 32] = b1;
                        __syncwarp();
                        const int sub = lid >> 4;
                        const int sl  = lid & 15;
                        /* Only wid==0 quantizes after sync below so both heads read q_tmp[0/1]. */
                        (void)sub; (void)sl;
                    }
                } else if (wid == 2) {
                    const uint16_t* kh = k_bf16 + static_cast<size_t>(kvh) * 64u;
                    const uint16_t* vh = v_bf16 + static_cast<size_t>(kvh) * 64u;
                    const float k0 = ult::bf16_to_f32(__ldg(kh + lid));
                    const float k1 = ult::bf16_to_f32(__ldg(kh + lid + 32));
                    float sq = fmaf(k0, k0, k1 * k1);
                    sq = ult::warp_reduce_sum(sq);
                    const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, eps));
                    const float x0 = k0 * inv * __ldg(k_norm_w + lid);
                    const float x1 = k1 * inv * __ldg(k_norm_w + lid + 32);
                    const float2 cs = __ldg(cs_row + lid);
                    const float rk0 = fmaf(x0, cs.x, -x1 * cs.y);
                    const float rk1 = fmaf(x0, cs.y,  x1 * cs.x);
                    const float rv0 = ult::bf16_to_f32(__ldg(vh + lid));
                    const float rv1 = ult::bf16_to_f32(__ldg(vh + lid + 32));
                    const int slot_pos = kv_ring_slot(pos, kv_ring_mask);
                    const size_t kv_tok_idx = kv_tok_base + static_cast<size_t>(slot_pos);
                    if constexpr (!Q8Kv) {
                        const uint16_t hk0 = ult::f32_to_f16(rk0);
                        const uint16_t hk1 = ult::f32_to_f16(rk1);
                        const uint16_t hv0 = ult::f32_to_f16(rv0);
                        const uint16_t hv1 = ult::f32_to_f16(rv1);
                        u_smem.s_cur_kv.k_f16[lid]      = hk0;
                        u_smem.s_cur_kv.k_f16[lid + 32] = hk1;
                        u_smem.s_cur_kv.v_f16[lid]      = hv0;
                        u_smem.s_cur_kv.v_f16[lid + 32] = hv1;
                        if (sid == 0) {
                            uint16_t* kd = static_cast<uint16_t*>(k_cache_v) + kv_tok_idx * 64u;
                            uint16_t* vd = static_cast<uint16_t*>(v_cache_v) + kv_tok_idx * 64u;
                            kd[lid]      = hk0;
                            kd[lid + 32] = hk1;
                            vd[lid]      = hv0;
                            vd[lid + 32] = hv1;
                        }
                    } else {
                        const float k_loc = fmaxf(fabsf(ult::finite_or_zero(rk0)), fabsf(ult::finite_or_zero(rk1)));
                        const float v_loc = fmaxf(fabsf(ult::finite_or_zero(rv0)), fabsf(ult::finite_or_zero(rv1)));
                        float inv_k = 0.0f, inv_v = 0.0f;
                        const uint16_t ks_u = kv_q8_quant_scale(kv_q8_warp_max_abs(k_loc), inv_k);
                        const uint16_t vs_u = kv_q8_quant_scale(kv_q8_warp_max_abs(v_loc), inv_v);
                        const int8_t qk0 = kv_q8_pack_i8(rk0, inv_k);
                        const int8_t qk1 = kv_q8_pack_i8(rk1, inv_k);
                        const int8_t qv0 = kv_q8_pack_i8(rv0, inv_v);
                        const int8_t qv1 = kv_q8_pack_i8(rv1, inv_v);
                        u_smem.s_cur_kv.k_q8[lid]      = qk0;
                        u_smem.s_cur_kv.k_q8[lid + 32] = qk1;
                        u_smem.s_cur_kv.v_q8[lid]      = qv0;
                        u_smem.s_cur_kv.v_q8[lid + 32] = qv1;
                        if (lid == 0) {
                            u_smem.s_cur_kv.k_sc = ks_u;
                            u_smem.s_cur_kv.v_sc = vs_u;
                        }
                        if (sid == 0) {
                            int8_t* kdq = static_cast<int8_t*>(k_cache_v) + kv_tok_idx * 64u;
                            int8_t* vdq = static_cast<int8_t*>(v_cache_v) + kv_tok_idx * 64u;
                            kdq[lid]      = qk0;
                            kdq[lid + 32] = qk1;
                            vdq[lid]      = qv0;
                            vdq[lid + 32] = qv1;
                            if (lid == 0) {
                                k_scale_f16[kv_tok_idx] = ks_u;
                                v_scale_f16[kv_tok_idx] = vs_u;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if constexpr (HD == 64 && Q8Kv) {
            if (wid == 0) {
                const int sub = lid >> 4;
                const int sl  = lid & 15;
                kv_q8_quantize_q_head_subwarp<64, false>(
                    u_smem.s_cur_kv.q_tmp[sub], scale, sl,
                    smem_q.s_q_i8[sub], &smem_q.s_q_sc[sub]);
            }
            __syncthreads();
        }

        const size_t kv_head_base = kv_tok_base * static_cast<size_t>(HD);
        if constexpr (HD == 128 && G == 4) {
            float m_g[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
            float l_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o0[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
            float o2[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
            float o3[4]  = {0.0f, 0.0f, 0.0f, 0.0f};

            if constexpr (!Q8Kv) {
                const int hi_old = min(s_meta[2], s_meta[0]);
                const bool has_cur = (s_meta[1] <= s_meta[0] && s_meta[0] < s_meta[2]);
                const uint2* k_u2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(k_cache_v) + kv_head_base);
                const uint2* v_u2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(v_cache_v) + kv_head_base);
                auto step_tok_f16 = [&](uint2 ku, uint2 vu) {
                    const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                    const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                    const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                    const float kx1 = __low2float(kh1), ky1 = __high2float(kh1);
                    const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                    const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                    const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                    const float vx1 = __low2float(vh1), vy1 = __high2float(vh1);
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float4 qv = *reinterpret_cast<const float4*>(&smem_q.s_q[g][lid * 4]);
                        float dot = fmaf(qv.w, ky1, fmaf(qv.z, kx1, fmaf(qv.y, ky0, qv.x * kx0)));
                        dot = ult::finite_or_zero(ult::warp_reduce_sum(dot));
                        if (dot > m_g[g]) {
                            const float a = __expf(m_g[g] - dot);
                            l_g[g] = fmaf(l_g[g], a, 1.0f);
                            m_g[g] = dot;
                            o0[g] = fmaf(o0[g], a, vx0);
                            o1[g] = fmaf(o1[g], a, vy0);
                            o2[g] = fmaf(o2[g], a, vx1);
                            o3[g] = fmaf(o3[g], a, vy1);
                        } else {
                            const float p = __expf(dot - m_g[g]);
                            l_g[g] += p;
                            o0[g] = fmaf(p, vx0, o0[g]);
                            o1[g] = fmaf(p, vy0, o1[g]);
                            o2[g] = fmaf(p, vx1, o2[g]);
                            o3[g] = fmaf(p, vy1, o3[g]);
                        }
                    }
                };
                if (kv_ring_mask == 0) {
                    int t_cur = lo + wid;
                    const uint2* kp = k_u2 + static_cast<size_t>(t_cur) * 32u + lid;
                    const uint2* vp = v_u2 + static_cast<size_t>(t_cur) * 32u + lid;
#pragma unroll 2
                    for (; t_cur < hi_old; t_cur += 8, kp += 256, vp += 256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_tok_f16(ult::ptx::ldg_u2_cs(kp), ult::ptx::ldg_u2_cs(vp));
#else
                        step_tok_f16(__ldg(kp), __ldg(vp));
#endif
                    }
                } else {
                    for (int t = lo + wid; t < hi_old; t += 8) {
                        const int slot = kv_ring_slot(t, kv_ring_mask);
                        const size_t u2_off = static_cast<size_t>(slot) * 32u + lid;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_tok_f16(ult::ptx::ldg_u2_cs(k_u2 + u2_off), ult::ptx::ldg_u2_cs(v_u2 + u2_off));
#else
                        step_tok_f16(__ldg(k_u2 + u2_off), __ldg(v_u2 + u2_off));
#endif
                    }
                }
                if (has_cur && ((pos - lo) & 7) == wid) {
                    const uint2 ku = reinterpret_cast<const uint2*>(u_smem.s_cur_kv.k_f16)[lid];
                    const uint2 vu = reinterpret_cast<const uint2*>(u_smem.s_cur_kv.v_f16)[lid];
                    step_tok_f16(ku, vu);
                }
            } else {
                auto step_tok_q8 = [&](uint32_t ku, uint32_t vu, uint16_t k_sc_u, uint16_t v_sc_u) {
                    const float k_sc = ult::f16_to_f32(k_sc_u);
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint32_t qi = smem_q.s_q_i8[g][lid];
                        const int32_t dp = kv_q8_dp4a_s32(static_cast<int32_t>(qi), static_cast<int32_t>(ku), 0);
                        const int32_t ds = kv_q8_warp_reduce_sum_s32(dp);
                        const float dot  = ult::finite_or_zero(kv_q8_i32_dot_to_f32(ds) * (smem_q.s_q_sc[g] * k_sc));
                        if (dot > m_g[g]) {
                            const float a = kv_q8_fast_ex2(m_g[g] - dot);
                            l_g[g] = fmaf(l_g[g], a, 1.0f);
                            m_g[g] = dot;
                            o0[g] = fmaf(o0[g], a, vf.x);
                            o1[g] = fmaf(o1[g], a, vf.y);
                            o2[g] = fmaf(o2[g], a, vf.z);
                            o3[g] = fmaf(o3[g], a, vf.w);
                        } else {
                            const float p = kv_q8_fast_ex2(dot - m_g[g]);
                            l_g[g] += p;
                            o0[g] = fmaf(p, vf.x, o0[g]);
                            o1[g] = fmaf(p, vf.y, o1[g]);
                            o2[g] = fmaf(p, vf.z, o2[g]);
                            o3[g] = fmaf(p, vf.w, o3[g]);
                        }
                    }
                };
                if (kv_ring_mask == 0) {
                    const int t_lim  = min(s_meta[2], s_meta[0]);
                    const int w_id   = static_cast<int>(threadIdx.x) >> 5;
                    const int l_id   = static_cast<int>(threadIdx.x) & 31;
                    int t_cur        = s_meta[1] + w_id;
                    const size_t cap = static_cast<size_t>((kv_cap > 0) ? kv_cap : max_ctx);
                    const size_t tok_i = static_cast<size_t>(blockIdx.x) * cap + static_cast<size_t>(t_cur);
                    const uint32_t* kp  = reinterpret_cast<const uint32_t*>(k_cache_v) + (tok_i << 5) + static_cast<size_t>(l_id);
                    const uint32_t* vp  = reinterpret_cast<const uint32_t*>(v_cache_v) + (tok_i << 5) + static_cast<size_t>(l_id);
                    const uint16_t* ksp = k_scale_f16 + tok_i;
                    const uint16_t* vsp = v_scale_f16 + tok_i;
#pragma unroll 2
                    for (; t_cur < t_lim; t_cur += 8, kp += 256, vp += 256, ksp += 8, vsp += 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_tok_q8(ult::ptx::ldg_u32_cs(kp),
                                    ult::ptx::ldg_u32_cs(vp),
                                    __ldg(ksp),
                                    __ldg(vsp));
#else
                        step_tok_q8(__ldg(kp),
                                    __ldg(vp),
                                    __ldg(ksp),
                                    __ldg(vsp));
#endif
                    }
                } else {
                    for (int t = s_meta[1] + (static_cast<int>(threadIdx.x) >> 5); t < min(s_meta[2], s_meta[0]); t += 8) {
                        const int slot = kv_ring_slot(t, kv_ring_mask);
                        const size_t tok_i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>((kv_cap > 0) ? kv_cap : max_ctx) + static_cast<size_t>(slot);
                        const size_t u1_i  = tok_i * 32u + (static_cast<int>(threadIdx.x) & 31);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_tok_q8(ult::ptx::ldg_u32_cs(reinterpret_cast<const uint32_t*>(k_cache_v) + u1_i),
                                    ult::ptx::ldg_u32_cs(reinterpret_cast<const uint32_t*>(v_cache_v) + u1_i),
                                    __ldg(k_scale_f16 + tok_i),
                                    __ldg(v_scale_f16 + tok_i));
#else
                        step_tok_q8(__ldg(reinterpret_cast<const uint32_t*>(k_cache_v) + u1_i),
                                    __ldg(reinterpret_cast<const uint32_t*>(v_cache_v) + u1_i),
                                    __ldg(k_scale_f16 + tok_i),
                                    __ldg(v_scale_f16 + tok_i));
#endif
                    }
                }
                if (s_meta[1] <= s_meta[0] && s_meta[0] < s_meta[2] && ((s_meta[0] - s_meta[1]) & 7) == (static_cast<int>(threadIdx.x) >> 5)) {
                    const uint32_t ku = reinterpret_cast<const uint32_t*>(u_smem.s_cur_kv.k_q8)[static_cast<int>(threadIdx.x) & 31];
                    const uint32_t vu = reinterpret_cast<const uint32_t*>(u_smem.s_cur_kv.v_q8)[static_cast<int>(threadIdx.x) & 31];
                    step_tok_q8(ku, vu, u_smem.s_cur_kv.k_sc, u_smem.s_cur_kv.v_sc);
                }
            }
            /* Ensure every warp finished reading u_smem.s_cur_kv before writing u_smem.s_acc! */
            __syncthreads();

#pragma unroll
            for (int g = 0; g < 4; g += 2) {
                reinterpret_cast<float4*>(u_smem.s_acc[0][wid])[lid] = make_float4(o0[g], o1[g], o2[g], o3[g]);
                reinterpret_cast<float4*>(u_smem.s_acc[1][wid])[lid] = make_float4(o0[g + 1], o1[g + 1], o2[g + 1], o3[g + 1]);
                if (lid == 0) {
                    s_m[0][wid] = m_g[g];
                    s_l[0][wid] = l_g[g];
                    s_m[1][wid] = m_g[g + 1];
                    s_l[1][wid] = l_g[g + 1];
                }
                __syncthreads();
                const int ep_slot = wid >> 2;
                const int ep_w    = wid & 3;
                float gm = -FLT_MAX;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_l[ep_slot][w] > 0.0f) gm = fmaxf(gm, s_m[ep_slot][w]);
                }
                float gl = 0.0f, sc[8];
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sc[w] = (s_l[ep_slot][w] > 0.0f)
                        ? (Q8Kv ? kv_q8_fast_ex2(s_m[ep_slot][w] - gm) : __expf(s_m[ep_slot][w] - gm))
                        : 0.0f;
                    gl += s_l[ep_slot][w] * sc[w];
                }
                const int qh = qh0 + g + ep_slot;
                const int d  = (ep_w << 5) + lid;
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) v = fmaf(u_smem.s_acc[ep_slot][w][d], sc[w], v);
                if (s_meta[3] == 1) {
                    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                    float gate = 1.0f;
                    if (attn_gate_bf16 != nullptr) {
                        const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + qh));
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
                    }
                    ult::quant::warp_quantize_q8_1(v * (inv_l * gate), lid, s_out_base + (g + ep_slot) * kOutWarps + ep_w);
                } else {
                    const int meta_idx = qh * kMaxAttnSplits + sid;
                    if (ep_w == 0 && lid == 0) {
                        part_m[meta_idx] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                        part_l[meta_idx] = gl;
                    }
                    part_acc[static_cast<size_t>(meta_idx) * 128u + d] = v;
                }
                if (g == 0) __syncthreads();
            }
        } else {
            /* HD == 64 && G == 2 */
            const int hi_old = min(s_meta[2], s_meta[0]);
            const bool has_cur = (s_meta[1] <= s_meta[0] && s_meta[0] < s_meta[2]);
            const int sub   = lid >> 4;
            const int sl    = lid & 15;
            const int sw_id = wid * 2 + sub;

            float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
            float o0x = 0.0f, o0y = 0.0f, o0z = 0.0f, o0w = 0.0f;
            float o1x = 0.0f, o1y = 0.0f, o1z = 0.0f, o1w = 0.0f;

            if constexpr (!Q8Kv) {
                const uint2* k_u2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(k_cache_v) + kv_head_base);
                const uint2* v_u2 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(v_cache_v) + kv_head_base);
                const float4 q0v = *reinterpret_cast<const float4*>(&smem_q.s_q[0][sl * 4]);
                const float4 q1v = *reinterpret_cast<const float4*>(&smem_q.s_q[1][sl * 4]);
                int t_base = lo + wid * 2;
                if (kv_ring_mask == 0) {
                    const int t0_p = t_base + sub;
                    const uint2* kp = k_u2 + static_cast<size_t>(t0_p) * 16u + sl;
                    const uint2* vp = v_u2 + static_cast<size_t>(t0_p) * 16u + sl;
#pragma unroll 2
                    for (; t_base + 1 < hi_old; t_base += 16, kp += 256, vp += 256) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        const uint2 ku = ult::ptx::ldg_u2_cs(kp);
                        const uint2 vu = ult::ptx::ldg_u2_cs(vp);
#else
                        const uint2 ku = __ldg(kp);
                        const uint2 vu = __ldg(vp);
#endif
                        const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                        const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                        const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                        const float kx1 = __low2float(kh1), ky1 = __high2float(kh1);
                        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                        const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                        const float vx1 = __low2float(vh1), vy1 = __high2float(vh1);
                        float d0 = fmaf(q0v.w, ky1, fmaf(q0v.z, kx1, fmaf(q0v.y, ky0, q0v.x * kx0)));
                        float d1 = fmaf(q1v.w, ky1, fmaf(q1v.z, kx1, fmaf(q1v.y, ky0, q1v.x * kx0)));
                        d0 = ult::finite_or_zero(subwarp16_reduce_sum(d0));
                        d1 = ult::finite_or_zero(subwarp16_reduce_sum(d1));
                        if (d0 > m0) {
                            const float a = __expf(m0 - d0);
                            l0 = fmaf(l0, a, 1.0f); m0 = d0;
                            o0x = fmaf(o0x, a, vx0); o0y = fmaf(o0y, a, vy0);
                            o0z = fmaf(o0z, a, vx1); o0w = fmaf(o0w, a, vy1);
                        } else {
                            const float p = __expf(d0 - m0);
                            l0 += p;
                            o0x = fmaf(p, vx0, o0x); o0y = fmaf(p, vy0, o0y);
                            o0z = fmaf(p, vx1, o0z); o0w = fmaf(p, vy1, o0w);
                        }
                        if (d1 > m1) {
                            const float a = __expf(m1 - d1);
                            l1 = fmaf(l1, a, 1.0f); m1 = d1;
                            o1x = fmaf(o1x, a, vx0); o1y = fmaf(o1y, a, vy0);
                            o1z = fmaf(o1z, a, vx1); o1w = fmaf(o1w, a, vy1);
                        } else {
                            const float p = __expf(d1 - m1);
                            l1 += p;
                            o1x = fmaf(p, vx0, o1x); o1y = fmaf(p, vy0, o1y);
                            o1z = fmaf(p, vx1, o1z); o1w = fmaf(p, vy1, o1w);
                        }
                    }
                } else {
#pragma unroll 2
                    for (; t_base + 1 < hi_old; t_base += 16) {
                        const int t = t_base + sub;
                        const int slot = kv_ring_slot(t, kv_ring_mask);
                        const size_t u2_off = static_cast<size_t>(slot) * 16u + sl;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        const uint2 ku = ult::ptx::ldg_u2_cs(k_u2 + u2_off);
                        const uint2 vu = ult::ptx::ldg_u2_cs(v_u2 + u2_off);
#else
                        const uint2 ku = __ldg(k_u2 + u2_off);
                        const uint2 vu = __ldg(v_u2 + u2_off);
#endif
                        const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                        const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                        const float kx0 = __low2float(kh0), ky0 = __high2float(kh0);
                        const float kx1 = __low2float(kh1), ky1 = __high2float(kh1);
                        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                        const float vx0 = __low2float(vh0), vy0 = __high2float(vh0);
                        const float vx1 = __low2float(vh1), vy1 = __high2float(vh1);
                        float d0 = fmaf(q0v.w, ky1, fmaf(q0v.z, kx1, fmaf(q0v.y, ky0, q0v.x * kx0)));
                        float d1 = fmaf(q1v.w, ky1, fmaf(q1v.z, kx1, fmaf(q1v.y, ky0, q1v.x * kx0)));
                        d0 = ult::finite_or_zero(subwarp16_reduce_sum(d0));
                        d1 = ult::finite_or_zero(subwarp16_reduce_sum(d1));
                        if (d0 > m0) {
                            const float a = __expf(m0 - d0);
                            l0 = fmaf(l0, a, 1.0f); m0 = d0;
                            o0x = fmaf(o0x, a, vx0); o0y = fmaf(o0y, a, vy0);
                            o0z = fmaf(o0z, a, vx1); o0w = fmaf(o0w, a, vy1);
                        } else {
                            const float p = __expf(d0 - m0);
                            l0 += p;
                            o0x = fmaf(p, vx0, o0x); o0y = fmaf(p, vy0, o0y);
                            o0z = fmaf(p, vx1, o0z); o0w = fmaf(p, vy1, o0w);
                        }
                        if (d1 > m1) {
                            const float a = __expf(m1 - d1);
                            l1 = fmaf(l1, a, 1.0f); m1 = d1;
                            o1x = fmaf(o1x, a, vx0); o1y = fmaf(o1y, a, vy0);
                            o1z = fmaf(o1z, a, vx1); o1w = fmaf(o1w, a, vy1);
                        } else {
                            const float p = __expf(d1 - m1);
                            l1 += p;
                            o1x = fmaf(p, vx0, o1x); o1y = fmaf(p, vy0, o1y);
                            o1z = fmaf(p, vx1, o1z); o1w = fmaf(p, vy1, o1w);
                        }
                    }
                }
                if (t_base < hi) {
                    const int t = t_base + sub;
                    const bool valid = (t < hi);
                    float kx0 = 0.0f, ky0 = 0.0f, kx1 = 0.0f, ky1 = 0.0f;
                    float vx0 = 0.0f, vy0 = 0.0f, vx1 = 0.0f, vy1 = 0.0f;
                    if (valid) {
                        uint2 ku, vu;
                        if (t == pos) {
                            ku = reinterpret_cast<const uint2*>(u_smem.s_cur_kv.k_f16)[sl];
                            vu = reinterpret_cast<const uint2*>(u_smem.s_cur_kv.v_f16)[sl];
                        } else {
                            const int slot = kv_ring_slot(t, kv_ring_mask);
                            const size_t u2_off = static_cast<size_t>(slot) * 16u + sl;
                            ku = __ldg(k_u2 + u2_off);
                            vu = __ldg(v_u2 + u2_off);
                        }
                        const __half2 kh0 = *reinterpret_cast<const __half2*>(&ku.x);
                        const __half2 kh1 = *reinterpret_cast<const __half2*>(&ku.y);
                        kx0 = __low2float(kh0); ky0 = __high2float(kh0);
                        kx1 = __low2float(kh1); ky1 = __high2float(kh1);
                        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vu.x);
                        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vu.y);
                        vx0 = __low2float(vh0); vy0 = __high2float(vh0);
                        vx1 = __low2float(vh1); vy1 = __high2float(vh1);
                    }
                    float d0 = fmaf(q0v.w, ky1, fmaf(q0v.z, kx1, fmaf(q0v.y, ky0, q0v.x * kx0)));
                    float d1 = fmaf(q1v.w, ky1, fmaf(q1v.z, kx1, fmaf(q1v.y, ky0, q1v.x * kx0)));
                    d0 = ult::finite_or_zero(subwarp16_reduce_sum(d0));
                    d1 = ult::finite_or_zero(subwarp16_reduce_sum(d1));
                    if (valid) {
                        if (d0 > m0) {
                            const float a = __expf(m0 - d0);
                            l0 = fmaf(l0, a, 1.0f); m0 = d0;
                            o0x = fmaf(o0x, a, vx0); o0y = fmaf(o0y, a, vy0);
                            o0z = fmaf(o0z, a, vx1); o0w = fmaf(o0w, a, vy1);
                        } else {
                            const float p = __expf(d0 - m0);
                            l0 += p;
                            o0x = fmaf(p, vx0, o0x); o0y = fmaf(p, vy0, o0y);
                            o0z = fmaf(p, vx1, o0z); o0w = fmaf(p, vy1, o0w);
                        }
                        if (d1 > m1) {
                            const float a = __expf(m1 - d1);
                            l1 = fmaf(l1, a, 1.0f); m1 = d1;
                            o1x = fmaf(o1x, a, vx0); o1y = fmaf(o1y, a, vy0);
                            o1z = fmaf(o1z, a, vx1); o1w = fmaf(o1w, a, vy1);
                        } else {
                            const float p = __expf(d1 - m1);
                            l1 += p;
                            o1x = fmaf(p, vx0, o1x); o1y = fmaf(p, vy0, o1y);
                            o1z = fmaf(p, vx1, o1z); o1w = fmaf(p, vy1, o1w);
                        }
                    }
                }
            } else {
                const uint32_t* k_u1 = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(k_cache_v) + kv_head_base);
                const uint32_t* v_u1 = reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(v_cache_v) + kv_head_base);
                const uint16_t* k_sc_head = k_scale_f16 + kv_tok_base;
                const uint16_t* v_sc_head = v_scale_f16 + kv_tok_base;
                const uint32_t q0_i8 = smem_q.s_q_i8[0][sl];
                const uint32_t q1_i8 = smem_q.s_q_i8[1][sl];
                const float q0_sc = smem_q.s_q_sc[0];
                const float q1_sc = smem_q.s_q_sc[1];
                auto step_tok_q8 = [&](uint32_t ku, uint32_t vu, uint16_t k_sc_u, uint16_t v_sc_u) {
                    const float k_sc = ult::f16_to_f32(k_sc_u);
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
                    const int32_t dp0 = kv_q8_dp4a_s32(static_cast<int32_t>(q0_i8), static_cast<int32_t>(ku), 0);
                    const int32_t dp1 = kv_q8_dp4a_s32(static_cast<int32_t>(q1_i8), static_cast<int32_t>(ku), 0);
                    const float d0 = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp0)) * (q0_sc * k_sc));
                    const float d1 = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp1)) * (q1_sc * k_sc));
                    if (d0 > m0) {
                        const float a = kv_q8_fast_ex2(m0 - d0);
                        l0 = fmaf(l0, a, 1.0f); m0 = d0;
                        o0x = fmaf(o0x, a, vf.x); o0y = fmaf(o0y, a, vf.y);
                        o0z = fmaf(o0z, a, vf.z); o0w = fmaf(o0w, a, vf.w);
                    } else {
                        const float p = kv_q8_fast_ex2(d0 - m0);
                        l0 += p;
                        o0x = fmaf(p, vf.x, o0x); o0y = fmaf(p, vf.y, o0y);
                        o0z = fmaf(p, vf.z, o0z); o0w = fmaf(p, vf.w, o0w);
                    }
                    if (d1 > m1) {
                        const float a = kv_q8_fast_ex2(m1 - d1);
                        l1 = fmaf(l1, a, 1.0f); m1 = d1;
                        o1x = fmaf(o1x, a, vf.x); o1y = fmaf(o1y, a, vf.y);
                        o1z = fmaf(o1z, a, vf.z); o1w = fmaf(o1w, a, vf.w);
                    } else {
                        const float p = kv_q8_fast_ex2(d1 - m1);
                        l1 += p;
                        o1x = fmaf(p, vf.x, o1x); o1y = fmaf(p, vf.y, o1y);
                        o1z = fmaf(p, vf.z, o1z); o1w = fmaf(p, vf.w, o1w);
                    }
                };
                int t_base = lo + wid * 2;
                if (kv_ring_mask == 0) {
                    const int t0 = t_base + sub;
                    const uint32_t* kp  = k_u1 + static_cast<size_t>(t0) * 16u + sl;
                    const uint32_t* vp  = v_u1 + static_cast<size_t>(t0) * 16u + sl;
                    const uint16_t* ksp = k_sc_head + t0;
                    const uint16_t* vsp = v_sc_head + t0;
#pragma unroll 2
                    for (; t_base + 1 < hi_old; t_base += 16, kp += 256, vp += 256, ksp += 16, vsp += 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        step_tok_q8(ult::ptx::ldg_u32_cs(kp), ult::ptx::ldg_u32_cs(vp), __ldg(ksp), __ldg(vsp));
#else
                        step_tok_q8(__ldg(kp), __ldg(vp), __ldg(ksp), __ldg(vsp));
#endif
                    }
                } else {
#pragma unroll 2
                    for (; t_base + 1 < hi_old; t_base += 16) {
                        const int slot = kv_ring_slot(t_base + sub, kv_ring_mask);
                        const size_t u2_off = static_cast<size_t>(slot) * 16u + sl;
                        step_tok_q8(__ldg(k_u1 + u2_off), __ldg(v_u1 + u2_off), __ldg(k_sc_head + slot), __ldg(v_sc_head + slot));
                    }
                }
                if (t_base < hi) {
                    const int t = t_base + sub;
                    const bool valid = (t < hi);
                    uint32_t ku = 0u, vu = 0u;
                    uint16_t k_sc_u = 0u, v_sc_u = 0u;
                    if (valid) {
                        if (t == pos) {
                            ku = reinterpret_cast<const uint32_t*>(u_smem.s_cur_kv.k_q8)[sl];
                            vu = reinterpret_cast<const uint32_t*>(u_smem.s_cur_kv.v_q8)[sl];
                            k_sc_u = u_smem.s_cur_kv.k_sc;
                            v_sc_u = u_smem.s_cur_kv.v_sc;
                        } else {
                            const int slot = kv_ring_slot(t, kv_ring_mask);
                            const size_t u2_off = static_cast<size_t>(slot) * 16u + sl;
                            ku = __ldg(k_u1 + u2_off);
                            vu = __ldg(v_u1 + u2_off);
                            k_sc_u = __ldg(k_sc_head + slot);
                            v_sc_u = __ldg(v_sc_head + slot);
                        }
                    }
                    const float k_sc = ult::f16_to_f32(k_sc_u);
                    const float4 vf  = kv_q8_unpack_f4_scaled(vu, v_sc_u);
                    const int32_t dp0 = kv_q8_dp4a_s32(static_cast<int32_t>(q0_i8), static_cast<int32_t>(ku), 0);
                    const int32_t dp1 = kv_q8_dp4a_s32(static_cast<int32_t>(q1_i8), static_cast<int32_t>(ku), 0);
                    const float d0 = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp0)) * (q0_sc * k_sc));
                    const float d1 = ult::finite_or_zero(kv_q8_i32_dot_to_f32(kv_q8_subwarp16_reduce_sum_s32(dp1)) * (q1_sc * k_sc));
                    if (valid) {
                        if (d0 > m0) {
                            const float a = kv_q8_fast_ex2(m0 - d0);
                            l0 = fmaf(l0, a, 1.0f); m0 = d0;
                            o0x = fmaf(o0x, a, vf.x); o0y = fmaf(o0y, a, vf.y);
                            o0z = fmaf(o0z, a, vf.z); o0w = fmaf(o0w, a, vf.w);
                        } else {
                            const float p = kv_q8_fast_ex2(d0 - m0);
                            l0 += p;
                            o0x = fmaf(p, vf.x, o0x); o0y = fmaf(p, vf.y, o0y);
                            o0z = fmaf(p, vf.z, o0z); o0w = fmaf(p, vf.w, o0w);
                        }
                        if (d1 > m1) {
                            const float a = kv_q8_fast_ex2(m1 - d1);
                            l1 = fmaf(l1, a, 1.0f); m1 = d1;
                            o1x = fmaf(o1x, a, vf.x); o1y = fmaf(o1y, a, vf.y);
                            o1z = fmaf(o1z, a, vf.z); o1w = fmaf(o1w, a, vf.w);
                        } else {
                            const float p = kv_q8_fast_ex2(d1 - m1);
                            l1 += p;
                            o1x = fmaf(p, vf.x, o1x); o1y = fmaf(p, vf.y, o1y);
                            o1z = fmaf(p, vf.z, o1z); o1w = fmaf(p, vf.w, o1w);
                        }
                    }
                }
                (void)has_cur;
            }
            /* Note: for HD=64, if has_cur and t_base+1 >= hi_old, loop above already handles t==pos in tail
             * ONLY when (pos - lo) >= 16*k; wait — if (hi_old + 1 == hi && t_base + 1 == pos), handle cleanly:
             * we guaranteed t_base + 1 < hi_old stops strictly before pos, so pos is always >= t_base when has_cur! */
            __syncthreads();
            if (sl == 0) {
                s_m[0][sw_id] = m0; s_l[0][sw_id] = l0;
                s_m[1][sw_id] = m1; s_l[1][sw_id] = l1;
            }
            reinterpret_cast<float4*>(u_smem.s_acc[0][sw_id])[sl] = make_float4(o0x, o0y, o0z, o0w);
            reinterpret_cast<float4*>(u_smem.s_acc[1][sw_id])[sl] = make_float4(o1x, o1y, o1z, o1w);
            __syncthreads();
            if (wid < 4) {
                const int ep_slot = wid >> 1;
                const int ep_w    = wid & 1;
                float gm = -FLT_MAX;
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    if (s_l[ep_slot][w] > 0.0f) gm = fmaxf(gm, s_m[ep_slot][w]);
                }
                float gl = 0.0f, sc[16];
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    sc[w] = (s_l[ep_slot][w] > 0.0f)
                        ? (Q8Kv ? kv_q8_fast_ex2(s_m[ep_slot][w] - gm) : __expf(s_m[ep_slot][w] - gm))
                        : 0.0f;
                    gl += s_l[ep_slot][w] * sc[w];
                }
                const int qh = qh0 + ep_slot;
                const int d  = (ep_w << 5) + lid;
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < 16; ++w) v = fmaf(u_smem.s_acc[ep_slot][w][d], sc[w], v);
                if (s_meta[3] == 1) {
                    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                    float gate = 1.0f;
                    if (attn_gate_bf16 != nullptr) {
                        const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + qh));
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
                    }
                    ult::quant::warp_quantize_q8_1(v * (inv_l * gate), lid, s_out_base + ep_slot * kOutWarps + ep_w);
                } else {
                    const int meta_idx = qh * kMaxAttnSplits + sid;
                    if (ep_w == 0 && lid == 0) {
                        part_m[meta_idx] = Q8Kv ? ((gl > 0.0f) ? (gm * kKvQ8Ln2) : -FLT_MAX) : gm;
                        part_l[meta_idx] = gl;
                    }
                    part_acc[static_cast<size_t>(meta_idx) * 64u + d] = v;
                }
            }
        }
    }

    if (s_meta[3] == 1) return;

    /* ---- Atomic-Last-CTA Stage 2 (self-resetting, zero extra graph node!) ---- */
    __syncthreads();
    {
        const int s2_tid = static_cast<int>(threadIdx.x);
        const int s2_wid = s2_tid >> 5;
        const int s2_lid = s2_tid & 31;
        const int s2_kvh = static_cast<int>(blockIdx.x);
        const int s2_qh0 = s2_kvh * G;
        const int s2_act = s_meta[3];
        if (s2_tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t old = ult::ptx::atom_add_acq_rel_gpu_u32(d_attn_done + s2_kvh, 1u);
#else
            __threadfence();
            const uint32_t old = atomicAdd(d_attn_done + s2_kvh, 1u);
#endif
            const bool last = (old == static_cast<uint32_t>(s2_act - 1));
            s_is_last = last ? 1 : 0;
            if (last) d_attn_done[s2_kvh] = 0u;
        }
        __syncthreads();
        if (!s_is_last) return;

#pragma unroll
        for (int g = 0; g < G; g += 2) {
            if (s2_wid < 2) {
                const int qh = s2_qh0 + g + s2_wid;
                const int base = qh * kMaxAttnSplits;
                const float ls = (s2_lid < s2_act) ? __ldcg(&part_l[base + s2_lid]) : 0.0f;
                const float ms = (s2_lid < s2_act) ? __ldcg(&part_m[base + s2_lid]) : -FLT_MAX;
                if (s2_lid < s2_act) u_smem.s_s2.s_l_buf[s2_wid][s2_lid] = ls;
                float gm = (ls > 0.0f) ? ms : -FLT_MAX;
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
                if (s2_lid < s2_act) {
                    u_smem.s_s2.s_sc[s2_wid][s2_lid] = (ls > 0.0f) ? __expf(ms - gm) : 0.0f;
                }
                __syncwarp();
                if (s2_lid == 0) {
                    float gl = 0.0f;
                    for (int s = 0; s < s2_act; ++s) {
                        const float slv = u_smem.s_s2.s_l_buf[s2_wid][s];
                        if (slv > 0.0f) gl += slv * u_smem.s_s2.s_sc[s2_wid][s];
                    }
                    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
                    float gate = 1.0f;
                    if (attn_gate_bf16 != nullptr) {
                        const float gv = ult::bf16_to_f32(__ldg(attn_gate_bf16 + qh));
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
                    }
                    u_smem.s_s2.s_mult[s2_wid] = inv_l * gate;
                }
            }
            __syncthreads();
            if (s2_wid < 2 * kOutWarps) {
                const int ep_slot = s2_wid / kOutWarps;
                const int ep_w    = s2_wid - ep_slot * kOutWarps;
                const int qh = s2_qh0 + g + ep_slot;
                const int base = qh * kMaxAttnSplits;
                const int d = (ep_w << 5) + s2_lid;
                const float mult = u_smem.s_s2.s_mult[ep_slot];
                float v = 0.0f;
                for (int s = 0; s < s2_act; ++s) {
                    if (u_smem.s_s2.s_l_buf[ep_slot][s] > 0.0f) {
                        v = fmaf(__ldcg(&part_acc[static_cast<size_t>(base + s) * HD + d]),
                                 u_smem.s_s2.s_sc[ep_slot][s], v);
                    }
                }
                ult::quant::warp_quantize_q8_1(v * mult, s2_lid, s_out_base + (g + ep_slot) * kOutWarps + ep_w);
            }
            if constexpr (G == 4) {
                if (g == 0) __syncthreads();
            }
        }
    }
}

template <bool Q8Kv = false>
__global__ __launch_bounds__(256, 4)
void gqa_splitk_f16_shared_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_v,
    const void*     __restrict__ v_cache_v,
    const uint16_t* __restrict__ k_scale_f16,
    const uint16_t* __restrict__ v_scale_f16,
    float*          __restrict__ part_acc, /* [n_q, kMaxAttnSplits, head_dim] */
    float*          __restrict__ part_m,   /* [n_q, kMaxAttnSplits] */
    float*          __restrict__ part_l,   /* [n_q, kMaxAttnSplits] */
    const int32_t*  __restrict__ d_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          head_dim,
    int                          swa_window,
    float                        scale,
    int                          kv_cap,
    int                          kv_ring_mask
) {
    const uint16_t* k_cache_f16 = static_cast<const uint16_t*>(k_cache_v);
    const uint16_t* v_cache_f16 = static_cast<const uint16_t*>(v_cache_v);
    const int8_t*   k_cache_q8  = static_cast<const int8_t*>(k_cache_v);
    const int8_t*   v_cache_q8  = static_cast<const int8_t*>(v_cache_v);
    __shared__ alignas(16) float s_q[128];
    __shared__ alignas(16) float s_acc[8][128]; /* 4,096 B */
    __shared__ float             s_m[8];
    __shared__ float             s_l[8];

    const int kvh = static_cast<int>(blockIdx.x);
    const int sid = static_cast<int>(blockIdx.y);
    if (kvh >= n_kv || sid >= kMaxAttnSplits || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 ||
        head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) return;

    const int G   = n_q / n_kv;
    const int qh0 = kvh * G;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5; /* 0..7 */
    const int lid = tid & 31;

    const int pos = *d_pos;
    if (pos < 0 || pos >= max_ctx) {
        if (tid == 0) {
            for (int g = 0; g < G; ++g) {
                part_m[(qh0 + g) * kMaxAttnSplits + sid] = -FLT_MAX;
                part_l[(qh0 + g) * kMaxAttnSplits + sid] = 0.0f;
            }
        }
        return;
    }

    const int seq_len = pos + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits(span, n_kv);
    if (sid >= active) return;

    const int chunk = (span + active - 1) / active;
    const int lo    = t_start + sid * chunk;
    const int hi    = min(lo + chunk, seq_len);
    if (lo >= hi) {
        if (tid == 0) {
            for (int g = 0; g < G; ++g) {
                part_m[(qh0 + g) * kMaxAttnSplits + sid] = -FLT_MAX;
                part_l[(qh0 + g) * kMaxAttnSplits + sid] = 0.0f;
            }
        }
        return;
    }

    const int stride_kv = (kv_cap > 0) ? kv_cap : max_ctx;

    /* Generic fallback for any other (hd, G) configuration (head-major KV). */
    const int d0 = lid, d1 = lid + 32, d2 = lid + 64, d3 = lid + 96;
    for (int g = 0; g < G; ++g) {
        const int qh = qh0 + g;
        for (int d = tid; d < head_dim; d += 256) {
            s_q[d] = ult::bf16_to_f32(q_bf16[static_cast<size_t>(qh) * static_cast<size_t>(head_dim) + d]) * scale;
        }
        __syncthreads();
        float m_val = -FLT_MAX, l_val = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int t = lo + wid; t < hi; t += 8) {
            const int slot = kv_ring_slot(t, kv_ring_mask);
            const size_t tok_idx = static_cast<size_t>(kvh) * static_cast<size_t>(stride_kv) + slot;
            const size_t off = tok_idx * static_cast<size_t>(head_dim);
            float dot = 0.0f;
            float k_sc = 1.0f, v_sc = 1.0f;
            if constexpr (!Q8Kv) {
                const uint16_t* kp = k_cache_f16 + off;
                const uint16_t* vp = v_cache_f16 + off;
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
            } else {
                const int8_t* kp = k_cache_q8 + off;
                const int8_t* vp = v_cache_q8 + off;
                k_sc = ult::f16_to_f32(__ldg(k_scale_f16 + tok_idx));
                v_sc = ult::f16_to_f32(__ldg(v_scale_f16 + tok_idx));
                if (d0 < head_dim) dot = fmaf(s_q[d0], static_cast<float>(__ldg(kp + d0)), dot);
                if (d1 < head_dim) dot = fmaf(s_q[d1], static_cast<float>(__ldg(kp + d1)), dot);
                if (d2 < head_dim) dot = fmaf(s_q[d2], static_cast<float>(__ldg(kp + d2)), dot);
                if (d3 < head_dim) dot = fmaf(s_q[d3], static_cast<float>(__ldg(kp + d3)), dot);
                dot = ult::finite_or_zero(ult::warp_reduce_sum(dot) * k_sc);
                const float m_new = fmaxf(m_val, dot);
                const float alpha = __expf(m_val - m_new);
                const float p     = __expf(dot - m_new) * v_sc;
                l_val = fmaf(l_val, alpha, __expf(dot - m_new));
                m_val = m_new;
                if (d0 < head_dim) o0 = fmaf(o0, alpha, p * static_cast<float>(__ldg(vp + d0)));
                if (d1 < head_dim) o1 = fmaf(o1, alpha, p * static_cast<float>(__ldg(vp + d1)));
                if (d2 < head_dim) o2 = fmaf(o2, alpha, p * static_cast<float>(__ldg(vp + d2)));
                if (d3 < head_dim) o3 = fmaf(o3, alpha, p * static_cast<float>(__ldg(vp + d3)));
            }
        }
        if (d0 < head_dim) s_acc[wid][d0] = o0;
        if (d1 < head_dim) s_acc[wid][d1] = o1;
        if (d2 < head_dim) s_acc[wid][d2] = o2;
        if (d3 < head_dim) s_acc[wid][d3] = o3;
        if (lid == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
        __syncthreads();
        if (wid == 0) {
            float gm = -FLT_MAX;
            for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
            float gl = 0.0f, sc[8];
            for (int w = 0; w < 8; ++w) { sc[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - gm) : 0.0f; gl += s_l[w] * sc[w]; }
            const int meta_idx = qh * kMaxAttnSplits + sid;
            if (lid == 0) { part_m[meta_idx] = gm; part_l[meta_idx] = gl; }
            float* dst = part_acc + static_cast<size_t>(meta_idx) * static_cast<size_t>(head_dim);
            for (int d = lid; d < head_dim; d += 32) {
                float v = 0.0f;
                for (int w = 0; w < 8; ++w) v = fmaf(s_acc[w][d], sc[w], v);
                dst[d] = v;
            }
        }
        __syncthreads();
    }
}

template <bool SkipActive1>
__global__ __launch_bounds__(128, 6)
void gqa_splitk_f16_stage2_q8_1_kernel(
    const float*    __restrict__ part_acc,
    const float*    __restrict__ part_m,
    const float*    __restrict__ part_l,
    const uint16_t* __restrict__ attn_gate_bf16, /* optional [n_q] (LFM3) */
    BlockQ8_1*      __restrict__ out_q8,         /* [n_q * head_dim / 32] */
    const int32_t*  __restrict__ d_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          head_dim,
    int                          swa_window
) {
    const int qh  = static_cast<int>(blockIdx.x);
    if (qh >= n_q || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 || head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int n_q8_head = head_dim >> 5; /* 2 (hd=64) or 4 (hd=128) */
    if (wid >= n_q8_head) return;

    const int pos = *d_pos;
    if (pos < 0 || pos >= max_ctx) {
        ult::quant::warp_quantize_q8_1(0.0f, lid, out_q8 + qh * n_q8_head + wid);
        return;
    }
    const int seq_len = pos + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits(span, n_kv);
    if constexpr (SkipActive1) {
        if (active == 1) return; /* Direct-to-Q8_1 already written by Stage 1 fast path! */
    }

    __shared__ float s_sc[kMaxAttnSplits];
    __shared__ float s_l_buf[kMaxAttnSplits];
    __shared__ float s_mult;

    const int base = qh * kMaxAttnSplits;
    if (wid == 0) {
        const float ls = (lid < active) ? part_l[base + lid] : 0.0f;
        const float ms = (lid < active) ? part_m[base + lid] : -FLT_MAX;
        if (lid < active) s_l_buf[lid] = ls;
        float gm = (ls > 0.0f) ? ms : -FLT_MAX;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 16));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 8));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
        if (lid < active) {
            s_sc[lid] = (ls > 0.0f) ? __expf(ms - gm) : 0.0f;
        }
        __syncwarp();
        if (lid == 0) {
            float gl = 0.0f;
            for (int s = 0; s < active; ++s) {
                const float slv = s_l_buf[s];
                if (slv > 0.0f) gl += slv * s_sc[s];
            }
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            float gate = 1.0f;
            if (attn_gate_bf16 != nullptr) {
                const float gv = ult::bf16_to_f32(attn_gate_bf16[qh]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                gate = ult::ptx::sigmoid_approx_f32(gv);
#else
                gate = 1.0f / (1.0f + __expf(-gv));
#endif
            }
            s_mult = inv_l * gate;
        }
    }
    __syncthreads();
    const float mult = s_mult;

    const int d = (wid << 5) + lid;
    float v = 0.0f;
    for (int s = 0; s < active; ++s) {
        if (s_l_buf[s] > 0.0f) {
            v = fmaf(part_acc[static_cast<size_t>(base + s) * head_dim + d], s_sc[s], v);
        }
    }
    ult::quant::warp_quantize_q8_1(v * mult, lid, out_q8 + qh * n_q8_head + wid);
}

/* 6. Fused Multi-Matrix Q + K + V (+ Gate) GEMV in 1 launch!
 * Shares a single SMEM BlockQ8_1 load across all 3-4 projections and eliminates
 * 11x 4-CTA wgate SM starvation on LFM3. Supports mixed Q4_K / Q6_K_SoA V weights!
 * Wave 10:
 *   - SmallK == true  (K <= 1024): SmemQ8Int4Swiz32[1] (1,280 B), 16-lane dual-row (8 rows/CTA-iter)!
 *   - SmallK == false (K <= 4096): SmemQ8Int4Swiz64[2] (5,120 B), 32-lane (4 rows/CTA-iter). */
/* Wave 12: Zero-SMEM Register-Pinned Q4_K dot helper (uses 128-bit q4k_load_header_u4!). */
__device__ __forceinline__ float q4k_row_dot_regpin(
    const BlockQ4_K* __restrict__ row_ptr,
    int b, int c, int sh0, int n_blocks,
    const uint4& x0a, const uint4& x0b, const uint4& x1a, const uint4& x1b,
    float dx0, float sx0, float dx1, float sx1
) {
    if (b >= n_blocks) return 0.0f;
    const BlockQ4_K* blk = row_ptr + b;
    float d, dmin;
    uint32_t d03, m03, d47, m47;
    ult::quant::q4k_load_header_u4_cs(blk, d, dmin, d03, m03, d47, m47);
    const uint32_t dp = (c < 2) ? d03 : d47;
    const uint32_t mp = (c < 2) ? m03 : m47;
    const float sc0 = ult::quant::q4k_u8_to_f32_shift(dp, sh0);
    const float sc1 = ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8));
    const float mn0 = ult::quant::q4k_u8_to_f32_shift(mp, sh0);
    const float mn1 = ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8));
    const uint4 v0 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32);
    const uint4 v1 = ult::quant::ldg_u4_cs_exact(blk->qs + c * 32 + 16);
    int32_t dt0 = 0, dt1 = 0;
    dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), dt0);
    dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), dt1);
    dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), dt0);
    dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), dt1);
    dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), dt0);
    dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), dt1);
    dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), dt0);
    dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), dt1);
    dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), dt0);
    dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), dt1);
    dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), dt0);
    dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), dt1);
    dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), dt0);
    dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), dt1);
    dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), dt0);
    dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), dt1);
    const float sum_d = fmaf(sc0 * dx0, ult::quant::q4k_i32_to_f32_magic(dt0),
                             sc1 * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1));
    const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
    return fmaf(d, sum_d, -dmin * sum_m);
}

/* Wave 12: Zero-SMEM L1-hot Q6_K_SoA dot for rare V rows inside fused QKV+Gate (uint2 scales!). */
__device__ __forceinline__ float q6k_soa_row_dot_l1_u2sc(
    const uint8_t*   __restrict__ row_ptr,
    const BlockQ8_1* __restrict__ activations,
    int b, int n_half, int sub, int n_blocks
) {
    if (b >= n_blocks) return 0.0f;
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);
    const int bo = sub * 16;
    const uint4 ql0 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n_half * 64 + bo);
    const uint4 ql1 = ult::quant::ldg_u4_cs_exact(ql_row + b * 128 + n_half * 64 + 32 + bo);
    const uint4 qh  = ult::quant::ldg_u4_cs_exact(qh_row + b * 64 + n_half * 32 + bo);
    const BlockQ8_1* bq = activations + (b << 3) + n_half * 4;
    const uint4 x0 = ult::quant::ldg_q8_half4(bq + 0, sub);
    const uint4 x1 = ult::quant::ldg_q8_half4(bq + 1, sub);
    const uint4 x2 = ult::quant::ldg_q8_half4(bq + 2, sub);
    const uint4 x3 = ult::quant::ldg_q8_half4(bq + 3, sub);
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
    int32_t s0, s1, s2, s3;
    ult::quant::q6k_soa_load_sc4_u2_shared(sc_row, b, n_half, sub, s0, s1, s2, s3);
    float ss = ult::f16_to_f32(__ldg(&bq[0].d_f16)) * static_cast<float>(s0 * d0);
    ss = fmaf(ult::f16_to_f32(__ldg(&bq[1].d_f16)), static_cast<float>(s1 * d1), ss);
    ss = fmaf(ult::f16_to_f32(__ldg(&bq[2].d_f16)), static_cast<float>(s2 * d2), ss);
    ss = fmaf(ult::f16_to_f32(__ldg(&bq[3].d_f16)), static_cast<float>(s3 * d3), ss);
    return ult::f16_to_f32(__ldg(d_row + b)) * ss;
}

template <int Mode> /* 0: SmallK K<=1024 Zero-SMEM, 1: K<=2048 Zero-SMEM, 2: K<=4096 SMEM */
__global__ __launch_bounds__(kGemvThreads, (Mode == 0) ? 8 : ((Mode == 1) ? 8 : 6))
void fused_qkv_gate_gemv_kernel(
    const BlockQ4_K* __restrict__ wq,
    const BlockQ4_K* __restrict__ wk,
    const void*      __restrict__ wv,
    int                           wv_is_q6k_soa,
    const BlockQ4_K* __restrict__ wgate, /* optional */
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_q,
    uint16_t*        __restrict__ out_k,
    uint16_t*        __restrict__ out_v,
    uint16_t*        __restrict__ out_gate,
    int                           dim_q,
    int                           dim_kv,
    int                           dim_gate,
    int                           n_blocks
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int k_end = dim_q + dim_kv;
    const int v_end = k_end + dim_kv;
    const int t_end = v_end + dim_gate;

    if constexpr (Mode == 0) {
        /* 16-lane dual-row Zero-SMEM register-pinned (0 B SMEM, 0 __syncthreads()!) */
        const int sub_id = tid >> 4;
        const int sl     = tid & 15;
        const int b      = sl >> 2;
        const int c      = sl & 3;
        const int sh0    = (c & 1) * 16;
        const int n_half = (sl >> 1) & 1;
        const int sub    = sl & 1;
        const int stride = static_cast<int>(gridDim.x) * 8;

        uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1a = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
        float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
        if (b < n_blocks) {
            const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
            const BlockQ8_1* bq1 = bq0 + 1;
            x0a = ult::quant::ldg_q8_half4(bq0, 0);
            x0b = ult::quant::ldg_q8_half4(bq0, 1);
            x1a = ult::quant::ldg_q8_half4(bq1, 0);
            x1b = ult::quant::ldg_q8_half4(bq1, 1);
            dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16)); sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
            dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16)); sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));
        }

        for (int g_base = bid * 8; g_base < t_end; g_base += stride) {
            const int g_row = g_base + sub_id;
            float acc = 0.0f;
            uint16_t* dst = nullptr;
            if (g_row < dim_q) {
                acc = q4k_row_dot_regpin(wq + static_cast<size_t>(g_row) * n_blocks, b, c, sh0, n_blocks, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                dst = out_q + g_row;
            } else if (g_row < k_end) {
                const int r = g_row - dim_q;
                acc = q4k_row_dot_regpin(wk + static_cast<size_t>(r) * n_blocks, b, c, sh0, n_blocks, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                dst = out_k + r;
            } else if (g_row < v_end) {
                const int r = g_row - k_end;
                if (wv_is_q6k_soa) {
                    const size_t stride_w = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
                    acc = q6k_soa_row_dot_l1_u2sc(static_cast<const uint8_t*>(wv) + static_cast<size_t>(r) * stride_w,
                                                  activations, b, n_half, sub, n_blocks);
                } else {
                    acc = q4k_row_dot_regpin(static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(r) * n_blocks, b, c, sh0, n_blocks, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                }
                dst = out_v + r;
            } else if (g_row < t_end) {
                const int r = g_row - v_end;
                acc = q4k_row_dot_regpin(wgate + static_cast<size_t>(r) * n_blocks, b, c, sh0, n_blocks, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                dst = out_gate + r;
            }
            const float val = ult::subwarp16_reduce_sum(acc);
            if (sl == 0 && dst != nullptr) *dst = ult::f32_to_bf16(val);
        }
    } else if constexpr (Mode == 1) {
        /* 32-lane warp Zero-SMEM register-pinned for K <= 2048 (0 B SMEM, 0 __syncthreads()!) */
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int b       = lane >> 2;
        const int c       = lane & 3;
        const int sh0     = (c & 1) * 16;
        const int n_half  = (lane >> 1) & 1;
        const int sub     = lane & 1;
        const int stride  = static_cast<int>(gridDim.x) * 4;

        uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1a = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
        float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
        if (b < n_blocks) {
            const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
            const BlockQ8_1* bq1 = bq0 + 1;
            x0a = ult::quant::ldg_q8_half4(bq0, 0);
            x0b = ult::quant::ldg_q8_half4(bq0, 1);
            x1a = ult::quant::ldg_q8_half4(bq1, 0);
            x1b = ult::quant::ldg_q8_half4(bq1, 1);
            dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16)); sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
            dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16)); sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));
        }

        for (int g_row = bid * 4 + warp_id; g_row < t_end; g_row += stride) {
            float acc = 0.0f;
            uint16_t* dst = nullptr;
            if (g_row < dim_q) {
                acc = q4k_row_dot_regpin(wq + static_cast<size_t>(g_row) * n_blocks, b, c, sh0, n_blocks, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                dst = out_q + g_row;
            } else if (g_row < k_end) {
                const int r = g_row - dim_q;
                acc = q4k_row_dot_regpin(wk + static_cast<size_t>(r) * n_blocks, b, c, sh0, n_blocks, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                dst = out_k + r;
            } else if (g_row < v_end) {
                const int r = g_row - k_end;
                if (wv_is_q6k_soa) {
                    const size_t stride_w = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
                    acc = q6k_soa_row_dot_l1_u2sc(static_cast<const uint8_t*>(wv) + static_cast<size_t>(r) * stride_w,
                                                  activations, b, n_half, sub, n_blocks);
                } else {
                    acc = q4k_row_dot_regpin(static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(r) * n_blocks, b, c, sh0, n_blocks, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                }
                dst = out_v + r;
            } else {
                const int r = g_row - v_end;
                acc = q4k_row_dot_regpin(wgate + static_cast<size_t>(r) * n_blocks, b, c, sh0, n_blocks, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
                dst = out_gate + r;
            }
            const float val = ult::warp_reduce_sum(acc);
            if (lane == 0) *dst = ult::f32_to_bf16(val);
        }
    } else {
        __shared__ ult::quant::SmemQ8Int4Swiz64 s_q8[2];
        const int warp_id = tid >> 5;
        const int lane    = tid & 31;
        const int stride  = static_cast<int>(gridDim.x) * 4;

        ult::quant::stage_q8_1_int4_swiz_chunks<2, kGemvThreads>(activations, s_q8, n_blocks << 3, tid);
        __syncthreads();

        for (int g_row = bid * 4 + warp_id; g_row < t_end; g_row += stride) {
            float val = 0.0f;
            uint16_t* dst = nullptr;
            if (g_row < dim_q) {
                val = q4k_row_dot_int4_swiz(wq + static_cast<size_t>(g_row) * n_blocks, s_q8, n_blocks, lane);
                dst = out_q + g_row;
            } else if (g_row < k_end) {
                const int r = g_row - dim_q;
                val = q4k_row_dot_int4_swiz(wk + static_cast<size_t>(r) * n_blocks, s_q8, n_blocks, lane);
                dst = out_k + r;
            } else if (g_row < v_end) {
                const int r = g_row - k_end;
                if (wv_is_q6k_soa) {
                    const size_t stride_w = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
                    val = q6k_soa_row_dot_int4_swiz(static_cast<const uint8_t*>(wv) + static_cast<size_t>(r) * stride_w,
                                                    s_q8, n_blocks, lane);
                } else {
                    val = q4k_row_dot_int4_swiz(static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(r) * n_blocks,
                                                s_q8, n_blocks, lane);
                }
                dst = out_v + r;
            } else {
                const int r = g_row - v_end;
                val = q4k_row_dot_int4_swiz(wgate + static_cast<size_t>(r) * n_blocks, s_q8, n_blocks, lane);
                dst = out_gate + r;
            }
            if (lane == 0) *dst = ult::f32_to_bf16(val);
        }
    }
}

/* 7. Fused Q4_K Gate + Up + SwiGLU -> Direct BlockQ8_1 (1 CTA = 32 output rows = 1 BlockQ8_1!).
 * Wave 6: SmemQ8Int4Swiz64[2] (5,120 B, 1x bank-free LDS.128!) + interleaved dual-row dot. */
__device__ __forceinline__ void q4k_dual_row_dot_int4_swiz(
    const BlockQ4_K* __restrict__        wg_row,
    const BlockQ4_K* __restrict__        wu_row,
    const ult::quant::SmemQ8Int4Swiz64   (&s_q8)[2],
    int                                  n_blocks,
    int                                  lane,
    float&                               out_g,
    float&                               out_u
) {
    float acc_g = 0.0f, acc_u = 0.0f;
    if (n_blocks <= 4) {
        const int b    = lane >> 3;
        const int sub  = lane & 7;
        const int c    = sub >> 1;
        const int half = sub & 1;
        if (b < n_blocks) {
            const int q0 = (b << 3) + (2 * c + 0);
            const int q1 = q0 + 1;
            const uint4 x0 = s_q8[0].load_q4(q0, half);
            const uint4 x1 = s_q8[0].load_q4(q1, half);
            const float dx0 = s_q8[0].load_d(q0), sx0 = s_q8[0].load_s(q0);
            const float dx1 = s_q8[0].load_d(q1), sx1 = s_q8[0].load_s(q1);
            const int sh0 = (c & 1) * 16;

            const BlockQ4_K* bg = wg_row + b;
            const BlockQ4_K* bu = wu_row + b;
            const uint4 vg = ult::quant::ldg_u4_exact(bg->qs + c * 32 + half * 16);
            const uint4 vu = ult::quant::ldg_u4_exact(bu->qs + c * 32 + half * 16);
            {
                float d = 0.0f, dmin = 0.0f;
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                ult::quant::q4k_load_header_u4(bg, d, dmin, d03, m03, d47, m47);
                const uint32_t dp = (c < 2) ? d03 : d47;
                const uint32_t mp = (c < 2) ? m03 : m47;
                int32_t dt0 = 0, dt1 = 0;
                dt0 = ult::quant::dp4a(static_cast<int32_t>(vg.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0.x), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((vg.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.x), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(vg.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0.y), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((vg.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.y), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(vg.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0.z), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((vg.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.z), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(vg.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0.w), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((vg.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.w), dt1);
                acc_g = d * fmaf(ult::quant::q4k_u8_to_f32_shift(dp, sh0) * dx0, ult::quant::q4k_i32_to_f32_magic(dt0),
                                 ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8)) * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1));
                if (half == 0) acc_g = fmaf(-dmin, fmaf(ult::quant::q4k_u8_to_f32_shift(mp, sh0), sx0, ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8)) * sx1), acc_g);
            }
            {
                float d = 0.0f, dmin = 0.0f;
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                ult::quant::q4k_load_header_u4(bu, d, dmin, d03, m03, d47, m47);
                const uint32_t dp = (c < 2) ? d03 : d47;
                const uint32_t mp = (c < 2) ? m03 : m47;
                int32_t dt0 = 0, dt1 = 0;
                dt0 = ult::quant::dp4a(static_cast<int32_t>(vu.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0.x), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((vu.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.x), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(vu.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0.y), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((vu.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.y), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(vu.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0.z), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((vu.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.z), dt1);
                dt0 = ult::quant::dp4a(static_cast<int32_t>(vu.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0.w), dt0);
                dt1 = ult::quant::dp4a(static_cast<int32_t>((vu.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.w), dt1);
                acc_u = d * fmaf(ult::quant::q4k_u8_to_f32_shift(dp, sh0) * dx0, ult::quant::q4k_i32_to_f32_magic(dt0),
                                 ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8)) * dx1 * ult::quant::q4k_i32_to_f32_magic(dt1));
                if (half == 0) acc_u = fmaf(-dmin, fmaf(ult::quant::q4k_u8_to_f32_shift(mp, sh0), sx0, ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8)) * sx1), acc_u);
            }
        }
    } else {
        const int b_lane = lane >> 2;
        const int c      = lane & 3;
        const int sh0    = (c & 1) * 16;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const int ch = b >> 3;
            const int q0 = ((b & 7) << 3) + (2 * c + 0);
            const int q1 = q0 + 1;
            const auto& sc_s = s_q8[ch];
            const BlockQ4_K* bg = wg_row + b;
            const BlockQ4_K* bu = wu_row + b;
            const uint4 vg0 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32);
            const uint4 vg1 = ult::quant::ldg_u4_cs_exact(bg->qs + c * 32 + 16);
            const uint4 vu0 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32);
            const uint4 vu1 = ult::quant::ldg_u4_cs_exact(bu->qs + c * 32 + 16);
            const uint4 x0a = sc_s.load_q4(q0, 0);
            const uint4 x1a = sc_s.load_q4(q1, 0);
            const uint4 x0b = sc_s.load_q4(q0, 1);
            const uint4 x1b = sc_s.load_q4(q1, 1);
            int32_t dg0 = 0, dg1 = 0, du0 = 0, du1 = 0;
            dg0 = ult::quant::dp4a(static_cast<int32_t>(vg0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), dg0);
            dg1 = ult::quant::dp4a(static_cast<int32_t>((vg0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), dg1);
            du0 = ult::quant::dp4a(static_cast<int32_t>(vu0.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.x), du0);
            du1 = ult::quant::dp4a(static_cast<int32_t>((vu0.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.x), du1);
            dg0 = ult::quant::dp4a(static_cast<int32_t>(vg0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), dg0);
            dg1 = ult::quant::dp4a(static_cast<int32_t>((vg0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), dg1);
            du0 = ult::quant::dp4a(static_cast<int32_t>(vu0.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.y), du0);
            du1 = ult::quant::dp4a(static_cast<int32_t>((vu0.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.y), du1);
            dg0 = ult::quant::dp4a(static_cast<int32_t>(vg0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), dg0);
            dg1 = ult::quant::dp4a(static_cast<int32_t>((vg0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), dg1);
            du0 = ult::quant::dp4a(static_cast<int32_t>(vu0.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.z), du0);
            du1 = ult::quant::dp4a(static_cast<int32_t>((vu0.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.z), du1);
            dg0 = ult::quant::dp4a(static_cast<int32_t>(vg0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), dg0);
            dg1 = ult::quant::dp4a(static_cast<int32_t>((vg0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), dg1);
            du0 = ult::quant::dp4a(static_cast<int32_t>(vu0.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0a.w), du0);
            du1 = ult::quant::dp4a(static_cast<int32_t>((vu0.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1a.w), du1);
            dg0 = ult::quant::dp4a(static_cast<int32_t>(vg1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), dg0);
            dg1 = ult::quant::dp4a(static_cast<int32_t>((vg1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), dg1);
            du0 = ult::quant::dp4a(static_cast<int32_t>(vu1.x & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.x), du0);
            du1 = ult::quant::dp4a(static_cast<int32_t>((vu1.x >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.x), du1);
            dg0 = ult::quant::dp4a(static_cast<int32_t>(vg1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), dg0);
            dg1 = ult::quant::dp4a(static_cast<int32_t>((vg1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), dg1);
            du0 = ult::quant::dp4a(static_cast<int32_t>(vu1.y & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.y), du0);
            du1 = ult::quant::dp4a(static_cast<int32_t>((vu1.y >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.y), du1);
            dg0 = ult::quant::dp4a(static_cast<int32_t>(vg1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), dg0);
            dg1 = ult::quant::dp4a(static_cast<int32_t>((vg1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), dg1);
            du0 = ult::quant::dp4a(static_cast<int32_t>(vu1.z & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.z), du0);
            du1 = ult::quant::dp4a(static_cast<int32_t>((vu1.z >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.z), du1);
            dg0 = ult::quant::dp4a(static_cast<int32_t>(vg1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), dg0);
            dg1 = ult::quant::dp4a(static_cast<int32_t>((vg1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), dg1);
            du0 = ult::quant::dp4a(static_cast<int32_t>(vu1.w & 0x0F0F0F0Fu), static_cast<int32_t>(x0b.w), du0);
            du1 = ult::quant::dp4a(static_cast<int32_t>((vu1.w >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1b.w), du1);
            const float dx0 = sc_s.load_d(q0), sx0 = sc_s.load_s(q0);
            const float dx1 = sc_s.load_d(q1), sx1 = sc_s.load_s(q1);
            {
                float d = 0.0f, dmin = 0.0f;
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                ult::quant::q4k_load_header_u4_cs(bg, d, dmin, d03, m03, d47, m47);
                const uint32_t dp = (c < 2) ? d03 : d47;
                const uint32_t mp = (c < 2) ? m03 : m47;
                const float sd = fmaf(ult::quant::q4k_u8_to_f32_shift(dp, sh0) * dx0, ult::quant::q4k_i32_to_f32_magic(dg0),
                                      ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8)) * dx1 * ult::quant::q4k_i32_to_f32_magic(dg1));
                const float sm = fmaf(ult::quant::q4k_u8_to_f32_shift(mp, sh0), sx0,
                                      ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8)) * sx1);
                acc_g += fmaf(d, sd, -dmin * sm);
            }
            {
                float d = 0.0f, dmin = 0.0f;
                uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
                ult::quant::q4k_load_header_u4_cs(bu, d, dmin, d03, m03, d47, m47);
                const uint32_t dp = (c < 2) ? d03 : d47;
                const uint32_t mp = (c < 2) ? m03 : m47;
                const float sd = fmaf(ult::quant::q4k_u8_to_f32_shift(dp, sh0) * dx0, ult::quant::q4k_i32_to_f32_magic(du0),
                                      ult::quant::q4k_u8_to_f32_shift(dp, (sh0 + 8)) * dx1 * ult::quant::q4k_i32_to_f32_magic(du1));
                const float sm = fmaf(ult::quant::q4k_u8_to_f32_shift(mp, sh0), sx0,
                                      ult::quant::q4k_u8_to_f32_shift(mp, (sh0 + 8)) * sx1);
                acc_u += fmaf(d, sd, -dmin * sm);
            }
        }
    }
    out_g = ult::warp_reduce_sum(acc_g);
    out_u = ult::warp_reduce_sum(acc_u);
}

/* Wave 10: Zero-SMEM Register-Pinned 16-Lane Dual-Row SwiGLU K<=1024 (8 sub-warps/CTA, 128 B s_out!). */
__global__ __launch_bounds__(kGemvThreads, 8)
void gemv_q4k_swiglu_q8_1_k1024_reg_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks
) {
    __shared__ float s_g[32];
    __shared__ float s_u[32];
    const int tid      = static_cast<int>(threadIdx.x);
    const int sub_id   = tid >> 4;
    const int sl       = tid & 15;
    const int b        = sl >> 2;
    const int c        = sl & 3;
    const int sh0      = (c & 1) * 16;
    const int base_row = static_cast<int>(blockIdx.x) << 5;

    uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x1a = make_uint4(0u, 0u, 0u, 0u);
    uint4 x0b = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
    float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
    if (b < n_blocks) {
        const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
        const BlockQ8_1* bq1 = bq0 + 1;
        x0a = ult::quant::ldg_q8_half4(bq0, 0);
        x1a = ult::quant::ldg_q8_half4(bq1, 0);
        x0b = ult::quant::ldg_q8_half4(bq0, 1);
        x1b = ult::quant::ldg_q8_half4(bq1, 1);
        dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16)); sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
        dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16)); sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));
    }

    const BlockQ4_K* wg_p = w_gate + static_cast<size_t>(base_row + sub_id * 4) * static_cast<size_t>(n_blocks) + b;
    const BlockQ4_K* wu_p = w_up   + static_cast<size_t>(base_row + sub_id * 4) * static_cast<size_t>(n_blocks) + b;
#pragma unroll 1
    for (int iter = 0; iter < 4; ++iter, wg_p += n_blocks, wu_p += n_blocks) {
        const int local_r = sub_id * 4 + iter;
        const int row     = base_row + local_r;
        float acc_g = 0.0f, acc_u = 0.0f;
        if (row < out_features && b < n_blocks) {
            acc_g = q4k_row_dot_regpin(wg_p, 0, c, sh0, 1, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
            acc_u = q4k_row_dot_regpin(wu_p, 0, c, sh0, 1, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
        }
        const float ga = ult::subwarp16_reduce_sum(acc_g);
        const float ua = ult::subwarp16_reduce_sum(acc_u);
        if (sl == 0) {
            s_g[local_r] = (row < out_features) ? ga : 0.0f;
            s_u[local_r] = (row < out_features) ? ua : 0.0f;
        }
    }
    __syncthreads();
    if ((tid >> 5) == 0) {
        const int lane = tid & 31;
        const float val = (base_row + lane < out_features)
            ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(s_g[lane]) * s_u[lane]))
            : 0.0f;
        ult::quant::warp_quantize_q8_1(val, lane, out_q8 + static_cast<int>(blockIdx.x));
    }
}

/* Wave 12: Zero-SMEM Register-Pinned SwiGLU K<=2048 — 128-bit q4k_load_header_u4 + 32-lane parallel silu_exact! */
__global__ __launch_bounds__(kGemvThreads, 8)
void gemv_q4k_swiglu_q8_1_k2048_reg_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks
) {
    __shared__ float s_g[32];
    __shared__ float s_u[32];
    const int tid      = static_cast<int>(threadIdx.x);
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int b        = lane >> 2;
    const int c        = lane & 3;
    const int sh0      = (c & 1) * 16;
    const int base_row = static_cast<int>(blockIdx.x) << 5;

    uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x1a = make_uint4(0u, 0u, 0u, 0u);
    uint4 x0b = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
    float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
    if (b < n_blocks) {
        const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
        const BlockQ8_1* bq1 = bq0 + 1;
        x0a = ult::quant::ldg_q8_half4(bq0, 0);
        x1a = ult::quant::ldg_q8_half4(bq1, 0);
        x0b = ult::quant::ldg_q8_half4(bq0, 1);
        x1b = ult::quant::ldg_q8_half4(bq1, 1);
        dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16)); sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
        dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16)); sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));
    }

    const BlockQ4_K* wg_p = w_gate + static_cast<size_t>(base_row + wid * 8) * static_cast<size_t>(n_blocks) + b;
    const BlockQ4_K* wu_p = w_up   + static_cast<size_t>(base_row + wid * 8) * static_cast<size_t>(n_blocks) + b;
#pragma unroll 1
    for (int iter = 0; iter < 8; ++iter, wg_p += n_blocks, wu_p += n_blocks) {
        const int local_r = wid * 8 + iter;
        const int row     = base_row + local_r;
        float acc_g = 0.0f, acc_u = 0.0f;
        if (row < out_features && b < n_blocks) {
            acc_g = q4k_row_dot_regpin(wg_p, 0, c, sh0, 1, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
            acc_u = q4k_row_dot_regpin(wu_p, 0, c, sh0, 1, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
        }
        const float ga = ult::warp_reduce_sum(acc_g);
        const float ua = ult::warp_reduce_sum(acc_u);
        if (lane == 0) {
            s_g[local_r] = (row < out_features) ? ga : 0.0f;
            s_u[local_r] = (row < out_features) ? ua : 0.0f;
        }
    }
    __syncthreads();
    if (wid == 0) {
        const float val = (base_row + lane < out_features)
            ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(s_g[lane]) * s_u[lane]))
            : 0.0f;
        ult::quant::warp_quantize_q8_1(val, lane, out_q8 + static_cast<int>(blockIdx.x));
    }
}

/* Wave 18: 64-thread (2 warps, 16 CTAs/SM) single-wave SwiGLU K<=2048 for LFM3 I=7680 (240 blocks).
 * Eliminates the 16-CTA Wave-2 tail of 128t (224 max) while preserving 0-ULP bit-exact parity. */
__global__ __launch_bounds__(64, 16)
void gemv_q4k_swiglu_q8_1_k2048_reg64_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks
) {
    __shared__ float s_g[32];
    __shared__ float s_u[32];
    const int tid      = static_cast<int>(threadIdx.x);
    const int wid      = tid >> 5;
    const int lane     = tid & 31;
    const int b        = lane >> 2;
    const int c        = lane & 3;
    const int sh0      = (c & 1) * 16;
    const int base_row = static_cast<int>(blockIdx.x) << 5;

    uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x1a = make_uint4(0u, 0u, 0u, 0u);
    uint4 x0b = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
    float dx0 = 0.0f, sx0 = 0.0f, dx1 = 0.0f, sx1 = 0.0f;
    if (b < n_blocks) {
        const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
        const BlockQ8_1* bq1 = bq0 + 1;
        x0a = ult::quant::ldg_q8_half4(bq0, 0);
        x1a = ult::quant::ldg_q8_half4(bq1, 0);
        x0b = ult::quant::ldg_q8_half4(bq0, 1);
        x1b = ult::quant::ldg_q8_half4(bq1, 1);
        dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16)); sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
        dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16)); sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));
    }

    const BlockQ4_K* wg_p = w_gate + static_cast<size_t>(base_row + wid * 16) * static_cast<size_t>(n_blocks) + b;
    const BlockQ4_K* wu_p = w_up   + static_cast<size_t>(base_row + wid * 16) * static_cast<size_t>(n_blocks) + b;
#pragma unroll 1
    for (int iter = 0; iter < 16; ++iter, wg_p += n_blocks, wu_p += n_blocks) {
        const int local_r = wid * 16 + iter;
        const int row     = base_row + local_r;
        float acc_g = 0.0f, acc_u = 0.0f;
        if (row < out_features && b < n_blocks) {
            acc_g = q4k_row_dot_regpin(wg_p, 0, c, sh0, 1, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
            acc_u = q4k_row_dot_regpin(wu_p, 0, c, sh0, 1, x0a, x0b, x1a, x1b, dx0, sx0, dx1, sx1);
        }
        const float ga = ult::warp_reduce_sum(acc_g);
        const float ua = ult::warp_reduce_sum(acc_u);
        if (lane == 0) {
            s_g[local_r] = (row < out_features) ? ga : 0.0f;
            s_u[local_r] = (row < out_features) ? ua : 0.0f;
        }
    }
    __syncthreads();
    if (wid == 0) {
        const float val = (base_row + lane < out_features)
            ? ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(s_g[lane]) * s_u[lane]))
            : 0.0f;
        ult::quant::warp_quantize_q8_1(val, lane, out_q8 + static_cast<int>(blockIdx.x));
    }
}

__global__ __launch_bounds__(kGemvThreads, 4)
void gemv_q4k_swiglu_q8_1_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks
) {
    __shared__ ult::quant::SmemQ8Int4Swiz64 s_q8[2];
    __shared__ float                       s_out[32];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int blk  = static_cast<int>(blockIdx.x);
    const int base_row = blk << 5;

    ult::quant::stage_q8_1_int4_swiz_chunks<2, kGemvThreads>(activations, s_q8, n_blocks << 3, tid);
    __syncthreads();

#pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
        const int local_r = wid * 8 + iter;
        const int row     = base_row + local_r;
        if (row < out_features) {
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
            float ga = 0.0f, ua = 0.0f;
            q4k_dual_row_dot_int4_swiz(w_gate + off, w_up + off, s_q8, n_blocks, lane, ga, ua);
            if (lane == 0) {
                s_out[local_r] = ult::bf16_to_f32(ult::f32_to_bf16(ult::silu_exact(ga) * ua));
            }
        } else if (lane == 0) {
            s_out[local_r] = 0.0f;
        }
    }
    __syncthreads();

    if (wid == 0) {
        ult::quant::warp_quantize_q8_1(s_out[lane], lane, out_q8 + blk);
    }
}

/* Legacy BF16 SwiGLU fallback for non-Q4_K FFN layers. */
__global__ __launch_bounds__(128, 8)
void silu_mul_bf16_kernel(
    uint16_t*       __restrict__ up_dst,
    const uint16_t* __restrict__ gate,
    int                          n
) {
    const int i = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (i < n) {
        const float g = ult::finite_or_zero(ult::bf16_to_f32(gate[i]));
        const float u = ult::finite_or_zero(ult::bf16_to_f32(up_dst[i]));
        up_dst[i] = ult::f32_to_bf16(ult::silu_exact(g) * u);
    }
}

/* Stage-2 Argmax reducing n_parts partials (1 warp) + optional GPU token chaining. */
__global__ __launch_bounds__(32, 1)
void argmax_stage2_kernel(
    const float*   __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t*       __restrict__ out_tok,
    int32_t*       __restrict__ d_pos,
    int32_t*       __restrict__ d_tok_in_chain,
    int32_t*       __restrict__ d_gen_ring,
    int32_t*       __restrict__ d_gen_idx,
    int                         gen_ring_cap,
    int                         n_parts
) {
    const int lid = static_cast<int>(threadIdx.x);
    float   wv = -FLT_MAX;
    int32_t wi = 0;
    for (int p = lid; p < n_parts; p += 32) {
        const float   pv = part_val[p];
        const int32_t pi = part_idx[p];
        if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lid == 0) {
        if (wi < 0) wi = 0;
        if (out_tok != nullptr) *out_tok = wi;
        if (d_tok_in_chain != nullptr) *d_tok_in_chain = wi;
        if (d_gen_ring != nullptr && d_gen_idx != nullptr) {
            const int g = *d_gen_idx;
            if (g >= 0 && g < gen_ring_cap) {
                d_gen_ring[g] = wi;
                *d_gen_idx = g + 1;
            }
        }
        if (d_pos != nullptr) *d_pos = (*d_pos) + 1;
    }
}

/* Wave 6 Fusion A: Q6_K_SoA Embedding Lookup + Layer-0 RMSNorm -> Direct BlockQ8_1 (1 launch!). */
__global__ __launch_bounds__(256, 4)
void embed_lookup_q6k_soa_rmsnorm_q8_1_kernel(
    const uint8_t* __restrict__ embd_soa,
    const int32_t* __restrict__ d_tok,
    const float*   __restrict__ w_next_f32,
    uint16_t*      __restrict__ out_bf16,
    BlockQ8_1*     __restrict__ out_q8,
    int                         n_embd,
    int                         vocab_size,
    size_t                      row_stride,
    float                       eps
) {
    __shared__ float s_x[2048];
    __shared__ float s_red[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int nb  = n_embd >> 8;

    int tok = *d_tok;
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const uint8_t*  row    = embd_soa + static_cast<size_t>(tok) * row_stride;
    const uint8_t*  ql_row = row;
    const uint8_t*  qh_row = row + nb * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row + nb * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row + nb * 208);

    auto dequant_elem = [&](int idx) -> uint16_t {
        const int sb   = idx >> 8;
        const int j    = idx & 255;
        const float d  = ult::f16_to_f32(__ldg(d_row + sb));
        const int half = j >> 7;
        const int r    = j & 127;
        const int qgrp = r >> 5;
        const int l    = r & 31;
        const uint8_t qlb = __ldg(ql_row + sb * 128 + half * 64 + (qgrp & 1) * 32 + l);
        const int ql_v = (qgrp < 2) ? (qlb & 0x0F) : (qlb >> 4);
        const int qh_v = (__ldg(qh_row + sb * 64 + half * 32 + l) >> (qgrp * 2)) & 0x03;
        const int q    = (ql_v | (qh_v << 4)) - 32;
        const int sc_i = half * 8 + qgrp * 2 + (l >> 4);
        return ult::f32_to_bf16(d * static_cast<float>(__ldg(sc_row + sb * 16 + sc_i)) * static_cast<float>(q));
    };

    /* Pairwise i2 accumulation order MUST match fused_norm_res_rmsnorm_q8_1_batch_kernel bit-for-bit! */
    float sq = 0.0f;
    const int n2 = n_embd >> 1;
    for (int i2 = tid; i2 < n2; i2 += 256) {
        const int idx0 = i2 * 2;
        const int idx1 = idx0 + 1;
        const uint16_t vb0 = dequant_elem(idx0);
        const uint16_t vb1 = dequant_elem(idx1);
        out_bf16[idx0] = vb0;
        out_bf16[idx1] = vb1;
        const float v0 = ult::finite_or_zero(ult::bf16_to_f32(vb0));
        const float v1 = ult::finite_or_zero(ult::bf16_to_f32(vb1));
        s_x[idx0] = v0;
        s_x[idx1] = v1;
        sq = fmaf(v0, v0, fmaf(v1, v1, sq));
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

    const int n_q8 = n_embd >> 5;
    for (int blk = wid; blk < n_q8; blk += 8) {
        const int idx = (blk << 5) + lid;
        const float x = ult::finite_or_zero(s_x[idx] * inv_rms * ult::finite_or_zero(__ldg(w_next_f32 + idx)));
        ult::quant::warp_quantize_q8_1(x, lid, out_q8 + blk);
    }
}

} /* namespace */

void launch_embed_lookup_q6k_soa(const uint8_t* embd_soa, const int32_t* d_tok, uint16_t* out, int n_embd, int vocab_size, size_t row_stride, cudaStream_t s) {
    embed_lookup_q6k_soa_kernel<<<(n_embd + 127) / 128, 128, 0, s>>>(embd_soa, d_tok, out, n_embd, vocab_size, row_stride);
}
void launch_embed_lookup_q6k_soa_rmsnorm_q8_1(const uint8_t* embd_soa, const int32_t* d_tok, const float* w_next, uint16_t* out_bf16, BlockQ8_1* out_q8, int n_embd, int vocab_size, size_t row_stride, float eps, cudaStream_t s) {
    if (n_embd <= 0 || n_embd > 2048 || (n_embd & 31) != 0) {
        embed_lookup_q6k_soa_kernel<<<(n_embd + 127) / 128, 128, 0, s>>>(embd_soa, d_tok, out_bf16, n_embd, vocab_size, row_stride);
        fused_norm_res_rmsnorm_q8_1_kernel<false, false><<<1, 256, 0, s>>>(out_bf16, nullptr, nullptr, w_next, nullptr, out_q8, n_embd, eps);
        return;
    }
    embed_lookup_q6k_soa_rmsnorm_q8_1_kernel<<<1, 256, 0, s>>>(embd_soa, d_tok, w_next, out_bf16, out_q8, n_embd, vocab_size, row_stride, eps);
}
void launch_rmsnorm_f32w_q8_1(const uint16_t* x, const float* w, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s) {
    fused_norm_res_rmsnorm_q8_1_kernel<false, false><<<1, 256, 0, s>>>(x, nullptr, nullptr, w, nullptr, out_q8, n, eps);
}
void launch_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s) {
    if (n == 2048 && fused_norm_vec8_aligned16(a, b, nullptr, w, out_res)) {
        fused_norm_res_rmsnorm_q8_1_vec8_kernel<2048, false><<<1, 256, 0, s>>>(a, b, nullptr, w, out_res, out_q8, eps);
        return;
    }
    if (n == 1024 && fused_norm_vec8_aligned16(a, b, nullptr, w, out_res)) {
        fused_norm_res_rmsnorm_q8_1_vec8_kernel<1024, false><<<1, 128, 0, s>>>(a, b, nullptr, w, out_res, out_q8, eps);
        return;
    }
    fused_norm_res_rmsnorm_q8_1_kernel<true, false><<<1, 256, 0, s>>>(a, b, nullptr, w, out_res, out_q8, n, eps);
}
void launch_postnorm_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w_post, const float* w_next, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s) {
    if (n == 2048 && fused_norm_vec8_aligned16(a, b, w_post, w_next, out_res)) {
        fused_norm_res_rmsnorm_q8_1_vec8_kernel<2048, true><<<1, 256, 0, s>>>(a, b, w_post, w_next, out_res, out_q8, eps);
        return;
    }
    if (n == 1024 && fused_norm_vec8_aligned16(a, b, w_post, w_next, out_res)) {
        fused_norm_res_rmsnorm_q8_1_vec8_kernel<1024, true><<<1, 128, 0, s>>>(a, b, w_post, w_next, out_res, out_q8, eps);
        return;
    }
    fused_norm_res_rmsnorm_q8_1_kernel<true, true><<<1, 256, 0, s>>>(a, b, w_post, w_next, out_res, out_q8, n, eps);
}
void launch_shortconv_gated_q8_1_ring(const uint16_t* bcx, const float* w, float* st, BlockQ8_1* out_q8, const int32_t* d_pos, int H, int L, cudaStream_t s) {
    if (H <= 0 || (H & 31) != 0) return;
    if (L == 3) {
        shortconv_gated_q8_1_ring_fixed_kernel<3><<<H >> 5, 32, 0, s>>>(bcx, w, st, out_q8, d_pos, H);
        return;
    }
    if (L == 7) {
        shortconv_gated_q8_1_ring_fixed_kernel<7><<<H >> 5, 32, 0, s>>>(bcx, w, st, out_q8, d_pos, H);
        return;
    }
    shortconv_gated_q8_1_ring_kernel<<<H >> 5, 32, 0, s>>>(bcx, w, st, out_q8, d_pos, H, L);
}
void launch_qk_norm_rope_lut_kv(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, uint16_t* kc, uint16_t* vc, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, cudaStream_t s, int kv_cap, int kv_ring_mask) {
    const uintptr_t align_f16 = (reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                                 reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(qn) |
                                 reinterpret_cast<uintptr_t>(kn) | reinterpret_cast<uintptr_t>(kc) |
                                 reinterpret_cast<uintptr_t>(vc));
    if ((hd == 64 || hd == 128) && (align_f16 & 7u) == 0u && (reinterpret_cast<uintptr_t>(rope_lut) & 15u) == 0u) {
        if (hd == 128) qk_norm_rope_lut_kv_write_vec_kernel<128, false><<<n_q + n_kv, 32, 0, s>>>(q, k, v, qn, kn, rope_lut, kc, vc, nullptr, nullptr, d_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        else           qk_norm_rope_lut_kv_write_vec_kernel<64, false><<<n_q + n_kv, 32, 0, s>>>(q, k, v, qn, kn, rope_lut, kc, vc, nullptr, nullptr, d_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        return;
    }
    qk_norm_rope_lut_kv_write_kernel<false><<<n_q + n_kv, 32, 0, s>>>(q, k, v, qn, kn, rope_lut, kc, vc, nullptr, nullptr, d_pos, max_ctx, n_q, n_kv, hd, eps, kv_cap, kv_ring_mask);
}
void launch_qk_norm_rope_lut_kv_q8(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, int8_t* kc_q8, int8_t* vc_q8, uint16_t* k_scale, uint16_t* v_scale, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, cudaStream_t s, int kv_cap, int kv_ring_mask) {
    const uintptr_t align_q8 = (reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                                reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(qn) |
                                reinterpret_cast<uintptr_t>(kn) | reinterpret_cast<uintptr_t>(kc_q8) |
                                reinterpret_cast<uintptr_t>(vc_q8));
    if ((hd == 64 || hd == 128) && (align_q8 & 7u) == 0u && (reinterpret_cast<uintptr_t>(rope_lut) & 15u) == 0u) {
        if (hd == 128) qk_norm_rope_lut_kv_write_vec_kernel<128, true><<<n_q + n_kv, 32, 0, s>>>(q, k, v, qn, kn, rope_lut, kc_q8, vc_q8, k_scale, v_scale, d_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        else           qk_norm_rope_lut_kv_write_vec_kernel<64, true><<<n_q + n_kv, 32, 0, s>>>(q, k, v, qn, kn, rope_lut, kc_q8, vc_q8, k_scale, v_scale, d_pos, max_ctx, n_q, n_kv, eps, kv_cap, kv_ring_mask);
        return;
    }
    qk_norm_rope_lut_kv_write_kernel<true><<<n_q + n_kv, 32, 0, s>>>(q, k, v, qn, kn, rope_lut, kc_q8, vc_q8, k_scale, v_scale, d_pos, max_ctx, n_q, n_kv, hd, eps, kv_cap, kv_ring_mask);
}
void launch_gqa_splitk_f16_q8_1(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, float* part_acc, float* part_m, float* part_l, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_q8_q8_1(const uint16_t* q, const int8_t* kc_q8, const int8_t* vc_q8, const uint16_t* k_scale, const uint16_t* v_scale, float* part_acc, float* part_m, float* part_l, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s, int kv_cap = 0, int kv_ring_mask = 0);
void launch_gqa_splitk_fused_f16_q8_1(const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, uint16_t* kc, uint16_t* vc, float* part_acc, float* part_m, float* part_l, uint32_t* d_attn_done, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float eps, float scale, cudaStream_t s, int kv_cap, int kv_ring_mask) {
    if (max_ctx <= 0 || n_q <= 0 || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 || !d_attn_done) return;
    const uintptr_t align = (reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                             reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(qn) |
                             reinterpret_cast<uintptr_t>(kn) | reinterpret_cast<uintptr_t>(kc) |
                             reinterpret_cast<uintptr_t>(vc));
    const bool ring_safe = (kv_ring_mask == 0) || (swa_window > 0 && kv_cap > swa_window);
    const int G = n_q / n_kv;
    if (ring_safe && (align & 7u) == 0u && (reinterpret_cast<uintptr_t>(rope_lut) & 15u) == 0u &&
        ((hd == 64 && G == 2) || (hd == 128 && G == 4))) {
        const int launch_splits = (n_kv == 8) ? 14 : kMaxAttnSplits;
        if (hd == 64 && G == 2) {
            gqa_splitk_fused_fast_kernel<64, 2, false><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
                q, k, v, qn, kn, rope_lut, kc, vc, nullptr, nullptr, gate, out_q8,
                part_acc, part_m, part_l, d_attn_done, d_pos, max_ctx, n_q, n_kv, swa_window, eps, scale, kv_cap, kv_ring_mask);
        } else {
            gqa_splitk_fused_fast_kernel<128, 4, false><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
                q, k, v, qn, kn, rope_lut, kc, vc, nullptr, nullptr, gate, out_q8,
                part_acc, part_m, part_l, d_attn_done, d_pos, max_ctx, n_q, n_kv, swa_window, eps, scale, kv_cap, kv_ring_mask);
        }
        return;
    }
    launch_qk_norm_rope_lut_kv(const_cast<uint16_t*>(q), k, v, qn, kn, rope_lut, kc, vc, d_pos, max_ctx, n_q, n_kv, hd, eps, s, kv_cap, kv_ring_mask);
    launch_gqa_splitk_f16_q8_1(q, kc, vc, part_acc, part_m, part_l, gate, out_q8, d_pos, max_ctx, n_q, n_kv, hd, swa_window, scale, s, kv_cap, kv_ring_mask);
}
void launch_gqa_splitk_fused_q8_q8_1(const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, int8_t* kc_q8, int8_t* vc_q8, uint16_t* k_scale, uint16_t* v_scale, float* part_acc, float* part_m, float* part_l, uint32_t* d_attn_done, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float eps, float scale, cudaStream_t s, int kv_cap, int kv_ring_mask) {
    if (max_ctx <= 0 || n_q <= 0 || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 || !d_attn_done) return;
    const uintptr_t align = (reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                             reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(qn) |
                             reinterpret_cast<uintptr_t>(kn) | reinterpret_cast<uintptr_t>(kc_q8) |
                             reinterpret_cast<uintptr_t>(vc_q8));
    const bool ring_safe = (kv_ring_mask == 0) || (swa_window > 0 && kv_cap > swa_window);
    const int G = n_q / n_kv;
    if (ring_safe && (align & 7u) == 0u && (reinterpret_cast<uintptr_t>(rope_lut) & 15u) == 0u &&
        ((hd == 64 && G == 2) || (hd == 128 && G == 4))) {
        const int launch_splits = (n_kv == 8) ? 14 : kMaxAttnSplits;
        if (hd == 64 && G == 2) {
            gqa_splitk_fused_fast_kernel<64, 2, true><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
                q, k, v, qn, kn, rope_lut, kc_q8, vc_q8, k_scale, v_scale, gate, out_q8,
                part_acc, part_m, part_l, d_attn_done, d_pos, max_ctx, n_q, n_kv, swa_window, eps, scale, kv_cap, kv_ring_mask);
        } else {
            gqa_splitk_fused_fast_kernel<128, 4, true><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
                q, k, v, qn, kn, rope_lut, kc_q8, vc_q8, k_scale, v_scale, gate, out_q8,
                part_acc, part_m, part_l, d_attn_done, d_pos, max_ctx, n_q, n_kv, swa_window, eps, scale, kv_cap, kv_ring_mask);
        }
        return;
    }
    launch_qk_norm_rope_lut_kv_q8(const_cast<uint16_t*>(q), k, v, qn, kn, rope_lut, kc_q8, vc_q8, k_scale, v_scale, d_pos, max_ctx, n_q, n_kv, hd, eps, s, kv_cap, kv_ring_mask);
    launch_gqa_splitk_q8_q8_1(q, kc_q8, vc_q8, k_scale, v_scale, part_acc, part_m, part_l, gate, out_q8, d_pos, max_ctx, n_q, n_kv, hd, swa_window, scale, s, kv_cap, kv_ring_mask);
}
void launch_gqa_splitk_f16_q8_1(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, float* part_acc, float* part_m, float* part_l, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s, int kv_cap, int kv_ring_mask) {
    if (max_ctx <= 0 || n_q <= 0 || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 || hd <= 0 || hd > 128 || (hd & 31) != 0) return;
    const int launch_splits = (n_kv == 8) ? 14 : kMaxAttnSplits;
    const int stage2_threads = (hd >> 5) * 32;
    const bool kv_u2_aligned = (((reinterpret_cast<uintptr_t>(kc) | reinterpret_cast<uintptr_t>(vc)) & 7u) == 0u);
    const int G = n_q / n_kv;
    if (kv_u2_aligned && hd == 64 && G == 2) {
        gqa_splitk_f16_stage1_fast_kernel<64, 2, false><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
            q, kc, vc, nullptr, nullptr, gate, out_q8, part_acc, part_m, part_l, d_pos, max_ctx, n_q, n_kv, swa_window, scale, kv_cap, kv_ring_mask);
        gqa_splitk_f16_stage2_q8_1_kernel<true><<<n_q, stage2_threads, 0, s>>>(
            part_acc, part_m, part_l, gate, out_q8, d_pos, max_ctx, n_q, n_kv, hd, swa_window);
    } else if (kv_u2_aligned && hd == 128 && G == 4) {
        gqa_splitk_f16_stage1_fast_kernel<128, 4, false><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
            q, kc, vc, nullptr, nullptr, gate, out_q8, part_acc, part_m, part_l, d_pos, max_ctx, n_q, n_kv, swa_window, scale, kv_cap, kv_ring_mask);
        gqa_splitk_f16_stage2_q8_1_kernel<true><<<n_q, stage2_threads, 0, s>>>(
            part_acc, part_m, part_l, gate, out_q8, d_pos, max_ctx, n_q, n_kv, hd, swa_window);
    } else {
        gqa_splitk_f16_shared_stage1_kernel<false><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
            q, kc, vc, nullptr, nullptr, part_acc, part_m, part_l, d_pos, max_ctx, n_q, n_kv, hd, swa_window, scale, kv_cap, kv_ring_mask);
        gqa_splitk_f16_stage2_q8_1_kernel<false><<<n_q, stage2_threads, 0, s>>>(
            part_acc, part_m, part_l, gate, out_q8, d_pos, max_ctx, n_q, n_kv, hd, swa_window);
    }
}
void launch_gqa_splitk_q8_q8_1(const uint16_t* q, const int8_t* kc_q8, const int8_t* vc_q8, const uint16_t* k_scale, const uint16_t* v_scale, float* part_acc, float* part_m, float* part_l, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s, int kv_cap, int kv_ring_mask) {
    if (max_ctx <= 0 || n_q <= 0 || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 || hd <= 0 || hd > 128 || (hd & 31) != 0) return;
    const int launch_splits = (n_kv == 8) ? 14 : kMaxAttnSplits;
    const int stage2_threads = (hd >> 5) * 32;
    const bool kv_u1_aligned = (((reinterpret_cast<uintptr_t>(kc_q8) | reinterpret_cast<uintptr_t>(vc_q8)) & 3u) == 0u);
    const int G = n_q / n_kv;
    if (kv_u1_aligned && hd == 64 && G == 2) {
        gqa_splitk_f16_stage1_fast_kernel<64, 2, true><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
            q, kc_q8, vc_q8, k_scale, v_scale, gate, out_q8, part_acc, part_m, part_l, d_pos, max_ctx, n_q, n_kv, swa_window, scale, kv_cap, kv_ring_mask);
        gqa_splitk_f16_stage2_q8_1_kernel<true><<<n_q, stage2_threads, 0, s>>>(
            part_acc, part_m, part_l, gate, out_q8, d_pos, max_ctx, n_q, n_kv, hd, swa_window);
    } else if (kv_u1_aligned && hd == 128 && G == 4) {
        gqa_splitk_f16_stage1_fast_kernel<128, 4, true><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
            q, kc_q8, vc_q8, k_scale, v_scale, gate, out_q8, part_acc, part_m, part_l, d_pos, max_ctx, n_q, n_kv, swa_window, scale, kv_cap, kv_ring_mask);
        gqa_splitk_f16_stage2_q8_1_kernel<true><<<n_q, stage2_threads, 0, s>>>(
            part_acc, part_m, part_l, gate, out_q8, d_pos, max_ctx, n_q, n_kv, hd, swa_window);
    } else {
        gqa_splitk_f16_shared_stage1_kernel<true><<<dim3(n_kv, launch_splits), 256, 0, s>>>(
            q, kc_q8, vc_q8, k_scale, v_scale, part_acc, part_m, part_l, d_pos, max_ctx, n_q, n_kv, hd, swa_window, scale, kv_cap, kv_ring_mask);
        gqa_splitk_f16_stage2_q8_1_kernel<false><<<n_q, stage2_threads, 0, s>>>(
            part_acc, part_m, part_l, gate, out_q8, d_pos, max_ctx, n_q, n_kv, hd, swa_window);
    }
}
void launch_fused_qkv_gate_gemv(const BlockQ4_K* wq, const BlockQ4_K* wk, const void* wv, int wv_is_q6k_soa, const BlockQ4_K* wgate, const BlockQ8_1* xq, uint16_t* out_q, uint16_t* out_k, uint16_t* out_v, uint16_t* out_gate, int dim_q, int dim_kv, int dim_gate, int K, cudaStream_t s) {
    if (K <= 0 || K > 4096 || (K & 255) != 0) return;
    if (wv_is_q6k_soa && (reinterpret_cast<uintptr_t>(wv) & 15u) != 0u) return;
    const int total = dim_q + 2 * dim_kv + dim_gate;
    if (total <= 0) return;
    const int n_blocks = K >> 8;
    const int sms = ops_gpu_sm_count();
    if (n_blocks <= 4) {
        const int raw_gx = (total + 7) / 8;
        const int gx = (raw_gx < sms * 8) ? raw_gx : (sms * 8);
        fused_qkv_gate_gemv_kernel<0><<<gx, kGemvThreads, 0, s>>>(
            wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks);
    } else if (n_blocks <= 8) {
        const int raw_gx = (total + 3) / 4;
        const int gx = (raw_gx < sms * 8) ? raw_gx : (sms * 8);
        fused_qkv_gate_gemv_kernel<1><<<gx, kGemvThreads, 0, s>>>(
            wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks);
    } else {
        const int cap = sms * 6;
        const int raw_gx = (total + 3) / 4;
        const int gx = (raw_gx > cap) ? cap : raw_gx;
        fused_qkv_gate_gemv_kernel<2><<<gx, kGemvThreads, 0, s>>>(
            wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, n_blocks);
    }
}
void launch_q4k_swiglu_q8_1(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq, BlockQ8_1* out_q8, int M, int K, cudaStream_t s) {
    if (M <= 0 || (M & 31) != 0 || K <= 0 || K > 4096 || (K & 255) != 0) return;
    const int n_blocks = K >> 8;
    if (n_blocks <= 4) {
        gemv_q4k_swiglu_q8_1_k1024_reg_kernel<<<M >> 5, kGemvThreads, 0, s>>>(wg, wu, xq, out_q8, M, n_blocks);
    } else if (n_blocks <= 8) {
        const int n_ctas = M >> 5;
        const int sms = ops_gpu_sm_count();
        if (n_ctas > sms * 8 && n_ctas <= sms * 16) {
            gemv_q4k_swiglu_q8_1_k2048_reg64_kernel<<<n_ctas, 64, 0, s>>>(wg, wu, xq, out_q8, M, n_blocks);
        } else {
            gemv_q4k_swiglu_q8_1_k2048_reg_kernel<<<n_ctas, kGemvThreads, 0, s>>>(wg, wu, xq, out_q8, M, n_blocks);
        }
    } else {
        gemv_q4k_swiglu_q8_1_kernel<<<M >> 5, kGemvThreads, 0, s>>>(wg, wu, xq, out_q8, M, n_blocks);
    }
}
void launch_silu_mul_bf16(uint16_t* up_dst, const uint16_t* gate, int n, cudaStream_t s) {
    silu_mul_bf16_kernel<<<(n + 127) / 128, 128, 0, s>>>(up_dst, gate, n);
}
void launch_argmax_stage2(const float* part_val, const int32_t* part_idx, int32_t* out_tok, int32_t* d_pos, int32_t* d_tok_in_chain, int32_t* d_gen_ring, int32_t* d_gen_idx, int gen_ring_cap, int n_parts, cudaStream_t s) {
    argmax_stage2_kernel<<<1, 32, 0, s>>>(part_val, part_idx, out_tok, d_pos, d_tok_in_chain, d_gen_ring, d_gen_idx, gen_ring_cap, n_parts);
}

} /* namespace ult::runtime::ops */
