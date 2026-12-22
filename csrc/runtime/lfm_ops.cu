#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_types.h"
#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ult::runtime::ops {

namespace {

constexpr int kGemvThreads    = 128; /* 4 warps/CTA */
constexpr int kQ8SmemMaxBlks  = 128; /* <= 4096 input features */
constexpr int kMaxAttnSplits  = 8;

struct __align__(16) SmemQ8 {
    int32_t qs[8];
    float   d;
    float   s;
};

__device__ __forceinline__ void stage_q8_smem(
    const BlockQ8_1* __restrict__ src,
    SmemQ8*          __restrict__ dst,
    int                           n_q8,
    int                           tid
) {
    for (int i = tid; i < n_q8; i += kGemvThreads) {
        const int32_t* s32 = reinterpret_cast<const int32_t*>(src[i].qs);
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[i].qs[k] = __ldg(s32 + k);
        dst[i].d = ult::f16_to_f32(__ldg(&src[i].d_f16));
        dst[i].s = ult::f16_to_f32(__ldg(&src[i].s_f16));
    }
}

__device__ __forceinline__ float q4k_row_dot_smem(
    const BlockQ4_K* __restrict__ row_w,
    const SmemQ8*                 s_q8,
    int                           n_blocks,
    int                           lane
) {
    float acc = 0.0f;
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
            const float sc0 = static_cast<float>((dp >> sh0) & 0xFFu);
            const float sc1 = static_cast<float>((dp >> (sh0 + 8)) & 0xFFu);
            const float mn0 = static_cast<float>((mp >> sh0) & 0xFFu);
            const float mn1 = static_cast<float>((mp >> (sh0 + 8)) & 0xFFu);
            const uint4 v = ult::quant::ldg_u4_exact(blk->qs + c * 32 + half * 16);
            const int i0 = (b << 3) + (2 * c + 0);
            const int i1 = (b << 3) + (2 * c + 1);
            const int xo = half * 4;
            int32_t dt0 = 0, dt1 = 0;
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v.x & 0x0F0F0F0Fu), s_q8[i0].qs[xo + 0], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v.x >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[xo + 0], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v.y & 0x0F0F0F0Fu), s_q8[i0].qs[xo + 1], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v.y >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[xo + 1], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v.z & 0x0F0F0F0Fu), s_q8[i0].qs[xo + 2], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v.z >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[xo + 2], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v.w & 0x0F0F0F0Fu), s_q8[i0].qs[xo + 3], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v.w >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[xo + 3], dt1);
            acc = d * fmaf(sc0 * s_q8[i0].d, static_cast<float>(dt0),
                           sc1 * s_q8[i1].d * static_cast<float>(dt1));
            if (half == 0) {
                acc = fmaf(-dmin, fmaf(mn0, s_q8[i0].s, mn1 * s_q8[i1].s), acc);
            }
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
            const float sc0 = static_cast<float>((dp >> sh0) & 0xFFu);
            const float sc1 = static_cast<float>((dp >> (sh0 + 8)) & 0xFFu);
            const float mn0 = static_cast<float>((mp >> sh0) & 0xFFu);
            const float mn1 = static_cast<float>((mp >> (sh0 + 8)) & 0xFFu);
            const uint4 v0 = ult::quant::ldg_u4_exact(blk->qs + c * 32);
            const uint4 v1 = ult::quant::ldg_u4_exact(blk->qs + c * 32 + 16);
            const int i0 = (b << 3) + (2 * c + 0);
            const int i1 = (b << 3) + (2 * c + 1);
            int32_t dt0 = 0, dt1 = 0;
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), s_q8[i0].qs[0], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[0], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), s_q8[i0].qs[1], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[1], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), s_q8[i0].qs[2], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[2], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), s_q8[i0].qs[3], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[3], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), s_q8[i0].qs[4], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[4], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), s_q8[i0].qs[5], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[5], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), s_q8[i0].qs[6], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[6], dt1);
            dt0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), s_q8[i0].qs[7], dt0);
            dt1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), s_q8[i1].qs[7], dt1);
            const float sum_d = fmaf(sc0 * s_q8[i0].d, static_cast<float>(dt0),
                                     sc1 * s_q8[i1].d * static_cast<float>(dt1));
            const float sum_m = fmaf(mn0, s_q8[i0].s, mn1 * s_q8[i1].s);
            acc = fmaf(d, sum_d, fmaf(-dmin, sum_m, acc));
        }
    }
    return ult::warp_reduce_sum(acc);
}

__device__ __forceinline__ float q6k_soa_row_dot_smem(
    const uint8_t* __restrict__ row_ptr,
    const SmemQ8*               s_q8,
    int                         n_blocks,
    int                         lane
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
            const int xo = sub * 4 + hi8 * 2;
            const uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + bo));
            const uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + 32 + bo));
            const uint2 qh  = __ldg(reinterpret_cast<const uint2*>(qh_row + b * 64 + n * 32 + bo));
            const int qb = (b << 3) + n * 4;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            uint32_t l0 = ql0.x, l1 = ql1.x, h0 = qh.x;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[qb + 0].qs[xo], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[qb + 1].qs[xo], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[qb + 2].qs[xo], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[qb + 3].qs[xo], d3);
            l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[qb + 0].qs[xo + 1], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[qb + 1].qs[xo + 1], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[qb + 2].qs[xo + 1], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[qb + 3].qs[xo + 1], d3);
            const int8_t* sc = sc_row + b * 16 + n * 8 + sub;
            float ss = s_q8[qb + 0].d * static_cast<float>(static_cast<int32_t>(__ldg(sc + 0)) * d0);
            ss = fmaf(s_q8[qb + 1].d, static_cast<float>(static_cast<int32_t>(__ldg(sc + 2)) * d1), ss);
            ss = fmaf(s_q8[qb + 2].d, static_cast<float>(static_cast<int32_t>(__ldg(sc + 4)) * d2), ss);
            ss = fmaf(s_q8[qb + 3].d, static_cast<float>(static_cast<int32_t>(__ldg(sc + 6)) * d3), ss);
            acc = ult::f16_to_f32(__ldg(d_row + b)) * ss;
        }
    } else {
        const int b_lane = lane >> 2, n = (lane >> 1) & 1, sub = lane & 1;
        const int bo = sub * 16, xo = sub * 4;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + bo);
            const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + bo);
            const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64 + n * 32 + bo);
            const int qb = (b << 3) + n * 4;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            uint32_t l0, l1, h0;
            l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[qb + 0].qs[xo + 0], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[qb + 1].qs[xo + 0], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[qb + 2].qs[xo + 0], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[qb + 3].qs[xo + 0], d3);
            l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[qb + 0].qs[xo + 1], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[qb + 1].qs[xo + 1], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[qb + 2].qs[xo + 1], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[qb + 3].qs[xo + 1], d3);
            l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[qb + 0].qs[xo + 2], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[qb + 1].qs[xo + 2], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[qb + 2].qs[xo + 2], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[qb + 3].qs[xo + 2], d3);
            l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[qb + 0].qs[xo + 3], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[qb + 1].qs[xo + 3], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[qb + 2].qs[xo + 3], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[qb + 3].qs[xo + 3], d3);
            const int8_t* sc = sc_row + b * 16 + n * 8 + sub;
            float ss = s_q8[qb + 0].d * static_cast<float>(static_cast<int32_t>(__ldg(sc + 0)) * d0);
            ss = fmaf(s_q8[qb + 1].d, static_cast<float>(static_cast<int32_t>(__ldg(sc + 2)) * d1), ss);
            ss = fmaf(s_q8[qb + 2].d, static_cast<float>(static_cast<int32_t>(__ldg(sc + 4)) * d2), ss);
            ss = fmaf(s_q8[qb + 3].d, static_cast<float>(static_cast<int32_t>(__ldg(sc + 6)) * d3), ss);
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
    if constexpr (FusePostNorm) {
        float sqp = 0.0f;
        const bool vec_p = ((n_embd & 1) == 0) &&
                           ((reinterpret_cast<uintptr_t>(b_bf16) & 3u) == 0u);
        if (vec_p) {
            const uint32_t* b2 = reinterpret_cast<const uint32_t*>(b_bf16);
            const int n2 = n_embd >> 1;
            for (int i2 = tid; i2 < n2; i2 += 256) {
                const uint32_t pk = b2[i2];
                const float bv0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(pk & 0xFFFFu)));
                const float bv1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(pk >> 16)));
                if (n_embd <= 2048) { s_x[i2 * 2] = bv0; s_x[i2 * 2 + 1] = bv1; }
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
        for (int i2 = tid; i2 < n2; i2 += 256) {
            const uint32_t ap = a2[i2];
            float v0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(ap & 0xFFFFu)));
            float v1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(ap >> 16)));
            if constexpr (FuseResidual) {
                float bv0, bv1;
                if constexpr (FusePostNorm) {
                    const uint32_t bp = (n_embd <= 2048) ? 0u : b2[i2];
                    const float rb0 = (n_embd <= 2048) ? s_x[i2 * 2] : ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bp & 0xFFFFu)));
                    const float rb1 = (n_embd <= 2048) ? s_x[i2 * 2 + 1] : ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bp >> 16)));
                    bv0 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(rb0 * inv_post * ult::finite_or_zero(w_post_f32[i2 * 2]))));
                    bv1 = ult::finite_or_zero(ult::bf16_to_f32(ult::f32_to_bf16(rb1 * inv_post * ult::finite_or_zero(w_post_f32[i2 * 2 + 1]))));
                } else {
                    const uint32_t bp = b2[i2];
                    bv0 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bp & 0xFFFFu)));
                    bv1 = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(bp >> 16)));
                }
                v0 = ult::finite_or_zero(v0 + bv0);
                v1 = ult::finite_or_zero(v1 + bv1);
                const uint16_t vb0 = ult::f32_to_bf16(v0);
                const uint16_t vb1 = ult::f32_to_bf16(v1);
                o2[i2] = static_cast<uint32_t>(vb0) | (static_cast<uint32_t>(vb1) << 16);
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
                       * inv_post * ult::finite_or_zero(w_post_f32[i]))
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
        const float x = ult::finite_or_zero(h * inv_rms * ult::finite_or_zero(w_next_f32[idx]));
        ult::quant::warp_quantize_q8_1(x, lid, out_q8 + blk);
    }
}

/* 3. Coalesced [L-1, H] Ring-Buffer ShortConv + Fused BlockQ8_1 Quantization (1 launch!).
 * Reads all (L-1) history taps BEFORE writing cur_slot (proven in Formal.RopeLutAndRotation). */
__global__ __launch_bounds__(256, 4)
void shortconv_gated_q8_1_ring_kernel(
    const uint16_t* __restrict__ bcx,
    const float*    __restrict__ w_conv, /* [H, L] */
    float*          __restrict__ state,  /* [L-1, H] coalesced ring buffer */
    BlockQ8_1*      __restrict__ out_q8, /* [H / 32] */
    const int32_t*  __restrict__ d_pos,
    int                          H,
    int                          L
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int blk = static_cast<int>(blockIdx.x) * 8 + wid;
    const int i   = (blk << 5) + lid;
    if (L <= 0 || H <= 0 || (H & 31) != 0 || blk >= (H >> 5)) return;

    const float b_g = ult::bf16_to_f32(bcx[i]);
    const float c_g = ult::bf16_to_f32(bcx[H + i]);
    const float x_v = ult::bf16_to_f32(bcx[2 * H + i]);
    const float bx  = b_g * x_v;

    const int hist_len = L - 1;
    const float* wc = w_conv + static_cast<size_t>(i) * static_cast<size_t>(L);
    float acc = 0.0f;

    if (hist_len > 0) {
        const int pos = *d_pos;
        const int cur_slot = ((pos % hist_len) + hist_len) % hist_len;
        /* Read oldest -> newest history BEFORE overwriting cur_slot (oldest = cur_slot). */
        for (int k = 0; k < hist_len; ++k) {
            const int slot = (cur_slot + k) % hist_len;
            acc = fmaf(state[static_cast<size_t>(slot) * static_cast<size_t>(H) + i], wc[k], acc);
        }
        acc = fmaf(bx, wc[hist_len], acc);
        state[static_cast<size_t>(cur_slot) * static_cast<size_t>(H) + i] = bx;
    } else {
        acc = bx * wc[0];
    }

    ult::quant::warp_quantize_q8_1(c_g * acc, lid, out_q8 + blk);
}

/* 4. Per-head F32-weight RMSNorm + Precomputed NEOX RoPE LUT + FP16 KV write.
 * Zero powf(), zero __sincosf() at decode time! */
__global__ __launch_bounds__(32, 16)
void qk_norm_rope_lut_kv_write_kernel(
    uint16_t*       __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const float*    __restrict__ q_norm_w,
    const float*    __restrict__ k_norm_w,
    const float2*   __restrict__ rope_lut, /* [max_ctx, head_dim/2] (cos, sin) */
    uint16_t*       __restrict__ k_cache_f16,
    uint16_t*       __restrict__ v_cache_f16,
    const int32_t*  __restrict__ d_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          head_dim,
    float                        eps
) {
    if (head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) return;
    const int pos = *d_pos;
    if (pos < 0 || pos >= max_ctx) return;

    const int h    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int half = head_dim >> 1;
    const float2* cs_row = rope_lut + static_cast<size_t>(pos) * static_cast<size_t>(half);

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
        const uint16_t* kh = k_bf16 + kv * head_dim;
        const uint16_t* vh = v_bf16 + kv * head_dim;
        uint16_t* kd = k_cache_f16 + (static_cast<size_t>(pos) * n_kv + kv) * head_dim;
        uint16_t* vd = v_cache_f16 + (static_cast<size_t>(pos) * n_kv + kv) * head_dim;

        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += 32) {
            const float v = ult::bf16_to_f32(kh[i]);
            sq = fmaf(v, v, sq);
        }
        sq = ult::warp_reduce_sum(sq);
        const float inv = rsqrtf(sq / static_cast<float>(head_dim) + eps);
        for (int i = tid; i < half; i += 32) {
            const float x0 = ult::bf16_to_f32(kh[i]) * inv * k_norm_w[i];
            const float x1 = ult::bf16_to_f32(kh[i + half]) * inv * k_norm_w[i + half];
            const float2 cs = __ldg(cs_row + i);
            kd[i]        = ult::f32_to_f16(fmaf(x0, cs.x, -x1 * cs.y));
            kd[i + half] = ult::f32_to_f16(fmaf(x0, cs.y,  x1 * cs.x));
            vd[i]        = ult::f32_to_f16(ult::bf16_to_f32(vh[i]));
            vd[i + half] = ult::f32_to_f16(ult::bf16_to_f32(vh[i + half]));
        }
    }
}

/* 5. Split-KV FP16 GQA Decode Attention with SWA + Optional Attn-Gate + Fused Q8_1 Epilogue.
 * Stage 1: grid (n_q, kMaxAttnSplits), block 128 (4 warps). Dynamic active_splits from *d_pos.
 * Stage 2: grid (n_q, 1), block 128 (4 warps) combines splits via exact online-softmax max rescaling,
 *          applies sigmoid(attn_gate), and writes directly into BlockQ8_1 (eliminating quantize_q8_1!). */
__device__ __forceinline__ int choose_active_splits(int span) {
    if (span <= 64)  return 1;
    if (span <= 192) return 2;
    if (span <= 384) return 4;
    return kMaxAttnSplits;
}

__global__ __launch_bounds__(128, 6)
void gqa_splitk_f16_stage1_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    float*          __restrict__ part_acc, /* [n_q, kMaxAttnSplits, head_dim] */
    float*          __restrict__ part_m,   /* [n_q, kMaxAttnSplits] */
    float*          __restrict__ part_l,   /* [n_q, kMaxAttnSplits] */
    const int32_t*  __restrict__ d_pos,
    int                          max_ctx,
    int                          n_q,
    int                          n_kv,
    int                          head_dim,
    int                          swa_window,
    float                        scale
) {
    __shared__ float s_q[128];
    __shared__ float s_acc[4][128];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int qh  = static_cast<int>(blockIdx.x);
    const int sid = static_cast<int>(blockIdx.y);
    if (qh >= n_q || sid >= kMaxAttnSplits || n_kv <= 0 || n_q < n_kv || (n_q % n_kv) != 0 ||
        head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) return;

    const int pos = *d_pos;
    if (pos < 0 || pos >= max_ctx) {
        if (threadIdx.x == 0) {
            part_m[qh * kMaxAttnSplits + sid] = -FLT_MAX;
            part_l[qh * kMaxAttnSplits + sid] = 0.0f;
        }
        return;
    }
    const int seq_len = pos + 1;
    const int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const int span    = seq_len - t_start;
    const int active  = choose_active_splits(span);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;

    if (sid >= active) {
        if (tid == 0) {
            part_m[qh * kMaxAttnSplits + sid] = -FLT_MAX;
            part_l[qh * kMaxAttnSplits + sid] = 0.0f;
        }
        return;
    }

    const int chunk = (span + active - 1) / active;
    const int lo    = t_start + sid * chunk;
    const int hi    = min(lo + chunk, seq_len);
    if (lo >= hi) {
        if (tid == 0) {
            part_m[qh * kMaxAttnSplits + sid] = -FLT_MAX;
            part_l[qh * kMaxAttnSplits + sid] = 0.0f;
        }
        return;
    }

    for (int d = tid; d < head_dim; d += 128) {
        s_q[d] = ult::bf16_to_f32(q_bf16[qh * head_dim + d]) * scale;
    }
    __syncthreads();

    const int kvh = qh / (n_q / n_kv);
    const size_t kv_row_stride = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);
    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    if (head_dim == 64 || head_dim == 128) {
        /* Vectorized coalesced half2/uint2 path (64-bit/32-bit K/V loads, zero scalar stalls). */
        const int d_base = lid * 2;
        const float q0 = s_q[d_base + 0];
        const float q1 = s_q[d_base + 1];
        const float q2 = (head_dim == 128) ? s_q[64 + d_base + 0] : 0.0f;
        const float q3 = (head_dim == 128) ? s_q[64 + d_base + 1] : 0.0f;
        for (int t = lo + wid; t < hi; t += 4) {
            const size_t off = static_cast<size_t>(t) * kv_row_stride + static_cast<size_t>(kvh) * head_dim;
            const __half2* kp2 = reinterpret_cast<const __half2*>(k_cache_f16 + off);
            const __half2* vp2 = reinterpret_cast<const __half2*>(v_cache_f16 + off);
            const __half2 kh0 = __ldg(kp2 + lid);
            float dot = fmaf(q0, __low2float(kh0), q1 * __high2float(kh0));
            __half2 kh1{};
            if (head_dim == 128) {
                kh1 = __ldg(kp2 + 32 + lid);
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
        const int d0 = lid, d1 = lid + 32, d2 = lid + 64, d3 = lid + 96;
        for (int t = lo + wid; t < hi; t += 4) {
            const size_t off = static_cast<size_t>(t) * kv_row_stride + static_cast<size_t>(kvh) * head_dim;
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
        const int meta_idx = qh * kMaxAttnSplits + sid;
        if (lid == 0) {
            part_m[meta_idx] = gm;
            part_l[meta_idx] = gl;
        }
        float* dst = part_acc + static_cast<size_t>(meta_idx) * static_cast<size_t>(head_dim);
        for (int d = lid; d < head_dim; d += 32) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) v = fmaf(s_acc[w][d], sc[w], v);
            dst[d] = v;
        }
    }
}

__global__ __launch_bounds__(128, 6)
void gqa_splitk_f16_stage2_q8_1_kernel(
    const float*    __restrict__ part_acc,
    const float*    __restrict__ part_m,
    const float*    __restrict__ part_l,
    const uint16_t* __restrict__ attn_gate_bf16, /* optional [n_q] (LFM3) */
    BlockQ8_1*      __restrict__ out_q8,         /* [n_q * head_dim / 32] */
    int                          n_q,
    int                          head_dim
) {
    const int qh  = static_cast<int>(blockIdx.x);
    if (qh >= n_q || head_dim <= 0 || head_dim > 128 || (head_dim & 31) != 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int n_q8_head = head_dim >> 5; /* 2 (hd=64) or 4 (hd=128) */
    if (wid >= n_q8_head) return;

    const int base = qh * kMaxAttnSplits;
    float gm = -FLT_MAX;
#pragma unroll
    for (int s = 0; s < kMaxAttnSplits; ++s) {
        if (part_l[base + s] > 0.0f) gm = fmaxf(gm, part_m[base + s]);
    }
    float gl = 0.0f;
    float sc[kMaxAttnSplits];
#pragma unroll
    for (int s = 0; s < kMaxAttnSplits; ++s) {
        const float ls = part_l[base + s];
        sc[s] = (ls > 0.0f) ? __expf(part_m[base + s] - gm) : 0.0f;
        gl += ls * sc[s];
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    float gate = 1.0f;
    if (attn_gate_bf16 != nullptr) {
        const float gv = ult::bf16_to_f32(attn_gate_bf16[qh]);
        gate = 1.0f / (1.0f + __expf(-gv));
    }
    const float mult = inv_l * gate;

    const int d = (wid << 5) + lid;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < kMaxAttnSplits; ++s) {
        if (part_l[base + s] > 0.0f) {
            v = fmaf(part_acc[static_cast<size_t>(base + s) * head_dim + d], sc[s], v);
        }
    }
    ult::quant::warp_quantize_q8_1(v * mult, lid, out_q8 + qh * n_q8_head + wid);
}

/* 6. Fused Multi-Matrix Q + K + V (+ Gate) GEMV in 1 launch!
 * Shares a single SMEM BlockQ8_1 load across all 3-4 projections and eliminates
 * 11x 4-CTA wgate SM starvation on LFM3. Supports mixed Q4_K / Q6_K_SoA V weights! */
__global__ __launch_bounds__(kGemvThreads, 6)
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
    __shared__ SmemQ8 s_q8[kQ8SmemMaxBlks];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g_row   = static_cast<int>(blockIdx.x) * 4 + warp_id;

    stage_q8_smem(activations, s_q8, n_blocks << 3, tid);
    __syncthreads();

    const int k_end = dim_q + dim_kv;
    const int v_end = k_end + dim_kv;
    const int t_end = v_end + dim_gate;
    if (g_row >= t_end) return;

    float val = 0.0f;
    uint16_t* dst = nullptr;
    if (g_row < dim_q) {
        val = q4k_row_dot_smem(wq + static_cast<size_t>(g_row) * n_blocks, s_q8, n_blocks, lane);
        dst = out_q + g_row;
    } else if (g_row < k_end) {
        const int r = g_row - dim_q;
        val = q4k_row_dot_smem(wk + static_cast<size_t>(r) * n_blocks, s_q8, n_blocks, lane);
        dst = out_k + r;
    } else if (g_row < v_end) {
        const int r = g_row - k_end;
        if (wv_is_q6k_soa) {
            const size_t stride = (static_cast<size_t>(n_blocks) * 210u + 15u) & ~static_cast<size_t>(15u);
            val = q6k_soa_row_dot_smem(static_cast<const uint8_t*>(wv) + static_cast<size_t>(r) * stride,
                                       s_q8, n_blocks, lane);
        } else {
            val = q4k_row_dot_smem(static_cast<const BlockQ4_K*>(wv) + static_cast<size_t>(r) * n_blocks,
                                   s_q8, n_blocks, lane);
        }
        dst = out_v + r;
    } else {
        const int r = g_row - v_end;
        val = q4k_row_dot_smem(wgate + static_cast<size_t>(r) * n_blocks, s_q8, n_blocks, lane);
        dst = out_gate + r;
    }
    if (lane == 0) *dst = ult::f32_to_bf16(val);
}

/* 7. Fused Q4_K Gate + Up + SwiGLU -> Direct BlockQ8_1 (1 CTA = 32 output rows = 1 BlockQ8_1!).
 * Stages BlockQ8_1 ONCE in SMEM, uses 128-bit ldg_u4 + K=1024 full-warp path, eliminates
 * d_ff_ BF16 HBM round-trip AND 16 (LFM2) / 24 (LFM3) quantize_q8_1 kernel launches! */
__global__ __launch_bounds__(kGemvThreads, 4)
void gemv_q4k_swiglu_q8_1_kernel(
    const BlockQ4_K* __restrict__ w_gate,
    const BlockQ4_K* __restrict__ w_up,
    const BlockQ8_1* __restrict__ activations,
    BlockQ8_1*       __restrict__ out_q8,
    int                           out_features,
    int                           n_blocks
) {
    __shared__ SmemQ8 s_q8[kQ8SmemMaxBlks];
    __shared__ float  s_out[32];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int blk  = static_cast<int>(blockIdx.x);
    const int base_row = blk << 5;

    stage_q8_smem(activations, s_q8, n_blocks << 3, tid);
    __syncthreads();

    /* Each of 4 warps computes 8 contiguous rows sequentially -> low register pressure, STACK:0. */
#pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
        const int local_r = wid * 8 + iter;
        const int row     = base_row + local_r;
        if (row < out_features) {
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
            const float ga = q4k_row_dot_smem(w_gate + off, s_q8, n_blocks, lane);
            const float ua = q4k_row_dot_smem(w_up + off,   s_q8, n_blocks, lane);
            if (lane == 0) {
                /* Round through BF16 to keep bit-for-bit parity with legacy SwiGLU->BF16->Q8_1! */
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

/* Stage-2 Argmax reducing 128 partials (4 per lane in 1 warp) + optional GPU token chaining. */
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

} /* namespace */

void launch_embed_lookup_q6k_soa(const uint8_t* embd_soa, const int32_t* d_tok, uint16_t* out, int n_embd, int vocab_size, size_t row_stride, cudaStream_t s) {
    embed_lookup_q6k_soa_kernel<<<(n_embd + 127) / 128, 128, 0, s>>>(embd_soa, d_tok, out, n_embd, vocab_size, row_stride);
}
void launch_rmsnorm_f32w_q8_1(const uint16_t* x, const float* w, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s) {
    fused_norm_res_rmsnorm_q8_1_kernel<false, false><<<1, 256, 0, s>>>(x, nullptr, nullptr, w, nullptr, out_q8, n, eps);
}
void launch_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s) {
    fused_norm_res_rmsnorm_q8_1_kernel<true, false><<<1, 256, 0, s>>>(a, b, nullptr, w, out_res, out_q8, n, eps);
}
void launch_postnorm_res_rmsnorm_f32w_q8_1(const uint16_t* a, const uint16_t* b, const float* w_post, const float* w_next, uint16_t* out_res, BlockQ8_1* out_q8, int n, float eps, cudaStream_t s) {
    fused_norm_res_rmsnorm_q8_1_kernel<true, true><<<1, 256, 0, s>>>(a, b, w_post, w_next, out_res, out_q8, n, eps);
}
void launch_shortconv_gated_q8_1_ring(const uint16_t* bcx, const float* w, float* st, BlockQ8_1* out_q8, const int32_t* d_pos, int H, int L, cudaStream_t s) {
    shortconv_gated_q8_1_ring_kernel<<<(H + 255) / 256, 256, 0, s>>>(bcx, w, st, out_q8, d_pos, H, L);
}
void launch_qk_norm_rope_lut_kv(uint16_t* q, const uint16_t* k, const uint16_t* v, const float* qn, const float* kn, const float2* rope_lut, uint16_t* kc, uint16_t* vc, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, float eps, cudaStream_t s) {
    qk_norm_rope_lut_kv_write_kernel<<<n_q + n_kv, 32, 0, s>>>(q, k, v, qn, kn, rope_lut, kc, vc, d_pos, max_ctx, n_q, n_kv, hd, eps);
}
void launch_gqa_splitk_f16_q8_1(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, float* part_acc, float* part_m, float* part_l, const uint16_t* gate, BlockQ8_1* out_q8, const int32_t* d_pos, int max_ctx, int n_q, int n_kv, int hd, int swa_window, float scale, cudaStream_t s) {
    if (max_ctx <= 0 || n_q <= 0 || n_kv <= 0 || hd <= 0 || hd > 128 || (hd & 31) != 0) return;
    gqa_splitk_f16_stage1_kernel<<<dim3(n_q, kMaxAttnSplits), 128, 0, s>>>(q, kc, vc, part_acc, part_m, part_l, d_pos, max_ctx, n_q, n_kv, hd, swa_window, scale);
    gqa_splitk_f16_stage2_q8_1_kernel<<<n_q, 128, 0, s>>>(part_acc, part_m, part_l, gate, out_q8, n_q, hd);
}
void launch_fused_qkv_gate_gemv(const BlockQ4_K* wq, const BlockQ4_K* wk, const void* wv, int wv_is_q6k_soa, const BlockQ4_K* wgate, const BlockQ8_1* xq, uint16_t* out_q, uint16_t* out_k, uint16_t* out_v, uint16_t* out_gate, int dim_q, int dim_kv, int dim_gate, int K, cudaStream_t s) {
    if (K <= 0 || K > 4096 || (K & 255) != 0) return;
    if (wv_is_q6k_soa && (reinterpret_cast<uintptr_t>(wv) & 15u) != 0u) return;
    const int total = dim_q + 2 * dim_kv + dim_gate;
    if (total <= 0) return;
    fused_qkv_gate_gemv_kernel<<<(total + 3) / 4, kGemvThreads, 0, s>>>(
        wq, wk, wv, wv_is_q6k_soa, wgate, xq, out_q, out_k, out_v, out_gate, dim_q, dim_kv, dim_gate, K >> 8);
}
void launch_q4k_swiglu_q8_1(const BlockQ4_K* wg, const BlockQ4_K* wu, const BlockQ8_1* xq, BlockQ8_1* out_q8, int M, int K, cudaStream_t s) {
    if (M <= 0 || (M & 31) != 0 || K <= 0 || K > 4096 || (K & 255) != 0) return;
    gemv_q4k_swiglu_q8_1_kernel<<<M >> 5, kGemvThreads, 0, s>>>(wg, wu, xq, out_q8, M, K >> 8);
}
void launch_silu_mul_bf16(uint16_t* up_dst, const uint16_t* gate, int n, cudaStream_t s) {
    silu_mul_bf16_kernel<<<(n + 127) / 128, 128, 0, s>>>(up_dst, gate, n);
}
void launch_argmax_stage2(const float* part_val, const int32_t* part_idx, int32_t* out_tok, int32_t* d_pos, int32_t* d_tok_in_chain, int32_t* d_gen_ring, int32_t* d_gen_idx, int gen_ring_cap, int n_parts, cudaStream_t s) {
    argmax_stage2_kernel<<<1, 32, 0, s>>>(part_val, part_idx, out_tok, d_pos, d_tok_in_chain, d_gen_ring, d_gen_idx, gen_ring_cap, n_parts);
}

} /* namespace ult::runtime::ops */
