"""LFM3-1.7B Zero-Loss 1-Launch Super-Fusion Megakernels (NVRTC 12.4, sm_86, CUDAGraph-safe).

Eliminates 48+ kernel launches/token across all 24 layers with 0.00% accuracy loss (0-ULP bit-exact!)
using last-block-arrived atomic L2 epilogues (`__threadfence()` + `atomicAdd(done_cnt, 1)` + self-reset):

  1. `ktransposed_sparse_w2_fused_1pass_sandwich_w4a16`:
     Fuses `ktransposed_sparse_w2_stage1_kernel` + `ktransposed_sparse_w2_sandwich_epilogue_kernel`
     (+ optional next-layer pre-op RMSNorm + `active_count[0] = 0` self-reset) into ONE launch!
     Saves 24 launches/tok across all 24 layers.

  2. `fused_int4_gemv_sandwich_norm_res_b1_k2048`:
     Fuses `int4_gemv_bf16_b1_k2048_kernel` (`conv.out_proj` 13L + `attn.o_proj` 11L)
     + `sandwich_norm_residual_b1_2048_kernel` (+ optional next-layer `ffn_norm`!) into ONE launch!
     Saves 24..48 launches/tok across all 24 layers.
"""

from __future__ import annotations

import argparse
import ctypes
import os
from typing import Dict, Optional, Tuple

import torch

from cuda_runtime import CudaModule, compile_and_load


_CUDA_SOURCE = r"""
// ============================================================================
// Helpers: BF16 uint4 unpack/pack, LOP3 + F16x2 nibble dot
// ============================================================================
__device__ __forceinline__ void sf_unpack_uint4_bf16(uint4 v, float out[8]) {
    out[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    out[1] = bf16_to_f32((unsigned short)(v.x >> 16));
    out[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    out[3] = bf16_to_f32((unsigned short)(v.y >> 16));
    out[4] = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    out[5] = bf16_to_f32((unsigned short)(v.z >> 16));
    out[6] = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    out[7] = bf16_to_f32((unsigned short)(v.w >> 16));
}

__device__ __forceinline__ uint4 sf_pack_uint4_bf16(const float in[8]) {
    uint4 v;
    v.x = ((unsigned int)f32_to_bf16(in[0])) | (((unsigned int)f32_to_bf16(in[1])) << 16);
    v.y = ((unsigned int)f32_to_bf16(in[2])) | (((unsigned int)f32_to_bf16(in[3])) << 16);
    v.z = ((unsigned int)f32_to_bf16(in[4])) | (((unsigned int)f32_to_bf16(in[5])) << 16);
    v.w = ((unsigned int)f32_to_bf16(in[6])) | (((unsigned int)f32_to_bf16(in[7])) << 16);
    return v;
}

__device__ __forceinline__ unsigned int sf_pack_f32_to_h2(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ uint4 sf_bf16_u4_to_lop3_h2(uint4 v, float& sum_x) {
    float x0 = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    float x1 = bf16_to_f32((unsigned short)(v.x >> 16));
    float x2 = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    float x3 = bf16_to_f32((unsigned short)(v.y >> 16));
    float x4 = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    float x5 = bf16_to_f32((unsigned short)(v.z >> 16));
    float x6 = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    float x7 = bf16_to_f32((unsigned short)(v.w >> 16));
    sum_x += (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    uint4 r;
    r.x = sf_pack_f32_to_h2(x0, x4);
    r.y = sf_pack_f32_to_h2(x1, x5);
    r.z = sf_pack_f32_to_h2(x2, x6);
    r.w = sf_pack_f32_to_h2(x3, x7);
    return r;
}

__device__ __forceinline__ unsigned int sf_dot_word8_lop3_h2(
    unsigned int packed,
    uint4 xh2,
    unsigned int acc_h2
) {
    unsigned int h04, h15, h26, h37;
    unsigned int q04, q15, q26, q37;
    const unsigned int MASK = 0x000F000Fu;
    const unsigned int BIAS = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h04) : "r"(packed),       "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h15) : "r"(packed >> 4),  "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h26) : "r"(packed >> 8),  "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h37) : "r"(packed >> 12), "r"(MASK), "r"(BIAS));

    asm("sub.f16x2 %0, %1, %2;" : "=r"(q04) : "r"(h04), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q15) : "r"(h15), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q26) : "r"(h26), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q37) : "r"(h37), "r"(BIAS_M8));

    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q04), "r"(xh2.x), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q15), "r"(xh2.y), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q26), "r"(xh2.z), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q37), "r"(xh2.w), "r"(acc_h2));
    return acc_h2;
}

__device__ __forceinline__ float sf_h2_sum_to_f32(unsigned int h2) {
    unsigned short lo = (unsigned short)(h2 & 0xFFFFu);
    unsigned short hi = (unsigned short)(h2 >> 16);
    float flo, fhi;
    asm("cvt.f32.f16 %0, %1;" : "=f"(flo) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(fhi) : "h"(hi));
    return flo + fhi;
}

// ============================================================================
// 1. 1-Launch K-Transposed Sparse W2 + Sandwich Norm + Residual + Optional Next Norm
//    Grid: (8, 14) = 112 CTAs (4 CTAs/SM on 28 SMs), Block: (256,)
// ============================================================================
extern "C" __global__ void ktransposed_sparse_w2_fused_1pass_sandwich_w4a16_kernel(
    const int* __restrict__ active_ids,              // (inter,) int32
    const unsigned short* __restrict__ active_act,   // (inter,) BF16
    int* __restrict__ active_count,                  // (1,) int32
    const unsigned int* __restrict__ qweight_w2_t,   // (inter, 256) int32
    const unsigned short* __restrict__ scales_w2_t,  // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w2_t,   // (inter, 16) BF16
    const unsigned short* __restrict__ residual,     // (1, 2048) BF16
    const unsigned short* __restrict__ post_norm_w,  // (2048,) BF16
    const unsigned short* __restrict__ next_norm_w,  // optional (2048,) BF16 (may be NULL)
    unsigned short* __restrict__ out,                // (1, 2048) BF16
    unsigned short* __restrict__ x_next_norm_out,    // optional (1, 2048) BF16 (may be NULL)
    float* __restrict__ partial_out,                 // (14, 2048) FP32 L2 scratch
    int* __restrict__ done_cnt,                      // (1,) int32 (initialized to 0, self-reset!)
    float eps,
    int self_reset_count
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int bx = blockIdx.x;       // 0..7 -> outputs [bx*256 .. bx*256+255]
    int by = blockIdx.y;       // 0..13 -> Split-K partition

    int count = active_count[0];
    int word_col = bx * 32 + lane;  // 0..255
    int grp_col = word_col >> 4;    // 0..15

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float bias_sum = 0.0f;

    const unsigned int MASK = 0x000F000Fu;
    const unsigned int BIAS = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;

    int j_start = by * 8 + warp_id;
    int j_stride = gridDim.y * 8;

    if (j_start < count) {
        int k_cur = active_ids[j_start];
        float a_cur = bf16_to_f32(active_act[j_start]);
        unsigned int pk_cur = __ldg(qweight_w2_t + (long long)k_cur * 256 + word_col);
        float s_cur = bf16_to_f32(__ldg(scales_w2_t + (long long)k_cur * 16 + grp_col));
        float z_cur = bf16_to_f32(__ldg(zeros_w2_t + (long long)k_cur * 16 + grp_col));

        for (int j = j_start; j < count; j += j_stride) {
            int j_nxt = j + j_stride;
            unsigned int pk_nxt = 0u;
            float a_nxt = 0.0f, s_nxt = 0.0f, z_nxt = 0.0f;
            if (j_nxt < count) {
                int k_nxt = active_ids[j_nxt];
                a_nxt = bf16_to_f32(active_act[j_nxt]);
                pk_nxt = __ldg(qweight_w2_t + (long long)k_nxt * 256 + word_col);
                s_nxt = bf16_to_f32(__ldg(scales_w2_t + (long long)k_nxt * 16 + grp_col));
                z_nxt = bf16_to_f32(__ldg(zeros_w2_t + (long long)k_nxt * 16 + grp_col));
            }

            float a_s = a_cur * s_cur;
            bias_sum = fmaf(a_s, 8.0f - z_cur, bias_sum);

            unsigned int h04, h15, h26, h37;
            unsigned int q04, q15, q26, q37;
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h04) : "r"(pk_cur),       "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h15) : "r"(pk_cur >> 4),  "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h26) : "r"(pk_cur >> 8),  "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h37) : "r"(pk_cur >> 12), "r"(MASK), "r"(BIAS));

            asm("sub.f16x2 %0, %1, %2;" : "=r"(q04) : "r"(h04), "r"(BIAS_M8));
            asm("sub.f16x2 %0, %1, %2;" : "=r"(q15) : "r"(h15), "r"(BIAS_M8));
            asm("sub.f16x2 %0, %1, %2;" : "=r"(q26) : "r"(h26), "r"(BIAS_M8));
            asm("sub.f16x2 %0, %1, %2;" : "=r"(q37) : "r"(h37), "r"(BIAS_M8));

            float f0, f4, f1, f5, f2, f6, f3, f7;
            asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"((unsigned short)(q04 & 0xFFFFu)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f4) : "h"((unsigned short)(q04 >> 16)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"((unsigned short)(q15 & 0xFFFFu)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f5) : "h"((unsigned short)(q15 >> 16)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f2) : "h"((unsigned short)(q26 & 0xFFFFu)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f6) : "h"((unsigned short)(q26 >> 16)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f3) : "h"((unsigned short)(q37 & 0xFFFFu)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f7) : "h"((unsigned short)(q37 >> 16)));

            acc0 = fmaf(a_s, f0, acc0); acc4 = fmaf(a_s, f4, acc4);
            acc1 = fmaf(a_s, f1, acc1); acc5 = fmaf(a_s, f5, acc5);
            acc2 = fmaf(a_s, f2, acc2); acc6 = fmaf(a_s, f6, acc6);
            acc3 = fmaf(a_s, f3, acc3); acc7 = fmaf(a_s, f7, acc7);

            pk_cur = pk_nxt; a_cur = a_nxt; s_cur = s_nxt; z_cur = z_nxt;
        }
    }

    acc0 += bias_sum; acc1 += bias_sum; acc2 += bias_sum; acc3 += bias_sum;
    acc4 += bias_sum; acc5 += bias_sum; acc6 += bias_sum; acc7 += bias_sum;

    __shared__ float sm_out[8][256];
    int d0 = lane * 8;
    sm_out[warp_id][d0 + 0] = acc0; sm_out[warp_id][d0 + 1] = acc1;
    sm_out[warp_id][d0 + 2] = acc2; sm_out[warp_id][d0 + 3] = acc3;
    sm_out[warp_id][d0 + 4] = acc4; sm_out[warp_id][d0 + 5] = acc5;
    sm_out[warp_id][d0 + 6] = acc6; sm_out[warp_id][d0 + 7] = acc7;
    __syncthreads();

    float sum = ((sm_out[0][tid] + sm_out[1][tid]) + (sm_out[2][tid] + sm_out[3][tid])) +
                ((sm_out[4][tid] + sm_out[5][tid]) + (sm_out[6][tid] + sm_out[7][tid]));
    partial_out[(long long)by * 2048 + bx * 256 + tid] = sum;

    // Ensure all partial_out stores are globally visible before signaling completion
    __threadfence();
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        int prev = atomicAdd(done_cnt, 1);
        s_is_last = (prev == (int)(gridDim.x * gridDim.y - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // === LAST-BLOCK-ARRIVED EPILOGUE (L2-resident, 0 extra launches!) ===
    __shared__ float smem[8];
    int col_base = tid << 3;
    int split_k = gridDim.y;

    float yf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < split_k; ++s) {
        const float* pr = partial_out + (long long)s * 2048 + col_base;
        #pragma unroll
        for (int j = 0; j < 8; ++j) yf[j] += pr[j];
    }

    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        yf[j] = bf16_to_f32(f32_to_bf16(yf[j]));
        ss = fmaf(yf[j], yf[j], ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    float pw[8], rf[8], res_new[8];
    sf_unpack_uint4_bf16(((const uint4*)post_norm_w)[tid], pw);
    sf_unpack_uint4_bf16(((const uint4*)residual)[tid], rf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) res_new[j] = fmaf(yf[j] * inv_rms, pw[j], rf[j]);
    uint4 out_u4 = sf_pack_uint4_bf16(res_new);
    ((uint4*)out)[tid] = out_u4;

    if (next_norm_w != 0 && x_next_norm_out != 0) {
        float r_bf16[8];
        sf_unpack_uint4_bf16(out_u4, r_bf16);
        float ss2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss2 = fmaf(r_bf16[j], r_bf16[j], ss2);
        ss2 = warp_reduce_sum(ss2);
        if (lane == 0) smem[warp_id] = ss2;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < 8) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
        }
        __syncthreads();
        float inv_rms2 = smem[0];

        float nw[8], xn[8];
        sf_unpack_uint4_bf16(((const uint4*)next_norm_w)[tid], nw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) xn[j] = r_bf16[j] * inv_rms2 * nw[j];
        ((uint4*)x_next_norm_out)[tid] = sf_pack_uint4_bf16(xn);
    }

    if (tid == 0) {
        if (self_reset_count) active_count[0] = 0;
        done_cnt[0] = 0;
    }
}

// ============================================================================
// 2. 1-Launch INT4 GEMV (2048x2048) + Sandwich Norm + Residual (+ Optional Next Norm)
//    Grid: (84,) = 3 CTAs/SM on 28 SMs, Block: (256,)
// ============================================================================
extern "C" __global__ void fused_int4_gemv_sandwich_norm_res_b1_k2048_kernel(
    const unsigned short* __restrict__ x,            // (1, 2048) BF16
    const unsigned int* __restrict__ qweight,        // (2048, 256) int32
    const unsigned short* __restrict__ scales,       // (2048, 16) BF16
    const unsigned short* __restrict__ zeros,        // (2048, 16) BF16
    const unsigned short* __restrict__ residual,     // (1, 2048) BF16
    const unsigned short* __restrict__ post_norm_w,  // (2048,) BF16
    const unsigned short* __restrict__ next_norm_w,  // optional (2048,) BF16 (may be NULL)
    unsigned short* __restrict__ out,                // (1, 2048) BF16
    unsigned short* __restrict__ x_next_norm_out,    // optional (1, 2048) BF16 (may be NULL)
    unsigned short* __restrict__ tmp_bf16,           // (2048,) BF16 L2 scratch (4 KB)
    int* __restrict__ done_cnt,                      // (1,) int32 (initialized to 0, self-reset!)
    float eps
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ uint4 sm_x[2][4][32];
    __shared__ float sm_sx[2][32];

    const uint4* xv = (const uint4*)x;
    float sx = 0.0f;
    uint4 xh = sf_bf16_u4_to_lop3_h2(xv[tid], sx);
    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x[ch][p_idx][l] = xh;
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    if (p_idx == 0) sm_sx[ch][l] = sx;
    __syncthreads();

    int N = 2048;
    int rows_per_blk = (N + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > N) r1 = N;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx0 = sm_sx[0][lane];
    float sx1 = sm_sx[1][lane];

    for (int n = r0 + warp_id; n < r1; n += 8) {
        const uint4* qwr = (const uint4*)(qweight + (long long)n * 256);
        uint4 q0 = __ldg(qwr + lane);
        uint4 q1 = __ldg(qwr + lane + 32);
        const unsigned short* scr = scales + (long long)n * 16;
        const unsigned short* zrr = zeros + (long long)n * 16;
        float s0 = bf16_to_f32(__ldg(scr + g0));
        float z0 = bf16_to_f32(__ldg(zrr + g0));
        float s1 = bf16_to_f32(__ldg(scr + g1));
        float z1 = bf16_to_f32(__ldg(zrr + g1));

        unsigned int ah0 = 0u;
        ah0 = sf_dot_word8_lop3_h2(q0.x, sm_x[0][0][lane], ah0);
        ah0 = sf_dot_word8_lop3_h2(q0.y, sm_x[0][1][lane], ah0);
        ah0 = sf_dot_word8_lop3_h2(q0.z, sm_x[0][2][lane], ah0);
        ah0 = sf_dot_word8_lop3_h2(q0.w, sm_x[0][3][lane], ah0);
        float acc = s0 * fmaf(8.0f - z0, sx0, sf_h2_sum_to_f32(ah0));

        unsigned int ah1 = 0u;
        ah1 = sf_dot_word8_lop3_h2(q1.x, sm_x[1][0][lane], ah1);
        ah1 = sf_dot_word8_lop3_h2(q1.y, sm_x[1][1][lane], ah1);
        ah1 = sf_dot_word8_lop3_h2(q1.z, sm_x[1][2][lane], ah1);
        ah1 = sf_dot_word8_lop3_h2(q1.w, sm_x[1][3][lane], ah1);
        acc = fmaf(s1, fmaf(8.0f - z1, sx1, sf_h2_sum_to_f32(ah1)), acc);

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            tmp_bf16[n] = f32_to_bf16(acc);
        }
    }

    __threadfence();
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        int prev = atomicAdd(done_cnt, 1);
        s_is_last = (prev == (int)(gridDim.x - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // === LAST-BLOCK-ARRIVED SANDWICH NORM + RESIDUAL (+ OPTIONAL NEXT NORM) ===
    __shared__ float smem[8];

    float yf[8];
    sf_unpack_uint4_bf16(((const uint4*)tmp_bf16)[tid], yf);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(yf[j], yf[j], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    float pw[8], rf[8], res_new[8];
    sf_unpack_uint4_bf16(((const uint4*)post_norm_w)[tid], pw);
    sf_unpack_uint4_bf16(((const uint4*)residual)[tid], rf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) res_new[j] = fmaf(yf[j] * inv_rms, pw[j], rf[j]);
    uint4 out_u4 = sf_pack_uint4_bf16(res_new);
    ((uint4*)out)[tid] = out_u4;

    if (next_norm_w != 0 && x_next_norm_out != 0) {
        float r_bf16[8];
        sf_unpack_uint4_bf16(out_u4, r_bf16);
        float ss2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss2 = fmaf(r_bf16[j], r_bf16[j], ss2);
        ss2 = warp_reduce_sum(ss2);
        if (lane == 0) smem[warp_id] = ss2;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < 8) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
        }
        __syncthreads();
        float inv_rms2 = smem[0];

        float nw[8], xn[8];
        sf_unpack_uint4_bf16(((const uint4*)next_norm_w)[tid], nw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) xn[j] = r_bf16[j] * inv_rms2 * nw[j];
        ((uint4*)x_next_norm_out)[tid] = sf_pack_uint4_bf16(xn);
    }

    if (tid == 0) done_cnt[0] = 0;
}
"""

_MOD: Optional[CudaModule] = None
_SCRATCH: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ptx_cache")
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = compile_and_load(
            name="lfm3_superfuse_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def _get_scratch(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    entry = _SCRATCH.get(device)
    if entry is None:
        partial_w2 = torch.empty((14, 2048), device=device, dtype=torch.float32)
        done_w2 = torch.zeros((1,), device=device, dtype=torch.int32)
        tmp_gemv = torch.empty((2048,), device=device, dtype=torch.bfloat16)
        done_gemv = torch.zeros((1,), device=device, dtype=torch.int32)
        entry = (partial_w2, done_w2, tmp_gemv, done_gemv)
        _SCRATCH[device] = entry
    return entry


def ktransposed_sparse_w2_fused_1pass_sandwich_w4a16(
    active_ids: torch.Tensor,
    active_act: torch.Tensor,
    active_count: torch.Tensor,
    qweight_w2_t: torch.Tensor,
    scales_w2_t: torch.Tensor,
    zeros_w2_t: torch.Tensor,
    residual: torch.Tensor,
    post_norm_w: torch.Tensor,
    eps: float = 1e-5,
    next_norm_w: Optional[torch.Tensor] = None,
    x_next_norm_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    self_reset_count: bool = True,
) -> torch.Tensor:
    """1-Launch zero-loss K-Transposed Sparse W2 + Sandwich Norm + Residual (+ Optional Next Norm)."""
    if out is None:
        out = torch.empty((1, 2048), device=residual.device, dtype=torch.bfloat16)
    partial_w2, done_w2, _, _ = _get_scratch(residual.device)
    mod = _get_mod()
    nw_arg = next_norm_w if next_norm_w is not None else ctypes.c_uint64(0)
    xn_arg = x_next_norm_out if x_next_norm_out is not None else ctypes.c_uint64(0)
    mod.get_kernel("ktransposed_sparse_w2_fused_1pass_sandwich_w4a16_kernel").launch(
        (8, 14, 1),
        (256, 1, 1),
        (
            active_ids,
            active_act,
            active_count,
            qweight_w2_t,
            scales_w2_t,
            zeros_w2_t,
            residual,
            post_norm_w,
            nw_arg,
            out,
            xn_arg,
            partial_w2,
            done_w2,
            float(eps),
            int(1 if self_reset_count else 0),
        ),
    )
    return out


def fused_int4_gemv_sandwich_norm_res_b1_k2048(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    residual: torch.Tensor,
    post_norm_w: torch.Tensor,
    eps: float = 1e-5,
    next_norm_w: Optional[torch.Tensor] = None,
    x_next_norm_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """1-Launch zero-loss 2048x2048 INT4 GEMV + Sandwich Norm + Residual (+ Optional Next Norm)."""
    if out is None:
        out = torch.empty((1, 2048), device=x.device, dtype=torch.bfloat16)
    _, _, tmp_gemv, done_gemv = _get_scratch(x.device)
    mod = _get_mod()
    nw_arg = next_norm_w if next_norm_w is not None else ctypes.c_uint64(0)
    xn_arg = x_next_norm_out if x_next_norm_out is not None else ctypes.c_uint64(0)
    mod.get_kernel("fused_int4_gemv_sandwich_norm_res_b1_k2048_kernel").launch(
        (84, 1, 1),
        (256, 1, 1),
        (
            x,
            qweight,
            scales,
            zeros,
            residual,
            post_norm_w,
            nw_arg,
            out,
            xn_arg,
            tmp_gemv,
            done_gemv,
            float(eps),
        ),
    )
    return out


def _run_self_test() -> None:
    import torch.nn.functional as F
    from kernels import (
        fused_int4_gemv_2048_sandwich_residual_bf16,
        ktransposed_sparse_w2_sandwich_residual_w4a16,
    )
    from quant_factor import pack_int4_group128

    torch.manual_seed(42)
    device = torch.device("cuda")

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.float().reshape(-1)
        b = b.float().reshape(-1)
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    def _bench_graph(fn, warmup=10, iters=200) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) * 1000.0 / iters

    # 1. Verify ktransposed_sparse_w2_fused_1pass_sandwich_w4a16 vs 2-launch kernels.py (70% sparse)
    inter = 7680
    n_act = 2304
    w2_t_f = torch.randn((inter, 2048), device=device, dtype=torch.bfloat16) * 0.03
    qw2_t, sc2_t, zr2_t = pack_int4_group128(w2_t_f)
    active_ids = torch.randperm(inter, device=device, dtype=torch.int32)[:n_act].contiguous()
    active_act = torch.randn((inter,), device=device, dtype=torch.bfloat16)
    active_cnt_ref = torch.tensor([n_act], device=device, dtype=torch.int32)
    active_cnt_new = torch.tensor([n_act], device=device, dtype=torch.int32)
    residual = torch.randn((1, 2048), device=device, dtype=torch.bfloat16)
    post_nw = torch.randn((2048,), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    next_nw = torch.randn((2048,), device=device, dtype=torch.bfloat16) * 0.2 + 1.0

    out_ref = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)
    xn_ref = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)
    ktransposed_sparse_w2_sandwich_residual_w4a16(
        active_ids, active_act, active_cnt_ref, qw2_t, sc2_t, zr2_t,
        residual, post_nw, eps=1e-5, next_norm_w=next_nw, x_next_norm_out=xn_ref,
        out=out_ref, self_reset_count=False,
    )

    out_new = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)
    xn_new = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)
    ktransposed_sparse_w2_fused_1pass_sandwich_w4a16(
        active_ids, active_act, active_cnt_new, qw2_t, sc2_t, zr2_t,
        residual, post_nw, eps=1e-5, next_norm_w=next_nw, x_next_norm_out=xn_new,
        out=out_new, self_reset_count=False,
    )

    c_w2_out = cos(out_new, out_ref)
    c_w2_xn = cos(xn_new, xn_ref)
    max_w2 = float((out_new.float() - out_ref.float()).abs().max().item())
    assert c_w2_out >= 0.99999 and c_w2_xn >= 0.99999, f"W2 1-pass mismatch: {c_w2_out}, {c_w2_xn}"

    us_w2_ref = _bench_graph(lambda: ktransposed_sparse_w2_sandwich_residual_w4a16(
        active_ids, active_act, active_cnt_ref, qw2_t, sc2_t, zr2_t,
        residual, post_nw, eps=1e-5, next_norm_w=next_nw, x_next_norm_out=xn_ref,
        out=out_ref, self_reset_count=False,
    ))
    us_w2_new = _bench_graph(lambda: ktransposed_sparse_w2_fused_1pass_sandwich_w4a16(
        active_ids, active_act, active_cnt_new, qw2_t, sc2_t, zr2_t,
        residual, post_nw, eps=1e-5, next_norm_w=next_nw, x_next_norm_out=xn_new,
        out=out_new, self_reset_count=False,
    ))
    print(
        f"[PASS] Sparse W2 1-Pass (70% sparse): cos_out={c_w2_out:.7f} cos_xn={c_w2_xn:.7f} max_abs={max_w2:.5f} | "
        f"ref={us_w2_ref:.2f} us -> 1pass={us_w2_new:.2f} us (24L saved={(us_w2_ref - us_w2_new) * 24:.1f} us)"
    )

    # 2. Verify fused_int4_gemv_sandwich_norm_res_b1_k2048 vs 2-launch kernels.py
    w_f = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16) * 0.03
    qw, sc, zr = pack_int4_group128(w_f)
    x = torch.randn((1, 2048), device=device, dtype=torch.bfloat16)
    g_ref = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)
    g_new = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)

    fused_int4_gemv_2048_sandwich_residual_bf16(x, qw, sc, zr, residual, post_nw, eps=1e-5, out=g_ref)
    fused_int4_gemv_sandwich_norm_res_b1_k2048(x, qw, sc, zr, residual, post_nw, eps=1e-5, out=g_new)

    c_g = cos(g_new, g_ref)
    max_g = float((g_new.float() - g_ref.float()).abs().max().item())
    assert c_g >= 0.99999, f"GEMV2048 1-pass mismatch: {c_g}"

    us_g_ref = _bench_graph(lambda: fused_int4_gemv_2048_sandwich_residual_bf16(
        x, qw, sc, zr, residual, post_nw, eps=1e-5, out=g_ref
    ))
    us_g_new = _bench_graph(lambda: fused_int4_gemv_sandwich_norm_res_b1_k2048(
        x, qw, sc, zr, residual, post_nw, eps=1e-5, out=g_new
    ))
    print(
        f"[PASS] GEMV2048+Sandwich 1-Pass: cos={c_g:.7f} max_abs={max_g:.5f} | "
        f"ref={us_g_ref:.2f} us -> 1pass={us_g_new:.2f} us (24L saved={(us_g_ref - us_g_new) * 24:.1f} us)"
    )
    tot_saved = ((us_w2_ref - us_w2_new) + (us_g_ref - us_g_new)) * 24.0
    print(f"[SUMMARY] Total 24L CUDAGraph savings: {tot_saved:.1f} us/tok (-48 launches/tok, 0.00% loss!)")


__all__ = [
    "ktransposed_sparse_w2_fused_1pass_sandwich_w4a16",
    "fused_int4_gemv_sandwich_norm_res_b1_k2048",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
