"""Track 4 (Nanbeige4.3-3B) Wave 4 & Wave 5 CUDA Megakernels for sm_86 (RTX 3060, NVRTC 12.4).

100% header-free NVRTC 12.4 + nvcuda.dll, 100% CUDAGraph-safe, PTX cache on E:.

Implemented kernels:
  1. Asymmetric Group-64 Q3_1 (3.50 bpw, -30% MLP bytes vs Q4_1) T=1..4 1-Read dp4a MLP:
     - `quantize_q3_1_g64_gpu`, `dequantize_q3_1_g64_gpu`, `repack_q4_1_to_q3_1_g64`
     - `q3_1_g64_fused_gate_up_swiglu_q8_1` (T in {1,2,3,4}, SMEM-cached x_q8)
     - `q3_1_g64_gemv_add_res` (T in {1,2,3,4})
  2. Zero-Glue Fusions:
     - `rmsnorm_q8_1_vec4` (128-bit uint4 loads + register-packed Group-32 BlockQ8_1)
     - `rope_kv_int4_write_quest_quant_q_dpos` (fuses gqa6_quant_q_i8 into RoPE+KV+Quest)
     - `gqa6_int4_sparse_attn_q8_out_dpos` (skips quant_q + fuses BlockQ8_1 output into combine)
  3. Turbo 128K Quest + Wave 5 M=4 Shared-KV Verification Attention:
     - `quest_page_select_fast_dpos` (uint4 16B loads, 32 pages/CTA, register-cached qhi/qlo)
     - `GQA6Int4VerifyM4Scratch`, `gqa6_int4_verify_m4_sparse_attn_dpos` (M=4 causal shared-KV -> Q8_1)
"""

from __future__ import annotations

import math
import os
import sys
from typing import Optional, Tuple

import torch

_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
_NANBEIGE_DIR = r"E:\polynomial-for-AI\nanbeige_engine"
if _NANBEIGE_DIR not in sys.path:
    sys.path.insert(0, _NANBEIGE_DIR)

from cuda_runtime import CudaModule, compile_and_load
from nanbeige_kernels import (
    GQA6Int4Scratch,
    PTX_CACHE_DIR_NANBEIGE,
    Q8_1_BLOCK_BYTES,
    dequantize_q4_1_gpu,
)

_WAVE4_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];  // even/odd interleaved: qs[2k]=[q(8k+0,2,4,6)], qs[2k+1]=[q(8k+1,3,5,7)]
};

__device__ __forceinline__ int w4_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float w4_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short w4_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float w4_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w4_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float w4_warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float w4_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float w4_block_sum_256(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    v = w4_warp_sum_down(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) {
        tot = w4_warp_sum_down(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void w4_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = w4_warp_max_xor(fabsf(v));
    float d_sc = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int q_sum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
    }

    unsigned int b0 = (unsigned int)(q & 0xFF);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b4 = __shfl_down_sync(0xffffffffu, b0, 4);
    unsigned int b6 = __shfl_down_sync(0xffffffffu, b0, 6);
    int r8 = lane & 7;
    if (r8 == 0) {
        dst->qs[(lane >> 2) + 0] = (int)(b0 | (b2 << 8) | (b4 << 16) | (b6 << 24));
    } else if (r8 == 1) {
        dst->qs[(lane >> 2) + 1] = (int)(b0 | (b2 << 8) | (b4 << 16) | (b6 << 24));
    }
    if (lane == 0) {
        dst->d_f16 = w4_f32_to_f16(d_sc);
        dst->s_f16 = w4_f32_to_f16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// 1. Asymmetric Group-64 Q3_1 (3.50 bpw) Unpack + 1-Cycle dp4a
//    Unpacks 4 x 2-bit lo (in bits 0..7) + 4 x 1-bit hi (in bits 0..3) into
//    4 unsigned bytes [0..7] in 5 branchless integer ops!
// ============================================================================
__device__ __forceinline__ int q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int l4 = (lo8 & 0x03u)
                    | ((lo8 & 0x0Cu) << 6)
                    | ((lo8 & 0x30u) << 12)
                    | ((lo8 & 0xC0u) << 18);
    unsigned int h4 = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(l4 | h4);
}

__device__ __forceinline__ void q3_unpack_sb32(
    unsigned int lo_e,
    unsigned int lo_o,
    unsigned int hi32,
    int out_w[8]
) {
    out_w[0] = q3_unpack4((lo_e >>  0) & 0xFFu, (hi32 >>  0) & 0xFu);
    out_w[1] = q3_unpack4((lo_o >>  0) & 0xFFu, (hi32 >> 16) & 0xFu);
    out_w[2] = q3_unpack4((lo_e >>  8) & 0xFFu, (hi32 >>  4) & 0xFu);
    out_w[3] = q3_unpack4((lo_o >>  8) & 0xFFu, (hi32 >> 20) & 0xFu);
    out_w[4] = q3_unpack4((lo_e >> 16) & 0xFFu, (hi32 >>  8) & 0xFu);
    out_w[5] = q3_unpack4((lo_o >> 16) & 0xFFu, (hi32 >> 24) & 0xFu);
    out_w[6] = q3_unpack4((lo_e >> 24) & 0xFFu, (hi32 >> 12) & 0xFu);
    out_w[7] = q3_unpack4((lo_o >> 24) & 0xFFu, (hi32 >> 28) & 0xFu);
}

__device__ __forceinline__ int q3_dot_sb32(const int w[8], const BlockQ8_1* bq) {
    int dot = 0;
    dot = w4_dp4a(w[0], bq->qs[0], dot);
    dot = w4_dp4a(w[1], bq->qs[1], dot);
    dot = w4_dp4a(w[2], bq->qs[2], dot);
    dot = w4_dp4a(w[3], bq->qs[3], dot);
    dot = w4_dp4a(w[4], bq->qs[4], dot);
    dot = w4_dp4a(w[5], bq->qs[5], dot);
    dot = w4_dp4a(w[6], bq->qs[6], dot);
    dot = w4_dp4a(w[7], bq->qs[7], dot);
    return dot;
}

__device__ __forceinline__ int q3_dot_sb32_ldg(const int w[8], const BlockQ8_1* __restrict__ bq) {
    int dot = 0;
    dot = w4_dp4a(w[0], __ldg(&bq->qs[0]), dot);
    dot = w4_dp4a(w[1], __ldg(&bq->qs[1]), dot);
    dot = w4_dp4a(w[2], __ldg(&bq->qs[2]), dot);
    dot = w4_dp4a(w[3], __ldg(&bq->qs[3]), dot);
    dot = w4_dp4a(w[4], __ldg(&bq->qs[4]), dot);
    dot = w4_dp4a(w[5], __ldg(&bq->qs[5]), dot);
    dot = w4_dp4a(w[6], __ldg(&bq->qs[6]), dot);
    dot = w4_dp4a(w[7], __ldg(&bq->qs[7]), dot);
    return dot;
}

// 1A. Fused Q3_1 Group-64 Gate + Up + SwiGLU + BlockQ8_1 (T in {1,2,3,4})
//     Grid: (N / 32,), Block: (256,) -> 16-lane half-warp per row (48/16 = 3 exact iters, 0% idle!)
__device__ __forceinline__ float w4_halfwarp_sum_down(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

template <int BT>
__device__ __forceinline__ void q3_1_g64_fused_gate_up_swiglu_q8_1_impl(
    const unsigned char* __restrict__ wg_lo2, const unsigned char* __restrict__ wg_hi1,
    const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_lo2, const unsigned char* __restrict__ wu_hi1,
    const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_q8,
    int N, int K, int T
) {
    int grp_out = blockIdx.x;
    int row_base = grp_out * 32;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int hw_id = tid >> 4;     // 0..15 (16 half-warps per CTA -> 16 rows in parallel!)
    int hlane = tid & 15;     // 0..15
    int n_g32 = K >> 5;       // 96 for K=3072
    int n_g64 = K >> 6;       // 48 for K=3072
    int n_out_grps = N >> 5;  // 336 for N=10752

    constexpr int NT = (BT == 1) ? 1 : 4;
    __shared__ BlockQ8_1 s_x[NT][96];
    __shared__ float sm_act[NT][32];

    if (K == 3072) {
        int tot_blks = ((BT == 1) ? 1 : ((BT == 4) ? 4 : T)) * 96;
        for (int idx = tid; idx < tot_blks; idx += 256) {
            int t_i = idx / 96;
            int g_i = idx - t_i * 96;
            s_x[t_i][g_i] = x_q8[t_i * 96 + g_i];
        }
        __syncthreads();
    }

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        int local_r = r * 16 + hw_id;
        int row = row_base + local_r;
        const uint4* rg_lo = (const uint4*)(wg_lo2 + (long long)row * (long long)n_g64 * 16);
        const uint2* rg_hi = (const uint2*)(wg_hi1 + (long long)row * (long long)n_g64 * 8);
        const unsigned short* rg_sc = wg_sc + (long long)row * n_g64;
        const unsigned short* rg_mn = wg_mn + (long long)row * n_g64;

        const uint4* ru_lo = (const uint4*)(wu_lo2 + (long long)row * (long long)n_g64 * 16);
        const uint2* ru_hi = (const uint2*)(wu_hi1 + (long long)row * (long long)n_g64 * 8);
        const unsigned short* ru_sc = wu_sc + (long long)row * n_g64;
        const unsigned short* ru_mn = wu_mn + (long long)row * n_g64;

        float acc_g[NT];
        float acc_u[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

        for (int g = hlane; g < n_g64; g += 16) {
            int g0 = g << 1;

            // Gate projection
            {
                uint4 glo = __ldg(rg_lo + g);
                uint2 ghi = __ldg(rg_hi + g);
                float sg = w4_f16_to_f32(__ldg(rg_sc + g));
                float mg = w4_f16_to_f32(__ldg(rg_mn + g));
                int w[8];
                q3_unpack_sb32(glo.x, glo.y, ghi.x, w);
                if (BT == 1) {
                    const BlockQ8_1* bq0 = (K == 3072) ? &s_x[0][g0] : (x_q8 + g0);
                    acc_g[0] += fmaf(sg * w4_f16_to_f32(bq0->d_f16), (float)q3_dot_sb32(w, bq0), mg * w4_f16_to_f32(bq0->s_f16));
                } else if (BT == 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const BlockQ8_1* bq0 = (K == 3072) ? &s_x[t][g0] : (x_q8 + (long long)t * n_g32 + g0);
                        acc_g[t] += fmaf(sg * w4_f16_to_f32(bq0->d_f16), (float)q3_dot_sb32(w, bq0), mg * w4_f16_to_f32(bq0->s_f16));
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const BlockQ8_1* bq0 = (K == 3072) ? &s_x[t][g0] : (x_q8 + (long long)t * n_g32 + g0);
                        acc_g[t] += fmaf(sg * w4_f16_to_f32(bq0->d_f16), (float)q3_dot_sb32(w, bq0), mg * w4_f16_to_f32(bq0->s_f16));
                    }
                }
                q3_unpack_sb32(glo.z, glo.w, ghi.y, w);
                if (BT == 1) {
                    const BlockQ8_1* bq1 = (K == 3072) ? &s_x[0][g0 + 1] : (x_q8 + g0 + 1);
                    acc_g[0] += fmaf(sg * w4_f16_to_f32(bq1->d_f16), (float)q3_dot_sb32(w, bq1), mg * w4_f16_to_f32(bq1->s_f16));
                } else if (BT == 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const BlockQ8_1* bq1 = (K == 3072) ? &s_x[t][g0 + 1] : (x_q8 + (long long)t * n_g32 + g0 + 1);
                        acc_g[t] += fmaf(sg * w4_f16_to_f32(bq1->d_f16), (float)q3_dot_sb32(w, bq1), mg * w4_f16_to_f32(bq1->s_f16));
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const BlockQ8_1* bq1 = (K == 3072) ? &s_x[t][g0 + 1] : (x_q8 + (long long)t * n_g32 + g0 + 1);
                        acc_g[t] += fmaf(sg * w4_f16_to_f32(bq1->d_f16), (float)q3_dot_sb32(w, bq1), mg * w4_f16_to_f32(bq1->s_f16));
                    }
                }
            }

            // Up projection
            {
                uint4 ulo = __ldg(ru_lo + g);
                uint2 uhi = __ldg(ru_hi + g);
                float su = w4_f16_to_f32(__ldg(ru_sc + g));
                float mu = w4_f16_to_f32(__ldg(ru_mn + g));
                int w[8];
                q3_unpack_sb32(ulo.x, ulo.y, uhi.x, w);
                if (BT == 1) {
                    const BlockQ8_1* bq0 = (K == 3072) ? &s_x[0][g0] : (x_q8 + g0);
                    acc_u[0] += fmaf(su * w4_f16_to_f32(bq0->d_f16), (float)q3_dot_sb32(w, bq0), mu * w4_f16_to_f32(bq0->s_f16));
                } else if (BT == 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const BlockQ8_1* bq0 = (K == 3072) ? &s_x[t][g0] : (x_q8 + (long long)t * n_g32 + g0);
                        acc_u[t] += fmaf(su * w4_f16_to_f32(bq0->d_f16), (float)q3_dot_sb32(w, bq0), mu * w4_f16_to_f32(bq0->s_f16));
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const BlockQ8_1* bq0 = (K == 3072) ? &s_x[t][g0] : (x_q8 + (long long)t * n_g32 + g0);
                        acc_u[t] += fmaf(su * w4_f16_to_f32(bq0->d_f16), (float)q3_dot_sb32(w, bq0), mu * w4_f16_to_f32(bq0->s_f16));
                    }
                }
                q3_unpack_sb32(ulo.z, ulo.w, uhi.y, w);
                if (BT == 1) {
                    const BlockQ8_1* bq1 = (K == 3072) ? &s_x[0][g0 + 1] : (x_q8 + g0 + 1);
                    acc_u[0] += fmaf(su * w4_f16_to_f32(bq1->d_f16), (float)q3_dot_sb32(w, bq1), mu * w4_f16_to_f32(bq1->s_f16));
                } else if (BT == 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const BlockQ8_1* bq1 = (K == 3072) ? &s_x[t][g0 + 1] : (x_q8 + (long long)t * n_g32 + g0 + 1);
                        acc_u[t] += fmaf(su * w4_f16_to_f32(bq1->d_f16), (float)q3_dot_sb32(w, bq1), mu * w4_f16_to_f32(bq1->s_f16));
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const BlockQ8_1* bq1 = (K == 3072) ? &s_x[t][g0 + 1] : (x_q8 + (long long)t * n_g32 + g0 + 1);
                        acc_u[t] += fmaf(su * w4_f16_to_f32(bq1->d_f16), (float)q3_dot_sb32(w, bq1), mu * w4_f16_to_f32(bq1->s_f16));
                    }
                }
            }
        }

        if (BT == 1) {
            float gv = w4_halfwarp_sum_down(acc_g[0]);
            float uv = w4_halfwarp_sum_down(acc_u[0]);
            if (hlane == 0) sm_act[0][local_r] = w4_silu(gv) * uv;
        } else if (BT == 4) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float gv = w4_halfwarp_sum_down(acc_g[t]);
                float uv = w4_halfwarp_sum_down(acc_u[t]);
                if (hlane == 0) sm_act[t][local_r] = w4_silu(gv) * uv;
            }
        } else {
            for (int t = 0; t < T; ++t) {
                float gv = w4_halfwarp_sum_down(acc_g[t]);
                float uv = w4_halfwarp_sum_down(acc_u[t]);
                if (hlane == 0) sm_act[t][local_r] = w4_silu(gv) * uv;
            }
        }
    }
    __syncthreads();

    if (BT == 1) {
        if (warp_id == 0) w4_warp_quantize_q8_1(sm_act[0][lane], lane, out_q8 + grp_out);
    } else if (BT == 4) {
        if (warp_id < 4) w4_warp_quantize_q8_1(sm_act[warp_id][lane], lane, out_q8 + (long long)warp_id * n_out_grps + grp_out);
    } else {
        if (warp_id < T) w4_warp_quantize_q8_1(sm_act[warp_id][lane], lane, out_q8 + (long long)warp_id * n_out_grps + grp_out);
    }
}

extern "C" __global__ void q3_1_g64_fused_gate_up_swiglu_q8_1_t1_kernel(
    const unsigned char* __restrict__ wg_lo2, const unsigned char* __restrict__ wg_hi1,
    const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_lo2, const unsigned char* __restrict__ wu_hi1,
    const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8, BlockQ8_1* __restrict__ out_q8, int N, int K, int T
) { q3_1_g64_fused_gate_up_swiglu_q8_1_impl<1>(wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, N, K, 1); }

extern "C" __global__ void q3_1_g64_fused_gate_up_swiglu_q8_1_t4_kernel(
    const unsigned char* __restrict__ wg_lo2, const unsigned char* __restrict__ wg_hi1,
    const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_lo2, const unsigned char* __restrict__ wu_hi1,
    const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8, BlockQ8_1* __restrict__ out_q8, int N, int K, int T
) { q3_1_g64_fused_gate_up_swiglu_q8_1_impl<4>(wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, N, K, 4); }

extern "C" __global__ void q3_1_g64_fused_gate_up_swiglu_q8_1_tm_kernel(
    const unsigned char* __restrict__ wg_lo2, const unsigned char* __restrict__ wg_hi1,
    const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_lo2, const unsigned char* __restrict__ wu_hi1,
    const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8, BlockQ8_1* __restrict__ out_q8, int N, int K, int T
) { q3_1_g64_fused_gate_up_swiglu_q8_1_impl<0>(wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, N, K, T); }

__device__ __forceinline__ float w4_sub8_sum_down(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// 1B. Q3_1 Group-64 GEMV (ADD_RES=0 or 1, SUB_W=32/16/8, T in {1,2,3,4})
template <int BT, int ADD_RES, int SUB_W>
__device__ __forceinline__ void q3_1_g64_gemv_impl(
    const unsigned char* __restrict__ w_lo2,
    const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) {
    constexpr int ROWS_PER_CTA = 128 / SUB_W;
    int sub_id = threadIdx.x / SUB_W;
    int slane = threadIdx.x & (SUB_W - 1);
    int row = blockIdx.x * ROWS_PER_CTA + sub_id;
    if (row >= N) return;

    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    const uint4* r_lo = (const uint4*)(w_lo2 + (long long)row * (long long)n_g64 * 16);
    const uint2* r_hi = (const uint2*)(w_hi1 + (long long)row * (long long)n_g64 * 8);
    const unsigned short* r_sc = w_sc + (long long)row * n_g64;
    const unsigned short* r_mn = w_mn + (long long)row * n_g64;

    constexpr int NT = (BT == 1) ? 1 : 4;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int g = slane; g < n_g64; g += SUB_W) {
        uint4 vlo = __ldg(r_lo + g);
        uint2 vhi = __ldg(r_hi + g);
        float s = w4_f16_to_f32(__ldg(r_sc + g));
        float m = w4_f16_to_f32(__ldg(r_mn + g));

        int w[8];
        int g0 = g << 1;

        q3_unpack_sb32(vlo.x, vlo.y, vhi.x, w);
        if (BT == 1) {
            const BlockQ8_1* bq0 = x_q8 + g0;
            int d0i = q3_dot_sb32_ldg(w, bq0);
            acc[0] += fmaf(s * w4_f16_to_f32(__ldg(&bq0->d_f16)), (float)d0i, m * w4_f16_to_f32(__ldg(&bq0->s_f16)));
        } else if (BT == 4) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const BlockQ8_1* bq0 = x_q8 + (long long)t * n_g32 + g0;
                int d0i = q3_dot_sb32_ldg(w, bq0);
                acc[t] += fmaf(s * w4_f16_to_f32(__ldg(&bq0->d_f16)), (float)d0i, m * w4_f16_to_f32(__ldg(&bq0->s_f16)));
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq0 = x_q8 + (long long)t * n_g32 + g0;
                int d0i = q3_dot_sb32_ldg(w, bq0);
                acc[t] += fmaf(s * w4_f16_to_f32(__ldg(&bq0->d_f16)), (float)d0i, m * w4_f16_to_f32(__ldg(&bq0->s_f16)));
            }
        }

        q3_unpack_sb32(vlo.z, vlo.w, vhi.y, w);
        if (BT == 1) {
            const BlockQ8_1* bq1 = x_q8 + g0 + 1;
            int d1i = q3_dot_sb32_ldg(w, bq1);
            acc[0] += fmaf(s * w4_f16_to_f32(__ldg(&bq1->d_f16)), (float)d1i, m * w4_f16_to_f32(__ldg(&bq1->s_f16)));
        } else if (BT == 4) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const BlockQ8_1* bq1 = x_q8 + (long long)t * n_g32 + g0 + 1;
                int d1i = q3_dot_sb32_ldg(w, bq1);
                acc[t] += fmaf(s * w4_f16_to_f32(__ldg(&bq1->d_f16)), (float)d1i, m * w4_f16_to_f32(__ldg(&bq1->s_f16)));
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq1 = x_q8 + (long long)t * n_g32 + g0 + 1;
                int d1i = q3_dot_sb32_ldg(w, bq1);
                acc[t] += fmaf(s * w4_f16_to_f32(__ldg(&bq1->d_f16)), (float)d1i, m * w4_f16_to_f32(__ldg(&bq1->s_f16)));
            }
        }
    }

    if (BT == 1) {
        float val = (SUB_W == 32) ? w4_warp_sum_down(acc[0])
                  : ((SUB_W == 16) ? w4_halfwarp_sum_down(acc[0]) : w4_sub8_sum_down(acc[0]));
        if (slane == 0) {
            if (ADD_RES) val += bf16_to_f32(out_bf16[row]);
            out_bf16[row] = f32_to_bf16(val);
        }
    } else if (BT == 4) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float val = (SUB_W == 32) ? w4_warp_sum_down(acc[t])
                      : ((SUB_W == 16) ? w4_halfwarp_sum_down(acc[t]) : w4_sub8_sum_down(acc[t]));
            if (slane == 0) {
                long long idx = (long long)t * N + row;
                if (ADD_RES) val += bf16_to_f32(out_bf16[idx]);
                out_bf16[idx] = f32_to_bf16(val);
            }
        }
    } else {
        for (int t = 0; t < T; ++t) {
            float val = (SUB_W == 32) ? w4_warp_sum_down(acc[t])
                      : ((SUB_W == 16) ? w4_halfwarp_sum_down(acc[t]) : w4_sub8_sum_down(acc[t]));
            if (slane == 0) {
                long long idx = (long long)t * N + row;
                if (ADD_RES) val += bf16_to_f32(out_bf16[idx]);
                out_bf16[idx] = f32_to_bf16(val);
            }
        }
    }
}

extern "C" __global__ void q3_1_g64_gemv_add_res_t1_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ res_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<1, 1, 32>(w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, N, K, 1); }

extern "C" __global__ void q3_1_g64_gemv_add_res_t4_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ res_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<4, 1, 8>(w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, N, K, 4); }

extern "C" __global__ void q3_1_g64_gemv_add_res_tm_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ res_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<0, 1, 8>(w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, N, K, T); }

// ADD_RES=0 plain GEMV kernels (SUB_W=16 for K<=3072 e.g. lm_head; SUB_W=32/8 for larger K)
extern "C" __global__ void q3_1_g64_gemv_t1_s16_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<1, 0, 16>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, 1); }

extern "C" __global__ void q3_1_g64_gemv_t4_s16_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<4, 0, 16>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, 4); }

extern "C" __global__ void q3_1_g64_gemv_tm_s16_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<0, 0, 16>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

extern "C" __global__ void q3_1_g64_gemv_t1_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<1, 0, 32>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, 1); }

extern "C" __global__ void q3_1_g64_gemv_t4_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<4, 0, 8>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, 4); }

extern "C" __global__ void q3_1_g64_gemv_tm_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) { q3_1_g64_gemv_impl<0, 0, 8>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

// 1C. Fused 1-Launch Q+K+V Q3_1 Group-64 GEMV (16-lane half-warps -> 8 rows/CTA, 48/16=3 exact iters!)
template <int BT>
__device__ __forceinline__ void q3_1_g64_fused_qkv_impl(
    const unsigned char* __restrict__ wq_lo2, const unsigned char* __restrict__ wq_hi1,
    const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_lo2, const unsigned char* __restrict__ wk_hi1,
    const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_lo2, const unsigned char* __restrict__ wv_hi1,
    const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out,
    unsigned short* __restrict__ k_out,
    unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
) {
    int hw_id = threadIdx.x >> 4;  // 0..7 (8 rows/CTA)
    int hlane = threadIdx.x & 15;  // 0..15
    int g_row = blockIdx.x * 8 + hw_id;
    int total_rows = q_dim + 2 * kv_dim;
    if (g_row >= total_rows) return;

    const unsigned char* w_lo2;
    const unsigned char* w_hi1;
    const unsigned short* w_sc;
    const unsigned short* w_mn;
    unsigned short* dst;
    int local_row, dst_stride;

    if (g_row < q_dim) {
        w_lo2 = wq_lo2; w_hi1 = wq_hi1; w_sc = wq_sc; w_mn = wq_mn;
        dst = q_out; local_row = g_row; dst_stride = q_dim;
    } else if (g_row < q_dim + kv_dim) {
        w_lo2 = wk_lo2; w_hi1 = wk_hi1; w_sc = wk_sc; w_mn = wk_mn;
        dst = k_out; local_row = g_row - q_dim; dst_stride = kv_dim;
    } else {
        w_lo2 = wv_lo2; w_hi1 = wv_hi1; w_sc = wv_sc; w_mn = wv_mn;
        dst = v_out; local_row = g_row - q_dim - kv_dim; dst_stride = kv_dim;
    }

    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    const uint4* r_lo = (const uint4*)(w_lo2 + (long long)local_row * (long long)n_g64 * 16);
    const uint2* r_hi = (const uint2*)(w_hi1 + (long long)local_row * (long long)n_g64 * 8);
    const unsigned short* r_sc = w_sc + (long long)local_row * n_g64;
    const unsigned short* r_mn = w_mn + (long long)local_row * n_g64;

    constexpr int NT = (BT == 1) ? 1 : 4;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int g = hlane; g < n_g64; g += 16) {
        uint4 vlo = __ldg(r_lo + g);
        uint2 vhi = __ldg(r_hi + g);
        float s = w4_f16_to_f32(__ldg(r_sc + g));
        float m = w4_f16_to_f32(__ldg(r_mn + g));

        int w[8];
        int g0 = g << 1;

        q3_unpack_sb32(vlo.x, vlo.y, vhi.x, w);
        if (BT == 1) {
            const BlockQ8_1* bq0 = x_q8 + g0;
            int d0i = q3_dot_sb32_ldg(w, bq0);
            acc[0] += fmaf(s * w4_f16_to_f32(__ldg(&bq0->d_f16)), (float)d0i, m * w4_f16_to_f32(__ldg(&bq0->s_f16)));
        } else if (BT == 4) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const BlockQ8_1* bq0 = x_q8 + (long long)t * n_g32 + g0;
                int d0i = q3_dot_sb32_ldg(w, bq0);
                acc[t] += fmaf(s * w4_f16_to_f32(__ldg(&bq0->d_f16)), (float)d0i, m * w4_f16_to_f32(__ldg(&bq0->s_f16)));
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq0 = x_q8 + (long long)t * n_g32 + g0;
                int d0i = q3_dot_sb32_ldg(w, bq0);
                acc[t] += fmaf(s * w4_f16_to_f32(__ldg(&bq0->d_f16)), (float)d0i, m * w4_f16_to_f32(__ldg(&bq0->s_f16)));
            }
        }

        q3_unpack_sb32(vlo.z, vlo.w, vhi.y, w);
        if (BT == 1) {
            const BlockQ8_1* bq1 = x_q8 + g0 + 1;
            int d1i = q3_dot_sb32_ldg(w, bq1);
            acc[0] += fmaf(s * w4_f16_to_f32(__ldg(&bq1->d_f16)), (float)d1i, m * w4_f16_to_f32(__ldg(&bq1->s_f16)));
        } else if (BT == 4) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const BlockQ8_1* bq1 = x_q8 + (long long)t * n_g32 + g0 + 1;
                int d1i = q3_dot_sb32_ldg(w, bq1);
                acc[t] += fmaf(s * w4_f16_to_f32(__ldg(&bq1->d_f16)), (float)d1i, m * w4_f16_to_f32(__ldg(&bq1->s_f16)));
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq1 = x_q8 + (long long)t * n_g32 + g0 + 1;
                int d1i = q3_dot_sb32_ldg(w, bq1);
                acc[t] += fmaf(s * w4_f16_to_f32(__ldg(&bq1->d_f16)), (float)d1i, m * w4_f16_to_f32(__ldg(&bq1->s_f16)));
            }
        }
    }

    if (BT == 1) {
        float val = w4_halfwarp_sum_down(acc[0]);
        if (hlane == 0) dst[local_row] = f32_to_bf16(val);
    } else if (BT == 4) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float val = w4_halfwarp_sum_down(acc[t]);
            if (hlane == 0) dst[(long long)t * dst_stride + local_row] = f32_to_bf16(val);
        }
    } else {
        for (int t = 0; t < T; ++t) {
            float val = w4_halfwarp_sum_down(acc[t]);
            if (hlane == 0) dst[(long long)t * dst_stride + local_row] = f32_to_bf16(val);
        }
    }
}

extern "C" __global__ void q3_1_g64_fused_qkv_t1_kernel(
    const unsigned char* __restrict__ wq_lo2, const unsigned char* __restrict__ wq_hi1,
    const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_lo2, const unsigned char* __restrict__ wk_hi1,
    const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_lo2, const unsigned char* __restrict__ wv_hi1,
    const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
) { q3_1_g64_fused_qkv_impl<1>(wq_lo2, wq_hi1, wq_sc, wq_mn, wk_lo2, wk_hi1, wk_sc, wk_mn, wv_lo2, wv_hi1, wv_sc, wv_mn, x_q8, q_out, k_out, v_out, q_dim, kv_dim, K, 1); }

extern "C" __global__ void q3_1_g64_fused_qkv_t4_kernel(
    const unsigned char* __restrict__ wq_lo2, const unsigned char* __restrict__ wq_hi1,
    const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_lo2, const unsigned char* __restrict__ wk_hi1,
    const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_lo2, const unsigned char* __restrict__ wv_hi1,
    const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
) { q3_1_g64_fused_qkv_impl<4>(wq_lo2, wq_hi1, wq_sc, wq_mn, wk_lo2, wk_hi1, wk_sc, wk_mn, wv_lo2, wv_hi1, wv_sc, wv_mn, x_q8, q_out, k_out, v_out, q_dim, kv_dim, K, 4); }

extern "C" __global__ void q3_1_g64_fused_qkv_tm_kernel(
    const unsigned char* __restrict__ wq_lo2, const unsigned char* __restrict__ wq_hi1,
    const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_lo2, const unsigned char* __restrict__ wk_hi1,
    const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_lo2, const unsigned char* __restrict__ wv_hi1,
    const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
) { q3_1_g64_fused_qkv_impl<0>(wq_lo2, wq_hi1, wq_sc, wq_mn, wk_lo2, wk_hi1, wk_sc, wk_mn, wv_lo2, wv_hi1, wv_sc, wv_mn, x_q8, q_out, k_out, v_out, q_dim, kv_dim, K, T); }

// ============================================================================
// 2. Zero-Glue Fusions
// ============================================================================

// 2A. rmsnorm_q8_1_vec4: 128-bit uint4 loads (8 BF16/thread) + 4-lane sub-warp Q8_1
//     Grid: (T,), Block: (256,) -> 8 warps = 64 groups per pass!
__device__ __forceinline__ void w4_unpack_8bf16(uint4 v, float out[8]) {
    out[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    out[1] = bf16_to_f32((unsigned short)(v.x >> 16));
    out[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    out[3] = bf16_to_f32((unsigned short)(v.y >> 16));
    out[4] = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    out[5] = bf16_to_f32((unsigned short)(v.z >> 16));
    out[6] = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    out[7] = bf16_to_f32((unsigned short)(v.w >> 16));
}

extern "C" __global__ void rmsnorm_q8_1_vec4_kernel(
    const unsigned short* __restrict__ x_bf16,
    const unsigned short* __restrict__ norm_w_bf16,
    BlockQ8_1* __restrict__ out_q8,
    int K,
    float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int sub = tid & 3;         // 0..3 -> 8-elem chunk within Group-32
    int g_local = tid >> 2;    // 0..63 -> Group-32 index within CTA pass
    int n_groups = K >> 5;     // 96 for K=3072

    const uint4* x_row4 = (const uint4*)(x_bf16 + (long long)t * K);
    const uint4* w_row4 = (const uint4*)norm_w_bf16;
    BlockQ8_1* q_row = out_q8 + (long long)t * n_groups;

    // Cache up to 2 uint4s (16 floats) per thread -> covers K <= 4096 in 1 global read!
    float xc0[8], xc1[8];
    float sum_sq = 0.0f;
    int pass = 0;
    for (int g = g_local; g < n_groups; g += 64) {
        uint4 xv4 = __ldg(x_row4 + g * 4 + sub);
        float tmp[8];
        w4_unpack_8bf16(xv4, tmp);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum_sq = fmaf(tmp[k], tmp[k], sum_sq);
            if (pass == 0) xc0[k] = tmp[k];
            else if (pass == 1) xc1[k] = tmp[k];
        }
        pass++;
    }

    __shared__ float smem[8];
    float tot_sq = w4_block_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(tot_sq / (float)K + eps);

    pass = 0;
    for (int g = g_local; g < n_groups; g += 64) {
        float xv[8], wv[8];
        if (pass == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) xv[k] = xc0[k];
        } else if (pass == 1) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) xv[k] = xc1[k];
        } else {
            w4_unpack_8bf16(__ldg(x_row4 + g * 4 + sub), xv);
        }
        w4_unpack_8bf16(__ldg(w_row4 + g * 4 + sub), wv);

        float val[8];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            val[k] = xv[k] * inv_rms * wv[k];
            amax = fmaxf(amax, fabsf(val[k]));
        }
        // 4-lane sub-warp reduction (ONLY 2 shuffles!)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

        float d_sc = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q[8];
        int q_sum = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int qi = __float2int_rn(val[k] * inv_d);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[k] = qi;
            q_sum += qi;
        }
        q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 1);
        q_sum += __shfl_xor_sync(0xffffffffu, q_sum, 2);

        // Zero-shuffle even/odd register pack!
        int qe = (q[0] & 0xFF) | ((q[2] & 0xFF) << 8) | ((q[4] & 0xFF) << 16) | ((q[6] & 0xFF) << 24);
        int qo = (q[1] & 0xFF) | ((q[3] & 0xFF) << 8) | ((q[5] & 0xFF) << 16) | ((q[7] & 0xFF) << 24);
        BlockQ8_1* dst = q_row + g;
        dst->qs[sub * 2 + 0] = qe;
        dst->qs[sub * 2 + 1] = qo;
        if (sub == 0) {
            dst->d_f16 = w4_f32_to_f16(d_sc);
            dst->s_f16 = w4_f32_to_f16(d_sc * (float)q_sum);
        }
        pass++;
    }
}

// 2B. Fused RoPE + INT4 KV Write + Quest Page Bounds + Q INT8 Quant (1 launch!)
//     Grid: (n_head_q + n_head_kv,) = (56,), Block: (128,)
extern "C" __global__ void rope_kv_int4_write_quest_quant_q_dpos_kernel(
    const unsigned short* __restrict__ q_bf16,      // [48, 128] BF16
    const unsigned short* __restrict__ k_bf16,      // [8, 128]  BF16
    const unsigned short* __restrict__ v_bf16,      // [8, 128]  BF16
    const float* __restrict__ rope_cos,             // [max_ctx, 64] FP32
    const float* __restrict__ rope_sin,             // [max_ctx, 64] FP32
    unsigned char* __restrict__ k_int4,             // [max_ctx, 8, 64] UINT8
    unsigned char* __restrict__ v_int4,             // [max_ctx, 8, 64] UINT8
    unsigned short* __restrict__ k_sc_f16,          // [max_ctx, 8, 4]  UINT16
    unsigned short* __restrict__ v_sc_f16,          // [max_ctx, 8, 4]  UINT16
    signed char* __restrict__ k_pmin_i8,            // [max_pages, 8, 128] INT8
    signed char* __restrict__ k_pmax_i8,            // [max_pages, 8, 128] INT8
    unsigned short* __restrict__ k_psc_f16,         // [max_pages, 8]      UINT16
    const int* __restrict__ d_pos,                  // [1] INT32
    float* __restrict__ q_rot_out,                  // [48, 128] FP32
    int* __restrict__ q_i8_4,                       // [48, 32] INT32
    int* __restrict__ q_sum8_lane,                  // [48, 32] INT32
    float* __restrict__ q_scale_f32,                // [48, 4]  FP32
    float kq_scale,
    int n_head_q,
    int n_head_kv
) {
    int blk = blockIdx.x;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;
    int pos = __ldg(d_pos);
    const float* cos_p = rope_cos + (long long)pos * 64;
    const float* sin_p = rope_sin + (long long)pos * 64;

    __shared__ float sm_vec[128];
    __shared__ float sm_red[4];

    if (blk < n_head_q) {
        sm_vec[d] = bf16_to_f32(__ldg(q_bf16 + blk * 128 + d));
        __syncthreads();
        float qr;
        if (d < 64) {
            qr = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
        } else {
            int j = d - 64;
            qr = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
        }
        q_rot_out[blk * 128 + d] = qr;

        // Inline gqa6_quant_q_i8 right in registers!
        float qv = qr * kq_scale;
        float q_amax = w4_warp_max_xor(fabsf(qv));
        float qs = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
        float inv_qs = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
        int qi = max(-127, min(127, __float2int_rn(qv * inv_qs)));
        if (lane == 0) q_scale_f32[blk * 4 + warp] = qs;

        int q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        int q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        int q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            int out_lane = d >> 2;
            q_i8_4[blk * 32 + out_lane] = (qi & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            q_sum8_lane[blk * 32 + out_lane] = 8 * (qi + q1 + q2 + q3);
        }
    } else {
        int kh = blk - n_head_q;
        sm_vec[d] = bf16_to_f32(__ldg(k_bf16 + kh * 128 + d));
        __syncthreads();
        float kr;
        if (d < 64) {
            kr = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
        } else {
            int j = d - 64;
            kr = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
        }

        float k_amax = w4_warp_max_xor(fabsf(kr));
        float ks = fmaxf(k_amax * (1.0f / 7.0f), 1e-8f);
        int kq = __float2int_rn(kr / ks);
        kq = max(-7, min(7, kq)) + 8;
        int kq_odd = __shfl_down_sync(0xffffffffu, kq, 1);

        long long kv_slot = (long long)pos * n_head_kv + kh;
        if ((lane & 1) == 0) {
            k_int4[kv_slot * 64 + (d >> 1)] = (unsigned char)((kq & 0xFu) | ((kq_odd & 0xFu) << 4));
        }
        if (lane == 0) {
            k_sc_f16[kv_slot * 4 + warp] = w4_f32_to_f16(ks);
        }

        float xv = bf16_to_f32(__ldg(v_bf16 + kh * 128 + d));
        float v_amax = w4_warp_max_xor(fabsf(xv));
        float vs = fmaxf(v_amax * (1.0f / 7.0f), 1e-8f);
        int vq = __float2int_rn(xv / vs);
        vq = max(-7, min(7, vq)) + 8;
        int vq_odd = __shfl_down_sync(0xffffffffu, vq, 1);
        if ((lane & 1) == 0) {
            v_int4[kv_slot * 64 + (d >> 1)] = (unsigned char)((vq & 0xFu) | ((vq_odd & 0xFu) << 4));
        }
        if (lane == 0) {
            v_sc_f16[kv_slot * 4 + warp] = w4_f32_to_f16(vs);
        }

        int page = pos >> 5;
        int off = pos & 31;
        long long p_slot = (long long)page * n_head_kv + kh;
        if (off == 0) {
            if (lane == 0) sm_red[warp] = k_amax;
            __syncthreads();
            float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
            float psc = fmaxf(p_amax * (1.0f / 64.0f), 1e-6f);
            int qi = max(-127, min(127, __float2int_rn(kr / psc)));
            k_pmin_i8[p_slot * 128 + d] = (signed char)qi;
            k_pmax_i8[p_slot * 128 + d] = (signed char)qi;
            if (d == 0) k_psc_f16[p_slot] = w4_f32_to_f16(psc);
        } else if (off < 31) {
            float psc = w4_f16_to_f32(k_psc_f16[p_slot]);
            int qi = max(-127, min(127, __float2int_rn(kr / psc)));
            int mn = (int)k_pmin_i8[p_slot * 128 + d];
            int mx = (int)k_pmax_i8[p_slot * 128 + d];
            if (qi < mn) k_pmin_i8[p_slot * 128 + d] = (signed char)qi;
            if (qi > mx) k_pmax_i8[p_slot * 128 + d] = (signed char)qi;
        } else {
            __syncthreads();
            float fmin = 1e30f;
            float fmax = -1e30f;
            int byte_i = d >> 1;
            int nib_sh = (d & 1) << 2;
            int t_base = page << 5;
            for (int t = 0; t < 32; ++t) {
                long long s_t = (long long)(t_base + t) * n_head_kv + kh;
                unsigned char kb = k_int4[s_t * 64 + byte_i];
                float ks_t = w4_f16_to_f32(k_sc_f16[s_t * 4 + warp]);
                float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * ks_t;
                fmin = fminf(fmin, kv);
                fmax = fmaxf(fmax, kv);
            }
            float local_am = w4_warp_max_xor(fmaxf(fabsf(fmin), fabsf(fmax)));
            if (lane == 0) sm_red[warp] = local_am;
            __syncthreads();
            float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
            float psc = fmaxf(p_amax * (1.0f / 127.0f), 1e-6f);
            k_pmin_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmin / psc)));
            k_pmax_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmax / psc)));
            if (d == 0) k_psc_f16[p_slot] = w4_f32_to_f16(psc);
        }
    }
}

// 2C. Combine Split-KV Partial Outputs directly into BlockQ8_1 [192 * 36]
//     Grid: (n_head_q,) = (48,), Block: (128,) -> 4 warps = 4 Group-32s/head!
extern "C" __global__ void gqa6_int4_combine_q8_1_kernel(
    const float* __restrict__ partial_out,   // [48, n_splits, 128] FP32
    const float* __restrict__ partial_m,     // [48, n_splits] FP32
    const float* __restrict__ partial_l,     // [48, n_splits] FP32
    BlockQ8_1* __restrict__ out_q8,          // [48 * 4] BlockQ8_1
    int n_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = __ldg(partial_l + h * n_splits + sp);
        if (l > 0.0f) m_max = fmaxf(m_max, __ldg(partial_m + h * n_splits + sp));
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        long long idx = (long long)h * n_splits + sp;
        float l = __ldg(partial_l + idx);
        if (l > 0.0f) {
            float w = __expf(__ldg(partial_m + idx) - m_max);
            l_sum += l * w;
            acc = fmaf(__ldg(partial_out + idx * 128 + d), w, acc);
        }
    }

    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    w4_warp_quantize_q8_1(val, lane, out_q8 + h * 4 + warp);
}

// ============================================================================
// 3. Turbo 128K Quest Page Selector (uint4 16B loads, 32 pages/CTA, reg qhi/qlo!)
//    Stage 1: Grid=(n_head_kv=8, 16) = 128 CTAs, Block=(256,)
// ============================================================================
__device__ __forceinline__ float quest_score_4dims(
    unsigned int mn4, unsigned int mx4,
    float qh0, float ql0, float qh1, float ql1,
    float qh2, float ql2, float qh3, float ql3
) {
    float s = 0.0f;
    float mn0 = (float)(signed char)(mn4 & 0xFFu);
    float mx0 = (float)(signed char)(mx4 & 0xFFu);
    s += fmaxf((qh0 >= 0.0f ? qh0 * mx0 : qh0 * mn0), (ql0 >= 0.0f ? ql0 * mx0 : ql0 * mn0));

    float mn1 = (float)(signed char)((mn4 >> 8) & 0xFFu);
    float mx1 = (float)(signed char)((mx4 >> 8) & 0xFFu);
    s += fmaxf((qh1 >= 0.0f ? qh1 * mx1 : qh1 * mn1), (ql1 >= 0.0f ? ql1 * mx1 : ql1 * mn1));

    float mn2 = (float)(signed char)((mn4 >> 16) & 0xFFu);
    float mx2 = (float)(signed char)((mx4 >> 16) & 0xFFu);
    s += fmaxf((qh2 >= 0.0f ? qh2 * mx2 : qh2 * mn2), (ql2 >= 0.0f ? ql2 * mx2 : ql2 * mn2));

    float mn3 = (float)(signed char)((mn4 >> 24) & 0xFFu);
    float mx3 = (float)(signed char)((mx4 >> 24) & 0xFFu);
    s += fmaxf((qh3 >= 0.0f ? qh3 * mx3 : qh3 * mn3), (ql3 >= 0.0f ? ql3 * mx3 : ql3 * mn3));
    return s;
}

extern "C" __global__ void quest_page_score_fast_kernel(
    const float* __restrict__ q_rot,              // [48, 128] FP32
    const signed char* __restrict__ k_pmin_i8,    // [max_pages, 8, 128] INT8
    const signed char* __restrict__ k_pmax_i8,    // [max_pages, 8, 128] INT8
    const unsigned short* __restrict__ k_psc_f16, // [max_pages, 8] UINT16
    const int* __restrict__ d_pos,                // [1] INT32
    float* __restrict__ cand_scores,              // [8, 128] FP32
    int* __restrict__ cand_ids,                   // [8, 128] INT32
    int n_head_kv,
    int top_p,
    int sink_pages,
    int local_pages
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;  // 0..15
    int tid = threadIdx.x;
    int lane = tid & 31;  // 0..31 -> 4 dims [lane*4 .. lane*4+3] = 1 single 128B cache line!
    int warp = tid >> 5;  // 0..7  -> 8 warps = 8 pages in parallel, 100% coalesced!

    int pos = __ldg(d_pos);
    int n_pages = (pos >> 5) + 1;
    int max_sel = top_p + sink_pages + local_pages;
    if (n_pages <= max_sel) return;

    int mid_start = sink_pages;
    int mid_end = n_pages - local_pages;
    int n_mid = mid_end - mid_start;
    int chunk = (n_mid + 15) >> 4;
    int p_start = mid_start + sp * chunk;
    int p_end = min(p_start + chunk, mid_end);
    int slice_len = max(0, p_end - p_start);

    // Precompute ONLY 4 dims per lane in 8 registers (100% occupancy, ZERO SMEM reads!)
    float qh0, ql0, qh1, ql1, qh2, ql2, qh3, ql3;
    int d0 = lane * 4;
    {
        float hi[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        float lo[4] = { 1e30f,  1e30f,  1e30f,  1e30f};
        #pragma unroll
        for (int qh_i = 0; qh_i < 6; ++qh_i) {
            float4 qv = __ldg((const float4*)(q_rot + (kh * 6 + qh_i) * 128 + d0));
            hi[0] = fmaxf(hi[0], qv.x); lo[0] = fminf(lo[0], qv.x);
            hi[1] = fmaxf(hi[1], qv.y); lo[1] = fminf(lo[1], qv.y);
            hi[2] = fmaxf(hi[2], qv.z); lo[2] = fminf(lo[2], qv.z);
            hi[3] = fmaxf(hi[3], qv.w); lo[3] = fminf(lo[3], qv.w);
        }
        qh0 = hi[0]; ql0 = lo[0];
        qh1 = hi[1]; ql1 = lo[1];
        qh2 = hi[2]; ql2 = lo[2];
        qh3 = hi[3]; ql3 = lo[3];
    }

    __shared__ float sm_sc[256];
    __shared__ float sm_wval[32];  // 8 warps * top-4 = 32 candidates
    __shared__ int sm_widx[32];

    for (int i = warp; i < slice_len; i += 8) {
        int p = p_start + i;
        long long p_slot = (long long)p * n_head_kv + kh;
        unsigned int mn4 = __ldg((const unsigned int*)(k_pmin_i8 + p_slot * 128 + d0));
        unsigned int mx4 = __ldg((const unsigned int*)(k_pmax_i8 + p_slot * 128 + d0));
        float psc = w4_f16_to_f32(__ldg(k_psc_f16 + p_slot));
        float part = quest_score_4dims(mn4, mx4, qh0, ql0, qh1, ql1, qh2, ql2, qh3, ql3);
        float sc = w4_warp_sum_down(part) * psc;
        if (lane == 0) sm_sc[i] = sc;
    }
    __syncthreads();

    // Fast 2-level Top-8: each warp finds its Top-4 (0 __syncthreads!), then warp 0 finds Top-8 of 32 (0 __syncthreads!)
    float my_v = (tid < slice_len) ? sm_sc[tid] : -1e38f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = my_v;
        int bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        int win = __shfl_sync(0xffffffffu, bi, 0);
        if (lane == 0) { sm_wval[warp * 4 + k] = bv; sm_widx[warp * 4 + k] = win; }
        if (tid == win) my_v = -1e38f;
    }
    __syncthreads();

    if (warp == 0) {
        int out_base = kh * 128 + sp * 8;
        float v = sm_wval[lane];
        int id = sm_widx[lane];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = v;
            int bi = id;
            int bl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                int oi = __shfl_down_sync(0xffffffffu, bi, off);
                int ol = __shfl_down_sync(0xffffffffu, bl, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
            }
            int win_l = __shfl_sync(0xffffffffu, bl, 0);
            if (lane == 0) {
                cand_scores[out_base + k] = bv;
                cand_ids[out_base + k] = (bi < slice_len) ? (p_start + bi) : -1;
            }
            if (lane == win_l) v = -1e38f;
        }
    }
}

// Fast 1-warp (0 __syncthreads!) Stage-2 Merge: 128 candidates -> top_p + sink + local
// Grid: (n_head_kv=8,), Block: (32,) -> each lane holds 4 candidates in registers!
extern "C" __global__ void quest_page_merge_fast_kernel(
    const float* __restrict__ cand_scores, // [8, 128] FP32
    const int* __restrict__ cand_ids,      // [8, 128] INT32
    const int* __restrict__ d_pos,         // [1] INT32
    int* __restrict__ sel_pages_out,       // [8, max_sel] INT32
    int* __restrict__ d_n_pages_out,       // [1] INT32
    int top_p,
    int sink_pages,
    int local_pages
) {
    int kh = blockIdx.x;
    int lane = threadIdx.x;  // 0..31

    int pos = __ldg(d_pos);
    int n_pages = (pos >> 5) + 1;
    int max_sel = top_p + sink_pages + local_pages;
    int* out_row = sel_pages_out + (long long)kh * max_sel;

    if (n_pages <= max_sel) {
        for (int p = lane; p < n_pages; p += 32) out_row[p] = p;
        if (kh == 0 && lane == 0) d_n_pages_out[0] = n_pages;
        return;
    }

    int mid_end = n_pages - local_pages;
    if (lane < sink_pages) out_row[lane] = lane;
    if (lane < local_pages) out_row[sink_pages + top_p + lane] = mid_end + lane;

    float v[4];
    int id[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __ldg(cand_scores + kh * 128 + j * 32 + lane);
        id[j] = __ldg(cand_ids + kh * 128 + j * 32 + lane);
    }

    for (int k = 0; k < top_p; ++k) {
        // Best of this lane's 4 candidates
        float bv = v[0]; int bi = id[0]; int bj = 0;
        if (v[1] > bv || (v[1] == bv && id[1] < bi)) { bv = v[1]; bi = id[1]; bj = 1; }
        if (v[2] > bv || (v[2] == bv && id[2] < bi)) { bv = v[2]; bi = id[2]; bj = 2; }
        if (v[3] > bv || (v[3] == bv && id[3] < bi)) { bv = v[3]; bi = id[3]; bj = 3; }

        int bl = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            int ol = __shfl_down_sync(0xffffffffu, bl, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
        }
        int win_l = __shfl_sync(0xffffffffu, bl, 0);
        if (lane == 0) out_row[sink_pages + k] = bi;
        if (lane == win_l) {
            if (bj == 0) v[0] = -1e38f;
            else if (bj == 1) v[1] = -1e38f;
            else if (bj == 2) v[2] = -1e38f;
            else v[3] = -1e38f;
        }
    }
    if (kh == 0 && lane == 0) d_n_pages_out[0] = max_sel;
}

// ============================================================================
// 4. Wave 5 M=4 Exact Causal Shared-KV Verification Attention -> BlockQ8_1
//    All 4 tokens at pos..pos+3 have already written their K/V to k_int4/v_int4.
// ============================================================================

// 4A. Quantize Q_rot_m4 [4, 48, 128] -> q_i8_4 [4, 48, 32], q_sum8 [4, 48, 32], q_scale [4, 48, 4]
//     Grid: (48, 4), Block: (128,)
extern "C" __global__ void gqa6_quant_q_i8_m4_kernel(
    const float* __restrict__ q_rot_m4,     // [4, 48, 128] FP32
    int* __restrict__ q_i8_4,               // [4, 48, 32]  INT32
    int* __restrict__ q_sum8_lane,          // [4, 48, 32]  INT32
    float* __restrict__ q_scale_f32,        // [4, 48, 4]   FP32
    float kq_scale,
    int n_head_q
) {
    int h = blockIdx.x;
    int m = blockIdx.y;  // 0..3
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;

    long long mh = (long long)m * n_head_q + h;
    float qv = __ldg(q_rot_m4 + mh * 128 + d) * kq_scale;
    float q_amax = w4_warp_max_xor(fabsf(qv));
    float qs = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
    float inv_qs = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(qv * inv_qs)));

    if (lane == 0) q_scale_f32[mh * 4 + warp] = qs;

    int q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    int q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    int q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    if ((lane & 3) == 0) {
        int out_lane = d >> 2;
        q_i8_4[mh * 32 + out_lane] = (qi & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        q_sum8_lane[mh * 32 + out_lane] = 8 * (qi + q1 + q2 + q3);
    }
}

// 4B. Shared-KV Split-KV Flash-Decode for M=4 Causal Verification
//     Grid: (n_head_kv=8, n_splits), Block: (192,) = 6 warps (6 Q heads!)
//     Main loop clamps every selected page to t < pos (0..pos-1 -> valid for all m=0..3!).
//     On sp == 0, explicitly loads tail tokens pos..pos+3 and applies causal mask ti <= m!
extern "C" __global__ void gqa6_int4_verify_m4_split_kernel(
    const int* __restrict__ q_i8_4,              // [4, 48, 32] INT32
    const int* __restrict__ q_sum8_lane,         // [4, 48, 32] INT32
    const float* __restrict__ q_scale_f32,       // [4, 48, 4]  FP32
    const unsigned char* __restrict__ k_int4,    // [max_ctx, 8, 64] UINT8
    const unsigned char* __restrict__ v_int4,    // [max_ctx, 8, 64] UINT8
    const unsigned short* __restrict__ k_sc_f16, // [max_ctx, 8, 4]  UINT16
    const unsigned short* __restrict__ v_sc_f16, // [max_ctx, 8, 4]  UINT16
    const int* __restrict__ sel_pages,           // [8, max_sel] INT32
    const int* __restrict__ d_n_pages,           // [1] INT32
    const int* __restrict__ d_pos,               // [1] INT32
    float* __restrict__ partial_out,             // [4, 48, n_splits, 128] FP32
    float* __restrict__ partial_m,               // [4, 48, n_splits] FP32
    float* __restrict__ partial_l,               // [4, 48, n_splits] FP32
    int n_head_q,
    int n_head_kv,
    int max_sel,
    int n_splits
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 3;
    int h = kh * 6 + warp_id;

    int n_pages = __ldg(d_n_pages);
    int pos = __ldg(d_pos);
    int chunk = (n_pages + n_splits - 1) / n_splits;
    int p_start = sp * chunk;
    int p_end = min(p_start + chunk, n_pages);

    int q4[4], q_sum8[4];
    float q_sc[4];
    float m_i[4], l_i[4];
    float acc0[4], acc1[4], acc2[4], acc3[4];

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        long long mh = (long long)m * n_head_q + h;
        q4[m] = __ldg(q_i8_4 + mh * 32 + lane);
        q_sum8[m] = __ldg(q_sum8_lane + mh * 32 + lane);
        q_sc[m] = __ldg(q_scale_f32 + mh * 4 + grp);
        m_i[m] = -1e30f;
        l_i[m] = 0.0f;
        acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
    }

    __shared__ unsigned short sm_k[32][32];
    __shared__ unsigned short sm_v[32][32];
    __shared__ float sm_ks[32][4];
    __shared__ float sm_vs[32][4];

    // 1. Selected pages strictly < pos (100% shared across all 4 tokens!)
    for (int pi = p_start; pi < p_end; ++pi) {
        int page = __ldg(sel_pages + (long long)kh * max_sel + pi);
        int page_t0 = page << 5;
        int tile_len = min(32, pos - page_t0);  // strictly < pos!
        if (tile_len <= 0) continue;

        for (int idx = tid; idx < 128; idx += 192) {
            int ti = idx >> 2;
            int u4 = idx & 3;
            if (ti < tile_len) {
                long long kv_slot = (long long)(page_t0 + ti) * n_head_kv + kh;
                uint4 kv = __ldg((const uint4*)(k_int4 + kv_slot * 64 + u4 * 16));
                unsigned int* dstk = (unsigned int*)(&sm_k[ti][u4 * 8]);
                dstk[0] = kv.x; dstk[1] = kv.y; dstk[2] = kv.z; dstk[3] = kv.w;
                sm_ks[ti][u4] = w4_f16_to_f32(__ldg(k_sc_f16 + kv_slot * 4 + u4));

                uint4 vv = __ldg((const uint4*)(v_int4 + kv_slot * 64 + u4 * 16));
                unsigned int* dstv = (unsigned int*)(&sm_v[ti][u4 * 8]);
                dstv[0] = vv.x; dstv[1] = vv.y; dstv[2] = vv.z; dstv[3] = vv.w;
                sm_vs[ti][u4] = w4_f16_to_f32(__ldg(v_sc_f16 + kv_slot * 4 + u4));
            }
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            unsigned int kw = (unsigned int)sm_k[ti][lane];
            int k4 = (int)((kw & 0x0Fu) | ((kw & 0xF0u) << 4) | ((kw & 0x0F00u) << 8) | ((kw & 0xF000u) << 12));
            float ks = sm_ks[ti][grp];
            float vs = sm_vs[ti][grp];
            unsigned int vw = (unsigned int)sm_v[ti][lane];
            float v0 = (float)((int)((vw >>  0) & 0xFu) - 8) * vs;
            float v1 = (float)((int)((vw >>  4) & 0xFu) - 8) * vs;
            float v2 = (float)((int)((vw >>  8) & 0xFu) - 8) * vs;
            float v3 = (float)((int)((vw >> 12) & 0xFu) - 8) * vs;

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int dot = w4_dp4a(k4, q4[m], 0);
                float part = (float)(dot - q_sum8[m]) * (q_sc[m] * ks);
                float score = w4_warp_sum_xor(part);

                float m_new = fmaxf(m_i[m], score);
                float alpha = (l_i[m] > 0.0f) ? __expf(m_i[m] - m_new) : 0.0f;
                float p_w = __expf(score - m_new);

                acc0[m] = fmaf(alpha, acc0[m], p_w * v0);
                acc1[m] = fmaf(alpha, acc1[m], p_w * v1);
                acc2[m] = fmaf(alpha, acc2[m], p_w * v2);
                acc3[m] = fmaf(alpha, acc3[m], p_w * v3);
                l_i[m] = fmaf(alpha, l_i[m], p_w);
                m_i[m] = m_new;
            }
        }
        __syncthreads();
    }

    // 2. Tail causal window [pos .. pos+3] on sp == 0 (handles ANY page boundary!)
    if (sp == 0) {
        if (tid < 16) {
            int ti = tid >> 2;  // 0..3
            int u4 = tid & 3;   // 0..3
            long long kv_slot = (long long)(pos + ti) * n_head_kv + kh;
            uint4 kv = __ldg((const uint4*)(k_int4 + kv_slot * 64 + u4 * 16));
            unsigned int* dstk = (unsigned int*)(&sm_k[ti][u4 * 8]);
            dstk[0] = kv.x; dstk[1] = kv.y; dstk[2] = kv.z; dstk[3] = kv.w;
            sm_ks[ti][u4] = w4_f16_to_f32(__ldg(k_sc_f16 + kv_slot * 4 + u4));

            uint4 vv = __ldg((const uint4*)(v_int4 + kv_slot * 64 + u4 * 16));
            unsigned int* dstv = (unsigned int*)(&sm_v[ti][u4 * 8]);
            dstv[0] = vv.x; dstv[1] = vv.y; dstv[2] = vv.z; dstv[3] = vv.w;
            sm_vs[ti][u4] = w4_f16_to_f32(__ldg(v_sc_f16 + kv_slot * 4 + u4));
        }
        __syncthreads();

        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            unsigned int kw = (unsigned int)sm_k[ti][lane];
            int k4 = (int)((kw & 0x0Fu) | ((kw & 0xF0u) << 4) | ((kw & 0x0F00u) << 8) | ((kw & 0xF000u) << 12));
            float ks = sm_ks[ti][grp];
            float vs = sm_vs[ti][grp];
            unsigned int vw = (unsigned int)sm_v[ti][lane];
            float v0 = (float)((int)((vw >>  0) & 0xFu) - 8) * vs;
            float v1 = (float)((int)((vw >>  4) & 0xFu) - 8) * vs;
            float v2 = (float)((int)((vw >>  8) & 0xFu) - 8) * vs;
            float v3 = (float)((int)((vw >> 12) & 0xFu) - 8) * vs;

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (ti <= m) {
                    int dot = w4_dp4a(k4, q4[m], 0);
                    float part = (float)(dot - q_sum8[m]) * (q_sc[m] * ks);
                    float score = w4_warp_sum_xor(part);

                    float m_new = fmaxf(m_i[m], score);
                    float alpha = (l_i[m] > 0.0f) ? __expf(m_i[m] - m_new) : 0.0f;
                    float p_w = __expf(score - m_new);

                    acc0[m] = fmaf(alpha, acc0[m], p_w * v0);
                    acc1[m] = fmaf(alpha, acc1[m], p_w * v1);
                    acc2[m] = fmaf(alpha, acc2[m], p_w * v2);
                    acc3[m] = fmaf(alpha, acc3[m], p_w * v3);
                    l_i[m] = fmaf(alpha, l_i[m], p_w);
                    m_i[m] = m_new;
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        long long p_base = ((long long)m * n_head_q + h) * n_splits + sp;
        float4* dst4 = (float4*)(partial_out + p_base * 128 + lane * 4);
        dst4[0] = make_float4(acc0[m], acc1[m], acc2[m], acc3[m]);
        if (lane == 0) {
            partial_m[p_base] = m_i[m];
            partial_l[p_base] = l_i[m];
        }
    }
}

// 4C. Combine M=4 Split-KV Partial Outputs directly into out_q8_m4 [4, 192] BlockQ8_1
//     Grid: (n_head_q=48, 4), Block: (128,)
extern "C" __global__ void gqa6_int4_verify_m4_combine_q8_1_kernel(
    const float* __restrict__ partial_out,   // [4, 48, n_splits, 128] FP32
    const float* __restrict__ partial_m,     // [4, 48, n_splits] FP32
    const float* __restrict__ partial_l,     // [4, 48, n_splits] FP32
    BlockQ8_1* __restrict__ out_q8_m4,       // [4, 48 * 4] BlockQ8_1
    int n_head_q,
    int n_splits
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;

    long long mh = (long long)m * n_head_q + h;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = __ldg(partial_l + mh * n_splits + sp);
        if (l > 0.0f) m_max = fmaxf(m_max, __ldg(partial_m + mh * n_splits + sp));
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        long long idx = mh * n_splits + sp;
        float l = __ldg(partial_l + idx);
        if (l > 0.0f) {
            float w = __expf(__ldg(partial_m + idx) - m_max);
            l_sum += l * w;
            acc = fmaf(__ldg(partial_out + idx * 128 + d), w, acc);
        }
    }

    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    w4_warp_quantize_q8_1(val, lane, out_q8_m4 + mh * 4 + warp);
}
"""

_W4_MOD: Optional[CudaModule] = None


def _get_w4_module() -> CudaModule:
    global _W4_MOD
    if _W4_MOD is None:
        os.makedirs(PTX_CACHE_DIR_NANBEIGE, exist_ok=True)
        _W4_MOD = compile_and_load(
            _WAVE4_CUDA_SRC,
            name="nanbeige_wave4_kernels_v7",
            cache_dir=PTX_CACHE_DIR_NANBEIGE,
        )
    return _W4_MOD


# ============================================================================
# Python Wrappers — 1. Asymmetric Group-64 Q3_1 (3.50 bpw)
# ============================================================================

def quantize_q3_1_g64_gpu(
    w_f32_or_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] (K % 64 == 0) weight matrix to Asymmetric Group-64 Q3_1 (3.50 bpw).

    Returns (w_lo2 [N, K//4] uint8, w_hi1 [N, K//8] uint8, w_sc [N, K//64] fp16, w_mn [N, K//64] fp16).
    """
    if w_f32_or_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got {tuple(w_f32_or_bf16.shape)}")
    N, K = int(w_f32_or_bf16.shape[0]), int(w_f32_or_bf16.shape[1])
    if K % 64 != 0:
        raise ValueError(f"K={K} must be divisible by 64")
    n_g64 = K // 64

    w = w_f32_or_bf16.detach().float().view(N, n_g64, 64)
    w_min = w.amin(dim=-1)
    w_max = w.amax(dim=-1)
    w_sc = ((w_max - w_min) / 7.0).clamp(min=0.0).to(torch.float16)
    w_mn = w_min.to(torch.float16)

    s_f32 = w_sc.float().unsqueeze(-1)
    m_f32 = w_mn.float().unsqueeze(-1)
    inv_s = torch.where(s_f32 > 0, 1.0 / s_f32, torch.zeros_like(s_f32))
    q = torch.round((w - m_f32) * inv_s).clamp(0, 7).to(torch.int32)  # [N, n_g64, 64]

    # Split into two Group-32 sub-blocks: [N, n_g64, 2, 32]
    q_sb = q.view(N, n_g64, 2, 32)
    q_lo = q_sb & 3           # [N, n_g64, 2, 32]
    q_hi = (q_sb >> 2) & 1    # [N, n_g64, 2, 32]

    # Pack lo2: 16 even -> uint32 lo_e, 16 odd -> uint32 lo_o (1 uint4 = 4 uint32 per Group-64)
    shifts_lo = torch.arange(0, 32, 2, device=w.device, dtype=torch.int32)  # [16]
    lo_e = (q_lo[:, :, :, 0::2] << shifts_lo).sum(dim=-1, dtype=torch.int32)  # [N, n_g64, 2]
    lo_o = (q_lo[:, :, :, 1::2] << shifts_lo).sum(dim=-1, dtype=torch.int32)  # [N, n_g64, 2]
    w_lo2_i32 = torch.stack([lo_e, lo_o], dim=-1).reshape(N, n_g64 * 4).contiguous()
    w_lo2 = w_lo2_i32.view(torch.uint8).reshape(N, K // 4).contiguous()

    # Pack hi1: bits 0..15 = even 0,2..30, bits 16..31 = odd 1,3..31 (1 uint2 = 2 uint32 per Group-64)
    shifts_hi_e = torch.arange(0, 16, device=w.device, dtype=torch.int32)
    shifts_hi_o = torch.arange(16, 32, device=w.device, dtype=torch.int32)
    hi_e = (q_hi[:, :, :, 0::2] << shifts_hi_e).sum(dim=-1, dtype=torch.int32)
    hi_o = (q_hi[:, :, :, 1::2] << shifts_hi_o).sum(dim=-1, dtype=torch.int32)
    w_hi1_i32 = (hi_e | hi_o).reshape(N, n_g64 * 2).contiguous()
    w_hi1 = w_hi1_i32.view(torch.uint8).reshape(N, K // 8).contiguous()

    return w_lo2, w_hi1, w_sc.contiguous(), w_mn.contiguous()


def dequantize_q3_1_g64_gpu(
    w_lo2: torch.Tensor,
    w_hi1: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 dequantization reference for Asymmetric Group-64 Q3_1."""
    N = int(w_lo2.shape[0])
    K = int(w_lo2.shape[1]) * 4
    n_g64 = K // 64
    device = w_lo2.device

    lo_i32 = w_lo2.contiguous().view(torch.int32).view(N, n_g64, 2, 2)  # [..., sb, even/odd]
    hi_i32 = w_hi1.contiguous().view(torch.int32).view(N, n_g64, 2)     # [..., sb]

    shifts_lo = torch.arange(0, 32, 2, device=device, dtype=torch.int32)
    shifts_hi_e = torch.arange(0, 16, device=device, dtype=torch.int32)
    shifts_hi_o = torch.arange(16, 32, device=device, dtype=torch.int32)

    q_e = ((lo_i32[:, :, :, 0].unsqueeze(-1) >> shifts_lo) & 3) | (
        (((hi_i32.unsqueeze(-1) >> shifts_hi_e) & 1) << 2)
    )
    q_o = ((lo_i32[:, :, :, 1].unsqueeze(-1) >> shifts_lo) & 3) | (
        (((hi_i32.unsqueeze(-1) >> shifts_hi_o) & 1) << 2)
    )
    q = torch.stack([q_e, q_o], dim=-1).reshape(N, n_g64, 64).float()
    return (q * w_sc.float().unsqueeze(-1) + w_mn.float().unsqueeze(-1)).reshape(N, K)


def repack_q4_1_to_q3_1_g64(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize Q4_1 -> quantize to Asymmetric Group-64 Q3_1 in one call."""
    w_f32 = dequantize_q4_1_gpu(w_q4, w_sc, w_mn)
    return quantize_q3_1_g64_gpu(w_f32)


def repack_q4_1_to_q3_1_g64_chunked(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    chunk_rows: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked Q4_1 -> Q3_1 Group-64 repacker for large matrices (e.g. lm_head [166144, 3072], < 200 MB peak)."""
    N = int(w_q4.shape[0])
    K = int(w_q4.shape[1]) * 2
    if K % 64 != 0:
        raise ValueError(f"K={K} must be divisible by 64")
    device = w_q4.device
    w_lo2 = torch.empty((N, K // 4), device=device, dtype=torch.uint8)
    w_hi1 = torch.empty((N, K // 8), device=device, dtype=torch.uint8)
    w_sc_out = torch.empty((N, K // 64), device=device, dtype=torch.float16)
    w_mn_out = torch.empty((N, K // 64), device=device, dtype=torch.float16)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        lo_c, hi_c, sc_c, mn_c = repack_q4_1_to_q3_1_g64(w_q4[r0:r1], w_sc[r0:r1], w_mn[r0:r1])
        w_lo2[r0:r1].copy_(lo_c)
        w_hi1[r0:r1].copy_(hi_c)
        w_sc_out[r0:r1].copy_(sc_c)
        w_mn_out[r0:r1].copy_(mn_c)
    return w_lo2, w_hi1, w_sc_out, w_mn_out


def q3_1_g64_dp4a_gemv(
    w_lo2: torch.Tensor,
    w_hi1: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_bf16: Optional[torch.Tensor],
    N: int,
    K: int,
) -> torch.Tensor:
    """Asymmetric Group-64 Q3_1 __dp4a GEMV (ADD_RES=0, T in {1,2,3,4}, 16-lane half-warps for K<=3072)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out_bf16 is None:
        out_bf16 = torch.empty((N,) if T == 1 else (T, N), device=x_q8.device, dtype=torch.bfloat16)
    if K <= 3072:
        kname = (
            "q3_1_g64_gemv_t1_s16_kernel"
            if T == 1
            else ("q3_1_g64_gemv_t4_s16_kernel" if T == 4 else "q3_1_g64_gemv_tm_s16_kernel")
        )
        grid_x = (N + 7) // 8
    else:
        kname = (
            "q3_1_g64_gemv_t1_kernel"
            if T == 1
            else ("q3_1_g64_gemv_t4_kernel" if T == 4 else "q3_1_g64_gemv_tm_kernel")
        )
        grid_x = ((N + 3) // 4) if T == 1 else ((N + 15) // 16)
    k = _get_w4_module().get_kernel(kname)
    k.launch((grid_x,), (128,), (w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T)))
    return out_bf16


def q3_1_g64_fused_qkv_gemv(
    wq_lo2: torch.Tensor, wq_hi1: torch.Tensor, wq_sc: torch.Tensor, wq_mn: torch.Tensor,
    wk_lo2: torch.Tensor, wk_hi1: torch.Tensor, wk_sc: torch.Tensor, wk_mn: torch.Tensor,
    wv_lo2: torch.Tensor, wv_hi1: torch.Tensor, wv_sc: torch.Tensor, wv_mn: torch.Tensor,
    x_q8: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    q_dim: int = 6144,
    kv_dim: int = 1024,
    K: int = 3072,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch fused Q+K+V Asymmetric Group-64 Q3_1 __dp4a GEMV (16-lane half-warps, T in 1..4, CUDAGraph-safe)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    total_rows = q_dim + 2 * kv_dim
    kname = (
        "q3_1_g64_fused_qkv_t1_kernel"
        if T == 1
        else ("q3_1_g64_fused_qkv_t4_kernel" if T == 4 else "q3_1_g64_fused_qkv_tm_kernel")
    )
    k = _get_w4_module().get_kernel(kname)
    k.launch(
        ((total_rows + 7) // 8,),
        (128,),
        (
            wq_lo2, wq_hi1, wq_sc, wq_mn,
            wk_lo2, wk_hi1, wk_sc, wk_mn,
            wv_lo2, wv_hi1, wv_sc, wv_mn,
            x_q8, q_out, k_out, v_out,
            int(q_dim), int(kv_dim), int(K), int(T),
        ),
    )
    return q_out, k_out, v_out


def q3_1_g64_fused_gate_up_swiglu_q8_1(
    wg_lo2: torch.Tensor, wg_hi1: torch.Tensor, wg_sc: torch.Tensor, wg_mn: torch.Tensor,
    wu_lo2: torch.Tensor, wu_hi1: torch.Tensor, wu_sc: torch.Tensor, wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_q8_10752: Optional[torch.Tensor] = None,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """1-launch fused Gate+Up+SwiGLU+BlockQ8_1 Asymmetric Group-64 Q3_1 __dp4a (T in 1..4, CUDAGraph-safe)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out_q8_10752 is None:
        out_shape = ((N // 32) * Q8_1_BLOCK_BYTES,) if T == 1 else (T, (N // 32) * Q8_1_BLOCK_BYTES)
        out_q8_10752 = torch.empty(out_shape, device=x_q8.device, dtype=torch.uint8)
    kname = (
        "q3_1_g64_fused_gate_up_swiglu_q8_1_t1_kernel"
        if T == 1
        else ("q3_1_g64_fused_gate_up_swiglu_q8_1_t4_kernel" if T == 4 else "q3_1_g64_fused_gate_up_swiglu_q8_1_tm_kernel")
    )
    k = _get_w4_module().get_kernel(kname)
    k.launch(
        (N // 32,),
        (256,),
        (wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8_10752, int(N), int(K), int(T)),
    )
    return out_q8_10752


def q3_1_g64_gemv_add_res(
    wd_lo2: torch.Tensor, wd_hi1: torch.Tensor, wd_sc: torch.Tensor, wd_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    N: int = 3072,
    K: int = 10752,
) -> torch.Tensor:
    """Asymmetric Group-64 Q3_1 __dp4a GEMV + in-place BF16 residual add (T in 1..4, CUDAGraph-safe)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    kname = (
        "q3_1_g64_gemv_add_res_t1_kernel"
        if T == 1
        else ("q3_1_g64_gemv_add_res_t4_kernel" if T == 4 else "q3_1_g64_gemv_add_res_tm_kernel")
    )
    k = _get_w4_module().get_kernel(kname)
    grid_x = ((N + 3) // 4) if T == 1 else ((N + 15) // 16)
    k.launch(
        (grid_x,),
        (128,),
        (wd_lo2, wd_hi1, wd_sc, wd_mn, x_q8, res_bf16, int(N), int(K), int(T)),
    )
    return res_bf16


# ============================================================================
# Python Wrappers — 2. Zero-Glue Fusions
# ============================================================================

def rmsnorm_q8_1_vec4(
    x_bf16: torch.Tensor,
    norm_w_bf16: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Vectorized uint4 (8 BF16/thread) RMSNorm + zero-shuffle Group-32 BlockQ8_1 (T in 1..4, CUDAGraph-safe)."""
    if x_bf16.ndim == 1:
        T, K = 1, int(x_bf16.shape[0])
        out_shape = ((K // 32) * Q8_1_BLOCK_BYTES,)
    elif x_bf16.ndim == 2:
        T, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        out_shape = (T, (K // 32) * Q8_1_BLOCK_BYTES)
    else:
        raise ValueError(f"Expected 1D or 2D x_bf16, got {tuple(x_bf16.shape)}")
    if out_q8 is None:
        out_q8 = torch.empty(out_shape, device=x_bf16.device, dtype=torch.uint8)
    k = _get_w4_module().get_kernel("rmsnorm_q8_1_vec4_kernel")
    k.launch((T,), (256,), (x_bf16, norm_w_bf16, out_q8, int(K), float(eps)))
    return out_q8


def rope_kv_int4_write_quest_quant_q_dpos(
    q_bf16: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_sc_f16: torch.Tensor,
    v_sc_f16: torch.Tensor,
    k_pmin_i8: torch.Tensor,
    k_pmax_i8: torch.Tensor,
    k_psc_f16: torch.Tensor,
    d_pos: torch.Tensor,
    q_rot_out: torch.Tensor,
    scratch: GQA6Int4Scratch,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    kq_scale: Optional[float] = None,
) -> torch.Tensor:
    """1-launch RoPE + INT4 KV Write + Quest Page Update + GQA-6 Q INT8 Quant (CUDAGraph-safe)."""
    if kq_scale is None:
        kq_scale = 1.0 / math.sqrt(128.0)
    k = _get_w4_module().get_kernel("rope_kv_int4_write_quest_quant_q_dpos_kernel")
    k.launch(
        (n_head_q + n_head_kv,),
        (128,),
        (
            q_bf16, k_bf16, v_bf16, rope_cos, rope_sin,
            k_int4, v_int4, k_sc_f16, v_sc_f16,
            k_pmin_i8, k_pmax_i8, k_psc_f16, d_pos, q_rot_out,
            scratch.q_i8_4, scratch.q_sum8_lane, scratch.q_scale_f32,
            float(kq_scale), int(n_head_q), int(n_head_kv),
        ),
    )
    return q_rot_out


def gqa6_int4_sparse_attn_q8_out_dpos(
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_sc_f16: torch.Tensor,
    v_sc_f16: torch.Tensor,
    sel_pages: torch.Tensor,
    d_n_pages: torch.Tensor,
    d_pos: torch.Tensor,
    out_q8_6144: torch.Tensor,
    scratch: GQA6Int4Scratch,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    n_splits: int = 16,
) -> torch.Tensor:
    """2-launch GQA 6:1 Shared-KV INT4 Sparse Attn -> BlockQ8_1 (skips quant_q + fuses output Q8_1!)."""
    from nanbeige_kernels import _get_nb_module

    max_sel = int(sel_pages.shape[1])
    _get_nb_module().get_kernel("gqa6_int4_sparse_attn_split_kernel").launch(
        (n_head_kv, n_splits),
        (192,),
        (
            scratch.q_i8_4, scratch.q_sum8_lane, scratch.q_scale_f32,
            k_int4, v_int4, k_sc_f16, v_sc_f16,
            sel_pages, d_n_pages, d_pos,
            scratch.partial_out, scratch.partial_m, scratch.partial_l,
            int(n_head_kv), int(max_sel), int(n_splits),
        ),
    )
    _get_w4_module().get_kernel("gqa6_int4_combine_q8_1_kernel").launch(
        (n_head_q,),
        (128,),
        (scratch.partial_out, scratch.partial_m, scratch.partial_l, out_q8_6144, int(n_splits)),
    )
    return out_q8_6144


# ============================================================================
# Python Wrappers — 3. Turbo 128K Quest + Wave 5 M=4 Verification Attention
# ============================================================================

def quest_page_select_fast_dpos(
    q_rot: torch.Tensor,
    k_pmin_i8: torch.Tensor,
    k_pmax_i8: torch.Tensor,
    k_psc_f16: torch.Tensor,
    d_pos: torch.Tensor,
    sel_pages_out: torch.Tensor,
    d_n_pages_out: torch.Tensor,
    top_p: int = 32,
    sink_pages: int = 2,
    local_pages: int = 6,
    n_head_kv: int = 8,
) -> torch.Tensor:
    """Turbo uint4 128K Quest Page Selector (32 pages/CTA, register-cached qhi/qlo, CUDAGraph-safe)."""
    from nanbeige_kernels import _get_nb_module, _get_quest_scratch

    cand_scores, cand_ids = _get_quest_scratch(q_rot.device, n_head_kv)
    _get_w4_module().get_kernel("quest_page_score_fast_kernel").launch(
        (n_head_kv, 16),
        (256,),
        (
            q_rot, k_pmin_i8, k_pmax_i8, k_psc_f16, d_pos,
            cand_scores, cand_ids,
            int(n_head_kv), int(top_p), int(sink_pages), int(local_pages),
        ),
    )
    _get_w4_module().get_kernel("quest_page_merge_fast_kernel").launch(
        (n_head_kv,),
        (32,),
        (
            cand_scores, cand_ids, d_pos,
            sel_pages_out, d_n_pages_out,
            int(top_p), int(sink_pages), int(local_pages),
        ),
    )
    return sel_pages_out


class GQA6Int4VerifyM4Scratch:
    """Pre-allocated CUDAGraph-safe scratch buffers for `gqa6_int4_verify_m4_sparse_attn_dpos`."""

    def __init__(self, device: torch.device, n_head_q: int = 48, head_dim: int = 128, n_splits: int = 16) -> None:
        self.n_head_q = n_head_q
        self.head_dim = head_dim
        self.n_splits = n_splits
        self.q_i8_4 = torch.empty((4, n_head_q, 32), device=device, dtype=torch.int32)
        self.q_sum8_lane = torch.empty((4, n_head_q, 32), device=device, dtype=torch.int32)
        self.q_scale_f32 = torch.empty((4, n_head_q, 4), device=device, dtype=torch.float32)
        self.partial_out = torch.empty((4, n_head_q, n_splits, head_dim), device=device, dtype=torch.float32)
        self.partial_m = torch.empty((4, n_head_q, n_splits), device=device, dtype=torch.float32)
        self.partial_l = torch.empty((4, n_head_q, n_splits), device=device, dtype=torch.float32)


def gqa6_int4_verify_m4_sparse_attn_dpos(
    q_rot_m4: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_sc_f16: torch.Tensor,
    v_sc_f16: torch.Tensor,
    sel_pages: torch.Tensor,
    d_n_pages: torch.Tensor,
    d_pos: torch.Tensor,
    out_q8_m4: torch.Tensor,
    scratch_m4: Optional[GQA6Int4VerifyM4Scratch] = None,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    n_splits: int = 16,
    kq_scale: Optional[float] = None,
) -> torch.Tensor:
    """Wave 5 M=4 Exact Causal Shared-KV Verification Attention -> BlockQ8_1 [4, 192*36] (CUDAGraph-safe)."""
    if scratch_m4 is None:
        scratch_m4 = GQA6Int4VerifyM4Scratch(q_rot_m4.device, n_head_q=n_head_q, head_dim=128, n_splits=n_splits)
    if kq_scale is None:
        kq_scale = 1.0 / math.sqrt(128.0)
    max_sel = int(sel_pages.shape[1])

    mod = _get_w4_module()
    mod.get_kernel("gqa6_quant_q_i8_m4_kernel").launch(
        (n_head_q, 4),
        (128,),
        (
            q_rot_m4,
            scratch_m4.q_i8_4, scratch_m4.q_sum8_lane, scratch_m4.q_scale_f32,
            float(kq_scale), int(n_head_q),
        ),
    )
    mod.get_kernel("gqa6_int4_verify_m4_split_kernel").launch(
        (n_head_kv, n_splits),
        (192,),
        (
            scratch_m4.q_i8_4, scratch_m4.q_sum8_lane, scratch_m4.q_scale_f32,
            k_int4, v_int4, k_sc_f16, v_sc_f16,
            sel_pages, d_n_pages, d_pos,
            scratch_m4.partial_out, scratch_m4.partial_m, scratch_m4.partial_l,
            int(n_head_q), int(n_head_kv), int(max_sel), int(n_splits),
        ),
    )
    mod.get_kernel("gqa6_int4_verify_m4_combine_q8_1_kernel").launch(
        (n_head_q, 4),
        (128,),
        (
            scratch_m4.partial_out, scratch_m4.partial_m, scratch_m4.partial_l,
            out_q8_m4, int(n_head_q), int(n_splits),
        ),
    )
    return out_q8_m4


__all__ = [
    "quantize_q3_1_g64_gpu",
    "dequantize_q3_1_g64_gpu",
    "repack_q4_1_to_q3_1_g64",
    "repack_q4_1_to_q3_1_g64_chunked",
    "q3_1_g64_dp4a_gemv",
    "q3_1_g64_fused_qkv_gemv",
    "q3_1_g64_fused_gate_up_swiglu_q8_1",
    "q3_1_g64_gemv_add_res",
    "rmsnorm_q8_1_vec4",
    "rope_kv_int4_write_quest_quant_q_dpos",
    "gqa6_int4_sparse_attn_q8_out_dpos",
    "quest_page_select_fast_dpos",
    "GQA6Int4VerifyM4Scratch",
    "gqa6_int4_verify_m4_sparse_attn_dpos",
]
