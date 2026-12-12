"""Nanbeige4.3-3B sm_86 INT8 Tensor Core (mma.sync.aligned.m16n8k32) M=8 Shared-KV
Sparse Verification Attention (NVRTC 12.4, 100% CUDAGraph-safe).

Drop-in replacement for `gqa6_int4_verify_m8_sparse_attn_dpos` in `nanbeige_m8_kernels.py`:
  - Exploits exact Tensor Core tile alignment for M=8 GQA-6 Block-32 INT4 attention:
      * 48 queries / KV head (M=8 x GQA=6) = 3 x 16  (exact mma M=16!)
      * 32 tokens / Quest page             = 4 x 8   (exact mma N=8!)
      * 128 head_dim (4 x Group-32)        = 4 x 32  (exact mma K=32!)
  - Fuses on-the-fly Group-32 INT8 Q quantization inside the split CTA (eliminates
    separate `gqa6_quant_q_i8_m8_kernel` launch -> -44 launches/cycle!).
  - Unpacks INT4 K & transposed V directly to signed INT8 in SMEM via carry-free
    branchless bit-expansion (`-8..+7`) and executes BOTH Q*K^T (48 MMAs/page) and
    P*V (48 MMAs/page) on sm_86 102-TOPS INT8 Tensor Cores!
  - Direct fused combine + EVEN/ODD interleaved BlockQ8_1 output `[8, 192*36]`.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
from typing import Optional

import torch

_INF_DIR = r"E:\polynomial-for-AI\inference"
if _INF_DIR not in sys.path:
    sys.path.insert(0, _INF_DIR)

from cuda_runtime import CudaModule, compile_and_load


_CUDA_SOURCE = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ float tc_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short tc_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float tc_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int &d0, int &d1, int &d2, int &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    int c0, int c1, int c2, int c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// Carry-free branchless unpack: 4 unsigned nibbles q in [0..15] (low 16 bits of u16)
// -> 4 packed signed int8s (q - 8) in [-8..+7].
__device__ __forceinline__ unsigned int unpack_u4x4_to_s8x4(unsigned int u16) {
    unsigned int u = (u16 & 0x000Fu)
                   | ((u16 & 0x00F0u) << 4)
                   | ((u16 & 0x0F00u) << 8)
                   | ((u16 & 0xF000u) << 12);
    // If bit 3 == 0 (q < 8): sign-extend upper 5 bits to 0xF8 (8 * 0x1F = 0xF8, zero carry!)
    // If bit 3 == 1 (q >= 8): upper 5 bits = 0x00, leaving q & 7 in [0..7]
    return (u & 0x07070707u) | (((~u) & 0x08080808u) * 0x1Fu);
}

// EVEN/ODD interleaved BlockQ8_1 warp quantizer (matches nanbeige_m8_kernels.py bit-for-bit!)
__device__ __forceinline__ void tc_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = tc_warp_max_xor(fabsf(v));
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
        dst->d_f16 = tc_f32_to_f16(d_sc);
        dst->s_f16 = tc_f32_to_f16(d_sc * (float)q_sum);
    }
}

__device__ __forceinline__ unsigned int pack_4_f32_to_u7_i8x4(
    float v0, float v1, float v2, float v3, float inv_sc
) {
    int q0 = min(127, max(0, __float2int_rn(v0 * inv_sc)));
    int q1 = min(127, max(0, __float2int_rn(v1 * inv_sc)));
    int q2 = min(127, max(0, __float2int_rn(v2 * inv_sc)));
    int q3 = min(127, max(0, __float2int_rn(v3 * inv_sc)));
    return ((unsigned int)q0)
         | (((unsigned int)q1) << 8)
         | (((unsigned int)q2) << 16)
         | (((unsigned int)q3) << 24);
}

// ============================================================================
// Stage 1: INT8 Tensor Core M=8 GQA-6 Shared-KV Split-Attention
//   Grid:  (n_head_kv=8, n_splits=8)
//   Block: (96,) = 3 warps (warp w owns 16 Q-rows: qr = w*16 .. w*16+15)
//   SMEM:  ~23.0 KB -> 2 CTAs/SM on RTX 3060 (sm_86)
// ============================================================================
extern "C" __global__ void gqa6_int4_verify_m8_tc_split_kernel(
    const float* __restrict__ q_rot_m8,           // [8, n_head_q, 128] FP32
    const unsigned char* __restrict__ k_int4,     // [max_ctx, n_head_kv, 64] uint8
    const unsigned char* __restrict__ v_int4,     // [max_ctx, n_head_kv, 64] uint8
    const unsigned short* __restrict__ k_sc_f16,  // [max_ctx, n_head_kv, 4] f16
    const unsigned short* __restrict__ v_sc_f16,  // [max_ctx, n_head_kv, 4] f16
    const int* __restrict__ sel_pages,            // [n_head_kv, max_sel] int32
    const int* __restrict__ d_n_pages,            // [1] int32
    const int* __restrict__ d_pos,                // [1] int32
    float* __restrict__ partial_out,              // [8, n_head_q, n_splits, 128] FP32
    float* __restrict__ partial_m,                // [8, n_head_q, n_splits] FP32
    float* __restrict__ partial_l,                // [8, n_head_q, n_splits] FP32
    float kq_scale,
    int n_head_q,
    int n_head_kv,
    int max_sel,
    int n_splits
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0, 1, 2
    int lane = tid & 31;
    int g = lane >> 2;        // 0..7
    int t = lane & 3;         // 0..3

    int n_pages = __ldg(d_n_pages);
    int pos = __ldg(d_pos);
    int chunk = (n_pages + n_splits - 1) / n_splits;
    int p_start = sp * chunk;
    int p_end = min(p_start + chunk, n_pages);

    int qr_base = warp_id * 16;
    int qr0 = qr_base + g;
    int qr1 = qr0 + 8;
    int m0 = qr0 / 6;
    int h0 = kh * 6 + (qr0 - m0 * 6);
    int m1 = qr1 / 6;
    int h1 = kh * 6 + (qr1 - m1 * 6);

    // Early exit for idle splits on short contexts
    if (p_start >= n_pages && sp > 0) {
        if (t == 0) {
            long long p0 = ((long long)m0 * n_head_q + h0) * n_splits + sp;
            long long p1 = ((long long)m1 * n_head_q + h1) * n_splits + sp;
            partial_m[p0] = -1e30f; partial_l[p0] = 0.0f;
            partial_m[p1] = -1e30f; partial_l[p1] = 0.0f;
        }
        return;
    }

    // Shared memory (~23.0 KB total, padded to avoid bank conflicts!)
    __shared__ unsigned int s_q_i8[48][33];    // 6,336 B (48 Q-rows x 128 int8)
    __shared__ float s_q_sc[48][4];            //   768 B (48 Q-rows x 4 Group-32 scales)
    __shared__ unsigned int s_k_i8[32][33];    // 4,224 B (32 K-toks x 128 signed int8)
    __shared__ unsigned int s_vt_i8[128][9];   // 4,608 B (128 V-dims x 32 toks signed int8)
    __shared__ float s_ks[32][4];              //   512 B
    __shared__ float s_vs[32][4];              //   512 B
    __shared__ float s_p[3][16][32];           // 6,144 B (per-warp softmax probs [16, 32])

    // 1. On-the-fly Group-32 INT8 quantization of this warp's 16 Q-rows (zero extra launch!)
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int qr = qr_base + r;
        int mq = qr / 6;
        int hq = kh * 6 + (qr - mq * 6);
        const float* q_ptr = q_rot_m8 + ((long long)mq * n_head_q + hq) * 128;

        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            float qv = __ldg(q_ptr + grp * 32 + lane) * kq_scale;
            float q_amax = tc_warp_max_xor(fabsf(qv));
            float qs = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
            float inv_qs = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
            int qi = max(-127, min(127, __float2int_rn(qv * inv_qs)));

            if (lane == 0) s_q_sc[qr][grp] = qs;
            int q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            int q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            int q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            if ((lane & 3) == 0) {
                s_q_i8[qr][grp * 8 + (lane >> 2)] =
                    ((unsigned int)(qi & 0xFF))
                  | (((unsigned int)(q1 & 0xFF)) << 8)
                  | (((unsigned int)(q2 & 0xFF)) << 16)
                  | (((unsigned int)(q3 & 0xFF)) << 24);
            }
        }
    }

    // Per-lane online softmax state + PV accumulators:
    // Lane (g, t) owns 32 dims (16 N-tiles x 2 cols) for qr0 and 32 dims for qr1.
    float m_max0 = -1e30f, l_sum0 = 0.0f;
    float m_max1 = -1e30f, l_sum1 = 0.0f;
    float o0[16][2];
    float o1[16][2];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o0[nt][0] = 0.0f; o0[nt][1] = 0.0f;
        o1[nt][0] = 0.0f; o1[nt][1] = 0.0f;
    }

    // Helper: load a token tile [0..tile_len-1] starting at token_base into s_k_i8 & s_vt_i8
    auto stage_kv_tile = [&](int token_base, int tile_len) {
        for (int idx = tid; idx < 128; idx += 96) {
            int ti = idx >> 2;  // 0..31
            int u4 = idx & 3;   // 0..3 (Group-32 index)
            if (ti < tile_len) {
                long long kv_slot = (long long)(token_base + ti) * n_head_kv + kh;
                uint4 kv = __ldg((const uint4*)(k_int4 + kv_slot * 64 + u4 * 16));
                s_k_i8[ti][u4 * 8 + 0] = unpack_u4x4_to_s8x4(kv.x & 0xFFFFu);
                s_k_i8[ti][u4 * 8 + 1] = unpack_u4x4_to_s8x4(kv.x >> 16);
                s_k_i8[ti][u4 * 8 + 2] = unpack_u4x4_to_s8x4(kv.y & 0xFFFFu);
                s_k_i8[ti][u4 * 8 + 3] = unpack_u4x4_to_s8x4(kv.y >> 16);
                s_k_i8[ti][u4 * 8 + 4] = unpack_u4x4_to_s8x4(kv.z & 0xFFFFu);
                s_k_i8[ti][u4 * 8 + 5] = unpack_u4x4_to_s8x4(kv.z >> 16);
                s_k_i8[ti][u4 * 8 + 6] = unpack_u4x4_to_s8x4(kv.w & 0xFFFFu);
                s_k_i8[ti][u4 * 8 + 7] = unpack_u4x4_to_s8x4(kv.w >> 16);
                s_ks[ti][u4] = tc_f16_to_f32(__ldg(k_sc_f16 + kv_slot * 4 + u4));

                uint4 vv = __ldg((const uint4*)(v_int4 + kv_slot * 64 + u4 * 16));
                s_vs[ti][u4] = tc_f16_to_f32(__ldg(v_sc_f16 + kv_slot * 4 + u4));

                unsigned int vwords[4] = {vv.x, vv.y, vv.z, vv.w};
                int d_base = u4 * 32;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    unsigned int vw = vwords[w];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int sv = (int)((vw >> (k * 4)) & 0xFu) - 8;
                        signed char* row_p = (signed char*)(&s_vt_i8[d_base + w * 8 + k][0]);
                        row_p[ti] = (signed char)sv;
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_k_i8[ti][u4 * 8 + k] = 0u;
                s_ks[ti][u4] = 0.0f;
                s_vs[ti][u4] = 0.0f;
                int d_base = u4 * 32;
                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    signed char* row_p = (signed char*)(&s_vt_i8[d_base + k][0]);
                    row_p[ti] = 0;
                }
            }
        }
    };

    // Helper: run Tensor Core QK + online softmax + Tensor Core PV on staged SMEM tile.
    // causal_self == 0: all ti < tile_len valid; causal_self == 1: sp==0 self tokens (ti <= m0/m1)
    auto process_tile_tc = [&](int tile_len, int causal_self) {
        int n_kt = causal_self ? 1 : 4;
        float sc0[4], sc1[4], sc2[4], sc3[4];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            sc0[kt] = -1e30f; sc1[kt] = -1e30f;
            sc2[kt] = -1e30f; sc3[kt] = -1e30f;
        }

        // --- A. Q * K^T via INT8 Tensor Cores (48 MMAs/page, Group-32 exact scaling!) ---
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            if (kt < n_kt) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                int k_tok0 = kt * 8 + t * 2;
                int k_tok1 = k_tok0 + 1;
                int k_tok_b = kt * 8 + g;

                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    int goff = grp * 8;
                    unsigned int a0 = s_q_i8[qr0][goff + t];
                    unsigned int a1 = s_q_i8[qr1][goff + t];
                    unsigned int a2 = s_q_i8[qr0][goff + 4 + t];
                    unsigned int a3 = s_q_i8[qr1][goff + 4 + t];

                    unsigned int b0 = s_k_i8[k_tok_b][goff + t];
                    unsigned int b1 = s_k_i8[k_tok_b][goff + 4 + t];

                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                    float qs0 = s_q_sc[qr0][grp];
                    float qs1 = s_q_sc[qr1][grp];
                    float ks0 = s_ks[k_tok0][grp];
                    float ks1 = s_ks[k_tok1][grp];

                    s0 = fmaf(qs0 * ks0, (float)d0, s0);
                    s1 = fmaf(qs0 * ks1, (float)d1, s1);
                    s2 = fmaf(qs1 * ks0, (float)d2, s2);
                    s3 = fmaf(qs1 * ks1, (float)d3, s3);
                }

                int lim0 = causal_self ? (m0 + 1) : tile_len;
                int lim1 = causal_self ? (m1 + 1) : tile_len;
                if (k_tok0 < lim0) sc0[kt] = s0;
                if (k_tok1 < lim0) sc1[kt] = s1;
                if (k_tok0 < lim1) sc2[kt] = s2;
                if (k_tok1 < lim1) sc3[kt] = s3;
            }
        }

        // --- B. Online Softmax across all 32 tokens (2 XOR shuffles across t=0..3!) ---
        float row_max0 = fmaxf(fmaxf(sc0[0], sc1[0]), fmaxf(sc0[1], sc1[1]));
        row_max0 = fmaxf(row_max0, fmaxf(fmaxf(sc0[2], sc1[2]), fmaxf(sc0[3], sc1[3])));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));

        float row_max1 = fmaxf(fmaxf(sc2[0], sc3[0]), fmaxf(sc2[1], sc3[1]));
        row_max1 = fmaxf(row_max1, fmaxf(fmaxf(sc2[2], sc3[2]), fmaxf(sc2[3], sc3[3])));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

        float m_new0 = fmaxf(m_max0, row_max0);
        float m_new1 = fmaxf(m_max1, row_max1);
        float alpha0 = (l_sum0 > 0.0f) ? __expf(m_max0 - m_new0) : 0.0f;
        float alpha1 = (l_sum1 > 0.0f) ? __expf(m_max1 - m_new1) : 0.0f;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o0[nt][0] *= alpha0; o0[nt][1] *= alpha0;
            o1[nt][0] *= alpha1; o1[nt][1] *= alpha1;
        }
        l_sum0 *= alpha0;
        l_sum1 *= alpha1;
        m_max0 = m_new0;
        m_max1 = m_new1;

        float l_tile0 = 0.0f, l_tile1 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int k_tok0 = kt * 8 + t * 2;
            int k_tok1 = k_tok0 + 1;
            float p0 = (sc0[kt] > -1e20f) ? __expf(sc0[kt] - m_new0) : 0.0f;
            float p1 = (sc1[kt] > -1e20f) ? __expf(sc1[kt] - m_new0) : 0.0f;
            float p2 = (sc2[kt] > -1e20f) ? __expf(sc2[kt] - m_new1) : 0.0f;
            float p3 = (sc3[kt] > -1e20f) ? __expf(sc3[kt] - m_new1) : 0.0f;
            l_tile0 += p0 + p1;
            l_tile1 += p2 + p3;
            s_p[warp_id][g][k_tok0]     = p0;
            s_p[warp_id][g][k_tok1]     = p1;
            s_p[warp_id][g + 8][k_tok0] = p2;
            s_p[warp_id][g + 8][k_tok1] = p3;
        }
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
        l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
        l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
        l_sum0 += l_tile0;
        l_sum1 += l_tile1;
        __syncwarp();

        // --- C. P * V via INT8 Tensor Cores (48 MMAs/page, Group-32 V-scale folded!) ---
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            int t0 = t * 4;
            int t2 = 16 + t0;

            float p0_0 = s_p[warp_id][g][t0 + 0] * s_vs[t0 + 0][grp];
            float p0_1 = s_p[warp_id][g][t0 + 1] * s_vs[t0 + 1][grp];
            float p0_2 = s_p[warp_id][g][t0 + 2] * s_vs[t0 + 2][grp];
            float p0_3 = s_p[warp_id][g][t0 + 3] * s_vs[t0 + 3][grp];
            float p2_0 = s_p[warp_id][g][t2 + 0] * s_vs[t2 + 0][grp];
            float p2_1 = s_p[warp_id][g][t2 + 1] * s_vs[t2 + 1][grp];
            float p2_2 = s_p[warp_id][g][t2 + 2] * s_vs[t2 + 2][grp];
            float p2_3 = s_p[warp_id][g][t2 + 3] * s_vs[t2 + 3][grp];

            float pm0 = fmaxf(fmaxf(fmaxf(p0_0, p0_1), fmaxf(p0_2, p0_3)),
                              fmaxf(fmaxf(p2_0, p2_1), fmaxf(p2_2, p2_3)));
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 1));
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 2));
            float psc0 = pm0 * (1.0f / 127.0f);
            float ip0  = (pm0 > 0.0f) ? (127.0f / pm0) : 0.0f;

            float p1_0 = s_p[warp_id][g + 8][t0 + 0] * s_vs[t0 + 0][grp];
            float p1_1 = s_p[warp_id][g + 8][t0 + 1] * s_vs[t0 + 1][grp];
            float p1_2 = s_p[warp_id][g + 8][t0 + 2] * s_vs[t0 + 2][grp];
            float p1_3 = s_p[warp_id][g + 8][t0 + 3] * s_vs[t0 + 3][grp];
            float p3_0 = s_p[warp_id][g + 8][t2 + 0] * s_vs[t2 + 0][grp];
            float p3_1 = s_p[warp_id][g + 8][t2 + 1] * s_vs[t2 + 1][grp];
            float p3_2 = s_p[warp_id][g + 8][t2 + 2] * s_vs[t2 + 2][grp];
            float p3_3 = s_p[warp_id][g + 8][t2 + 3] * s_vs[t2 + 3][grp];

            float pm1 = fmaxf(fmaxf(fmaxf(p1_0, p1_1), fmaxf(p1_2, p1_3)),
                              fmaxf(fmaxf(p3_0, p3_1), fmaxf(p3_2, p3_3)));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 1));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 2));
            float psc1 = pm1 * (1.0f / 127.0f);
            float ip1  = (pm1 > 0.0f) ? (127.0f / pm1) : 0.0f;

            unsigned int a0 = pack_4_f32_to_u7_i8x4(p0_0, p0_1, p0_2, p0_3, ip0);
            unsigned int a1 = pack_4_f32_to_u7_i8x4(p1_0, p1_1, p1_2, p1_3, ip1);
            unsigned int a2 = pack_4_f32_to_u7_i8x4(p2_0, p2_1, p2_2, p2_3, ip0);
            unsigned int a3 = pack_4_f32_to_u7_i8x4(p3_0, p3_1, p3_2, p3_3, ip1);

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int nt = grp * 4 + sub;
                int dim_b = nt * 8 + g;
                unsigned int b0 = s_vt_i8[dim_b][t];
                unsigned int b1 = s_vt_i8[dim_b][4 + t];

                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                o0[nt][0] = fmaf(psc0, (float)d0, o0[nt][0]);
                o0[nt][1] = fmaf(psc0, (float)d1, o0[nt][1]);
                o1[nt][0] = fmaf(psc1, (float)d2, o1[nt][0]);
                o1[nt][1] = fmaf(psc1, (float)d3, o1[nt][1]);
            }
        }
    };

    // 2. Selected Quest pages loop (tokens strictly < pos)
    for (int pi = p_start; pi < p_end; ++pi) {
        int page = __ldg(sel_pages + (long long)kh * max_sel + pi);
        int page_t0 = page << 5;
        int tile_len = min(32, pos - page_t0);
        if (tile_len <= 0) continue;

        stage_kv_tile(page_t0, tile_len);
        __syncthreads();
        process_tile_tc(tile_len, 0);
        __syncthreads();
    }

    // 3. Causal self-block tokens [pos .. pos + 7] on split 0
    if (sp == 0) {
        stage_kv_tile(pos, 8);
        __syncthreads();
        process_tile_tc(8, 1);
    }

    // 4. Write partial outputs [8, n_head_q, n_splits, 128]
    long long p0 = ((long long)m0 * n_head_q + h0) * n_splits + sp;
    long long p1 = ((long long)m1 * n_head_q + h1) * n_splits + sp;
    float* dst0 = partial_out + p0 * 128;
    float* dst1 = partial_out + p1 * 128;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c = nt * 8 + t * 2;
        *(float2*)(dst0 + c) = make_float2(o0[nt][0], o0[nt][1]);
        *(float2*)(dst1 + c) = make_float2(o1[nt][0], o1[nt][1]);
    }
    if (t == 0) {
        partial_m[p0] = m_max0;
        partial_l[p0] = l_sum0;
        partial_m[p1] = m_max1;
        partial_l[p1] = l_sum1;
    }
}

// ============================================================================
// Stage 2: Combine Splits + Direct EVEN/ODD BlockQ8_1 Quantize
//   Grid: (n_head_q=48, 8), Block: (128,)
// ============================================================================
extern "C" __global__ void gqa6_int4_verify_m8_tc_combine_q8_1_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    BlockQ8_1* __restrict__ out_q8_m8,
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
    tc_warp_quantize_q8_1(val, lane, out_q8_m8 + mh * 4 + warp);
}
"""

_MOD: Optional[CudaModule] = None


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ptx_cache")
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = compile_and_load(
            name="nanbeige_attn_tc_m8_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


class GQA6Int4VerifyM8TCScratch:
    """Drop-in compatible scratch buffer (also accepts `GQA6Int4VerifyM8Scratch`)."""

    def __init__(self, device: torch.device, n_head_q: int = 48, head_dim: int = 128, n_splits: int = 8) -> None:
        self.n_head_q = n_head_q
        self.head_dim = head_dim
        self.n_splits = n_splits
        self.partial_out = torch.empty((8, n_head_q, n_splits, head_dim), device=device, dtype=torch.float32)
        self.partial_m = torch.empty((8, n_head_q, n_splits), device=device, dtype=torch.float32)
        self.partial_l = torch.empty((8, n_head_q, n_splits), device=device, dtype=torch.float32)


def gqa6_int4_verify_m8_tc_mma_dpos(
    q_rot_m8: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_sc_f16: torch.Tensor,
    v_sc_f16: torch.Tensor,
    sel_pages: torch.Tensor,
    d_n_pages: torch.Tensor,
    d_pos: torch.Tensor,
    out_q8_m8: torch.Tensor,
    scratch_m8: Optional[object] = None,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    n_splits: int = 8,
    kq_scale: Optional[float] = None,
) -> torch.Tensor:
    """INT8 Tensor Core (mma.sync.aligned.m16n8k32) M=8 Causal Shared-KV Verification Attention.

    Exact drop-in replacement for `gqa6_int4_verify_m8_sparse_attn_dpos` (100% CUDAGraph-safe).
    """
    if scratch_m8 is None:
        scratch_m8 = GQA6Int4VerifyM8TCScratch(q_rot_m8.device, n_head_q=n_head_q, head_dim=128, n_splits=n_splits)
    else:
        n_splits = min(n_splits, int(scratch_m8.n_splits))
    if kq_scale is None:
        kq_scale = 1.0 / math.sqrt(128.0)
    max_sel = int(sel_pages.shape[1])

    mod = _get_mod()
    mod.get_kernel("gqa6_int4_verify_m8_tc_split_kernel").launch(
        (n_head_kv, n_splits, 1),
        (96, 1, 1),
        (
            q_rot_m8,
            k_int4,
            v_int4,
            k_sc_f16,
            v_sc_f16,
            sel_pages,
            d_n_pages,
            d_pos,
            scratch_m8.partial_out,
            scratch_m8.partial_m,
            scratch_m8.partial_l,
            float(kq_scale),
            int(n_head_q),
            int(n_head_kv),
            int(max_sel),
            int(n_splits),
        ),
    )
    mod.get_kernel("gqa6_int4_verify_m8_tc_combine_q8_1_kernel").launch(
        (n_head_q, 8, 1),
        (128, 1, 1),
        (
            scratch_m8.partial_out,
            scratch_m8.partial_m,
            scratch_m8.partial_l,
            out_q8_m8,
            int(n_head_q),
            int(n_splits),
        ),
    )
    return out_q8_m8


def _dequant_q8_1_interleaved(q8_u8: torch.Tensor) -> torch.Tensor:
    M = q8_u8.shape[0]
    b = q8_u8.view(M, -1, 36)
    d = b[:, :, 0:2].contiguous().view(torch.float16).float()
    qs = b[:, :, 4:36].contiguous().view(torch.int8).float()  # [M, nb, 32]
    # EVEN/ODD interleaved per 8 elements: [e0,e2,e4,e6, e1,e3,e5,e7]
    qs8 = qs.view(M, -1, 4, 2, 4)
    out = torch.empty((M, qs8.shape[1], 4, 8), device=q8_u8.device, dtype=torch.float32)
    out[..., 0::2] = qs8[..., 0, :]
    out[..., 1::2] = qs8[..., 1, :]
    return (out.reshape(M, -1, 32) * d).reshape(M, -1)


def _run_self_test() -> None:
    import torch.nn.functional as F
    from nanbeige_m8_kernels import (
        GQA6Int4VerifyM8Scratch,
        gqa6_int4_verify_m8_sparse_attn_dpos,
    )

    torch.manual_seed(42)
    device = torch.device("cuda")
    n_head_q, n_head_kv, D = 48, 8, 128
    max_ctx = 131072 + 16
    max_sel = 74

    # Allocate 128K INT4 KV cache (~134 MB)
    k_int4 = torch.randint(0, 256, (max_ctx, n_head_kv, 64), device=device, dtype=torch.uint8)
    v_int4 = torch.randint(0, 256, (max_ctx, n_head_kv, 64), device=device, dtype=torch.uint8)
    k_sc_f16 = (torch.rand((max_ctx, n_head_kv, 4), device=device, dtype=torch.float16) * 0.15 + 0.05)
    v_sc_f16 = (torch.rand((max_ctx, n_head_kv, 4), device=device, dtype=torch.float16) * 0.15 + 0.05)
    q_rot_m8 = torch.randn((8, n_head_q, D), device=device, dtype=torch.float32) * 0.7

    scratch = GQA6Int4VerifyM8Scratch(device, n_head_q=n_head_q, head_dim=D, n_splits=8)
    out_ref = torch.empty((8, 192 * 36), device=device, dtype=torch.uint8)
    out_tc = torch.empty((8, 192 * 36), device=device, dtype=torch.uint8)

    def _bench_graph(fn, warmup=10, iters=100) -> float:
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

    cases = [
        (29, 1),        # Page boundary crossing (29..36 crosses 32!)
        (4095, 40),     # 4K ctx, 40 pages
        (131000, 40),   # 128K ctx, 40 pages (1,280 tok)
        (131000, 74),   # 128K ctx, 74 pages (2,368 tok)
    ]

    for pos, n_pg in cases:
        n_total_pages = (pos + 31) // 32
        sel_pages = torch.empty((n_head_kv, max_sel), device=device, dtype=torch.int32)
        for kh in range(n_head_kv):
            if n_pg >= n_total_pages:
                pgs = torch.arange(n_total_pages, device=device, dtype=torch.int32)
            else:
                pgs = torch.linspace(0, n_total_pages - 1, n_pg, device=device).long().to(torch.int32)
            sel_pages[kh, :pgs.numel()] = pgs
            if pgs.numel() < max_sel:
                sel_pages[kh, pgs.numel():] = 0

        d_n_pages = torch.tensor([min(n_pg, n_total_pages)], device=device, dtype=torch.int32)
        d_pos = torch.tensor([pos], device=device, dtype=torch.int32)

        gqa6_int4_verify_m8_sparse_attn_dpos(
            q_rot_m8, k_int4, v_int4, k_sc_f16, v_sc_f16,
            sel_pages, d_n_pages, d_pos, out_ref, scratch_m8=scratch, n_splits=8,
        )
        gqa6_int4_verify_m8_tc_mma_dpos(
            q_rot_m8, k_int4, v_int4, k_sc_f16, v_sc_f16,
            sel_pages, d_n_pages, d_pos, out_tc, scratch_m8=scratch, n_splits=8,
        )

        ref_f = _dequant_q8_1_interleaved(out_ref)
        tc_f = _dequant_q8_1_interleaved(out_tc)
        cos_per_m = [
            float(F.cosine_similarity(ref_f[m].unsqueeze(0), tc_f[m].unsqueeze(0)).item())
            for m in range(8)
        ]
        min_c = min(cos_per_m)
        assert min_c >= 0.999, f"pos={pos} n_pg={n_pg} min_cos={min_c:.6f} < 0.999"

        us_ref = _bench_graph(lambda: gqa6_int4_verify_m8_sparse_attn_dpos(
            q_rot_m8, k_int4, v_int4, k_sc_f16, v_sc_f16,
            sel_pages, d_n_pages, d_pos, out_ref, scratch_m8=scratch, n_splits=8,
        ))
        us_tc = _bench_graph(lambda: gqa6_int4_verify_m8_tc_mma_dpos(
            q_rot_m8, k_int4, v_int4, k_sc_f16, v_sc_f16,
            sel_pages, d_n_pages, d_pos, out_tc, scratch_m8=scratch, n_splits=8,
        ))
        print(
            f"[PASS] pos={pos:6d} pg={n_pg:2d}: min_cos(m=0..7)={min_c:.6f} | "
            f"ref={us_ref:6.2f} us -> tc_mma={us_tc:6.2f} us ({us_ref / us_tc:.2f}x, 44L={us_tc * 44 / 1000:.2f} ms)"
        )


__all__ = [
    "GQA6Int4VerifyM8TCScratch",
    "gqa6_int4_verify_m8_tc_mma_dpos",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
