"""Nanbeige4.3-3B Full-Occupancy M=16 (t16) INT8 Tensor Core (mma.sync.aligned.m16n8k32)
+ 2-Stage Ampere cp.async Megakernels (NVRTC 12.4, sm_86, 100% CUDAGraph-safe).

Designed for Adaptive Chained 2x Block-8 DFlash2 Verification (M=16 tokens, 15 draft tokens):
  - Reads each Q4_1 / Q3_1 G64 weight matrix ONCE across all 16 tokens and reuses each
    unpacked weight fragment `a0..a3` across BOTH token halves (t=0..7 and t=8..15) ->
    1.00x weight bandwidth & 1.00x dequant instructions vs M=8!
  - Extends `nanbeige_attn_tc_m8.py` to M=16 (96 queries/KV head = 6 warps x 16 rows) with
    exact 16x16 causal self-mask and 16x shared-KV bandwidth reuse at 128K context!

Exports:
  - `quant_bf16_to_q8_1_t16`
  - `fused_rmsnorm_q8_1_t16`
  - `q4_1_v6_tc_t16`
  - `q3_1_g64_v6_tc_t16`
  - `q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16`
  - `q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16`
  - `GQA6Int4VerifyM16TCScratch`
  - `gqa6_int4_verify_m16_tc_mma_dpos`
"""

from __future__ import annotations

import argparse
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

__device__ __forceinline__ float m16_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short m16_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float m16_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ unsigned int smem_u32addr(const void* smem_ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(smem_ptr));
    return addr;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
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

__device__ __forceinline__ float m16_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// EVEN/ODD interleaved BlockQ8_1 warp quantizer (matches nanbeige_m8_kernels.py bit-for-bit!)
__device__ __forceinline__ void m16_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = m16_warp_max_xor(fabsf(v));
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
        dst->d_f16 = m16_f32_to_f16(d_sc);
        dst->s_f16 = m16_f32_to_f16(d_sc * (float)q_sum);
    }
}

__device__ __forceinline__ int m16_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int p_lo = (lo8 & 0x03u)
                      | ((lo8 & 0x0Cu) << 6)
                      | ((lo8 & 0x30u) << 12)
                      | ((lo8 & 0xC0u) << 18);
    unsigned int p_hi = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(p_lo | p_hi);
}

__device__ __forceinline__ void m16_q3_unpack_pair(
    unsigned int lo_w, unsigned int hi32, int is_odd, int blk8,
    unsigned int &a_lo, unsigned int &a_hi
) {
    int lo_sh0 = blk8 * 8;
    int hi_sh0 = is_odd * 16 + blk8 * 4;
    a_lo = (unsigned int)m16_q3_unpack4((lo_w >> lo_sh0) & 0xFFu,        (hi32 >> hi_sh0) & 0xFu);
    a_hi = (unsigned int)m16_q3_unpack4((lo_w >> (lo_sh0 + 16)) & 0xFFu, (hi32 >> (hi_sh0 + 8)) & 0xFu);
}

__device__ __forceinline__ unsigned int unpack_u4x4_to_s8x4(unsigned int u16) {
    unsigned int u = (u16 & 0x000Fu)
                   | ((u16 & 0x00F0u) << 4)
                   | ((u16 & 0x0F00u) << 8)
                   | ((u16 & 0xF000u) << 12);
    return (u & 0x07070707u) | (((~u) & 0x08080808u) * 0x1Fu);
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

// Load 16 tokens x 8 Group-32 BlockQ8_1 blocks into SMEM (128 threads -> 1 block/thread!)
__device__ __forceinline__ void m16_load_x_tile_8(
    BlockQ8_1 s_x[16][8],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    int ti = tid >> 3;  // 0..15
    int gi = tid & 7;   // 0..7
    if (ti < T && gi < tile_g) {
        s_x[ti][gi] = x_q8[(long long)ti * n_g32 + g_tile + gi];
    } else {
        BlockQ8_1 z;
        z.d_f16 = 0; z.s_f16 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) z.qs[k] = 0;
        s_x[ti][gi] = z;
    }
}

// ============================================================================
// 1. M-Generic BF16 -> BlockQ8_1 Quantizer & Fused RMSNorm + BlockQ8_1
// ============================================================================
extern "C" __global__ void quant_bf16_to_q8_1_t16_kernel(
    const unsigned short* __restrict__ x_bf16,
    BlockQ8_1* __restrict__ out_q8,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g32 = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    int n_g32 = K >> 5;
    if (g32 >= n_g32) return;

    float v = bf16_to_f32(__ldg(x_bf16 + (long long)tok * K + (g32 << 5) + lane));
    m16_warp_quantize_q8_1(v, lane, out_q8 + (long long)tok * n_g32 + g32);
}

extern "C" __global__ void fused_rmsnorm_q8_1_t16_kernel(
    const unsigned short* __restrict__ x_bf16,
    const unsigned short* __restrict__ norm_w,
    BlockQ8_1* __restrict__ out_q8,
    int K,
    float eps
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int vec_k = K >> 3;

    const uint4* x_row = (const uint4*)(x_bf16 + (long long)tok * K);
    float ss = 0.0f;
    for (int i = tid; i < vec_k; i += 256) {
        uint4 v = __ldg(x_row + i);
        float f0 = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
        float f1 = bf16_to_f32((unsigned short)(v.x >> 16));
        float f2 = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
        float f3 = bf16_to_f32((unsigned short)(v.y >> 16));
        float f4 = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
        float f5 = bf16_to_f32((unsigned short)(v.z >> 16));
        float f6 = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
        float f7 = bf16_to_f32((unsigned short)(v.w >> 16));
        ss = fmaf(f0, f0, ss); ss = fmaf(f1, f1, ss);
        ss = fmaf(f2, f2, ss); ss = fmaf(f3, f3, ss);
        ss = fmaf(f4, f4, ss); ss = fmaf(f5, f5, ss);
        ss = fmaf(f6, f6, ss); ss = fmaf(f7, f7, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    int n_g32 = K >> 5;
    const unsigned short* xr = x_bf16 + (long long)tok * K;
    for (int g32 = warp_id; g32 < n_g32; g32 += 8) {
        int col = (g32 << 5) + lane;
        float v = bf16_to_f32(__ldg(xr + col)) * inv_rms * bf16_to_f32(__ldg(norm_w + col));
        m16_warp_quantize_q8_1(v, lane, out_q8 + (long long)tok * n_g32 + g32);
    }
}

// ============================================================================
// 2. Q4_1 T=1..16 Tensor Core GEMV (1 weight read across all 16 tokens!)
//    Grid: ((N + 63) / 64,), Block: (128,) [4 warps = 64 rows/CTA]
//    SMEM: 29.5 KB (2-stage cp.async, 8 Group-32 blks/tile)
// ============================================================================
__device__ __forceinline__ void m16_stage_q4_warp_async(
    unsigned int s_w[16][32],
    unsigned short s_sc[16][8],
    unsigned short s_mn[16][8],
    const unsigned char* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    int base_row, int N, int n_g32, int g_tile, int tile_g, int lane
) {
    int c8 = lane & 7;
    int r4 = lane >> 3;
    #pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        int r_loc = rb + r4;
        int row = min(base_row + r_loc, N - 1);
        if (c8 < tile_g) {
            int gk = g_tile + c8;
            cp_async_cg_16(&s_w[r_loc][c8 * 4], w_q4 + (long long)row * n_g32 * 16 + (long long)gk * 16);
        }
    }
    if (tile_g == 8 && lane < 16) {
        int row = min(base_row + lane, N - 1);
        cp_async_cg_16(&s_sc[lane][0], w_sc + (long long)row * n_g32 + g_tile);
        cp_async_cg_16(&s_mn[lane][0], w_mn + (long long)row * n_g32 + g_tile);
    } else if (tile_g < 8) {
        #pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int r_loc = rb + r4;
            int row = min(base_row + r_loc, N - 1);
            if (c8 < tile_g) {
                int gk = g_tile + c8;
                s_sc[r_loc][c8] = __ldg(w_sc + (long long)row * n_g32 + gk);
                s_mn[r_loc][c8] = __ldg(w_mn + (long long)row * n_g32 + gk);
            }
        }
    }
}

template <int ADD_RES>
__device__ __forceinline__ void q4_1_v6_tc_t16_impl(
    const unsigned char* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int w_idx = t >> 1;
    int sh = (t & 1) << 2;
    int col0 = t * 2;
    int col1 = col0 + 1;

    int base_row = blockIdx.x * 64 + warp_id * 16;
    int row0 = base_row + g;
    int row1 = base_row + g + 8;
    int n_g32 = K >> 5;
    int n_tiles = (n_g32 + 7) >> 3;

    __shared__ BlockQ8_1 s_x[2][16][8];                        //  9,216 B
    __shared__ __align__(16) unsigned int s_w[2][4][16][32];   // 16,384 B
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8]; //  2,048 B
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8]; //  2,048 B

    // 8 FP32 accumulators/thread: f0..f3 (tokens 0..7), f4..f7 (tokens 8..15)
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        m16_load_x_tile_8(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        m16_stage_q4_warp_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, 0, tg0, lane);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 3;
        int tile_g = min(8, n_g32 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g = min(8, n_g32 - ng_tile);
            m16_load_x_tile_8(s_x[nxt], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            m16_stage_q4_warp_async(s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g) {
                int off = gi * 4 + w_idx;
                // Unpack weights ONCE and reuse across BOTH token halves (0..7 and 8..15)!
                unsigned int a0 = (s_w[cur][warp_id][g][off]         >> sh) & 0x0F0F0F0Fu;
                unsigned int a1 = (s_w[cur][warp_id][g + 8][off]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a2 = (s_w[cur][warp_id][g][off + 2]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a3 = (s_w[cur][warp_id][g + 8][off + 2] >> sh) & 0x0F0F0F0Fu;

                float sc0 = m16_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = m16_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = m16_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = m16_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                // Token half 0 (tokens 0..7)
                {
                    unsigned int b0 = (unsigned int)s_x[cur][g][gi].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][gi].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = m16_f16_to_f32(s_x[cur][col0][gi].d_f16);
                    float sx0 = m16_f16_to_f32(s_x[cur][col0][gi].s_f16);
                    float dx1 = m16_f16_to_f32(s_x[cur][col1][gi].d_f16);
                    float sx1 = m16_f16_to_f32(s_x[cur][col1][gi].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                // Token half 1 (tokens 8..15)
                {
                    unsigned int b0 = (unsigned int)s_x[cur][8 + g][gi].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][8 + g][gi].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = m16_f16_to_f32(s_x[cur][8 + col0][gi].d_f16);
                    float sx0 = m16_f16_to_f32(s_x[cur][8 + col0][gi].s_f16);
                    float dx1 = m16_f16_to_f32(s_x[cur][8 + col1][gi].d_f16);
                    float sx1 = m16_f16_to_f32(s_x[cur][8 + col1][gi].s_f16);
                    f4 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f5 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f6 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f7 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();
    }

    auto store_val = [&](int tok, int row, float val) {
        if (tok < T && row < N) {
            long long idx = (long long)tok * N + row;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (val + bf16_to_f32(out_bf16[idx])) : val);
        }
    };
    store_val(col0,     row0, f0); store_val(col1,     row0, f1);
    store_val(col0,     row1, f2); store_val(col1,     row1, f3);
    store_val(8 + col0, row0, f4); store_val(8 + col1, row0, f5);
    store_val(8 + col0, row1, f6); store_val(8 + col1, row1, f7);
}

extern "C" __global__ void q4_1_v6_tc_t16_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16, int N, int K, int T
) { q4_1_v6_tc_t16_impl<0>(w_q4, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

extern "C" __global__ void q4_1_v6_tc_add_res_t16_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ res_bf16, int N, int K, int T
) { q4_1_v6_tc_t16_impl<1>(w_q4, w_sc, w_mn, x_q8, res_bf16, N, K, T); }

// ============================================================================
// 3. Q3_1 Group-64 T=1..16 Tensor Core GEMV (4 Group-64 = 8 Group-32 blks/tile)
//    SMEM: 23.5 KB -> 2 CTAs/SM on RTX 3060!
// ============================================================================
__device__ __forceinline__ void m16_stage_q3_4g_warp_async(
    unsigned int s_lo[16][16],
    unsigned int s_hi[16][8],
    unsigned short s_sc[16][4],
    unsigned short s_mn[16][4],
    const unsigned char* __restrict__ w_lo2,
    const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    int base_row, int N, int n_g64, int g_tile, int tile_g64, int lane
) {
    // 32 lanes: 4 groups (c4 = lane & 3) x 8 rows (r8 = lane >> 2) x 2 iters = 16 rows
    int c4 = lane & 3;
    int r8 = lane >> 2;
    #pragma unroll
    for (int rb = 0; rb < 16; rb += 8) {
        int r_loc = rb + r8;
        int row = min(base_row + r_loc, N - 1);
        if (c4 < tile_g64) {
            int gk = g_tile + c4;
            cp_async_cg_16(&s_lo[r_loc][c4 * 4], w_lo2 + (long long)row * n_g64 * 16 + (long long)gk * 16);
            cp_async_ca_8(&s_hi[r_loc][c4 * 2],  w_hi1 + (long long)row * n_g64 * 8  + (long long)gk * 8);
            s_sc[r_loc][c4] = __ldg(w_sc + (long long)row * n_g64 + gk);
            s_mn[r_loc][c4] = __ldg(w_mn + (long long)row * n_g64 + gk);
        }
    }
}

template <int ADD_RES>
__device__ __forceinline__ void q3_1_g64_v6_tc_t16_impl(
    const unsigned char* __restrict__ w_lo2,
    const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int is_odd = t & 1;
    int blk8 = t >> 1;
    int col0 = t * 2;
    int col1 = col0 + 1;

    int base_row = blockIdx.x * 64 + warp_id * 16;
    int row0 = base_row + g;
    int row1 = base_row + g + 8;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 3) >> 2;  // 4 Group-64 = 8 Group-32 per tile

    __shared__ BlockQ8_1 s_x[2][16][8];                        //  9,216 B
    __shared__ __align__(16) unsigned int s_lo[2][4][16][16];  //  8,192 B
    __shared__ __align__(16) unsigned int s_hi[2][4][16][8];   //  4,096 B
    __shared__ unsigned short s_sc[2][4][16][4];               //  1,024 B
    __shared__ unsigned short s_mn[2][4][16][4];               //  1,024 B

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(4, n_g64);
        m16_load_x_tile_8(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        m16_stage_q3_4g_warp_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, 0, tg0, lane);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 2;
        int tile_g64 = min(4, n_g64 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 2;
            int ntile_g64 = min(4, n_g64 - ng_tile);
            m16_load_x_tile_8(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            m16_stage_q3_4g_warp_async(s_lo[nxt][warp_id], s_hi[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < tile_g64) {
                float sc0 = m16_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = m16_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = m16_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = m16_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                #pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    int s_idx = (gi << 1) + sb;
                    unsigned int a0, a1, a2, a3;
                    m16_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + sb * 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + sb],     is_odd, blk8, a0, a2);
                    m16_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + sb * 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + sb], is_odd, blk8, a1, a3);

                    // Token half 0 (0..7)
                    {
                        unsigned int b0 = (unsigned int)s_x[cur][g][s_idx].qs[t];
                        unsigned int b1 = (unsigned int)s_x[cur][g][s_idx].qs[4 + t];
                        int d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        float dx0 = m16_f16_to_f32(s_x[cur][col0][s_idx].d_f16);
                        float sx0 = m16_f16_to_f32(s_x[cur][col0][s_idx].s_f16);
                        float dx1 = m16_f16_to_f32(s_x[cur][col1][s_idx].d_f16);
                        float sx1 = m16_f16_to_f32(s_x[cur][col1][s_idx].s_f16);
                        f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                        f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                        f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                        f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                    }
                    // Token half 1 (8..15)
                    {
                        unsigned int b0 = (unsigned int)s_x[cur][8 + g][s_idx].qs[t];
                        unsigned int b1 = (unsigned int)s_x[cur][8 + g][s_idx].qs[4 + t];
                        int d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        float dx0 = m16_f16_to_f32(s_x[cur][8 + col0][s_idx].d_f16);
                        float sx0 = m16_f16_to_f32(s_x[cur][8 + col0][s_idx].s_f16);
                        float dx1 = m16_f16_to_f32(s_x[cur][8 + col1][s_idx].d_f16);
                        float sx1 = m16_f16_to_f32(s_x[cur][8 + col1][s_idx].s_f16);
                        f4 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                        f5 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                        f6 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                        f7 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                    }
                }
            }
        }
        __syncthreads();
    }

    auto store_val = [&](int tok, int row, float val) {
        if (tok < T && row < N) {
            long long idx = (long long)tok * N + row;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (val + bf16_to_f32(out_bf16[idx])) : val);
        }
    };
    store_val(col0,     row0, f0); store_val(col1,     row0, f1);
    store_val(col0,     row1, f2); store_val(col1,     row1, f3);
    store_val(8 + col0, row0, f4); store_val(8 + col1, row0, f5);
    store_val(8 + col0, row1, f6); store_val(8 + col1, row1, f7);
}

extern "C" __global__ void q3_1_g64_v6_tc_t16_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) { q3_1_g64_v6_tc_t16_impl<0>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

extern "C" __global__ void q3_1_g64_v6_tc_add_res_t16_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ res_bf16,
    int N, int K, int T
) { q3_1_g64_v6_tc_t16_impl<1>(w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, N, K, T); }

// ============================================================================
// 4. Q4_1 Fused Gate + Up + SwiGLU + BlockQ8_1 (T=1..16, 1-Read X, 2-Stage Gate/Up)
//    SMEM: 29.5 KB (reuses s_w[0] for float sm_act[16][64] = 4,096 B!)
// ============================================================================
extern "C" __global__ void q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16_kernel(
    const unsigned char* __restrict__ wg_q4, const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_q4, const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_q8,
    int N, int K, int T
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int w_idx = t >> 1;
    int sh = (t & 1) << 2;
    int col0 = t * 2;
    int col1 = col0 + 1;

    int cta_row = blockIdx.x * 64;
    int local_base = warp_id * 16;
    int base_row = cta_row + local_base;
    int n_g32 = K >> 5;
    int n_tiles = (n_g32 + 7) >> 3;
    int n_out_grps = N >> 5;

    __shared__ BlockQ8_1 s_x[2][16][8];
    __shared__ __align__(16) unsigned int s_w[2][4][16][32];
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];

    float fg0 = 0.0f, fg1 = 0.0f, fg2 = 0.0f, fg3 = 0.0f;
    float fg4 = 0.0f, fg5 = 0.0f, fg6 = 0.0f, fg7 = 0.0f;
    float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f;
    float fu4 = 0.0f, fu5 = 0.0f, fu6 = 0.0f, fu7 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        m16_load_x_tile_8(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        m16_stage_q4_warp_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_q4, wg_sc, wg_mn, base_row, N, n_g32, 0, tg0, lane);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cx = it & 1;
        int nx = cx ^ 1;
        int g_tile = it << 3;
        int tile_g = min(8, n_g32 - g_tile);

        // Prefetch Up(it) into stage 1 while waiting for Gate(it) in stage 0
        m16_stage_q4_warp_async(s_w[1][warp_id], s_sc[1][warp_id], s_mn[1][warp_id], wu_q4, wu_sc, wu_mn, base_row, N, n_g32, g_tile, tile_g, lane);
        cp_async_commit();
        cp_async_wait_1();
        __syncthreads();

        // Gate(it) MMAs
        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g) {
                int off = gi * 4 + w_idx;
                unsigned int a0 = (s_w[0][warp_id][g][off]         >> sh) & 0x0F0F0F0Fu;
                unsigned int a1 = (s_w[0][warp_id][g + 8][off]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a2 = (s_w[0][warp_id][g][off + 2]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a3 = (s_w[0][warp_id][g + 8][off + 2] >> sh) & 0x0F0F0F0Fu;
                float sc0 = m16_f16_to_f32(s_sc[0][warp_id][g][gi]);
                float mn0 = m16_f16_to_f32(s_mn[0][warp_id][g][gi]);
                float sc1 = m16_f16_to_f32(s_sc[0][warp_id][g + 8][gi]);
                float mn1 = m16_f16_to_f32(s_mn[0][warp_id][g + 8][gi]);
                {
                    unsigned int b0 = (unsigned int)s_x[cx][g][gi].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cx][g][gi].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    fg0 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][col0][gi].d_f16), (float)d0, mn0 * m16_f16_to_f32(s_x[cx][col0][gi].s_f16));
                    fg1 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][col1][gi].d_f16), (float)d1, mn0 * m16_f16_to_f32(s_x[cx][col1][gi].s_f16));
                    fg2 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][col0][gi].d_f16), (float)d2, mn1 * m16_f16_to_f32(s_x[cx][col0][gi].s_f16));
                    fg3 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][col1][gi].d_f16), (float)d3, mn1 * m16_f16_to_f32(s_x[cx][col1][gi].s_f16));
                }
                {
                    unsigned int b0 = (unsigned int)s_x[cx][8 + g][gi].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cx][8 + g][gi].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    fg4 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][8 + col0][gi].d_f16), (float)d0, mn0 * m16_f16_to_f32(s_x[cx][8 + col0][gi].s_f16));
                    fg5 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][8 + col1][gi].d_f16), (float)d1, mn0 * m16_f16_to_f32(s_x[cx][8 + col1][gi].s_f16));
                    fg6 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][8 + col0][gi].d_f16), (float)d2, mn1 * m16_f16_to_f32(s_x[cx][8 + col0][gi].s_f16));
                    fg7 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][8 + col1][gi].d_f16), (float)d3, mn1 * m16_f16_to_f32(s_x[cx][8 + col1][gi].s_f16));
                }
            }
        }
        __syncthreads();

        // Prefetch Gate(it+1) into stage 0 while waiting for Up(it) in stage 1
        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g = min(8, n_g32 - ng_tile);
            m16_load_x_tile_8(s_x[nx], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            m16_stage_q4_warp_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_q4, wg_sc, wg_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        // Up(it) MMAs
        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g) {
                int off = gi * 4 + w_idx;
                unsigned int a0 = (s_w[1][warp_id][g][off]         >> sh) & 0x0F0F0F0Fu;
                unsigned int a1 = (s_w[1][warp_id][g + 8][off]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a2 = (s_w[1][warp_id][g][off + 2]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a3 = (s_w[1][warp_id][g + 8][off + 2] >> sh) & 0x0F0F0F0Fu;
                float sc0 = m16_f16_to_f32(s_sc[1][warp_id][g][gi]);
                float mn0 = m16_f16_to_f32(s_mn[1][warp_id][g][gi]);
                float sc1 = m16_f16_to_f32(s_sc[1][warp_id][g + 8][gi]);
                float mn1 = m16_f16_to_f32(s_mn[1][warp_id][g + 8][gi]);
                {
                    unsigned int b0 = (unsigned int)s_x[cx][g][gi].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cx][g][gi].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    fu0 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][col0][gi].d_f16), (float)d0, mn0 * m16_f16_to_f32(s_x[cx][col0][gi].s_f16));
                    fu1 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][col1][gi].d_f16), (float)d1, mn0 * m16_f16_to_f32(s_x[cx][col1][gi].s_f16));
                    fu2 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][col0][gi].d_f16), (float)d2, mn1 * m16_f16_to_f32(s_x[cx][col0][gi].s_f16));
                    fu3 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][col1][gi].d_f16), (float)d3, mn1 * m16_f16_to_f32(s_x[cx][col1][gi].s_f16));
                }
                {
                    unsigned int b0 = (unsigned int)s_x[cx][8 + g][gi].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cx][8 + g][gi].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    fu4 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][8 + col0][gi].d_f16), (float)d0, mn0 * m16_f16_to_f32(s_x[cx][8 + col0][gi].s_f16));
                    fu5 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][8 + col1][gi].d_f16), (float)d1, mn0 * m16_f16_to_f32(s_x[cx][8 + col1][gi].s_f16));
                    fu6 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][8 + col0][gi].d_f16), (float)d2, mn1 * m16_f16_to_f32(s_x[cx][8 + col0][gi].s_f16));
                    fu7 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][8 + col1][gi].d_f16), (float)d3, mn1 * m16_f16_to_f32(s_x[cx][8 + col1][gi].s_f16));
                }
            }
        }
        __syncthreads();
    }

    // Reuse s_w[0] (8,192 B) as float sm_act[16][64] (4,096 B)
    float* sm_act = (float*)(&s_w[0][0][0][0]);
    sm_act[col0 * 64 + local_base + g]           = m16_silu(fg0) * fu0;
    sm_act[col1 * 64 + local_base + g]           = m16_silu(fg1) * fu1;
    sm_act[col0 * 64 + local_base + g + 8]       = m16_silu(fg2) * fu2;
    sm_act[col1 * 64 + local_base + g + 8]       = m16_silu(fg3) * fu3;
    sm_act[(8 + col0) * 64 + local_base + g]     = m16_silu(fg4) * fu4;
    sm_act[(8 + col1) * 64 + local_base + g]     = m16_silu(fg5) * fu5;
    sm_act[(8 + col0) * 64 + local_base + g + 8] = m16_silu(fg6) * fu6;
    sm_act[(8 + col1) * 64 + local_base + g + 8] = m16_silu(fg7) * fu7;
    __syncthreads();

    int base_grp = blockIdx.x * 2;
    for (int b = warp_id; b < T * 2; b += 4) {
        int ti = b >> 1;
        int gl = b & 1;
        int gg = base_grp + gl;
        if (gg < n_out_grps) {
            m16_warp_quantize_q8_1(sm_act[ti * 64 + gl * 32 + lane], lane, out_q8 + (long long)ti * n_out_grps + gg);
        }
    }
}

// ============================================================================
// 5. Q3_1 Group-64 Fused Gate + Up + SwiGLU + BlockQ8_1 (T=1..16, 1-Read X!)
//    SMEM: 23.5 KB -> 2 CTAs/SM on RTX 3060!
// ============================================================================
extern "C" __global__ void q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16_kernel(
    const unsigned char* __restrict__ wg_lo2, const unsigned char* __restrict__ wg_hi1,
    const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_lo2, const unsigned char* __restrict__ wu_hi1,
    const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_q8,
    int N, int K, int T
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int is_odd = t & 1;
    int blk8 = t >> 1;
    int col0 = t * 2;
    int col1 = col0 + 1;

    int cta_row = blockIdx.x * 64;
    int local_base = warp_id * 16;
    int base_row = cta_row + local_base;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 3) >> 2;
    int n_out_grps = N >> 5;

    __shared__ BlockQ8_1 s_x[2][16][8];
    __shared__ __align__(16) unsigned int s_lo[2][4][16][16];
    __shared__ __align__(16) unsigned int s_hi[2][4][16][8];
    __shared__ unsigned short s_sc[2][4][16][4];
    __shared__ unsigned short s_mn[2][4][16][4];

    float fg0 = 0.0f, fg1 = 0.0f, fg2 = 0.0f, fg3 = 0.0f;
    float fg4 = 0.0f, fg5 = 0.0f, fg6 = 0.0f, fg7 = 0.0f;
    float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f;
    float fu4 = 0.0f, fu5 = 0.0f, fu6 = 0.0f, fu7 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(4, n_g64);
        m16_load_x_tile_8(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        m16_stage_q3_4g_warp_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_lo2, wg_hi1, wg_sc, wg_mn, base_row, N, n_g64, 0, tg0, lane);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cx = it & 1;
        int nx = cx ^ 1;
        int g_tile = it << 2;
        int tile_g64 = min(4, n_g64 - g_tile);

        // Prefetch Up(it) into stage 1 while waiting for Gate(it) in stage 0
        m16_stage_q3_4g_warp_async(s_lo[1][warp_id], s_hi[1][warp_id], s_sc[1][warp_id], s_mn[1][warp_id], wu_lo2, wu_hi1, wu_sc, wu_mn, base_row, N, n_g64, g_tile, tile_g64, lane);
        cp_async_commit();
        cp_async_wait_1();
        __syncthreads();

        // Gate(it) MMAs
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < tile_g64) {
                float sc0 = m16_f16_to_f32(s_sc[0][warp_id][g][gi]);
                float mn0 = m16_f16_to_f32(s_mn[0][warp_id][g][gi]);
                float sc1 = m16_f16_to_f32(s_sc[0][warp_id][g + 8][gi]);
                float mn1 = m16_f16_to_f32(s_mn[0][warp_id][g + 8][gi]);
                #pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    int s_idx = (gi << 1) + sb;
                    unsigned int a0, a1, a2, a3;
                    m16_q3_unpack_pair(s_lo[0][warp_id][g][gi * 4 + sb * 2 + is_odd],     s_hi[0][warp_id][g][gi * 2 + sb],     is_odd, blk8, a0, a2);
                    m16_q3_unpack_pair(s_lo[0][warp_id][g + 8][gi * 4 + sb * 2 + is_odd], s_hi[0][warp_id][g + 8][gi * 2 + sb], is_odd, blk8, a1, a3);
                    {
                        unsigned int b0 = (unsigned int)s_x[cx][g][s_idx].qs[t];
                        unsigned int b1 = (unsigned int)s_x[cx][g][s_idx].qs[4 + t];
                        int d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        fg0 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][col0][s_idx].d_f16), (float)d0, mn0 * m16_f16_to_f32(s_x[cx][col0][s_idx].s_f16));
                        fg1 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][col1][s_idx].d_f16), (float)d1, mn0 * m16_f16_to_f32(s_x[cx][col1][s_idx].s_f16));
                        fg2 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][col0][s_idx].d_f16), (float)d2, mn1 * m16_f16_to_f32(s_x[cx][col0][s_idx].s_f16));
                        fg3 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][col1][s_idx].d_f16), (float)d3, mn1 * m16_f16_to_f32(s_x[cx][col1][s_idx].s_f16));
                    }
                    {
                        unsigned int b0 = (unsigned int)s_x[cx][8 + g][s_idx].qs[t];
                        unsigned int b1 = (unsigned int)s_x[cx][8 + g][s_idx].qs[4 + t];
                        int d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        fg4 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][8 + col0][s_idx].d_f16), (float)d0, mn0 * m16_f16_to_f32(s_x[cx][8 + col0][s_idx].s_f16));
                        fg5 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][8 + col1][s_idx].d_f16), (float)d1, mn0 * m16_f16_to_f32(s_x[cx][8 + col1][s_idx].s_f16));
                        fg6 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][8 + col0][s_idx].d_f16), (float)d2, mn1 * m16_f16_to_f32(s_x[cx][8 + col0][s_idx].s_f16));
                        fg7 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][8 + col1][s_idx].d_f16), (float)d3, mn1 * m16_f16_to_f32(s_x[cx][8 + col1][s_idx].s_f16));
                    }
                }
            }
        }
        __syncthreads();

        // Prefetch Gate(it+1) into stage 0 while waiting for Up(it) in stage 1
        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 2;
            int ntile_g64 = min(4, n_g64 - ng_tile);
            m16_load_x_tile_8(s_x[nx], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            m16_stage_q3_4g_warp_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_lo2, wg_hi1, wg_sc, wg_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        // Up(it) MMAs
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < tile_g64) {
                float sc0 = m16_f16_to_f32(s_sc[1][warp_id][g][gi]);
                float mn0 = m16_f16_to_f32(s_mn[1][warp_id][g][gi]);
                float sc1 = m16_f16_to_f32(s_sc[1][warp_id][g + 8][gi]);
                float mn1 = m16_f16_to_f32(s_mn[1][warp_id][g + 8][gi]);
                #pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    int s_idx = (gi << 1) + sb;
                    unsigned int a0, a1, a2, a3;
                    m16_q3_unpack_pair(s_lo[1][warp_id][g][gi * 4 + sb * 2 + is_odd],     s_hi[1][warp_id][g][gi * 2 + sb],     is_odd, blk8, a0, a2);
                    m16_q3_unpack_pair(s_lo[1][warp_id][g + 8][gi * 4 + sb * 2 + is_odd], s_hi[1][warp_id][g + 8][gi * 2 + sb], is_odd, blk8, a1, a3);
                    {
                        unsigned int b0 = (unsigned int)s_x[cx][g][s_idx].qs[t];
                        unsigned int b1 = (unsigned int)s_x[cx][g][s_idx].qs[4 + t];
                        int d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        fu0 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][col0][s_idx].d_f16), (float)d0, mn0 * m16_f16_to_f32(s_x[cx][col0][s_idx].s_f16));
                        fu1 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][col1][s_idx].d_f16), (float)d1, mn0 * m16_f16_to_f32(s_x[cx][col1][s_idx].s_f16));
                        fu2 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][col0][s_idx].d_f16), (float)d2, mn1 * m16_f16_to_f32(s_x[cx][col0][s_idx].s_f16));
                        fu3 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][col1][s_idx].d_f16), (float)d3, mn1 * m16_f16_to_f32(s_x[cx][col1][s_idx].s_f16));
                    }
                    {
                        unsigned int b0 = (unsigned int)s_x[cx][8 + g][s_idx].qs[t];
                        unsigned int b1 = (unsigned int)s_x[cx][8 + g][s_idx].qs[4 + t];
                        int d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        fu4 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][8 + col0][s_idx].d_f16), (float)d0, mn0 * m16_f16_to_f32(s_x[cx][8 + col0][s_idx].s_f16));
                        fu5 += fmaf(sc0 * m16_f16_to_f32(s_x[cx][8 + col1][s_idx].d_f16), (float)d1, mn0 * m16_f16_to_f32(s_x[cx][8 + col1][s_idx].s_f16));
                        fu6 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][8 + col0][s_idx].d_f16), (float)d2, mn1 * m16_f16_to_f32(s_x[cx][8 + col0][s_idx].s_f16));
                        fu7 += fmaf(sc1 * m16_f16_to_f32(s_x[cx][8 + col1][s_idx].d_f16), (float)d3, mn1 * m16_f16_to_f32(s_x[cx][8 + col1][s_idx].s_f16));
                    }
                }
            }
        }
        __syncthreads();
    }

    // Reuse s_lo[0] (4,096 B) as float sm_act[16][64] (4,096 B)
    float* sm_act = (float*)(&s_lo[0][0][0][0]);
    sm_act[col0 * 64 + local_base + g]           = m16_silu(fg0) * fu0;
    sm_act[col1 * 64 + local_base + g]           = m16_silu(fg1) * fu1;
    sm_act[col0 * 64 + local_base + g + 8]       = m16_silu(fg2) * fu2;
    sm_act[col1 * 64 + local_base + g + 8]       = m16_silu(fg3) * fu3;
    sm_act[(8 + col0) * 64 + local_base + g]     = m16_silu(fg4) * fu4;
    sm_act[(8 + col1) * 64 + local_base + g]     = m16_silu(fg5) * fu5;
    sm_act[(8 + col0) * 64 + local_base + g + 8] = m16_silu(fg6) * fu6;
    sm_act[(8 + col1) * 64 + local_base + g + 8] = m16_silu(fg7) * fu7;
    __syncthreads();

    int base_grp = blockIdx.x * 2;
    for (int b = warp_id; b < T * 2; b += 4) {
        int ti = b >> 1;
        int gl = b & 1;
        int gg = base_grp + gl;
        if (gg < n_out_grps) {
            m16_warp_quantize_q8_1(sm_act[ti * 64 + gl * 32 + lane], lane, out_q8 + (long long)ti * n_out_grps + gg);
        }
    }
}

// ============================================================================
// 6. INT8 Tensor Core M=16 GQA-6 Shared-KV Sparse Verification Attention
//    Grid:  (n_head_kv=8, n_splits=8), Block: (192,) = 6 warps (6 x 16 = 96 Q-rows!)
//    SMEM:  35.5 KB (<= 48 KB default) -> 16x KV bandwidth reuse at 128K!
// ============================================================================
extern "C" __global__ void gqa6_int4_verify_m16_tc_split_kernel(
    const float* __restrict__ q_rot_m16,          // [16, n_head_q, 128] FP32
    const unsigned char* __restrict__ k_int4,     // [max_ctx, n_head_kv, 64] uint8
    const unsigned char* __restrict__ v_int4,     // [max_ctx, n_head_kv, 64] uint8
    const unsigned short* __restrict__ k_sc_f16,  // [max_ctx, n_head_kv, 4] f16
    const unsigned short* __restrict__ v_sc_f16,  // [max_ctx, n_head_kv, 4] f16
    const int* __restrict__ sel_pages,            // [n_head_kv, max_sel] int32
    const int* __restrict__ d_n_pages,            // [1] int32
    const int* __restrict__ d_pos,                // [1] int32
    float* __restrict__ partial_out,              // [16, n_head_q, n_splits, 128] FP32
    float* __restrict__ partial_m,                // [16, n_head_q, n_splits] FP32
    float* __restrict__ partial_l,                // [16, n_head_q, n_splits] FP32
    float kq_scale,
    int n_head_q,
    int n_head_kv,
    int max_sel,
    int n_splits
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..5 (6 warps x 16 = 96 Q-rows!)
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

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

    if (p_start >= n_pages && sp > 0) {
        if (t == 0) {
            long long p0 = ((long long)m0 * n_head_q + h0) * n_splits + sp;
            long long p1 = ((long long)m1 * n_head_q + h1) * n_splits + sp;
            partial_m[p0] = -1e30f; partial_l[p0] = 0.0f;
            partial_m[p1] = -1e30f; partial_l[p1] = 0.0f;
        }
        return;
    }

    __shared__ unsigned int s_q_i8[96][33];    // 12,672 B
    __shared__ float s_q_sc[96][4];            //  1,536 B
    __shared__ unsigned int s_k_i8[32][33];    //  4,224 B
    __shared__ unsigned int s_vt_i8[128][9];   //  4,608 B
    __shared__ float s_ks[32][4];              //    512 B
    __shared__ float s_vs[32][4];              //    512 B
    __shared__ float s_p[6][16][32];           // 12,288 B

    // 1. On-the-fly Group-32 INT8 quantization of this warp's 16 Q-rows
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int qr = qr_base + r;
        int mq = qr / 6;
        int hq = kh * 6 + (qr - mq * 6);
        const float* q_ptr = q_rot_m16 + ((long long)mq * n_head_q + hq) * 128;

        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            float qv = __ldg(q_ptr + grp * 32 + lane) * kq_scale;
            float q_amax = m16_warp_max_xor(fabsf(qv));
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

    float m_max0 = -1e30f, l_sum0 = 0.0f;
    float m_max1 = -1e30f, l_sum1 = 0.0f;
    float o0[16][2];
    float o1[16][2];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o0[nt][0] = 0.0f; o0[nt][1] = 0.0f;
        o1[nt][0] = 0.0f; o1[nt][1] = 0.0f;
    }

    auto stage_kv_tile = [&](int token_base, int tile_len) {
        if (tid < 128) {
            int ti = tid >> 2;
            int u4 = tid & 3;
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
                s_ks[ti][u4] = m16_f16_to_f32(__ldg(k_sc_f16 + kv_slot * 4 + u4));

                uint4 vv = __ldg((const uint4*)(v_int4 + kv_slot * 64 + u4 * 16));
                s_vs[ti][u4] = m16_f16_to_f32(__ldg(v_sc_f16 + kv_slot * 4 + u4));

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

    auto process_tile_tc = [&](int tile_len, int causal_self) {
        int n_kt = causal_self ? 2 : 4;  // 16 self-tokens = 2 x 8!
        float sc0[4], sc1[4], sc2[4], sc3[4];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            sc0[kt] = -1e30f; sc1[kt] = -1e30f;
            sc2[kt] = -1e30f; sc3[kt] = -1e30f;
        }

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

    if (sp == 0) {
        stage_kv_tile(pos, 16);
        __syncthreads();
        process_tile_tc(16, 1);
    }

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

extern "C" __global__ void gqa6_int4_verify_m16_tc_combine_q8_1_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    BlockQ8_1* __restrict__ out_q8_m16,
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
    m16_warp_quantize_q8_1(val, lane, out_q8_m16 + mh * 4 + warp);
}
"""

_MOD: Optional[CudaModule] = None


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ptx_cache")
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = compile_and_load(
            name="nanbeige_m16_tc_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def quant_bf16_to_q8_1_t16(
    x_bf16: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """M-generic BF16 [M, K] -> EVEN/ODD interleaved BlockQ8_1 [M, (K//32)*36] uint8."""
    M, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if out_q8 is None:
        out_q8 = torch.empty((M, (K // 32) * 36), device=x_bf16.device, dtype=torch.uint8)
    _get_mod().get_kernel("quant_bf16_to_q8_1_t16_kernel").launch(
        (((K // 32) + 3) // 4, M, 1),
        (128, 1, 1),
        (x_bf16, out_q8, int(K)),
    )
    return out_q8


def fused_rmsnorm_q8_1_t16(
    x_bf16: torch.Tensor,
    norm_w_bf16: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """M-generic Fused RMSNorm + EVEN/ODD interleaved BlockQ8_1 [M, (K//32)*36] uint8."""
    M, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if out_q8 is None:
        out_q8 = torch.empty((M, (K // 32) * 36), device=x_bf16.device, dtype=torch.uint8)
    _get_mod().get_kernel("fused_rmsnorm_q8_1_t16_kernel").launch(
        (M, 1, 1),
        (256, 1, 1),
        (x_bf16, norm_w_bf16, out_q8, int(K), float(eps)),
    )
    return out_q8


def q4_1_v6_tc_t16(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_bf16: torch.Tensor,
    N: int,
    K: int,
    add_res: bool = False,
) -> torch.Tensor:
    """1-Read Full-Occupancy T=1..16 Q4_1 INT8 Tensor Core GEMV (2-stage cp.async + mma.m16n8k32)."""
    T = int(x_q8.shape[0])
    assert 1 <= T <= 16
    kname = "q4_1_v6_tc_add_res_t16_kernel" if add_res else "q4_1_v6_tc_t16_kernel"
    _get_mod().get_kernel(kname).launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (w_q4, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T)),
    )
    return out_bf16


def q3_1_g64_v6_tc_t16(
    w_lo2: torch.Tensor,
    w_hi1: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_bf16: torch.Tensor,
    N: int,
    K: int,
    add_res: bool = False,
) -> torch.Tensor:
    """1-Read Full-Occupancy T=1..16 Q3_1 Group-64 INT8 Tensor Core GEMV (2-stage cp.async + mma.m16n8k32)."""
    T = int(x_q8.shape[0])
    assert 1 <= T <= 16
    kname = "q3_1_g64_v6_tc_add_res_t16_kernel" if add_res else "q3_1_g64_v6_tc_t16_kernel"
    _get_mod().get_kernel(kname).launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T)),
    )
    return out_bf16


def q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16(
    wg_q4: torch.Tensor,
    wg_sc: torch.Tensor,
    wg_mn: torch.Tensor,
    wu_q4: torch.Tensor,
    wu_sc: torch.Tensor,
    wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_q8: torch.Tensor,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """1-Read Full-Occupancy T=1..16 Q4_1 Fused Gate+Up+SwiGLU+BlockQ8_1 Tensor Core Megakernel."""
    T = int(x_q8.shape[0])
    assert 1 <= T <= 16
    _get_mod().get_kernel("q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16_kernel").launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T)),
    )
    return out_q8


def q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16(
    wg_lo2: torch.Tensor,
    wg_hi1: torch.Tensor,
    wg_sc: torch.Tensor,
    wg_mn: torch.Tensor,
    wu_lo2: torch.Tensor,
    wu_hi1: torch.Tensor,
    wu_sc: torch.Tensor,
    wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_q8: torch.Tensor,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """1-Read Full-Occupancy T=1..16 Q3_1 G64 Fused Gate+Up+SwiGLU+BlockQ8_1 Tensor Core Megakernel."""
    T = int(x_q8.shape[0])
    assert 1 <= T <= 16
    _get_mod().get_kernel("q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16_kernel").launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T)),
    )
    return out_q8


class GQA6Int4VerifyM16TCScratch:
    """Pre-allocated CUDAGraph-safe scratch buffers for `gqa6_int4_verify_m16_tc_mma_dpos`."""

    def __init__(self, device: torch.device, n_head_q: int = 48, head_dim: int = 128, n_splits: int = 8) -> None:
        self.n_head_q = n_head_q
        self.head_dim = head_dim
        self.n_splits = n_splits
        self.partial_out = torch.empty((16, n_head_q, n_splits, head_dim), device=device, dtype=torch.float32)
        self.partial_m = torch.empty((16, n_head_q, n_splits), device=device, dtype=torch.float32)
        self.partial_l = torch.empty((16, n_head_q, n_splits), device=device, dtype=torch.float32)


def gqa6_int4_verify_m16_tc_mma_dpos(
    q_rot_m16: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_sc_f16: torch.Tensor,
    v_sc_f16: torch.Tensor,
    sel_pages: torch.Tensor,
    d_n_pages: torch.Tensor,
    d_pos: torch.Tensor,
    out_q8_m16: torch.Tensor,
    scratch_m16: Optional[GQA6Int4VerifyM16TCScratch] = None,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    n_splits: int = 8,
    kq_scale: Optional[float] = None,
) -> torch.Tensor:
    """INT8 Tensor Core M=16 Causal Shared-KV Verification Attention -> BlockQ8_1 [16, 192*36] (CUDAGraph-safe)."""
    if scratch_m16 is None:
        scratch_m16 = GQA6Int4VerifyM16TCScratch(q_rot_m16.device, n_head_q=n_head_q, head_dim=128, n_splits=n_splits)
    else:
        n_splits = min(n_splits, int(scratch_m16.n_splits))
    if kq_scale is None:
        kq_scale = 1.0 / math.sqrt(128.0)
    max_sel = int(sel_pages.shape[1])

    mod = _get_mod()
    mod.get_kernel("gqa6_int4_verify_m16_tc_split_kernel").launch(
        (n_head_kv, n_splits, 1),
        (192, 1, 1),
        (
            q_rot_m16, k_int4, v_int4, k_sc_f16, v_sc_f16,
            sel_pages, d_n_pages, d_pos,
            scratch_m16.partial_out, scratch_m16.partial_m, scratch_m16.partial_l,
            float(kq_scale), int(n_head_q), int(n_head_kv), int(max_sel), int(n_splits),
        ),
    )
    mod.get_kernel("gqa6_int4_verify_m16_tc_combine_q8_1_kernel").launch(
        (n_head_q, 16, 1),
        (128, 1, 1),
        (
            scratch_m16.partial_out, scratch_m16.partial_m, scratch_m16.partial_l,
            out_q8_m16, int(n_head_q), int(n_splits),
        ),
    )
    return out_q8_m16


def _dequant_q8_1_interleaved(q8_u8: torch.Tensor) -> torch.Tensor:
    M = q8_u8.shape[0]
    b = q8_u8.view(M, -1, 36)
    d = b[:, :, 0:2].contiguous().view(torch.float16).float()
    qs = b[:, :, 4:36].contiguous().view(torch.int8).float()
    qs8 = qs.view(M, -1, 4, 2, 4)
    out = torch.empty((M, qs8.shape[1], 4, 8), device=q8_u8.device, dtype=torch.float32)
    out[..., 0::2] = qs8[..., 0, :]
    out[..., 1::2] = qs8[..., 1, :]
    return (out.reshape(M, -1, 32) * d).reshape(M, -1)


def _dequant_q4_1(w_q4: torch.Tensor, w_sc: torch.Tensor, w_mn: torch.Tensor) -> torch.Tensor:
    N, half_K = w_q4.shape
    lo = (w_q4 & 0x0F).to(torch.float32)
    hi = ((w_q4 >> 4) & 0x0F).to(torch.float32)
    q = torch.stack([lo, hi], dim=-1).reshape(N, -1, 32)
    return (q * w_sc.float().unsqueeze(-1) + w_mn.float().unsqueeze(-1)).reshape(N, -1)


def _run_self_test() -> None:
    import torch.nn.functional as F
    from nanbeige_attn_tc_m8 import GQA6Int4VerifyM8TCScratch, gqa6_int4_verify_m8_tc_mma_dpos
    from nanbeige_kernels import quantize_q4_1_gpu
    from nanbeige_m8_kernels import (
        q3_1_g64_dp4a_gemv_t8,
        q3_1_g64_fused_gate_up_swiglu_q8_1_t8,
        q4_1_dp4a_gemv_t8,
        q4_1_fused_gate_up_swiglu_q8_1_t8,
    )
    from nanbeige_wave4_kernels import quantize_q3_1_g64_gpu

    torch.manual_seed(42)
    device = torch.device("cuda")
    T, N, K = 16, 10752, 3072

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.float().reshape(-1)
        b = b.float().reshape(-1)
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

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

    # 1. RMSNorm + Quant T=16
    x = torch.randn((T, K), device=device, dtype=torch.bfloat16)
    nw = torch.randn((K,), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    x_q8 = fused_rmsnorm_q8_1_t16(x, nw, eps=1e-5)
    x_norm_ref = F.rms_norm(x.float(), (K,), nw.float(), 1e-5)
    assert cos(_dequant_q8_1_interleaved(x_q8), x_norm_ref) >= 0.9999
    x_q8_t8 = x_q8[:8].contiguous()

    # 2. Q4_1 T=16 vs T=8 (N=10752, K=3072)
    wg_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.02
    wu_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.02
    wg_q4, wg_sc4, wg_mn4 = quantize_q4_1_gpu(wg_f)
    wu_q4, wu_sc4, wu_mn4 = quantize_q4_1_gpu(wu_f)
    wg_dq4 = _dequant_q4_1(wg_q4, wg_sc4, wg_mn4)
    wu_dq4 = _dequant_q4_1(wu_q4, wu_sc4, wu_mn4)
    x_dq = _dequant_q8_1_interleaved(x_q8)

    out16 = torch.empty((T, N), device=device, dtype=torch.bfloat16)
    out8 = torch.empty((8, N), device=device, dtype=torch.bfloat16)
    q4_1_v6_tc_t16(wg_q4, wg_sc4, wg_mn4, x_q8, out16, N, K)
    c_q4 = cos(out16, x_dq @ wg_dq4.t())
    assert c_q4 >= 0.99995, f"q4_1_v6_tc_t16 cos={c_q4}"
    us_q4_t8 = _bench_graph(lambda: q4_1_dp4a_gemv_t8(wg_q4, wg_sc4, wg_mn4, x_q8_t8, out8, N, K))
    us_q4_t16 = _bench_graph(lambda: q4_1_v6_tc_t16(wg_q4, wg_sc4, wg_mn4, x_q8, out16, N, K))
    print(f"[PASS] Q4_1 GEMV (10752x3072): cos={c_q4:.7f} | T=8={us_q4_t8:.2f} us vs T=16={us_q4_t16:.2f} us ({us_q4_t16 / us_q4_t8:.2f}x for 2x tokens!)")

    gu_q8_16 = torch.empty((T, (N // 32) * 36), device=device, dtype=torch.uint8)
    gu_q8_8 = torch.empty((8, (N // 32) * 36), device=device, dtype=torch.uint8)
    q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x_q8, gu_q8_16, N, K)
    c_gu4 = cos(_dequant_q8_1_interleaved(gu_q8_16), F.silu(x_dq @ wg_dq4.t()) * (x_dq @ wu_dq4.t()))
    assert c_gu4 >= 0.99995, f"q4_1_gu_t16 cos={c_gu4}"
    us_gu4_t8 = _bench_graph(lambda: q4_1_fused_gate_up_swiglu_q8_1_t8(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x_q8_t8, gu_q8_8, N, K))
    us_gu4_t16 = _bench_graph(lambda: q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x_q8, gu_q8_16, N, K))
    print(f"[PASS] Q4_1 Gate+Up (10752x3072): cos={c_gu4:.7f} | T=8={us_gu4_t8:.2f} us vs T=16={us_gu4_t16:.2f} us ({us_gu4_t16 / us_gu4_t8:.2f}x for 2x tokens!)")

    # 3. Q3_1 G64 T=16 vs T=8 (N=10752, K=3072)
    wg_lo2, wg_hi1, wg_sc3, wg_mn3 = quantize_q3_1_g64_gpu(wg_f)
    wu_lo2, wu_hi1, wu_sc3, wu_mn3 = quantize_q3_1_g64_gpu(wu_f)
    q3_1_g64_dp4a_gemv_t8(wg_lo2, wg_hi1, wg_sc3, wg_mn3, x_q8_t8, out8, N, K)
    q3_1_g64_v6_tc_t16(wg_lo2, wg_hi1, wg_sc3, wg_mn3, x_q8, out16, N, K)
    c_q3 = cos(out16[:8], out8)
    assert c_q3 >= 0.99999, f"q3_1_v6_tc_t16 cos={c_q3}"
    us_q3_t8 = _bench_graph(lambda: q3_1_g64_dp4a_gemv_t8(wg_lo2, wg_hi1, wg_sc3, wg_mn3, x_q8_t8, out8, N, K))
    us_q3_t16 = _bench_graph(lambda: q3_1_g64_v6_tc_t16(wg_lo2, wg_hi1, wg_sc3, wg_mn3, x_q8, out16, N, K))
    print(f"[PASS] Q3_1 GEMV (10752x3072): cos={c_q3:.7f} | T=8={us_q3_t8:.2f} us vs T=16={us_q3_t16:.2f} us ({us_q3_t16 / us_q3_t8:.2f}x for 2x tokens!)")

    q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo2, wg_hi1, wg_sc3, wg_mn3, wu_lo2, wu_hi1, wu_sc3, wu_mn3, x_q8_t8, gu_q8_8, N, K)
    q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16(wg_lo2, wg_hi1, wg_sc3, wg_mn3, wu_lo2, wu_hi1, wu_sc3, wu_mn3, x_q8, gu_q8_16, N, K)
    c_gu3 = cos(_dequant_q8_1_interleaved(gu_q8_16)[:8], _dequant_q8_1_interleaved(gu_q8_8))
    assert c_gu3 >= 0.99999, f"q3_1_gu_t16 cos={c_gu3}"
    us_gu3_t8 = _bench_graph(lambda: q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo2, wg_hi1, wg_sc3, wg_mn3, wu_lo2, wu_hi1, wu_sc3, wu_mn3, x_q8_t8, gu_q8_8, N, K))
    us_gu3_t16 = _bench_graph(lambda: q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16(wg_lo2, wg_hi1, wg_sc3, wg_mn3, wu_lo2, wu_hi1, wu_sc3, wu_mn3, x_q8, gu_q8_16, N, K))
    print(f"[PASS] Q3_1 Gate+Up (10752x3072): cos={c_gu3:.7f} | T=8={us_gu3_t8:.2f} us vs T=16={us_gu3_t16:.2f} us ({us_gu3_t16 / us_gu3_t8:.2f}x for 2x tokens!)")

    # 4. 128K M=16 Shared-KV Attention vs M=8
    n_head_q, n_head_kv, D = 48, 8, 128
    max_ctx, max_sel = 131072 + 32, 74
    k_int4 = torch.randint(0, 256, (max_ctx, n_head_kv, 64), device=device, dtype=torch.uint8)
    v_int4 = torch.randint(0, 256, (max_ctx, n_head_kv, 64), device=device, dtype=torch.uint8)
    k_sc_f16 = torch.rand((max_ctx, n_head_kv, 4), device=device, dtype=torch.float16) * 0.15 + 0.05
    v_sc_f16 = torch.rand((max_ctx, n_head_kv, 4), device=device, dtype=torch.float16) * 0.15 + 0.05
    q_rot_16 = torch.randn((16, n_head_q, D), device=device, dtype=torch.float32) * 0.7

    pos = 131000
    n_total_pages = (pos + 31) // 32
    sel_pages = torch.linspace(0, n_total_pages - 1, max_sel, device=device).long().to(torch.int32).unsqueeze(0).expand(n_head_kv, -1).contiguous()
    d_n_pages = torch.tensor([max_sel], device=device, dtype=torch.int32)
    d_pos = torch.tensor([pos], device=device, dtype=torch.int32)

    sc8 = GQA6Int4VerifyM8TCScratch(device, n_head_q=n_head_q, head_dim=D, n_splits=8)
    sc16 = GQA6Int4VerifyM16TCScratch(device, n_head_q=n_head_q, head_dim=D, n_splits=8)
    a_out8 = torch.empty((8, 192 * 36), device=device, dtype=torch.uint8)
    a_out16 = torch.empty((16, 192 * 36), device=device, dtype=torch.uint8)

    gqa6_int4_verify_m8_tc_mma_dpos(q_rot_16[:8].contiguous(), k_int4, v_int4, k_sc_f16, v_sc_f16, sel_pages, d_n_pages, d_pos, a_out8, scratch_m8=sc8, n_splits=8)
    gqa6_int4_verify_m16_tc_mma_dpos(q_rot_16, k_int4, v_int4, k_sc_f16, v_sc_f16, sel_pages, d_n_pages, d_pos, a_out16, scratch_m16=sc16, n_splits=8)
    c_attn = cos(_dequant_q8_1_interleaved(a_out16)[:8], _dequant_q8_1_interleaved(a_out8))
    assert c_attn >= 0.99995, f"m16 attn cos={c_attn}"
    us_a8 = _bench_graph(lambda: gqa6_int4_verify_m8_tc_mma_dpos(q_rot_16[:8].contiguous(), k_int4, v_int4, k_sc_f16, v_sc_f16, sel_pages, d_n_pages, d_pos, a_out8, scratch_m8=sc8, n_splits=8))
    us_a16 = _bench_graph(lambda: gqa6_int4_verify_m16_tc_mma_dpos(q_rot_16, k_int4, v_int4, k_sc_f16, v_sc_f16, sel_pages, d_n_pages, d_pos, a_out16, scratch_m16=sc16, n_splits=8))
    print(f"[PASS] 128K Attn (74pg): cos(m=0..7)={c_attn:.7f} | M=8={us_a8:.2f} us vs M=16={us_a16:.2f} us ({us_a16 / us_a8:.2f}x for 2x tokens!)")


__all__ = [
    "quant_bf16_to_q8_1_t16",
    "fused_rmsnorm_q8_1_t16",
    "q4_1_v6_tc_t16",
    "q3_1_g64_v6_tc_t16",
    "q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16",
    "q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16",
    "GQA6Int4VerifyM16TCScratch",
    "gqa6_int4_verify_m16_tc_mma_dpos",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
