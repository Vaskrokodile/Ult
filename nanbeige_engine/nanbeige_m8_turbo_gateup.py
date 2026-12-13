"""Nanbeige4.3-3B M=8 High-Occupancy 32-Row/CTA Turbo Fused Gate+Up+SwiGLU+BlockQ8_1
(NVRTC 12.4, sm_86, 100% CUDAGraph-safe, FULL 128-byte coalesced cache lines!).

Eliminates the 1-CTA/SM occupancy bottleneck in `v6_tc` Gate+Up (`~7.7 ms/cycle` across 44L):
  - `Grid=(336,)`, `Block=(64,)` (2 warps = 32 rows/CTA = exact 12 x 28 SMs = 0% wave tail!).
  - Keeps FULL 128-byte coalesced `cp.async.cg.shared.global` cache lines (`8` Group-64/tile for Q3_1,
    `8` Group-32/tile for Q4_1) + 16B `cp.async` for `s_sc/s_mn`!
  - Uses 1-stage `s_x` (shared cleanly between Gate(it) and Up(it)!) -> cuts SMEM to:
      * `q3_1_g64_fused_gate_up_swiglu_q8_1_turbo_t8`: **19.0 KB SMEM -> 2 CTAs/SM** (vs 39.9 KB 1 CTA/SM!)
      * `q4_1_fused_gate_up_swiglu_q8_1_turbo_t8`:     **12.5 KB SMEM -> 3 CTAs/SM** (vs 27.1 KB 1 CTA/SM!)

Exports:
  - `q3_1_g64_fused_gate_up_swiglu_q8_1_turbo_t8`
  - `q4_1_fused_gate_up_swiglu_q8_1_turbo_t8`
"""

from __future__ import annotations

import argparse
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

__device__ __forceinline__ float gu_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short gu_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float gu_silu(float x) {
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

__device__ __forceinline__ int gu_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int p_lo = (lo8 & 0x03u)
                      | ((lo8 & 0x0Cu) << 6)
                      | ((lo8 & 0x30u) << 12)
                      | ((lo8 & 0xC0u) << 18);
    unsigned int p_hi = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(p_lo | p_hi);
}

__device__ __forceinline__ void gu_q3_unpack_pair(
    unsigned int lo_w, unsigned int hi32, int is_odd, int blk8,
    unsigned int &a_lo, unsigned int &a_hi
) {
    int lo_sh0 = blk8 * 8;
    int hi_sh0 = is_odd * 16 + blk8 * 4;
    a_lo = (unsigned int)gu_q3_unpack4((lo_w >> lo_sh0) & 0xFFu,        (hi32 >> hi_sh0) & 0xFu);
    a_hi = (unsigned int)gu_q3_unpack4((lo_w >> (lo_sh0 + 16)) & 0xFFu, (hi32 >> (hi_sh0 + 8)) & 0xFu);
}

__device__ __forceinline__ float gu_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void gu_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = gu_warp_max_xor(fabsf(v));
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
        dst->d_f16 = gu_f32_to_f16(d_sc);
        dst->s_f16 = gu_f32_to_f16(d_sc * (float)q_sum);
    }
}

__device__ __forceinline__ void gu_load_x_tile_8_b64(
    BlockQ8_1 s_x[8][8],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    int ti = tid >> 3;
    int gi = tid & 7;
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

__device__ __forceinline__ void gu_load_x_tile_16_b64(
    BlockQ8_1 s_x[8][16],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    // 64 threads load 8 x 16 = 128 BlockQ8_1 blocks (2 blocks/thread)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int idx = tid + pass * 64;
        int ti = idx >> 4;
        int gi = idx & 15;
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
}

__device__ __forceinline__ void gu_stage_q3_8g_async(
    unsigned int s_lo[16][32],
    unsigned int s_hi[16][16],
    unsigned short s_sc[16][8],
    unsigned short s_mn[16][8],
    const unsigned char* __restrict__ w_lo2,
    const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    int base_row, int N, int n_g64, int g_tile, int tile_g64, int lane
) {
    // 8 consecutive 16B transfers = FULL 128-byte coalesced cache line!
    int c8 = lane & 7;
    int r4 = lane >> 3;
    #pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        int r_loc = rb + r4;
        int row = min(base_row + r_loc, N - 1);
        if (c8 < tile_g64) {
            int gk = g_tile + c8;
            cp_async_cg_16(&s_lo[r_loc][c8 * 4], w_lo2 + (long long)row * n_g64 * 16 + (long long)gk * 16);
            cp_async_ca_8(&s_hi[r_loc][c8 * 2],  w_hi1 + (long long)row * n_g64 * 8  + (long long)gk * 8);
        }
    }
    if (tile_g64 == 8 && lane < 16) {
        int row = min(base_row + lane, N - 1);
        cp_async_cg_16(&s_sc[lane][0], w_sc + (long long)row * n_g64 + g_tile);
        cp_async_cg_16(&s_mn[lane][0], w_mn + (long long)row * n_g64 + g_tile);
    } else if (tile_g64 < 8) {
        #pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int r_loc = rb + r4;
            int row = min(base_row + r_loc, N - 1);
            if (c8 < tile_g64) {
                int gk = g_tile + c8;
                s_sc[r_loc][c8] = __ldg(w_sc + (long long)row * n_g64 + gk);
                s_mn[r_loc][c8] = __ldg(w_mn + (long long)row * n_g64 + gk);
            }
        }
    }
}

__device__ __forceinline__ void gu_stage_q4_8g_async(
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

// ============================================================================
// 1. Q3_1 Group-64 Turbo Fused Gate+Up+SwiGLU+BlockQ8_1 (T=1..8)
//    Grid: (N/32,) = (336,) [12 x 28 SMs = 0% tail!], Block: (64,) [2 warps]
//    SMEM: 19.0 KB -> 2 CTAs/SM (vs 39.9 KB 1 CTA/SM in v6_tc!), FULL 128B lines!
// ============================================================================
extern "C" __global__ void q3_1_g64_fused_gate_up_swiglu_q8_1_turbo_t8_kernel(
    const unsigned char* __restrict__ wg_lo2, const unsigned char* __restrict__ wg_hi1,
    const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_lo2, const unsigned char* __restrict__ wu_hi1,
    const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_q8,
    int N, int K, int T
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0 or 1
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int is_odd = t & 1;
    int blk8 = t >> 1;
    int col0 = t * 2;
    int col1 = col0 + 1;

    int cta_row = blockIdx.x * 32;
    int local_base = warp_id * 16;
    int base_row = cta_row + local_base;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 7) >> 3;
    int n_out_grps = N >> 5;

    // 19.0 KB SMEM (1-stage s_x shared across Gate+Up, 2-stage Gate/Up weights!)
    __shared__ BlockQ8_1 s_x[8][16];                           // 4,608 B
    __shared__ __align__(16) unsigned int s_lo[2][2][16][32];  // 8,192 B (0=Gate, 1=Up)
    __shared__ __align__(16) unsigned int s_hi[2][2][16][16];  // 4,096 B
    __shared__ __align__(16) unsigned short s_sc[2][2][16][8]; // 1,024 B
    __shared__ __align__(16) unsigned short s_mn[2][2][16][8]; // 1,024 B

    float fg0 = 0.0f, fg1 = 0.0f, fg2 = 0.0f, fg3 = 0.0f;
    float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g64);
        gu_stage_q3_8g_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_lo2, wg_hi1, wg_sc, wg_mn, base_row, N, n_g64, 0, tg0, lane);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int g_tile = it << 3;
        int tile_g64 = min(8, n_g64 - g_tile);

        // Load s_x(it) + prefetch Up(it) into stage 1 while waiting for Gate(it) in stage 0
        gu_load_x_tile_16_b64(s_x, x_q8, tid, T, n_g32, g_tile << 1, tile_g64 << 1);
        gu_stage_q3_8g_async(s_lo[1][warp_id], s_hi[1][warp_id], s_sc[1][warp_id], s_mn[1][warp_id], wu_lo2, wu_hi1, wu_sc, wu_mn, base_row, N, n_g64, g_tile, tile_g64, lane);
        cp_async_commit();
        cp_async_wait_1();
        __syncthreads();

        // Gate(it) MMAs
        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = gu_f16_to_f32(s_sc[0][warp_id][g][gi]);
                float mn0 = gu_f16_to_f32(s_mn[0][warp_id][g][gi]);
                float sc1 = gu_f16_to_f32(s_sc[0][warp_id][g + 8][gi]);
                float mn1 = gu_f16_to_f32(s_mn[0][warp_id][g + 8][gi]);
                {
                    unsigned int a0, a1, a2, a3;
                    gu_q3_unpack_pair(s_lo[0][warp_id][g][gi * 4 + is_odd],     s_hi[0][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    gu_q3_unpack_pair(s_lo[0][warp_id][g + 8][gi * 4 + is_odd], s_hi[0][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[g][s0].qs[t];
                    unsigned int b1 = (unsigned int)s_x[g][s0].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    fg0 += fmaf(sc0 * gu_f16_to_f32(s_x[col0][s0].d_f16), (float)d0, mn0 * gu_f16_to_f32(s_x[col0][s0].s_f16));
                    fg1 += fmaf(sc0 * gu_f16_to_f32(s_x[col1][s0].d_f16), (float)d1, mn0 * gu_f16_to_f32(s_x[col1][s0].s_f16));
                    fg2 += fmaf(sc1 * gu_f16_to_f32(s_x[col0][s0].d_f16), (float)d2, mn1 * gu_f16_to_f32(s_x[col0][s0].s_f16));
                    fg3 += fmaf(sc1 * gu_f16_to_f32(s_x[col1][s0].d_f16), (float)d3, mn1 * gu_f16_to_f32(s_x[col1][s0].s_f16));
                }
                {
                    unsigned int a0, a1, a2, a3;
                    gu_q3_unpack_pair(s_lo[0][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[0][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    gu_q3_unpack_pair(s_lo[0][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[0][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[g][s0 + 1].qs[t];
                    unsigned int b1 = (unsigned int)s_x[g][s0 + 1].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    fg0 += fmaf(sc0 * gu_f16_to_f32(s_x[col0][s0 + 1].d_f16), (float)d0, mn0 * gu_f16_to_f32(s_x[col0][s0 + 1].s_f16));
                    fg1 += fmaf(sc0 * gu_f16_to_f32(s_x[col1][s0 + 1].d_f16), (float)d1, mn0 * gu_f16_to_f32(s_x[col1][s0 + 1].s_f16));
                    fg2 += fmaf(sc1 * gu_f16_to_f32(s_x[col0][s0 + 1].d_f16), (float)d2, mn1 * gu_f16_to_f32(s_x[col0][s0 + 1].s_f16));
                    fg3 += fmaf(sc1 * gu_f16_to_f32(s_x[col1][s0 + 1].d_f16), (float)d3, mn1 * gu_f16_to_f32(s_x[col1][s0 + 1].s_f16));
                }
            }
        }
        __syncthreads();

        // Prefetch Gate(it+1) into stage 0 while waiting for Up(it) in stage 1
        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g64 = min(8, n_g64 - ng_tile);
            gu_stage_q3_8g_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_lo2, wg_hi1, wg_sc, wg_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        // Up(it) MMAs (reuses s_x!)
        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = gu_f16_to_f32(s_sc[1][warp_id][g][gi]);
                float mn0 = gu_f16_to_f32(s_mn[1][warp_id][g][gi]);
                float sc1 = gu_f16_to_f32(s_sc[1][warp_id][g + 8][gi]);
                float mn1 = gu_f16_to_f32(s_mn[1][warp_id][g + 8][gi]);
                {
                    unsigned int a0, a1, a2, a3;
                    gu_q3_unpack_pair(s_lo[1][warp_id][g][gi * 4 + is_odd],     s_hi[1][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    gu_q3_unpack_pair(s_lo[1][warp_id][g + 8][gi * 4 + is_odd], s_hi[1][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[g][s0].qs[t];
                    unsigned int b1 = (unsigned int)s_x[g][s0].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    fu0 += fmaf(sc0 * gu_f16_to_f32(s_x[col0][s0].d_f16), (float)d0, mn0 * gu_f16_to_f32(s_x[col0][s0].s_f16));
                    fu1 += fmaf(sc0 * gu_f16_to_f32(s_x[col1][s0].d_f16), (float)d1, mn0 * gu_f16_to_f32(s_x[col1][s0].s_f16));
                    fu2 += fmaf(sc1 * gu_f16_to_f32(s_x[col0][s0].d_f16), (float)d2, mn1 * gu_f16_to_f32(s_x[col0][s0].s_f16));
                    fu3 += fmaf(sc1 * gu_f16_to_f32(s_x[col1][s0].d_f16), (float)d3, mn1 * gu_f16_to_f32(s_x[col1][s0].s_f16));
                }
                {
                    unsigned int a0, a1, a2, a3;
                    gu_q3_unpack_pair(s_lo[1][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[1][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    gu_q3_unpack_pair(s_lo[1][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[1][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[g][s0 + 1].qs[t];
                    unsigned int b1 = (unsigned int)s_x[g][s0 + 1].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    fu0 += fmaf(sc0 * gu_f16_to_f32(s_x[col0][s0 + 1].d_f16), (float)d0, mn0 * gu_f16_to_f32(s_x[col0][s0 + 1].s_f16));
                    fu1 += fmaf(sc0 * gu_f16_to_f32(s_x[col1][s0 + 1].d_f16), (float)d1, mn0 * gu_f16_to_f32(s_x[col1][s0 + 1].s_f16));
                    fu2 += fmaf(sc1 * gu_f16_to_f32(s_x[col0][s0 + 1].d_f16), (float)d2, mn1 * gu_f16_to_f32(s_x[col0][s0 + 1].s_f16));
                    fu3 += fmaf(sc1 * gu_f16_to_f32(s_x[col1][s0 + 1].d_f16), (float)d3, mn1 * gu_f16_to_f32(s_x[col1][s0 + 1].s_f16));
                }
            }
        }
        __syncthreads();
    }

    // Reuse s_lo[0] (4,096 B) as float sm_act[8][32] (1,024 B)
    float* sm_act = (float*)(&s_lo[0][0][0][0]);
    sm_act[col0 * 32 + local_base + g]     = gu_silu(fg0) * fu0;
    sm_act[col1 * 32 + local_base + g]     = gu_silu(fg1) * fu1;
    sm_act[col0 * 32 + local_base + g + 8] = gu_silu(fg2) * fu2;
    sm_act[col1 * 32 + local_base + g + 8] = gu_silu(fg3) * fu3;
    __syncthreads();

    int grp_out = blockIdx.x;
    if (grp_out < n_out_grps) {
        for (int ti = warp_id; ti < T; ti += 2) {
            gu_warp_quantize_q8_1(sm_act[ti * 32 + lane], lane, out_q8 + (long long)ti * n_out_grps + grp_out);
        }
    }
}

// ============================================================================
// 2. Q4_1 Turbo Fused Gate+Up+SwiGLU+BlockQ8_1 (T=1..8)
//    Grid: (N/32,) = (336,) [12 x 28 SMs = 0% tail!], Block: (64,) [2 warps]
//    SMEM: 12.5 KB -> 3 CTAs/SM (6 warps/SM = 1.5x occupancy vs v6_tc!), FULL 128B lines!
// ============================================================================
extern "C" __global__ void q4_1_fused_gate_up_swiglu_q8_1_turbo_t8_kernel(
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

    int cta_row = blockIdx.x * 32;
    int local_base = warp_id * 16;
    int base_row = cta_row + local_base;
    int n_g32 = K >> 5;
    int n_tiles = (n_g32 + 7) >> 3;
    int n_out_grps = N >> 5;

    // 12.5 KB SMEM -> 3 CTAs/SM (6 warps/SM = 1.5x occupancy vs v6_tc!)
    __shared__ BlockQ8_1 s_x[8][8];                            // 2,304 B
    __shared__ __align__(16) unsigned int s_w[2][2][16][32];   // 8,192 B (0=Gate, 1=Up)
    __shared__ __align__(16) unsigned short s_sc[2][2][16][8]; // 1,024 B
    __shared__ __align__(16) unsigned short s_mn[2][2][16][8]; // 1,024 B

    float fg0 = 0.0f, fg1 = 0.0f, fg2 = 0.0f, fg3 = 0.0f;
    float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        gu_stage_q4_8g_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_q4, wg_sc, wg_mn, base_row, N, n_g32, 0, tg0, lane);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int g_tile = it << 3;
        int tile_g = min(8, n_g32 - g_tile);

        gu_load_x_tile_8_b64(s_x, x_q8, tid, T, n_g32, g_tile, tile_g);
        gu_stage_q4_8g_async(s_w[1][warp_id], s_sc[1][warp_id], s_mn[1][warp_id], wu_q4, wu_sc, wu_mn, base_row, N, n_g32, g_tile, tile_g, lane);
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
                unsigned int b0 = (unsigned int)s_x[g][gi].qs[t];
                unsigned int b1 = (unsigned int)s_x[g][gi].qs[4 + t];
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                float sc0 = gu_f16_to_f32(s_sc[0][warp_id][g][gi]);
                float mn0 = gu_f16_to_f32(s_mn[0][warp_id][g][gi]);
                float sc1 = gu_f16_to_f32(s_sc[0][warp_id][g + 8][gi]);
                float mn1 = gu_f16_to_f32(s_mn[0][warp_id][g + 8][gi]);
                fg0 += fmaf(sc0 * gu_f16_to_f32(s_x[col0][gi].d_f16), (float)d0, mn0 * gu_f16_to_f32(s_x[col0][gi].s_f16));
                fg1 += fmaf(sc0 * gu_f16_to_f32(s_x[col1][gi].d_f16), (float)d1, mn0 * gu_f16_to_f32(s_x[col1][gi].s_f16));
                fg2 += fmaf(sc1 * gu_f16_to_f32(s_x[col0][gi].d_f16), (float)d2, mn1 * gu_f16_to_f32(s_x[col0][gi].s_f16));
                fg3 += fmaf(sc1 * gu_f16_to_f32(s_x[col1][gi].d_f16), (float)d3, mn1 * gu_f16_to_f32(s_x[col1][gi].s_f16));
            }
        }
        __syncthreads();

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g = min(8, n_g32 - ng_tile);
            gu_stage_q4_8g_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_q4, wg_sc, wg_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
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
                unsigned int b0 = (unsigned int)s_x[g][gi].qs[t];
                unsigned int b1 = (unsigned int)s_x[g][gi].qs[4 + t];
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                float sc0 = gu_f16_to_f32(s_sc[1][warp_id][g][gi]);
                float mn0 = gu_f16_to_f32(s_mn[1][warp_id][g][gi]);
                float sc1 = gu_f16_to_f32(s_sc[1][warp_id][g + 8][gi]);
                float mn1 = gu_f16_to_f32(s_mn[1][warp_id][g + 8][gi]);
                fu0 += fmaf(sc0 * gu_f16_to_f32(s_x[col0][gi].d_f16), (float)d0, mn0 * gu_f16_to_f32(s_x[col0][gi].s_f16));
                fu1 += fmaf(sc0 * gu_f16_to_f32(s_x[col1][gi].d_f16), (float)d1, mn0 * gu_f16_to_f32(s_x[col1][gi].s_f16));
                fu2 += fmaf(sc1 * gu_f16_to_f32(s_x[col0][gi].d_f16), (float)d2, mn1 * gu_f16_to_f32(s_x[col0][gi].s_f16));
                fu3 += fmaf(sc1 * gu_f16_to_f32(s_x[col1][gi].d_f16), (float)d3, mn1 * gu_f16_to_f32(s_x[col1][gi].s_f16));
            }
        }
        __syncthreads();
    }

    // Reuse s_w[0] (4,096 B) as float sm_act[8][32] (1,024 B)
    float* sm_act = (float*)(&s_w[0][0][0][0]);
    sm_act[col0 * 32 + local_base + g]     = gu_silu(fg0) * fu0;
    sm_act[col1 * 32 + local_base + g]     = gu_silu(fg1) * fu1;
    sm_act[col0 * 32 + local_base + g + 8] = gu_silu(fg2) * fu2;
    sm_act[col1 * 32 + local_base + g + 8] = gu_silu(fg3) * fu3;
    __syncthreads();

    int grp_out = blockIdx.x;
    if (grp_out < n_out_grps) {
        for (int ti = warp_id; ti < T; ti += 2) {
            gu_warp_quantize_q8_1(sm_act[ti * 32 + lane], lane, out_q8 + (long long)ti * n_out_grps + grp_out);
        }
    }
}
"""

_MOD: Optional[CudaModule] = None


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ptx_cache")
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = compile_and_load(
            name="nanbeige_m8_turbo_gateup_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def q3_1_g64_fused_gate_up_swiglu_q8_1_turbo_t8(
    wg_lo2: torch.Tensor, wg_hi1: torch.Tensor, wg_sc: torch.Tensor, wg_mn: torch.Tensor,
    wu_lo2: torch.Tensor, wu_hi1: torch.Tensor, wu_sc: torch.Tensor, wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_q8: torch.Tensor,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """High-occupancy 32-row/CTA (19.0 KB SMEM, 2 CTAs/SM, FULL 128B lines) Q3_1 G64 Gate+Up+SwiGLU+Q8_1."""
    T = int(x_q8.shape[0])
    _get_mod().get_kernel("q3_1_g64_fused_gate_up_swiglu_q8_1_turbo_t8_kernel").launch(
        ((N + 31) // 32, 1, 1),
        (64, 1, 1),
        (wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T)),
    )
    return out_q8


def q4_1_fused_gate_up_swiglu_q8_1_turbo_t8(
    wg_q4: torch.Tensor, wg_sc: torch.Tensor, wg_mn: torch.Tensor,
    wu_q4: torch.Tensor, wu_sc: torch.Tensor, wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_q8: torch.Tensor,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """High-occupancy 32-row/CTA (12.5 KB SMEM, 3 CTAs/SM, FULL 128B lines) Q4_1 Gate+Up+SwiGLU+Q8_1."""
    T = int(x_q8.shape[0])
    _get_mod().get_kernel("q4_1_fused_gate_up_swiglu_q8_1_turbo_t8_kernel").launch(
        ((N + 31) // 32, 1, 1),
        (64, 1, 1),
        (wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T)),
    )
    return out_q8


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


def _run_self_test() -> None:
    import torch.nn.functional as F
    from nanbeige_kernels import quantize_q4_1_gpu
    from nanbeige_m8_kernels import (
        q3_1_g64_fused_gate_up_swiglu_q8_1_t8,
        q4_1_fused_gate_up_swiglu_q8_1_t8,
    )
    from nanbeige_wave4_kernels import quantize_q3_1_g64_gpu, rmsnorm_q8_1_vec4

    torch.manual_seed(42)
    device = torch.device("cuda")
    T, N, K = 8, 10752, 3072

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.float().reshape(-1)
        b = b.float().reshape(-1)
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    def _bench_graph(fn, warmup=10, iters=150) -> float:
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

    x = torch.randn((T, K), device=device, dtype=torch.bfloat16)
    x_q8 = torch.empty((T, (K // 32) * 36), device=device, dtype=torch.uint8)
    rmsnorm_q8_1_vec4(x, torch.ones((K,), device=device, dtype=torch.bfloat16), x_q8)

    wg_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.02
    wu_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.02

    # 1. Q3_1 G64 Gate+Up (32L in Wave 10/13!)
    wg_lo2, wg_hi1, wg_sc3, wg_mn3 = quantize_q3_1_g64_gpu(wg_f)
    wu_lo2, wu_hi1, wu_sc3, wu_mn3 = quantize_q3_1_g64_gpu(wu_f)
    o_ref = torch.empty((T, (N // 32) * 36), device=device, dtype=torch.uint8)
    o_new = torch.empty((T, (N // 32) * 36), device=device, dtype=torch.uint8)
    q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo2, wg_hi1, wg_sc3, wg_mn3, wu_lo2, wu_hi1, wu_sc3, wu_mn3, x_q8, o_ref, N=N, K=K)
    q3_1_g64_fused_gate_up_swiglu_q8_1_turbo_t8(wg_lo2, wg_hi1, wg_sc3, wg_mn3, wu_lo2, wu_hi1, wu_sc3, wu_mn3, x_q8, o_new, N=N, K=K)
    c3 = cos(_dequant_q8_1_interleaved(o_new), _dequant_q8_1_interleaved(o_ref))
    assert c3 >= 0.99995, f"Q3_1 Gate+Up turbo cos={c3}"
    us3_ref = _bench_graph(lambda: q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo2, wg_hi1, wg_sc3, wg_mn3, wu_lo2, wu_hi1, wu_sc3, wu_mn3, x_q8, o_ref, N=N, K=K))
    us3_new = _bench_graph(lambda: q3_1_g64_fused_gate_up_swiglu_q8_1_turbo_t8(wg_lo2, wg_hi1, wg_sc3, wg_mn3, wu_lo2, wu_hi1, wu_sc3, wu_mn3, x_q8, o_new, N=N, K=K))
    print(f"[PASS] Q3_1 Gate+Up (10752x3072): cos={c3:.7f} | v6={us3_ref:.2f} us -> turbo={us3_new:.2f} us (32L delta={(us3_ref - us3_new) * 32 / 1000:+.2f} ms)")

    # 2. Q4_1 Gate+Up (12L in Wave 10/13!)
    wg_q4, wg_sc4, wg_mn4 = quantize_q4_1_gpu(wg_f)
    wu_q4, wu_sc4, wu_mn4 = quantize_q4_1_gpu(wu_f)
    q4_1_fused_gate_up_swiglu_q8_1_t8(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x_q8, o_ref, N=N, K=K)
    q4_1_fused_gate_up_swiglu_q8_1_turbo_t8(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x_q8, o_new, N=N, K=K)
    c4 = cos(_dequant_q8_1_interleaved(o_new), _dequant_q8_1_interleaved(o_ref))
    assert c4 >= 0.99995, f"Q4_1 Gate+Up turbo cos={c4}"
    us4_ref = _bench_graph(lambda: q4_1_fused_gate_up_swiglu_q8_1_t8(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x_q8, o_ref, N=N, K=K))
    us4_new = _bench_graph(lambda: q4_1_fused_gate_up_swiglu_q8_1_turbo_t8(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x_q8, o_new, N=N, K=K))
    print(f"[PASS] Q4_1 Gate+Up (10752x3072): cos={c4:.7f} | v6={us4_ref:.2f} us -> turbo={us4_new:.2f} us (12L delta={(us4_ref - us4_new) * 12 / 1000:+.2f} ms)")

    tot = ((us3_ref - us3_new) * 32 + (us4_ref - us4_new) * 12) / 1000.0
    print(f"[SUMMARY] Total 44L Gate+Up Turbo delta: {tot:+.2f} ms/cycle (cos >= 0.99995!)")


__all__ = [
    "q3_1_g64_fused_gate_up_swiglu_q8_1_turbo_t8",
    "q4_1_fused_gate_up_swiglu_q8_1_turbo_t8",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
