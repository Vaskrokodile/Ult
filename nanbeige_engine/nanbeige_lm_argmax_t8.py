"""Track 4 Wave 6C Fused Online Warp-Argmax T=8 Q3_1/Q4_1 Tensor Core LM Head (sm_86, NVRTC 12.4).

Eliminates the 2.66 MB BF16 logit HBM write + 2.66 MB torch.argmax read + launch overhead:
  - Stage 1: v6_tc Ampere 2-stage cp.async.cg.shared.global + mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
             with inline 3-shuffle warp-argmax + 4-warp CTA-argmax -> writes only [grid_x, 8] (166 KB!).
  - Stage 2: 8-block parallel argmax reduction over grid_x (~2,596 entries) -> out_argmax_8 [8] (< 5 us!).

100% header-free NVRTC 12.4 + nvcuda.dll, 100% CUDAGraph-safe, PTX cache on E:.
"""

from __future__ import annotations

import argparse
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
from nanbeige_kernels import PTX_CACHE_DIR_NANBEIGE

_LM_ARGMAX_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ float lm_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ void lm_mma_m16n8k32_s8(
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

__device__ __forceinline__ unsigned int lm_smem_u32addr(const void* smem_ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(smem_ptr));
    return addr;
}

__device__ __forceinline__ void lm_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = lm_smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void lm_cp_async_ca_8(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = lm_smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void lm_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void lm_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void lm_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ int lm_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int l4 = (lo8 & 0x03u)
                    | ((lo8 & 0x0Cu) << 6)
                    | ((lo8 & 0x30u) << 12)
                    | ((lo8 & 0xC0u) << 18);
    unsigned int h4 = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(l4 | h4);
}

__device__ __forceinline__ void lm_q3_unpack_pair(
    unsigned int lo_w, unsigned int hi32, int is_odd, int blk8,
    unsigned int &a_lo, unsigned int &a_hi
) {
    int lo_sh0 = blk8 * 8;
    int hi_sh0 = is_odd * 16 + blk8 * 4;
    a_lo = (unsigned int)lm_q3_unpack4((lo_w >> lo_sh0) & 0xFFu,        (hi32 >> hi_sh0) & 0xFu);
    a_hi = (unsigned int)lm_q3_unpack4((lo_w >> (lo_sh0 + 16)) & 0xFFu, (hi32 >> (hi_sh0 + 8)) & 0xFu);
}

__device__ __forceinline__ void lm_load_x_tile_8(
    BlockQ8_1 s_x[8][8],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    if (tid < 64) {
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
}

__device__ __forceinline__ void lm_load_x_tile_16(
    BlockQ8_1 s_x[8][16],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    int ti = tid >> 4;
    int gi = tid & 15;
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

__device__ __forceinline__ void lm_stage_q4_async(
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
            lm_cp_async_cg_16(&s_w[r_loc][c8 * 4], w_q4 + (long long)row * (long long)n_g32 * 16 + (long long)gk * 16);
        }
    }
    if (tile_g == 8 && lane < 16) {
        int row = min(base_row + lane, N - 1);
        lm_cp_async_cg_16(&s_sc[lane][0], w_sc + (long long)row * n_g32 + g_tile);
        lm_cp_async_cg_16(&s_mn[lane][0], w_mn + (long long)row * n_g32 + g_tile);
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

__device__ __forceinline__ void lm_stage_q3_async(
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
    int c8 = lane & 7;
    int r4 = lane >> 3;
    #pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        int r_loc = rb + r4;
        int row = min(base_row + r_loc, N - 1);
        if (c8 < tile_g64) {
            int gk = g_tile + c8;
            lm_cp_async_cg_16(&s_lo[r_loc][c8 * 4], w_lo2 + (long long)row * (long long)n_g64 * 16 + (long long)gk * 16);
            lm_cp_async_ca_8(&s_hi[r_loc][c8 * 2],  w_hi1 + (long long)row * (long long)n_g64 * 8  + (long long)gk * 8);
        }
    }
    if (tile_g64 == 8 && lane < 16) {
        int row = min(base_row + lane, N - 1);
        lm_cp_async_cg_16(&s_sc[lane][0], w_sc + (long long)row * n_g64 + g_tile);
        lm_cp_async_cg_16(&s_mn[lane][0], w_mn + (long long)row * n_g64 + g_tile);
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

// Inline 3-shuffle warp-argmax + 4-warp CTA-argmax over 64 rows x 8 tokens -> [grid_x, 8]
__device__ __forceinline__ void lm_cta_argmax_epilogue(
    float f0, float f1, float f2, float f3,
    int row0, int row1, int col0, int col1,
    int N, int T, int tid, int warp_id, int g,
    float sm_mv[4][8], int sm_mi[4][8],
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids
) {
    float v0 = (row0 < N) ? f0 : -1e38f;
    int   i0 = (row0 < N) ? row0 : N;
    if (row1 < N && (f2 > v0 || (f2 == v0 && row1 < i0))) { v0 = f2; i0 = row1; }

    float v1 = (row0 < N) ? f1 : -1e38f;
    int   i1 = (row0 < N) ? row0 : N;
    if (row1 < N && (f3 > v1 || (f3 == v1 && row1 < i1))) { v1 = f3; i1 = row1; }

    // Reduce across g = 0..7 (same t = lane & 3 holds same col0, col1!)
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        float ov0 = __shfl_down_sync(0xffffffffu, v0, off);
        int   oi0 = __shfl_down_sync(0xffffffffu, i0, off);
        if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }

        float ov1 = __shfl_down_sync(0xffffffffu, v1, off);
        int   oi1 = __shfl_down_sync(0xffffffffu, i1, off);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
    }

    if (g == 0) {
        sm_mv[warp_id][col0] = v0;
        sm_mi[warp_id][col0] = i0;
        sm_mv[warp_id][col1] = v1;
        sm_mi[warp_id][col1] = i1;
    }
    __syncthreads();

    if (tid < T) {
        float bv = sm_mv[0][tid];
        int   bi = sm_mi[0][tid];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            float wv = sm_mv[w][tid];
            int   wi = sm_mi[w][tid];
            if (wv > bv || (wv == bv && wi < bi)) { bv = wv; bi = wi; }
        }
        blk_vals[(long long)blockIdx.x * 8 + tid] = bv;
        blk_ids[(long long)blockIdx.x * 8 + tid] = bi;
    }
}

// ============================================================================
// Stage 1A: Q3_1 Group-64 Tensor Core + cp.async + Online CTA-Argmax
// ============================================================================
extern "C" __global__ void q3_1_g64_lm_argmax_stage1_kernel(
    const unsigned char* __restrict__ w_lo2,
    const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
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
    int n_tiles = (n_g64 + 7) >> 3;

    __shared__ BlockQ8_1 s_x[2][8][16];
    __shared__ __align__(16) unsigned int s_lo[2][4][16][32];
    __shared__ __align__(16) unsigned int s_hi[2][4][16][16];
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];
    __shared__ float sm_mv[4][8];
    __shared__ int sm_mi[4][8];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g64);
        lm_load_x_tile_16(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        lm_stage_q3_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, 0, tg0, lane);
        lm_cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 3;
        int tile_g64 = min(8, n_g64 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g64 = min(8, n_g64 - ng_tile);
            lm_load_x_tile_16(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            lm_stage_q3_async(s_lo[nxt][warp_id], s_hi[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
            lm_cp_async_commit();
            lm_cp_async_wait_1();
        } else {
            lm_cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = lm_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = lm_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = lm_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = lm_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                {
                    unsigned int a0, a1, a2, a3;
                    lm_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + is_odd],     s_hi[cur][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    lm_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    int d0, d1, d2, d3;
                    lm_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cur][g][s0].qs[t], (unsigned int)s_x[cur][g][s0].qs[4 + t], 0, 0, 0, 0);
                    float dx0 = lm_f16_to_f32(s_x[cur][col0][s0].d_f16), sx0 = lm_f16_to_f32(s_x[cur][col0][s0].s_f16);
                    float dx1 = lm_f16_to_f32(s_x[cur][col1][s0].d_f16), sx1 = lm_f16_to_f32(s_x[cur][col1][s0].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                {
                    unsigned int a0, a1, a2, a3;
                    lm_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    lm_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    int d0, d1, d2, d3;
                    lm_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cur][g][s0 + 1].qs[t], (unsigned int)s_x[cur][g][s0 + 1].qs[4 + t], 0, 0, 0, 0);
                    float dx0 = lm_f16_to_f32(s_x[cur][col0][s0 + 1].d_f16), sx0 = lm_f16_to_f32(s_x[cur][col0][s0 + 1].s_f16);
                    float dx1 = lm_f16_to_f32(s_x[cur][col1][s0 + 1].d_f16), sx1 = lm_f16_to_f32(s_x[cur][col1][s0 + 1].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();
    }

    lm_cta_argmax_epilogue(f0, f1, f2, f3, row0, row1, col0, col1, N, T, tid, warp_id, g, sm_mv, sm_mi, blk_vals, blk_ids);
}

// ============================================================================
// Stage 1B: Q4_1 Tensor Core + cp.async + Online CTA-Argmax
// ============================================================================
extern "C" __global__ void q4_1_lm_argmax_stage1_kernel(
    const unsigned char* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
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

    __shared__ BlockQ8_1 s_x[2][8][8];
    __shared__ __align__(16) unsigned int s_w[2][4][16][32];
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];
    __shared__ float sm_mv[4][8];
    __shared__ int sm_mi[4][8];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        lm_load_x_tile_8(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        lm_stage_q4_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, 0, tg0, lane);
        lm_cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 3;
        int tile_g = min(8, n_g32 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g = min(8, n_g32 - ng_tile);
            lm_load_x_tile_8(s_x[nxt], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            lm_stage_q4_async(s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
            lm_cp_async_commit();
            lm_cp_async_wait_1();
        } else {
            lm_cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g) {
                int off = gi * 4 + w_idx;
                unsigned int a0 = (s_w[cur][warp_id][g][off]         >> sh) & 0x0F0F0F0Fu;
                unsigned int a1 = (s_w[cur][warp_id][g + 8][off]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a2 = (s_w[cur][warp_id][g][off + 2]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a3 = (s_w[cur][warp_id][g + 8][off + 2] >> sh) & 0x0F0F0F0Fu;
                int d0, d1, d2, d3;
                lm_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cur][g][gi].qs[t], (unsigned int)s_x[cur][g][gi].qs[4 + t], 0, 0, 0, 0);
                float sc0 = lm_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = lm_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = lm_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = lm_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                float dx0 = lm_f16_to_f32(s_x[cur][col0][gi].d_f16);
                float sx0 = lm_f16_to_f32(s_x[cur][col0][gi].s_f16);
                float dx1 = lm_f16_to_f32(s_x[cur][col1][gi].d_f16);
                float sx1 = lm_f16_to_f32(s_x[cur][col1][gi].s_f16);
                f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();
    }

    lm_cta_argmax_epilogue(f0, f1, f2, f3, row0, row1, col0, col1, N, T, tid, warp_id, g, sm_mv, sm_mi, blk_vals, blk_ids);
}

// ============================================================================
// Stage 2: 8-Block Parallel Argmax Reduction over grid_x (~2,596 entries -> < 5 us!)
// ============================================================================
extern "C" __global__ void lm_argmax_stage2_kernel(
    const float* __restrict__ blk_vals,   // [n_blocks, 8] FP32
    const int* __restrict__ blk_ids,      // [n_blocks, 8] INT32
    void* __restrict__ out_argmax,        // [T] INT32 or INT64
    int n_blocks,
    int out_is_i64
) {
    int col = blockIdx.x;  // 0..T-1
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int warp = tid >> 5;

    float bv = -1e38f;
    int   bi = 0;
    for (int idx = tid; idx < n_blocks; idx += 256) {
        float v = __ldg(blk_vals + (long long)idx * 8 + col);
        int   i = __ldg(blk_ids  + (long long)idx * 8 + col);
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int   oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }

    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();

    if (tid == 0) {
        float gv = sm_v[0];
        int   gi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) { gv = sm_v[w]; gi = sm_i[w]; }
        }
        if (out_is_i64) ((long long*)out_argmax)[col] = (long long)gi;
        else ((int*)out_argmax)[col] = gi;
    }
}
"""

_LM_MOD: Optional[CudaModule] = None
_LM_SCRATCH_CACHE: dict = {}


def _get_lm_module() -> CudaModule:
    global _LM_MOD
    if _LM_MOD is None:
        os.makedirs(PTX_CACHE_DIR_NANBEIGE, exist_ok=True)
        _LM_MOD = compile_and_load(
            _LM_ARGMAX_CUDA_SRC,
            name="nanbeige_lm_argmax_t8_v1",
            cache_dir=PTX_CACHE_DIR_NANBEIGE,
        )
    return _LM_MOD


def _get_lm_scratch(device: torch.device, n_blocks: int) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, n_blocks)
    entry = _LM_SCRATCH_CACHE.get(key)
    if entry is None:
        blk_vals = torch.empty((n_blocks, 8), device=device, dtype=torch.float32)
        blk_ids = torch.empty((n_blocks, 8), device=device, dtype=torch.int32)
        entry = (blk_vals, blk_ids)
        _LM_SCRATCH_CACHE[key] = entry
    return entry


def q3_1_g64_lm_head_argmax_t8(
    lo2: torch.Tensor,
    hi1: torch.Tensor,
    sc: torch.Tensor,
    mn: torch.Tensor,
    x_q8_m8: torch.Tensor,
    out_argmax_8: torch.Tensor,
    N: int = 166144,
    K: int = 3072,
) -> torch.Tensor:
    """Fused Q3_1 Group-64 Tensor Core LM Head + Online Argmax (zero 5.3 MB logit HBM traffic, CUDAGraph-safe)."""
    T = 1 if x_q8_m8.ndim == 1 else int(x_q8_m8.shape[0])
    n_blocks = (N + 63) // 64
    blk_vals, blk_ids = _get_lm_scratch(x_q8_m8.device, n_blocks)
    out_is_i64 = 1 if out_argmax_8.dtype == torch.int64 else 0
    mod = _get_lm_module()
    mod.get_kernel("q3_1_g64_lm_argmax_stage1_kernel").launch(
        (n_blocks,), (128,), (lo2, hi1, sc, mn, x_q8_m8, blk_vals, blk_ids, int(N), int(K), int(T))
    )
    mod.get_kernel("lm_argmax_stage2_kernel").launch(
        (T,), (256,), (blk_vals, blk_ids, out_argmax_8, int(n_blocks), int(out_is_i64))
    )
    return out_argmax_8


def q4_1_lm_head_argmax_t8(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8_m8: torch.Tensor,
    out_argmax_8: torch.Tensor,
    N: int = 166144,
    K: int = 3072,
) -> torch.Tensor:
    """Fused Q4_1 Tensor Core LM Head + Online Argmax (zero 5.3 MB logit HBM traffic, CUDAGraph-safe)."""
    T = 1 if x_q8_m8.ndim == 1 else int(x_q8_m8.shape[0])
    n_blocks = (N + 63) // 64
    blk_vals, blk_ids = _get_lm_scratch(x_q8_m8.device, n_blocks)
    out_is_i64 = 1 if out_argmax_8.dtype == torch.int64 else 0
    mod = _get_lm_module()
    mod.get_kernel("q4_1_lm_argmax_stage1_kernel").launch(
        (n_blocks,), (128,), (w_q4, w_sc, w_mn, x_q8_m8, blk_vals, blk_ids, int(N), int(K), int(T))
    )
    mod.get_kernel("lm_argmax_stage2_kernel").launch(
        (T,), (256,), (blk_vals, blk_ids, out_argmax_8, int(n_blocks), int(out_is_i64))
    )
    return out_argmax_8


def _run_self_test() -> None:
    from nanbeige_kernels import quantize_x_q8_1
    from nanbeige_m8_kernels import q3_1_g64_dp4a_gemv_t8, q4_1_dp4a_gemv_t8
    from nanbeige_wave4_kernels import repack_q4_1_to_q3_1_g64_chunked

    device = torch.device("cuda:0")
    torch.manual_seed(2026)
    V, H = 166144, 3072

    lm_q4 = torch.randint(0, 256, (V, H // 2), device=device, dtype=torch.uint8)
    lm_sc4 = (torch.rand((V, H // 32), device=device, dtype=torch.float16) * 0.02 + 0.005)
    lm_mn4 = (torch.rand((V, H // 32), device=device, dtype=torch.float16) * 0.1 - 0.15)
    lm_lo, lm_hi, lm_sc3, lm_mn3 = repack_q4_1_to_q3_1_g64_chunked(lm_q4, lm_sc4, lm_mn4, chunk_rows=16384)

    x8 = torch.randn((8, H), device=device, dtype=torch.bfloat16)
    x8_q8 = quantize_x_q8_1(x8)

    logits = torch.empty((8, V), device=device, dtype=torch.bfloat16)
    out_am3 = torch.empty((8,), device=device, dtype=torch.int32)
    out_am4 = torch.empty((8,), device=device, dtype=torch.int32)

    q3_1_g64_dp4a_gemv_t8(lm_lo, lm_hi, lm_sc3, lm_mn3, x8_q8, logits, N=V, K=H)
    ref_am3 = logits.argmax(dim=-1).to(torch.int32)
    q3_1_g64_lm_head_argmax_t8(lm_lo, lm_hi, lm_sc3, lm_mn3, x8_q8, out_am3, N=V, K=H)
    assert torch.equal(out_am3, ref_am3), f"Q3_1 argmax mismatch: {out_am3.tolist()} vs {ref_am3.tolist()}"

    q4_1_dp4a_gemv_t8(lm_q4, lm_sc4, lm_mn4, x8_q8, logits, N=V, K=H)
    ref_am4 = logits.argmax(dim=-1).to(torch.int32)
    q4_1_lm_head_argmax_t8(lm_q4, lm_sc4, lm_mn4, x8_q8, out_am4, N=V, K=H)
    assert torch.equal(out_am4, ref_am4), f"Q4_1 argmax mismatch: {out_am4.tolist()} vs {ref_am4.tolist()}"

    def bench(fn, warmup=5, iters=30):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1000.0 / iters

    out_am_i64 = torch.empty((8,), device=device, dtype=torch.int64)
    us_q3_unfused = bench(lambda: (q3_1_g64_dp4a_gemv_t8(lm_lo, lm_hi, lm_sc3, lm_mn3, x8_q8, logits, N=V, K=H), torch.argmax(logits, dim=-1, out=out_am_i64)))
    us_q3_fused = bench(lambda: q3_1_g64_lm_head_argmax_t8(lm_lo, lm_hi, lm_sc3, lm_mn3, x8_q8, out_am3, N=V, K=H))
    us_q4_unfused = bench(lambda: (q4_1_dp4a_gemv_t8(lm_q4, lm_sc4, lm_mn4, x8_q8, logits, N=V, K=H), torch.argmax(logits, dim=-1, out=out_am_i64)))
    us_q4_fused = bench(lambda: q4_1_lm_head_argmax_t8(lm_q4, lm_sc4, lm_mn4, x8_q8, out_am4, N=V, K=H))
    print(f"[PASS] Q3_1 LM+Argmax T=8: BIT-EXACT | unfused={us_q3_unfused:.1f} us -> fused={us_q3_fused:.1f} us (saves {us_q3_unfused-us_q3_fused:.1f} us)")
    print(f"[PASS] Q4_1 LM+Argmax T=8: BIT-EXACT | unfused={us_q4_unfused:.1f} us -> fused={us_q4_fused:.1f} us (saves {us_q4_unfused-us_q4_fused:.1f} us)")


__all__ = [
    "q3_1_g64_lm_head_argmax_t8",
    "q4_1_lm_head_argmax_t8",
]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
