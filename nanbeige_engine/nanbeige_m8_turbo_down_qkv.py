"""Nanbeige4.3-3B M=8 High-Occupancy Turbo Down/O/QKV + 1-Pass RMSNorm-Q8_1 Megakernels
(NVRTC 12.4, sm_86, 100% CUDAGraph-safe, ZERO `__threadfence()` stalls!).

Fixes two occupancy bottlenecks in `nanbeige_m8_kernels.py` (`v6_tc`) for N=3072 (`O_proj` & `W_down`):
  1. `v6_tc` used 64 rows/CTA (`37.9 KB` Q3_1 / `25.1 KB` Q4_1 SMEM) -> ONLY 1 CTA/SM (4 warps/SM)
     AND `Grid=(48,)` on 28 SMs (28.6% wave-2 tail idle!).
  2. `nanbeige_m8_turbo_down_qkv.py` uses **32 rows/CTA (`Block=(64,)`, `Grid=(96,)` for N=3072)**:
     - Q3_1 G64: **11.5 KB SMEM -> 4 CTAs/SM (8 warps/SM = 2.0x occupancy!)**
     - Q4_1:     **14.5 KB SMEM -> 3 CTAs/SM (6 warps/SM = 1.5x occupancy!)**
     - Eliminates the 48-CTA wave tail on 28 SMs (`96` CTAs = `3.43` CTAs/SM)!
  3. **Zero-Fence Partial-SS Fusion**: `O_proj` & `W_down` accumulate `sum(res_new^2)` in registers
     and issue 1 `atomicAdd` per warp into `d_ss[8]` (ZERO `__threadfence()`!), allowing
     `rmsnorm_q8_1_from_ss_t8` to skip Pass 1 of RMSNorm and self-reset `d_ss[8] = 0`!

Exports:
  - `q3_1_g64_down_turbo_add_res_t8`
  - `q4_1_down_o_turbo_add_res_t8`
  - `q4_1_fused_qkv_turbo_t8`
  - `q3_1_g64_fused_qkv_turbo_t8`
  - `rmsnorm_q8_1_from_ss_t8`
  - `q3_1_g64_down_res_rmsnorm_q8_t8`
  - `q4_1_o_proj_res_rmsnorm_q8_t8`
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from typing import Dict, Optional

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

__device__ __forceinline__ float tb_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short tb_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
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

__device__ __forceinline__ int tb_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int p_lo = (lo8 & 0x03u)
                      | ((lo8 & 0x0Cu) << 6)
                      | ((lo8 & 0x30u) << 12)
                      | ((lo8 & 0xC0u) << 18);
    unsigned int p_hi = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(p_lo | p_hi);
}

__device__ __forceinline__ void tb_q3_unpack_pair(
    unsigned int lo_w, unsigned int hi32, int is_odd, int blk8,
    unsigned int &a_lo, unsigned int &a_hi
) {
    int lo_sh0 = blk8 * 8;
    int hi_sh0 = is_odd * 16 + blk8 * 4;
    a_lo = (unsigned int)tb_q3_unpack4((lo_w >> lo_sh0) & 0xFFu,        (hi32 >> hi_sh0) & 0xFu);
    a_hi = (unsigned int)tb_q3_unpack4((lo_w >> (lo_sh0 + 16)) & 0xFFu, (hi32 >> (hi_sh0 + 8)) & 0xFu);
}

// Load 8 tokens x 8 Group-32 BlockQ8_1 blocks (64 threads -> 1 block/thread!)
__device__ __forceinline__ void tb_load_x_tile_8_b64(
    BlockQ8_1 s_x[8][8],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    int ti = tid >> 3;  // 0..7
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

__device__ __forceinline__ void tb_stage_q3_4g_async(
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

__device__ __forceinline__ void tb_stage_q4_8g_async(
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

__device__ __forceinline__ float tb_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void tb_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = tb_warp_max_xor(fabsf(v));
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
        dst->d_f16 = tb_f32_to_f16(d_sc);
        dst->s_f16 = tb_f32_to_f16(d_sc * (float)q_sum);
    }
}

// Helper: reduce r0^2 + r2^2 across g=0..7 (stride-4 lanes!) for tok=col0, and r1^2 + r3^2 for tok=col1,
// then 1 atomicAdd per token per warp into d_ss[8] (ZERO __threadfence()!).
__device__ __forceinline__ void tb_warp_accum_ss(
    float r0, float r1, float r2, float r3,
    int g, int col0, int col1, int T,
    float* __restrict__ d_ss
) {
    float ss0 = r0 * r0 + r2 * r2;
    float ss1 = r1 * r1 + r3 * r3;
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
    if (g == 0) {
        if (col0 < T) atomicAdd(d_ss + col0, ss0);
        if (col1 < T) atomicAdd(d_ss + col1, ss1);
    }
}

// ============================================================================
// 1. High-Occupancy Q3_1 G64 Down/O Turbo T=8 (Block=(64,), 11.5 KB SMEM -> 4 CTAs/SM!)
//    Optional zero-fence d_ss[8] accumulation for 1-pass RMSNorm-Q8_1!
// ============================================================================
extern "C" __global__ void q3_1_g64_down_turbo_add_res_t8_kernel(
    const unsigned char* __restrict__ w_lo2,
    const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ res_bf16,
    float* __restrict__ d_ss,   // optional [8] FP32 (NULL to skip SS accum)
    int N, int K, int T
) {
    int tid = threadIdx.x;      // 0..63 (2 warps = 32 rows/CTA!)
    int warp_id = tid >> 5;     // 0 or 1
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int is_odd = t & 1;
    int blk8 = t >> 1;
    int col0 = t * 2;
    int col1 = col0 + 1;

    int base_row = blockIdx.x * 32 + warp_id * 16;
    int row0 = base_row + g;
    int row1 = base_row + g + 8;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 3) >> 2;

    // 11.5 KB SMEM -> 4 CTAs/SM (8 warps/SM = 2.0x occupancy vs v6_tc!)
    __shared__ BlockQ8_1 s_x[2][8][8];                        // 4,608 B
    __shared__ __align__(16) unsigned int s_lo[2][2][16][16]; // 4,096 B
    __shared__ __align__(16) unsigned int s_hi[2][2][16][8];  // 2,048 B
    __shared__ unsigned short s_sc[2][2][16][4];              //   512 B
    __shared__ unsigned short s_mn[2][2][16][4];              //   512 B

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(4, n_g64);
        tb_load_x_tile_8_b64(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        tb_stage_q3_4g_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, 0, tg0, lane);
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
            tb_load_x_tile_8_b64(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            tb_stage_q3_4g_async(s_lo[nxt][warp_id], s_hi[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < tile_g64) {
                float sc0 = tb_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = tb_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = tb_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = tb_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                #pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    int s_idx = (gi << 1) + sb;
                    unsigned int a0, a1, a2, a3;
                    tb_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + sb * 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + sb],     is_odd, blk8, a0, a2);
                    tb_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + sb * 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + sb], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s_idx].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s_idx].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = tb_f16_to_f32(s_x[cur][col0][s_idx].d_f16);
                    float sx0 = tb_f16_to_f32(s_x[cur][col0][s_idx].s_f16);
                    float dx1 = tb_f16_to_f32(s_x[cur][col1][s_idx].d_f16);
                    float sx1 = tb_f16_to_f32(s_x[cur][col1][s_idx].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();
    }

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (row0 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row0;
            unsigned short h = f32_to_bf16(f0 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r0 = bf16_to_f32(h);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row0;
            unsigned short h = f32_to_bf16(f1 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r1 = bf16_to_f32(h);
        }
    }
    if (row1 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row1;
            unsigned short h = f32_to_bf16(f2 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r2 = bf16_to_f32(h);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row1;
            unsigned short h = f32_to_bf16(f3 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r3 = bf16_to_f32(h);
        }
    }
    if (d_ss != 0) {
        tb_warp_accum_ss(r0, r1, r2, r3, g, col0, col1, T, d_ss);
    }
}

// ============================================================================
// 2. High-Occupancy Q4_1 Down/O Turbo T=8 (Block=(64,), 14.5 KB SMEM -> 3 CTAs/SM!)
// ============================================================================
extern "C" __global__ void q4_1_down_o_turbo_add_res_t8_kernel(
    const unsigned char* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ res_bf16,
    float* __restrict__ d_ss,   // optional [8] FP32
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

    int base_row = blockIdx.x * 32 + warp_id * 16;
    int row0 = base_row + g;
    int row1 = base_row + g + 8;
    int n_g32 = K >> 5;
    int n_tiles = (n_g32 + 7) >> 3;

    // 14.5 KB SMEM -> 3 CTAs/SM (6 warps/SM = 1.5x occupancy vs v6_tc!)
    __shared__ BlockQ8_1 s_x[2][8][8];                        // 4,608 B
    __shared__ __align__(16) unsigned int s_w[2][2][16][32];  // 8,192 B
    __shared__ __align__(16) unsigned short s_sc[2][2][16][8];// 1,024 B
    __shared__ __align__(16) unsigned short s_mn[2][2][16][8];// 1,024 B

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        tb_load_x_tile_8_b64(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        tb_stage_q4_8g_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, 0, tg0, lane);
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
            tb_load_x_tile_8_b64(s_x[nxt], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            tb_stage_q4_8g_async(s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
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
                unsigned int a0 = (s_w[cur][warp_id][g][off]         >> sh) & 0x0F0F0F0Fu;
                unsigned int a1 = (s_w[cur][warp_id][g + 8][off]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a2 = (s_w[cur][warp_id][g][off + 2]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a3 = (s_w[cur][warp_id][g + 8][off + 2] >> sh) & 0x0F0F0F0Fu;
                unsigned int b0 = (unsigned int)s_x[cur][g][gi].qs[t];
                unsigned int b1 = (unsigned int)s_x[cur][g][gi].qs[4 + t];
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                float sc0 = tb_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = tb_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = tb_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = tb_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                float dx0 = tb_f16_to_f32(s_x[cur][col0][gi].d_f16);
                float sx0 = tb_f16_to_f32(s_x[cur][col0][gi].s_f16);
                float dx1 = tb_f16_to_f32(s_x[cur][col1][gi].d_f16);
                float sx1 = tb_f16_to_f32(s_x[cur][col1][gi].s_f16);
                f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();
    }

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (row0 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row0;
            unsigned short h = f32_to_bf16(f0 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r0 = bf16_to_f32(h);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row0;
            unsigned short h = f32_to_bf16(f1 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r1 = bf16_to_f32(h);
        }
    }
    if (row1 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row1;
            unsigned short h = f32_to_bf16(f2 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r2 = bf16_to_f32(h);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row1;
            unsigned short h = f32_to_bf16(f3 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r3 = bf16_to_f32(h);
        }
    }
    if (d_ss != 0) {
        tb_warp_accum_ss(r0, r1, r2, r3, g, col0, col1, T, d_ss);
    }
}

// ============================================================================
// 3. High-Occupancy Fused QKV Turbo T=8 (Q4_1 & Q3_1 G64, Block=(64,), 3-4 CTAs/SM!)
// ============================================================================
extern "C" __global__ void q4_1_fused_qkv_turbo_t8_kernel(
    const unsigned char* __restrict__ wq_q4, const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_q4, const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_q4, const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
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

    int base_g_row = blockIdx.x * 32 + warp_id * 16;
    int total_rows = q_dim + 2 * kv_dim;
    int n_g32 = K >> 5;
    int n_tiles = (n_g32 + 7) >> 3;

    const unsigned char* w_q4 = wq_q4;
    const unsigned short* w_sc = wq_sc;
    const unsigned short* w_mn = wq_mn;
    unsigned short* dst = q_out;
    int local_base = 0, dst_stride = q_dim;
    if (base_g_row < q_dim) {
        local_base = base_g_row;
    } else if (base_g_row < q_dim + kv_dim) {
        w_q4 = wk_q4; w_sc = wk_sc; w_mn = wk_mn; dst = k_out; local_base = base_g_row - q_dim; dst_stride = kv_dim;
    } else if (base_g_row < total_rows) {
        w_q4 = wv_q4; w_sc = wv_sc; w_mn = wv_mn; dst = v_out; local_base = base_g_row - q_dim - kv_dim; dst_stride = kv_dim;
    }

    int row0 = local_base + g;
    int row1 = local_base + g + 8;

    __shared__ BlockQ8_1 s_x[2][8][8];
    __shared__ __align__(16) unsigned int s_w[2][2][16][32];
    __shared__ __align__(16) unsigned short s_sc[2][2][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][2][16][8];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        tb_load_x_tile_8_b64(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        tb_stage_q4_8g_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_q4, w_sc, w_mn, local_base, dst_stride, n_g32, 0, tg0, lane);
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
            tb_load_x_tile_8_b64(s_x[nxt], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            tb_stage_q4_8g_async(s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_q4, w_sc, w_mn, local_base, dst_stride, n_g32, ng_tile, ntile_g, lane);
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
                unsigned int a0 = (s_w[cur][warp_id][g][off]         >> sh) & 0x0F0F0F0Fu;
                unsigned int a1 = (s_w[cur][warp_id][g + 8][off]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a2 = (s_w[cur][warp_id][g][off + 2]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a3 = (s_w[cur][warp_id][g + 8][off + 2] >> sh) & 0x0F0F0F0Fu;
                unsigned int b0 = (unsigned int)s_x[cur][g][gi].qs[t];
                unsigned int b1 = (unsigned int)s_x[cur][g][gi].qs[4 + t];
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                float sc0 = tb_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = tb_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = tb_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = tb_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                float dx0 = tb_f16_to_f32(s_x[cur][col0][gi].d_f16);
                float sx0 = tb_f16_to_f32(s_x[cur][col0][gi].s_f16);
                float dx1 = tb_f16_to_f32(s_x[cur][col1][gi].d_f16);
                float sx1 = tb_f16_to_f32(s_x[cur][col1][gi].s_f16);
                f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();
    }

    if (base_g_row < total_rows) {
        if (row0 < dst_stride) {
            if (col0 < T) dst[(long long)col0 * dst_stride + row0] = f32_to_bf16(f0);
            if (col1 < T) dst[(long long)col1 * dst_stride + row0] = f32_to_bf16(f1);
        }
        if (row1 < dst_stride) {
            if (col0 < T) dst[(long long)col0 * dst_stride + row1] = f32_to_bf16(f2);
            if (col1 < T) dst[(long long)col1 * dst_stride + row1] = f32_to_bf16(f3);
        }
    }
}

extern "C" __global__ void q3_1_g64_fused_qkv_turbo_t8_kernel(
    const unsigned char* __restrict__ wq_lo2, const unsigned char* __restrict__ wq_hi1, const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_lo2, const unsigned char* __restrict__ wk_hi1, const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_lo2, const unsigned char* __restrict__ wv_hi1, const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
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

    int base_g_row = blockIdx.x * 32 + warp_id * 16;
    int total_rows = q_dim + 2 * kv_dim;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 3) >> 2;

    const unsigned char* w_lo2 = wq_lo2;
    const unsigned char* w_hi1 = wq_hi1;
    const unsigned short* w_sc = wq_sc;
    const unsigned short* w_mn = wq_mn;
    unsigned short* dst = q_out;
    int local_base = 0, dst_stride = q_dim;
    if (base_g_row < q_dim) {
        local_base = base_g_row;
    } else if (base_g_row < q_dim + kv_dim) {
        w_lo2 = wk_lo2; w_hi1 = wk_hi1; w_sc = wk_sc; w_mn = wk_mn; dst = k_out; local_base = base_g_row - q_dim; dst_stride = kv_dim;
    } else if (base_g_row < total_rows) {
        w_lo2 = wv_lo2; w_hi1 = wv_hi1; w_sc = wv_sc; w_mn = wv_mn; dst = v_out; local_base = base_g_row - q_dim - kv_dim; dst_stride = kv_dim;
    }

    int row0 = local_base + g;
    int row1 = local_base + g + 8;

    __shared__ BlockQ8_1 s_x[2][8][8];
    __shared__ __align__(16) unsigned int s_lo[2][2][16][16];
    __shared__ __align__(16) unsigned int s_hi[2][2][16][8];
    __shared__ unsigned short s_sc[2][2][16][4];
    __shared__ unsigned short s_mn[2][2][16][4];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(4, n_g64);
        tb_load_x_tile_8_b64(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        tb_stage_q3_4g_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_lo2, w_hi1, w_sc, w_mn, local_base, dst_stride, n_g64, 0, tg0, lane);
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
            tb_load_x_tile_8_b64(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            tb_stage_q3_4g_async(s_lo[nxt][warp_id], s_hi[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_lo2, w_hi1, w_sc, w_mn, local_base, dst_stride, n_g64, ng_tile, ntile_g64, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < tile_g64) {
                float sc0 = tb_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = tb_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = tb_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = tb_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                #pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    int s_idx = (gi << 1) + sb;
                    unsigned int a0, a1, a2, a3;
                    tb_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + sb * 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + sb],     is_odd, blk8, a0, a2);
                    tb_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + sb * 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + sb], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s_idx].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s_idx].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = tb_f16_to_f32(s_x[cur][col0][s_idx].d_f16);
                    float sx0 = tb_f16_to_f32(s_x[cur][col0][s_idx].s_f16);
                    float dx1 = tb_f16_to_f32(s_x[cur][col1][s_idx].d_f16);
                    float sx1 = tb_f16_to_f32(s_x[cur][col1][s_idx].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();
    }

    if (base_g_row < total_rows) {
        if (row0 < dst_stride) {
            if (col0 < T) dst[(long long)col0 * dst_stride + row0] = f32_to_bf16(f0);
            if (col1 < T) dst[(long long)col1 * dst_stride + row0] = f32_to_bf16(f1);
        }
        if (row1 < dst_stride) {
            if (col0 < T) dst[(long long)col0 * dst_stride + row1] = f32_to_bf16(f2);
            if (col1 < T) dst[(long long)col1 * dst_stride + row1] = f32_to_bf16(f3);
        }
    }
}

// ============================================================================
// 4. 1-Pass RMSNorm + EVEN/ODD BlockQ8_1 consuming pre-accumulated d_ss[T]
//    (and self-resetting d_ss[tok] = 0 for infinite CUDAGraph replays!)
//    Grid: (T,), Block: (256,) -> ~1.8 us (50% less HBM reads than 2-pass RMSNorm!)
// ============================================================================
extern "C" __global__ void rmsnorm_q8_1_from_ss_t8_kernel(
    const unsigned short* __restrict__ h_bf16,
    const unsigned short* __restrict__ norm_w,
    float* __restrict__ d_ss,
    BlockQ8_1* __restrict__ out_q8,
    int K,
    float eps
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float inv_rms = rsqrtf(d_ss[tok] / (float)K + eps);
    __syncthreads();
    if (tid == 0) d_ss[tok] = 0.0f;

    int n_g32 = K >> 5;
    const unsigned short* xr = h_bf16 + (long long)tok * K;
    for (int g32 = warp_id; g32 < n_g32; g32 += 8) {
        int col = (g32 << 5) + lane;
        float v = bf16_to_f32(__ldg(xr + col)) * inv_rms * bf16_to_f32(__ldg(norm_w + col));
        tb_warp_quantize_q8_1(v, lane, out_q8 + (long long)tok * n_g32 + g32);
    }
}
"""

_MOD: Optional[CudaModule] = None
_D_SS: Dict[torch.device, torch.Tensor] = {}


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ptx_cache")
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = compile_and_load(
            name="nanbeige_m8_turbo_down_qkv_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def _get_d_ss(device: torch.device) -> torch.Tensor:
    t = _D_SS.get(device)
    if t is None:
        t = torch.zeros((8,), device=device, dtype=torch.float32)
        _D_SS[device] = t
    return t


def q3_1_g64_down_turbo_add_res_t8(
    w_lo2: torch.Tensor,
    w_hi1: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    N: int,
    K: int,
    d_ss: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """High-occupancy 32-row/CTA (11.5 KB SMEM, 4 CTAs/SM) Q3_1 G64 Down/O + ResAdd (T=1..8)."""
    T = int(x_q8.shape[0])
    ss_arg = d_ss if d_ss is not None else ctypes.c_uint64(0)
    _get_mod().get_kernel("q3_1_g64_down_turbo_add_res_t8_kernel").launch(
        ((N + 31) // 32, 1, 1),
        (64, 1, 1),
        (w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, ss_arg, int(N), int(K), int(T)),
    )
    return res_bf16


def q4_1_down_o_turbo_add_res_t8(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    N: int,
    K: int,
    d_ss: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """High-occupancy 32-row/CTA (14.5 KB SMEM, 3 CTAs/SM) Q4_1 Down/O + ResAdd (T=1..8)."""
    T = int(x_q8.shape[0])
    ss_arg = d_ss if d_ss is not None else ctypes.c_uint64(0)
    _get_mod().get_kernel("q4_1_down_o_turbo_add_res_t8_kernel").launch(
        ((N + 31) // 32, 1, 1),
        (64, 1, 1),
        (w_q4, w_sc, w_mn, x_q8, res_bf16, ss_arg, int(N), int(K), int(T)),
    )
    return res_bf16


def q4_1_fused_qkv_turbo_t8(
    wq_q4: torch.Tensor, wq_sc: torch.Tensor, wq_mn: torch.Tensor,
    wk_q4: torch.Tensor, wk_sc: torch.Tensor, wk_mn: torch.Tensor,
    wv_q4: torch.Tensor, wv_sc: torch.Tensor, wv_mn: torch.Tensor,
    x_q8: torch.Tensor,
    q_out: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor,
    q_dim: int = 6144, kv_dim: int = 1024, K: int = 3072,
) -> None:
    """High-occupancy 32-row/CTA (14.5 KB SMEM, 3 CTAs/SM) Q4_1 Fused QKV (T=1..8)."""
    T = int(x_q8.shape[0])
    total_rows = q_dim + 2 * kv_dim
    _get_mod().get_kernel("q4_1_fused_qkv_turbo_t8_kernel").launch(
        ((total_rows + 31) // 32, 1, 1),
        (64, 1, 1),
        (
            wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn,
            x_q8, q_out, k_out, v_out, int(q_dim), int(kv_dim), int(K), int(T),
        ),
    )


def q3_1_g64_fused_qkv_turbo_t8(
    wq_lo2: torch.Tensor, wq_hi1: torch.Tensor, wq_sc: torch.Tensor, wq_mn: torch.Tensor,
    wk_lo2: torch.Tensor, wk_hi1: torch.Tensor, wk_sc: torch.Tensor, wk_mn: torch.Tensor,
    wv_lo2: torch.Tensor, wv_hi1: torch.Tensor, wv_sc: torch.Tensor, wv_mn: torch.Tensor,
    x_q8: torch.Tensor,
    q_out: torch.Tensor, k_out: torch.Tensor, v_out: torch.Tensor,
    q_dim: int = 6144, kv_dim: int = 1024, K: int = 3072,
) -> None:
    """High-occupancy 32-row/CTA (11.5 KB SMEM, 4 CTAs/SM) Q3_1 G64 Fused QKV (T=1..8)."""
    T = int(x_q8.shape[0])
    total_rows = q_dim + 2 * kv_dim
    _get_mod().get_kernel("q3_1_g64_fused_qkv_turbo_t8_kernel").launch(
        ((total_rows + 31) // 32, 1, 1),
        (64, 1, 1),
        (
            wq_lo2, wq_hi1, wq_sc, wq_mn, wk_lo2, wk_hi1, wk_sc, wk_mn, wv_lo2, wv_hi1, wv_sc, wv_mn,
            x_q8, q_out, k_out, v_out, int(q_dim), int(kv_dim), int(K), int(T),
        ),
    )


def rmsnorm_q8_1_from_ss_t8(
    h_bf16: torch.Tensor,
    norm_w: torch.Tensor,
    d_ss: torch.Tensor,
    out_q8: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """1-Pass RMSNorm + EVEN/ODD BlockQ8_1 using pre-accumulated d_ss[T] (self-resets d_ss to 0!)."""
    T, K = int(h_bf16.shape[0]), int(h_bf16.shape[1])
    _get_mod().get_kernel("rmsnorm_q8_1_from_ss_t8_kernel").launch(
        (T, 1, 1),
        (256, 1, 1),
        (h_bf16, norm_w, d_ss, out_q8, int(K), float(eps)),
    )
    return out_q8


def q3_1_g64_down_res_rmsnorm_q8_t8(
    w_lo2: torch.Tensor, w_hi1: torch.Tensor, w_sc: torch.Tensor, w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    next_norm_w: torch.Tensor,
    out_next_q8: torch.Tensor,
    N: int = 3072,
    K: int = 10752,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Zero-fence Turbo Q3_1 G64 Down + ResAdd + 1-Pass Next-Layer RMSNorm-Q8_1 (CUDAGraph-safe)."""
    d_ss = _get_d_ss(res_bf16.device)
    q3_1_g64_down_turbo_add_res_t8(w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, N=N, K=K, d_ss=d_ss)
    rmsnorm_q8_1_from_ss_t8(res_bf16, next_norm_w, d_ss, out_next_q8, eps=eps)
    return out_next_q8


def q4_1_o_proj_res_rmsnorm_q8_t8(
    w_q4: torch.Tensor, w_sc: torch.Tensor, w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    post_attn_norm_w: torch.Tensor,
    out_mlp_in_q8: torch.Tensor,
    N: int = 3072,
    K: int = 6144,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Zero-fence Turbo Q4_1 O_proj + ResAdd + 1-Pass Pre-MLP RMSNorm-Q8_1 (CUDAGraph-safe)."""
    d_ss = _get_d_ss(res_bf16.device)
    q4_1_down_o_turbo_add_res_t8(w_q4, w_sc, w_mn, x_q8, res_bf16, N=N, K=K, d_ss=d_ss)
    rmsnorm_q8_1_from_ss_t8(res_bf16, post_attn_norm_w, d_ss, out_mlp_in_q8, eps=eps)
    return out_mlp_in_q8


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
        q3_1_g64_fused_qkv_t8,
        q3_1_g64_gemv_add_res_t8,
        q4_1_fused_qkv_t8,
        q4_1_gemv_add_res_t8,
    )
    from nanbeige_wave4_kernels import quantize_q3_1_g64_gpu, rmsnorm_q8_1_vec4

    torch.manual_seed(42)
    device = torch.device("cuda")
    T, H, Q, I = 8, 3072, 6144, 10752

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

    nw = torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    res_init = torch.randn((T, H), device=device, dtype=torch.bfloat16)

    # 1. Q3_1 G64 Down [3072, 10752] + ResAdd + Next RMSNorm-Q8_1 (32x/verify!)
    x_mlp = torch.randn((T, I), device=device, dtype=torch.bfloat16)
    x_mlp_q8 = torch.empty((T, (I // 32) * 36), device=device, dtype=torch.uint8)
    rmsnorm_q8_1_vec4(x_mlp, torch.ones((I,), device=device, dtype=torch.bfloat16), x_mlp_q8)
    wd_f = torch.randn((H, I), device=device, dtype=torch.bfloat16) * 0.02
    wd_lo2, wd_hi1, wd_sc, wd_mn = quantize_q3_1_g64_gpu(wd_f)

    r_ref = res_init.clone()
    q8_ref = torch.empty((T, (H // 32) * 36), device=device, dtype=torch.uint8)
    q3_1_g64_gemv_add_res_t8(wd_lo2, wd_hi1, wd_sc, wd_mn, x_mlp_q8, r_ref, N=H, K=I)
    rmsnorm_q8_1_vec4(r_ref, nw, q8_ref, eps=1e-5)

    r_new = res_init.clone()
    q8_new = torch.empty((T, (H // 32) * 36), device=device, dtype=torch.uint8)
    q3_1_g64_down_res_rmsnorm_q8_t8(wd_lo2, wd_hi1, wd_sc, wd_mn, x_mlp_q8, r_new, nw, q8_new, N=H, K=I, eps=1e-5)

    c_d_r = cos(r_new, r_ref)
    c_d_q = cos(_dequant_q8_1_interleaved(q8_new), _dequant_q8_1_interleaved(q8_ref))
    assert c_d_r >= 0.99999 and c_d_q >= 0.99995, f"Q3_1 Down mismatch: {c_d_r}, {c_d_q}"

    def _ref_down():
        q3_1_g64_gemv_add_res_t8(wd_lo2, wd_hi1, wd_sc, wd_mn, x_mlp_q8, r_ref, N=H, K=I)
        rmsnorm_q8_1_vec4(r_ref, nw, q8_ref, eps=1e-5)

    def _new_down():
        q3_1_g64_down_res_rmsnorm_q8_t8(wd_lo2, wd_hi1, wd_sc, wd_mn, x_mlp_q8, r_new, nw, q8_new, N=H, K=I, eps=1e-5)

    us_d_ref = _bench_graph(_ref_down)
    us_d_new = _bench_graph(_new_down)
    print(f"[PASS] Q3_1 Down+Res+RMSNorm (3072x10752): cos_r={c_d_r:.7f} cos_q8={c_d_q:.7f} | v6={us_d_ref:.2f} us -> turbo={us_d_new:.2f} us (32L delta={(us_d_ref - us_d_new) * 32 / 1000:+.2f} ms)")

    # 2. Q4_1 O_proj [3072, 6144] + ResAdd + Pre-MLP RMSNorm-Q8_1 (44x/verify!)
    x_o = torch.randn((T, Q), device=device, dtype=torch.bfloat16)
    x_o_q8 = torch.empty((T, (Q // 32) * 36), device=device, dtype=torch.uint8)
    rmsnorm_q8_1_vec4(x_o, torch.ones((Q,), device=device, dtype=torch.bfloat16), x_o_q8)
    wo_f = torch.randn((H, Q), device=device, dtype=torch.bfloat16) * 0.02
    wo_q4, wo_sc, wo_mn = quantize_q4_1_gpu(wo_f)

    r_ref = res_init.clone()
    q4_1_gemv_add_res_t8(wo_q4, wo_sc, wo_mn, x_o_q8, r_ref, N=H, K=Q)
    rmsnorm_q8_1_vec4(r_ref, nw, q8_ref, eps=1e-5)

    r_new = res_init.clone()
    q4_1_o_proj_res_rmsnorm_q8_t8(wo_q4, wo_sc, wo_mn, x_o_q8, r_new, nw, q8_new, N=H, K=Q, eps=1e-5)
    c_o_r = cos(r_new, r_ref)
    c_o_q = cos(_dequant_q8_1_interleaved(q8_new), _dequant_q8_1_interleaved(q8_ref))
    assert c_o_r >= 0.99999 and c_o_q >= 0.99995, f"Q4_1 O_proj mismatch: {c_o_r}, {c_o_q}"

    def _ref_o():
        q4_1_gemv_add_res_t8(wo_q4, wo_sc, wo_mn, x_o_q8, r_ref, N=H, K=Q)
        rmsnorm_q8_1_vec4(r_ref, nw, q8_ref, eps=1e-5)

    def _new_o():
        q4_1_o_proj_res_rmsnorm_q8_t8(wo_q4, wo_sc, wo_mn, x_o_q8, r_new, nw, q8_new, N=H, K=Q, eps=1e-5)

    us_o_ref = _bench_graph(_ref_o)
    us_o_new = _bench_graph(_new_o)
    print(f"[PASS] Q4_1 O_proj+Res+RMSNorm (3072x6144): cos_r={c_o_r:.7f} cos_q8={c_o_q:.7f} | v6={us_o_ref:.2f} us -> turbo={us_o_new:.2f} us (44L delta={(us_o_ref - us_o_new) * 44 / 1000:+.2f} ms)")

    # 3. Q4_1 Fused QKV [8192, 3072] (44x/verify!)
    wq_q4, wq_sc, wq_mn = quantize_q4_1_gpu(torch.randn((Q, H), device=device, dtype=torch.bfloat16) * 0.02)
    wk_q4, wk_sc, wk_mn = quantize_q4_1_gpu(torch.randn((1024, H), device=device, dtype=torch.bfloat16) * 0.02)
    wv_q4, wv_sc, wv_mn = quantize_q4_1_gpu(torch.randn((1024, H), device=device, dtype=torch.bfloat16) * 0.02)
    q_r, k_r, v_r = torch.empty((T, Q), device=device, dtype=torch.bfloat16), torch.empty((T, 1024), device=device, dtype=torch.bfloat16), torch.empty((T, 1024), device=device, dtype=torch.bfloat16)
    q_n, k_n, v_n = torch.empty_like(q_r), torch.empty_like(k_r), torch.empty_like(v_r)
    q4_1_fused_qkv_t8(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, q8_ref, q_r, k_r, v_r, q_dim=Q, kv_dim=1024, K=H)
    q4_1_fused_qkv_turbo_t8(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, q8_ref, q_n, k_n, v_n, q_dim=Q, kv_dim=1024, K=H)
    c_qkv = min(cos(q_n, q_r), cos(k_n, k_r), cos(v_n, v_r))
    assert c_qkv >= 0.99999, f"QKV mismatch: {c_qkv}"
    us_qkv_ref = _bench_graph(lambda: q4_1_fused_qkv_t8(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, q8_ref, q_r, k_r, v_r, q_dim=Q, kv_dim=1024, K=H))
    us_qkv_new = _bench_graph(lambda: q4_1_fused_qkv_turbo_t8(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, q8_ref, q_n, k_n, v_n, q_dim=Q, kv_dim=1024, K=H))
    print(f"[PASS] Q4_1 Fused QKV (8192x3072): min_cos={c_qkv:.7f} | v6={us_qkv_ref:.2f} us -> turbo={us_qkv_new:.2f} us (44L delta={(us_qkv_ref - us_qkv_new) * 44 / 1000:+.2f} ms)")

    tot_ms = ((us_d_ref - us_d_new) * 32 + (us_o_ref - us_o_new) * 44 + (us_qkv_ref - us_qkv_new) * 44) / 1000.0
    print(f"[SUMMARY] Total 44L M=8 Verify CUDAGraph delta: {tot_ms:+.2f} ms/cycle (ZERO __threadfence(), cos >= 0.99995!)")


__all__ = [
    "q3_1_g64_down_turbo_add_res_t8",
    "q4_1_down_o_turbo_add_res_t8",
    "q4_1_fused_qkv_turbo_t8",
    "q3_1_g64_fused_qkv_turbo_t8",
    "rmsnorm_q8_1_from_ss_t8",
    "q3_1_g64_down_res_rmsnorm_q8_t8",
    "q4_1_o_proj_res_rmsnorm_q8_t8",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
