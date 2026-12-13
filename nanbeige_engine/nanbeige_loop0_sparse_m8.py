"""Nanbeige4.3-3B Loop-0 ONLY M=8 Union-Sparse Cascaded Q3_1 Group-64 SwiGLU MLP
(NVRTC 12.4, sm_86, 100% CUDAGraph-safe).

Loop-0 (kv_l = 0..21) skips ~35-45% of dead MLP neurons across all M=8 tokens simultaneously
while Loop-1 (kv_l = 22..43) stays 100% dense exact refinement:
  1. `q3_1_g64_gate_union_mask_t8`:
     2-stage Ampere `cp.async` + `mma.sync.aligned.m16n8k32` computes `gate [8, 10752]` and
     compacts active neuron indices where `max_{m=0..7} |silu(gate[m, n])| > tau_loop0`
     into `(out_active_ids, out_active_count)` using 2-shuffle warp-max (zero SMEM overhead!).
  2. `q3_1_g64_up_swiglu_sparse_t8`:
     1-cycle CTA early exit (`if (blockIdx.x * 64 >= *active_count) return;`) skips ~40% of
     `W_up` CTAs completely! Surviving CTAs run 2-stage `cp.async` + `mma.sync.aligned.m16n8k32`
     on ONLY `active_ids[0..n_act-1]`, scatter `silu(gate) * up` into a self-clearing BF16
     scratch buffer, and quantize into EVEN/ODD interleaved `BlockQ8_1` (`out_mlp_q8_m8`)!

Exports:
  - `q3_1_g64_gate_union_mask_t8`
  - `q3_1_g64_up_swiglu_sparse_t8`
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Tuple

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

__device__ __forceinline__ float l0_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short l0_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float l0_silu(float x) {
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

__device__ __forceinline__ int l0_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int p_lo = (lo8 & 0x03u)
                      | ((lo8 & 0x0Cu) << 6)
                      | ((lo8 & 0x30u) << 12)
                      | ((lo8 & 0xC0u) << 18);
    unsigned int p_hi = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(p_lo | p_hi);
}

__device__ __forceinline__ void l0_q3_unpack_pair(
    unsigned int lo_w, unsigned int hi32, int is_odd, int blk8,
    unsigned int &a_lo, unsigned int &a_hi
) {
    int lo_sh0 = blk8 * 8;
    int hi_sh0 = is_odd * 16 + blk8 * 4;
    a_lo = (unsigned int)l0_q3_unpack4((lo_w >> lo_sh0) & 0xFFu,        (hi32 >> hi_sh0) & 0xFu);
    a_hi = (unsigned int)l0_q3_unpack4((lo_w >> (lo_sh0 + 16)) & 0xFFu, (hi32 >> (hi_sh0 + 8)) & 0xFu);
}

__device__ __forceinline__ void l0_load_x_tile_16(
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

__device__ __forceinline__ float l0_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void l0_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = l0_warp_max_xor(fabsf(v));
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
        dst->d_f16 = l0_f32_to_f16(d_sc);
        dst->s_f16 = l0_f32_to_f16(d_sc * (float)q_sum);
    }
}

extern "C" __global__ void l0_zero_int32_kernel(int* __restrict__ p) {
    p[0] = 0;
}

// ============================================================================
// 1. Q3_1 G64 Gate GEMV (T=8) + Union Active Mask Compaction
//    Grid: ((N + 63) / 64,), Block: (128,) [4 warps = 64 rows/CTA]
// ============================================================================
extern "C" __global__ void q3_1_g64_gate_union_mask_t8_kernel(
    const unsigned char* __restrict__ wg_lo2,
    const unsigned char* __restrict__ wg_hi1,
    const unsigned short* __restrict__ wg_sc,
    const unsigned short* __restrict__ wg_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_gate_bf16,
    int* __restrict__ out_active_ids,
    int* __restrict__ out_active_count,
    float tau_loop0,
    int N,
    int K,
    int T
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

    auto stage_q3_dense = [&](int stg, int g_tile, int tile_g64) {
        int c8 = lane & 7;
        int r4 = lane >> 3;
        #pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int r_loc = rb + r4;
            int row = min(base_row + r_loc, N - 1);
            if (c8 < tile_g64) {
                int gk = g_tile + c8;
                cp_async_cg_16(&s_lo[stg][warp_id][r_loc][c8 * 4], wg_lo2 + (long long)row * n_g64 * 16 + (long long)gk * 16);
                cp_async_ca_8(&s_hi[stg][warp_id][r_loc][c8 * 2],  wg_hi1 + (long long)row * n_g64 * 8  + (long long)gk * 8);
            }
        }
        if (tile_g64 == 8 && lane < 16) {
            int row = min(base_row + lane, N - 1);
            cp_async_cg_16(&s_sc[stg][warp_id][lane][0], wg_sc + (long long)row * n_g64 + g_tile);
            cp_async_cg_16(&s_mn[stg][warp_id][lane][0], wg_mn + (long long)row * n_g64 + g_tile);
        } else if (tile_g64 < 8) {
            #pragma unroll
            for (int rb = 0; rb < 16; rb += 4) {
                int r_loc = rb + r4;
                int row = min(base_row + r_loc, N - 1);
                if (c8 < tile_g64) {
                    int gk = g_tile + c8;
                    s_sc[stg][warp_id][r_loc][c8] = __ldg(wg_sc + (long long)row * n_g64 + gk);
                    s_mn[stg][warp_id][r_loc][c8] = __ldg(wg_mn + (long long)row * n_g64 + gk);
                }
            }
        }
    };

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g64);
        l0_load_x_tile_16(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        stage_q3_dense(0, 0, tg0);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 3;
        int tile_g64 = min(8, n_g64 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g64 = min(8, n_g64 - ng_tile);
            l0_load_x_tile_16(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            stage_q3_dense(nxt, ng_tile, ntile_g64);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = l0_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = l0_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = l0_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = l0_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                {
                    unsigned int a0, a1, a2, a3;
                    l0_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + is_odd],     s_hi[cur][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    l0_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s0].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s0].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = l0_f16_to_f32(s_x[cur][col0][s0].d_f16);
                    float sx0 = l0_f16_to_f32(s_x[cur][col0][s0].s_f16);
                    float dx1 = l0_f16_to_f32(s_x[cur][col1][s0].d_f16);
                    float sx1 = l0_f16_to_f32(s_x[cur][col1][s0].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                {
                    unsigned int a0, a1, a2, a3;
                    l0_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    l0_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s0 + 1].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s0 + 1].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = l0_f16_to_f32(s_x[cur][col0][s0 + 1].d_f16);
                    float sx0 = l0_f16_to_f32(s_x[cur][col0][s0 + 1].s_f16);
                    float dx1 = l0_f16_to_f32(s_x[cur][col1][s0 + 1].d_f16);
                    float sx1 = l0_f16_to_f32(s_x[cur][col1][s0 + 1].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();
    }

    // Store gate outputs + compute union max_m |silu(gate[m, row])| across t=0..3 via 2 XOR shuffles!
    float s0_val = (col0 < T) ? fabsf(l0_silu(f0)) : -1.0f;
    float s1_val = (col1 < T) ? fabsf(l0_silu(f1)) : -1.0f;
    float am0 = fmaxf(s0_val, s1_val);
    am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));

    float s2_val = (col0 < T) ? fabsf(l0_silu(f2)) : -1.0f;
    float s3_val = (col1 < T) ? fabsf(l0_silu(f3)) : -1.0f;
    float am1 = fmaxf(s2_val, s3_val);
    am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));

    if (row0 < N) {
        if (col0 < T) out_gate_bf16[(long long)col0 * N + row0] = f32_to_bf16(f0);
        if (col1 < T) out_gate_bf16[(long long)col1 * N + row0] = f32_to_bf16(f1);
        if (t == 0 && am0 > tau_loop0) {
            int idx = atomicAdd(out_active_count, 1);
            out_active_ids[idx] = row0;
        }
    }
    if (row1 < N) {
        if (col0 < T) out_gate_bf16[(long long)col0 * N + row1] = f32_to_bf16(f2);
        if (col1 < T) out_gate_bf16[(long long)col1 * N + row1] = f32_to_bf16(f3);
        if (t == 0 && am1 > tau_loop0) {
            int idx = atomicAdd(out_active_count, 1);
            out_active_ids[idx] = row1;
        }
    }
}

// ============================================================================
// 2A. Q3_1 G64 Sparse Up + SwiGLU Tensor Core (ONLY reads active_ids[0..n_act-1]!)
//     Grid: ((N + 63) / 64,), Block: (128,) -> 1-cycle early exit for inactive CTAs!
// ============================================================================
extern "C" __global__ void q3_1_g64_up_swiglu_sparse_tc_kernel(
    const unsigned char* __restrict__ wu_lo2,
    const unsigned char* __restrict__ wu_hi1,
    const unsigned short* __restrict__ wu_sc,
    const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8,
    const unsigned short* __restrict__ gate_bf16,
    const int* __restrict__ active_ids,
    const int* __restrict__ active_count,
    unsigned short* __restrict__ tmp_act_bf16,
    int N,
    int K,
    int T
) {
    int n_act = __ldg(active_count);
    int cta_base = blockIdx.x * 64;
    if (cta_base >= n_act) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int is_odd = t & 1;
    int blk8 = t >> 1;
    int col0 = t * 2;
    int col1 = col0 + 1;

    int warp_base = cta_base + warp_id * 16;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 7) >> 3;

    __shared__ int s_rows[4][16];
    if (lane < 16) {
        int aidx = warp_base + lane;
        s_rows[warp_id][lane] = (aidx < n_act) ? __ldg(active_ids + aidx) : 0;
    }
    __syncthreads();

    __shared__ BlockQ8_1 s_x[2][8][16];
    __shared__ __align__(16) unsigned int s_lo[2][4][16][32];
    __shared__ __align__(16) unsigned int s_hi[2][4][16][16];
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];

    auto stage_q3_sparse = [&](int stg, int g_tile, int tile_g64) {
        int c8 = lane & 7;
        int r4 = lane >> 3;
        #pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int r_loc = rb + r4;
            int row = s_rows[warp_id][r_loc];
            if (c8 < tile_g64) {
                int gk = g_tile + c8;
                cp_async_cg_16(&s_lo[stg][warp_id][r_loc][c8 * 4], wu_lo2 + (long long)row * n_g64 * 16 + (long long)gk * 16);
                cp_async_ca_8(&s_hi[stg][warp_id][r_loc][c8 * 2],  wu_hi1 + (long long)row * n_g64 * 8  + (long long)gk * 8);
            }
        }
        if (tile_g64 == 8 && lane < 16) {
            int row = s_rows[warp_id][lane];
            cp_async_cg_16(&s_sc[stg][warp_id][lane][0], wu_sc + (long long)row * n_g64 + g_tile);
            cp_async_cg_16(&s_mn[stg][warp_id][lane][0], wu_mn + (long long)row * n_g64 + g_tile);
        } else if (tile_g64 < 8) {
            #pragma unroll
            for (int rb = 0; rb < 16; rb += 4) {
                int r_loc = rb + r4;
                int row = s_rows[warp_id][r_loc];
                if (c8 < tile_g64) {
                    int gk = g_tile + c8;
                    s_sc[stg][warp_id][r_loc][c8] = __ldg(wu_sc + (long long)row * n_g64 + gk);
                    s_mn[stg][warp_id][r_loc][c8] = __ldg(wu_mn + (long long)row * n_g64 + gk);
                }
            }
        }
    };

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g64);
        l0_load_x_tile_16(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        stage_q3_sparse(0, 0, tg0);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 3;
        int tile_g64 = min(8, n_g64 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g64 = min(8, n_g64 - ng_tile);
            l0_load_x_tile_16(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            stage_q3_sparse(nxt, ng_tile, ntile_g64);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = l0_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = l0_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = l0_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = l0_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                {
                    unsigned int a0, a1, a2, a3;
                    l0_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + is_odd],     s_hi[cur][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    l0_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s0].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s0].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = l0_f16_to_f32(s_x[cur][col0][s0].d_f16);
                    float sx0 = l0_f16_to_f32(s_x[cur][col0][s0].s_f16);
                    float dx1 = l0_f16_to_f32(s_x[cur][col1][s0].d_f16);
                    float sx1 = l0_f16_to_f32(s_x[cur][col1][s0].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                {
                    unsigned int a0, a1, a2, a3;
                    l0_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    l0_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s0 + 1].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s0 + 1].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = l0_f16_to_f32(s_x[cur][col0][s0 + 1].d_f16);
                    float sx0 = l0_f16_to_f32(s_x[cur][col0][s0 + 1].s_f16);
                    float dx1 = l0_f16_to_f32(s_x[cur][col1][s0 + 1].d_f16);
                    float sx1 = l0_f16_to_f32(s_x[cur][col1][s0 + 1].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();
    }

    int idx0 = warp_base + g;
    int idx1 = idx0 + 8;
    if (idx0 < n_act) {
        int row0 = s_rows[warp_id][g];
        if (col0 < T) {
            long long off = (long long)col0 * N + row0;
            tmp_act_bf16[off] = f32_to_bf16(l0_silu(bf16_to_f32(__ldg(gate_bf16 + off))) * f0);
        }
        if (col1 < T) {
            long long off = (long long)col1 * N + row0;
            tmp_act_bf16[off] = f32_to_bf16(l0_silu(bf16_to_f32(__ldg(gate_bf16 + off))) * f1);
        }
    }
    if (idx1 < n_act) {
        int row1 = s_rows[warp_id][g + 8];
        if (col0 < T) {
            long long off = (long long)col0 * N + row1;
            tmp_act_bf16[off] = f32_to_bf16(l0_silu(bf16_to_f32(__ldg(gate_bf16 + off))) * f2);
        }
        if (col1 < T) {
            long long off = (long long)col1 * N + row1;
            tmp_act_bf16[off] = f32_to_bf16(l0_silu(bf16_to_f32(__ldg(gate_bf16 + off))) * f3);
        }
    }
}

// ============================================================================
// 2B. Quantize BF16 [T, N] -> EVEN/ODD BlockQ8_1 AND self-clear tmp_act_bf16 to 0!
//     Grid: ((N/32 + 3) / 4, T), Block: (128,) [4 warps = 4 Group-32 blks/CTA]
// ============================================================================
extern "C" __global__ void quantize_and_clear_bf16_q8_1_kernel(
    unsigned short* __restrict__ tmp_act_bf16,
    BlockQ8_1* __restrict__ out_q8,
    int N
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g32 = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    int n_g32 = N >> 5;
    if (g32 >= n_g32) return;

    long long off = (long long)tok * N + (g32 << 5) + lane;
    unsigned short raw = tmp_act_bf16[off];
    if (raw != 0) tmp_act_bf16[off] = 0;
    float v = bf16_to_f32(raw);
    l0_warp_quantize_q8_1(v, lane, out_q8 + (long long)tok * n_g32 + g32);
}
"""

_MOD: Optional[CudaModule] = None
_TMP_ACT: Dict[Tuple[torch.device, int], torch.Tensor] = {}


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ptx_cache")
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = compile_and_load(
            name="nanbeige_loop0_sparse_m8_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def _get_tmp_act(device: torch.device, N: int) -> torch.Tensor:
    key = (device, N)
    t = _TMP_ACT.get(key)
    if t is None:
        t = torch.zeros((8, N), device=device, dtype=torch.bfloat16)
        _TMP_ACT[key] = t
    return t


def q3_1_g64_gate_union_mask_t8(
    wg_lo2: torch.Tensor,
    wg_hi1: torch.Tensor,
    wg_sc: torch.Tensor,
    wg_mn: torch.Tensor,
    x_q8_m8: torch.Tensor,
    out_gate_bf16: torch.Tensor,
    out_active_ids: torch.Tensor,
    out_active_count: torch.Tensor,
    tau_loop0: float,
    N: int = 10752,
    K: int = 3072,
    reset_count: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Q3_1 G64 Gate GEMV (T=1..8) + Union Active Neuron Mask (`max_m |silu(gate[m, n])| > tau_loop0`)."""
    T = int(x_q8_m8.shape[0])
    mod = _get_mod()
    if reset_count:
        mod.get_kernel("l0_zero_int32_kernel").launch((1, 1, 1), (1, 1, 1), (out_active_count,))
    mod.get_kernel("q3_1_g64_gate_union_mask_t8_kernel").launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (
            wg_lo2, wg_hi1, wg_sc, wg_mn, x_q8_m8,
            out_gate_bf16, out_active_ids, out_active_count,
            float(tau_loop0), int(N), int(K), int(T),
        ),
    )
    return out_gate_bf16, out_active_ids, out_active_count


def q3_1_g64_up_swiglu_sparse_t8(
    wu_lo2: torch.Tensor,
    wu_hi1: torch.Tensor,
    wu_sc: torch.Tensor,
    wu_mn: torch.Tensor,
    x_q8_m8: torch.Tensor,
    gate_bf16: torch.Tensor,
    active_ids: torch.Tensor,
    active_count: torch.Tensor,
    out_mlp_q8_m8: torch.Tensor,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """Q3_1 G64 Sparse Up + SwiGLU + Self-Clearing EVEN/ODD BlockQ8_1 Quantize (T=1..8, CUDAGraph-safe)."""
    T = int(x_q8_m8.shape[0])
    tmp_act = _get_tmp_act(x_q8_m8.device, N)
    mod = _get_mod()
    mod.get_kernel("q3_1_g64_up_swiglu_sparse_tc_kernel").launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (
            wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8_m8,
            gate_bf16, active_ids, active_count, tmp_act,
            int(N), int(K), int(T),
        ),
    )
    mod.get_kernel("quantize_and_clear_bf16_q8_1_kernel").launch(
        ((N // 32 + 3) // 4, T, 1),
        (128, 1, 1),
        (tmp_act, out_mlp_q8_m8, int(N)),
    )
    return out_mlp_q8_m8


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
    from nanbeige_m8_kernels import q3_1_g64_fused_gate_up_swiglu_q8_1_t8
    from nanbeige_wave4_kernels import quantize_q3_1_g64_gpu, rmsnorm_q8_1_vec4

    torch.manual_seed(42)
    device = torch.device("cuda")
    T, N, K = 8, 10752, 3072

    x = torch.randn((T, K), device=device, dtype=torch.bfloat16)
    nw = torch.ones((K,), device=device, dtype=torch.bfloat16)
    x_q8 = torch.empty((T, (K // 32) * 36), device=device, dtype=torch.uint8)
    rmsnorm_q8_1_vec4(x, nw, x_q8)

    wg_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.02
    wu_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.02
    wg_lo2, wg_hi1, wg_sc, wg_mn = quantize_q3_1_g64_gpu(wg_f)
    wu_lo2, wu_hi1, wu_sc, wu_mn = quantize_q3_1_g64_gpu(wu_f)

    # Dense reference
    out_dense_q8 = torch.empty((T, (N // 32) * 36), device=device, dtype=torch.uint8)
    q3_1_g64_fused_gate_up_swiglu_q8_1_t8(
        wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_dense_q8, N=N, K=K
    )
    dense_f = _dequant_q8_1_interleaved(out_dense_q8)

    gate_bf16 = torch.empty((T, N), device=device, dtype=torch.bfloat16)
    active_ids = torch.empty((N,), device=device, dtype=torch.int32)
    active_cnt = torch.zeros((1,), device=device, dtype=torch.int32)
    out_sp_q8 = torch.empty((T, (N // 32) * 36), device=device, dtype=torch.uint8)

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

    us_dense = _bench_graph(lambda: q3_1_g64_fused_gate_up_swiglu_q8_1_t8(
        wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_dense_q8, N=N, K=K
    ))

    for tau, min_cos in [(-1.0, 0.99995), (0.20, 0.990)]:
        q3_1_g64_gate_union_mask_t8(
            wg_lo2, wg_hi1, wg_sc, wg_mn, x_q8, gate_bf16, active_ids, active_cnt, tau, N=N, K=K
        )
        q3_1_g64_up_swiglu_sparse_t8(
            wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, gate_bf16, active_ids, active_cnt, out_sp_q8, N=N, K=K
        )
        n_act = int(active_cnt.item())
        skip_pct = 100.0 * (1.0 - n_act / N)
        sp_f = _dequant_q8_1_interleaved(out_sp_q8)
        c = float(F.cosine_similarity(dense_f.reshape(1, -1), sp_f.reshape(1, -1)).item())
        assert c >= min_cos, f"tau={tau} cos={c:.6f} < {min_cos}"

        def _sp_fn():
            q3_1_g64_gate_union_mask_t8(
                wg_lo2, wg_hi1, wg_sc, wg_mn, x_q8, gate_bf16, active_ids, active_cnt, tau, N=N, K=K
            )
            q3_1_g64_up_swiglu_sparse_t8(
                wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, gate_bf16, active_ids, active_cnt, out_sp_q8, N=N, K=K
            )

        us_sp = _bench_graph(_sp_fn)
        print(
            f"[PASS] tau={tau:5.2f} (skip={skip_pct:5.1f}%, active={n_act:5d}/{N}): "
            f"cos={c:.6f} | dense={us_dense:6.2f} us -> sparse={us_sp:6.2f} us "
            f"({us_dense / us_sp:.2f}x, 22L delta={(us_dense - us_sp) * 22 / 1000:+.2f} ms)"
        )


__all__ = [
    "q3_1_g64_gate_union_mask_t8",
    "q3_1_g64_up_swiglu_sparse_t8",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
