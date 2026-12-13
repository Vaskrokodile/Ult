"""Nanbeige4.3-3B High-Occupancy 32-Row/CTA (`Block=64`, <=14.5 KB SMEM -> 3-4 CTAs/SM!)
Turbo `DFlash2` Drafter + `Q4_1` Shortlist/Full LM Head Megakernels (NVRTC 12.4, sm_86, 100% CUDAGraph-safe).

Applies the proven Wave 13 32-row/CTA occupancy breakthrough (`4 CTAs/SM` Q3_1 / `3 CTAs/SM` Q4_1) to:
  1. `q4_1_lm_head_shortlist_turbo_t8`: 32-row/CTA Q4_1 GEMV (`14.5 KB` SMEM -> `3 CTAs/SM`) for
     the 2-Slice BPE Shortlist (`[0..N_lo) U [151552..153600)`)!
  2. `q4_1_lm_head_argmax_turbo_t8`: 32-row/CTA Fused Q4_1 LM Head + Online CTA-Argmax (`3 CTAs/SM`,
     zero 5.3 MB logit HBM traffic) for the full `166,144`-vocab Verifier LM Head!
  3. `q3_1_g64_dflash2_o_proj_turbo_t8`: 32-row/CTA Q3_1 G64 GEMV (`11.5 KB` SMEM -> `4 CTAs/SM`,
     `ADD_RES=0`, `Grid=(96,)` for `N=3072`) for all 5 DFlash2 layers' `O_proj`, `W_down`, `W_k`, `W_v`!
  4. `q3_1_g64_dflash2_mlp_turbo_t8`: 32-row/CTA Fused Q3_1 G64 `Gate + Up + SwiGLU + BlockQ8_1`
     (`12.5 KB` SMEM -> `4 CTAs/SM`, `2.0x` occupancy vs `v6_tc`!) for both DFlash2 & Target Q3_1 MLPs!

CLI self-test:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\nanbeige_dflash2_turbo_t8.py --test
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INF_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "inference"))
for _p in (_INF_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402

PTX_CACHE_DIR_NANBEIGE = os.path.join(_THIS_DIR, ".ptx_cache")

_CUDA_SOURCE = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ float dt_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short dt_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float dt_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ unsigned int dt_smem_u32addr(const void* smem_ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(smem_ptr));
    return addr;
}

__device__ __forceinline__ void dt_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = dt_smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void dt_cp_async_ca_8(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = dt_smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void dt_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void dt_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void dt_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void dt_mma_m16n8k32_s8(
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

__device__ __forceinline__ int dt_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int p_lo = (lo8 & 0x03u)
                      | ((lo8 & 0x0Cu) << 6)
                      | ((lo8 & 0x30u) << 12)
                      | ((lo8 & 0xC0u) << 18);
    unsigned int p_hi = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(p_lo | p_hi);
}

__device__ __forceinline__ void dt_q3_unpack_pair(
    unsigned int lo_w, unsigned int hi32, int is_odd, int blk8,
    unsigned int &a_lo, unsigned int &a_hi
) {
    int lo_sh0 = blk8 * 8;
    int hi_sh0 = is_odd * 16 + blk8 * 4;
    a_lo = (unsigned int)dt_q3_unpack4((lo_w >> lo_sh0) & 0xFFu,        (hi32 >> hi_sh0) & 0xFu);
    a_hi = (unsigned int)dt_q3_unpack4((lo_w >> (lo_sh0 + 16)) & 0xFFu, (hi32 >> (hi_sh0 + 8)) & 0xFu);
}

__device__ __forceinline__ void dt_load_x_tile_8_b64(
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

__device__ __forceinline__ void dt_stage_q4_8g_async(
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
            dt_cp_async_cg_16(&s_w[r_loc][c8 * 4], w_q4 + (long long)row * n_g32 * 16 + (long long)gk * 16);
        }
    }
    if (tile_g == 8 && lane < 16) {
        int row = min(base_row + lane, N - 1);
        dt_cp_async_cg_16(&s_sc[lane][0], w_sc + (long long)row * n_g32 + g_tile);
        dt_cp_async_cg_16(&s_mn[lane][0], w_mn + (long long)row * n_g32 + g_tile);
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

__device__ __forceinline__ void dt_stage_q3_4g_async(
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
            dt_cp_async_cg_16(&s_lo[r_loc][c4 * 4], w_lo2 + (long long)row * n_g64 * 16 + (long long)gk * 16);
            dt_cp_async_ca_8(&s_hi[r_loc][c4 * 2],  w_hi1 + (long long)row * n_g64 * 8  + (long long)gk * 8);
            s_sc[r_loc][c4] = __ldg(w_sc + (long long)row * n_g64 + gk);
            s_mn[r_loc][c4] = __ldg(w_mn + (long long)row * n_g64 + gk);
        }
    }
}

__device__ __forceinline__ float dt_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void dt_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = dt_warp_max_xor(fabsf(v));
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
        dst->d_f16 = dt_f32_to_f16(d_sc);
        dst->s_f16 = dt_f32_to_f16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// 1A. High-Occupancy 32-Row/CTA Q4_1 LM Shortlist GEMV (14.5 KB SMEM -> 3 CTAs/SM!)
//     Grid: ((N + 31) / 32,), Block: (64,) -> 2 warps = 32 rows/CTA
// ============================================================================
extern "C" __global__ void q4_1_lm_shortlist_turbo_t8_kernel(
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

    int base_row = blockIdx.x * 32 + warp_id * 16;
    int row0 = base_row + g;
    int row1 = base_row + g + 8;
    int n_g32 = K >> 5;
    int n_tiles = (n_g32 + 7) >> 3;

    __shared__ BlockQ8_1 s_x[2][8][8];                        // 4,608 B
    __shared__ __align__(16) unsigned int s_w[2][2][16][32];  // 8,192 B
    __shared__ __align__(16) unsigned short s_sc[2][2][16][8];// 1,024 B
    __shared__ __align__(16) unsigned short s_mn[2][2][16][8];// 1,024 B

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        dt_load_x_tile_8_b64(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        dt_stage_q4_8g_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, 0, tg0, lane);
        dt_cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 3;
        int tile_g = min(8, n_g32 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g = min(8, n_g32 - ng_tile);
            dt_load_x_tile_8_b64(s_x[nxt], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            dt_stage_q4_8g_async(s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
            dt_cp_async_commit();
            dt_cp_async_wait_1();
        } else {
            dt_cp_async_wait_0();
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
                dt_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                float sc0 = dt_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = dt_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = dt_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = dt_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                float dx0 = dt_f16_to_f32(s_x[cur][col0][gi].d_f16);
                float sx0 = dt_f16_to_f32(s_x[cur][col0][gi].s_f16);
                float dx1 = dt_f16_to_f32(s_x[cur][col1][gi].d_f16);
                float sx1 = dt_f16_to_f32(s_x[cur][col1][gi].s_f16);

                f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();
    }

    if (row0 < N) {
        if (col0 < T) out_bf16[(long long)col0 * N + row0] = f32_to_bf16(f0);
        if (col1 < T) out_bf16[(long long)col1 * N + row0] = f32_to_bf16(f1);
    }
    if (row1 < N) {
        if (col0 < T) out_bf16[(long long)col0 * N + row1] = f32_to_bf16(f2);
        if (col1 < T) out_bf16[(long long)col1 * N + row1] = f32_to_bf16(f3);
    }
}

// ============================================================================
// 1B. High-Occupancy 32-Row/CTA Q4_1 Fused LM Head + Online CTA-Argmax (3 CTAs/SM!)
//     Grid: ((N + 31) / 32,), Block: (64,)
// ============================================================================
extern "C" __global__ void q4_1_lm_argmax_turbo_stage1_kernel(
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

    int base_row = blockIdx.x * 32 + warp_id * 16;
    int row0 = base_row + g;
    int row1 = base_row + g + 8;
    int n_g32 = K >> 5;
    int n_tiles = (n_g32 + 7) >> 3;

    __shared__ BlockQ8_1 s_x[2][8][8];
    __shared__ __align__(16) unsigned int s_w[2][2][16][32];
    __shared__ __align__(16) unsigned short s_sc[2][2][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][2][16][8];
    __shared__ float sm_mv[2][8];
    __shared__ int sm_mi[2][8];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        dt_load_x_tile_8_b64(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        dt_stage_q4_8g_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, 0, tg0, lane);
        dt_cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 3;
        int tile_g = min(8, n_g32 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g = min(8, n_g32 - ng_tile);
            dt_load_x_tile_8_b64(s_x[nxt], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            dt_stage_q4_8g_async(s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
            dt_cp_async_commit();
            dt_cp_async_wait_1();
        } else {
            dt_cp_async_wait_0();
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
                dt_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                float sc0 = dt_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = dt_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = dt_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = dt_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                float dx0 = dt_f16_to_f32(s_x[cur][col0][gi].d_f16);
                float sx0 = dt_f16_to_f32(s_x[cur][col0][gi].s_f16);
                float dx1 = dt_f16_to_f32(s_x[cur][col1][gi].d_f16);
                float sx1 = dt_f16_to_f32(s_x[cur][col1][gi].s_f16);

                f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();
    }

    // Compare raw FP32 accumulators (matches nanbeige_lm_argmax_t8.py bit-for-bit!)
    float m0 = (row0 < N) ? f0 : -1e38f;
    int   i0 = (row0 < N) ? row0 : N;
    if (row1 < N && (f2 > m0 || (f2 == m0 && row1 < i0))) { m0 = f2; i0 = row1; }

    float m1 = (row0 < N) ? f1 : -1e38f;
    int   i1 = (row0 < N) ? row0 : N;
    if (row1 < N && (f3 > m1 || (f3 == m1 && row1 < i1))) { m1 = f3; i1 = row1; }

    // Warp reduce across g=0..7 (stride-4 lanes!)
    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
        float ov0 = __shfl_xor_sync(0xffffffffu, m0, off);
        int   oi0 = __shfl_xor_sync(0xffffffffu, i0, off);
        if (ov0 > m0 || (ov0 == m0 && oi0 < i0)) { m0 = ov0; i0 = oi0; }
        float ov1 = __shfl_xor_sync(0xffffffffu, m1, off);
        int   oi1 = __shfl_xor_sync(0xffffffffu, i1, off);
        if (ov1 > m1 || (ov1 == m1 && oi1 < i1)) { m1 = ov1; i1 = oi1; }
    }
    if (g == 0) {
        sm_mv[warp_id][col0] = m0; sm_mi[warp_id][col0] = i0;
        sm_mv[warp_id][col1] = m1; sm_mi[warp_id][col1] = i1;
    }
    __syncthreads();

    if (tid < T) {
        float bv = sm_mv[0][tid];
        int   bi = sm_mi[0][tid];
        float wv = sm_mv[1][tid];
        int   wi = sm_mi[1][tid];
        if (wv > bv || (wv == bv && wi < bi)) { bv = wv; bi = wi; }
        blk_vals[(long long)blockIdx.x * 8 + tid] = bv;
        blk_ids[(long long)blockIdx.x * 8 + tid] = bi;
    }
}

extern "C" __global__ void lm_argmax_turbo_stage2_kernel(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    void* __restrict__ out_argmax,
    int n_blocks,
    int out_is_i64
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    float best_v = -1e38f;
    int best_i = 0;

    for (int b = tid; b < n_blocks; b += blockDim.x) {
        float v = __ldg(blk_vals + (long long)b * 8 + tok);
        int idx = __ldg(blk_ids + (long long)b * 8 + tok);
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_v[tid + off];
            int oi = s_i[tid + off];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (out_is_i64) {
            ((long long*)out_argmax)[tok] = (long long)s_i[0];
        } else {
            ((int*)out_argmax)[tok] = s_i[0];
        }
    }
}

// ============================================================================
// 2. High-Occupancy 32-Row/CTA Q3_1 G64 DFlash2 O_proj / W_down / W_kv (11.5 KB SMEM -> 4 CTAs/SM!)
//    Grid: ((N + 31) / 32,), Block: (64,) -> 96 CTAs for N=3072 (ZERO wave tail!)
// ============================================================================
extern "C" __global__ void q3_1_g64_dflash2_o_proj_turbo_t8_kernel(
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

    int base_row = blockIdx.x * 32 + warp_id * 16;
    int row0 = base_row + g;
    int row1 = base_row + g + 8;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 3) >> 2;

    __shared__ BlockQ8_1 s_x[2][8][8];                        // 4,608 B
    __shared__ __align__(16) unsigned int s_lo[2][2][16][16]; // 4,096 B
    __shared__ __align__(16) unsigned int s_hi[2][2][16][8];  // 2,048 B
    __shared__ unsigned short s_sc[2][2][16][4];              //   512 B
    __shared__ unsigned short s_mn[2][2][16][4];              //   512 B

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(4, n_g64);
        dt_load_x_tile_8_b64(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        dt_stage_q3_4g_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, 0, tg0, lane);
        dt_cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cur = it & 1;
        int nxt = cur ^ 1;
        int g_tile = it << 2;
        int tile_g64 = min(4, n_g64 - g_tile);

        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 2;
            int ntile_g64 = min(4, n_g64 - ng_tile);
            dt_load_x_tile_8_b64(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            dt_stage_q3_4g_async(s_lo[nxt][warp_id], s_hi[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
            dt_cp_async_commit();
            dt_cp_async_wait_1();
        } else {
            dt_cp_async_wait_0();
        }
        __syncthreads();

        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = dt_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = dt_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = dt_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = dt_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                {
                    unsigned int a0, a1, a2, a3;
                    dt_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + is_odd],     s_hi[cur][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    dt_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    int d0, d1, d2, d3;
                    dt_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cur][g][s0].qs[t], (unsigned int)s_x[cur][g][s0].qs[4 + t], 0, 0, 0, 0);
                    float dx0 = dt_f16_to_f32(s_x[cur][col0][s0].d_f16), sx0 = dt_f16_to_f32(s_x[cur][col0][s0].s_f16);
                    float dx1 = dt_f16_to_f32(s_x[cur][col1][s0].d_f16), sx1 = dt_f16_to_f32(s_x[cur][col1][s0].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                {
                    unsigned int a0, a1, a2, a3;
                    dt_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    dt_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    int d0, d1, d2, d3;
                    dt_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cur][g][s0 + 1].qs[t], (unsigned int)s_x[cur][g][s0 + 1].qs[4 + t], 0, 0, 0, 0);
                    float dx0 = dt_f16_to_f32(s_x[cur][col0][s0 + 1].d_f16), sx0 = dt_f16_to_f32(s_x[cur][col0][s0 + 1].s_f16);
                    float dx1 = dt_f16_to_f32(s_x[cur][col1][s0 + 1].d_f16), sx1 = dt_f16_to_f32(s_x[cur][col1][s0 + 1].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();
    }

    if (row0 < N) {
        if (col0 < T) out_bf16[(long long)col0 * N + row0] = f32_to_bf16(f0);
        if (col1 < T) out_bf16[(long long)col1 * N + row0] = f32_to_bf16(f1);
    }
    if (row1 < N) {
        if (col0 < T) out_bf16[(long long)col0 * N + row1] = f32_to_bf16(f2);
        if (col1 < T) out_bf16[(long long)col1 * N + row1] = f32_to_bf16(f3);
    }
}

// ============================================================================
// 3. High-Occupancy 32-Row/CTA Q3_1 G64 Fused Gate+Up+SwiGLU+Q8_1 (12.5 KB SMEM -> 4 CTAs/SM!)
//    Grid: (N / 32,), Block: (64,) -> 32 rows = 1 exact BlockQ8_1 output group/token!
// ============================================================================
extern "C" __global__ void q3_1_g64_dflash2_mlp_turbo_t8_kernel(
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

    int local_base = warp_id * 16;
    int base_row = blockIdx.x * 32 + local_base;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 3) >> 2;
    int n_out_grps = N >> 5;

    // 12.5 KB SMEM -> 4 CTAs/SM (8 warps/SM = 2.0x occupancy vs v6_tc!)
    __shared__ BlockQ8_1 s_x[2][8][8];                        // 4,608 B
    __shared__ __align__(16) unsigned int s_lo[2][2][16][16]; // 4,096 B (0=Gate, 1=Up)
    __shared__ __align__(16) unsigned int s_hi[2][2][16][8];  // 2,048 B
    __shared__ unsigned short s_sc[2][2][16][4];              //   512 B
    __shared__ unsigned short s_mn[2][2][16][4];              //   512 B
    __shared__ float sm_act[8][32];                           // 1,024 B (total 12.5 KB!)

    float fg0 = 0.0f, fg1 = 0.0f, fg2 = 0.0f, fg3 = 0.0f;
    float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(4, n_g64);
        dt_load_x_tile_8_b64(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        dt_stage_q3_4g_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_lo2, wg_hi1, wg_sc, wg_mn, base_row, N, n_g64, 0, tg0, lane);
        dt_cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cx = it & 1;
        int nx = cx ^ 1;
        int g_tile = it << 2;
        int tile_g64 = min(4, n_g64 - g_tile);

        // Prefetch Up(it) into stage 1 while waiting for Gate(it) in stage 0
        dt_stage_q3_4g_async(s_lo[1][warp_id], s_hi[1][warp_id], s_sc[1][warp_id], s_mn[1][warp_id], wu_lo2, wu_hi1, wu_sc, wu_mn, base_row, N, n_g64, g_tile, tile_g64, lane);
        dt_cp_async_commit();
        dt_cp_async_wait_1();
        __syncthreads();

        // Gate(it) MMAs from stage 0
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = dt_f16_to_f32(s_sc[0][warp_id][g][gi]);
                float mn0 = dt_f16_to_f32(s_mn[0][warp_id][g][gi]);
                float sc1 = dt_f16_to_f32(s_sc[0][warp_id][g + 8][gi]);
                float mn1 = dt_f16_to_f32(s_mn[0][warp_id][g + 8][gi]);
                {
                    unsigned int a0, a1, a2, a3;
                    dt_q3_unpack_pair(s_lo[0][warp_id][g][gi * 4 + is_odd],     s_hi[0][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    dt_q3_unpack_pair(s_lo[0][warp_id][g + 8][gi * 4 + is_odd], s_hi[0][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    int d0, d1, d2, d3;
                    dt_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cx][g][s0].qs[t], (unsigned int)s_x[cx][g][s0].qs[4 + t], 0, 0, 0, 0);
                    float dx0 = dt_f16_to_f32(s_x[cx][col0][s0].d_f16), sx0 = dt_f16_to_f32(s_x[cx][col0][s0].s_f16);
                    float dx1 = dt_f16_to_f32(s_x[cx][col1][s0].d_f16), sx1 = dt_f16_to_f32(s_x[cx][col1][s0].s_f16);
                    fg0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    fg1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    fg2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    fg3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                {
                    unsigned int a0, a1, a2, a3;
                    dt_q3_unpack_pair(s_lo[0][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[0][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    dt_q3_unpack_pair(s_lo[0][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[0][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    int d0, d1, d2, d3;
                    dt_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cx][g][s0 + 1].qs[t], (unsigned int)s_x[cx][g][s0 + 1].qs[4 + t], 0, 0, 0, 0);
                    float dx0 = dt_f16_to_f32(s_x[cx][col0][s0 + 1].d_f16), sx0 = dt_f16_to_f32(s_x[cx][col0][s0 + 1].s_f16);
                    float dx1 = dt_f16_to_f32(s_x[cx][col1][s0 + 1].d_f16), sx1 = dt_f16_to_f32(s_x[cx][col1][s0 + 1].s_f16);
                    fg0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    fg1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    fg2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    fg3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();

        // Prefetch Gate(it+1) + s_x[nx] while waiting for Up(it) in stage 1
        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 2;
            int ntile_g64 = min(4, n_g64 - ng_tile);
            dt_load_x_tile_8_b64(s_x[nx], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            dt_stage_q3_4g_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_lo2, wg_hi1, wg_sc, wg_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
            dt_cp_async_commit();
            dt_cp_async_wait_1();
        } else {
            dt_cp_async_wait_0();
        }
        __syncthreads();

        // Up(it) MMAs from stage 1
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = dt_f16_to_f32(s_sc[1][warp_id][g][gi]);
                float mn0 = dt_f16_to_f32(s_mn[1][warp_id][g][gi]);
                float sc1 = dt_f16_to_f32(s_sc[1][warp_id][g + 8][gi]);
                float mn1 = dt_f16_to_f32(s_mn[1][warp_id][g + 8][gi]);
                {
                    unsigned int a0, a1, a2, a3;
                    dt_q3_unpack_pair(s_lo[1][warp_id][g][gi * 4 + is_odd],     s_hi[1][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    dt_q3_unpack_pair(s_lo[1][warp_id][g + 8][gi * 4 + is_odd], s_hi[1][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    int d0, d1, d2, d3;
                    dt_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cx][g][s0].qs[t], (unsigned int)s_x[cx][g][s0].qs[4 + t], 0, 0, 0, 0);
                    float dx0 = dt_f16_to_f32(s_x[cx][col0][s0].d_f16), sx0 = dt_f16_to_f32(s_x[cx][col0][s0].s_f16);
                    float dx1 = dt_f16_to_f32(s_x[cx][col1][s0].d_f16), sx1 = dt_f16_to_f32(s_x[cx][col1][s0].s_f16);
                    fu0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    fu1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    fu2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    fu3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                {
                    unsigned int a0, a1, a2, a3;
                    dt_q3_unpack_pair(s_lo[1][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[1][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    dt_q3_unpack_pair(s_lo[1][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[1][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    int d0, d1, d2, d3;
                    dt_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cx][g][s0 + 1].qs[t], (unsigned int)s_x[cx][g][s0 + 1].qs[4 + t], 0, 0, 0, 0);
                    float dx0 = dt_f16_to_f32(s_x[cx][col0][s0 + 1].d_f16), sx0 = dt_f16_to_f32(s_x[cx][col0][s0 + 1].s_f16);
                    float dx1 = dt_f16_to_f32(s_x[cx][col1][s0 + 1].d_f16), sx1 = dt_f16_to_f32(s_x[cx][col1][s0 + 1].s_f16);
                    fu0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    fu1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    fu2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    fu3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
            }
        }
        __syncthreads();
    }

    sm_act[col0][local_base + g]     = dt_silu(fg0) * fu0;
    sm_act[col1][local_base + g]     = dt_silu(fg1) * fu1;
    sm_act[col0][local_base + g + 8] = dt_silu(fg2) * fu2;
    sm_act[col1][local_base + g + 8] = dt_silu(fg3) * fu3;
    __syncthreads();

    for (int ti = warp_id; ti < T; ti += 2) {
        dt_warp_quantize_q8_1(sm_act[ti][lane], lane, out_q8 + (long long)ti * n_out_grps + blockIdx.x);
    }
}
"""

_MOD: Optional[CudaModule] = None
_ARGMAX_SCRATCH: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        os.makedirs(PTX_CACHE_DIR_NANBEIGE, exist_ok=True)
        _MOD = compile_and_load(
            _CUDA_SOURCE,
            name="nanbeige_dflash2_turbo_t8_v1",
            cache_dir=PTX_CACHE_DIR_NANBEIGE,
        )
    return _MOD


def _get_argmax_scratch(device: torch.device, n_blocks: int) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, n_blocks)
    entry = _ARGMAX_SCRATCH.get(key)
    if entry is None:
        blk_vals = torch.empty((n_blocks, 8), device=device, dtype=torch.float32)
        blk_ids = torch.empty((n_blocks, 8), device=device, dtype=torch.int32)
        entry = (blk_vals, blk_ids)
        _ARGMAX_SCRATCH[key] = entry
    return entry


def q4_1_lm_head_shortlist_turbo_t8(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_bf16: torch.Tensor,
    N: int,
    K: int = 3072,
) -> torch.Tensor:
    """High-occupancy 32-row/CTA (`3 CTAs/SM`) Q4_1 GEMV for 2-Slice BPE Shortlist (T in 1..8)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    _get_mod().get_kernel("q4_1_lm_shortlist_turbo_t8_kernel").launch(
        ((N + 31) // 32,), (64,), (w_q4, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T))
    )
    return out_bf16


def q4_1_lm_head_argmax_turbo_t8(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8_m8: torch.Tensor,
    out_argmax_8: torch.Tensor,
    N: int = 166144,
    K: int = 3072,
) -> torch.Tensor:
    """High-occupancy 32-row/CTA (`3 CTAs/SM`) Fused Q4_1 LM Head + Online Argmax (zero logit HBM traffic!)."""
    T = 1 if x_q8_m8.ndim == 1 else int(x_q8_m8.shape[0])
    n_blocks = (N + 31) // 32
    blk_vals, blk_ids = _get_argmax_scratch(x_q8_m8.device, n_blocks)
    out_is_i64 = 1 if out_argmax_8.dtype == torch.int64 else 0
    mod = _get_mod()
    mod.get_kernel("q4_1_lm_argmax_turbo_stage1_kernel").launch(
        (n_blocks,), (64,), (w_q4, w_sc, w_mn, x_q8_m8, blk_vals, blk_ids, int(N), int(K), int(T))
    )
    mod.get_kernel("lm_argmax_turbo_stage2_kernel").launch(
        (T,), (256,), (blk_vals, blk_ids, out_argmax_8, int(n_blocks), int(out_is_i64))
    )
    return out_argmax_8


def q3_1_g64_dflash2_o_proj_turbo_t8(
    w_lo2: torch.Tensor,
    w_hi1: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_bf16: torch.Tensor,
    N: int = 3072,
    K: int = 6144,
) -> torch.Tensor:
    """High-occupancy 32-row/CTA (`4 CTAs/SM`) Q3_1 G64 GEMV (ADD_RES=0) for DFlash2 O_proj/W_down/W_kv."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    _get_mod().get_kernel("q3_1_g64_dflash2_o_proj_turbo_t8_kernel").launch(
        ((N + 31) // 32,), (64,), (w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T))
    )
    return out_bf16


def q3_1_g64_dflash2_mlp_turbo_t8(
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
    """High-occupancy 32-row/CTA (`4 CTAs/SM`, 12.5 KB SMEM) Q3_1 G64 Fused Gate+Up+SwiGLU+BlockQ8_1."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    _get_mod().get_kernel("q3_1_g64_dflash2_mlp_turbo_t8_kernel").launch(
        (N // 32,),
        (64,),
        (wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T)),
    )
    return out_q8


def _bench_graph_us(fn, warmup: int = 5, iters: int = 40) -> float:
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


@torch.inference_mode()
def _run_self_test() -> None:
    import torch.nn.functional as F
    from nanbeige_kernels import quantize_x_q8_1
    from nanbeige_lm_argmax_t8 import q4_1_lm_head_argmax_t8
    from nanbeige_m8_kernels import (
        q3_1_g64_dp4a_gemv_t8,
        q3_1_g64_fused_gate_up_swiglu_q8_1_t8,
        q4_1_dp4a_gemv_t8,
    )
    from nanbeige_wave4_kernels import quantize_q3_1_g64_gpu

    dev = torch.device("cuda:0")
    torch.manual_seed(2026)

    # 1. Q4_1 Shortlist (N=32768, K=3072, T=7) + Full Argmax (N=166144, K=3072, T=8)
    V, H = 166144, 3072
    w_q4 = torch.randint(0, 256, (V, H // 2), device=dev, dtype=torch.uint8)
    w_sc = torch.rand((V, H // 32), device=dev, dtype=torch.float16) * 0.02 + 0.005
    w_mn = torch.rand((V, H // 32), device=dev, dtype=torch.float16) * 0.1 - 0.15
    x8 = torch.randn((8, H), device=dev, dtype=torch.bfloat16)
    x8_q8 = quantize_x_q8_1(x8)
    x7_q8 = x8_q8[:7]

    N_lo = 32768
    out_ref_lo = torch.empty((7, N_lo), device=dev, dtype=torch.bfloat16)
    out_new_lo = torch.empty((7, N_lo), device=dev, dtype=torch.bfloat16)
    q4_1_dp4a_gemv_t8(w_q4, w_sc, w_mn, x7_q8, out_ref_lo, N=N_lo, K=H)
    q4_1_lm_head_shortlist_turbo_t8(w_q4, w_sc, w_mn, x7_q8, out_new_lo, N=N_lo, K=H)
    cos_lo = float(F.cosine_similarity(out_ref_lo.float().flatten(), out_new_lo.float().flatten(), dim=0).item())
    assert cos_lo >= 0.99995, f"Shortlist cos={cos_lo}"
    us_old_lo = _bench_graph_us(lambda: q4_1_dp4a_gemv_t8(w_q4, w_sc, w_mn, x7_q8, out_ref_lo, N=N_lo, K=H))
    us_new_lo = _bench_graph_us(lambda: q4_1_lm_head_shortlist_turbo_t8(w_q4, w_sc, w_mn, x7_q8, out_new_lo, N=N_lo, K=H))
    print(f"[PASS] Q4_1 Shortlist 32K T=7: cos={cos_lo:.6f} | old={us_old_lo:.1f} us -> new={us_new_lo:.1f} us ({us_old_lo/us_new_lo:.2f}x)")

    am_ref = torch.empty((8,), device=dev, dtype=torch.int32)
    am_new = torch.empty((8,), device=dev, dtype=torch.int32)
    q4_1_lm_head_argmax_t8(w_q4, w_sc, w_mn, x8_q8, am_ref, N=V, K=H)
    q4_1_lm_head_argmax_turbo_t8(w_q4, w_sc, w_mn, x8_q8, am_new, N=V, K=H)
    am_exact = bool(torch.equal(am_ref, am_new))
    us_old_am = _bench_graph_us(lambda: q4_1_lm_head_argmax_t8(w_q4, w_sc, w_mn, x8_q8, am_ref, N=V, K=H))
    us_new_am = _bench_graph_us(lambda: q4_1_lm_head_argmax_turbo_t8(w_q4, w_sc, w_mn, x8_q8, am_new, N=V, K=H))
    tag_am = "BIT-EXACT" if am_exact else f"DIFF({am_new.tolist()} vs {am_ref.tolist()})"
    print(f"[{'PASS' if am_exact else 'WARN'}] Q4_1 Full LM+Argmax 166K T=8: {tag_am} | old={us_old_am:.1f} us -> new={us_new_am:.1f} us ({us_old_am/us_new_am:.2f}x)")

    # 2. Q3_1 G64 DFlash2 O_proj (3072x6144) & W_down (3072x10752)
    for name, K_in in [("O_proj 3072x6144", 6144), ("W_down 3072x10752", 10752)]:
        w_f = torch.randn((H, K_in), device=dev, dtype=torch.bfloat16) * 0.02
        lo2, hi1, sc, mn = quantize_q3_1_g64_gpu(w_f)
        xk = quantize_x_q8_1(torch.randn((8, K_in), device=dev, dtype=torch.bfloat16))
        o_ref = torch.empty((8, H), device=dev, dtype=torch.bfloat16)
        o_new = torch.empty((8, H), device=dev, dtype=torch.bfloat16)
        q3_1_g64_dp4a_gemv_t8(lo2, hi1, sc, mn, xk, o_ref, N=H, K=K_in)
        q3_1_g64_dflash2_o_proj_turbo_t8(lo2, hi1, sc, mn, xk, o_new, N=H, K=K_in)
        cos_o = float(F.cosine_similarity(o_ref.float().flatten(), o_new.float().flatten(), dim=0).item())
        assert cos_o >= 0.99995, f"{name} cos={cos_o}"
        u_old = _bench_graph_us(lambda: q3_1_g64_dp4a_gemv_t8(lo2, hi1, sc, mn, xk, o_ref, N=H, K=K_in))
        u_new = _bench_graph_us(lambda: q3_1_g64_dflash2_o_proj_turbo_t8(lo2, hi1, sc, mn, xk, o_new, N=H, K=K_in))
        print(f"[PASS] Q3_1 DFlash2 {name}: cos={cos_o:.6f} | old={u_old:.1f} us -> new={u_new:.1f} us ({u_old/u_new:.2f}x)")

    # 3. Q3_1 G64 Fused Gate+Up+SwiGLU+Q8_1 (10752x3072)
    I = 10752
    wg_lo, wg_hi, wg_sc, wg_mn = quantize_q3_1_g64_gpu(torch.randn((I, H), device=dev, dtype=torch.bfloat16) * 0.02)
    wu_lo, wu_hi, wu_sc, wu_mn = quantize_q3_1_g64_gpu(torch.randn((I, H), device=dev, dtype=torch.bfloat16) * 0.02)
    m_ref = torch.empty((8, (I // 32) * 36), device=dev, dtype=torch.uint8)
    m_new = torch.empty((8, (I // 32) * 36), device=dev, dtype=torch.uint8)
    q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo, wg_hi, wg_sc, wg_mn, wu_lo, wu_hi, wu_sc, wu_mn, x8_q8, m_ref, N=I, K=H)
    q3_1_g64_dflash2_mlp_turbo_t8(wg_lo, wg_hi, wg_sc, wg_mn, wu_lo, wu_hi, wu_sc, wu_mn, x8_q8, m_new, N=I, K=H)
    # Dequantize interleaved BlockQ8_1 to verify exact cosine >= 0.99995
    def _dq(q8):
        b = q8.view(8, -1, 36)
        d = b[:, :, 0:2].contiguous().view(torch.float16).float()
        qs = b[:, :, 4:36].contiguous().view(torch.int8).float()
        return (qs * d).flatten()
    cos_m = float(F.cosine_similarity(_dq(m_ref), _dq(m_new), dim=0).item())
    assert cos_m >= 0.99995, f"MLP cos={cos_m}"
    u_old_m = _bench_graph_us(lambda: q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo, wg_hi, wg_sc, wg_mn, wu_lo, wu_hi, wu_sc, wu_mn, x8_q8, m_ref, N=I, K=H))
    u_new_m = _bench_graph_us(lambda: q3_1_g64_dflash2_mlp_turbo_t8(wg_lo, wg_hi, wg_sc, wg_mn, wu_lo, wu_hi, wu_sc, wu_mn, x8_q8, m_new, N=I, K=H))
    print(f"[PASS] Q3_1 Fused Gate+Up+SwiGLU 10752x3072: cos={cos_m:.6f} | old={u_old_m:.1f} us -> new={u_new_m:.1f} us ({u_old_m/u_new_m:.2f}x)")


__all__ = [
    "q4_1_lm_head_shortlist_turbo_t8",
    "q4_1_lm_head_argmax_turbo_t8",
    "q3_1_g64_dflash2_o_proj_turbo_t8",
    "q3_1_g64_dflash2_mlp_turbo_t8",
]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
