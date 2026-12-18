"""Track 4 (Nanbeige4.3-3B + DFlash2) Wave 5A M=8 CUDA Megakernels v2 for sm_86 (RTX 3060, NVRTC 12.4).

100% header-free NVRTC 12.4 + nvcuda.dll, 100% CUDAGraph-safe, PTX cache on E:.

Upgraded v2 architecture:
  1. K-Tiled SMEM (4.6 KB Q4_1 / 9.2 KB Q3_1) + 2-Half-Warp-per-Row (4 acc/thread, ZERO spill!)
     1-Read T=1..8 Batched GEMVs for Q4_1 & Q3_1 Group-64 (works for ALL K=3072, 6144, 10752, 15360):
     - Q4_1: `q4_1_fused_qkv_t8`, `q4_1_dp4a_gemv_t8`, `q4_1_gemv_add_res_t8`,
             `q4_1_fused_gate_up_swiglu_q8_1_t8`
     - Q3_1 Group-64: `q3_1_g64_fused_qkv_t8`, `q3_1_g64_dp4a_gemv_t8`,
             `q3_1_g64_gemv_add_res_t8`, `q3_1_g64_fused_gate_up_swiglu_q8_1_t8`
  2. Fully-Parallel M=8 RoPE + INT4 KV Write + Race-Free Chronological Quest Update:
     - `rope_kv_int4_write_t8_dpos` (448 parallel CTAs + 8-CTA chronological Quest update!)
  3. High-Occupancy M=8 Causal Shared-KV Verification Attention (default n_splits=8, Grid=(8, n_splits, 2), Block=192):
     - `GQA6Int4VerifyM8Scratch`, `gqa6_int4_verify_m8_sparse_attn_dpos`
  4. CUDAGraph-Safe DFlash2 Draft Helper Megakernels:
     - `dflash2_noncausal_gqa6_attn_dctx`
     - `dflash2_candidate_select_greedy`
     - `topk16_bf16_rows7`
"""

from __future__ import annotations

import ctypes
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
from nanbeige_kernels import PTX_CACHE_DIR_NANBEIGE, Q8_1_BLOCK_BYTES

_M8_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];  // even/odd interleaved: qs[2k]=[q(8k+0,2,4,6)], qs[2k+1]=[q(8k+1,3,5,7)]
};

__device__ __forceinline__ int m8_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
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

__device__ __forceinline__ float m8_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short m8_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float m8_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float m8_halfwarp_sum_down(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float m8_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float m8_warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float m8_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void m8_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = m8_warp_max_xor(fabsf(v));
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
        dst->d_f16 = m8_f32_to_f16(d_sc);
        dst->s_f16 = m8_f32_to_f16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// Helpers: Q4_1 Group-32 dot & Q3_1 Group-64 unpack/dot
// ============================================================================
__device__ __forceinline__ float m8_q4_1_dot_smem(uint4 v, float s, float m, const BlockQ8_1* bq) {
    int dot = 0;
    dot = m8_dp4a((int)(v.x & 0x0F0F0F0Fu),        bq->qs[0], dot);
    dot = m8_dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), bq->qs[1], dot);
    dot = m8_dp4a((int)(v.y & 0x0F0F0F0Fu),        bq->qs[2], dot);
    dot = m8_dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), bq->qs[3], dot);
    dot = m8_dp4a((int)(v.z & 0x0F0F0F0Fu),        bq->qs[4], dot);
    dot = m8_dp4a((int)((v.z >> 4) & 0x0F0F0F0Fu), bq->qs[5], dot);
    dot = m8_dp4a((int)(v.w & 0x0F0F0F0Fu),        bq->qs[6], dot);
    dot = m8_dp4a((int)((v.w >> 4) & 0x0F0F0F0Fu), bq->qs[7], dot);
    float dx = m8_f16_to_f32(bq->d_f16);
    float sx = m8_f16_to_f32(bq->s_f16);
    return fmaf(s * dx, (float)dot, m * sx);
}

__device__ __forceinline__ int m8_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int l4 = (lo8 & 0x03u)
                    | ((lo8 & 0x0Cu) << 6)
                    | ((lo8 & 0x30u) << 12)
                    | ((lo8 & 0xC0u) << 18);
    unsigned int h4 = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(l4 | h4);
}

__device__ __forceinline__ void m8_q3_unpack_sb32(
    unsigned int lo_e, unsigned int lo_o, unsigned int hi32, int out_w[8]
) {
    out_w[0] = m8_q3_unpack4((lo_e >>  0) & 0xFFu, (hi32 >>  0) & 0xFu);
    out_w[1] = m8_q3_unpack4((lo_o >>  0) & 0xFFu, (hi32 >> 16) & 0xFu);
    out_w[2] = m8_q3_unpack4((lo_e >>  8) & 0xFFu, (hi32 >>  4) & 0xFu);
    out_w[3] = m8_q3_unpack4((lo_o >>  8) & 0xFFu, (hi32 >> 20) & 0xFu);
    out_w[4] = m8_q3_unpack4((lo_e >> 16) & 0xFFu, (hi32 >>  8) & 0xFu);
    out_w[5] = m8_q3_unpack4((lo_o >> 16) & 0xFFu, (hi32 >> 24) & 0xFu);
    out_w[6] = m8_q3_unpack4((lo_e >> 24) & 0xFFu, (hi32 >> 12) & 0xFu);
    out_w[7] = m8_q3_unpack4((lo_o >> 24) & 0xFFu, (hi32 >> 28) & 0xFu);
}

__device__ __forceinline__ int m8_q3_dot_smem(const int w[8], const BlockQ8_1* bq) {
    int dot = 0;
    dot = m8_dp4a(w[0], bq->qs[0], dot);
    dot = m8_dp4a(w[1], bq->qs[1], dot);
    dot = m8_dp4a(w[2], bq->qs[2], dot);
    dot = m8_dp4a(w[3], bq->qs[3], dot);
    dot = m8_dp4a(w[4], bq->qs[4], dot);
    dot = m8_dp4a(w[5], bq->qs[5], dot);
    dot = m8_dp4a(w[6], bq->qs[6], dot);
    dot = m8_dp4a(w[7], bq->qs[7], dot);
    return dot;
}

// ============================================================================
// 1. Q4_1 K-Tiled SMEM (4.6 KB!) + 2-Half-Warp-per-Row (ONLY 4 acc/thread!)
//    Grid: ((N+7)/8,), Block: (256,) -> 8 warps = 8 rows/CTA!
//    Inside each warp: lanes 0..15 compute t=0..3, lanes 16..31 compute t=4..7
//    over K-Tile = 512 (16 Group-32s)! Works for ALL K=3072, 6144, 10752, 15360!
// ============================================================================
template <int ADD_RES>
__device__ __forceinline__ void q4_1_gemv_t8_tiled_impl(
    const unsigned char* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..7 -> 8 rows/CTA
    int lane = tid & 31;
    int t_half = lane >> 4;   // 0 -> t=0..3, 1 -> t=4..7
    int hlane = lane & 15;    // 0..15 -> 16 Group-32s per tile (512 elems!)
    int row = blockIdx.x * 8 + warp_id;
    int n_g32 = K >> 5;

    // 8 tokens * 16 Group-32s * 36 B = 4,608 B SMEM (6+ CTAs/SM!)
    __shared__ BlockQ8_1 s_x[8][16];

    const uint4* row_q4 = (const uint4*)(w_q4 + (long long)row * (long long)n_g32 * 16);
    const unsigned short* row_sc = w_sc + (long long)row * n_g32;
    const unsigned short* row_mn = w_mn + (long long)row * n_g32;

    int t_base = t_half * 4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g_tile = 0; g_tile < n_g32; g_tile += 16) {
        int tile_g = min(16, n_g32 - g_tile);
        // Cooperative load of up to 128 BlockQ8_1 blocks (1 block per 2 threads!)
        if (tid < T * 16) {
            int ti = tid >> 4;
            int gi = tid & 15;
            if (gi < tile_g) s_x[ti][gi] = x_q8[(long long)ti * n_g32 + g_tile + gi];
        }
        __syncthreads();

        if (row < N && hlane < tile_g && t_base < T) {
            int g = g_tile + hlane;
            uint4 v = __ldg(row_q4 + g);
            float s = m8_f16_to_f32(__ldg(row_sc + g));
            float m = m8_f16_to_f32(__ldg(row_mn + g));
            acc0 += m8_q4_1_dot_smem(v, s, m, &s_x[t_base + 0][hlane]);
            if (t_base + 1 < T) acc1 += m8_q4_1_dot_smem(v, s, m, &s_x[t_base + 1][hlane]);
            if (t_base + 2 < T) acc2 += m8_q4_1_dot_smem(v, s, m, &s_x[t_base + 2][hlane]);
            if (t_base + 3 < T) acc3 += m8_q4_1_dot_smem(v, s, m, &s_x[t_base + 3][hlane]);
        }
        __syncthreads();
    }

    if (row < N) {
        acc0 = m8_halfwarp_sum_down(acc0);
        acc1 = m8_halfwarp_sum_down(acc1);
        acc2 = m8_halfwarp_sum_down(acc2);
        acc3 = m8_halfwarp_sum_down(acc3);
        if (hlane == 0) {
            if (t_base + 0 < T) {
                long long idx = (long long)(t_base + 0) * N + row;
                out_bf16[idx] = f32_to_bf16(ADD_RES ? (acc0 + bf16_to_f32(out_bf16[idx])) : acc0);
            }
            if (t_base + 1 < T) {
                long long idx = (long long)(t_base + 1) * N + row;
                out_bf16[idx] = f32_to_bf16(ADD_RES ? (acc1 + bf16_to_f32(out_bf16[idx])) : acc1);
            }
            if (t_base + 2 < T) {
                long long idx = (long long)(t_base + 2) * N + row;
                out_bf16[idx] = f32_to_bf16(ADD_RES ? (acc2 + bf16_to_f32(out_bf16[idx])) : acc2);
            }
            if (t_base + 3 < T) {
                long long idx = (long long)(t_base + 3) * N + row;
                out_bf16[idx] = f32_to_bf16(ADD_RES ? (acc3 + bf16_to_f32(out_bf16[idx])) : acc3);
            }
        }
    }
}

extern "C" __global__ void q4_1_gemv_t8_tiled_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16, int N, int K, int T
) { q4_1_gemv_t8_tiled_impl<0>(w_q4, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

extern "C" __global__ void q4_1_gemv_add_res_t8_tiled_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ res_bf16, int N, int K, int T
) { q4_1_gemv_t8_tiled_impl<1>(w_q4, w_sc, w_mn, x_q8, res_bf16, N, K, T); }

// 1B. Q4_1 Fused QKV K-Tiled SMEM (4.6 KB) + 4 acc/thread!
extern "C" __global__ void q4_1_fused_qkv_t8_tiled_kernel(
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
    int t_half = lane >> 4;
    int hlane = lane & 15;
    int g_row = blockIdx.x * 8 + warp_id;
    int total_rows = q_dim + 2 * kv_dim;
    int n_g32 = K >> 5;

    const unsigned char* w_q4 = wq_q4;
    const unsigned short* w_sc = wq_sc;
    const unsigned short* w_mn = wq_mn;
    unsigned short* dst = q_out;
    int local_row = 0, dst_stride = q_dim;
    if (g_row < q_dim) {
        local_row = g_row;
    } else if (g_row < q_dim + kv_dim) {
        w_q4 = wk_q4; w_sc = wk_sc; w_mn = wk_mn; dst = k_out; local_row = g_row - q_dim; dst_stride = kv_dim;
    } else if (g_row < total_rows) {
        w_q4 = wv_q4; w_sc = wv_sc; w_mn = wv_mn; dst = v_out; local_row = g_row - q_dim - kv_dim; dst_stride = kv_dim;
    }

    __shared__ BlockQ8_1 s_x[8][16];
    const uint4* row_q4 = (const uint4*)(w_q4 + (long long)local_row * (long long)n_g32 * 16);
    const unsigned short* row_sc = w_sc + (long long)local_row * n_g32;
    const unsigned short* row_mn = w_mn + (long long)local_row * n_g32;

    int t_base = t_half * 4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g_tile = 0; g_tile < n_g32; g_tile += 16) {
        int tile_g = min(16, n_g32 - g_tile);
        if (tid < T * 16) {
            int ti = tid >> 4;
            int gi = tid & 15;
            if (gi < tile_g) s_x[ti][gi] = x_q8[(long long)ti * n_g32 + g_tile + gi];
        }
        __syncthreads();

        if (g_row < total_rows && hlane < tile_g && t_base < T) {
            int g = g_tile + hlane;
            uint4 v = __ldg(row_q4 + g);
            float s = m8_f16_to_f32(__ldg(row_sc + g));
            float m = m8_f16_to_f32(__ldg(row_mn + g));
            acc0 += m8_q4_1_dot_smem(v, s, m, &s_x[t_base + 0][hlane]);
            if (t_base + 1 < T) acc1 += m8_q4_1_dot_smem(v, s, m, &s_x[t_base + 1][hlane]);
            if (t_base + 2 < T) acc2 += m8_q4_1_dot_smem(v, s, m, &s_x[t_base + 2][hlane]);
            if (t_base + 3 < T) acc3 += m8_q4_1_dot_smem(v, s, m, &s_x[t_base + 3][hlane]);
        }
        __syncthreads();
    }

    if (g_row < total_rows) {
        acc0 = m8_halfwarp_sum_down(acc0);
        acc1 = m8_halfwarp_sum_down(acc1);
        acc2 = m8_halfwarp_sum_down(acc2);
        acc3 = m8_halfwarp_sum_down(acc3);
        if (hlane == 0) {
            if (t_base + 0 < T) dst[(long long)(t_base + 0) * dst_stride + local_row] = f32_to_bf16(acc0);
            if (t_base + 1 < T) dst[(long long)(t_base + 1) * dst_stride + local_row] = f32_to_bf16(acc1);
            if (t_base + 2 < T) dst[(long long)(t_base + 2) * dst_stride + local_row] = f32_to_bf16(acc2);
            if (t_base + 3 < T) dst[(long long)(t_base + 3) * dst_stride + local_row] = f32_to_bf16(acc3);
        }
    }
}

// 1C. Q4_1 Fused Gate+Up+SwiGLU+Q8_1 K-Tiled SMEM (5.6 KB total!) + 4 acc/thread!
//     Grid: (N/32,), Block: (256,) -> 8 warps * 4 rows = 32 rows/CTA
extern "C" __global__ void q4_1_fused_gate_up_swiglu_q8_1_t8_tiled_kernel(
    const unsigned char* __restrict__ wg_q4, const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_q4, const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_q8,
    int N, int K, int T
) {
    int grp_out = blockIdx.x;
    int row_base = grp_out * 32;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int t_half = lane >> 4;
    int hlane = lane & 15;
    int t_base = t_half * 4;
    int n_g32 = K >> 5;
    int n_out_grps = N >> 5;

    __shared__ BlockQ8_1 s_x[8][16];   // 4,608 B
    __shared__ float sm_act[8][32];    // 1,024 B (total 5.6 KB -> 6 CTAs/SM!)

    for (int r = 0; r < 4; ++r) {
        int local_r = warp_id * 4 + r;
        int row = row_base + local_r;
        const uint4* rg_q4 = (const uint4*)(wg_q4 + (long long)row * (long long)n_g32 * 16);
        const uint4* ru_q4 = (const uint4*)(wu_q4 + (long long)row * (long long)n_g32 * 16);
        const unsigned short* rg_sc = wg_sc + (long long)row * n_g32;
        const unsigned short* rg_mn = wg_mn + (long long)row * n_g32;
        const unsigned short* ru_sc = wu_sc + (long long)row * n_g32;
        const unsigned short* ru_mn = wu_mn + (long long)row * n_g32;

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        for (int g_tile = 0; g_tile < n_g32; g_tile += 16) {
            int tile_g = min(16, n_g32 - g_tile);
            if (tid < T * 16) {
                int ti = tid >> 4;
                int gi = tid & 15;
                if (gi < tile_g) s_x[ti][gi] = x_q8[(long long)ti * n_g32 + g_tile + gi];
            }
            __syncthreads();

            if (hlane < tile_g && t_base < T) {
                int g = g_tile + hlane;
                uint4 vg = __ldg(rg_q4 + g);
                float sg = m8_f16_to_f32(__ldg(rg_sc + g));
                float mg = m8_f16_to_f32(__ldg(rg_mn + g));
                ag0 += m8_q4_1_dot_smem(vg, sg, mg, &s_x[t_base + 0][hlane]);
                if (t_base + 1 < T) ag1 += m8_q4_1_dot_smem(vg, sg, mg, &s_x[t_base + 1][hlane]);
                if (t_base + 2 < T) ag2 += m8_q4_1_dot_smem(vg, sg, mg, &s_x[t_base + 2][hlane]);
                if (t_base + 3 < T) ag3 += m8_q4_1_dot_smem(vg, sg, mg, &s_x[t_base + 3][hlane]);

                uint4 vu = __ldg(ru_q4 + g);
                float su = m8_f16_to_f32(__ldg(ru_sc + g));
                float mu = m8_f16_to_f32(__ldg(ru_mn + g));
                au0 += m8_q4_1_dot_smem(vu, su, mu, &s_x[t_base + 0][hlane]);
                if (t_base + 1 < T) au1 += m8_q4_1_dot_smem(vu, su, mu, &s_x[t_base + 1][hlane]);
                if (t_base + 2 < T) au2 += m8_q4_1_dot_smem(vu, su, mu, &s_x[t_base + 2][hlane]);
                if (t_base + 3 < T) au3 += m8_q4_1_dot_smem(vu, su, mu, &s_x[t_base + 3][hlane]);
            }
            __syncthreads();
        }

        float gv0 = m8_halfwarp_sum_down(ag0), uv0 = m8_halfwarp_sum_down(au0);
        float gv1 = m8_halfwarp_sum_down(ag1), uv1 = m8_halfwarp_sum_down(au1);
        float gv2 = m8_halfwarp_sum_down(ag2), uv2 = m8_halfwarp_sum_down(au2);
        float gv3 = m8_halfwarp_sum_down(ag3), uv3 = m8_halfwarp_sum_down(au3);
        if (hlane == 0) {
            if (t_base + 0 < T) sm_act[t_base + 0][local_r] = m8_silu(gv0) * uv0;
            if (t_base + 1 < T) sm_act[t_base + 1][local_r] = m8_silu(gv1) * uv1;
            if (t_base + 2 < T) sm_act[t_base + 2][local_r] = m8_silu(gv2) * uv2;
            if (t_base + 3 < T) sm_act[t_base + 3][local_r] = m8_silu(gv3) * uv3;
        }
    }
    __syncthreads();

    if (warp_id < T) {
        m8_warp_quantize_q8_1(sm_act[warp_id][lane], lane, out_q8 + (long long)warp_id * n_out_grps + grp_out);
    }
}

// ============================================================================
// 2. Q3_1 Group-64 K-Tiled SMEM (9.2 KB!) + 2-Half-Warp-per-Row (4 acc/thread!)
//    K-Tile = 1024 (16 Group-64s = 32 Group-32s -> 8*32*36 = 9,216 B SMEM!)
//    Grid: ((N+7)/8,), Block: (256,) -> 8 warps = 8 rows/CTA!
//    Inside each warp: lanes 0..15 = t=0..3, lanes 16..31 = t=4..7
// ============================================================================
template <int ADD_RES>
__device__ __forceinline__ void q3_1_g64_gemv_t8_tiled_impl(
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
    int t_half = lane >> 4;
    int hlane = lane & 15;
    int t_base = t_half * 4;
    int row = blockIdx.x * 8 + warp_id;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;

    // 8 tokens * 32 Group-32s * 36 B = 9,216 B SMEM (6 CTAs/SM!)
    __shared__ BlockQ8_1 s_x[8][32];

    const uint4* r_lo = (const uint4*)(w_lo2 + (long long)row * (long long)n_g64 * 16);
    const uint2* r_hi = (const uint2*)(w_hi1 + (long long)row * (long long)n_g64 * 8);
    const unsigned short* r_sc = w_sc + (long long)row * n_g64;
    const unsigned short* r_mn = w_mn + (long long)row * n_g64;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g_tile = 0; g_tile < n_g64; g_tile += 16) {
        int tile_g64 = min(16, n_g64 - g_tile);
        int tile_g32 = tile_g64 << 1;
        int g32_base = g_tile << 1;
        // 256 threads load up to 8 * 32 = 256 BlockQ8_1 blocks in 1 shot!
        int ti = tid >> 5;
        int gi = tid & 31;
        if (ti < T && gi < tile_g32) {
            s_x[ti][gi] = x_q8[(long long)ti * n_g32 + g32_base + gi];
        }
        __syncthreads();

        if (row < N && hlane < tile_g64 && t_base < T) {
            int g = g_tile + hlane;
            uint4 vlo = __ldg(r_lo + g);
            uint2 vhi = __ldg(r_hi + g);
            float s = m8_f16_to_f32(__ldg(r_sc + g));
            float m = m8_f16_to_f32(__ldg(r_mn + g));
            int w[8];
            int g0 = hlane << 1;

            m8_q3_unpack_sb32(vlo.x, vlo.y, vhi.x, w);
            {
                const BlockQ8_1* b0 = &s_x[t_base + 0][g0];
                acc0 += fmaf(s * m8_f16_to_f32(b0->d_f16), (float)m8_q3_dot_smem(w, b0), m * m8_f16_to_f32(b0->s_f16));
                if (t_base + 1 < T) {
                    const BlockQ8_1* b1 = &s_x[t_base + 1][g0];
                    acc1 += fmaf(s * m8_f16_to_f32(b1->d_f16), (float)m8_q3_dot_smem(w, b1), m * m8_f16_to_f32(b1->s_f16));
                }
                if (t_base + 2 < T) {
                    const BlockQ8_1* b2 = &s_x[t_base + 2][g0];
                    acc2 += fmaf(s * m8_f16_to_f32(b2->d_f16), (float)m8_q3_dot_smem(w, b2), m * m8_f16_to_f32(b2->s_f16));
                }
                if (t_base + 3 < T) {
                    const BlockQ8_1* b3 = &s_x[t_base + 3][g0];
                    acc3 += fmaf(s * m8_f16_to_f32(b3->d_f16), (float)m8_q3_dot_smem(w, b3), m * m8_f16_to_f32(b3->s_f16));
                }
            }

            m8_q3_unpack_sb32(vlo.z, vlo.w, vhi.y, w);
            {
                const BlockQ8_1* b0 = &s_x[t_base + 0][g0 + 1];
                acc0 += fmaf(s * m8_f16_to_f32(b0->d_f16), (float)m8_q3_dot_smem(w, b0), m * m8_f16_to_f32(b0->s_f16));
                if (t_base + 1 < T) {
                    const BlockQ8_1* b1 = &s_x[t_base + 1][g0 + 1];
                    acc1 += fmaf(s * m8_f16_to_f32(b1->d_f16), (float)m8_q3_dot_smem(w, b1), m * m8_f16_to_f32(b1->s_f16));
                }
                if (t_base + 2 < T) {
                    const BlockQ8_1* b2 = &s_x[t_base + 2][g0 + 1];
                    acc2 += fmaf(s * m8_f16_to_f32(b2->d_f16), (float)m8_q3_dot_smem(w, b2), m * m8_f16_to_f32(b2->s_f16));
                }
                if (t_base + 3 < T) {
                    const BlockQ8_1* b3 = &s_x[t_base + 3][g0 + 1];
                    acc3 += fmaf(s * m8_f16_to_f32(b3->d_f16), (float)m8_q3_dot_smem(w, b3), m * m8_f16_to_f32(b3->s_f16));
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        acc0 = m8_halfwarp_sum_down(acc0);
        acc1 = m8_halfwarp_sum_down(acc1);
        acc2 = m8_halfwarp_sum_down(acc2);
        acc3 = m8_halfwarp_sum_down(acc3);
        if (hlane == 0) {
            if (t_base + 0 < T) {
                long long idx = (long long)(t_base + 0) * N + row;
                out_bf16[idx] = f32_to_bf16(ADD_RES ? (acc0 + bf16_to_f32(out_bf16[idx])) : acc0);
            }
            if (t_base + 1 < T) {
                long long idx = (long long)(t_base + 1) * N + row;
                out_bf16[idx] = f32_to_bf16(ADD_RES ? (acc1 + bf16_to_f32(out_bf16[idx])) : acc1);
            }
            if (t_base + 2 < T) {
                long long idx = (long long)(t_base + 2) * N + row;
                out_bf16[idx] = f32_to_bf16(ADD_RES ? (acc2 + bf16_to_f32(out_bf16[idx])) : acc2);
            }
            if (t_base + 3 < T) {
                long long idx = (long long)(t_base + 3) * N + row;
                out_bf16[idx] = f32_to_bf16(ADD_RES ? (acc3 + bf16_to_f32(out_bf16[idx])) : acc3);
            }
        }
    }
}

extern "C" __global__ void q3_1_g64_gemv_t8_tiled_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16, int N, int K, int T
) { q3_1_g64_gemv_t8_tiled_impl<0>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

extern "C" __global__ void q3_1_g64_gemv_add_res_t8_tiled_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ res_bf16, int N, int K, int T
) { q3_1_g64_gemv_t8_tiled_impl<1>(w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, N, K, T); }

// 2B. Q3_1 Group-64 Fused QKV K-Tiled SMEM (9.2 KB) + 4 acc/thread!
extern "C" __global__ void q3_1_g64_fused_qkv_t8_tiled_kernel(
    const unsigned char* __restrict__ wq_lo2, const unsigned char* __restrict__ wq_hi1,
    const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_lo2, const unsigned char* __restrict__ wk_hi1,
    const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_lo2, const unsigned char* __restrict__ wv_hi1,
    const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int t_half = lane >> 4;
    int hlane = lane & 15;
    int t_base = t_half * 4;
    int g_row = blockIdx.x * 8 + warp_id;
    int total_rows = q_dim + 2 * kv_dim;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;

    const unsigned char* w_lo2 = wq_lo2;
    const unsigned char* w_hi1 = wq_hi1;
    const unsigned short* w_sc = wq_sc;
    const unsigned short* w_mn = wq_mn;
    unsigned short* dst = q_out;
    int local_row = 0, dst_stride = q_dim;
    if (g_row < q_dim) {
        local_row = g_row;
    } else if (g_row < q_dim + kv_dim) {
        w_lo2 = wk_lo2; w_hi1 = wk_hi1; w_sc = wk_sc; w_mn = wk_mn; dst = k_out; local_row = g_row - q_dim; dst_stride = kv_dim;
    } else if (g_row < total_rows) {
        w_lo2 = wv_lo2; w_hi1 = wv_hi1; w_sc = wv_sc; w_mn = wv_mn; dst = v_out; local_row = g_row - q_dim - kv_dim; dst_stride = kv_dim;
    }

    __shared__ BlockQ8_1 s_x[8][32];
    const uint4* r_lo = (const uint4*)(w_lo2 + (long long)local_row * (long long)n_g64 * 16);
    const uint2* r_hi = (const uint2*)(w_hi1 + (long long)local_row * (long long)n_g64 * 8);
    const unsigned short* r_sc = w_sc + (long long)local_row * n_g64;
    const unsigned short* r_mn = w_mn + (long long)local_row * n_g64;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g_tile = 0; g_tile < n_g64; g_tile += 16) {
        int tile_g64 = min(16, n_g64 - g_tile);
        int tile_g32 = tile_g64 << 1;
        int g32_base = g_tile << 1;
        int ti = tid >> 5;
        int gi = tid & 31;
        if (ti < T && gi < tile_g32) {
            s_x[ti][gi] = x_q8[(long long)ti * n_g32 + g32_base + gi];
        }
        __syncthreads();

        if (g_row < total_rows && hlane < tile_g64 && t_base < T) {
            int g = g_tile + hlane;
            uint4 vlo = __ldg(r_lo + g);
            uint2 vhi = __ldg(r_hi + g);
            float s = m8_f16_to_f32(__ldg(r_sc + g));
            float m = m8_f16_to_f32(__ldg(r_mn + g));
            int w[8];
            int g0 = hlane << 1;

            m8_q3_unpack_sb32(vlo.x, vlo.y, vhi.x, w);
            {
                const BlockQ8_1* b0 = &s_x[t_base + 0][g0];
                acc0 += fmaf(s * m8_f16_to_f32(b0->d_f16), (float)m8_q3_dot_smem(w, b0), m * m8_f16_to_f32(b0->s_f16));
                if (t_base + 1 < T) {
                    const BlockQ8_1* b1 = &s_x[t_base + 1][g0];
                    acc1 += fmaf(s * m8_f16_to_f32(b1->d_f16), (float)m8_q3_dot_smem(w, b1), m * m8_f16_to_f32(b1->s_f16));
                }
                if (t_base + 2 < T) {
                    const BlockQ8_1* b2 = &s_x[t_base + 2][g0];
                    acc2 += fmaf(s * m8_f16_to_f32(b2->d_f16), (float)m8_q3_dot_smem(w, b2), m * m8_f16_to_f32(b2->s_f16));
                }
                if (t_base + 3 < T) {
                    const BlockQ8_1* b3 = &s_x[t_base + 3][g0];
                    acc3 += fmaf(s * m8_f16_to_f32(b3->d_f16), (float)m8_q3_dot_smem(w, b3), m * m8_f16_to_f32(b3->s_f16));
                }
            }

            m8_q3_unpack_sb32(vlo.z, vlo.w, vhi.y, w);
            {
                const BlockQ8_1* b0 = &s_x[t_base + 0][g0 + 1];
                acc0 += fmaf(s * m8_f16_to_f32(b0->d_f16), (float)m8_q3_dot_smem(w, b0), m * m8_f16_to_f32(b0->s_f16));
                if (t_base + 1 < T) {
                    const BlockQ8_1* b1 = &s_x[t_base + 1][g0 + 1];
                    acc1 += fmaf(s * m8_f16_to_f32(b1->d_f16), (float)m8_q3_dot_smem(w, b1), m * m8_f16_to_f32(b1->s_f16));
                }
                if (t_base + 2 < T) {
                    const BlockQ8_1* b2 = &s_x[t_base + 2][g0 + 1];
                    acc2 += fmaf(s * m8_f16_to_f32(b2->d_f16), (float)m8_q3_dot_smem(w, b2), m * m8_f16_to_f32(b2->s_f16));
                }
                if (t_base + 3 < T) {
                    const BlockQ8_1* b3 = &s_x[t_base + 3][g0 + 1];
                    acc3 += fmaf(s * m8_f16_to_f32(b3->d_f16), (float)m8_q3_dot_smem(w, b3), m * m8_f16_to_f32(b3->s_f16));
                }
            }
        }
        __syncthreads();
    }

    if (g_row < total_rows) {
        acc0 = m8_halfwarp_sum_down(acc0);
        acc1 = m8_halfwarp_sum_down(acc1);
        acc2 = m8_halfwarp_sum_down(acc2);
        acc3 = m8_halfwarp_sum_down(acc3);
        if (hlane == 0) {
            if (t_base + 0 < T) dst[(long long)(t_base + 0) * dst_stride + local_row] = f32_to_bf16(acc0);
            if (t_base + 1 < T) dst[(long long)(t_base + 1) * dst_stride + local_row] = f32_to_bf16(acc1);
            if (t_base + 2 < T) dst[(long long)(t_base + 2) * dst_stride + local_row] = f32_to_bf16(acc2);
            if (t_base + 3 < T) dst[(long long)(t_base + 3) * dst_stride + local_row] = f32_to_bf16(acc3);
        }
    }
}

// 2C. Q3_1 Group-64 Fused Gate+Up+SwiGLU+Q8_1 K-Tiled SMEM (10.2 KB!) + 4 acc/thread!
//     Grid: (N/32,), Block: (256,) -> 8 warps * 4 rows = 32 rows/CTA
extern "C" __global__ void q3_1_g64_fused_gate_up_swiglu_q8_1_t8_tiled_kernel(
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
    int t_half = lane >> 4;
    int hlane = lane & 15;
    int t_base = t_half * 4;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_out_grps = N >> 5;

    __shared__ BlockQ8_1 s_x[8][32];   // 9,216 B
    __shared__ float sm_act[8][32];    // 1,024 B (total 10.2 KB -> 6 CTAs/SM!)

    for (int r = 0; r < 4; ++r) {
        int local_r = warp_id * 4 + r;
        int row = row_base + local_r;
        const uint4* rg_lo = (const uint4*)(wg_lo2 + (long long)row * (long long)n_g64 * 16);
        const uint2* rg_hi = (const uint2*)(wg_hi1 + (long long)row * (long long)n_g64 * 8);
        const unsigned short* rg_sc = wg_sc + (long long)row * n_g64;
        const unsigned short* rg_mn = wg_mn + (long long)row * n_g64;

        const uint4* ru_lo = (const uint4*)(wu_lo2 + (long long)row * (long long)n_g64 * 16);
        const uint2* ru_hi = (const uint2*)(wu_hi1 + (long long)row * (long long)n_g64 * 8);
        const unsigned short* ru_sc = wu_sc + (long long)row * n_g64;
        const unsigned short* ru_mn = wu_mn + (long long)row * n_g64;

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        for (int g_tile = 0; g_tile < n_g64; g_tile += 16) {
            int tile_g64 = min(16, n_g64 - g_tile);
            int tile_g32 = tile_g64 << 1;
            int g32_base = g_tile << 1;
            int ti = tid >> 5;
            int gi = tid & 31;
            if (ti < T && gi < tile_g32) {
                s_x[ti][gi] = x_q8[(long long)ti * n_g32 + g32_base + gi];
            }
            __syncthreads();

            if (hlane < tile_g64 && t_base < T) {
                int g = g_tile + hlane;
                int g0 = hlane << 1;
                int w[8];

                // Gate
                {
                    uint4 glo = __ldg(rg_lo + g);
                    uint2 ghi = __ldg(rg_hi + g);
                    float sg = m8_f16_to_f32(__ldg(rg_sc + g));
                    float mg = m8_f16_to_f32(__ldg(rg_mn + g));
                    m8_q3_unpack_sb32(glo.x, glo.y, ghi.x, w);
                    const BlockQ8_1* b0 = &s_x[t_base + 0][g0];
                    ag0 += fmaf(sg * m8_f16_to_f32(b0->d_f16), (float)m8_q3_dot_smem(w, b0), mg * m8_f16_to_f32(b0->s_f16));
                    if (t_base + 1 < T) {
                        const BlockQ8_1* b1 = &s_x[t_base + 1][g0];
                        ag1 += fmaf(sg * m8_f16_to_f32(b1->d_f16), (float)m8_q3_dot_smem(w, b1), mg * m8_f16_to_f32(b1->s_f16));
                    }
                    if (t_base + 2 < T) {
                        const BlockQ8_1* b2 = &s_x[t_base + 2][g0];
                        ag2 += fmaf(sg * m8_f16_to_f32(b2->d_f16), (float)m8_q3_dot_smem(w, b2), mg * m8_f16_to_f32(b2->s_f16));
                    }
                    if (t_base + 3 < T) {
                        const BlockQ8_1* b3 = &s_x[t_base + 3][g0];
                        ag3 += fmaf(sg * m8_f16_to_f32(b3->d_f16), (float)m8_q3_dot_smem(w, b3), mg * m8_f16_to_f32(b3->s_f16));
                    }

                    m8_q3_unpack_sb32(glo.z, glo.w, ghi.y, w);
                    b0 = &s_x[t_base + 0][g0 + 1];
                    ag0 += fmaf(sg * m8_f16_to_f32(b0->d_f16), (float)m8_q3_dot_smem(w, b0), mg * m8_f16_to_f32(b0->s_f16));
                    if (t_base + 1 < T) {
                        const BlockQ8_1* b1 = &s_x[t_base + 1][g0 + 1];
                        ag1 += fmaf(sg * m8_f16_to_f32(b1->d_f16), (float)m8_q3_dot_smem(w, b1), mg * m8_f16_to_f32(b1->s_f16));
                    }
                    if (t_base + 2 < T) {
                        const BlockQ8_1* b2 = &s_x[t_base + 2][g0 + 1];
                        ag2 += fmaf(sg * m8_f16_to_f32(b2->d_f16), (float)m8_q3_dot_smem(w, b2), mg * m8_f16_to_f32(b2->s_f16));
                    }
                    if (t_base + 3 < T) {
                        const BlockQ8_1* b3 = &s_x[t_base + 3][g0 + 1];
                        ag3 += fmaf(sg * m8_f16_to_f32(b3->d_f16), (float)m8_q3_dot_smem(w, b3), mg * m8_f16_to_f32(b3->s_f16));
                    }
                }
                // Up
                {
                    uint4 ulo = __ldg(ru_lo + g);
                    uint2 uhi = __ldg(ru_hi + g);
                    float su = m8_f16_to_f32(__ldg(ru_sc + g));
                    float mu = m8_f16_to_f32(__ldg(ru_mn + g));
                    m8_q3_unpack_sb32(ulo.x, ulo.y, uhi.x, w);
                    const BlockQ8_1* b0 = &s_x[t_base + 0][g0];
                    au0 += fmaf(su * m8_f16_to_f32(b0->d_f16), (float)m8_q3_dot_smem(w, b0), mu * m8_f16_to_f32(b0->s_f16));
                    if (t_base + 1 < T) {
                        const BlockQ8_1* b1 = &s_x[t_base + 1][g0];
                        au1 += fmaf(su * m8_f16_to_f32(b1->d_f16), (float)m8_q3_dot_smem(w, b1), mu * m8_f16_to_f32(b1->s_f16));
                    }
                    if (t_base + 2 < T) {
                        const BlockQ8_1* b2 = &s_x[t_base + 2][g0];
                        au2 += fmaf(su * m8_f16_to_f32(b2->d_f16), (float)m8_q3_dot_smem(w, b2), mu * m8_f16_to_f32(b2->s_f16));
                    }
                    if (t_base + 3 < T) {
                        const BlockQ8_1* b3 = &s_x[t_base + 3][g0];
                        au3 += fmaf(su * m8_f16_to_f32(b3->d_f16), (float)m8_q3_dot_smem(w, b3), mu * m8_f16_to_f32(b3->s_f16));
                    }

                    m8_q3_unpack_sb32(ulo.z, ulo.w, uhi.y, w);
                    b0 = &s_x[t_base + 0][g0 + 1];
                    au0 += fmaf(su * m8_f16_to_f32(b0->d_f16), (float)m8_q3_dot_smem(w, b0), mu * m8_f16_to_f32(b0->s_f16));
                    if (t_base + 1 < T) {
                        const BlockQ8_1* b1 = &s_x[t_base + 1][g0 + 1];
                        au1 += fmaf(su * m8_f16_to_f32(b1->d_f16), (float)m8_q3_dot_smem(w, b1), mu * m8_f16_to_f32(b1->s_f16));
                    }
                    if (t_base + 2 < T) {
                        const BlockQ8_1* b2 = &s_x[t_base + 2][g0 + 1];
                        au2 += fmaf(su * m8_f16_to_f32(b2->d_f16), (float)m8_q3_dot_smem(w, b2), mu * m8_f16_to_f32(b2->s_f16));
                    }
                    if (t_base + 3 < T) {
                        const BlockQ8_1* b3 = &s_x[t_base + 3][g0 + 1];
                        au3 += fmaf(su * m8_f16_to_f32(b3->d_f16), (float)m8_q3_dot_smem(w, b3), mu * m8_f16_to_f32(b3->s_f16));
                    }
                }
            }
            __syncthreads();
        }

        float gv0 = m8_halfwarp_sum_down(ag0), uv0 = m8_halfwarp_sum_down(au0);
        float gv1 = m8_halfwarp_sum_down(ag1), uv1 = m8_halfwarp_sum_down(au1);
        float gv2 = m8_halfwarp_sum_down(ag2), uv2 = m8_halfwarp_sum_down(au2);
        float gv3 = m8_halfwarp_sum_down(ag3), uv3 = m8_halfwarp_sum_down(au3);
        if (hlane == 0) {
            if (t_base + 0 < T) sm_act[t_base + 0][local_r] = m8_silu(gv0) * uv0;
            if (t_base + 1 < T) sm_act[t_base + 1][local_r] = m8_silu(gv1) * uv1;
            if (t_base + 2 < T) sm_act[t_base + 2][local_r] = m8_silu(gv2) * uv2;
            if (t_base + 3 < T) sm_act[t_base + 3][local_r] = m8_silu(gv3) * uv3;
        }
    }
    __syncthreads();

    if (warp_id < T) {
        m8_warp_quantize_q8_1(sm_act[warp_id][lane], lane, out_q8 + (long long)warp_id * n_out_grps + grp_out);
    }
}

// ============================================================================
// 2D. NATIVE sm_86 INT8 TENSOR CORE (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
//     with 128-BYTE COALESCED uint4 WEIGHT STAGING IN SMEM (ZERO 8x cache amplification!)
//     Block=(128,) = 4 warps = 64 rows/CTA!
// ============================================================================
__device__ __forceinline__ void tc_load_x_tile_8(
    BlockQ8_1 s_x[8][8],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    if (tid < 64) {
        int ti = tid >> 3;   // 0..7
        int gi = tid & 7;    // 0..7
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

__device__ __forceinline__ void tc_load_x_tile_16(
    BlockQ8_1 s_x[8][16],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    int ti = tid >> 4;   // 0..7
    int gi = tid & 15;   // 0..15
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

// Warp-cooperative 128-byte ASYNC (cp.async.cg.shared.global) load of 16 rows x 8 Group-32 Q4_1 weights
__device__ __forceinline__ void tc_stage_q4_warp_async(
    unsigned int s_w[16][32],
    unsigned short s_sc[16][8],
    unsigned short s_mn[16][8],
    const unsigned char* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    int base_row, int N, int n_g32, int g_tile, int tile_g, int lane
) {
    int c8 = lane & 7;   // 0..7 -> 8 consecutive 16B transfers = 128B cache line!
    int r4 = lane >> 3;  // 0..3 -> 4 rows per iter
    #pragma unroll
    for (int rb = 0; rb < 16; rb += 4) {
        int r_loc = rb + r4;
        int row = min(base_row + r_loc, N - 1);
        if (c8 < tile_g) {
            int gk = g_tile + c8;
            cp_async_cg_16(&s_w[r_loc][c8 * 4], w_q4 + (long long)row * (long long)n_g32 * 16 + (long long)gk * 16);
        }
    }
    // 16B async copy of 8 x f16 scales & mins for all 16 rows (lanes 0..15 -> 1 row each!)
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

// Warp-cooperative 128-byte ASYNC (cp.async.cg 16B + cp.async.ca 8B) load of 16 rows x 8 Group-64 Q3_1 weights
__device__ __forceinline__ void tc_stage_q3_warp_async(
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
            cp_async_cg_16(&s_lo[r_loc][c8 * 4], w_lo2 + (long long)row * (long long)n_g64 * 16 + (long long)gk * 16);
            cp_async_ca_8(&s_hi[r_loc][c8 * 2],  w_hi1 + (long long)row * (long long)n_g64 * 8  + (long long)gk * 8);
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

// Q4_1 Tensor Core GEMV with 2-Stage Ampere cp.async Double-Buffered SMEM Pipeline (25.1 KB SMEM!)
// Grid: ((N + 63) / 64,), Block: (128,) -> 4 warps = 64 rows/CTA
template <int ADD_RES>
__device__ __forceinline__ void q4_1_gemv_tc_m16n8k32_impl(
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

    __shared__ BlockQ8_1 s_x[2][8][8];                     // 4,608 B
    __shared__ __align__(16) unsigned int s_w[2][4][16][32];   // 16,384 B
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8]; // 2,048 B
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8]; // 2,048 B

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    // Prologue: prefetch tile 0 into stage 0
    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        tc_load_x_tile_8(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        tc_stage_q4_warp_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, 0, tg0, lane);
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
            tc_load_x_tile_8(s_x[nxt], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            tc_stage_q4_warp_async(s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_q4, w_sc, w_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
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

                float sc0 = m8_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = m8_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = m8_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = m8_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                float dx0 = m8_f16_to_f32(s_x[cur][col0][gi].d_f16);
                float sx0 = m8_f16_to_f32(s_x[cur][col0][gi].s_f16);
                float dx1 = m8_f16_to_f32(s_x[cur][col1][gi].d_f16);
                float sx1 = m8_f16_to_f32(s_x[cur][col1][gi].s_f16);

                f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();
    }

    if (row0 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row0;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (f0 + bf16_to_f32(out_bf16[idx])) : f0);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row0;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (f1 + bf16_to_f32(out_bf16[idx])) : f1);
        }
    }
    if (row1 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row1;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (f2 + bf16_to_f32(out_bf16[idx])) : f2);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row1;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (f3 + bf16_to_f32(out_bf16[idx])) : f3);
        }
    }
}

extern "C" __global__ void q4_1_gemv_tc_t8_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16, int N, int K, int T
) { q4_1_gemv_tc_m16n8k32_impl<0>(w_q4, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

extern "C" __global__ void q4_1_gemv_add_res_tc_t8_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ res_bf16, int N, int K, int T
) { q4_1_gemv_tc_m16n8k32_impl<1>(w_q4, w_sc, w_mn, x_q8, res_bf16, N, K, T); }

// Q4_1 Fused QKV Tensor Core with 2-Stage cp.async Pipeline
extern "C" __global__ void q4_1_fused_qkv_tc_t8_kernel(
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

    int base_g_row = blockIdx.x * 64 + warp_id * 16;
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
    __shared__ __align__(16) unsigned int s_w[2][4][16][32];
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        tc_load_x_tile_8(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        tc_stage_q4_warp_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_q4, w_sc, w_mn, local_base, dst_stride, n_g32, 0, tg0, lane);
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
            tc_load_x_tile_8(s_x[nxt], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            tc_stage_q4_warp_async(s_w[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_q4, w_sc, w_mn, local_base, dst_stride, n_g32, ng_tile, ntile_g, lane);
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

                float sc0 = m8_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = m8_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = m8_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = m8_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);
                float dx0 = m8_f16_to_f32(s_x[cur][col0][gi].d_f16);
                float sx0 = m8_f16_to_f32(s_x[cur][col0][gi].s_f16);
                float dx1 = m8_f16_to_f32(s_x[cur][col1][gi].d_f16);
                float sx1 = m8_f16_to_f32(s_x[cur][col1][gi].s_f16);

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

// Q4_1 Fused Gate+Up+SwiGLU+Q8_1 Tensor Core with 2-Stage Gate/Up cp.async Pipeline (27.1 KB SMEM!)
extern "C" __global__ void q4_1_fused_gate_up_swiglu_q8_1_tc_t8_kernel(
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

    __shared__ BlockQ8_1 s_x[2][8][8];                     // 4,608 B
    __shared__ __align__(16) unsigned int s_w[2][4][16][32];   // 16,384 B (0=Gate, 1=Up)
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8]; // 2,048 B
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8]; // 2,048 B
    __shared__ float sm_act[8][64];                        // 2,048 B (total 27.1 KB)

    float fg0 = 0.0f, fg1 = 0.0f, fg2 = 0.0f, fg3 = 0.0f;
    float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g32);
        tc_load_x_tile_8(s_x[0], x_q8, tid, T, n_g32, 0, tg0);
        tc_stage_q4_warp_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_q4, wg_sc, wg_mn, base_row, N, n_g32, 0, tg0, lane);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cx = it & 1;
        int nx = cx ^ 1;
        int g_tile = it << 3;
        int tile_g = min(8, n_g32 - g_tile);

        // Prefetch Up(it) into stage 1 while waiting for Gate(it) in stage 0
        tc_stage_q4_warp_async(s_w[1][warp_id], s_sc[1][warp_id], s_mn[1][warp_id], wu_q4, wu_sc, wu_mn, base_row, N, n_g32, g_tile, tile_g, lane);
        cp_async_commit();
        cp_async_wait_1();
        __syncthreads();

        // Gate(it) MMAs from stage 0
        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g) {
                int off = gi * 4 + w_idx;
                unsigned int a0 = (s_w[0][warp_id][g][off]         >> sh) & 0x0F0F0F0Fu;
                unsigned int a1 = (s_w[0][warp_id][g + 8][off]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a2 = (s_w[0][warp_id][g][off + 2]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a3 = (s_w[0][warp_id][g + 8][off + 2] >> sh) & 0x0F0F0F0Fu;
                unsigned int b0 = (unsigned int)s_x[cx][g][gi].qs[t];
                unsigned int b1 = (unsigned int)s_x[cx][g][gi].qs[4 + t];
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                float sc0 = m8_f16_to_f32(s_sc[0][warp_id][g][gi]);
                float mn0 = m8_f16_to_f32(s_mn[0][warp_id][g][gi]);
                float sc1 = m8_f16_to_f32(s_sc[0][warp_id][g + 8][gi]);
                float mn1 = m8_f16_to_f32(s_mn[0][warp_id][g + 8][gi]);
                float dx0 = m8_f16_to_f32(s_x[cx][col0][gi].d_f16);
                float sx0 = m8_f16_to_f32(s_x[cx][col0][gi].s_f16);
                float dx1 = m8_f16_to_f32(s_x[cx][col1][gi].d_f16);
                float sx1 = m8_f16_to_f32(s_x[cx][col1][gi].s_f16);
                fg0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                fg1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                fg2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                fg3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();

        // Prefetch next Gate(it+1) into stage 0 + s_x[nx] while waiting for Up(it) in stage 1
        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g = min(8, n_g32 - ng_tile);
            tc_load_x_tile_8(s_x[nx], x_q8, tid, T, n_g32, ng_tile, ntile_g);
            tc_stage_q4_warp_async(s_w[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_q4, wg_sc, wg_mn, base_row, N, n_g32, ng_tile, ntile_g, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        // Up(it) MMAs from stage 1
        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g) {
                int off = gi * 4 + w_idx;
                unsigned int a0 = (s_w[1][warp_id][g][off]         >> sh) & 0x0F0F0F0Fu;
                unsigned int a1 = (s_w[1][warp_id][g + 8][off]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a2 = (s_w[1][warp_id][g][off + 2]     >> sh) & 0x0F0F0F0Fu;
                unsigned int a3 = (s_w[1][warp_id][g + 8][off + 2] >> sh) & 0x0F0F0F0Fu;
                unsigned int b0 = (unsigned int)s_x[cx][g][gi].qs[t];
                unsigned int b1 = (unsigned int)s_x[cx][g][gi].qs[4 + t];
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                float sc0 = m8_f16_to_f32(s_sc[1][warp_id][g][gi]);
                float mn0 = m8_f16_to_f32(s_mn[1][warp_id][g][gi]);
                float sc1 = m8_f16_to_f32(s_sc[1][warp_id][g + 8][gi]);
                float mn1 = m8_f16_to_f32(s_mn[1][warp_id][g + 8][gi]);
                float dx0 = m8_f16_to_f32(s_x[cx][col0][gi].d_f16);
                float sx0 = m8_f16_to_f32(s_x[cx][col0][gi].s_f16);
                float dx1 = m8_f16_to_f32(s_x[cx][col1][gi].d_f16);
                float sx1 = m8_f16_to_f32(s_x[cx][col1][gi].s_f16);
                fu0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                fu1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                fu2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                fu3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();
    }

    int r0 = base_row + g;
    int r1 = base_row + g + 8;
    sm_act[col0][local_base + g]     = (r0 < N && col0 < T) ? (m8_silu(fg0) * fu0) : 0.0f;
    sm_act[col1][local_base + g]     = (r0 < N && col1 < T) ? (m8_silu(fg1) * fu1) : 0.0f;
    sm_act[col0][local_base + g + 8] = (r1 < N && col0 < T) ? (m8_silu(fg2) * fu2) : 0.0f;
    sm_act[col1][local_base + g + 8] = (r1 < N && col1 < T) ? (m8_silu(fg3) * fu3) : 0.0f;
    __syncthreads();

    int base_grp = blockIdx.x * 2;
    for (int b = warp_id; b < T * 2; b += 4) {
        int ti = b >> 1;
        int gl = b & 1;
        int gg = base_grp + gl;
        if (gg < n_out_grps) {
            m8_warp_quantize_q8_1(sm_act[ti][gl * 32 + lane], lane, out_q8 + (long long)ti * n_out_grps + gg);
        }
    }
}

// Q3_1 Group-64 Helper: unpack 2 fragments (a_lo for qs[t], a_hi for qs[4+t]) for 1 sub-block of 32
__device__ __forceinline__ void tc_q3_unpack_pair(
    unsigned int lo_w, unsigned int hi32, int is_odd, int blk8,
    unsigned int &a_lo, unsigned int &a_hi
) {
    int lo_sh0 = blk8 * 8;
    int hi_sh0 = is_odd * 16 + blk8 * 4;
    a_lo = (unsigned int)m8_q3_unpack4((lo_w >> lo_sh0) & 0xFFu,        (hi32 >> hi_sh0) & 0xFu);
    a_hi = (unsigned int)m8_q3_unpack4((lo_w >> (lo_sh0 + 16)) & 0xFFu, (hi32 >> (hi_sh0 + 8)) & 0xFu);
}

// Q3_1 Group-64 Tensor Core GEMV with 2-Stage Ampere cp.async Pipeline (37.9 KB SMEM!)
// Grid: ((N + 63) / 64,), Block: (128,) -> 4 warps = 64 rows/CTA
template <int ADD_RES>
__device__ __forceinline__ void q3_1_g64_gemv_tc_m16n8k32_impl(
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
    int n_tiles = (n_g64 + 7) >> 3;

    __shared__ BlockQ8_1 s_x[2][8][16];                     // 9,216 B
    __shared__ __align__(16) unsigned int s_lo[2][4][16][32];   // 16,384 B
    __shared__ __align__(16) unsigned int s_hi[2][4][16][16];   // 8,192 B
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];  // 2,048 B
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];  // 2,048 B

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g64);
        tc_load_x_tile_16(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        tc_stage_q3_warp_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, 0, tg0, lane);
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
            tc_load_x_tile_16(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            tc_stage_q3_warp_async(s_lo[nxt][warp_id], s_hi[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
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
                float sc0 = m8_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = m8_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = m8_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = m8_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                {
                    unsigned int a0, a1, a2, a3;
                    tc_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + is_odd],     s_hi[cur][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    tc_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s0].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s0].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = m8_f16_to_f32(s_x[cur][col0][s0].d_f16);
                    float sx0 = m8_f16_to_f32(s_x[cur][col0][s0].s_f16);
                    float dx1 = m8_f16_to_f32(s_x[cur][col1][s0].d_f16);
                    float sx1 = m8_f16_to_f32(s_x[cur][col1][s0].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                {
                    unsigned int a0, a1, a2, a3;
                    tc_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    tc_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s0 + 1].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s0 + 1].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = m8_f16_to_f32(s_x[cur][col0][s0 + 1].d_f16);
                    float sx0 = m8_f16_to_f32(s_x[cur][col0][s0 + 1].s_f16);
                    float dx1 = m8_f16_to_f32(s_x[cur][col1][s0 + 1].d_f16);
                    float sx1 = m8_f16_to_f32(s_x[cur][col1][s0 + 1].s_f16);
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
        if (col0 < T) {
            long long idx = (long long)col0 * N + row0;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (f0 + bf16_to_f32(out_bf16[idx])) : f0);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row0;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (f1 + bf16_to_f32(out_bf16[idx])) : f1);
        }
    }
    if (row1 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row1;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (f2 + bf16_to_f32(out_bf16[idx])) : f2);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row1;
            out_bf16[idx] = f32_to_bf16(ADD_RES ? (f3 + bf16_to_f32(out_bf16[idx])) : f3);
        }
    }
}

extern "C" __global__ void q3_1_g64_gemv_tc_t8_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ out_bf16, int N, int K, int T
) { q3_1_g64_gemv_tc_m16n8k32_impl<0>(w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

extern "C" __global__ void q3_1_g64_gemv_add_res_tc_t8_kernel(
    const unsigned char* __restrict__ w_lo2, const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc, const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8, unsigned short* __restrict__ res_bf16, int N, int K, int T
) { q3_1_g64_gemv_tc_m16n8k32_impl<1>(w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, N, K, T); }

// Q3_1 Group-64 Fused QKV Tensor Core with 2-Stage cp.async Pipeline
extern "C" __global__ void q3_1_g64_fused_qkv_tc_t8_kernel(
    const unsigned char* __restrict__ wq_lo2, const unsigned char* __restrict__ wq_hi1,
    const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_lo2, const unsigned char* __restrict__ wk_hi1,
    const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_lo2, const unsigned char* __restrict__ wv_hi1,
    const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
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

    int base_g_row = blockIdx.x * 64 + warp_id * 16;
    int total_rows = q_dim + 2 * kv_dim;
    int n_g32 = K >> 5;
    int n_g64 = K >> 6;
    int n_tiles = (n_g64 + 7) >> 3;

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

    __shared__ BlockQ8_1 s_x[2][8][16];
    __shared__ __align__(16) unsigned int s_lo[2][4][16][32];
    __shared__ __align__(16) unsigned int s_hi[2][4][16][16];
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g64);
        tc_load_x_tile_16(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        tc_stage_q3_warp_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_lo2, w_hi1, w_sc, w_mn, local_base, dst_stride, n_g64, 0, tg0, lane);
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
            tc_load_x_tile_16(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            tc_stage_q3_warp_async(s_lo[nxt][warp_id], s_hi[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_lo2, w_hi1, w_sc, w_mn, local_base, dst_stride, n_g64, ng_tile, ntile_g64, lane);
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
                float sc0 = m8_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = m8_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = m8_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = m8_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                {
                    unsigned int a0, a1, a2, a3;
                    tc_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + is_odd],     s_hi[cur][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                    tc_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s0].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s0].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = m8_f16_to_f32(s_x[cur][col0][s0].d_f16);
                    float sx0 = m8_f16_to_f32(s_x[cur][col0][s0].s_f16);
                    float dx1 = m8_f16_to_f32(s_x[cur][col1][s0].d_f16);
                    float sx1 = m8_f16_to_f32(s_x[cur][col1][s0].s_f16);
                    f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                    f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                    f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                    f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                }
                {
                    unsigned int a0, a1, a2, a3;
                    tc_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                    tc_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                    unsigned int b0 = (unsigned int)s_x[cur][g][s0 + 1].qs[t];
                    unsigned int b1 = (unsigned int)s_x[cur][g][s0 + 1].qs[4 + t];
                    int d0, d1, d2, d3;
                    mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                    float dx0 = m8_f16_to_f32(s_x[cur][col0][s0 + 1].d_f16);
                    float sx0 = m8_f16_to_f32(s_x[cur][col0][s0 + 1].s_f16);
                    float dx1 = m8_f16_to_f32(s_x[cur][col1][s0 + 1].d_f16);
                    float sx1 = m8_f16_to_f32(s_x[cur][col1][s0 + 1].s_f16);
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

// Q3_1 Group-64 Fused Gate+Up+SwiGLU+Q8_1 Tensor Core with 2-Stage Gate/Up cp.async Pipeline (39.9 KB SMEM!)
extern "C" __global__ void q3_1_g64_fused_gate_up_swiglu_q8_1_tc_t8_kernel(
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
    int n_tiles = (n_g64 + 7) >> 3;
    int n_out_grps = N >> 5;

    __shared__ BlockQ8_1 s_x[2][8][16];                     // 9,216 B
    __shared__ __align__(16) unsigned int s_lo[2][4][16][32];   // 16,384 B (0=Gate, 1=Up)
    __shared__ __align__(16) unsigned int s_hi[2][4][16][16];   // 8,192 B
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];  // 2,048 B
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];  // 2,048 B
    __shared__ float sm_act[8][64];                         // 2,048 B (total 39.9 KB <= 48 KB!)

    float fg0 = 0.0f, fg1 = 0.0f, fg2 = 0.0f, fg3 = 0.0f;
    float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g64);
        tc_load_x_tile_16(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        tc_stage_q3_warp_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_lo2, wg_hi1, wg_sc, wg_mn, base_row, N, n_g64, 0, tg0, lane);
        cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        int cx = it & 1;
        int nx = cx ^ 1;
        int g_tile = it << 3;
        int tile_g64 = min(8, n_g64 - g_tile);

        // Prefetch Up(it) into stage 1 while waiting for Gate(it) in stage 0
        tc_stage_q3_warp_async(s_lo[1][warp_id], s_hi[1][warp_id], s_sc[1][warp_id], s_mn[1][warp_id], wu_lo2, wu_hi1, wu_sc, wu_mn, base_row, N, n_g64, g_tile, tile_g64, lane);
        cp_async_commit();
        cp_async_wait_1();
        __syncthreads();

        // Gate(it) MMAs from stage 0
        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = m8_f16_to_f32(s_sc[0][warp_id][g][gi]);
                float mn0 = m8_f16_to_f32(s_mn[0][warp_id][g][gi]);
                float sc1 = m8_f16_to_f32(s_sc[0][warp_id][g + 8][gi]);
                float mn1 = m8_f16_to_f32(s_mn[0][warp_id][g + 8][gi]);
                unsigned int a0, a1, a2, a3;
                int d0, d1, d2, d3;

                tc_q3_unpack_pair(s_lo[0][warp_id][g][gi * 4 + is_odd],     s_hi[0][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                tc_q3_unpack_pair(s_lo[0][warp_id][g + 8][gi * 4 + is_odd], s_hi[0][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cx][g][s0].qs[t], (unsigned int)s_x[cx][g][s0].qs[4 + t], 0, 0, 0, 0);
                float dx0 = m8_f16_to_f32(s_x[cx][col0][s0].d_f16), sx0 = m8_f16_to_f32(s_x[cx][col0][s0].s_f16);
                float dx1 = m8_f16_to_f32(s_x[cx][col1][s0].d_f16), sx1 = m8_f16_to_f32(s_x[cx][col1][s0].s_f16);
                fg0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                fg1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                fg2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                fg3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);

                tc_q3_unpack_pair(s_lo[0][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[0][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                tc_q3_unpack_pair(s_lo[0][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[0][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cx][g][s0 + 1].qs[t], (unsigned int)s_x[cx][g][s0 + 1].qs[4 + t], 0, 0, 0, 0);
                dx0 = m8_f16_to_f32(s_x[cx][col0][s0 + 1].d_f16); sx0 = m8_f16_to_f32(s_x[cx][col0][s0 + 1].s_f16);
                dx1 = m8_f16_to_f32(s_x[cx][col1][s0 + 1].d_f16); sx1 = m8_f16_to_f32(s_x[cx][col1][s0 + 1].s_f16);
                fg0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                fg1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                fg2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                fg3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();

        // Prefetch next Gate(it+1) into stage 0 + s_x[nx] while waiting for Up(it) in stage 1
        if (it + 1 < n_tiles) {
            int ng_tile = (it + 1) << 3;
            int ntile_g64 = min(8, n_g64 - ng_tile);
            tc_load_x_tile_16(s_x[nx], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            tc_stage_q3_warp_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], wg_lo2, wg_hi1, wg_sc, wg_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        // Up(it) MMAs from stage 1
        #pragma unroll
        for (int gi = 0; gi < 8; ++gi) {
            if (gi < tile_g64) {
                int s0 = gi << 1;
                float sc0 = m8_f16_to_f32(s_sc[1][warp_id][g][gi]);
                float mn0 = m8_f16_to_f32(s_mn[1][warp_id][g][gi]);
                float sc1 = m8_f16_to_f32(s_sc[1][warp_id][g + 8][gi]);
                float mn1 = m8_f16_to_f32(s_mn[1][warp_id][g + 8][gi]);
                unsigned int a0, a1, a2, a3;
                int d0, d1, d2, d3;

                tc_q3_unpack_pair(s_lo[1][warp_id][g][gi * 4 + is_odd],     s_hi[1][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                tc_q3_unpack_pair(s_lo[1][warp_id][g + 8][gi * 4 + is_odd], s_hi[1][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cx][g][s0].qs[t], (unsigned int)s_x[cx][g][s0].qs[4 + t], 0, 0, 0, 0);
                float dx0 = m8_f16_to_f32(s_x[cx][col0][s0].d_f16), sx0 = m8_f16_to_f32(s_x[cx][col0][s0].s_f16);
                float dx1 = m8_f16_to_f32(s_x[cx][col1][s0].d_f16), sx1 = m8_f16_to_f32(s_x[cx][col1][s0].s_f16);
                fu0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                fu1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                fu2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                fu3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);

                tc_q3_unpack_pair(s_lo[1][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[1][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                tc_q3_unpack_pair(s_lo[1][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[1][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, (unsigned int)s_x[cx][g][s0 + 1].qs[t], (unsigned int)s_x[cx][g][s0 + 1].qs[4 + t], 0, 0, 0, 0);
                dx0 = m8_f16_to_f32(s_x[cx][col0][s0 + 1].d_f16); sx0 = m8_f16_to_f32(s_x[cx][col0][s0 + 1].s_f16);
                dx1 = m8_f16_to_f32(s_x[cx][col1][s0 + 1].d_f16); sx1 = m8_f16_to_f32(s_x[cx][col1][s0 + 1].s_f16);
                fu0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                fu1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                fu2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                fu3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
            }
        }
        __syncthreads();
    }

    int r0 = base_row + g;
    int r1 = base_row + g + 8;
    sm_act[col0][local_base + g]     = (r0 < N && col0 < T) ? (m8_silu(fg0) * fu0) : 0.0f;
    sm_act[col1][local_base + g]     = (r0 < N && col1 < T) ? (m8_silu(fg1) * fu1) : 0.0f;
    sm_act[col0][local_base + g + 8] = (r1 < N && col0 < T) ? (m8_silu(fg2) * fu2) : 0.0f;
    sm_act[col1][local_base + g + 8] = (r1 < N && col1 < T) ? (m8_silu(fg3) * fu3) : 0.0f;
    __syncthreads();

    int base_grp = blockIdx.x * 2;
    for (int b = warp_id; b < T * 2; b += 4) {
        int ti = b >> 1;
        int gl = b & 1;
        int gg = base_grp + gl;
        if (gg < n_out_grps) {
            m8_warp_quantize_q8_1(sm_act[ti][gl * 32 + lane], lane, out_q8 + (long long)ti * n_out_grps + gg);
        }
    }
}

// ============================================================================
// 3. Fully-Parallel M=8 RoPE + INT4 KV Write + Race-Free Chronological Quest
//    Launch 1: Grid=(T*(n_head_q + n_head_kv),), Block=(128,) -> 448 CTAs!
//    Launch 2: Grid=(n_head_kv,), Block=(128,) -> chronological Quest update!
// ============================================================================
extern "C" __global__ void rope_kv_int4_write_t8_parallel_kernel(
    const unsigned short* __restrict__ q_t8,
    const unsigned short* __restrict__ k_t8,
    const unsigned short* __restrict__ v_t8,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    unsigned char* __restrict__ k_int4,
    unsigned char* __restrict__ v_int4,
    unsigned short* __restrict__ k_sc_f16,
    unsigned short* __restrict__ v_sc_f16,
    const int* __restrict__ d_pos,
    float* __restrict__ q_rot_t8,
    int n_head_q,
    int n_head_kv
) {
    int n_tot = n_head_q + n_head_kv;
    int m = blockIdx.x / n_tot;
    int blk = blockIdx.x - m * n_tot;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;
    int pos = __ldg(d_pos) + m;

    const float* cos_p = rope_cos + (long long)pos * 64;
    const float* sin_p = rope_sin + (long long)pos * 64;
    __shared__ float sm_vec[128];

    if (blk < n_head_q) {
        long long q_off = ((long long)m * n_head_q + blk) * 128;
        sm_vec[d] = bf16_to_f32(__ldg(q_t8 + q_off + d));
        __syncthreads();
        float qr;
        if (d < 64) {
            qr = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
        } else {
            int j = d - 64;
            qr = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
        }
        q_rot_t8[q_off + d] = qr;
    } else {
        int kh = blk - n_head_q;
        long long kv_in_off = ((long long)m * n_head_kv + kh) * 128;
        sm_vec[d] = bf16_to_f32(__ldg(k_t8 + kv_in_off + d));
        __syncthreads();
        float kr;
        if (d < 64) {
            kr = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
        } else {
            int j = d - 64;
            kr = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
        }

        float k_amax = m8_warp_max_xor(fabsf(kr));
        float ks = fmaxf(k_amax * (1.0f / 7.0f), 1e-8f);
        int kq = max(-7, min(7, __float2int_rn(kr / ks))) + 8;
        int kq_odd = __shfl_down_sync(0xffffffffu, kq, 1);

        long long kv_slot = (long long)pos * n_head_kv + kh;
        if ((lane & 1) == 0) {
            k_int4[kv_slot * 64 + (d >> 1)] = (unsigned char)((kq & 0xFu) | ((kq_odd & 0xFu) << 4));
        }
        if (lane == 0) {
            k_sc_f16[kv_slot * 4 + warp] = m8_f32_to_f16(ks);
        }

        float xv = bf16_to_f32(__ldg(v_t8 + kv_in_off + d));
        float v_amax = m8_warp_max_xor(fabsf(xv));
        float vs = fmaxf(v_amax * (1.0f / 7.0f), 1e-8f);
        int vq = max(-7, min(7, __float2int_rn(xv / vs))) + 8;
        int vq_odd = __shfl_down_sync(0xffffffffu, vq, 1);
        if ((lane & 1) == 0) {
            v_int4[kv_slot * 64 + (d >> 1)] = (unsigned char)((vq & 0xFu) | ((vq_odd & 0xFu) << 4));
        }
        if (lane == 0) {
            v_sc_f16[kv_slot * 4 + warp] = m8_f32_to_f16(vs);
        }
    }
}

extern "C" __global__ void quest_update_t8_chronological_kernel(
    const unsigned short* __restrict__ k_t8,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const unsigned char* __restrict__ k_int4,
    const unsigned short* __restrict__ k_sc_f16,
    signed char* __restrict__ k_pmin_i8,
    signed char* __restrict__ k_pmax_i8,
    unsigned short* __restrict__ k_psc_f16,
    const int* __restrict__ d_pos,
    int T,
    int n_head_kv
) {
    int kh = blockIdx.x;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;
    int base_pos = __ldg(d_pos);

    __shared__ float sm_vec[128];
    __shared__ float sm_red[4];

    for (int m = 0; m < T; ++m) {
        int pos = base_pos + m;
        int page = pos >> 5;
        int off = pos & 31;
        long long p_slot = (long long)page * n_head_kv + kh;

        if (off < 31) {
            const float* cos_p = rope_cos + (long long)pos * 64;
            const float* sin_p = rope_sin + (long long)pos * 64;
            long long kv_in_off = ((long long)m * n_head_kv + kh) * 128;
            sm_vec[d] = bf16_to_f32(__ldg(k_t8 + kv_in_off + d));
            __syncthreads();
            float kr;
            if (d < 64) {
                kr = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
            } else {
                int j = d - 64;
                kr = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
            }
            if (off == 0) {
                float k_amax = m8_warp_max_xor(fabsf(kr));
                if (lane == 0) sm_red[warp] = k_amax;
                __syncthreads();
                float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
                float psc = fmaxf(p_amax * (1.0f / 64.0f), 1e-6f);
                int qi = max(-127, min(127, __float2int_rn(kr / psc)));
                k_pmin_i8[p_slot * 128 + d] = (signed char)qi;
                k_pmax_i8[p_slot * 128 + d] = (signed char)qi;
                if (d == 0) k_psc_f16[p_slot] = m8_f32_to_f16(psc);
                __syncthreads();
            } else {
                float psc = m8_f16_to_f32(k_psc_f16[p_slot]);
                int qi = max(-127, min(127, __float2int_rn(kr / psc)));
                int mn = (int)k_pmin_i8[p_slot * 128 + d];
                int mx = (int)k_pmax_i8[p_slot * 128 + d];
                if (qi < mn) k_pmin_i8[p_slot * 128 + d] = (signed char)qi;
                if (qi > mx) k_pmax_i8[p_slot * 128 + d] = (signed char)qi;
                __syncthreads();
            }
        } else {
            float fmin = 1e30f;
            float fmax = -1e30f;
            int byte_i = d >> 1;
            int nib_sh = (d & 1) << 2;
            int t_base = page << 5;
            for (int t = 0; t < 32; ++t) {
                long long s_t = (long long)(t_base + t) * n_head_kv + kh;
                unsigned char kb = __ldg(k_int4 + s_t * 64 + byte_i);
                float ks_t = m8_f16_to_f32(__ldg(k_sc_f16 + s_t * 4 + warp));
                float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * ks_t;
                fmin = fminf(fmin, kv);
                fmax = fmaxf(fmax, kv);
            }
            float local_am = m8_warp_max_xor(fmaxf(fabsf(fmin), fabsf(fmax)));
            if (lane == 0) sm_red[warp] = local_am;
            __syncthreads();
            float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
            float psc = fmaxf(p_amax * (1.0f / 127.0f), 1e-6f);
            k_pmin_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmin / psc)));
            k_pmax_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmax / psc)));
            if (d == 0) k_psc_f16[p_slot] = m8_f32_to_f16(psc);
            __syncthreads();
        }
    }
}

// ============================================================================
// 3B. Post-Acceptance Quest Super-Page Update Across ALL Quest Layers
//     Fixes RED-TEAM CRITICAL #6: updates k_pmin/k_pmax/k_psc ONLY for the
//     n_acc ACCEPTED tokens [base_pos .. base_pos + n_acc - 1], NEVER for
//     rejected drafts! Reads quantized INT4 K directly from k_int4/k_sc.
//     Grid: (n_head_kv, n_quest_layers), Block: (128,) -> 1 launch/cycle!
// ============================================================================
extern "C" __global__ void quest_update_accepted_all_layers_kernel(
    const unsigned char* __restrict__ k_int4_all,     // [num_kv_layers, max_ctx, n_head_kv, 64]
    const unsigned short* __restrict__ k_sc_f16_all,  // [num_kv_layers, max_ctx, n_head_kv, 4]
    signed char* __restrict__ k_pmin_i8_all,          // [n_quest_layers, max_pages, n_head_kv, 128]
    signed char* __restrict__ k_pmax_i8_all,          // [n_quest_layers, max_pages, n_head_kv, 128]
    unsigned short* __restrict__ k_psc_f16_all,       // [n_quest_layers, max_pages, n_head_kv]
    const int* __restrict__ d_pos_after,              // [1] INT32 (pos AFTER advancing by n_acc)
    const int* __restrict__ d_commit_meta,            // [3] INT32 ([n_acc, ...]) or nullptr
    int host_n_acc,                                   // used if d_commit_meta == nullptr
    int max_ctx,
    int max_pages,
    int n_head_kv
) {
    int kh = blockIdx.x;
    int ql = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;
    int byte_i = d >> 1;
    int nib_sh = (d & 1) << 2;

    int n_acc = (d_commit_meta != nullptr) ? __ldg(d_commit_meta + 0) : host_n_acc;
    if (n_acc <= 0) return;
    int base_pos = __ldg(d_pos_after) - n_acc;
    if (base_pos < 0) return;

    const unsigned char* k_int4 = k_int4_all + ((long long)ql * max_ctx * n_head_kv) * 64;
    const unsigned short* k_sc_f16 = k_sc_f16_all + ((long long)ql * max_ctx * n_head_kv) * 4;
    signed char* k_pmin_i8 = k_pmin_i8_all + ((long long)ql * max_pages * n_head_kv) * 128;
    signed char* k_pmax_i8 = k_pmax_i8_all + ((long long)ql * max_pages * n_head_kv) * 128;
    unsigned short* k_psc_f16 = k_psc_f16_all + ((long long)ql * max_pages * n_head_kv);

    __shared__ float sm_red[4];

    for (int m = 0; m < n_acc; ++m) {
        int pos = base_pos + m;
        if (pos >= max_ctx) break;
        int page = pos >> 5;
        int off = pos & 31;
        long long p_slot = (long long)page * n_head_kv + kh;

        if (off < 31) {
            long long s_t = (long long)pos * n_head_kv + kh;
            unsigned char kb = __ldg(k_int4 + s_t * 64 + byte_i);
            float ks_t = m8_f16_to_f32(__ldg(k_sc_f16 + s_t * 4 + warp));
            float kr = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * ks_t;

            if (off == 0) {
                float k_amax = m8_warp_max_xor(fabsf(kr));
                if (lane == 0) sm_red[warp] = k_amax;
                __syncthreads();
                float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
                float psc = fmaxf(p_amax * (1.0f / 64.0f), 1e-6f);
                int qi = max(-127, min(127, __float2int_rn(kr / psc)));
                k_pmin_i8[p_slot * 128 + d] = (signed char)qi;
                k_pmax_i8[p_slot * 128 + d] = (signed char)qi;
                if (d == 0) k_psc_f16[p_slot] = m8_f32_to_f16(psc);
                __syncthreads();
            } else {
                float psc = m8_f16_to_f32(k_psc_f16[p_slot]);
                int qi = max(-127, min(127, __float2int_rn(kr / psc)));
                int mn = (int)k_pmin_i8[p_slot * 128 + d];
                int mx = (int)k_pmax_i8[p_slot * 128 + d];
                if (qi < mn) k_pmin_i8[p_slot * 128 + d] = (signed char)qi;
                if (qi > mx) k_pmax_i8[p_slot * 128 + d] = (signed char)qi;
                __syncthreads();
            }
        } else {
            float fmin = 1e30f;
            float fmax = -1e30f;
            int t_base = page << 5;
            for (int t = 0; t < 32; ++t) {
                long long s_t = (long long)(t_base + t) * n_head_kv + kh;
                unsigned char kb = __ldg(k_int4 + s_t * 64 + byte_i);
                float ks_t = m8_f16_to_f32(__ldg(k_sc_f16 + s_t * 4 + warp));
                float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * ks_t;
                fmin = fminf(fmin, kv);
                fmax = fmaxf(fmax, kv);
            }
            float local_am = m8_warp_max_xor(fmaxf(fabsf(fmin), fabsf(fmax)));
            if (lane == 0) sm_red[warp] = local_am;
            __syncthreads();
            float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
            float psc = fmaxf(p_amax * (1.0f / 127.0f), 1e-6f);
            k_pmin_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmin / psc)));
            k_pmax_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmax / psc)));
            if (d == 0) k_psc_f16[p_slot] = m8_f32_to_f16(psc);
            __syncthreads();
        }
    }
}

// ============================================================================
// 4. High-Occupancy M=8 Causal Shared-KV Verification Attn (Grid=(8, n_splits, 2), Block=192)
// ============================================================================
extern "C" __global__ void gqa6_quant_q_i8_m8_kernel(
    const float* __restrict__ q_rot_m8,
    int* __restrict__ q_i8_4,
    int* __restrict__ q_sum8_lane,
    float* __restrict__ q_scale_f32,
    float kq_scale,
    int n_head_q
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;

    long long mh = (long long)m * n_head_q + h;
    float qv = __ldg(q_rot_m8 + mh * 128 + d) * kq_scale;
    float q_amax = m8_warp_max_xor(fabsf(qv));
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

extern "C" __global__ void gqa6_int4_verify_m8_split_v2_kernel(
    const int* __restrict__ q_i8_4,
    const int* __restrict__ q_sum8_lane,
    const float* __restrict__ q_scale_f32,
    const unsigned char* __restrict__ k_int4,
    const unsigned char* __restrict__ v_int4,
    const unsigned short* __restrict__ k_sc_f16,
    const unsigned short* __restrict__ v_sc_f16,
    const int* __restrict__ sel_pages,
    const int* __restrict__ d_n_pages,
    const int* __restrict__ d_pos,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int n_head_q,
    int n_head_kv,
    int max_sel,
    int n_splits
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    int mg = blockIdx.z;       // 0 -> m=0..3, 1 -> m=4..7
    int tid = threadIdx.x;
    int warp_id = tid >> 5;    // 0..5 (6 Q heads!)
    int lane = tid & 31;
    int grp = lane >> 3;
    int h = kh * 6 + warp_id;
    int m_base = mg * 4;

    int n_pages = __ldg(d_n_pages);
    int pos = __ldg(d_pos);
    // Chronological invariance fix: for n_pages <= 16 (ctx <= 512), run all pages + self-block
    // chronologically on sp=0 so online softmax is 100% bit-for-bit invariant to pos_start, m,
    // df_vlim, and U! For long contexts (n_pages > 16, e.g. 40pg @ 128K), keep full n_splits
    // parallelism and attach the causal self-block to sp_self = (n_pages - 1) / chunk.
    int chunk = (n_pages <= 16) ? max(1, n_pages) : ((n_pages + n_splits - 1) / n_splits);
    int p_start = sp * chunk;
    int p_end = min(p_start + chunk, n_pages);
    int sp_self = (n_pages > 0) ? ((n_pages - 1) / chunk) : 0;

    // Early exit for idle splits on short contexts (zero work!)
    if (p_start >= n_pages && sp != sp_self) {
        if (lane == 0) {
            #pragma unroll
            for (int ml = 0; ml < 4; ++ml) {
                long long p_base = ((long long)(m_base + ml) * n_head_q + h) * n_splits + sp;
                partial_m[p_base] = -1e30f;
                partial_l[p_base] = 0.0f;
            }
        }
        return;
    }

    int q4[4], q_sum8[4];
    float q_sc[4];
    float m_i[4], l_i[4];
    float acc0[4], acc1[4], acc2[4], acc3[4];

    #pragma unroll
    for (int ml = 0; ml < 4; ++ml) {
        long long mh = (long long)(m_base + ml) * n_head_q + h;
        q4[ml] = __ldg(q_i8_4 + mh * 32 + lane);
        q_sum8[ml] = __ldg(q_sum8_lane + mh * 32 + lane);
        q_sc[ml] = __ldg(q_scale_f32 + mh * 4 + grp);
        m_i[ml] = -1e30f;
        l_i[ml] = 0.0f;
        acc0[ml] = 0.0f; acc1[ml] = 0.0f; acc2[ml] = 0.0f; acc3[ml] = 0.0f;
    }

    __shared__ unsigned short sm_k[32][32];
    __shared__ unsigned short sm_v[32][32];
    __shared__ float sm_ks[32][4];
    __shared__ float sm_vs[32][4];

    for (int pi = p_start; pi < p_end; ++pi) {
        int page = __ldg(sel_pages + (long long)kh * max_sel + pi);
        int page_t0 = page << 5;
        int tile_len = min(32, pos - page_t0);
        if (tile_len <= 0) continue;

        for (int idx = tid; idx < 128; idx += 192) {
            int ti = idx >> 2;
            int u4 = idx & 3;
            if (ti < tile_len) {
                long long kv_slot = (long long)(page_t0 + ti) * n_head_kv + kh;
                uint4 kv = __ldg((const uint4*)(k_int4 + kv_slot * 64 + u4 * 16));
                unsigned int* dstk = (unsigned int*)(&sm_k[ti][u4 * 8]);
                dstk[0] = kv.x; dstk[1] = kv.y; dstk[2] = kv.z; dstk[3] = kv.w;
                sm_ks[ti][u4] = m8_f16_to_f32(__ldg(k_sc_f16 + kv_slot * 4 + u4));

                uint4 vv = __ldg((const uint4*)(v_int4 + kv_slot * 64 + u4 * 16));
                unsigned int* dstv = (unsigned int*)(&sm_v[ti][u4 * 8]);
                dstv[0] = vv.x; dstv[1] = vv.y; dstv[2] = vv.z; dstv[3] = vv.w;
                sm_vs[ti][u4] = m8_f16_to_f32(__ldg(v_sc_f16 + kv_slot * 4 + u4));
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
            for (int ml = 0; ml < 4; ++ml) {
                int dot = m8_dp4a(k4, q4[ml], 0);
                float part = (float)(dot - q_sum8[ml]) * (q_sc[ml] * ks);
                float score = m8_warp_sum_xor(part);

                float m_new = fmaxf(m_i[ml], score);
                float alpha = (l_i[ml] > 0.0f) ? __expf(m_i[ml] - m_new) : 0.0f;
                float p_w = __expf(score - m_new);

                acc0[ml] = fmaf(alpha, acc0[ml], p_w * v0);
                acc1[ml] = fmaf(alpha, acc1[ml], p_w * v1);
                acc2[ml] = fmaf(alpha, acc2[ml], p_w * v2);
                acc3[ml] = fmaf(alpha, acc3[ml], p_w * v3);
                l_i[ml] = fmaf(alpha, l_i[ml], p_w);
                m_i[ml] = m_new;
            }
        }
        __syncthreads();
    }

    if (sp == sp_self) {
        int max_ti = (mg == 0) ? 4 : 8;
        if (tid < max_ti * 4) {
            int ti = tid >> 2;
            int u4 = tid & 3;
            long long kv_slot = (long long)(pos + ti) * n_head_kv + kh;
            uint4 kv = __ldg((const uint4*)(k_int4 + kv_slot * 64 + u4 * 16));
            unsigned int* dstk = (unsigned int*)(&sm_k[ti][u4 * 8]);
            dstk[0] = kv.x; dstk[1] = kv.y; dstk[2] = kv.z; dstk[3] = kv.w;
            sm_ks[ti][u4] = m8_f16_to_f32(__ldg(k_sc_f16 + kv_slot * 4 + u4));

            uint4 vv = __ldg((const uint4*)(v_int4 + kv_slot * 64 + u4 * 16));
            unsigned int* dstv = (unsigned int*)(&sm_v[ti][u4 * 8]);
            dstv[0] = vv.x; dstv[1] = vv.y; dstv[2] = vv.z; dstv[3] = vv.w;
            sm_vs[ti][u4] = m8_f16_to_f32(__ldg(v_sc_f16 + kv_slot * 4 + u4));
        }
        __syncthreads();

        for (int ti = 0; ti < max_ti; ++ti) {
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
            for (int ml = 0; ml < 4; ++ml) {
                if (ti <= m_base + ml) {
                    int dot = m8_dp4a(k4, q4[ml], 0);
                    float part = (float)(dot - q_sum8[ml]) * (q_sc[ml] * ks);
                    float score = m8_warp_sum_xor(part);

                    float m_new = fmaxf(m_i[ml], score);
                    float alpha = (l_i[ml] > 0.0f) ? __expf(m_i[ml] - m_new) : 0.0f;
                    float p_w = __expf(score - m_new);

                    acc0[ml] = fmaf(alpha, acc0[ml], p_w * v0);
                    acc1[ml] = fmaf(alpha, acc1[ml], p_w * v1);
                    acc2[ml] = fmaf(alpha, acc2[ml], p_w * v2);
                    acc3[ml] = fmaf(alpha, acc3[ml], p_w * v3);
                    l_i[ml] = fmaf(alpha, l_i[ml], p_w);
                    m_i[ml] = m_new;
                }
            }
        }
    }

    #pragma unroll
    for (int ml = 0; ml < 4; ++ml) {
        long long p_base = ((long long)(m_base + ml) * n_head_q + h) * n_splits + sp;
        float4* dst4 = (float4*)(partial_out + p_base * 128 + lane * 4);
        dst4[0] = make_float4(acc0[ml], acc1[ml], acc2[ml], acc3[ml]);
        if (lane == 0) {
            partial_m[p_base] = m_i[ml];
            partial_l[p_base] = l_i[ml];
        }
    }
}

extern "C" __global__ void gqa6_int4_verify_m8_combine_q8_1_kernel(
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
    m8_warp_quantize_q8_1(val, lane, out_q8_m8 + mh * 4 + warp);
}

// ============================================================================
// 5. DFlash2 Helper 1: Non-Causal GQA 6:1 Attention with Dynamic d_ctx_len
//    Grid: (48, 8) = 384 warps, Block: (32,) -> 1 warp per (h, m), 4 dims/lane
// ============================================================================
extern "C" __global__ void dflash2_noncausal_gqa6_attn_dctx_kernel(
    const unsigned short* __restrict__ q_bf16,      // [8, 48, 128] BF16
    const unsigned short* __restrict__ k_buf_bf16,  // [max_draft_ctx, 8, 128] BF16
    const unsigned short* __restrict__ v_buf_bf16,  // [max_draft_ctx, 8, 128] BF16
    const unsigned short* __restrict__ k_blk_bf16,  // [8, 8, 128] BF16
    const unsigned short* __restrict__ v_blk_bf16,  // [8, 8, 128] BF16
    const int* __restrict__ d_ctx_len,              // [1] INT32
    unsigned short* __restrict__ out_bf16,          // [8, 48, 128] BF16
    int n_head_q,
    int n_head_kv,
    float scale
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int lane = threadIdx.x;  // 0..31 -> dims [lane*4 .. lane*4+3]
    int kh = h / 6;
    int ctx_len = __ldg(d_ctx_len);

    long long q_off = ((long long)m * n_head_q + h) * 128 + lane * 4;
    uint2 qv = __ldg((const uint2*)(q_bf16 + q_off));
    float q0 = bf16_to_f32((unsigned short)(qv.x & 0xFFFFu)) * scale;
    float q1 = bf16_to_f32((unsigned short)(qv.x >> 16))     * scale;
    float q2 = bf16_to_f32((unsigned short)(qv.y & 0xFFFFu)) * scale;
    float q3 = bf16_to_f32((unsigned short)(qv.y >> 16))     * scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    // 1. Attend to k_buf[0 .. ctx_len - 1]
    for (int t = 0; t < ctx_len; ++t) {
        long long kv_off = ((long long)t * n_head_kv + kh) * 128 + lane * 4;
        uint2 kv = __ldg((const uint2*)(k_buf_bf16 + kv_off));
        float dot = q0 * bf16_to_f32((unsigned short)(kv.x & 0xFFFFu))
                  + q1 * bf16_to_f32((unsigned short)(kv.x >> 16))
                  + q2 * bf16_to_f32((unsigned short)(kv.y & 0xFFFFu))
                  + q3 * bf16_to_f32((unsigned short)(kv.y >> 16));
        float score = m8_warp_sum_xor(dot);

        float m_new = fmaxf(m_i, score);
        float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float pw = __expf(score - m_new);

        uint2 vv = __ldg((const uint2*)(v_buf_bf16 + kv_off));
        a0 = fmaf(alpha, a0, pw * bf16_to_f32((unsigned short)(vv.x & 0xFFFFu)));
        a1 = fmaf(alpha, a1, pw * bf16_to_f32((unsigned short)(vv.x >> 16)));
        a2 = fmaf(alpha, a2, pw * bf16_to_f32((unsigned short)(vv.y & 0xFFFFu)));
        a3 = fmaf(alpha, a3, pw * bf16_to_f32((unsigned short)(vv.y >> 16)));
        l_i = fmaf(alpha, l_i, pw);
        m_i = m_new;
    }

    // 2. Attend to k_blk[0 .. 7]
    #pragma unroll
    for (int tb = 0; tb < 8; ++tb) {
        long long kv_off = ((long long)tb * n_head_kv + kh) * 128 + lane * 4;
        uint2 kv = __ldg((const uint2*)(k_blk_bf16 + kv_off));
        float dot = q0 * bf16_to_f32((unsigned short)(kv.x & 0xFFFFu))
                  + q1 * bf16_to_f32((unsigned short)(kv.x >> 16))
                  + q2 * bf16_to_f32((unsigned short)(kv.y & 0xFFFFu))
                  + q3 * bf16_to_f32((unsigned short)(kv.y >> 16));
        float score = m8_warp_sum_xor(dot);

        float m_new = fmaxf(m_i, score);
        float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float pw = __expf(score - m_new);

        uint2 vv = __ldg((const uint2*)(v_blk_bf16 + kv_off));
        a0 = fmaf(alpha, a0, pw * bf16_to_f32((unsigned short)(vv.x & 0xFFFFu)));
        a1 = fmaf(alpha, a1, pw * bf16_to_f32((unsigned short)(vv.x >> 16)));
        a2 = fmaf(alpha, a2, pw * bf16_to_f32((unsigned short)(vv.y & 0xFFFFu)));
        a3 = fmaf(alpha, a3, pw * bf16_to_f32((unsigned short)(vv.y >> 16)));
        l_i = fmaf(alpha, l_i, pw);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    unsigned short o0 = f32_to_bf16(a0 * inv_l);
    unsigned short o1 = f32_to_bf16(a1 * inv_l);
    unsigned short o2 = f32_to_bf16(a2 * inv_l);
    unsigned short o3 = f32_to_bf16(a3 * inv_l);
    uint2* dst2 = (uint2*)(out_bf16 + q_off);
    dst2[0] = make_uint2((unsigned int)o0 | ((unsigned int)o1 << 16),
                         (unsigned int)o2 | ((unsigned int)o3 << 16));
}

// ============================================================================
// 6. DFlash2 Helper 2: 1-Block GPU Greedy CandidateSelector (ZERO CPU syncs!)
//    Grid: (1,), Block: (256,)
// ============================================================================
extern "C" __global__ void dflash2_candidate_select_greedy_kernel(
    const void* __restrict__ anchor_tok_dev,      // [1] int32 or int64
    const float* __restrict__ pred_h_sel_f32,     // [7, D] FP32
    const int* __restrict__ cand_ids_i32,         // [7, C] INT32 (C <= 32, default 16)
    const float* __restrict__ unary_logits_f32,   // [7, C] FP32
    const signed char* __restrict__ pred_cb_i8,   // [V, D] INT8
    const void* __restrict__ pred_cb_sc,          // [V] FP32 or FP16
    const signed char* __restrict__ succ_cb_i8,   // [V, D] INT8
    const void* __restrict__ succ_cb_sc,          // [V] FP32 or FP16
    void* __restrict__ out_block_ids_8,           // [8] int32 or int64
    int D,
    int C,
    int anchor_is_i64,
    int out_is_i64,
    int sc_is_f16
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..7
    int lane = tid & 31;

    __shared__ int sm_prev;
    __shared__ float sm_scores[32];

    if (tid == 0) {
        int prev = anchor_is_i64
            ? (int)(((const long long*)anchor_tok_dev)[0])
            : ((const int*)anchor_tok_dev)[0];
        sm_prev = prev;
        if (out_is_i64) ((long long*)out_block_ids_8)[0] = (long long)prev;
        else ((int*)out_block_ids_8)[0] = prev;
    }
    __syncthreads();

    for (int e = 0; e < 7; ++e) {
        int prev = sm_prev;
        float p_sc = sc_is_f16
            ? m8_f16_to_f32(__ldg(((const unsigned short*)pred_cb_sc) + prev))
            : __ldg(((const float*)pred_cb_sc) + prev);
        const signed char* p_row = pred_cb_i8 + (long long)prev * D;
        const float* h_row = pred_h_sel_f32 + (long long)e * D;

        // 8 warps compute C candidates (e.g. C=16 -> 2 iters per warp)
        for (int c = warp; c < C; c += 8) {
            int cid = __ldg(cand_ids_i32 + e * C + c);
            float s_sc = sc_is_f16
                ? m8_f16_to_f32(__ldg(((const unsigned short*)succ_cb_sc) + cid))
                : __ldg(((const float*)succ_cb_sc) + cid);
            const signed char* s_row = succ_cb_i8 + (long long)cid * D;

            float dot = 0.0f;
            for (int d = lane; d < D; d += 32) {
                float pv = (float)__ldg(p_row + d) * __ldg(h_row + d);
                float sv = (float)__ldg(s_row + d);
                dot = fmaf(pv, sv, dot);
            }
            dot = m8_warp_sum_down(dot) * (p_sc * s_sc);
            if (lane == 0) {
                sm_scores[c] = __ldg(unary_logits_f32 + e * C + c) + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_c = 0;
            float best_s = sm_scores[0];
            for (int c = 1; c < C; ++c) {
                if (sm_scores[c] > best_s) {
                    best_s = sm_scores[c];
                    best_c = c;
                }
            }
            int chosen = cand_ids_i32[e * C + best_c];
            sm_prev = chosen;
            if (out_is_i64) ((long long*)out_block_ids_8)[e + 1] = (long long)chosen;
            else ((int*)out_block_ids_8)[e + 1] = chosen;
        }
        __syncthreads();
    }
}

// ============================================================================
// 7. DFlash2 Helper 3: Exact 2-Stage Top-16 over [R, V] BF16 Logits (~0.2 ms!)
//    Stage 1: Grid=(128, R), Block=(256,) -> 128*16 = 2048 candidates/row
//    Stage 2: Grid=(R,), Block=(256,) -> final exact sorted Top-16/row
// ============================================================================
extern "C" __global__ void topk16_bf16_stage1_kernel(
    const unsigned short* __restrict__ logits_bf16,  // [R, V] BF16
    float* __restrict__ cand_vals,                   // [R, 128 * 16] FP32
    int* __restrict__ cand_ids,                      // [R, 128 * 16] INT32
    int V
) {
    int blk = blockIdx.x;  // 0..127
    int r = blockIdx.y;    // 0..R-1
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    int chunk = (V + 127) >> 7;  // 1298 for V=166144 -> <= 6 elems/thread!
    int v_start = blk * chunk;
    int v_end = min(v_start + chunk, V);
    const unsigned short* row = logits_bf16 + (long long)r * V;

    float vals[8];
    int ids[8];
    int cnt = 0;
    for (int idx = v_start + tid; idx < v_end && cnt < 8; idx += 256) {
        vals[cnt] = bf16_to_f32(__ldg(row + idx));
        ids[cnt] = idx;
        cnt++;
    }
    for (int j = cnt; j < 8; ++j) {
        vals[j] = -1e38f;
        ids[j] = -1;
    }

    __shared__ float sm_bval[8];
    __shared__ int sm_bidx[8];
    __shared__ int sm_btid[8];

    int out_base = (r * 128 + blk) * 16;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float bv = vals[0];
        int bi = ids[0];
        int bj = 0;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (vals[j] > bv || (vals[j] == bv && ids[j] < bi)) {
                bv = vals[j]; bi = ids[j]; bj = j;
            }
        }
        int bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            int ot = __shfl_down_sync(0xffffffffu, bt, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) {
            sm_bval[warp] = bv;
            sm_bidx[warp] = bi;
            sm_btid[warp] = bt;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = sm_bval[0];
            int gi = sm_bidx[0];
            int gt = sm_btid[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_bval[w] > gv || (sm_bval[w] == gv && sm_bidx[w] < gi)) {
                    gv = sm_bval[w]; gi = sm_bidx[w]; gt = sm_btid[w];
                }
            }
            cand_vals[out_base + k] = gv;
            cand_ids[out_base + k] = gi;
            sm_btid[0] = gt;
        }
        __syncthreads();
        if (tid == sm_btid[0]) {
            vals[bj] = -1e38f;
        }
    }
}

extern "C" __global__ void topk16_bf16_stage2_kernel(
    const float* __restrict__ cand_vals,  // [R, 2048] FP32
    const int* __restrict__ cand_ids,     // [R, 2048] INT32
    int* __restrict__ out_ids,            // [R, 16] INT32
    float* __restrict__ out_vals          // [R, 16] FP32
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float* cv = cand_vals + (long long)r * 2048;
    const int* ci = cand_ids + (long long)r * 2048;

    float vals[8];
    int ids[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int pos = j * 256 + tid;
        vals[j] = __ldg(cv + pos);
        ids[j] = __ldg(ci + pos);
    }

    __shared__ float sm_bval[8];
    __shared__ int sm_bidx[8];
    __shared__ int sm_btid[8];

    int out_base = r * 16;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float bv = vals[0];
        int bi = ids[0];
        int bj = 0;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (vals[j] > bv || (vals[j] == bv && ids[j] < bi)) {
                bv = vals[j]; bi = ids[j]; bj = j;
            }
        }
        int bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            int ot = __shfl_down_sync(0xffffffffu, bt, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) {
            sm_bval[warp] = bv;
            sm_bidx[warp] = bi;
            sm_btid[warp] = bt;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = sm_bval[0];
            int gi = sm_bidx[0];
            int gt = sm_btid[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_bval[w] > gv || (sm_bval[w] == gv && sm_bidx[w] < gi)) {
                    gv = sm_bval[w]; gi = sm_bidx[w]; gt = sm_btid[w];
                }
            }
            out_vals[out_base + k] = gv;
            out_ids[out_base + k] = gi;
            sm_btid[0] = gt;
        }
        __syncthreads();
        if (tid == sm_btid[0]) {
            vals[bj] = -1e38f;
        }
    }
}
// ============================================================================
// 8. Fused DFlashGroupedConv Megakernels (100% CUDAGraph-safe, 1 launch!)
//    Exact 2-tap causal grouped block conv:
//      coeff[b, tap, grp16, ch] = base[tap, j] + delta[b, tap, grp16]
//      out[b, j] = coeff[b, 0, j]*x[b, j] + (b>0 ? coeff[b, 1, j]*x[b-1, j] : 0)
// ============================================================================
extern "C" __global__ void dflash2_grouped_conv_q8_kernel(
    const unsigned short* __restrict__ x_bf16,      // [B, 3072] BF16
    const unsigned short* __restrict__ delta_bf16,  // [B, 2, 192] BF16
    const unsigned short* __restrict__ base_bf16,   // [2, 3072] BF16
    BlockQ8_1* __restrict__ out_q8,                 // [B, 96] BlockQ8_1
    int H
) {
    int warp_id = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31;
    int g32 = blockIdx.x * 4 + warp_id;  // 0..95
    int b = blockIdx.y;                  // 0..B-1
    int n_g32 = H >> 5;
    if (g32 >= n_g32) return;

    int j = (g32 << 5) + lane;
    int n_g16 = H >> 4;
    int g16 = j >> 4;

    float c0 = bf16_to_f32(__ldg(base_bf16 + j)) + bf16_to_f32(__ldg(delta_bf16 + ((long long)b * 2) * n_g16 + g16));
    float val = c0 * bf16_to_f32(__ldg(x_bf16 + (long long)b * H + j));
    if (b > 0) {
        float c1 = bf16_to_f32(__ldg(base_bf16 + H + j)) + bf16_to_f32(__ldg(delta_bf16 + ((long long)b * 2 + 1) * n_g16 + g16));
        val = fmaf(c1, bf16_to_f32(__ldg(x_bf16 + (long long)(b - 1) * H + j)), val);
    }
    m8_warp_quantize_q8_1(val, lane, out_q8 + (long long)b * n_g32 + g32);
}

extern "C" __global__ void dflash2_grouped_conv_add_res_kernel(
    const unsigned short* __restrict__ x_bf16,      // [B, 3072] BF16
    const unsigned short* __restrict__ delta_bf16,  // [B, 2, 192] BF16
    const unsigned short* __restrict__ base_bf16,   // [2, 3072] BF16
    const unsigned short* __restrict__ res_bf16,    // [B, 3072] BF16
    unsigned short* __restrict__ out_bf16,          // [B, 3072] BF16
    int H
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (j >= H) return;

    int n_g16 = H >> 4;
    int g16 = j >> 4;

    float c0 = bf16_to_f32(__ldg(base_bf16 + j)) + bf16_to_f32(__ldg(delta_bf16 + ((long long)b * 2) * n_g16 + g16));
    float val = c0 * bf16_to_f32(__ldg(x_bf16 + (long long)b * H + j));
    if (b > 0) {
        float c1 = bf16_to_f32(__ldg(base_bf16 + H + j)) + bf16_to_f32(__ldg(delta_bf16 + ((long long)b * 2 + 1) * n_g16 + g16));
        val = fmaf(c1, bf16_to_f32(__ldg(x_bf16 + (long long)(b - 1) * H + j)), val);
    }
    long long idx = (long long)b * H + j;
    out_bf16[idx] = f32_to_bf16(val + bf16_to_f32(__ldg(res_bf16 + idx)));
}
"""

_M8_MOD: Optional[CudaModule] = None


def _get_m8_module() -> CudaModule:
    global _M8_MOD
    if _M8_MOD is None:
        os.makedirs(PTX_CACHE_DIR_NANBEIGE, exist_ok=True)
        _M8_MOD = compile_and_load(
            _M8_CUDA_SRC,
            name="nanbeige_m8_kernels_v9_redteam_clean",
            cache_dir=PTX_CACHE_DIR_NANBEIGE,
        )
    return _M8_MOD


# ============================================================================
# Python Wrappers — 1. Q4_1 T=1..8 (K-Tiled 4.6 KB SMEM + 4 acc/thread!)
# ============================================================================

def q4_1_dp4a_gemv_t8(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_bf16: Optional[torch.Tensor],
    N: int,
    K: int,
) -> torch.Tensor:
    """1-Read Q4_1 GEMV for T in 1..8 (T in {7,8}: sm_86 INT8 Tensor Core m16n8k32; T<=6: K-tiled dp4a)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out_bf16 is None:
        out_bf16 = torch.empty((N,) if T == 1 else (T, N), device=x_q8.device, dtype=torch.bfloat16)
    if T in (7, 8):
        _get_m8_module().get_kernel("q4_1_gemv_tc_t8_kernel").launch(
            ((N + 63) // 64,), (128,), (w_q4, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T))
        )
    else:
        _get_m8_module().get_kernel("q4_1_gemv_t8_tiled_kernel").launch(
            ((N + 7) // 8,), (256,), (w_q4, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T))
        )
    return out_bf16


def q4_1_gemv_add_res_t8(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    N: int,
    K: int,
) -> torch.Tensor:
    """1-Read Q4_1 GEMV + residual add for T in 1..8 (T in {7,8}: INT8 Tensor Core m16n8k32)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if T in (7, 8):
        _get_m8_module().get_kernel("q4_1_gemv_add_res_tc_t8_kernel").launch(
            ((N + 63) // 64,), (128,), (w_q4, w_sc, w_mn, x_q8, res_bf16, int(N), int(K), int(T))
        )
    else:
        _get_m8_module().get_kernel("q4_1_gemv_add_res_t8_tiled_kernel").launch(
            ((N + 7) // 8,), (256,), (w_q4, w_sc, w_mn, x_q8, res_bf16, int(N), int(K), int(T))
        )
    return res_bf16


def q4_1_fused_qkv_t8(
    wq_q4: torch.Tensor, wq_sc: torch.Tensor, wq_mn: torch.Tensor,
    wk_q4: torch.Tensor, wk_sc: torch.Tensor, wk_mn: torch.Tensor,
    wv_q4: torch.Tensor, wv_sc: torch.Tensor, wv_mn: torch.Tensor,
    x_q8: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    q_dim: int = 6144,
    kv_dim: int = 1024,
    K: int = 3072,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-Read 1-launch fused Q+K+V Q4_1 GEMV for T in 1..8 (T in {7,8}: INT8 Tensor Core m16n8k32)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    total_rows = q_dim + 2 * kv_dim
    if T in (7, 8) and (q_dim % 16 == 0) and (kv_dim % 16 == 0):
        _get_m8_module().get_kernel("q4_1_fused_qkv_tc_t8_kernel").launch(
            ((total_rows + 63) // 64,),
            (128,),
            (
                wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn,
                x_q8, q_out, k_out, v_out, int(q_dim), int(kv_dim), int(K), int(T),
            ),
        )
    else:
        _get_m8_module().get_kernel("q4_1_fused_qkv_t8_tiled_kernel").launch(
            ((total_rows + 7) // 8,),
            (256,),
            (
                wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn,
                x_q8, q_out, k_out, v_out, int(q_dim), int(kv_dim), int(K), int(T),
            ),
        )
    return q_out, k_out, v_out


def q4_1_fused_gate_up_swiglu_q8_1_t8(
    wg_q4: torch.Tensor, wg_sc: torch.Tensor, wg_mn: torch.Tensor,
    wu_q4: torch.Tensor, wu_sc: torch.Tensor, wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """1-Read fused Gate+Up+SwiGLU+BlockQ8_1 Q4_1 for T in 1..8 (T in {7,8}: INT8 Tensor Core m16n8k32)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out_q8 is None:
        out_shape = ((N // 32) * Q8_1_BLOCK_BYTES,) if T == 1 else (T, (N // 32) * Q8_1_BLOCK_BYTES)
        out_q8 = torch.empty(out_shape, device=x_q8.device, dtype=torch.uint8)
    if T in (7, 8):
        _get_m8_module().get_kernel("q4_1_fused_gate_up_swiglu_q8_1_tc_t8_kernel").launch(
            ((N + 63) // 64,), (128,), (wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T))
        )
    else:
        _get_m8_module().get_kernel("q4_1_fused_gate_up_swiglu_q8_1_t8_tiled_kernel").launch(
            (N // 32,), (256,), (wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T))
        )
    return out_q8


# ============================================================================
# Python Wrappers — 2. Q3_1 Group-64 T=1..8 (T in {7,8}: INT8 Tensor Core m16n8k32!)
# ============================================================================

def q3_1_g64_dp4a_gemv_t8(
    w_lo2: torch.Tensor, w_hi1: torch.Tensor, w_sc: torch.Tensor, w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_bf16: Optional[torch.Tensor],
    N: int,
    K: int,
) -> torch.Tensor:
    """1-Read Q3_1 Group-64 GEMV for T in 1..8 (T in {7,8}: INT8 Tensor Core m16n8k32)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out_bf16 is None:
        out_bf16 = torch.empty((N,) if T == 1 else (T, N), device=x_q8.device, dtype=torch.bfloat16)
    if T in (7, 8):
        _get_m8_module().get_kernel("q3_1_g64_gemv_tc_t8_kernel").launch(
            ((N + 63) // 64,), (128,), (w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T))
        )
    else:
        _get_m8_module().get_kernel("q3_1_g64_gemv_t8_tiled_kernel").launch(
            ((N + 7) // 8,), (256,), (w_lo2, w_hi1, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T))
        )
    return out_bf16


def q3_1_g64_gemv_add_res_t8(
    w_lo2: torch.Tensor, w_hi1: torch.Tensor, w_sc: torch.Tensor, w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    N: int,
    K: int,
) -> torch.Tensor:
    """1-Read Q3_1 Group-64 GEMV + residual add for T in 1..8 (T in {7,8}: INT8 Tensor Core m16n8k32)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if T in (7, 8):
        _get_m8_module().get_kernel("q3_1_g64_gemv_add_res_tc_t8_kernel").launch(
            ((N + 63) // 64,), (128,), (w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, int(N), int(K), int(T))
        )
    else:
        _get_m8_module().get_kernel("q3_1_g64_gemv_add_res_t8_tiled_kernel").launch(
            ((N + 7) // 8,), (256,), (w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, int(N), int(K), int(T))
        )
    return res_bf16


def q3_1_g64_fused_qkv_t8(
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
    """1-Read 1-launch fused Q+K+V Q3_1 Group-64 GEMV for T in 1..8 (T in {7,8}: INT8 Tensor Core m16n8k32)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    total_rows = q_dim + 2 * kv_dim
    if T in (7, 8) and (q_dim % 16 == 0) and (kv_dim % 16 == 0):
        _get_m8_module().get_kernel("q3_1_g64_fused_qkv_tc_t8_kernel").launch(
            ((total_rows + 63) // 64,),
            (128,),
            (
                wq_lo2, wq_hi1, wq_sc, wq_mn,
                wk_lo2, wk_hi1, wk_sc, wk_mn,
                wv_lo2, wv_hi1, wv_sc, wv_mn,
                x_q8, q_out, k_out, v_out, int(q_dim), int(kv_dim), int(K), int(T),
            ),
        )
    else:
        _get_m8_module().get_kernel("q3_1_g64_fused_qkv_t8_tiled_kernel").launch(
            ((total_rows + 7) // 8,),
            (256,),
            (
                wq_lo2, wq_hi1, wq_sc, wq_mn,
                wk_lo2, wk_hi1, wk_sc, wk_mn,
                wv_lo2, wv_hi1, wv_sc, wv_mn,
                x_q8, q_out, k_out, v_out, int(q_dim), int(kv_dim), int(K), int(T),
            ),
        )
    return q_out, k_out, v_out


def q3_1_g64_fused_gate_up_swiglu_q8_1_t8(
    wg_lo2: torch.Tensor, wg_hi1: torch.Tensor, wg_sc: torch.Tensor, wg_mn: torch.Tensor,
    wu_lo2: torch.Tensor, wu_hi1: torch.Tensor, wu_sc: torch.Tensor, wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """1-Read fused Gate+Up+SwiGLU+BlockQ8_1 Q3_1 Group-64 for T in 1..8 (T in {7,8}: INT8 Tensor Core m16n8k32)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out_q8 is None:
        out_shape = ((N // 32) * Q8_1_BLOCK_BYTES,) if T == 1 else (T, (N // 32) * Q8_1_BLOCK_BYTES)
        out_q8 = torch.empty(out_shape, device=x_q8.device, dtype=torch.uint8)
    if T in (7, 8):
        _get_m8_module().get_kernel("q3_1_g64_fused_gate_up_swiglu_q8_1_tc_t8_kernel").launch(
            ((N + 63) // 64,),
            (128,),
            (wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T)),
        )
    else:
        _get_m8_module().get_kernel("q3_1_g64_fused_gate_up_swiglu_q8_1_t8_tiled_kernel").launch(
            (N // 32,),
            (256,),
            (wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, int(N), int(K), int(T)),
        )
    return out_q8


# ============================================================================
# Python Wrappers — 3. Parallel M=8 RoPE + KV Write + Verification Attention
# ============================================================================

def rope_kv_int4_write_t8_dpos(
    q_t8: torch.Tensor,
    k_t8: torch.Tensor,
    v_t8: torch.Tensor,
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
    q_rot_t8: torch.Tensor,
    update_quest: bool = True,
    n_head_q: int = 48,
    n_head_kv: int = 8,
) -> torch.Tensor:
    """Parallel 448-CTA RoPE + INT4 KV Write + Race-Free Chronological Quest Update (CUDAGraph-safe)."""
    T = int(q_t8.shape[0])
    mod = _get_m8_module()
    mod.get_kernel("rope_kv_int4_write_t8_parallel_kernel").launch(
        (T * (n_head_q + n_head_kv),),
        (128,),
        (
            q_t8, k_t8, v_t8, rope_cos, rope_sin,
            k_int4, v_int4, k_sc_f16, v_sc_f16,
            d_pos, q_rot_t8, int(n_head_q), int(n_head_kv),
        ),
    )
    if update_quest:
        mod.get_kernel("quest_update_t8_chronological_kernel").launch(
            (n_head_kv,),
            (128,),
            (
                k_t8, rope_cos, rope_sin,
                k_int4, k_sc_f16, k_pmin_i8, k_pmax_i8, k_psc_f16,
                d_pos, int(T), int(n_head_kv),
            ),
        )
    return q_rot_t8


def quest_update_accepted_all_layers_dpos(
    k_int4_all: torch.Tensor,
    k_sc_f16_all: torch.Tensor,
    k_pmin_i8_all: torch.Tensor,
    k_pmax_i8_all: torch.Tensor,
    k_psc_f16_all: torch.Tensor,
    d_pos_after: torch.Tensor,
    d_commit_meta: Optional[torch.Tensor] = None,
    host_n_acc: int = 0,
) -> None:
    """Post-acceptance Quest super-page update across all Quest layers (1 launch, ZERO rejected-draft pollution!)."""
    n_quest_layers = int(k_pmin_i8_all.shape[0])
    max_pages = int(k_pmin_i8_all.shape[1])
    n_head_kv = int(k_pmin_i8_all.shape[2])
    max_ctx = int(k_int4_all.shape[1])
    meta_arg = d_commit_meta if d_commit_meta is not None else ctypes.c_void_p(0)
    _get_m8_module().get_kernel("quest_update_accepted_all_layers_kernel").launch(
        (n_head_kv, n_quest_layers),
        (128,),
        (
            k_int4_all, k_sc_f16_all, k_pmin_i8_all, k_pmax_i8_all, k_psc_f16_all,
            d_pos_after, meta_arg, int(host_n_acc), int(max_ctx), int(max_pages), int(n_head_kv),
        ),
    )


class GQA6Int4VerifyM8Scratch:
    """Pre-allocated CUDAGraph-safe scratch buffers for `gqa6_int4_verify_m8_sparse_attn_dpos`."""

    def __init__(self, device: torch.device, n_head_q: int = 48, head_dim: int = 128, n_splits: int = 8) -> None:
        self.n_head_q = n_head_q
        self.head_dim = head_dim
        self.n_splits = n_splits
        self.q_i8_4 = torch.empty((8, n_head_q, 32), device=device, dtype=torch.int32)
        self.q_sum8_lane = torch.empty((8, n_head_q, 32), device=device, dtype=torch.int32)
        self.q_scale_f32 = torch.empty((8, n_head_q, 4), device=device, dtype=torch.float32)
        self.partial_out = torch.empty((8, n_head_q, n_splits, head_dim), device=device, dtype=torch.float32)
        self.partial_m = torch.empty((8, n_head_q, n_splits), device=device, dtype=torch.float32)
        self.partial_l = torch.empty((8, n_head_q, n_splits), device=device, dtype=torch.float32)


def gqa6_int4_verify_m8_sparse_attn_dpos(
    q_rot_m8: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_sc_f16: torch.Tensor,
    v_sc_f16: torch.Tensor,
    sel_pages: torch.Tensor,
    d_n_pages: torch.Tensor,
    d_pos: torch.Tensor,
    out_q8_m8: torch.Tensor,
    scratch_m8: Optional[GQA6Int4VerifyM8Scratch] = None,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    n_splits: int = 8,
    kq_scale: Optional[float] = None,
) -> torch.Tensor:
    """High-occupancy M=8 Causal Shared-KV Verification Attention -> BlockQ8_1 [8, 192*36] (CUDAGraph-safe)."""
    if scratch_m8 is None:
        scratch_m8 = GQA6Int4VerifyM8Scratch(q_rot_m8.device, n_head_q=n_head_q, head_dim=128, n_splits=n_splits)
    else:
        n_splits = min(n_splits, scratch_m8.n_splits)
    if kq_scale is None:
        kq_scale = 1.0 / math.sqrt(128.0)
    max_sel = int(sel_pages.shape[1])

    mod = _get_m8_module()
    mod.get_kernel("gqa6_quant_q_i8_m8_kernel").launch(
        (n_head_q, 8),
        (128,),
        (
            q_rot_m8,
            scratch_m8.q_i8_4, scratch_m8.q_sum8_lane, scratch_m8.q_scale_f32,
            float(kq_scale), int(n_head_q),
        ),
    )
    mod.get_kernel("gqa6_int4_verify_m8_split_v2_kernel").launch(
        (n_head_kv, n_splits, 2),
        (192,),
        (
            scratch_m8.q_i8_4, scratch_m8.q_sum8_lane, scratch_m8.q_scale_f32,
            k_int4, v_int4, k_sc_f16, v_sc_f16,
            sel_pages, d_n_pages, d_pos,
            scratch_m8.partial_out, scratch_m8.partial_m, scratch_m8.partial_l,
            int(n_head_q), int(n_head_kv), int(max_sel), int(n_splits),
        ),
    )
    mod.get_kernel("gqa6_int4_verify_m8_combine_q8_1_kernel").launch(
        (n_head_q, 8),
        (128,),
        (
            scratch_m8.partial_out, scratch_m8.partial_m, scratch_m8.partial_l,
            out_q8_m8, int(n_head_q), int(n_splits),
        ),
    )
    return out_q8_m8


# ============================================================================
# Python Wrappers — 4. DFlash2 Draft Helper Megakernels
# ============================================================================

def dflash2_noncausal_gqa6_attn_dctx(
    q_bf16: torch.Tensor,
    k_buf_bf16: torch.Tensor,
    v_buf_bf16: torch.Tensor,
    k_blk_bf16: torch.Tensor,
    v_blk_bf16: torch.Tensor,
    d_ctx_len: torch.Tensor,
    out_bf16: torch.Tensor,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """CUDAGraph-safe non-causal GQA 6:1 attention reading ONLY 0..d_ctx_len-1 + 8 block tokens."""
    if scale is None:
        scale = 1.0 / math.sqrt(128.0)
    _get_m8_module().get_kernel("dflash2_noncausal_gqa6_attn_dctx_kernel").launch(
        (n_head_q, 8),
        (32,),
        (
            q_bf16, k_buf_bf16, v_buf_bf16, k_blk_bf16, v_blk_bf16,
            d_ctx_len, out_bf16, int(n_head_q), int(n_head_kv), float(scale),
        ),
    )
    return out_bf16


def dflash2_candidate_select_greedy(
    anchor_tok_dev: torch.Tensor,
    pred_h_sel_f32: torch.Tensor,
    cand_ids_i32: torch.Tensor,
    unary_logits_f32: torch.Tensor,
    pred_cb_i8: torch.Tensor,
    pred_cb_sc: torch.Tensor,
    succ_cb_i8: torch.Tensor,
    succ_cb_sc: torch.Tensor,
    out_block_ids_8: torch.Tensor,
) -> torch.Tensor:
    """1-block GPU-only 7-step greedy CandidateSelector (ZERO CPU-GPU syncs, 100% CUDAGraph-safe!)."""
    D = int(pred_cb_i8.shape[1])
    C = int(cand_ids_i32.shape[1])
    anchor_is_i64 = 1 if anchor_tok_dev.dtype == torch.int64 else 0
    out_is_i64 = 1 if out_block_ids_8.dtype == torch.int64 else 0
    sc_is_f16 = 1 if pred_cb_sc.dtype == torch.float16 else 0
    _get_m8_module().get_kernel("dflash2_candidate_select_greedy_kernel").launch(
        (1,),
        (256,),
        (
            anchor_tok_dev, pred_h_sel_f32, cand_ids_i32, unary_logits_f32,
            pred_cb_i8, pred_cb_sc, succ_cb_i8, succ_cb_sc, out_block_ids_8,
            int(D), int(C), int(anchor_is_i64), int(out_is_i64), int(sc_is_f16),
        ),
    )
    return out_block_ids_8


_TOPK16_SCRATCH: dict = {}


def _get_topk16_scratch(device: torch.device, R: int) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, R)
    entry = _TOPK16_SCRATCH.get(key)
    if entry is None:
        cand_vals = torch.empty((R, 128 * 16), device=device, dtype=torch.float32)
        cand_ids = torch.empty((R, 128 * 16), device=device, dtype=torch.int32)
        entry = (cand_vals, cand_ids)
        _TOPK16_SCRATCH[key] = entry
    return entry


def topk16_bf16_rows7(
    logits_bf16: torch.Tensor,
    out_ids_i32: torch.Tensor,
    out_vals_f32: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 2-stage parallel block-reduce Top-16 over [R, V] BF16 logits (~0.2 ms, CUDAGraph-safe)."""
    R, V = int(logits_bf16.shape[0]), int(logits_bf16.shape[1])
    cand_vals, cand_ids = _get_topk16_scratch(logits_bf16.device, R)
    mod = _get_m8_module()
    mod.get_kernel("topk16_bf16_stage1_kernel").launch(
        (128, R),
        (256,),
        (logits_bf16, cand_vals, cand_ids, int(V)),
    )
    mod.get_kernel("topk16_bf16_stage2_kernel").launch(
        (R,),
        (256,),
        (cand_vals, cand_ids, out_ids_i32, out_vals_f32),
    )
    return out_ids_i32, out_vals_f32


def dflash2_grouped_conv_q8(
    x_bf16: torch.Tensor,
    delta_bf16: torch.Tensor,
    base_bf16: torch.Tensor,
    out_q8: torch.Tensor,
) -> torch.Tensor:
    """1-launch fused 2-tap DFlashGroupedConv + BlockQ8_1 quantization ([B, 3072] -> [B, 96*36], CUDAGraph-safe)."""
    B, H = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    n_g32 = H // 32
    _get_m8_module().get_kernel("dflash2_grouped_conv_q8_kernel").launch(
        ((n_g32 + 3) // 4, B),
        (128,),
        (x_bf16, delta_bf16, base_bf16, out_q8, int(H)),
    )
    return out_q8


def dflash2_grouped_conv_add_res(
    x_bf16: torch.Tensor,
    delta_bf16: torch.Tensor,
    base_bf16: torch.Tensor,
    res_bf16: torch.Tensor,
    out_bf16: torch.Tensor,
) -> torch.Tensor:
    """1-launch fused 2-tap DFlashGroupedConv + BF16 residual add ([B, 3072], CUDAGraph-safe)."""
    B, H = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    _get_m8_module().get_kernel("dflash2_grouped_conv_add_res_kernel").launch(
        ((H + 255) // 256, B),
        (256,),
        (x_bf16, delta_bf16, base_bf16, res_bf16, out_bf16, int(H)),
    )
    return out_bf16


__all__ = [
    "q4_1_dp4a_gemv_t8",
    "q4_1_gemv_add_res_t8",
    "q4_1_fused_qkv_t8",
    "q4_1_fused_gate_up_swiglu_q8_1_t8",
    "q3_1_g64_dp4a_gemv_t8",
    "q3_1_g64_gemv_add_res_t8",
    "q3_1_g64_fused_qkv_t8",
    "q3_1_g64_fused_gate_up_swiglu_q8_1_t8",
    "rope_kv_int4_write_t8_dpos",
    "quest_update_accepted_all_layers_dpos",
    "GQA6Int4VerifyM8Scratch",
    "gqa6_int4_verify_m8_sparse_attn_dpos",
    "dflash2_noncausal_gqa6_attn_dctx",
    "dflash2_candidate_select_greedy",
    "topk16_bf16_rows7",
    "dflash2_grouped_conv_q8",
    "dflash2_grouped_conv_add_res",
]
