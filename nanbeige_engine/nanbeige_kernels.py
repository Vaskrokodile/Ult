"""Track 4 (Nanbeige4.3-3B) Wave 1 CUDA Megakernels for sm_86 (RTX 3060, NVRTC 12.4).

Exact Nanbeige4.3-3B geometry:
  hidden_size=3072 (96*32), intermediate_size=10752 (336*32), n_head_q=48, n_head_kv=8 (GQA 6:1),
  head_dim=128, q_dim=6144, kv_dim=1024, rms_norm_eps=1e-5, n_logical_layers=44.

Implemented kernels (100% header-free NVRTC 12.4 + nvcuda.dll, 100% CUDAGraph-safe):
  1. Asymmetric Group-32 Q4_1 + even/odd BlockQ8_1 (1-cycle hardware dp4a.s32.s32):
     - `quantize_q4_1_gpu`, `quantize_x_q8_1`, `rmsnorm_q8_1`
     - `q4_1_dp4a_gemv`, `q4_1_gemv_add_res` (T in {1,2,3,4}, 1-read weight reuse)
     - `q4_1_fused_qkv_gemv` (1-launch Q+K+V, T in {1,2,3,4})
     - `q4_1_fused_gate_up_swiglu_q8_1` (1-launch Gate+Up+SwiGLU+Q8_1, T in {1,2,3,4})
  2. 128K Group-32 INT4 Paged KV + Block-32 Quest INT8 Page Indexer + GQA 6:1 Shared-KV dp4a:
     - `rope_kv_int4_write_quest_dpos`, `build_quest_pages_from_k_int4`
     - `quest_page_select_dpos`
     - `gqa6_int4_sparse_attn_dpos` (with `GQA6Int4Scratch`)
  3. Autonomous GPU-feedback decode helpers:
     - `advance_d_pos`, `embed_q4_1_lookup`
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

from cuda_runtime import CudaModule, compile_and_load

PTX_CACHE_DIR_NANBEIGE = r"E:\polynomial-for-AI\nanbeige_engine\.ptx_cache"
Q8_1_BLOCK_ELEMS = 32
Q8_1_BLOCK_BYTES = 36

_NANBEIGE_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];  // even/odd interleaved: qs[2k]=[q(8k+0,2,4,6)], qs[2k+1]=[q(8k+1,3,5,7)]
};

__device__ __forceinline__ int nb_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float nb_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short nb_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float nb_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float nb_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float nb_warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float nb_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float nb_block_sum_256(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    v = nb_warp_sum_down(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) {
        tot = nb_warp_sum_down(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

// Warp-level Group-32 quantization into even/odd-interleaved BlockQ8_1 (matches Q4_1 nibbles!)
__device__ __forceinline__ void nb_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = nb_warp_max_xor(fabsf(v));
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
        dst->d_f16 = nb_f32_to_f16(d_sc);
        dst->s_f16 = nb_f32_to_f16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// 1. quantize_x_q8_1_nb_kernel & rmsnorm_q8_1_nb_kernel
// ============================================================================
extern "C" __global__ void quantize_x_q8_1_nb_kernel(
    const void* __restrict__ x_ptr,
    BlockQ8_1* __restrict__ out_q8,
    int n_blocks_total,
    int x_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk_idx = blockIdx.x * 4 + warp_id;
    if (blk_idx >= n_blocks_total) return;

    long long elem_idx = (long long)blk_idx * 32 + lane;
    float val = x_is_bf16
        ? bf16_to_f32(__ldg(((const unsigned short*)x_ptr) + elem_idx))
        : __ldg(((const float*)x_ptr) + elem_idx);
    nb_warp_quantize_q8_1(val, lane, out_q8 + blk_idx);
}

// Grid: (T,), Block: (256,) -> caches x in registers for K <= 4096 (12 groups/warp for K=3072)
extern "C" __global__ void rmsnorm_q8_1_nb_kernel(
    const unsigned short* __restrict__ x_bf16,
    const unsigned short* __restrict__ norm_w_bf16,
    BlockQ8_1* __restrict__ out_q8,
    int K,
    float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_groups = K >> 5;

    const unsigned short* x_row = x_bf16 + (long long)t * K;
    BlockQ8_1* q_row = out_q8 + (long long)t * n_groups;

    float x_cache[16];
    float sum_sq = 0.0f;
    int ci = 0;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float xv = bf16_to_f32(__ldg(x_row + j));
        if (ci < 16) x_cache[ci] = xv;
        ci++;
        sum_sq = fmaf(xv, xv, sum_sq);
    }

    __shared__ float smem[8];
    float tot_sq = nb_block_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(tot_sq / (float)K + eps);

    ci = 0;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float xv = (ci < 16) ? x_cache[ci] : bf16_to_f32(__ldg(x_row + j));
        ci++;
        float val = xv * inv_rms * bf16_to_f32(__ldg(norm_w_bf16 + j));
        nb_warp_quantize_q8_1(val, lane, q_row + g);
    }
}

// Plain BF16 RMSNorm (for loop-end self.norm(h), supports [K] or [T, K] BF16)
extern "C" __global__ void rmsnorm_bf16_nb_kernel(
    const unsigned short* __restrict__ x_bf16,
    const unsigned short* __restrict__ norm_w_bf16,
    unsigned short* __restrict__ out_bf16,
    int K,
    float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const unsigned short* x_row = x_bf16 + (long long)t * K;
    unsigned short* o_row = out_bf16 + (long long)t * K;

    float x_cache[16];
    float sum_sq = 0.0f;
    int ci = 0;
    for (int j = tid; j < K; j += 256) {
        float xv = bf16_to_f32(__ldg(x_row + j));
        if (ci < 16) x_cache[ci] = xv;
        ci++;
        sum_sq = fmaf(xv, xv, sum_sq);
    }

    __shared__ float smem[8];
    float tot_sq = nb_block_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(tot_sq / (float)K + eps);

    ci = 0;
    for (int j = tid; j < K; j += 256) {
        float xv = (ci < 16) ? x_cache[ci] : bf16_to_f32(__ldg(x_row + j));
        ci++;
        o_row[j] = f32_to_bf16(xv * inv_rms * bf16_to_f32(__ldg(norm_w_bf16 + j)));
    }
}

// ============================================================================
// 2. Asymmetric Group-32 Q4_1 __dp4a GEMV (1-read weight reuse over T=1..4)
//    w = q * s + m  =>  dot(w, x) = (s * d_x) * dp4a(q, qs) + m * s_x
// ============================================================================
__device__ __forceinline__ float q4_1_group32_dot(
    uint4 v,
    float s,
    float m,
    const BlockQ8_1* __restrict__ bq
) {
    int dot = 0;
    dot = nb_dp4a((int)(v.x & 0x0F0F0F0Fu),        __ldg(&bq->qs[0]), dot);
    dot = nb_dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[1]), dot);
    dot = nb_dp4a((int)(v.y & 0x0F0F0F0Fu),        __ldg(&bq->qs[2]), dot);
    dot = nb_dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[3]), dot);
    dot = nb_dp4a((int)(v.z & 0x0F0F0F0Fu),        __ldg(&bq->qs[4]), dot);
    dot = nb_dp4a((int)((v.z >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[5]), dot);
    dot = nb_dp4a((int)(v.w & 0x0F0F0F0Fu),        __ldg(&bq->qs[6]), dot);
    dot = nb_dp4a((int)((v.w >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[7]), dot);
    float dx = nb_f16_to_f32(__ldg(&bq->d_f16));
    float sx = nb_f16_to_f32(__ldg(&bq->s_f16));
    return fmaf(s * dx, (float)dot, m * sx);
}

template <int BT, int ADD_RES>
__device__ __forceinline__ void q4_1_dp4a_gemv_impl(
    const unsigned char* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16,
    int N, int K, int T
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    int n_groups = K >> 5;
    const uint4* row_q4 = (const uint4*)(w_q4 + (long long)row * (long long)n_groups * 16);
    const unsigned short* row_sc = w_sc + (long long)row * n_groups;
    const unsigned short* row_mn = w_mn + (long long)row * n_groups;

    float acc[BT == 1 ? 1 : 4];
    #pragma unroll
    for (int t = 0; t < (BT == 1 ? 1 : 4); ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        uint4 v = __ldg(row_q4 + g);
        float s = nb_f16_to_f32(__ldg(row_sc + g));
        float m = nb_f16_to_f32(__ldg(row_mn + g));
        if (BT == 1) {
            acc[0] += q4_1_group32_dot(v, s, m, x_q8 + g);
        } else {
            for (int t = 0; t < T; ++t) {
                acc[t] += q4_1_group32_dot(v, s, m, x_q8 + (long long)t * n_groups + g);
            }
        }
    }

    if (BT == 1) {
        float val = nb_warp_sum_down(acc[0]);
        if (lane == 0) {
            if (ADD_RES) val += bf16_to_f32(out_bf16[row]);
            out_bf16[row] = f32_to_bf16(val);
        }
    } else {
        for (int t = 0; t < T; ++t) {
            float val = nb_warp_sum_down(acc[t]);
            if (lane == 0) {
                long long idx = (long long)t * N + row;
                if (ADD_RES) val += bf16_to_f32(out_bf16[idx]);
                out_bf16[idx] = f32_to_bf16(val);
            }
        }
    }
}

extern "C" __global__ void q4_1_gemv_t1_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16, int N, int K, int T
) { q4_1_dp4a_gemv_impl<1, 0>(w_q4, w_sc, w_mn, x_q8, out_bf16, N, K, 1); }

extern "C" __global__ void q4_1_gemv_tm_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16, int N, int K, int T
) { q4_1_dp4a_gemv_impl<0, 0>(w_q4, w_sc, w_mn, x_q8, out_bf16, N, K, T); }

extern "C" __global__ void q4_1_gemv_add_res_t1_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ res_bf16, int N, int K, int T
) { q4_1_dp4a_gemv_impl<1, 1>(w_q4, w_sc, w_mn, x_q8, res_bf16, N, K, 1); }

extern "C" __global__ void q4_1_gemv_add_res_tm_kernel(
    const unsigned char* __restrict__ w_q4, const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn, const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ res_bf16, int N, int K, int T
) { q4_1_dp4a_gemv_impl<0, 1>(w_q4, w_sc, w_mn, x_q8, res_bf16, N, K, T); }

// ============================================================================
// 3. Fused 1-Launch Q+K+V Q4_1 __dp4a GEMV (zero weight concat needed!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void q4_1_fused_qkv_impl(
    const unsigned char* __restrict__ wq_q4, const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_q4, const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_q4, const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 4 + warp_id;
    int total_rows = q_dim + 2 * kv_dim;
    if (g_row >= total_rows) return;

    const unsigned char* w_q4;
    const unsigned short* w_sc;
    const unsigned short* w_mn;
    unsigned short* dst;
    int local_row, dst_stride;

    if (g_row < q_dim) {
        w_q4 = wq_q4; w_sc = wq_sc; w_mn = wq_mn; dst = q_out;
        local_row = g_row; dst_stride = q_dim;
    } else if (g_row < q_dim + kv_dim) {
        w_q4 = wk_q4; w_sc = wk_sc; w_mn = wk_mn; dst = k_out;
        local_row = g_row - q_dim; dst_stride = kv_dim;
    } else {
        w_q4 = wv_q4; w_sc = wv_sc; w_mn = wv_mn; dst = v_out;
        local_row = g_row - q_dim - kv_dim; dst_stride = kv_dim;
    }

    int n_groups = K >> 5;
    const uint4* row_q4 = (const uint4*)(w_q4 + (long long)local_row * (long long)n_groups * 16);
    const unsigned short* row_sc = w_sc + (long long)local_row * n_groups;
    const unsigned short* row_mn = w_mn + (long long)local_row * n_groups;

    float acc[BT == 1 ? 1 : 4];
    #pragma unroll
    for (int t = 0; t < (BT == 1 ? 1 : 4); ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        uint4 v = __ldg(row_q4 + g);
        float s = nb_f16_to_f32(__ldg(row_sc + g));
        float m = nb_f16_to_f32(__ldg(row_mn + g));
        if (BT == 1) {
            acc[0] += q4_1_group32_dot(v, s, m, x_q8 + g);
        } else {
            for (int t = 0; t < T; ++t) {
                acc[t] += q4_1_group32_dot(v, s, m, x_q8 + (long long)t * n_groups + g);
            }
        }
    }

    if (BT == 1) {
        float val = nb_warp_sum_down(acc[0]);
        if (lane == 0) dst[local_row] = f32_to_bf16(val);
    } else {
        for (int t = 0; t < T; ++t) {
            float val = nb_warp_sum_down(acc[t]);
            if (lane == 0) dst[(long long)t * dst_stride + local_row] = f32_to_bf16(val);
        }
    }
}

extern "C" __global__ void q4_1_fused_qkv_t1_kernel(
    const unsigned char* __restrict__ wq_q4, const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_q4, const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_q4, const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
) { q4_1_fused_qkv_impl<1>(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, x_q8, q_out, k_out, v_out, q_dim, kv_dim, K, 1); }

extern "C" __global__ void q4_1_fused_qkv_tm_kernel(
    const unsigned char* __restrict__ wq_q4, const unsigned short* __restrict__ wq_sc, const unsigned short* __restrict__ wq_mn,
    const unsigned char* __restrict__ wk_q4, const unsigned short* __restrict__ wk_sc, const unsigned short* __restrict__ wk_mn,
    const unsigned char* __restrict__ wv_q4, const unsigned short* __restrict__ wv_sc, const unsigned short* __restrict__ wv_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ q_out, unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
    int q_dim, int kv_dim, int K, int T
) { q4_1_fused_qkv_impl<0>(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, x_q8, q_out, k_out, v_out, q_dim, kv_dim, K, T); }

// ============================================================================
// 4. Fused 1-Launch Gate + Up + SwiGLU + BlockQ8_1 (SMEM-cached x_q8, T=1..4!)
//    Grid: (N / 32,), Block: (256,) -> 8 warps = 4 rows/warp = 32 rows/CTA!
// ============================================================================
template <int BT>
__device__ __forceinline__ void q4_1_fused_gate_up_swiglu_q8_1_impl(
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
    int n_groups = K >> 5;       // 96 for K=3072
    int n_out_grps = N >> 5;     // 336 for N=10752

    __shared__ BlockQ8_1 s_x[BT == 1 ? 1 : 4][96];
    __shared__ float sm_act[BT == 1 ? 1 : 4][32];

    if (K == 3072) {
        int tot_blks = (BT == 1 ? 1 : T) * 96;
        for (int idx = tid; idx < tot_blks; idx += 256) {
            int t_i = idx / 96;
            int g_i = idx - t_i * 96;
            s_x[t_i][g_i] = x_q8[t_i * 96 + g_i];
        }
        __syncthreads();
    }

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        int local_r = warp_id * 4 + r;
        int row = row_base + local_r;
        const uint4* rg_q4 = (const uint4*)(wg_q4 + (long long)row * (long long)n_groups * 16);
        const unsigned short* rg_sc = wg_sc + (long long)row * n_groups;
        const unsigned short* rg_mn = wg_mn + (long long)row * n_groups;
        const uint4* ru_q4 = (const uint4*)(wu_q4 + (long long)row * (long long)n_groups * 16);
        const unsigned short* ru_sc = wu_sc + (long long)row * n_groups;
        const unsigned short* ru_mn = wu_mn + (long long)row * n_groups;

        float acc_g[BT == 1 ? 1 : 4];
        float acc_u[BT == 1 ? 1 : 4];
        #pragma unroll
        for (int t = 0; t < (BT == 1 ? 1 : 4); ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

        for (int g = lane; g < n_groups; g += 32) {
            uint4 vg = __ldg(rg_q4 + g);
            float sg = nb_f16_to_f32(__ldg(rg_sc + g));
            float mg = nb_f16_to_f32(__ldg(rg_mn + g));
            uint4 vu = __ldg(ru_q4 + g);
            float su = nb_f16_to_f32(__ldg(ru_sc + g));
            float mu = nb_f16_to_f32(__ldg(ru_mn + g));

            if (BT == 1) {
                const BlockQ8_1* bq = (K == 3072) ? &s_x[0][g] : (x_q8 + g);
                int u0 = bq->qs[0], u1 = bq->qs[1], u2 = bq->qs[2], u3 = bq->qs[3];
                int u4 = bq->qs[4], u5 = bq->qs[5], u6 = bq->qs[6], u7 = bq->qs[7];
                float dx = nb_f16_to_f32(bq->d_f16);
                float sx = nb_f16_to_f32(bq->s_f16);

                int dg = 0;
                dg = nb_dp4a((int)(vg.x & 0x0F0F0F0Fu), u0, dg); dg = nb_dp4a((int)((vg.x >> 4) & 0x0F0F0F0Fu), u1, dg);
                dg = nb_dp4a((int)(vg.y & 0x0F0F0F0Fu), u2, dg); dg = nb_dp4a((int)((vg.y >> 4) & 0x0F0F0F0Fu), u3, dg);
                dg = nb_dp4a((int)(vg.z & 0x0F0F0F0Fu), u4, dg); dg = nb_dp4a((int)((vg.z >> 4) & 0x0F0F0F0Fu), u5, dg);
                dg = nb_dp4a((int)(vg.w & 0x0F0F0F0Fu), u6, dg); dg = nb_dp4a((int)((vg.w >> 4) & 0x0F0F0F0Fu), u7, dg);
                acc_g[0] += fmaf(sg * dx, (float)dg, mg * sx);

                int du = 0;
                du = nb_dp4a((int)(vu.x & 0x0F0F0F0Fu), u0, du); du = nb_dp4a((int)((vu.x >> 4) & 0x0F0F0F0Fu), u1, du);
                du = nb_dp4a((int)(vu.y & 0x0F0F0F0Fu), u2, du); du = nb_dp4a((int)((vu.y >> 4) & 0x0F0F0F0Fu), u3, du);
                du = nb_dp4a((int)(vu.z & 0x0F0F0F0Fu), u4, du); du = nb_dp4a((int)((vu.z >> 4) & 0x0F0F0F0Fu), u5, du);
                du = nb_dp4a((int)(vu.w & 0x0F0F0F0Fu), u6, du); du = nb_dp4a((int)((vu.w >> 4) & 0x0F0F0F0Fu), u7, du);
                acc_u[0] += fmaf(su * dx, (float)du, mu * sx);
            } else {
                for (int t = 0; t < T; ++t) {
                    const BlockQ8_1* bq = (K == 3072) ? &s_x[t][g] : (x_q8 + (long long)t * n_groups + g);
                    int u0 = bq->qs[0], u1 = bq->qs[1], u2 = bq->qs[2], u3 = bq->qs[3];
                    int u4 = bq->qs[4], u5 = bq->qs[5], u6 = bq->qs[6], u7 = bq->qs[7];
                    float dx = nb_f16_to_f32(bq->d_f16);
                    float sx = nb_f16_to_f32(bq->s_f16);

                    int dg = 0;
                    dg = nb_dp4a((int)(vg.x & 0x0F0F0F0Fu), u0, dg); dg = nb_dp4a((int)((vg.x >> 4) & 0x0F0F0F0Fu), u1, dg);
                    dg = nb_dp4a((int)(vg.y & 0x0F0F0F0Fu), u2, dg); dg = nb_dp4a((int)((vg.y >> 4) & 0x0F0F0F0Fu), u3, dg);
                    dg = nb_dp4a((int)(vg.z & 0x0F0F0F0Fu), u4, dg); dg = nb_dp4a((int)((vg.z >> 4) & 0x0F0F0F0Fu), u5, dg);
                    dg = nb_dp4a((int)(vg.w & 0x0F0F0F0Fu), u6, dg); dg = nb_dp4a((int)((vg.w >> 4) & 0x0F0F0F0Fu), u7, dg);
                    acc_g[t] += fmaf(sg * dx, (float)dg, mg * sx);

                    int du = 0;
                    du = nb_dp4a((int)(vu.x & 0x0F0F0F0Fu), u0, du); du = nb_dp4a((int)((vu.x >> 4) & 0x0F0F0F0Fu), u1, du);
                    du = nb_dp4a((int)(vu.y & 0x0F0F0F0Fu), u2, du); du = nb_dp4a((int)((vu.y >> 4) & 0x0F0F0F0Fu), u3, du);
                    du = nb_dp4a((int)(vu.z & 0x0F0F0F0Fu), u4, du); du = nb_dp4a((int)((vu.z >> 4) & 0x0F0F0F0Fu), u5, du);
                    du = nb_dp4a((int)(vu.w & 0x0F0F0F0Fu), u6, du); du = nb_dp4a((int)((vu.w >> 4) & 0x0F0F0F0Fu), u7, du);
                    acc_u[t] += fmaf(su * dx, (float)du, mu * sx);
                }
            }
        }

        if (BT == 1) {
            float gv = nb_warp_sum_down(acc_g[0]);
            float uv = nb_warp_sum_down(acc_u[0]);
            if (lane == 0) sm_act[0][local_r] = nb_silu(gv) * uv;
        } else {
            for (int t = 0; t < T; ++t) {
                float gv = nb_warp_sum_down(acc_g[t]);
                float uv = nb_warp_sum_down(acc_u[t]);
                if (lane == 0) sm_act[t][local_r] = nb_silu(gv) * uv;
            }
        }
    }
    __syncthreads();

    if (BT == 1) {
        if (warp_id == 0) nb_warp_quantize_q8_1(sm_act[0][lane], lane, out_q8 + grp_out);
    } else {
        if (warp_id < T) nb_warp_quantize_q8_1(sm_act[warp_id][lane], lane, out_q8 + (long long)warp_id * n_out_grps + grp_out);
    }
}

extern "C" __global__ void q4_1_fused_gate_up_swiglu_q8_1_t1_kernel(
    const unsigned char* __restrict__ wg_q4, const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_q4, const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8, BlockQ8_1* __restrict__ out_q8, int N, int K, int T
) { q4_1_fused_gate_up_swiglu_q8_1_impl<1>(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, out_q8, N, K, 1); }

extern "C" __global__ void q4_1_fused_gate_up_swiglu_q8_1_tm_kernel(
    const unsigned char* __restrict__ wg_q4, const unsigned short* __restrict__ wg_sc, const unsigned short* __restrict__ wg_mn,
    const unsigned char* __restrict__ wu_q4, const unsigned short* __restrict__ wu_sc, const unsigned short* __restrict__ wu_mn,
    const BlockQ8_1* __restrict__ x_q8, BlockQ8_1* __restrict__ out_q8, int N, int K, int T
) { q4_1_fused_gate_up_swiglu_q8_1_impl<0>(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, out_q8, N, K, T); }

// ============================================================================
// 5. 128K Group-32 INT4 Paged KV + Block-32 Quest INT8 Page Indexer + GQA 6:1
// ============================================================================

// 5A. RoPE (NeoX half-split, head_dim=128) + INT4 KV Write + Quest INT8 Page Update
// Grid: (n_head_q + n_head_kv,) = (56,), Block: (128,) -> 4 warps = 4 Group-32s!
extern "C" __global__ void rope_kv_int4_write_quest_dpos_kernel(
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
    int n_head_q,
    int n_head_kv
) {
    int blk = blockIdx.x;
    int d = threadIdx.x;     // 0..127
    int lane = d & 31;
    int warp = d >> 5;       // 0..3 (Group-32 index)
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

        // Group-32 Symmetric INT4 K Quantize ([-7..+7] + 8 in [1..15])
        float k_amax = nb_warp_max_xor(fabsf(kr));
        float ks = fmaxf(k_amax * (1.0f / 7.0f), 1e-8f);
        int kq = __float2int_rn(kr / ks);
        kq = max(-7, min(7, kq)) + 8;
        int kq_odd = __shfl_down_sync(0xffffffffu, kq, 1);

        long long kv_slot = (long long)pos * n_head_kv + kh;
        if ((lane & 1) == 0) {
            k_int4[kv_slot * 64 + (d >> 1)] = (unsigned char)((kq & 0xFu) | ((kq_odd & 0xFu) << 4));
        }
        if (lane == 0) {
            k_sc_f16[kv_slot * 4 + warp] = nb_f32_to_f16(ks);
        }

        // Group-32 Symmetric INT4 V Quantize
        float xv = bf16_to_f32(__ldg(v_bf16 + kh * 128 + d));
        float v_amax = nb_warp_max_xor(fabsf(xv));
        float vs = fmaxf(v_amax * (1.0f / 7.0f), 1e-8f);
        int vq = __float2int_rn(xv / vs);
        vq = max(-7, min(7, vq)) + 8;
        int vq_odd = __shfl_down_sync(0xffffffffu, vq, 1);
        if ((lane & 1) == 0) {
            v_int4[kv_slot * 64 + (d >> 1)] = (unsigned char)((vq & 0xFu) | ((vq_odd & 0xFu) << 4));
        }
        if (lane == 0) {
            v_sc_f16[kv_slot * 4 + warp] = nb_f32_to_f16(vs);
        }

        // Block-32 Quest INT8 Page Bounds Update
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
            if (d == 0) k_psc_f16[p_slot] = nb_f32_to_f16(psc);
        } else if (off < 31) {
            float psc = nb_f16_to_f32(k_psc_f16[p_slot]);
            int qi = max(-127, min(127, __float2int_rn(kr / psc)));
            int mn = (int)k_pmin_i8[p_slot * 128 + d];
            int mx = (int)k_pmax_i8[p_slot * 128 + d];
            if (qi < mn) k_pmin_i8[p_slot * 128 + d] = (signed char)qi;
            if (qi > mx) k_pmax_i8[p_slot * 128 + d] = (signed char)qi;
        } else {
            // Page closes (off == 31): recompute exact tight bounds from all 32 INT4 tokens!
            __syncthreads();
            float fmin = 1e30f;
            float fmax = -1e30f;
            int byte_i = d >> 1;
            int nib_sh = (d & 1) << 2;
            int t_base = page << 5;
            for (int t = 0; t < 32; ++t) {
                long long s_t = (long long)(t_base + t) * n_head_kv + kh;
                unsigned char kb = k_int4[s_t * 64 + byte_i];
                float ks_t = nb_f16_to_f32(k_sc_f16[s_t * 4 + warp]);
                float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * ks_t;
                fmin = fminf(fmin, kv);
                fmax = fmaxf(fmax, kv);
            }
            float local_am = nb_warp_max_xor(fmaxf(fabsf(fmin), fabsf(fmax)));
            if (lane == 0) sm_red[warp] = local_am;
            __syncthreads();
            float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
            float psc = fmaxf(p_amax * (1.0f / 127.0f), 1e-6f);
            k_pmin_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmin / psc)));
            k_pmax_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmax / psc)));
            if (d == 0) k_psc_f16[p_slot] = nb_f32_to_f16(psc);
        }
    }
}

// 5A-helper: Build Quest INT8 pages from existing INT4 KV cache (for prefill / 128K tests)
// Grid: (n_pages, n_head_kv), Block: (128,)
extern "C" __global__ void build_quest_pages_from_k_int4_kernel(
    const unsigned char* __restrict__ k_int4,
    const unsigned short* __restrict__ k_sc_f16,
    signed char* __restrict__ k_pmin_i8,
    signed char* __restrict__ k_pmax_i8,
    unsigned short* __restrict__ k_psc_f16,
    int n_tokens,
    int n_head_kv
) {
    int page = blockIdx.x;
    int kh = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;
    int byte_i = d >> 1;
    int nib_sh = (d & 1) << 2;
    int t_start = page << 5;
    int t_end = min(t_start + 32, n_tokens);

    float fmin = 1e30f;
    float fmax = -1e30f;
    for (int t = t_start; t < t_end; ++t) {
        long long s_t = (long long)t * n_head_kv + kh;
        unsigned char kb = __ldg(k_int4 + s_t * 64 + byte_i);
        float ks = nb_f16_to_f32(__ldg(k_sc_f16 + s_t * 4 + warp));
        float kv = (float)((int)((kb >> nib_sh) & 0xFu) - 8) * ks;
        fmin = fminf(fmin, kv);
        fmax = fmaxf(fmax, kv);
    }
    __shared__ float sm_red[4];
    float local_am = nb_warp_max_xor(fmaxf(fabsf(fmin), fabsf(fmax)));
    if (lane == 0) sm_red[warp] = local_am;
    __syncthreads();
    float p_amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
    float psc = fmaxf(p_amax * (1.0f / 127.0f), 1e-6f);
    long long p_slot = (long long)page * n_head_kv + kh;
    k_pmin_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmin / psc)));
    k_pmax_i8[p_slot * 128 + d] = (signed char)max(-127, min(127, __float2int_rn(fmax / psc)));
    if (d == 0) k_psc_f16[p_slot] = nb_f32_to_f16(psc);
}

// 5B. Wave 1B 2-Stage Parallel Block-32 Quest INT8 Page Selector
// Stage 1: Grid=(n_head_kv=8, 16) = 128 CTAs saturating all 28 SMs!
//          Scores 4096/16 = 256 pages/CTA -> selects Top-8 per split = 128 candidates/head.
extern "C" __global__ void quest_page_score_split_kernel(
    const float* __restrict__ q_rot,              // [48, 128] FP32
    const signed char* __restrict__ k_pmin_i8,    // [max_pages, 8, 128] INT8
    const signed char* __restrict__ k_pmax_i8,    // [max_pages, 8, 128] INT8
    const unsigned short* __restrict__ k_psc_f16, // [max_pages, 8] UINT16
    const int* __restrict__ d_pos,                // [1] INT32
    float* __restrict__ cand_scores,              // [8, 128] FP32 (16 splits * 8)
    int* __restrict__ cand_ids,                   // [8, 128] INT32
    int n_head_kv,
    int top_p,
    int sink_pages,
    int local_pages
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;  // 0..15
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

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

    __shared__ float sm_qhi[128];
    __shared__ float sm_qlo[128];
    __shared__ float sm_sc[256];
    __shared__ float sm_bval[8];
    __shared__ int sm_bidx[8];

    if (tid < 128) {
        float qhi = -1e30f;
        float qlo = 1e30f;
        #pragma unroll
        for (int qh = 0; qh < 6; ++qh) {
            float qv = __ldg(q_rot + (kh * 6 + qh) * 128 + tid);
            qhi = fmaxf(qhi, qv);
            qlo = fminf(qlo, qv);
        }
        sm_qhi[tid] = qhi;
        sm_qlo[tid] = qlo;
    }
    __syncthreads();

    // Score slice pages in parallel (1 warp per page -> 32 lanes * 4 dims = 128-byte coalesced!)
    for (int i = warp; i < slice_len; i += 8) {
        int p = p_start + i;
        long long p_slot = (long long)p * n_head_kv + kh;
        float psc = nb_f16_to_f32(__ldg(k_psc_f16 + p_slot));
        int mn4 = __ldg((const int*)(k_pmin_i8 + p_slot * 128 + lane * 4));
        int mx4 = __ldg((const int*)(k_pmax_i8 + p_slot * 128 + lane * 4));

        float part = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane * 4 + k;
            float mn = (float)((signed char)((mn4 >> (8 * k)) & 0xFF));
            float mx = (float)((signed char)((mx4 >> (8 * k)) & 0xFF));
            float qh = sm_qhi[d];
            float ql = sm_qlo[d];
            part += fmaxf(fmaxf(qh * mn, qh * mx), fmaxf(ql * mn, ql * mx));
        }
        float sc = nb_warp_sum_down(part) * psc;
        if (lane == 0) sm_sc[i] = sc;
    }
    __syncthreads();

    // Select Top-8 from this split's <=256 pages (1 element per thread!)
    int out_base = kh * 128 + sp * 8;
    float my_v = (tid < slice_len) ? sm_sc[tid] : -1e38f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = my_v;
        int bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_bval[warp] = bv; sm_bidx[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = sm_bval[0];
            int gi = sm_bidx[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_bval[w] > gv || (sm_bval[w] == gv && sm_bidx[w] < gi)) {
                    gv = sm_bval[w]; gi = sm_bidx[w];
                }
            }
            cand_scores[out_base + k] = gv;
            cand_ids[out_base + k] = (gi < slice_len) ? (p_start + gi) : -1;
            sm_bidx[0] = gi;
        }
        __syncthreads();
        if (tid == sm_bidx[0]) my_v = -1e38f;
    }
}

// Stage 2: Grid=(n_head_kv=8,), Block=(128,) -> merges 128 split candidates into final top_p + sink + local!
extern "C" __global__ void quest_page_merge_topk_kernel(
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
    int tid = threadIdx.x;  // 0..127
    int lane = tid & 31;
    int warp = tid >> 5;    // 0..3

    int pos = __ldg(d_pos);
    int n_pages = (pos >> 5) + 1;
    int max_sel = top_p + sink_pages + local_pages;
    int* out_row = sel_pages_out + (long long)kh * max_sel;

    if (n_pages <= max_sel) {
        for (int p = tid; p < n_pages; p += 128) out_row[p] = p;
        if (kh == 0 && tid == 0) d_n_pages_out[0] = n_pages;
        return;
    }

    int mid_end = n_pages - local_pages;
    if (tid < sink_pages) out_row[tid] = tid;
    if (tid < local_pages) out_row[sink_pages + top_p + tid] = mid_end + tid;

    float my_v = __ldg(cand_scores + kh * 128 + tid);
    int my_id = __ldg(cand_ids + kh * 128 + tid);

    __shared__ float sm_bval[4];
    __shared__ int sm_bidx[4];
    __shared__ int sm_bid[4];

    for (int k = 0; k < top_p; ++k) {
        float bv = my_v;
        int bi = tid;
        int pid = my_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            int op = __shfl_down_sync(0xffffffffu, pid, off);
            if (ov > bv || (ov == bv && op < pid)) { bv = ov; bi = oi; pid = op; }
        }
        if (lane == 0) { sm_bval[warp] = bv; sm_bidx[warp] = bi; sm_bid[warp] = pid; }
        __syncthreads();
        if (tid == 0) {
            float gv = sm_bval[0];
            int gi = sm_bidx[0];
            int gp = sm_bid[0];
            for (int w = 1; w < 4; ++w) {
                if (sm_bval[w] > gv || (sm_bval[w] == gv && sm_bid[w] < gp)) {
                    gv = sm_bval[w]; gi = sm_bidx[w]; gp = sm_bid[w];
                }
            }
            out_row[sink_pages + k] = gp;
            sm_bidx[0] = gi;
        }
        __syncthreads();
        if (tid == sm_bidx[0]) my_v = -1e38f;
    }
    if (kh == 0 && tid == 0) d_n_pages_out[0] = max_sel;
}

// 5C. Quantize Q_rot [48, 128] -> q_i8_4 [48, 32] int32 + q_sum8 [48, 32] + q_scale [48, 4]
// Grid: (48,), Block: (128,)
extern "C" __global__ void gqa6_quant_q_i8_kernel(
    const float* __restrict__ q_rot,        // [48, 128] FP32
    int* __restrict__ q_i8_4,               // [48, 32] INT32 (4 consecutive int8s per lane)
    int* __restrict__ q_sum8_lane,          // [48, 32] INT32 (8 * sum of 4 int8s)
    float* __restrict__ q_scale_f32,        // [48, 4]  FP32
    float kq_scale
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;  // 0..3 (Group-32)

    float qv = __ldg(q_rot + h * 128 + d) * kq_scale;
    float q_amax = nb_warp_max_xor(fabsf(qv));
    float qs = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
    float inv_qs = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(qv * inv_qs)));

    if (lane == 0) q_scale_f32[h * 4 + warp] = qs;

    int q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    int q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    int q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    if ((lane & 3) == 0) {
        int out_lane = d >> 2;  // 0..31
        q_i8_4[h * 32 + out_lane] = (qi & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        q_sum8_lane[h * 32 + out_lane] = 8 * (qi + q1 + q2 + q3);
    }
}

// 5D. GQA 6:1 Shared-KV Split-KV Flash-Decode over Selected Block-32 Pages (uint4 + dp4a!)
// Grid: (n_head_kv=8, n_splits=8) = 64 CTAs, Block: (192,) = 6 warps (6 Q heads!)
extern "C" __global__ void gqa6_int4_sparse_attn_split_kernel(
    const int* __restrict__ q_i8_4,              // [48, 32] INT32
    const int* __restrict__ q_sum8_lane,         // [48, 32] INT32
    const float* __restrict__ q_scale_f32,       // [48, 4]  FP32
    const unsigned char* __restrict__ k_int4,    // [max_ctx, 8, 64] UINT8
    const unsigned char* __restrict__ v_int4,    // [max_ctx, 8, 64] UINT8
    const unsigned short* __restrict__ k_sc_f16, // [max_ctx, 8, 4]  UINT16
    const unsigned short* __restrict__ v_sc_f16, // [max_ctx, 8, 4]  UINT16
    const int* __restrict__ sel_pages,           // [8, max_sel] INT32
    const int* __restrict__ d_n_pages,           // [1] INT32
    const int* __restrict__ d_pos,               // [1] INT32
    float* __restrict__ partial_out,             // [48, n_splits, 128] FP32
    float* __restrict__ partial_m,               // [48, n_splits] FP32
    float* __restrict__ partial_l,               // [48, n_splits] FP32
    int n_head_kv,
    int max_sel,
    int n_splits
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..5 -> Q head offset within GQA-6 group
    int lane = tid & 31;      // 0..31 -> 4 dims [4*lane .. 4*lane+3]
    int grp = lane >> 3;      // 0..3  -> Group-32 index
    int h = kh * 6 + warp_id;

    int n_pages = __ldg(d_n_pages);
    int pos = __ldg(d_pos);
    int chunk = (n_pages + n_splits - 1) / n_splits;
    int p_start = sp * chunk;
    int p_end = min(p_start + chunk, n_pages);

    int q4 = __ldg(q_i8_4 + h * 32 + lane);
    int q_sum8 = __ldg(q_sum8_lane + h * 32 + lane);
    float q_sc = __ldg(q_scale_f32 + h * 4 + grp);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    // 4.5 KB shared memory for full Block-32 page (TILE_T=32 -> 2x fewer __syncthreads!)
    __shared__ unsigned short sm_k[32][32];
    __shared__ unsigned short sm_v[32][32];
    __shared__ float sm_ks[32][4];
    __shared__ float sm_vs[32][4];

    for (int pi = p_start; pi < p_end; ++pi) {
        int page = __ldg(sel_pages + (long long)kh * max_sel + pi);
        int page_t0 = page << 5;
        int tile_len = min(32, pos - page_t0 + 1);
        if (tile_len <= 0) continue;

        // Cooperative 128-bit uint4 load of entire 32-token page (128 uint4 K + 128 uint4 V)
        for (int idx = tid; idx < 128; idx += 192) {
            int ti = idx >> 2;  // 0..31
            int u4 = idx & 3;   // 0..3
            if (ti < tile_len) {
                long long kv_slot = (long long)(page_t0 + ti) * n_head_kv + kh;
                uint4 kv = __ldg((const uint4*)(k_int4 + kv_slot * 64 + u4 * 16));
                unsigned int* dstk = (unsigned int*)(&sm_k[ti][u4 * 8]);
                dstk[0] = kv.x; dstk[1] = kv.y; dstk[2] = kv.z; dstk[3] = kv.w;
                sm_ks[ti][u4] = nb_f16_to_f32(__ldg(k_sc_f16 + kv_slot * 4 + u4));

                uint4 vv = __ldg((const uint4*)(v_int4 + kv_slot * 64 + u4 * 16));
                unsigned int* dstv = (unsigned int*)(&sm_v[ti][u4 * 8]);
                dstv[0] = vv.x; dstv[1] = vv.y; dstv[2] = vv.z; dstv[3] = vv.w;
                sm_vs[ti][u4] = nb_f16_to_f32(__ldg(v_sc_f16 + kv_slot * 4 + u4));
            }
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            unsigned int kw = (unsigned int)sm_k[ti][lane];
            int k4 = (int)((kw & 0x0Fu) | ((kw & 0xF0u) << 4) | ((kw & 0x0F00u) << 8) | ((kw & 0xF000u) << 12));
            int dot = nb_dp4a(k4, q4, 0);
            float part = (float)(dot - q_sum8) * (q_sc * sm_ks[ti][grp]);
            float score = nb_warp_sum_xor(part);

            float m_new = fmaxf(m_i, score);
            float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            float p_w = __expf(score - m_new);
            float pv_sc = p_w * sm_vs[ti][grp];

            unsigned int vw = (unsigned int)sm_v[ti][lane];
            acc0 = fmaf(alpha, acc0, pv_sc * (float)((int)((vw >>  0) & 0xFu) - 8));
            acc1 = fmaf(alpha, acc1, pv_sc * (float)((int)((vw >>  4) & 0xFu) - 8));
            acc2 = fmaf(alpha, acc2, pv_sc * (float)((int)((vw >>  8) & 0xFu) - 8));
            acc3 = fmaf(alpha, acc3, pv_sc * (float)((int)((vw >> 12) & 0xFu) - 8));

            l_i = fmaf(alpha, l_i, p_w);
            m_i = m_new;
        }
        __syncthreads();
    }

    long long p_base = (long long)h * n_splits + sp;
    float4* dst4 = (float4*)(partial_out + p_base * 128 + lane * 4);
    dst4[0] = make_float4(acc0, acc1, acc2, acc3);
    if (lane == 0) {
        partial_m[p_base] = m_i;
        partial_l[p_base] = l_i;
    }
}

// 5E. Combine Split-KV Partial Outputs -> out_bf16 [48, 128]
// Grid: (48,), Block: (128,)
extern "C" __global__ void gqa6_int4_combine_kernel(
    const float* __restrict__ partial_out,   // [48, n_splits, 128] FP32
    const float* __restrict__ partial_m,     // [48, n_splits] FP32
    const float* __restrict__ partial_l,     // [48, n_splits] FP32
    unsigned short* __restrict__ out_bf16,   // [48, 128] BF16
    int n_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x;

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
    out_bf16[h * 128 + d] = f32_to_bf16(val);
}

// ============================================================================
// 6. Autonomous GPU-Feedback Helpers: advance_d_pos + embed_q4_1_lookup
// ============================================================================
extern "C" __global__ void advance_d_pos_nb_kernel(int* __restrict__ d_pos) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_pos[0] += 1;
    }
}

extern "C" __global__ void embed_q4_1_lookup_kernel(
    const unsigned char* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const int* __restrict__ d_tok_id,
    unsigned short* __restrict__ out_bf16,
    int K
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K) return;
    int tok = __ldg(d_tok_id);
    int grp = j >> 5;
    int byte_i = j >> 1;
    int nib_sh = (j & 1) << 2;
    long long row_q4_off = (long long)tok * (K >> 1);
    long long row_sc_off = (long long)tok * (K >> 5);
    unsigned char qb = __ldg(w_q4 + row_q4_off + byte_i);
    int q = (int)((qb >> nib_sh) & 0xFu);
    float s = nb_f16_to_f32(__ldg(w_sc + row_sc_off + grp));
    float m = nb_f16_to_f32(__ldg(w_mn + row_sc_off + grp));
    out_bf16[j] = f32_to_bf16((float)q * s + m);
}
"""

_NB_MOD: Optional[CudaModule] = None


def _get_nb_module() -> CudaModule:
    global _NB_MOD
    if _NB_MOD is None:
        os.makedirs(PTX_CACHE_DIR_NANBEIGE, exist_ok=True)
        _NB_MOD = compile_and_load(
            _NANBEIGE_CUDA_SRC,
            name="nanbeige_wave1_kernels_v3",
            cache_dir=PTX_CACHE_DIR_NANBEIGE,
        )
    return _NB_MOD


def quantize_q4_1_gpu(w_bf16_or_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16/FP32 weight matrix to Asymmetric Group-32 Q4_1 (w_q4, w_sc, w_mn)."""
    if w_bf16_or_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got {tuple(w_bf16_or_f32.shape)}")
    N, K = int(w_bf16_or_f32.shape[0]), int(w_bf16_or_f32.shape[1])
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")

    w = w_bf16_or_f32.detach().float().view(N, K // 32, 32)
    w_min = w.amin(dim=-1)
    w_max = w.amax(dim=-1)
    w_sc = ((w_max - w_min) / 15.0).clamp(min=0.0).to(torch.float16)
    w_mn = w_min.to(torch.float16)

    s_f32 = w_sc.float().unsqueeze(-1)
    m_f32 = w_mn.float().unsqueeze(-1)
    inv_s = torch.where(s_f32 > 0, 1.0 / s_f32, torch.zeros_like(s_f32))
    q = torch.round((w - m_f32) * inv_s).clamp(0, 15).to(torch.uint8)
    w_q4 = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).reshape(N, K // 2).contiguous()
    return w_q4, w_sc.contiguous(), w_mn.contiguous()


def dequantize_q4_1_gpu(w_q4: torch.Tensor, w_sc: torch.Tensor, w_mn: torch.Tensor) -> torch.Tensor:
    """Exact FP32 dequantization reference for Asymmetric Group-32 Q4_1."""
    N, half_K = int(w_q4.shape[0]), int(w_q4.shape[1])
    K = half_K * 2
    q_even = (w_q4 & 0x0F).to(torch.float32)
    q_odd = ((w_q4 >> 4) & 0x0F).to(torch.float32)
    q = torch.stack([q_even, q_odd], dim=-1).view(N, K // 32, 32)
    return (q * w_sc.float().unsqueeze(-1) + w_mn.float().unsqueeze(-1)).reshape(N, K)


def quantize_x_q8_1(x: torch.Tensor, out_q8: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Quantize [..., K] BF16/FP32 tensor into even/odd BlockQ8_1 (36 B per 32 elems, CUDAGraph-safe)."""
    if not x.is_contiguous():
        x = x.contiguous()
    K = int(x.shape[-1])
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")
    row_bytes = (K // 32) * Q8_1_BLOCK_BYTES
    if out_q8 is None:
        out_q8 = torch.empty((*x.shape[:-1], row_bytes), device=x.device, dtype=torch.uint8)
    n_blks = x.numel() // 32
    x_is_bf16 = 1 if x.dtype == torch.bfloat16 else 0
    k = _get_nb_module().get_kernel("quantize_x_q8_1_nb_kernel")
    k.launch(((n_blks + 3) // 4,), (128,), (x, out_q8, int(n_blks), int(x_is_bf16)))
    return out_q8


def rmsnorm_bf16(
    x_bf16: torch.Tensor,
    norm_w_bf16: torch.Tensor,
    out_bf16: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Plain BF16 RMSNorm ([K] or [T, K] BF16 -> BF16, CUDAGraph-safe)."""
    if x_bf16.ndim == 1:
        T, K = 1, int(x_bf16.shape[0])
    elif x_bf16.ndim == 2:
        T, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    else:
        raise ValueError(f"Expected 1D or 2D x_bf16, got {tuple(x_bf16.shape)}")
    if out_bf16 is None:
        out_bf16 = torch.empty_like(x_bf16)
    k = _get_nb_module().get_kernel("rmsnorm_bf16_nb_kernel")
    k.launch((T,), (256,), (x_bf16, norm_w_bf16, out_bf16, int(K), float(eps)))
    return out_bf16


def rmsnorm_q8_1(
    x_bf16: torch.Tensor,
    norm_w_bf16: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused RMSNorm + even/odd BlockQ8_1 quantization ([K] or [T, K] BF16 -> uint8, CUDAGraph-safe)."""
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
    k = _get_nb_module().get_kernel("rmsnorm_q8_1_nb_kernel")
    k.launch((T,), (256,), (x_bf16, norm_w_bf16, out_q8, int(K), float(eps)))
    return out_q8


def q4_1_dp4a_gemv(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_bf16: Optional[torch.Tensor],
    N: int,
    K: int,
) -> torch.Tensor:
    """Asymmetric Group-32 Q4_1 __dp4a GEMV (T in {1,2,3,4}, 1-read weight reuse, CUDAGraph-safe)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out_bf16 is None:
        out_bf16 = torch.empty((N,) if T == 1 else (T, N), device=x_q8.device, dtype=torch.bfloat16)
    k = _get_nb_module().get_kernel("q4_1_gemv_t1_kernel" if T == 1 else "q4_1_gemv_tm_kernel")
    k.launch(((N + 3) // 4,), (128,), (w_q4, w_sc, w_mn, x_q8, out_bf16, int(N), int(K), int(T)))
    return out_bf16


def q4_1_gemv_add_res(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    residual_bf16: torch.Tensor,
    N: int,
    K: int,
) -> torch.Tensor:
    """Fused Q4_1 __dp4a GEMV + in-place BF16 residual add (for o_proj & down_proj, T in 1..4)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    k = _get_nb_module().get_kernel("q4_1_gemv_add_res_t1_kernel" if T == 1 else "q4_1_gemv_add_res_tm_kernel")
    k.launch(((N + 3) // 4,), (128,), (w_q4, w_sc, w_mn, x_q8, residual_bf16, int(N), int(K), int(T)))
    return residual_bf16


def q4_1_fused_qkv_gemv(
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
    """1-launch fused Q+K+V Q4_1 __dp4a GEMV (T in {1,2,3,4}, CUDAGraph-safe)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    total_rows = q_dim + 2 * kv_dim
    k = _get_nb_module().get_kernel("q4_1_fused_qkv_t1_kernel" if T == 1 else "q4_1_fused_qkv_tm_kernel")
    k.launch(
        ((total_rows + 3) // 4,),
        (128,),
        (wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, x_q8, q_out, k_out, v_out, int(q_dim), int(kv_dim), int(K), int(T)),
    )
    return q_out, k_out, v_out


def q4_1_fused_gate_up_swiglu_q8_1(
    wg_q4: torch.Tensor, wg_sc: torch.Tensor, wg_mn: torch.Tensor,
    wu_q4: torch.Tensor, wu_sc: torch.Tensor, wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    out_q8_10752: Optional[torch.Tensor] = None,
    N: int = 10752,
    K: int = 3072,
) -> torch.Tensor:
    """1-launch fused Gate+Up+SwiGLU+BlockQ8_1 Q4_1 __dp4a megakernel (T in {1,2,3,4}, CUDAGraph-safe)."""
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out_q8_10752 is None:
        out_shape = ((N // 32) * Q8_1_BLOCK_BYTES,) if T == 1 else (T, (N // 32) * Q8_1_BLOCK_BYTES)
        out_q8_10752 = torch.empty(out_shape, device=x_q8.device, dtype=torch.uint8)
    k = _get_nb_module().get_kernel("q4_1_fused_gate_up_swiglu_q8_1_t1_kernel" if T == 1 else "q4_1_fused_gate_up_swiglu_q8_1_tm_kernel")
    k.launch((N // 32,), (256,), (wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, out_q8_10752, int(N), int(K), int(T)))
    return out_q8_10752


class GQA6Int4Scratch:
    """Pre-allocated CUDAGraph-safe scratch buffers for `gqa6_int4_sparse_attn_dpos`."""

    def __init__(self, device: torch.device, n_head_q: int = 48, head_dim: int = 128, n_splits: int = 16) -> None:
        self.n_head_q = n_head_q
        self.head_dim = head_dim
        self.n_splits = n_splits
        self.q_i8_4 = torch.empty((n_head_q, 32), device=device, dtype=torch.int32)
        self.q_sum8_lane = torch.empty((n_head_q, 32), device=device, dtype=torch.int32)
        self.q_scale_f32 = torch.empty((n_head_q, 4), device=device, dtype=torch.float32)
        self.partial_out = torch.empty((n_head_q, n_splits, head_dim), device=device, dtype=torch.float32)
        self.partial_m = torch.empty((n_head_q, n_splits), device=device, dtype=torch.float32)
        self.partial_l = torch.empty((n_head_q, n_splits), device=device, dtype=torch.float32)


def rope_kv_int4_write_quest_dpos(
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
    n_head_q: int = 48,
    n_head_kv: int = 8,
) -> torch.Tensor:
    """NeoX half-split RoPE + Group-32 INT4 KV write + Block-32 Quest INT8 page bounds update (CUDAGraph-safe)."""
    k = _get_nb_module().get_kernel("rope_kv_int4_write_quest_dpos_kernel")
    k.launch(
        (n_head_q + n_head_kv,),
        (128,),
        (
            q_bf16, k_bf16, v_bf16, rope_cos, rope_sin,
            k_int4, v_int4, k_sc_f16, v_sc_f16,
            k_pmin_i8, k_pmax_i8, k_psc_f16, d_pos, q_rot_out,
            int(n_head_q), int(n_head_kv),
        ),
    )
    return q_rot_out


def build_quest_pages_from_k_int4(
    k_int4: torch.Tensor,
    k_sc_f16: torch.Tensor,
    k_pmin_i8: torch.Tensor,
    k_pmax_i8: torch.Tensor,
    k_psc_f16: torch.Tensor,
    n_tokens: int,
    n_head_kv: int = 8,
) -> None:
    """Build Block-32 Quest INT8 page min/max/scale tables from populated INT4 K cache."""
    n_pages = (n_tokens + 31) // 32
    k = _get_nb_module().get_kernel("build_quest_pages_from_k_int4_kernel")
    k.launch((n_pages, n_head_kv), (128,), (k_int4, k_sc_f16, k_pmin_i8, k_pmax_i8, k_psc_f16, int(n_tokens), int(n_head_kv)))


_QUEST_SCRATCH_CACHE: dict = {}


def _get_quest_scratch(device: torch.device, n_head_kv: int) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, n_head_kv)
    entry = _QUEST_SCRATCH_CACHE.get(key)
    if entry is None:
        cand_scores = torch.empty((n_head_kv, 128), device=device, dtype=torch.float32)
        cand_ids = torch.empty((n_head_kv, 128), device=device, dtype=torch.int32)
        entry = (cand_scores, cand_ids)
        _QUEST_SCRATCH_CACHE[key] = entry
    return entry


def quest_page_select_dpos(
    q_rot: torch.Tensor,
    k_pmin_i8: torch.Tensor,
    k_pmax_i8: torch.Tensor,
    k_psc_f16: torch.Tensor,
    d_pos: torch.Tensor,
    sel_pages_out: torch.Tensor,
    d_n_pages_out: torch.Tensor,
    top_p: int = 64,
    sink_pages: int = 2,
    local_pages: int = 8,
    n_head_kv: int = 8,
) -> torch.Tensor:
    """2-Stage Parallel Block-32 Quest INT8 Top-P page selector (128 CTAs -> ~40 us at 128K, CUDAGraph-safe)."""
    cand_scores, cand_ids = _get_quest_scratch(q_rot.device, n_head_kv)
    mod = _get_nb_module()
    mod.get_kernel("quest_page_score_split_kernel").launch(
        (n_head_kv, 16),
        (256,),
        (
            q_rot, k_pmin_i8, k_pmax_i8, k_psc_f16, d_pos,
            cand_scores, cand_ids,
            int(n_head_kv), int(top_p), int(sink_pages), int(local_pages),
        ),
    )
    mod.get_kernel("quest_page_merge_topk_kernel").launch(
        (n_head_kv,),
        (128,),
        (
            cand_scores, cand_ids, d_pos,
            sel_pages_out, d_n_pages_out,
            int(top_p), int(sink_pages), int(local_pages),
        ),
    )
    return sel_pages_out


def gqa6_int4_sparse_attn_dpos(
    q_rot: torch.Tensor,
    k_int4: torch.Tensor,
    v_int4: torch.Tensor,
    k_sc_f16: torch.Tensor,
    v_sc_f16: torch.Tensor,
    sel_pages: torch.Tensor,
    d_n_pages: torch.Tensor,
    d_pos: torch.Tensor,
    out_bf16: torch.Tensor,
    scratch: Optional[GQA6Int4Scratch] = None,
    n_head_q: int = 48,
    n_head_kv: int = 8,
    kq_scale: Optional[float] = None,
    n_splits: int = 16,
) -> torch.Tensor:
    """GQA 6:1 Shared-KV uint4 __dp4a Split-KV Flash-Decode over selected Block-32 pages (CUDAGraph-safe)."""
    if scratch is None:
        scratch = GQA6Int4Scratch(q_rot.device, n_head_q=n_head_q, head_dim=128, n_splits=n_splits)
    if kq_scale is None:
        kq_scale = 1.0 / math.sqrt(128.0)
    max_sel = int(sel_pages.shape[1])

    mod = _get_nb_module()
    mod.get_kernel("gqa6_quant_q_i8_kernel").launch(
        (n_head_q,),
        (128,),
        (q_rot, scratch.q_i8_4, scratch.q_sum8_lane, scratch.q_scale_f32, float(kq_scale)),
    )
    mod.get_kernel("gqa6_int4_sparse_attn_split_kernel").launch(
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
    mod.get_kernel("gqa6_int4_combine_kernel").launch(
        (n_head_q,),
        (128,),
        (scratch.partial_out, scratch.partial_m, scratch.partial_l, out_bf16, int(n_splits)),
    )
    return out_bf16


def advance_d_pos(d_pos: torch.Tensor) -> None:
    """GPU-only d_pos[0] += 1 (100% CUDAGraph-safe)."""
    _get_nb_module().get_kernel("advance_d_pos_nb_kernel").launch((1,), (1,), (d_pos,))


def embed_q4_1_lookup(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    d_tok_id: torch.Tensor,
    out_bf16: torch.Tensor,
    K: int = 3072,
) -> torch.Tensor:
    """1-row Q4_1 GPU embedding lookup for autonomous GPU-feedback CUDAGraph."""
    k = _get_nb_module().get_kernel("embed_q4_1_lookup_kernel")
    k.launch(((K + 255) // 256,), (256,), (w_q4, w_sc, w_mn, d_tok_id, out_bf16, int(K)))
    return out_bf16


__all__ = [
    "Q8_1_BLOCK_ELEMS",
    "Q8_1_BLOCK_BYTES",
    "GQA6Int4Scratch",
    "quantize_q4_1_gpu",
    "dequantize_q4_1_gpu",
    "quantize_x_q8_1",
    "rmsnorm_bf16",
    "rmsnorm_q8_1",
    "q4_1_dp4a_gemv",
    "q4_1_gemv_add_res",
    "q4_1_fused_qkv_gemv",
    "q4_1_fused_gate_up_swiglu_q8_1",
    "rope_kv_int4_write_quest_dpos",
    "build_quest_pages_from_k_int4",
    "quest_page_select_dpos",
    "gqa6_int4_sparse_attn_dpos",
    "advance_d_pos",
    "embed_q4_1_lookup",
]
