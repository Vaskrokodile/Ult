"""Ultra-Fast Chunked Tensor-Core GEMM Prefill for Qwen4-35B-A3B-UD-IQ2_S on RTX 3060 12 GB (sm_86).

Wraps `Qwen4Wave17W2ColdEngine` (0 extra weight copies!) and accelerates prompt prefill by 20x-40x:
  1. **Parallel SSD PLE Batch Prefetch**: hashes all `C` tokens' 16 n-gram rows on CPU and gathers them
     with an 8-thread mmap pool, overlapping Chunk `i+1`'s SSD PLE gather with Chunk `i`'s GPU compute!
  2. **Batched Dense BF16 Tensor-Core GEMMs**: dequantizes each dense weight (`W4_G32`, `Q8_0`, `Q4_K`,
     `Q5_K`, `Q6_K`) ONCE per chunk into a small reusable BF16 scratch buffer (`64 MiB`), then runs
     cuBLAS BF16 Tensor-Core `F.linear` across all `C` tokens at ~40+ TFLOP/s!
  3. **Register-Resident Chunked GDN Recurrence CUDA Kernel**: Grid `(32, 4)`, Block `(128,)` — each
     thread keeps 8 rows x 4 k-elems = 32 FP32 state elements 100% in registers across all `C` steps
     (ZERO global HBM reads/writes of `S[32, 128, 128]` during the chunk, ZERO `__syncthreads()` in the
     time loop!) + exact causal K=4 depthwise conv1d + RMSNorm + `sigmoid(z)` output gate.
  4. **FlashAttention-2 / SDPA for 10 QSA Layers**: `F.scaled_dot_product_attention(..., enable_gqa=True)`
     on Ampere Tensor Cores + bit-exact batched Group-32 INT4 KV cache write + batched `kpool=4`/`super=16`
     MQA indexer pool update (100% compatible with Wave 17's 2-graph CUDAGraph decode!).
  5. **Expert-Grouped Bucketed Tensor-Core MoE Prefill**:
     - Groups all `C * K` routed `(token, expert)` pairs on GPU via `argsort`.
     - Dequantizes up to `B_exp = 16` experts at a time (Native VRAM, W2_G128 VRAM, or Pinned RAM)
       directly into a fused `[B_exp, 1024, 2048]` BF16 Gate+Up buffer (64 MiB, reused for Down!).
     - Executes bucketed `torch.bmm` (`M_pad in {16, 32, 64}`) for small/medium experts (saturating all
       28 SMs with minimal launch overhead!) and direct `torch.mm` for heavy hot experts (`n_e > 64`).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn.functional as F

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402
from ggml_gemv_kernels import (  # noqa: E402
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    _get_iq_luts,
)
from qwen4_ops_kernels import ple_ngram_hash_host  # noqa: E402
from qwen4_wave17_w2cold_2graph import Qwen4Wave17W2ColdEngine  # noqa: E402

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"

# ============================================================================
# Header-Free NVRTC 12.4 CUDA Kernels for Chunked Prefill (sm_86)
# ============================================================================
_CHUNKED_PREFILL_CUDA_SRC = r"""
__device__ __forceinline__ float cp_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short cp_f32_to_bf16(float f) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ unsigned short cp_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ unsigned short cp_ld_u16(const unsigned char* p) {
    return (unsigned short)__ldg(p) | ((unsigned short)__ldg(p + 1) << 8);
}

__device__ __forceinline__ float cp_ld_f16(const unsigned char* p) {
    return cp_f16_to_f32(cp_ld_u16(p));
}

__device__ __forceinline__ float cp_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float cp_softplus(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float cp_block_reduce_sum_256(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float s = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) s = warp_reduce_sum(s);
    if (tid == 0) smem[0] = s;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float cp_block_reduce_sum_128(float val, float* smem4) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem4[warp] = val;
    __syncthreads();
    float tot = (tid < 4) ? smem4[tid] : 0.0f;
    if (warp == 0) {
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (tid == 0) smem4[0] = tot;
    }
    __syncthreads();
    return smem4[0];
}

__device__ __forceinline__ float cp_block_reduce_max_128(float val, float* smem4) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem4[warp] = val;
    __syncthreads();
    float m = (tid < 4) ? smem4[tid] : -1e38f;
    if (warp == 0) {
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, 1));
        if (tid == 0) smem4[0] = m;
    }
    __syncthreads();
    return smem4[0];
}

__device__ const unsigned char cp_ksigns_iq2xs[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

__device__ __forceinline__ void cp_get_scale_min_k4(
    int j, const unsigned char* __restrict__ sc, unsigned char& d_out, unsigned char& m_out
) {
    if (j < 4) {
        d_out = __ldg(sc + j) & 63;
        m_out = __ldg(sc + j + 4) & 63;
    } else {
        d_out = (__ldg(sc + j + 4) & 0xF) | ((__ldg(sc + j - 4) >> 6) << 4);
        m_out = (__ldg(sc + j + 4) >>  4) | ((__ldg(sc + j)     >> 6) << 4);
    }
}

__device__ __forceinline__ void cp_unpack_u8x4_signed_f32(
    unsigned int packed, unsigned int sgn_bits,
    float& o0, float& o1, float& o2, float& o3
) {
    float v0 = (float)(packed & 0xFFu);
    float v1 = (float)((packed >> 8) & 0xFFu);
    float v2 = (float)((packed >> 16) & 0xFFu);
    float v3 = (float)((packed >> 24) & 0xFFu);
    o0 = (sgn_bits & 1u) ? -v0 : v0;
    o1 = (sgn_bits & 2u) ? -v1 : v1;
    o2 = (sgn_bits & 4u) ? -v2 : v2;
    o3 = (sgn_bits & 8u) ? -v3 : v3;
}

__device__ __forceinline__ const unsigned char* cp_resolve_ptr(
    const unsigned char* W_base, const long long* ptr_table, int b
) {
    return (ptr_table != 0) ? (const unsigned char*)__ldg(ptr_table + b) : W_base;
}

// ============================================================================
// 1. Fast Dequant-to-BF16 Kernels (Single Dense Matrix OR Batched Expert List)
//    Output layout: [B, out_row_stride, K] BF16, written at rows [out_row_off .. out_row_off + M - 1]
//    (Allows fusing Gate + Up directly into [B, 1024, 2048] for ONE torch.bmm!)
// ============================================================================

// 1A. W4_G32 -> BF16 [M, K] (Grid: ((M * (K/32) + 7) / 8,), Block: (256,) -> 8 groups/CTA, 16 threads/group)
extern "C" __global__ void dequant_w4_g32_to_bf16_kernel(
    const unsigned char* __restrict__ w_q4,      // [M, K/2] uint8
    const unsigned short* __restrict__ w_sc,     // [M, K/32] fp16
    unsigned short* __restrict__ out_bf16,       // [M, K] bf16
    int M, int K
) {
    int n_groups_total = M * (K >> 5);
    int g_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int sub = threadIdx.x & 15; // 0..15 -> handles lo (sub) and hi (sub+16)
    if (g_idx >= n_groups_total) return;

    float sc = cp_f16_to_f32(__ldg(w_sc + g_idx));
    unsigned char byte = __ldg(w_q4 + (long long)g_idx * 16 + sub);
    float v_lo = ((float)(int)(byte & 0x0Fu) - 8.0f) * sc;
    float v_hi = ((float)(int)(byte >> 4)    - 8.0f) * sc;

    long long out_base = (long long)g_idx * 32;
    out_bf16[out_base + sub]      = cp_f32_to_bf16(v_lo);
    out_bf16[out_base + sub + 16] = cp_f32_to_bf16(v_hi);
}

// 1B. Q8_0 -> BF16 [B, out_row_stride, K]
// Grid: ((M + 7) / 8, B), Block: (256,) -> 8 warps/CTA, 1 warp/row
extern "C" __global__ void dequant_q8_0_to_bf16_kernel(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int out_row_stride, int out_row_off
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const unsigned char* W = cp_resolve_ptr(W_base, ptr_table, slot);
    int n_blk = K >> 5;
    const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 34;
    unsigned short* out_row = out_bf16 + ((long long)slot * out_row_stride + (out_row_off + row)) * K;

    for (int b = 0; b < n_blk; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 34;
        float d = cp_ld_f16(blk);
        signed char q = (signed char)__ldg(blk + 2 + lane);
        out_row[(b << 5) + lane] = cp_f32_to_bf16(d * (float)q);
    }
}

// 1C. Q4_K -> BF16 [B, out_row_stride, K] (64-bit uint2 vectorized BF16 stores!)
// Grid: ((M + 7) / 8, B), Block: (256,) -> 8 warps/CTA, 1 warp/row
extern "C" __global__ void dequant_q4_k_to_bf16_kernel(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int out_row_stride, int out_row_off
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const unsigned char* W = cp_resolve_ptr(W_base, ptr_table, slot);
    int n_blk = K >> 8;
    const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 144;
    unsigned short* out_row = out_bf16 + ((long long)slot * out_row_stride + (out_row_off + row)) * K;

    int il = lane >> 3;
    int ir = lane & 7;
    int is = 2 * il;
    int q_off = 32 * il + 4 * ir;

    for (int b = 0; b < n_blk; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 144;
        float dall = cp_ld_f16(blk);
        float dmin = cp_ld_f16(blk + 2);
        const unsigned char* sc_ptr = blk + 4;
        const unsigned char* q = blk + 16 + q_off;

        unsigned char sc0, m0, sc1, m1;
        cp_get_scale_min_k4(is + 0, sc_ptr, sc0, m0);
        cp_get_scale_min_k4(is + 1, sc_ptr, sc1, m1);
        float d1 = dall * (float)sc0, mv1 = dmin * (float)m0;
        float d2 = dall * (float)sc1, mv2 = dmin * (float)m1;

        unsigned char q0 = __ldg(q + 0), q1 = __ldg(q + 1), q2 = __ldg(q + 2), q3 = __ldg(q + 3);
        int k0 = (b << 8) + 64 * il + 4 * ir;
        uint2 p_lo, p_hi;
        p_lo.x = (unsigned int)cp_f32_to_bf16(d1 * (float)(q0 & 0xFu) - mv1) | ((unsigned int)cp_f32_to_bf16(d1 * (float)(q1 & 0xFu) - mv1) << 16);
        p_lo.y = (unsigned int)cp_f32_to_bf16(d1 * (float)(q2 & 0xFu) - mv1) | ((unsigned int)cp_f32_to_bf16(d1 * (float)(q3 & 0xFu) - mv1) << 16);
        p_hi.x = (unsigned int)cp_f32_to_bf16(d2 * (float)(q0 >> 4)   - mv2) | ((unsigned int)cp_f32_to_bf16(d2 * (float)(q1 >> 4)   - mv2) << 16);
        p_hi.y = (unsigned int)cp_f32_to_bf16(d2 * (float)(q2 >> 4)   - mv2) | ((unsigned int)cp_f32_to_bf16(d2 * (float)(q3 >> 4)   - mv2) << 16);
        *reinterpret_cast<uint2*>(out_row + k0)      = p_lo;
        *reinterpret_cast<uint2*>(out_row + k0 + 32) = p_hi;
    }
}

// 1D. Q5_K -> BF16 [B, out_row_stride, K] (64-bit uint2 vectorized BF16 stores!)
extern "C" __global__ void dequant_q5_k_to_bf16_kernel(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int out_row_stride, int out_row_off
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const unsigned char* W = cp_resolve_ptr(W_base, ptr_table, slot);
    int n_blk = K >> 8;
    const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 176;
    unsigned short* out_row = out_bf16 + ((long long)slot * out_row_stride + (out_row_off + row)) * K;

    int il = lane >> 3;
    int ir = lane & 7;
    int is = 2 * il;
    int ql_off = 32 * il + 4 * ir;
    int qh_off = 4 * ir;
    unsigned char hm1 = (unsigned char)(1u << (2 * il));
    unsigned char hm2 = (unsigned char)(1u << (2 * il + 1));

    for (int b = 0; b < n_blk; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 176;
        float dall = cp_ld_f16(blk);
        float dmin = cp_ld_f16(blk + 2);
        const unsigned char* sc_ptr = blk + 4;
        const unsigned char* qh = blk + 16 + qh_off;
        const unsigned char* ql = blk + 48 + ql_off;

        unsigned char sc0, m0, sc1, m1;
        cp_get_scale_min_k4(is + 0, sc_ptr, sc0, m0);
        cp_get_scale_min_k4(is + 1, sc_ptr, sc1, m1);
        float d1 = dall * (float)sc0, mv1 = dmin * (float)m0;
        float d2 = dall * (float)sc1, mv2 = dmin * (float)m1;

        unsigned char q0 = __ldg(ql + 0), q1 = __ldg(ql + 1), q2 = __ldg(ql + 2), q3 = __ldg(ql + 3);
        unsigned char h0 = __ldg(qh + 0), h1 = __ldg(qh + 1), h2 = __ldg(qh + 2), h3 = __ldg(qh + 3);
        int k0 = (b << 8) + 64 * il + 4 * ir;
        uint2 p_lo, p_hi;
        p_lo.x = (unsigned int)cp_f32_to_bf16(d1 * (float)((q0 & 0xFu) + ((h0 & hm1) ? 16u : 0u)) - mv1)
               | ((unsigned int)cp_f32_to_bf16(d1 * (float)((q1 & 0xFu) + ((h1 & hm1) ? 16u : 0u)) - mv1) << 16);
        p_lo.y = (unsigned int)cp_f32_to_bf16(d1 * (float)((q2 & 0xFu) + ((h2 & hm1) ? 16u : 0u)) - mv1)
               | ((unsigned int)cp_f32_to_bf16(d1 * (float)((q3 & 0xFu) + ((h3 & hm1) ? 16u : 0u)) - mv1) << 16);
        p_hi.x = (unsigned int)cp_f32_to_bf16(d2 * (float)((q0 >> 4)   + ((h0 & hm2) ? 16u : 0u)) - mv2)
               | ((unsigned int)cp_f32_to_bf16(d2 * (float)((q1 >> 4)   + ((h1 & hm2) ? 16u : 0u)) - mv2) << 16);
        p_hi.y = (unsigned int)cp_f32_to_bf16(d2 * (float)((q2 >> 4)   + ((h2 & hm2) ? 16u : 0u)) - mv2)
               | ((unsigned int)cp_f32_to_bf16(d2 * (float)((q3 >> 4)   + ((h3 & hm2) ? 16u : 0u)) - mv2) << 16);
        *reinterpret_cast<uint2*>(out_row + k0)      = p_lo;
        *reinterpret_cast<uint2*>(out_row + k0 + 32) = p_hi;
    }
}

// 1E. Q6_K -> BF16 [B, out_row_stride, K]
extern "C" __global__ void dequant_q6_k_to_bf16_kernel(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int out_row_stride, int out_row_off
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const unsigned char* W = cp_resolve_ptr(W_base, ptr_table, slot);
    int n_blk = K >> 8;
    const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 210;
    unsigned short* out_row = out_bf16 + ((long long)slot * out_row_stride + (out_row_off + row)) * K;
    int is_half = lane >> 4;

    for (int b = 0; b < n_blk; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 210;
        const unsigned char* ql_base = blk;
        const unsigned char* qh_base = blk + 128;
        const signed char* sc_base = (const signed char*)(blk + 192);
        float d = cp_ld_f16(blk + 208);

        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            int is = 8 * ip + is_half;
            const unsigned char* ql = ql_base + 64 * ip + lane;
            unsigned char ql0 = __ldg(ql);
            unsigned char ql32 = __ldg(ql + 32);
            unsigned char qh = __ldg(qh_base + 32 * ip + lane);

            int q0 = (int)((ql0  & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
            int q1 = (int)((ql32 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
            int q2 = (int)((ql0  >> 4)   | (((qh >> 4) & 3u) << 4)) - 32;
            int q3 = (int)((ql32 >> 4)   | (((qh >> 6) & 3u) << 4)) - 32;

            int k0 = (b << 8) + 128 * ip + lane;
            out_row[k0 +  0] = cp_f32_to_bf16(d * (float)__ldg(sc_base + is + 0) * (float)q0);
            out_row[k0 + 32] = cp_f32_to_bf16(d * (float)__ldg(sc_base + is + 2) * (float)q1);
            out_row[k0 + 64] = cp_f32_to_bf16(d * (float)__ldg(sc_base + is + 4) * (float)q2);
            out_row[k0 + 96] = cp_f32_to_bf16(d * (float)__ldg(sc_base + is + 6) * (float)q3);
        }
    }
}

// 1F. IQ2_S -> BF16 [B, out_row_stride, K] (8 KB SMEM grid amortized across 32 rows/CTA, 128-bit uint4 writes!)
// Grid: ((M + 31) / 32, B), Block: (256,) -> 8 warps/CTA, 4 rows/warp!
extern "C" __global__ void dequant_iq2_s_to_bf16_kernel(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const unsigned long long* __restrict__ iq2s_grid,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int out_row_stride, int out_row_off
) {
    __shared__ uint2 sm_grid[1024];
    const uint2* g_src = (const uint2*)iq2s_grid;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sm_grid[threadIdx.x + i * 256] = __ldg(g_src + threadIdx.x + i * 256);
    }
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const unsigned char* W = cp_resolve_ptr(W_base, ptr_table, slot);
    int n_blk = K >> 8;

    int il = lane >> 3;
    int ib = lane & 7;
    int q_off = 4 * ib + il;
    int sc_shift = 4 * (il >> 1);
    int qh_shift = 2 * il;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int row = blockIdx.x * 32 + r_it * 8 + warp;
        if (row >= M) break;
        const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 82;
        unsigned short* out_row = out_bf16 + ((long long)slot * out_row_stride + (out_row_off + row)) * K;

        for (int b = 0; b < n_blk; ++b) {
            const unsigned char* blk = row_ptr + (long long)b * 82;
            float d_all = (lane == 0) ? cp_ld_f16(blk) : 0.0f;
            d_all = __shfl_sync(0xffffffffu, d_all, 0);

            unsigned int qs_b = __ldg(blk + 2 + q_off);
            unsigned int sgn  = __ldg(blk + 34 + q_off);
            unsigned int qh_b = __ldg(blk + 66 + ib);
            unsigned int sc_b = __ldg(blk + 74 + ib);

            unsigned int idx = qs_b | (((qh_b >> qh_shift) & 3u) << 8);
            uint2 g = sm_grid[idx];
            float scale = d_all * (0.5f + (float)((sc_b >> sc_shift) & 0xFu)) * 0.25f;

            float qv[8];
            cp_unpack_u8x4_signed_f32(g.x, sgn,      qv[0], qv[1], qv[2], qv[3]);
            cp_unpack_u8x4_signed_f32(g.y, sgn >> 4, qv[4], qv[5], qv[6], qv[7]);

            int k0 = (b << 8) + 32 * ib + 8 * il;
            uint4 pack;
            pack.x = (unsigned int)cp_f32_to_bf16(scale * qv[0]) | ((unsigned int)cp_f32_to_bf16(scale * qv[1]) << 16);
            pack.y = (unsigned int)cp_f32_to_bf16(scale * qv[2]) | ((unsigned int)cp_f32_to_bf16(scale * qv[3]) << 16);
            pack.z = (unsigned int)cp_f32_to_bf16(scale * qv[4]) | ((unsigned int)cp_f32_to_bf16(scale * qv[5]) << 16);
            pack.w = (unsigned int)cp_f32_to_bf16(scale * qv[6]) | ((unsigned int)cp_f32_to_bf16(scale * qv[7]) << 16);
            *reinterpret_cast<uint4*>(out_row + k0) = pack;
        }
    }
}

// 1G. IQ3_S -> BF16 [B, out_row_stride, K] (8 KB SMEM grid amortized across 32 rows/CTA, 128-bit uint4 writes!)
extern "C" __global__ void dequant_iq3_s_to_bf16_kernel(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const float4* __restrict__ iq3s_grid,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int out_row_stride, int out_row_off
) {
    __shared__ float4 sm_grid[512];
    sm_grid[threadIdx.x]       = __ldg(iq3s_grid + threadIdx.x);
    sm_grid[threadIdx.x + 256] = __ldg(iq3s_grid + threadIdx.x + 256);
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const unsigned char* W = cp_resolve_ptr(W_base, ptr_table, slot);
    int n_blk = K >> 8;

    int il = lane >> 3;
    int ib = lane & 7;
    int qs_off = 8 * ib + 2 * il;
    int sgn_off = 4 * ib + il;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);
    int qh_shift = 2 * il;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int row = blockIdx.x * 32 + r_it * 8 + warp;
        if (row >= M) break;
        const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 110;
        unsigned short* out_row = out_bf16 + ((long long)slot * out_row_stride + (out_row_off + row)) * K;

        for (int b = 0; b < n_blk; ++b) {
            const unsigned char* blk = row_ptr + (long long)b * 110;
            float d_all = (lane == 0) ? cp_ld_f16(blk) : 0.0f;
            d_all = __shfl_sync(0xffffffffu, d_all, 0);

            unsigned int q0 = __ldg(blk + 2 + qs_off);
            unsigned int q1 = __ldg(blk + 3 + qs_off);
            unsigned int qh_b = __ldg(blk + 66 + ib);
            unsigned int sgn  = __ldg(blk + 74 + sgn_off);
            unsigned int sc_b = __ldg(blk + 106 + sc_idx);

            unsigned int idx0 = q0 | (((qh_b >> qh_shift) & 1u) << 8);
            unsigned int idx1 = q1 | (((qh_b >> (qh_shift + 1)) & 1u) << 8);
            float4 g0 = sm_grid[idx0];
            float4 g1 = sm_grid[idx1];
            float scale = d_all * (float)(1 + 2 * (int)((sc_b >> sc_shift) & 0xFu));

            float v0 = ((sgn & 1u)   ? -g0.x : g0.x) * scale;
            float v1 = ((sgn & 2u)   ? -g0.y : g0.y) * scale;
            float v2 = ((sgn & 4u)   ? -g0.z : g0.z) * scale;
            float v3 = ((sgn & 8u)   ? -g0.w : g0.w) * scale;
            float v4 = ((sgn & 16u)  ? -g1.x : g1.x) * scale;
            float v5 = ((sgn & 32u)  ? -g1.y : g1.y) * scale;
            float v6 = ((sgn & 64u)  ? -g1.z : g1.z) * scale;
            float v7 = ((sgn & 128u) ? -g1.w : g1.w) * scale;

            int k0 = (b << 8) + 32 * ib + 8 * il;
            uint4 pack;
            pack.x = (unsigned int)cp_f32_to_bf16(v0) | ((unsigned int)cp_f32_to_bf16(v1) << 16);
            pack.y = (unsigned int)cp_f32_to_bf16(v2) | ((unsigned int)cp_f32_to_bf16(v3) << 16);
            pack.z = (unsigned int)cp_f32_to_bf16(v4) | ((unsigned int)cp_f32_to_bf16(v5) << 16);
            pack.w = (unsigned int)cp_f32_to_bf16(v6) | ((unsigned int)cp_f32_to_bf16(v7) << 16);
            *reinterpret_cast<uint4*>(out_row + k0) = pack;
        }
    }
}

// 1H. IQ3_XXS -> BF16 [B, out_row_stride, K] (4 KB SMEM grid amortized across 32 rows/CTA, 128-bit uint4 writes!)
extern "C" __global__ void dequant_iq3_xxs_to_bf16_kernel(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const float4* __restrict__ iq3xxs_grid,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int out_row_stride, int out_row_off
) {
    __shared__ float4 sm_grid[256];
    __shared__ unsigned char sm_ksigns[128];
    sm_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    if (threadIdx.x < 128) sm_ksigns[threadIdx.x] = cp_ksigns_iq2xs[threadIdx.x];
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const unsigned char* W = cp_resolve_ptr(W_base, ptr_table, slot);
    int n_blk = K >> 8;

    int il = lane >> 3;
    int ib = lane & 7;
    int qs_off = 8 * ib + 2 * il;
    int gas_off = 66 + 4 * ib;
    int sgn_shift = 7 * il;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int row = blockIdx.x * 32 + r_it * 8 + warp;
        if (row >= M) break;
        const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 98;
        unsigned short* out_row = out_bf16 + ((long long)slot * out_row_stride + (out_row_off + row)) * K;

        for (int b = 0; b < n_blk; ++b) {
            const unsigned char* blk = row_ptr + (long long)b * 98;
            float d_all = (lane == 0) ? cp_ld_f16(blk) : 0.0f;
            d_all = __shfl_sync(0xffffffffu, d_all, 0);

            unsigned int q0 = __ldg(blk + 2 + qs_off);
            unsigned int q1 = __ldg(blk + 3 + qs_off);
            unsigned int aux32 = (unsigned int)cp_ld_u16(blk + gas_off) | ((unsigned int)cp_ld_u16(blk + gas_off + 2) << 16);

            float4 g0 = sm_grid[q0];
            float4 g1 = sm_grid[q1];
            unsigned int sgn = sm_ksigns[(aux32 >> sgn_shift) & 127u];
            float scale = d_all * (0.5f + (float)(aux32 >> 28)) * 0.5f;

            float v0 = ((sgn & 1u)   ? -g0.x : g0.x) * scale;
            float v1 = ((sgn & 2u)   ? -g0.y : g0.y) * scale;
            float v2 = ((sgn & 4u)   ? -g0.z : g0.z) * scale;
            float v3 = ((sgn & 8u)   ? -g0.w : g0.w) * scale;
            float v4 = ((sgn & 16u)  ? -g1.x : g1.x) * scale;
            float v5 = ((sgn & 32u)  ? -g1.y : g1.y) * scale;
            float v6 = ((sgn & 64u)  ? -g1.z : g1.z) * scale;
            float v7 = ((sgn & 128u) ? -g1.w : g1.w) * scale;

            int k0 = (b << 8) + 32 * ib + 8 * il;
            uint4 pack;
            pack.x = (unsigned int)cp_f32_to_bf16(v0) | ((unsigned int)cp_f32_to_bf16(v1) << 16);
            pack.y = (unsigned int)cp_f32_to_bf16(v2) | ((unsigned int)cp_f32_to_bf16(v3) << 16);
            pack.z = (unsigned int)cp_f32_to_bf16(v4) | ((unsigned int)cp_f32_to_bf16(v5) << 16);
            pack.w = (unsigned int)cp_f32_to_bf16(v6) | ((unsigned int)cp_f32_to_bf16(v7) << 16);
            *reinterpret_cast<uint4*>(out_row + k0) = pack;
        }
    }
}

// 1I. W2_G128 / W2_G64 -> BF16 [B, out_row_stride, K] (128-bit uint4 loads + 64-bit uint2 coalesced stores!)
// Grid: ((M + 7) / 8, B), Block: (256,) -> 8 warps/CTA, 1 warp/row, 32 lanes x 2 groups/iter = 100% coalesced!
extern "C" __global__ void dequant_w2_to_bf16_kernel(
    const long long* __restrict__ ptr_table,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int group_shift, int out_row_stride, int out_row_off
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const unsigned char* base = (const unsigned char*)__ldg(ptr_table + slot);
    const long long q2_bytes = (long long)M * (K >> 2);
    const int n_g64 = K >> 6;
    const int n_sc = n_g64 >> group_shift;
    const unsigned int* row_q2_u32 = reinterpret_cast<const unsigned int*>(base + (long long)row * (K >> 2));
    const unsigned short* row_sc = (const unsigned short*)(base + q2_bytes) + (long long)row * n_sc;
    unsigned short* out_row = out_bf16 + ((long long)slot * out_row_stride + (out_row_off + row)) * K;

    // Each g64 has 4 uint32s (16 bytes) -> 4 lanes handle 1 g64 (8 groups in parallel per warp = 100% coalesced!)
    int g_sub = lane >> 2;  // 0..7
    int w_i   = lane & 3;   // 0..3 (which uint32 of the 16-byte g64 -> 4 consecutive elements at +0, +16, +32, +48!)
    for (int g0 = 0; g0 < n_g64; g0 += 8) {
        int g = g0 + g_sub;
        if (g < n_g64) {
            float sw = cp_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
            unsigned int word = __ldg(row_q2_u32 + g * 4 + w_i);
            unsigned int b0 = word & 0xFFu;
            unsigned int b1 = (word >> 8) & 0xFFu;
            unsigned int b2 = (word >> 16) & 0xFFu;
            unsigned int b3 = (word >> 24) & 0xFFu;
            int base_k = (g << 6) + (w_i << 2);

            #pragma unroll
            for (int sh = 0; sh < 8; sh += 2) {
                uint2 p;
                p.x = (unsigned int)cp_f32_to_bf16(sw * (2.0f * (float)((b0 >> sh) & 3u) - 3.0f))
                    | ((unsigned int)cp_f32_to_bf16(sw * (2.0f * (float)((b1 >> sh) & 3u) - 3.0f)) << 16);
                p.y = (unsigned int)cp_f32_to_bf16(sw * (2.0f * (float)((b2 >> sh) & 3u) - 3.0f))
                    | ((unsigned int)cp_f32_to_bf16(sw * (2.0f * (float)((b3 >> sh) & 3u) - 3.0f)) << 16);
                *reinterpret_cast<uint2*>(out_row + base_k + (sh << 3)) = p;
            }
        }
    }
}

// 1J. Fused Dual Gate+Up Dequant Kernels (1 launch, 1 SMEM grid load for BOTH Gate & Up!)
// Grid: ((M + 31) / 32, B), Block: (256,) -> 8 warps/CTA, 4 rows/warp!
extern "C" __global__ void dequant_dual_iq2_s_to_bf16_kernel(
    const long long* __restrict__ gate_ptrs,
    const long long* __restrict__ up_ptrs,
    const unsigned long long* __restrict__ iq2s_grid,
    unsigned short* __restrict__ out_bf16,       // [B, 2*M, K] BF16
    int M, int K
) {
    __shared__ uint2 sm_grid[1024];
    const uint2* g_src = (const uint2*)iq2s_grid;
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_grid[threadIdx.x + i * 256] = __ldg(g_src + threadIdx.x + i * 256);
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_blk = K >> 8;
    int il = lane >> 3;
    int ib = lane & 7;
    int q_off = 4 * ib + il;
    int sc_shift = 4 * (il >> 1);
    int qh_shift = 2 * il;

    const unsigned char* W_ptrs[2] = {
        (const unsigned char*)__ldg(gate_ptrs + slot),
        (const unsigned char*)__ldg(up_ptrs + slot)
    };

    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        const unsigned char* W = W_ptrs[which];
        int row_off = which * M;
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            int row = blockIdx.x * 32 + r_it * 8 + warp;
            if (row >= M) break;
            const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 82;
            unsigned short* out_row = out_bf16 + ((long long)slot * (2 * M) + (row_off + row)) * K;
            for (int b = 0; b < n_blk; ++b) {
                const unsigned char* blk = row_ptr + (long long)b * 82;
                float d_all = (lane == 0) ? cp_ld_f16(blk) : 0.0f;
                d_all = __shfl_sync(0xffffffffu, d_all, 0);
                unsigned int qs_b = __ldg(blk + 2 + q_off);
                unsigned int sgn  = __ldg(blk + 34 + q_off);
                unsigned int qh_b = __ldg(blk + 66 + ib);
                unsigned int sc_b = __ldg(blk + 74 + ib);
                uint2 g = sm_grid[qs_b | (((qh_b >> qh_shift) & 3u) << 8)];
                float scale = d_all * (0.5f + (float)((sc_b >> sc_shift) & 0xFu)) * 0.25f;
                float qv[8];
                cp_unpack_u8x4_signed_f32(g.x, sgn,      qv[0], qv[1], qv[2], qv[3]);
                cp_unpack_u8x4_signed_f32(g.y, sgn >> 4, qv[4], qv[5], qv[6], qv[7]);
                int k0 = (b << 8) + 32 * ib + 8 * il;
                uint4 pack;
                pack.x = (unsigned int)cp_f32_to_bf16(scale * qv[0]) | ((unsigned int)cp_f32_to_bf16(scale * qv[1]) << 16);
                pack.y = (unsigned int)cp_f32_to_bf16(scale * qv[2]) | ((unsigned int)cp_f32_to_bf16(scale * qv[3]) << 16);
                pack.z = (unsigned int)cp_f32_to_bf16(scale * qv[4]) | ((unsigned int)cp_f32_to_bf16(scale * qv[5]) << 16);
                pack.w = (unsigned int)cp_f32_to_bf16(scale * qv[6]) | ((unsigned int)cp_f32_to_bf16(scale * qv[7]) << 16);
                *reinterpret_cast<uint4*>(out_row + k0) = pack;
            }
        }
    }
}

extern "C" __global__ void dequant_dual_iq3_s_to_bf16_kernel(
    const long long* __restrict__ gate_ptrs,
    const long long* __restrict__ up_ptrs,
    const float4* __restrict__ iq3s_grid,
    unsigned short* __restrict__ out_bf16,
    int M, int K
) {
    __shared__ float4 sm_grid[512];
    sm_grid[threadIdx.x]       = __ldg(iq3s_grid + threadIdx.x);
    sm_grid[threadIdx.x + 256] = __ldg(iq3s_grid + threadIdx.x + 256);
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_blk = K >> 8;
    int il = lane >> 3;
    int ib = lane & 7;
    int qs_off = 8 * ib + 2 * il;
    int sgn_off = 4 * ib + il;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);
    int qh_shift = 2 * il;

    const unsigned char* W_ptrs[2] = {
        (const unsigned char*)__ldg(gate_ptrs + slot),
        (const unsigned char*)__ldg(up_ptrs + slot)
    };

    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        const unsigned char* W = W_ptrs[which];
        int row_off = which * M;
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            int row = blockIdx.x * 32 + r_it * 8 + warp;
            if (row >= M) break;
            const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 110;
            unsigned short* out_row = out_bf16 + ((long long)slot * (2 * M) + (row_off + row)) * K;
            for (int b = 0; b < n_blk; ++b) {
                const unsigned char* blk = row_ptr + (long long)b * 110;
                float d_all = (lane == 0) ? cp_ld_f16(blk) : 0.0f;
                d_all = __shfl_sync(0xffffffffu, d_all, 0);
                unsigned int q0 = __ldg(blk + 2 + qs_off);
                unsigned int q1 = __ldg(blk + 3 + qs_off);
                unsigned int qh_b = __ldg(blk + 66 + ib);
                unsigned int sgn  = __ldg(blk + 74 + sgn_off);
                unsigned int sc_b = __ldg(blk + 106 + sc_idx);
                float4 g0 = sm_grid[q0 | (((qh_b >> qh_shift) & 1u) << 8)];
                float4 g1 = sm_grid[q1 | (((qh_b >> (qh_shift + 1)) & 1u) << 8)];
                float scale = d_all * (float)(1 + 2 * (int)((sc_b >> sc_shift) & 0xFu));
                int k0 = (b << 8) + 32 * ib + 8 * il;
                uint4 pack;
                pack.x = (unsigned int)cp_f32_to_bf16(((sgn & 1u) ? -g0.x : g0.x) * scale) | ((unsigned int)cp_f32_to_bf16(((sgn & 2u) ? -g0.y : g0.y) * scale) << 16);
                pack.y = (unsigned int)cp_f32_to_bf16(((sgn & 4u) ? -g0.z : g0.z) * scale) | ((unsigned int)cp_f32_to_bf16(((sgn & 8u) ? -g0.w : g0.w) * scale) << 16);
                pack.z = (unsigned int)cp_f32_to_bf16(((sgn & 16u) ? -g1.x : g1.x) * scale) | ((unsigned int)cp_f32_to_bf16(((sgn & 32u) ? -g1.y : g1.y) * scale) << 16);
                pack.w = (unsigned int)cp_f32_to_bf16(((sgn & 64u) ? -g1.z : g1.z) * scale) | ((unsigned int)cp_f32_to_bf16(((sgn & 128u) ? -g1.w : g1.w) * scale) << 16);
                *reinterpret_cast<uint4*>(out_row + k0) = pack;
            }
        }
    }
}

extern "C" __global__ void dequant_dual_w2_to_bf16_kernel(
    const long long* __restrict__ gate_ptrs,
    const long long* __restrict__ up_ptrs,
    unsigned short* __restrict__ out_bf16,
    int M, int K, int group_shift
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const long long q2_bytes = (long long)M * (K >> 2);
    const int n_g64 = K >> 6;
    const int n_sc = n_g64 >> group_shift;
    int g_sub = lane >> 2;
    int w_i   = lane & 3;

    const unsigned char* bases[2] = {
        (const unsigned char*)__ldg(gate_ptrs + slot),
        (const unsigned char*)__ldg(up_ptrs + slot)
    };
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        const unsigned char* base = bases[which];
        const unsigned int* row_q2_u32 = reinterpret_cast<const unsigned int*>(base + (long long)row * (K >> 2));
        const unsigned short* row_sc = (const unsigned short*)(base + q2_bytes) + (long long)row * n_sc;
        unsigned short* out_row = out_bf16 + ((long long)slot * (2 * M) + (which * M + row)) * K;
        for (int g0 = 0; g0 < n_g64; g0 += 8) {
            int g = g0 + g_sub;
            if (g < n_g64) {
                float sw = cp_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
                unsigned int word = __ldg(row_q2_u32 + g * 4 + w_i);
                unsigned int b0 = word & 0xFFu, b1 = (word >> 8) & 0xFFu, b2 = (word >> 16) & 0xFFu, b3 = (word >> 24) & 0xFFu;
                int base_k = (g << 6) + (w_i << 2);
                #pragma unroll
                for (int sh = 0; sh < 8; sh += 2) {
                    uint2 p;
                    p.x = (unsigned int)cp_f32_to_bf16(sw * (2.0f * (float)((b0 >> sh) & 3u) - 3.0f))
                        | ((unsigned int)cp_f32_to_bf16(sw * (2.0f * (float)((b1 >> sh) & 3u) - 3.0f)) << 16);
                    p.y = (unsigned int)cp_f32_to_bf16(sw * (2.0f * (float)((b2 >> sh) & 3u) - 3.0f))
                        | ((unsigned int)cp_f32_to_bf16(sw * (2.0f * (float)((b3 >> sh) & 3u) - 3.0f)) << 16);
                    *reinterpret_cast<uint2*>(out_row + base_k + (sh << 3)) = p;
                }
            }
        }
    }
}

// ============================================================================
// 2. Batched 4-Branch Hyper-Connection Kernels (Zero FP32 [C, 4, 2048] malloc!)
// ============================================================================

// Grid: (C, hc), Block: (256,)
extern "C" __global__ void hc_rms_norm_batch_kernel(
    const unsigned short* __restrict__ res_hc,   // [C, hc, n_embd] BF16
    const unsigned short* __restrict__ w_norm,   // [hc, n_embd] BF16
    unsigned short* __restrict__ out_xn,         // [C, hc, n_embd] BF16
    int hc, int n_embd, float eps
) {
    int t = blockIdx.x;
    int c = blockIdx.y;
    int tid = threadIdx.x;
    const unsigned short* x_row = res_hc + ((long long)t * hc + c) * n_embd;
    const unsigned short* w_row = w_norm + (long long)c * n_embd;
    unsigned short* o_row = out_xn + ((long long)t * hc + c) * n_embd;

    float sum_sq = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float v = bf16_to_f32(x_row[d]);
        sum_sq += v * v;
    }
    __shared__ float smem[8];
    float inv_rms = rsqrtf(cp_block_reduce_sum_256(sum_sq, smem) / (float)n_embd + eps);
    for (int d = tid; d < n_embd; d += blockDim.x) {
        o_row[d] = cp_f32_to_bf16(bf16_to_f32(x_row[d]) * inv_rms * bf16_to_f32(w_row[d]));
    }
}

// Grid: ((n_embd + 255) / 256, C), Block: (256,)
extern "C" __global__ void hc_mix_pre_batch_kernel(
    const unsigned short* __restrict__ xn,       // [C, hc, n_embd] BF16
    const unsigned short* __restrict__ gate,     // [C, hc, n_embd] BF16
    unsigned short* __restrict__ cur_out,        // [C, n_embd] BF16
    int hc, int n_embd
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= n_embd) return;
    long long t_base = (long long)t * hc * n_embd + d;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        long long idx = t_base + (long long)c * n_embd;
        acc += bf16_to_f32(xn[idx]) * fast_sigmoid(bf16_to_f32(gate[idx]));
    }
    cur_out[(long long)t * n_embd + d] = cp_f32_to_bf16(acc * (1.0f / (float)hc));
}

// Grid: ((hc * n_embd + 255) / 256, C), Block: (256,)
extern "C" __global__ void hc_combine_post_batch_kernel(
    unsigned short* __restrict__ res_hc,         // [C, hc, n_embd] BF16 (in-place)
    const unsigned short* __restrict__ block_out,// [C, n_embd] BF16
    const float* __restrict__ inject,            // [C, hc] FP32
    int hc, int n_embd
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int total = hc * n_embd;
    if (idx >= total) return;
    int c = idx / n_embd;
    int d = idx - c * n_embd;
    float w = 2.0f * fast_sigmoid(inject[(long long)t * hc + c]);
    long long r_pos = (long long)t * total + idx;
    float r = bf16_to_f32(res_hc[r_pos]);
    float b = bf16_to_f32(block_out[(long long)t * n_embd + d]);
    res_hc[r_pos] = cp_f32_to_bf16(r + b * w);
}

// ============================================================================
// 3. Fused GDN Causal Conv1d + SiLU + L2 Norm (Zero [C, 8192] FP32 temp VRAM!)
//    Grid: (64, C), Block: (128,) -> 64 head blocks (16 Q + 16 K + 32 V) x C tokens!
// ============================================================================
extern "C" __global__ void gdn_conv_silu_l2norm_batch_kernel(
    const unsigned short* __restrict__ qkv_mixed, // [C, conv_dim] BF16
    const float* __restrict__ conv_state,         // [3, conv_dim] FP32 (read-only during kernel)
    const float* __restrict__ conv_weight,        // [4, conv_dim] FP32
    float* __restrict__ q_out,                    // [C, 16, 128] FP32
    float* __restrict__ k_out,                    // [C, 16, 128] FP32
    float* __restrict__ v_out,                    // [C, 32, 128] FP32
    int num_k_heads, int num_v_heads, float eps_norm
) {
    int h_blk = blockIdx.x; // 0..63
    int t = blockIdx.y;     // 0..C-1
    int d = threadIdx.x;    // 0..127
    int conv_dim = (2 * num_k_heads + num_v_heads) * 128;
    int ch = h_blk * 128 + d;

    float taps[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int src_t = t + k - 3;
        taps[k] = (src_t < 0)
            ? __ldg(conv_state + (long long)(src_t + 3) * conv_dim + ch)
            : bf16_to_f32(__ldg(qkv_mixed + (long long)src_t * conv_dim + ch));
    }
    float c_val = taps[0] * __ldg(conv_weight + 0 * conv_dim + ch)
                + taps[1] * __ldg(conv_weight + 1 * conv_dim + ch)
                + taps[2] * __ldg(conv_weight + 2 * conv_dim + ch)
                + taps[3] * __ldg(conv_weight + 3 * conv_dim + ch);
    float val = cp_silu(c_val);

    int k_end = 2 * num_k_heads;
    if (h_blk < k_end) {
        __shared__ float smem4[4];
        float tot_sq = cp_block_reduce_sum_128(val * val, smem4);
        float inv_norm = rsqrtf(tot_sq + eps_norm);
        if (h_blk < num_k_heads) {
            q_out[((long long)t * num_k_heads + h_blk) * 128 + d] = val * inv_norm * 0.08838834764831845f;
        } else {
            k_out[((long long)t * num_k_heads + (h_blk - num_k_heads)) * 128 + d] = val * inv_norm;
        }
    } else {
        v_out[((long long)t * num_v_heads + (h_blk - k_end)) * 128 + d] = val;
    }
}

// ============================================================================
// 3B. Register-Resident Chunked GDN Recurrence Kernel (ZERO HBM state traffic!)
//    Grid: (32, 4) -> 128 CTAs (4 CTAs/head, each CTA owns 32 v-rows)
//    Block: (128,) -> 4 warps/CTA, each warp owns 8 v-rows, 32 lanes x 4 k-elems = 128!
//    Each thread holds ONLY 8 * 4 = 32 FP32 registers for S!
// ============================================================================
extern "C" __global__ void gdn_chunked_recurrence_kernel(
    const float* __restrict__ q_in,              // [C, 16, 128] FP32
    const float* __restrict__ k_in,              // [C, 16, 128] FP32
    const float* __restrict__ v_in,              // [C, 32, 128] FP32
    const float* __restrict__ beta_raw,          // [C, 32] FP32
    const float* __restrict__ alpha_raw,         // [C, 32] FP32
    const float* __restrict__ ssm_dt,            // [32] FP32
    const float* __restrict__ ssm_a,             // [32] FP32
    void* __restrict__ state_s,                  // [32, 128, 128] BF16 or FP32 (in-place!)
    float* __restrict__ out_raw,                 // [C, 32, 128] FP32
    int C,
    int num_k_heads,
    int state_is_bf16
) {
    int h = blockIdx.x;          // 0..31
    int kh = h % num_k_heads;    // 0..15
    int tile = blockIdx.y;       // 0..3 (32 v-rows per tile)
    int warp = threadIdx.x >> 5; // 0..3 (8 v-rows per warp)
    int lane = threadIdx.x & 31; // 0..31 (4 k-elems per lane)

    int j_base = tile * 32 + warp * 8;
    float dt_h = __ldg(ssm_dt + h);
    float a_h  = __ldg(ssm_a + h);

    // 1. Load 8 rows of S[h, j_base..j_base+7, lane*4..lane*4+3] ONCE into registers!
    float4 s[8];
    if (state_is_bf16) {
        const uint2* S_bf16 = reinterpret_cast<const uint2*>(state_s) + (long long)h * (128 * 32);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint2 u = S_bf16[(j_base + r) * 32 + lane];
            s[r].x = bf16_to_f32((unsigned short)(u.x & 0xFFFFu));
            s[r].y = bf16_to_f32((unsigned short)(u.x >> 16));
            s[r].z = bf16_to_f32((unsigned short)(u.y & 0xFFFFu));
            s[r].w = bf16_to_f32((unsigned short)(u.y >> 16));
        }
    } else {
        const float4* S_f32 = reinterpret_cast<const float4*>(state_s) + (long long)h * (128 * 32);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r] = S_f32[(j_base + r) * 32 + lane];
        }
    }

    // 2. Process all C timesteps purely in registers (ZERO __syncthreads()!)
    for (int t = 0; t < C; ++t) {
        long long qk_off = ((long long)t * num_k_heads + kh) * 32 + lane;
        float4 q4 = __ldg(reinterpret_cast<const float4*>(q_in) + qk_off);
        float4 k4 = __ldg(reinterpret_cast<const float4*>(k_in) + qk_off);

        float beta_h  = fast_sigmoid(__ldg(beta_raw + (long long)t * 32 + h));
        float g_val   = cp_softplus(__ldg(alpha_raw + (long long)t * 32 + h) + dt_h) * a_h;
        float decay_h = __expf(g_val);

        const float* v_row = v_in + ((long long)t * 32 + h) * 128 + j_base;
        float* o_row = out_raw + ((long long)t * 32 + h) * 128 + j_base;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r].x *= decay_h;
            s[r].y *= decay_h;
            s[r].z *= decay_h;
            s[r].w *= decay_h;

            float vp = s[r].x * k4.x + s[r].y * k4.y + s[r].z * k4.z + s[r].w * k4.w;
            vp = warp_reduce_sum_all(vp);

            float delta = beta_h * (__ldg(v_row + r) - vp);
            s[r].x = fmaf(k4.x, delta, s[r].x);
            s[r].y = fmaf(k4.y, delta, s[r].y);
            s[r].z = fmaf(k4.z, delta, s[r].z);
            s[r].w = fmaf(k4.w, delta, s[r].w);

            float o = s[r].x * q4.x + s[r].y * q4.y + s[r].z * q4.z + s[r].w * q4.w;
            o = warp_reduce_sum_all(o);
            if (lane == 0) {
                o_row[r] = o;
            }
            if (state_is_bf16) {
                s[r].x = bf16_to_f32(cp_f32_to_bf16(s[r].x));
                s[r].y = bf16_to_f32(cp_f32_to_bf16(s[r].y));
                s[r].z = bf16_to_f32(cp_f32_to_bf16(s[r].z));
                s[r].w = bf16_to_f32(cp_f32_to_bf16(s[r].w));
            }
        }
    }

    // 3. Write updated S back ONCE!
    if (state_is_bf16) {
        uint2* S_bf16 = reinterpret_cast<uint2*>(state_s) + (long long)h * (128 * 32);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint2 u;
            u.x = (unsigned int)cp_f32_to_bf16(s[r].x) | ((unsigned int)cp_f32_to_bf16(s[r].y) << 16);
            u.y = (unsigned int)cp_f32_to_bf16(s[r].z) | ((unsigned int)cp_f32_to_bf16(s[r].w) << 16);
            S_bf16[(j_base + r) * 32 + lane] = u;
        }
    } else {
        float4* S_f32 = reinterpret_cast<float4*>(state_s) + (long long)h * (128 * 32);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_f32[(j_base + r) * 32 + lane] = s[r];
        }
    }
}

// GDN Batched RMSNorm + sigmoid(z_gate) -> BF16 [C, 32, 128]
// Grid: (32, C), Block: (128,)
extern "C" __global__ void gdn_norm_gate_batch_kernel(
    const float* __restrict__ out_raw,           // [C, 32, 128] FP32
    const unsigned short* __restrict__ z_gate,   // [C, 32, 128] BF16
    const float* __restrict__ ssm_norm,          // [128] FP32
    unsigned short* __restrict__ out_bf16,       // [C, 32, 128] BF16
    float eps_norm
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x; // 0..127
    long long off = ((long long)t * 32 + h) * 128 + d;
    float v = out_raw[off];
    __shared__ float smem4[4];
    float tot_sq = cp_block_reduce_sum_128(v * v, smem4);
    float inv_rms = rsqrtf(tot_sq / 128.0f + eps_norm);
    float gated = v * inv_rms * __ldg(ssm_norm + d) * fast_sigmoid(bf16_to_f32(z_gate[off]));
    out_bf16[off] = cp_f32_to_bf16(gated);
}

// ============================================================================
// 4. Batched QSA Group-32 INT4 KV Cache Write, Dequant, & Indexer Pool Update
// ============================================================================

// 4A. Write [C, n_head_kv, 256] rotated K & V (BF16) -> INT4 KV cache at [pos0 .. pos0+C-1]
// Grid: (C, n_head_kv), Block: (256,) -> 8 warps = 8 Group-32 groups!
extern "C" __global__ void qsa_write_kv_int4_batch_kernel(
    const unsigned short* __restrict__ k_rot,    // [C, n_head_kv, 256] BF16
    const unsigned short* __restrict__ v_in,     // [C, n_head_kv, 256] BF16
    unsigned char* __restrict__ k_int4,          // [max_seq, n_head_kv, 128] UINT8
    unsigned char* __restrict__ v_int4,          // [max_seq, n_head_kv, 128] UINT8
    unsigned short* __restrict__ k_scale_f16,    // [max_seq, n_head_kv, 8] FP16
    unsigned short* __restrict__ v_scale_f16,    // [max_seq, n_head_kv, 8] FP16
    int pos0, int n_head_kv
) {
    int t = blockIdx.x;
    int kh = blockIdx.y;
    int d = threadIdx.x; // 0..255
    int lane = d & 31;
    int warp = d >> 5;

    long long src_off = ((long long)t * n_head_kv + kh) * 256 + d;
    long long kv_slot = (long long)(pos0 + t) * n_head_kv + kh;

    float xk = bf16_to_f32(k_rot[src_off]);
    float k_amax = warp_reduce_max(fabsf(xk));
    k_amax = __shfl_sync(0xffffffffu, k_amax, 0);
    float ks = fmaxf(k_amax / 7.0f, 1e-8f);
    int kq = __float2int_rn(xk / ks);
    kq = max(-7, min(7, kq)) + 8;
    int kq_odd = __shfl_down_sync(0xffffffffu, kq, 1);
    if ((lane & 1) == 0) {
        k_int4[kv_slot * 128 + (d >> 1)] = (unsigned char)((kq & 0xFu) | ((kq_odd & 0xFu) << 4));
    }
    if (lane == 0) {
        k_scale_f16[kv_slot * 8 + warp] = cp_f32_to_f16(ks);
    }

    float xv = bf16_to_f32(v_in[src_off]);
    float v_amax = warp_reduce_max(fabsf(xv));
    v_amax = __shfl_sync(0xffffffffu, v_amax, 0);
    float vs = fmaxf(v_amax / 7.0f, 1e-8f);
    int vq = __float2int_rn(xv / vs);
    vq = max(-7, min(7, vq)) + 8;
    int vq_odd = __shfl_down_sync(0xffffffffu, vq, 1);
    if ((lane & 1) == 0) {
        v_int4[kv_slot * 128 + (d >> 1)] = (unsigned char)((vq & 0xFu) | ((vq_odd & 0xFu) << 4));
    }
    if (lane == 0) {
        v_scale_f16[kv_slot * 8 + warp] = cp_f32_to_f16(vs);
    }
}

// 4B. Dequantize INT4 KV [0 .. L-1] -> [L, n_head_kv, 256] BF16 for past-context FlashAttention!
// Grid: (L, n_head_kv), Block: (128,) -> each thread unpacks 2 elements (1 byte)
extern "C" __global__ void qsa_dequant_kv_int4_kernel(
    const unsigned char* __restrict__ k_int4,    // [max_seq, n_head_kv, 128] UINT8
    const unsigned char* __restrict__ v_int4,    // [max_seq, n_head_kv, 128] UINT8
    const unsigned short* __restrict__ k_sc_f16, // [max_seq, n_head_kv, 8] FP16
    const unsigned short* __restrict__ v_sc_f16, // [max_seq, n_head_kv, 8] FP16
    unsigned short* __restrict__ k_out_bf16,     // [L, n_head_kv, 256] BF16
    unsigned short* __restrict__ v_out_bf16,     // [L, n_head_kv, 256] BF16
    int n_head_kv
) {
    int pos = blockIdx.x;
    int kh = blockIdx.y;
    int b = threadIdx.x; // 0..127 (byte index -> elems 2*b and 2*b+1)
    int grp = b >> 4;    // 0..7 (group of 32 elems = 16 bytes)

    long long slot = (long long)pos * n_head_kv + kh;
    float ks = cp_f16_to_f32(__ldg(k_sc_f16 + slot * 8 + grp));
    float vs = cp_f16_to_f32(__ldg(v_sc_f16 + slot * 8 + grp));

    unsigned char kb = __ldg(k_int4 + slot * 128 + b);
    unsigned char vb = __ldg(v_int4 + slot * 128 + b);

    long long dst = slot * 256 + (b << 1);
    k_out_bf16[dst + 0] = cp_f32_to_bf16(((float)(int)(kb & 0xFu) - 8.0f) * ks);
    k_out_bf16[dst + 1] = cp_f32_to_bf16(((float)(int)(kb >> 4)   - 8.0f) * ks);
    v_out_bf16[dst + 0] = cp_f32_to_bf16(((float)(int)(vb & 0xFu) - 8.0f) * vs);
    v_out_bf16[dst + 1] = cp_f32_to_bf16(((float)(int)(vb >> 4)   - 8.0f) * vs);
}

// 4C. Batched Indexer Pool Updater (matches qsa_indexer_update_pool_dpos_kernel bit-for-bit!)
// Grid: (1,), Block: (128,) -> sequential over C tokens (C <= 1024 -> < 30 us!)
extern "C" __global__ void qsa_indexer_update_pool_batch_kernel(
    const unsigned short* __restrict__ k_raw_bf16, // [C, 128] BF16
    float* __restrict__ idx_k_ring,                // [4, 128] FP32
    const float* __restrict__ k_norm_w,            // [128] FP32
    const float* __restrict__ rope_cos_table,      // [max_ctx, rope_dim/2] FP32
    const float* __restrict__ rope_sin_table,      // [max_ctx, rope_dim/2] FP32
    signed char* __restrict__ k_pool_int8,         // [max_blocks, 128] INT8
    float* __restrict__ k_pool_scale,              // [max_blocks] FP32
    signed char* __restrict__ k_super_int8,        // [max_super, 128] INT8
    float* __restrict__ k_super_scale,             // [max_super] FP32
    int pos0, int C, int rope_dim, float eps
) {
    int d = threadIdx.x; // 0..127
    int half_r = rope_dim >> 1;
    __shared__ float smem4[4];
    __shared__ float smem_vec[128];

    for (int t = 0; t < C; ++t) {
        int pos = pos0 + t;
        int slot = pos & 3;
        idx_k_ring[slot * 128 + d] = bf16_to_f32(k_raw_bf16[(long long)t * 128 + d]);
        __syncthreads();
        if (slot != 3) continue;

        float km = 0.25f * (
            idx_k_ring[0 * 128 + d] + idx_k_ring[1 * 128 + d] +
            idx_k_ring[2 * 128 + d] + idx_k_ring[3 * 128 + d]
        );
        float sq = cp_block_reduce_sum_128(km * km, smem4);
        float inv_rms = rsqrtf(sq / 128.0f + eps);
        smem_vec[d] = km * inv_rms * k_norm_w[d];
        __syncthreads();

        int blk_start = pos - 3;
        const float* cos_p = rope_cos_table + (long long)blk_start * half_r;
        const float* sin_p = rope_sin_table + (long long)blk_start * half_r;
        float k_rot = smem_vec[d];
        if (d < rope_dim) {
            if (d < half_r) {
                k_rot = smem_vec[d] * cos_p[d] - smem_vec[d + half_r] * sin_p[d];
            } else {
                int j = d - half_r;
                k_rot = smem_vec[j] * sin_p[j] + smem_vec[d] * cos_p[j];
            }
        }

        float amax = cp_block_reduce_max_128(fabsf(k_rot), smem4);
        float sc = fmaxf(amax / 127.0f, 1e-8f);
        int q = __float2int_rn(k_rot / sc);
        q = max(-127, min(127, q));
        int blk = pos >> 2;
        k_pool_int8[(long long)blk * 128 + d] = (signed char)q;
        if (d == 0) k_pool_scale[blk] = sc;
        __syncthreads();

        if ((blk & 3) != 3) continue;
        int sblk = blk >> 2;
        int b0 = sblk << 2;
        float s_val = 0.25f * (
            (float)k_pool_int8[(long long)(b0 + 0) * 128 + d] * k_pool_scale[b0 + 0] +
            (float)k_pool_int8[(long long)(b0 + 1) * 128 + d] * k_pool_scale[b0 + 1] +
            (float)k_pool_int8[(long long)(b0 + 2) * 128 + d] * k_pool_scale[b0 + 2] +
            (float)k_pool_int8[(long long)(b0 + 3) * 128 + d] * k_pool_scale[b0 + 3]
        );
        float s_amax = cp_block_reduce_max_128(fabsf(s_val), smem4);
        float s_sc = fmaxf(s_amax / 127.0f, 1e-8f);
        int sq_i = __float2int_rn(s_val / s_sc);
        sq_i = max(-127, min(127, sq_i));
        k_super_int8[(long long)sblk * 128 + d] = (signed char)sq_i;
        if (d == 0) k_super_scale[sblk] = s_sc;
        __syncthreads();
    }
}

// ============================================================================
// 5. Fused 128-bit MoE Bucket Pack & Unpack Kernels (Zero Python copy loops!)
//    Grid: (B, m_pad), Block: (256,) -> 1 uint4 (8 BF16) per thread = 2048 BF16/CTA!
// ============================================================================
extern "C" __global__ void moe_pack_x_batch_kernel(
    const uint4* __restrict__ x_sorted,          // [N_valid, n_embd/8] uint4
    const int* __restrict__ d_offs,              // [B] int32 start offset in x_sorted
    const int* __restrict__ d_cnts,              // [B] int32 token count for expert b
    uint4* __restrict__ x_pad,                   // [B, m_pad, n_embd/8] uint4
    int m_pad, int n_u4
) {
    int b = blockIdx.x;
    int r = blockIdx.y;
    int col = threadIdx.x;
    if (col >= n_u4) return;
    int cnt = __ldg(d_cnts + b);
    long long dst_idx = ((long long)b * m_pad + r) * n_u4 + col;
    if (r < cnt) {
        int src_row = __ldg(d_offs + b) + r;
        x_pad[dst_idx] = x_sorted[(long long)src_row * n_u4 + col];
    } else {
        uint4 z; z.x = 0u; z.y = 0u; z.z = 0u; z.w = 0u;
        x_pad[dst_idx] = z;
    }
}

extern "C" __global__ void moe_unpack_y_batch_kernel(
    const uint4* __restrict__ y_pad,             // [B, m_pad, n_embd/8] uint4
    const int* __restrict__ d_offs,              // [B] int32 start offset in out_sorted
    const int* __restrict__ d_cnts,              // [B] int32 token count for expert b
    uint4* __restrict__ out_sorted,              // [N_valid, n_embd/8] uint4
    int m_pad, int n_u4
) {
    int b = blockIdx.x;
    int r = blockIdx.y;
    int col = threadIdx.x;
    if (col >= n_u4) return;
    int cnt = __ldg(d_cnts + b);
    if (r >= cnt) return;
    int dst_row = __ldg(d_offs + b) + r;
    out_sorted[(long long)dst_row * n_u4 + col] = y_pad[((long long)b * m_pad + r) * n_u4 + col];
}

// ============================================================================
// 6. Direct-Quantized Small-M (1 <= cnt <= 8) MoE GEMM Kernels (ZERO BF16 Weight Write!)
//    Grid: ((M + 7) / 8, B_experts), Block: (256,) -> 8 warps/CTA, 1 warp/row!
//    Reads quantized expert weights ONCE from GDDR6 and multiplies by all 1..8 tokens in registers!
// ============================================================================
__device__ __forceinline__ void cp_acc8_tokens(
    float scale, const float qv[8],
    const unsigned short* __restrict__ x_sorted,
    int off, int cnt, int K, int k0, float acc[8]
) {
    for (int t = 0; t < cnt; ++t) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_sorted + (long long)(off + t) * K + k0));
        float d = 0.0f;
        d = fmaf(qv[0], bf16_to_f32((unsigned short)(xv.x & 0xFFFFu)), d);
        d = fmaf(qv[1], bf16_to_f32((unsigned short)(xv.x >> 16)),     d);
        d = fmaf(qv[2], bf16_to_f32((unsigned short)(xv.y & 0xFFFFu)), d);
        d = fmaf(qv[3], bf16_to_f32((unsigned short)(xv.y >> 16)),     d);
        d = fmaf(qv[4], bf16_to_f32((unsigned short)(xv.z & 0xFFFFu)), d);
        d = fmaf(qv[5], bf16_to_f32((unsigned short)(xv.z >> 16)),     d);
        d = fmaf(qv[6], bf16_to_f32((unsigned short)(xv.w & 0xFFFFu)), d);
        d = fmaf(qv[7], bf16_to_f32((unsigned short)(xv.w >> 16)),     d);
        acc[t] = fmaf(scale, d, acc[t]);
    }
}

__device__ __forceinline__ void cp_store_small_m(
    float acc[8], int cnt, int lane, int off, int row, int M,
    unsigned short* __restrict__ out_sorted
) {
    for (int t = 0; t < cnt; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            out_sorted[(long long)(off + t) * M + row] = cp_f32_to_bf16(s);
        }
    }
}

extern "C" __global__ void moe_small_m_iq2_s_kernel(
    const long long* __restrict__ ptr_table,
    const unsigned long long* __restrict__ iq2s_grid,
    const unsigned short* __restrict__ x_sorted,
    const int* __restrict__ d_offs,
    const int* __restrict__ d_cnts,
    unsigned short* __restrict__ out_sorted,
    int M, int K
) {
    __shared__ uint2 sm_grid[1024];
    const uint2* g_src = (const uint2*)iq2s_grid;
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_grid[threadIdx.x + i * 256] = __ldg(g_src + threadIdx.x + i * 256);
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int off = __ldg(d_offs + slot);
    int cnt = __ldg(d_cnts + slot);
    const unsigned char* W = (const unsigned char*)__ldg(ptr_table + slot);
    int n_blk = K >> 8;
    const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 82;

    int il = lane >> 3;
    int ib = lane & 7;
    int q_off = 4 * ib + il;
    int sc_shift = 4 * (il >> 1);
    int qh_shift = 2 * il;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < n_blk; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 82;
        float d_all = (lane == 0) ? cp_ld_f16(blk) : 0.0f;
        d_all = __shfl_sync(0xffffffffu, d_all, 0);

        unsigned int qs_b = __ldg(blk + 2 + q_off);
        unsigned int sgn  = __ldg(blk + 34 + q_off);
        unsigned int qh_b = __ldg(blk + 66 + ib);
        unsigned int sc_b = __ldg(blk + 74 + ib);

        uint2 g = sm_grid[qs_b | (((qh_b >> qh_shift) & 3u) << 8)];
        float scale = d_all * (0.5f + (float)((sc_b >> sc_shift) & 0xFu)) * 0.25f;
        float qv[8];
        cp_unpack_u8x4_signed_f32(g.x, sgn,      qv[0], qv[1], qv[2], qv[3]);
        cp_unpack_u8x4_signed_f32(g.y, sgn >> 4, qv[4], qv[5], qv[6], qv[7]);
        cp_acc8_tokens(scale, qv, x_sorted, off, cnt, K, (b << 8) + 32 * ib + 8 * il, acc);
    }
    cp_store_small_m(acc, cnt, lane, off, row, M, out_sorted);
}

extern "C" __global__ void moe_small_m_iq3_s_kernel(
    const long long* __restrict__ ptr_table,
    const float4* __restrict__ iq3s_grid,
    const unsigned short* __restrict__ x_sorted,
    const int* __restrict__ d_offs,
    const int* __restrict__ d_cnts,
    unsigned short* __restrict__ out_sorted,
    int M, int K
) {
    __shared__ float4 sm_grid[512];
    sm_grid[threadIdx.x]       = __ldg(iq3s_grid + threadIdx.x);
    sm_grid[threadIdx.x + 256] = __ldg(iq3s_grid + threadIdx.x + 256);
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int off = __ldg(d_offs + slot);
    int cnt = __ldg(d_cnts + slot);
    const unsigned char* W = (const unsigned char*)__ldg(ptr_table + slot);
    int n_blk = K >> 8;
    const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 110;

    int il = lane >> 3;
    int ib = lane & 7;
    int qs_off = 8 * ib + 2 * il;
    int sgn_off = 4 * ib + il;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);
    int qh_shift = 2 * il;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < n_blk; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 110;
        float d_all = (lane == 0) ? cp_ld_f16(blk) : 0.0f;
        d_all = __shfl_sync(0xffffffffu, d_all, 0);

        unsigned int q0 = __ldg(blk + 2 + qs_off);
        unsigned int q1 = __ldg(blk + 3 + qs_off);
        unsigned int qh_b = __ldg(blk + 66 + ib);
        unsigned int sgn  = __ldg(blk + 74 + sgn_off);
        unsigned int sc_b = __ldg(blk + 106 + sc_idx);

        float4 g0 = sm_grid[q0 | (((qh_b >> qh_shift) & 1u) << 8)];
        float4 g1 = sm_grid[q1 | (((qh_b >> (qh_shift + 1)) & 1u) << 8)];
        float scale = d_all * (float)(1 + 2 * (int)((sc_b >> sc_shift) & 0xFu));
        float qv[8];
        qv[0] = (sgn & 1u) ? -g0.x : g0.x; qv[1] = (sgn & 2u) ? -g0.y : g0.y;
        qv[2] = (sgn & 4u) ? -g0.z : g0.z; qv[3] = (sgn & 8u) ? -g0.w : g0.w;
        qv[4] = (sgn & 16u) ? -g1.x : g1.x; qv[5] = (sgn & 32u) ? -g1.y : g1.y;
        qv[6] = (sgn & 64u) ? -g1.z : g1.z; qv[7] = (sgn & 128u) ? -g1.w : g1.w;
        cp_acc8_tokens(scale, qv, x_sorted, off, cnt, K, (b << 8) + 32 * ib + 8 * il, acc);
    }
    cp_store_small_m(acc, cnt, lane, off, row, M, out_sorted);
}

// 4 rows/warp (32 rows/CTA) amortizes 4 KB SMEM grid load 4x!
extern "C" __global__ void moe_small_m_iq3_xxs_kernel(
    const long long* __restrict__ ptr_table,
    const float4* __restrict__ iq3xxs_grid,
    const unsigned short* __restrict__ x_sorted,
    const int* __restrict__ d_offs,
    const int* __restrict__ d_cnts,
    unsigned short* __restrict__ out_sorted,
    int M, int K
) {
    __shared__ float4 sm_grid[256];
    __shared__ unsigned char sm_ksigns[128];
    sm_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    if (threadIdx.x < 128) sm_ksigns[threadIdx.x] = cp_ksigns_iq2xs[threadIdx.x];
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int off = __ldg(d_offs + slot);
    int cnt = __ldg(d_cnts + slot);
    const unsigned char* W = (const unsigned char*)__ldg(ptr_table + slot);
    int n_blk = K >> 8;

    int il = lane >> 3;
    int ib = lane & 7;
    int qs_off = 8 * ib + 2 * il;
    int gas_off = 66 + 4 * ib;
    int sgn_shift = 7 * il;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int row = blockIdx.x * 32 + r_it * 8 + warp;
        if (row >= M) break;
        const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 98;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < n_blk; ++b) {
            const unsigned char* blk = row_ptr + (long long)b * 98;
            float d_all = (lane == 0) ? cp_ld_f16(blk) : 0.0f;
            d_all = __shfl_sync(0xffffffffu, d_all, 0);

            unsigned int q0 = __ldg(blk + 2 + qs_off);
            unsigned int q1 = __ldg(blk + 3 + qs_off);
            unsigned int aux32 = (unsigned int)cp_ld_u16(blk + gas_off) | ((unsigned int)cp_ld_u16(blk + gas_off + 2) << 16);

            float4 g0 = sm_grid[q0];
            float4 g1 = sm_grid[q1];
            unsigned int sgn = sm_ksigns[(aux32 >> sgn_shift) & 127u];
            float scale = d_all * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            float qv[8];
            qv[0] = (sgn & 1u) ? -g0.x : g0.x; qv[1] = (sgn & 2u) ? -g0.y : g0.y;
            qv[2] = (sgn & 4u) ? -g0.z : g0.z; qv[3] = (sgn & 8u) ? -g0.w : g0.w;
            qv[4] = (sgn & 16u) ? -g1.x : g1.x; qv[5] = (sgn & 32u) ? -g1.y : g1.y;
            qv[6] = (sgn & 64u) ? -g1.z : g1.z; qv[7] = (sgn & 128u) ? -g1.w : g1.w;
            cp_acc8_tokens(scale, qv, x_sorted, off, cnt, K, (b << 8) + 32 * ib + 8 * il, acc);
        }
        cp_store_small_m(acc, cnt, lane, off, row, M, out_sorted);
    }
}

extern "C" __global__ void moe_small_m_q4_k_kernel(
    const long long* __restrict__ ptr_table,
    const unsigned short* __restrict__ x_sorted,
    const int* __restrict__ d_offs,
    const int* __restrict__ d_cnts,
    unsigned short* __restrict__ out_sorted,
    int M, int K
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int off = __ldg(d_offs + slot);
    int cnt = __ldg(d_cnts + slot);
    const unsigned char* W = (const unsigned char*)__ldg(ptr_table + slot);
    int n_blk = K >> 8;
    const unsigned char* row_ptr = W + (long long)row * (long long)n_blk * 144;

    int il = lane >> 3;
    int ir = lane & 7;
    int is = 2 * il;
    int q_off = 32 * il + 4 * ir;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < n_blk; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 144;
        float dall = cp_ld_f16(blk);
        float dmin = cp_ld_f16(blk + 2);
        const unsigned char* sc_ptr = blk + 4;
        const unsigned char* q = blk + 16 + q_off;

        unsigned char sc0, m0, sc1, m1;
        cp_get_scale_min_k4(is + 0, sc_ptr, sc0, m0);
        cp_get_scale_min_k4(is + 1, sc_ptr, sc1, m1);
        float d1 = dall * (float)sc0, mv1 = dmin * (float)m0;
        float d2 = dall * (float)sc1, mv2 = dmin * (float)m1;

        float w0[4], w1[4];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            unsigned char qv = __ldg(q + l);
            w0[l] = d1 * (float)(qv & 0xFu) - mv1;
            w1[l] = d2 * (float)(qv >> 4)   - mv2;
        }
        int k0 = (b << 8) + 64 * il + 4 * ir;
        for (int t = 0; t < cnt; ++t) {
            const unsigned short* xr = x_sorted + (long long)(off + t) * K;
            uint2 x0 = __ldg(reinterpret_cast<const uint2*>(xr + k0));
            uint2 x1 = __ldg(reinterpret_cast<const uint2*>(xr + k0 + 32));
            acc[t] = fmaf(w0[0], bf16_to_f32((unsigned short)(x0.x & 0xFFFFu)), acc[t]);
            acc[t] = fmaf(w0[1], bf16_to_f32((unsigned short)(x0.x >> 16)),     acc[t]);
            acc[t] = fmaf(w0[2], bf16_to_f32((unsigned short)(x0.y & 0xFFFFu)), acc[t]);
            acc[t] = fmaf(w0[3], bf16_to_f32((unsigned short)(x0.y >> 16)),     acc[t]);
            acc[t] = fmaf(w1[0], bf16_to_f32((unsigned short)(x1.x & 0xFFFFu)), acc[t]);
            acc[t] = fmaf(w1[1], bf16_to_f32((unsigned short)(x1.x >> 16)),     acc[t]);
            acc[t] = fmaf(w1[2], bf16_to_f32((unsigned short)(x1.y & 0xFFFFu)), acc[t]);
            acc[t] = fmaf(w1[3], bf16_to_f32((unsigned short)(x1.y >> 16)),     acc[t]);
        }
    }
    cp_store_small_m(acc, cnt, lane, off, row, M, out_sorted);
}

extern "C" __global__ void moe_small_m_w2_kernel(
    const long long* __restrict__ ptr_table,
    const unsigned short* __restrict__ x_sorted,
    const int* __restrict__ d_offs,
    const int* __restrict__ d_cnts,
    unsigned short* __restrict__ out_sorted,
    int M, int K, int group_shift
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int off = __ldg(d_offs + slot);
    int cnt = __ldg(d_cnts + slot);
    const unsigned char* base = (const unsigned char*)__ldg(ptr_table + slot);
    const long long q2_bytes = (long long)M * (K >> 2);
    const int n_g64 = K >> 6;
    const int n_sc = n_g64 >> group_shift;
    const unsigned int* row_q2_u32 = reinterpret_cast<const unsigned int*>(base + (long long)row * (K >> 2));
    const unsigned short* row_sc = (const unsigned short*)(base + q2_bytes) + (long long)row * n_sc;

    int g_sub = lane >> 2;  // 0..7
    int w_i   = lane & 3;   // 0..3
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int g0 = 0; g0 < n_g64; g0 += 8) {
        int g = g0 + g_sub;
        if (g < n_g64) {
            float sw = cp_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
            unsigned int word = __ldg(row_q2_u32 + g * 4 + w_i);
            unsigned int b0 = word & 0xFFu;
            unsigned int b1 = (word >> 8) & 0xFFu;
            unsigned int b2 = (word >> 16) & 0xFFu;
            unsigned int b3 = (word >> 24) & 0xFFu;
            int base_k = (g << 6) + (w_i << 2);

            for (int t = 0; t < cnt; ++t) {
                const unsigned short* xr = x_sorted + (long long)(off + t) * K + base_k;
                float d = 0.0f;
                #pragma unroll
                for (int sh = 0; sh < 8; sh += 2) {
                    uint2 xv = __ldg(reinterpret_cast<const uint2*>(xr + (sh << 3)));
                    d = fmaf(2.0f * (float)((b0 >> sh) & 3u) - 3.0f, bf16_to_f32((unsigned short)(xv.x & 0xFFFFu)), d);
                    d = fmaf(2.0f * (float)((b1 >> sh) & 3u) - 3.0f, bf16_to_f32((unsigned short)(xv.x >> 16)),     d);
                    d = fmaf(2.0f * (float)((b2 >> sh) & 3u) - 3.0f, bf16_to_f32((unsigned short)(xv.y & 0xFFFFu)), d);
                    d = fmaf(2.0f * (float)((b3 >> sh) & 3u) - 3.0f, bf16_to_f32((unsigned short)(xv.y >> 16)),     d);
                }
                acc[t] = fmaf(sw, d, acc[t]);
            }
        }
    }
    cp_store_small_m(acc, cnt, lane, off, row, M, out_sorted);
}

// 6B. Zero-Malloc Weighted Scatter-Add for MoE Reduce (eliminates 512 MiB FP32 temp at C=4096!)
// Grid: ((n_embd + 255) / 256, N_valid), Block: (256,)
extern "C" __global__ void moe_weighted_scatter_add_kernel(
    const unsigned short* __restrict__ out_sorted, // [N_valid, n_embd] BF16
    const long long* __restrict__ sorted_tok,      // [N_valid] int64
    const float* __restrict__ sorted_w,            // [N_valid] FP32
    float* __restrict__ moe_out,                   // [C, n_embd] FP32 (zero-initialized!)
    int n_embd
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (d >= n_embd) return;
    long long tok = __ldg(sorted_tok + i);
    float w = __ldg(sorted_w + i);
    float v = bf16_to_f32(__ldg(out_sorted + (long long)i * n_embd + d));
    atomicAdd(moe_out + tok * n_embd + d, w * v);
}

// 6C. Fused Small-M Dual Gate+Up+SwiGLU (1 launch, shared SMEM grid & x_sorted, ZERO g_buf/u_buf!)
__device__ __forceinline__ void cp_store_small_m_swiglu(
    float g_acc[8], float u_acc[8], int cnt, int lane, int off, int row, int M,
    unsigned short* __restrict__ act_out
) {
    for (int t = 0; t < cnt; ++t) {
        float gs = warp_reduce_sum(g_acc[t]);
        float us = warp_reduce_sum(u_acc[t]);
        if (lane == 0) {
            act_out[(long long)(off + t) * M + row] = cp_f32_to_bf16(cp_silu(gs) * us);
        }
    }
}

// 4 rows/warp (32 rows/CTA) amortizes 8 KB SMEM grid load 4x!
extern "C" __global__ void moe_small_m_dual_gu_swiglu_iq2_s_kernel(
    const long long* __restrict__ gate_ptrs,
    const long long* __restrict__ up_ptrs,
    const unsigned long long* __restrict__ iq2s_grid,
    const unsigned short* __restrict__ x_sorted,
    const int* __restrict__ d_offs,
    const int* __restrict__ d_cnts,
    unsigned short* __restrict__ act_out,
    int M, int K
) {
    __shared__ uint2 sm_grid[1024];
    const uint2* g_src = (const uint2*)iq2s_grid;
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_grid[threadIdx.x + i * 256] = __ldg(g_src + threadIdx.x + i * 256);
    __syncthreads();

    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int off = __ldg(d_offs + slot);
    int cnt = __ldg(d_cnts + slot);
    int n_blk = K >> 8;
    const unsigned char* g_base = (const unsigned char*)__ldg(gate_ptrs + slot);
    const unsigned char* u_base = (const unsigned char*)__ldg(up_ptrs + slot);

    int il = lane >> 3, ib = lane & 7;
    int q_off = 4 * ib + il, sc_shift = 4 * (il >> 1), qh_shift = 2 * il;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        int row = blockIdx.x * 32 + r_it * 8 + warp;
        if (row >= M) break;
        const unsigned char* g_row = g_base + (long long)row * (long long)n_blk * 82;
        const unsigned char* u_row = u_base + (long long)row * (long long)n_blk * 82;

        float g_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int b = 0; b < n_blk; ++b) {
            int k0 = (b << 8) + 32 * ib + 8 * il;
            const unsigned char* gb = g_row + (long long)b * 82;
            const unsigned char* ub = u_row + (long long)b * 82;
            float gd = __shfl_sync(0xffffffffu, (lane == 0) ? cp_ld_f16(gb) : 0.0f, 0);
            float ud = __shfl_sync(0xffffffffu, (lane == 0) ? cp_ld_f16(ub) : 0.0f, 0);

            uint2 gg = sm_grid[__ldg(gb + 2 + q_off) | (((__ldg(gb + 66 + ib) >> qh_shift) & 3u) << 8)];
            uint2 ug = sm_grid[__ldg(ub + 2 + q_off) | (((__ldg(ub + 66 + ib) >> qh_shift) & 3u) << 8)];
            unsigned int gsgn = __ldg(gb + 34 + q_off), usgn = __ldg(ub + 34 + q_off);
            float gsc = gd * (0.5f + (float)((__ldg(gb + 74 + ib) >> sc_shift) & 0xFu)) * 0.25f;
            float usc = ud * (0.5f + (float)((__ldg(ub + 74 + ib) >> sc_shift) & 0xFu)) * 0.25f;

            float gq[8], uq[8];
            cp_unpack_u8x4_signed_f32(gg.x, gsgn, gq[0], gq[1], gq[2], gq[3]);
            cp_unpack_u8x4_signed_f32(gg.y, gsgn >> 4, gq[4], gq[5], gq[6], gq[7]);
            cp_unpack_u8x4_signed_f32(ug.x, usgn, uq[0], uq[1], uq[2], uq[3]);
            cp_unpack_u8x4_signed_f32(ug.y, usgn >> 4, uq[4], uq[5], uq[6], uq[7]);

            for (int t = 0; t < cnt; ++t) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_sorted + (long long)(off + t) * K + k0));
                float x0 = bf16_to_f32((unsigned short)(xv.x & 0xFFFFu)), x1 = bf16_to_f32((unsigned short)(xv.x >> 16));
                float x2 = bf16_to_f32((unsigned short)(xv.y & 0xFFFFu)), x3 = bf16_to_f32((unsigned short)(xv.y >> 16));
                float x4 = bf16_to_f32((unsigned short)(xv.z & 0xFFFFu)), x5 = bf16_to_f32((unsigned short)(xv.z >> 16));
                float x6 = bf16_to_f32((unsigned short)(xv.w & 0xFFFFu)), x7 = bf16_to_f32((unsigned short)(xv.w >> 16));
                float dg = gq[0]*x0 + gq[1]*x1 + gq[2]*x2 + gq[3]*x3 + gq[4]*x4 + gq[5]*x5 + gq[6]*x6 + gq[7]*x7;
                float du = uq[0]*x0 + uq[1]*x1 + uq[2]*x2 + uq[3]*x3 + uq[4]*x4 + uq[5]*x5 + uq[6]*x6 + uq[7]*x7;
                g_acc[t] = fmaf(gsc, dg, g_acc[t]);
                u_acc[t] = fmaf(usc, du, u_acc[t]);
            }
        }
        cp_store_small_m_swiglu(g_acc, u_acc, cnt, lane, off, row, M, act_out);
    }
}

extern "C" __global__ void moe_small_m_dual_gu_swiglu_w2_kernel(
    const long long* __restrict__ gate_ptrs,
    const long long* __restrict__ up_ptrs,
    const unsigned short* __restrict__ x_sorted,
    const int* __restrict__ d_offs,
    const int* __restrict__ d_cnts,
    unsigned short* __restrict__ act_out,
    int M, int K, int group_shift
) {
    int slot = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    int off = __ldg(d_offs + slot);
    int cnt = __ldg(d_cnts + slot);
    const unsigned char* g_base = (const unsigned char*)__ldg(gate_ptrs + slot);
    const unsigned char* u_base = (const unsigned char*)__ldg(up_ptrs + slot);
    const long long q2_bytes = (long long)M * (K >> 2);
    const int n_g64 = K >> 6, n_sc = n_g64 >> group_shift;
    const unsigned int* g_q2 = reinterpret_cast<const unsigned int*>(g_base + (long long)row * (K >> 2));
    const unsigned int* u_q2 = reinterpret_cast<const unsigned int*>(u_base + (long long)row * (K >> 2));
    const unsigned short* g_sc = (const unsigned short*)(g_base + q2_bytes) + (long long)row * n_sc;
    const unsigned short* u_sc = (const unsigned short*)(u_base + q2_bytes) + (long long)row * n_sc;

    int g_sub = lane >> 2, w_i = lane & 3;
    float g_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float u_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int g0 = 0; g0 < n_g64; g0 += 8) {
        int g = g0 + g_sub;
        if (g < n_g64) {
            float gsw = cp_f16_to_f32(__ldg(g_sc + (g >> group_shift)));
            float usw = cp_f16_to_f32(__ldg(u_sc + (g >> group_shift)));
            unsigned int gw = __ldg(g_q2 + g * 4 + w_i);
            unsigned int uw = __ldg(u_q2 + g * 4 + w_i);
            int base_k = (g << 6) + (w_i << 2);

            for (int t = 0; t < cnt; ++t) {
                const unsigned short* xr = x_sorted + (long long)(off + t) * K + base_k;
                float dg = 0.0f, du = 0.0f;
                #pragma unroll
                for (int sh = 0; sh < 8; sh += 2) {
                    uint2 xv = __ldg(reinterpret_cast<const uint2*>(xr + (sh << 3)));
                    float x0 = bf16_to_f32((unsigned short)(xv.x & 0xFFFFu)), x1 = bf16_to_f32((unsigned short)(xv.x >> 16));
                    float x2 = bf16_to_f32((unsigned short)(xv.y & 0xFFFFu)), x3 = bf16_to_f32((unsigned short)(xv.y >> 16));
                    dg = fmaf(2.0f * (float)(((gw >> 0)  >> sh) & 3u) - 3.0f, x0, dg);
                    dg = fmaf(2.0f * (float)(((gw >> 8)  >> sh) & 3u) - 3.0f, x1, dg);
                    dg = fmaf(2.0f * (float)(((gw >> 16) >> sh) & 3u) - 3.0f, x2, dg);
                    dg = fmaf(2.0f * (float)(((gw >> 24) >> sh) & 3u) - 3.0f, x3, dg);
                    du = fmaf(2.0f * (float)(((uw >> 0)  >> sh) & 3u) - 3.0f, x0, du);
                    du = fmaf(2.0f * (float)(((uw >> 8)  >> sh) & 3u) - 3.0f, x1, du);
                    du = fmaf(2.0f * (float)(((uw >> 16) >> sh) & 3u) - 3.0f, x2, du);
                    du = fmaf(2.0f * (float)(((uw >> 24) >> sh) & 3u) - 3.0f, x3, du);
                }
                g_acc[t] = fmaf(gsw, dg, g_acc[t]);
                u_acc[t] = fmaf(usw, du, u_acc[t]);
            }
        }
    }
    cp_store_small_m_swiglu(g_acc, u_acc, cnt, lane, off, row, M, act_out);
}
"""

_CP_MOD: Optional[CudaModule] = None


def _get_cp_module() -> CudaModule:
    global _CP_MOD
    if _CP_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _CP_MOD = compile_and_load(
            _CHUNKED_PREFILL_CUDA_SRC,
            name="qwen4_chunked_prefill_sm86_v2",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _CP_MOD


# ============================================================================
# Main Chunked Tensor-Core Prefill Engine
# ============================================================================

class Qwen4ChunkedPrefill:
    """Exact Chunked Tensor-Core GEMM Prefill wrapping `Qwen4Wave17W2ColdEngine`."""

    def __init__(
        self,
        wave17_engine: Qwen4Wave17W2ColdEngine,
        chunk_size: int = 512,
        moe_batch_experts: int = 16,
        ple_workers: int = 8,
    ) -> None:
        self.w17 = wave17_engine
        self.eng = wave17_engine.engine
        self.device = self.eng.device
        self.chunk_size = int(chunk_size)
        self.moe_batch_experts = int(moe_batch_experts)
        self._mod = _get_cp_module()
        self._iq2s_grid, _, self._iq3s_grid, self._iq3xxs_grid = _get_iq_luts(self.device)

        # Reusable 64 MiB BF16 weight scratch buffer!
        # Holds:
        #   - Any dense weight matrix (max: attn_qkv_gate [12288, 2048] = 48 MiB)
        #   - Up to `B_exp=16` MoE experts' fused Gate+Up ([16, 1024, 2048] = 64 MiB)
        #   - Up to `B_exp=16` MoE experts' Down ([16, 2048, 512] = 32 MiB)
        max_w_elems = max(12288 * 2048, self.moe_batch_experts * 1024 * 2048)
        self._w_scratch = torch.empty((max_w_elems,), device=self.device, dtype=torch.bfloat16)

        # Reusable MoE bucket activation scratch ([16, 256, 2048] BF16 = 16 MiB each!)
        self._x_pad_buf = torch.empty((self.moe_batch_experts * 256 * self.eng.n_embd,), device=self.device, dtype=torch.bfloat16)
        self._y_pad_buf = torch.empty((self.moe_batch_experts * 256 * self.eng.n_embd,), device=self.device, dtype=torch.bfloat16)

        # Dedicated async DMA stream + 24 MiB GPU staging buffer for Tier-3 Pinned RAM experts
        # (Bulk cudaMemcpyAsync at 12 GB/s overlapped with Tier-1/2 GPU compute instead of 0.3 GB/s zero-copy!)
        self._dma_stream = torch.cuda.Stream(device=self.device)
        self._max_cold_stage = 32
        self._cold_proj_max_bytes = 524288  # 512 KiB (covers IQ2_S/IQ3_S/IQ3_XXS/Q4_K 512x2048 experts!)
        for il in range(self.eng.n_layers):
            for ht in self.eng.loader.layers[il].routed_experts.values():
                if ht.expert_stride_bytes > self._cold_proj_max_bytes:
                    self._cold_proj_max_bytes = ((ht.expert_stride_bytes + 255) // 256) * 256
        self._cold_stage_buf = torch.empty(
            (self._max_cold_stage, 3, self._cold_proj_max_bytes),
            device=self.device,
            dtype=torch.uint8,
        )
        stage_base = int(self._cold_stage_buf.data_ptr())
        slot_stride = 3 * self._cold_proj_max_bytes
        self._cold_stage_ptrs_g = torch.tensor(
            [stage_base + i * slot_stride + 0 * self._cold_proj_max_bytes for i in range(self._max_cold_stage)],
            device=self.device, dtype=torch.int64,
        )
        self._cold_stage_ptrs_u = torch.tensor(
            [stage_base + i * slot_stride + 1 * self._cold_proj_max_bytes for i in range(self._max_cold_stage)],
            device=self.device, dtype=torch.int64,
        )
        self._cold_stage_ptrs_d = torch.tensor(
            [stage_base + i * slot_stride + 2 * self._cold_proj_max_bytes for i in range(self._max_cold_stage)],
            device=self.device, dtype=torch.int64,
        )

        # Cache per-layer CPU tier flags (0 D2H syncs on tier masks!)
        self._is_w2_cpu: List[List[bool]] = [
            [bool(x) for x in u8.cpu().tolist()] for u8 in self.w17._is_w2_u8
        ]
        self._is_nat_vram_cpu: List[List[bool]] = [
            [bool(x) for x in self.eng.loader.layers[il].routed_experts["ffn_gate_exps.weight"].is_vram_cpu.tolist()]
            for il in range(self.eng.n_layers)
        ]

        # Parallel SSD PLE prefetch pool
        self._ple_pool = ThreadPoolExecutor(max_workers=max(1, int(ple_workers)))

    def close(self) -> None:
        self._ple_pool.shutdown(wait=False)

    # -------------------------------------------------------------------------
    # Weight Dequantizers -> Reusable BF16 Scratch
    # -------------------------------------------------------------------------

    def _dequant_ggml_to_buf(
        self,
        ggml_type_id: int,
        w_data: Optional[torch.Tensor],
        ptr_table: Optional[torch.Tensor],
        out_bf16: torch.Tensor,
        M: int,
        K: int,
        B: int = 1,
        out_row_stride: Optional[int] = None,
        out_row_off: int = 0,
    ) -> None:
        if out_row_stride is None:
            out_row_stride = M
        w_arg = w_data if w_data is not None else ctypes.c_uint64(0)
        p_arg = ptr_table if ptr_table is not None else ctypes.c_uint64(0)
        grid = ((M + 7) // 8, B)
        block = (256,)

        if ggml_type_id == GGML_TYPE_Q4_K:
            self._mod.get_kernel("dequant_q4_k_to_bf16_kernel").launch(
                grid, block, (w_arg, p_arg, out_bf16, M, K, out_row_stride, out_row_off)
            )
        elif ggml_type_id == GGML_TYPE_Q5_K:
            self._mod.get_kernel("dequant_q5_k_to_bf16_kernel").launch(
                grid, block, (w_arg, p_arg, out_bf16, M, K, out_row_stride, out_row_off)
            )
        elif ggml_type_id == GGML_TYPE_Q6_K:
            self._mod.get_kernel("dequant_q6_k_to_bf16_kernel").launch(
                grid, block, (w_arg, p_arg, out_bf16, M, K, out_row_stride, out_row_off)
            )
        elif ggml_type_id == GGML_TYPE_Q8_0:
            self._mod.get_kernel("dequant_q8_0_to_bf16_kernel").launch(
                grid, block, (w_arg, p_arg, out_bf16, M, K, out_row_stride, out_row_off)
            )
        elif ggml_type_id == GGML_TYPE_IQ2_S:
            self._mod.get_kernel("dequant_iq2_s_to_bf16_kernel").launch(
                ((M + 31) // 32, B), block, (w_arg, p_arg, self._iq2s_grid, out_bf16, M, K, out_row_stride, out_row_off)
            )
        elif ggml_type_id == GGML_TYPE_IQ3_S:
            self._mod.get_kernel("dequant_iq3_s_to_bf16_kernel").launch(
                ((M + 31) // 32, B), block, (w_arg, p_arg, self._iq3s_grid, out_bf16, M, K, out_row_stride, out_row_off)
            )
        elif ggml_type_id == GGML_TYPE_IQ3_XXS:
            self._mod.get_kernel("dequant_iq3_xxs_to_bf16_kernel").launch(
                ((M + 31) // 32, B), block, (w_arg, p_arg, self._iq3xxs_grid, out_bf16, M, K, out_row_stride, out_row_off)
            )
        else:
            raise ValueError(f"Unsupported ggml_type_id={ggml_type_id} for chunked prefill dequant")

    def _dequant_w4(self, w_q4: torch.Tensor, w_sc: torch.Tensor, M: int, K: int) -> torch.Tensor:
        out = self._w_scratch[: M * K].view(M, K)
        n_groups = M * (K // 32)
        grid = ((n_groups + 15) // 16,)
        self._mod.get_kernel("dequant_w4_g32_to_bf16_kernel").launch(
            grid, (256,), (w_q4, w_sc, out, M, K)
        )
        return out

    def _dequant_gguf_tensor(self, t) -> torch.Tensor:
        K, M = int(t.shape[0]), int(t.shape[1])
        tid = t.ggml_type_id
        if tid == GGML_TYPE_BF16:
            return t.data.view(torch.bfloat16).view(M, K)
        if tid == GGML_TYPE_F16:
            return t.data.view(torch.float16).view(M, K).to(torch.bfloat16)
        if tid == GGML_TYPE_F32:
            return t.data.view(M, K).to(torch.bfloat16)
        out = self._w_scratch[: M * K].view(M, K)
        self._dequant_ggml_to_buf(tid, t.data, None, out, M, K, B=1)
        return out

    def _linear_gguf(self, x_bf16: torch.Tensor, t) -> torch.Tensor:
        W = self._dequant_gguf_tensor(t)
        return F.linear(x_bf16, W)

    def _linear_w4(self, x_bf16: torch.Tensor, w4_pair: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        w_q4, w_sc = w4_pair
        M = int(w_q4.shape[0])
        K = int(w_q4.shape[1]) * 2
        W = self._dequant_w4(w_q4, w_sc, M, K)
        return F.linear(x_bf16, W)

    # -------------------------------------------------------------------------
    # Parallel Token Embedding & SSD PLE Batch Prefetch
    # -------------------------------------------------------------------------

    def _embed_chunk_bf16(self, token_ids: Sequence[int]) -> torch.Tensor:
        """Vectorized CPU IQ4_NL dequant for all C tokens -> GPU [C, 2048] BF16."""
        eng = self.eng
        C = len(token_ids)
        tok_t = eng._tok_embd
        rb = eng._tok_row_bytes
        if tok_t.data.device.type == "cpu":
            raw_2d = tok_t.data.numpy().reshape(eng.vocab_size, rb)
            tids = np.asarray(token_ids, dtype=np.int64) % eng.vocab_size
            raw_t = torch.from_numpy(np.ascontiguousarray(raw_2d[tids]))
            if tok_t.ggml_type == "IQ4_NL":
                blks = raw_t.view(C * (eng.n_embd // 32), 18)
                d = blks[:, :2].contiguous().view(torch.float16).float()
                qs = blks[:, 2:]
                lut = eng._iq4_lut_cpu
                lo = lut[(qs & 0x0F).long()]
                hi = lut[(qs >> 4).long()]
                out = (torch.cat([lo, hi], dim=1) * d).reshape(C, eng.n_embd).to(torch.bfloat16)
            elif tok_t.ggml_type == "BF16":
                out = raw_t.view(torch.bfloat16).reshape(C, eng.n_embd)
            elif tok_t.ggml_type == "F16":
                out = raw_t.view(torch.float16).reshape(C, eng.n_embd).to(torch.bfloat16)
            else:
                out = raw_t.view(torch.float32).reshape(C, eng.n_embd).to(torch.bfloat16)
            return out.to(self.device, non_blocking=True)
        # GPU-resident fallback
        rows = [eng._embed_token_bf16(int(tid)) for tid in token_ids]
        return torch.stack(rows, dim=0)

    def _gather_ple_chunk_cpu(self, token_ids: Sequence[int], prev_tokens_init: List[int]) -> torch.Tensor:
        """Parallel 8-thread SSD mmap gather for all C tokens' PLE rows -> CPU [C, 2048] BF16."""
        eng = self.eng
        C = len(token_ids)
        engram = eng.loader.engram
        if not (eng.ple_layers and engram.available and eng.ple_head_vocab_sizes):
            return torch.zeros((C, eng.n_embd), dtype=torch.bfloat16)

        # 1. Compute all C * 16 row indices sequentially (pure integer math, < 1 ms for C=1024)
        hist = list(prev_tokens_init)
        all_rows: List[int] = []
        n_gram = eng.ple_ngram
        hpn = eng.ple_heads_per_ngram
        eos = eng.ple_eos_token_id
        mults = eng.ple_multipliers
        vsizes = eng.ple_head_vocab_sizes
        offs = eng.ple_head_offsets
        for tid in token_ids:
            rids = ple_ngram_hash_host(int(tid), hist, n_gram, hpn, eos, mults, vsizes, offs)
            all_rows.extend(rids)
            hist.append(int(tid))
            if len(hist) > n_gram:
                hist = hist[-n_gram:]

        n_total = len(all_rows)
        n_workers = min(8, max(1, C // 32))
        if n_workers <= 1 or C < 64:
            rows_f32 = engram.gather_ple_rows(all_rows)
            return rows_f32.reshape(C, eng.n_embd).to(torch.bfloat16)

        # 2. Split into chunks across 8 threads reading mmap in parallel (overlaps NVMe I/O queues!)
        step = (n_total + n_workers - 1) // n_workers
        sub_slices = [all_rows[i : i + step] for i in range(0, n_total, step)]
        futs = [self._ple_pool.submit(engram.gather_ple_rows, s) for s in sub_slices]
        parts = [f.result() for f in futs]
        rows_f32 = torch.cat(parts, dim=0)
        return rows_f32.reshape(C, eng.n_embd).to(torch.bfloat16)

    # -------------------------------------------------------------------------
    # Batched Layer Operators
    # -------------------------------------------------------------------------

    def _hc_pre_batch(
        self,
        res_hc: torch.Tensor,         # [C, 4, 2048] BF16
        xn_buf: torch.Tensor,         # [C, 4, 2048] BF16
        w_norm_bf16: torch.Tensor,    # [4, 2048] BF16
        il: int,
        down_key: str,
        up_key: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eng = self.eng
        C = int(res_hc.shape[0])
        self._mod.get_kernel("hc_rms_norm_batch_kernel").launch(
            (C, eng.hc), (256,), (res_hc, w_norm_bf16, xn_buf, eng.hc, eng.n_embd, float(eng.eps))
        )
        xn_flat = xn_buf.view(C, eng.hc_dim)

        w_down_w4 = eng.hc_w4.get((il, down_key))
        if w_down_w4 is not None:
            lo_inj = self._linear_w4(xn_flat, w_down_w4).float()
        else:
            lo_inj = self._linear_gguf(xn_flat, eng.loader.layers[il].backbone[down_key]).float()

        lo_inj.mul_(1.0 / float(eng.hc))
        lo_bf16 = F.silu(lo_inj[:, : eng.hc_lr]).to(torch.bfloat16)
        inject_f32 = lo_inj[:, eng.hc_lr :].contiguous()

        w_up_w4 = eng.hc_w4.get((il, up_key))
        if w_up_w4 is not None:
            gate = self._linear_w4(lo_bf16, w_up_w4)
        else:
            gate = self._linear_gguf(lo_bf16, eng.loader.layers[il].backbone[up_key])

        cur = torch.empty((C, eng.n_embd), device=self.device, dtype=torch.bfloat16)
        self._mod.get_kernel("hc_mix_pre_batch_kernel").launch(
            ((eng.n_embd + 255) // 256, C), (256,), (xn_buf, gate, cur, eng.hc, eng.n_embd)
        )
        return cur, inject_f32

    def _hc_combine_post_batch(
        self,
        res_hc: torch.Tensor,
        block_out: torch.Tensor,
        inject_f32: torch.Tensor,
    ) -> None:
        eng = self.eng
        C = int(res_hc.shape[0])
        self._mod.get_kernel("hc_combine_post_batch_kernel").launch(
            ((eng.hc_dim + 255) // 256, C),
            (256,),
            (res_hc, block_out, inject_f32, eng.hc, eng.n_embd),
        )

    def _run_ple_engram_batch(self, il: int, res_hc: torch.Tensor, ple_emb_bf16: torch.Tensor) -> None:
        """Exact batched Layer-1 PLE Engram matching `ple_engram_step` bit-for-bit."""
        eng = self.eng
        bb = eng.loader.layers[il].backbone
        C = int(res_hc.shape[0])

        ple_key = self._linear_gguf(ple_emb_bf16, bb["ple_key.weight"]).view(C, eng.hc, eng.n_embd)
        ple_val = self._linear_gguf(ple_emb_bf16, bb["ple_value.weight"])  # [C, n_embd]

        # Stage 1: RMSNorm key & query, per-stream dot product, signed-sqrt sigmoid gate
        k_f = ple_key.float()
        q_f = res_hc.float()
        nk = eng.ple_norm_key_bf16[il].float().unsqueeze(0)    # [1, 4, 2048]
        nq = eng.ple_norm_query_bf16[il].float().unsqueeze(0)
        nc = eng.ple_norm_conv_bf16[il].float().unsqueeze(0)

        k_norm = k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + eng.eps) * nk
        q_norm = q_f * torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + eng.eps) * nq
        s = (k_norm * q_norm).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(float(eng.n_embd)))  # [C, 4, 1]
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(s.abs().clamp(min=1e-6)))
        gated = ple_val.float().unsqueeze(1) * gate  # [C, 4, 2048]
        normed = gated * torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + eng.eps) * nc

        # Stage 2: Dilated causal depthwise conv1d (kern=4, dil=3, hist=9)
        conv_state = eng.ple_conv_states[il]  # [9, 8192] FP32
        conv_w = eng.ple_conv_w_f32[il]       # [4, 8192] FP32
        kern = eng.ple_conv_kernel
        dil = eng.ple_ngram
        hist = (kern - 1) * dil

        normed_flat = normed.reshape(C, eng.hc_dim)
        padded = torch.cat([conv_state, normed_flat], dim=0)  # [hist + C, 8192]
        conv_out = padded[0:C] * conv_w[0]
        for k in range(1, kern):
            off = k * dil
            conv_out.addcmul_(padded[off : off + C], conv_w[k])

        if hist > 0:
            conv_state.copy_(padded[-hist:])

        res_hc.copy_((q_f + gated + F.silu(conv_out).view(C, eng.hc, eng.n_embd)).to(torch.bfloat16))

    def _run_deltanet_batch(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        """Chunked Gated DeltaNet with BF16 Tensor-Core GEMMs + Register-Resident Recurrence Kernel."""
        eng = self.eng
        bb = eng.loader.layers[il].backbone
        st = eng.gdn_states[il]
        C = int(cur.shape[0])

        # 1. Batched Tensor-Core QKVZ + BA projections
        qkvz = self._linear_gguf(cur, bb["attn_qkv_gate.weight"])  # [C, 12288] BF16
        qkv_mixed = qkvz[:, : eng.ssm_conv_dim]
        z_gate = qkvz[:, eng.ssm_conv_dim :].view(C, eng.ssm_num_v_heads, eng.ssm_head_dim).contiguous()

        ba = self._linear_gguf(cur, bb["ssm_beta_alpha.weight"]).float()  # [C, 64] FP32
        beta_raw = ba[:, : eng.ssm_num_v_heads].contiguous()
        alpha_raw = ba[:, eng.ssm_num_v_heads :].contiguous()

        # 2. Fused Causal Depthwise Conv1d (K=4) + SiLU + L2 Norm (ZERO [C, 8192] FP32 temp alloc!)
        conv_w = eng.ssm_conv_w_f32[il]  # [4, 8192] FP32
        q = torch.empty((C, eng.ssm_num_k_heads, eng.ssm_head_dim), device=self.device, dtype=torch.float32)
        k = torch.empty((C, eng.ssm_num_k_heads, eng.ssm_head_dim), device=self.device, dtype=torch.float32)
        v = torch.empty((C, eng.ssm_num_v_heads, eng.ssm_head_dim), device=self.device, dtype=torch.float32)
        self._mod.get_kernel("gdn_conv_silu_l2norm_batch_kernel").launch(
            (2 * eng.ssm_num_k_heads + eng.ssm_num_v_heads, C),
            (128,),
            (qkv_mixed.contiguous(), st.conv_state, conv_w, q, k, v, eng.ssm_num_k_heads, eng.ssm_num_v_heads, float(eng.eps)),
        )
        if C >= 3:
            st.conv_state.copy_(qkv_mixed[-3:].float())
        else:
            st.conv_state[: 3 - C].copy_(st.conv_state[C:].clone())
            st.conv_state[3 - C :].copy_(qkv_mixed.float())
        del qkv_mixed, qkvz

        # 3. Register-resident chunked recurrence (ZERO global S traffic in time loop!)
        out_raw = torch.empty((C, eng.ssm_num_v_heads, eng.ssm_head_dim), device=self.device, dtype=torch.float32)
        state_is_bf16 = 1 if st.state_s.dtype == torch.bfloat16 else 0
        self._mod.get_kernel("gdn_chunked_recurrence_kernel").launch(
            (eng.ssm_num_v_heads, 4),
            (128,),
            (
                q, k, v, beta_raw, alpha_raw,
                bb["ssm_dt.bias"].data, bb["ssm_a"].data,
                st.state_s, out_raw,
                C, eng.ssm_num_k_heads, state_is_bf16,
            ),
        )

        # 4. RMSNorm + sigmoid(z_gate) -> BF16 [C, 4096]
        gdn_out = torch.empty((C, eng.ssm_num_v_heads, eng.ssm_head_dim), device=self.device, dtype=torch.bfloat16)
        self._mod.get_kernel("gdn_norm_gate_batch_kernel").launch(
            (eng.ssm_num_v_heads, C),
            (128,),
            (out_raw, z_gate, bb["ssm_norm.weight"].data, gdn_out, float(eng.eps)),
        )

        # 5. Output projection
        return self._linear_gguf(gdn_out.view(C, -1), bb["ssm_out.weight"])

    def _apply_partial_rope_batch(self, x: torch.Tensor, pos0: int) -> torch.Tensor:
        """Apply partial RoPE (`rope_dim=64`) to `x [C, H, D]` in FP32."""
        eng = self.eng
        C = int(x.shape[0])
        half_r = eng.rope_dim // 2
        c = eng.rope_cos[pos0 : pos0 + C].unsqueeze(1)  # [C, 1, 32]
        s = eng.rope_sin[pos0 : pos0 + C].unsqueeze(1)
        x1 = x[..., :half_r]
        x2 = x[..., half_r : eng.rope_dim]
        rot1 = x1 * c - x2 * s
        rot2 = x1 * s + x2 * c
        if x.shape[-1] == eng.rope_dim:
            return torch.cat([rot1, rot2], dim=-1)
        return torch.cat([rot1, rot2, x[..., eng.rope_dim :]], dim=-1)

    def _run_qsa_batch(self, il: int, cur: torch.Tensor, pos0: int) -> torch.Tensor:
        """Chunked QSA with Tensor-Core FlashAttention-2 + Batched INT4 KV Write + Indexer Pool Update."""
        eng = self.eng
        bb = eng.loader.layers[il].backbone
        st = eng.qsa_states[il]
        C = int(cur.shape[0])

        # 1. Batched Indexer K projection + exact kpool=4 / super=16 pool update
        k_idx_bf16 = self._linear_gguf(cur, bb["indexer.k_proj.weight"]).contiguous()  # [C, 128] BF16
        self._mod.get_kernel("qsa_indexer_update_pool_batch_kernel").launch(
            (1,),
            (128,),
            (
                k_idx_bf16,
                st.idx_k_ring,
                bb["indexer.k_norm.weight"].data,
                eng.rope_cos,
                eng.rope_sin,
                st.k_pool_int8,
                st.k_pool_scale,
                st.k_super_int8,
                st.k_super_scale,
                int(pos0), int(C), int(eng.rope_dim), float(eng.eps),
            ),
        )

        # 2. Q (interleaved [q|gate]), K, V Tensor-Core projections
        qfull = self._linear_gguf(cur, bb["attn_q.weight"]).view(C, eng.n_head_q, 2, eng.head_dim)
        q_in = qfull[:, :, 0, :]
        gate = qfull[:, :, 1, :]
        k_in = self._linear_gguf(cur, bb["attn_k.weight"]).view(C, eng.n_head_kv, eng.head_dim)
        v_in = self._linear_gguf(cur, bb["attn_v.weight"]).view(C, eng.n_head_kv, eng.head_dim).contiguous()

        # 3. Q/K RMSNorm + Partial RoPE
        q_f = q_in.float()
        q_f = q_f * torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + eng.eps) * bb["attn_q_norm.weight"].data
        q_rot = self._apply_partial_rope_batch(q_f, pos0).to(torch.bfloat16)

        k_f = k_in.float()
        k_f = k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + eng.eps) * bb["attn_k_norm.weight"].data
        k_rot = self._apply_partial_rope_batch(k_f, pos0).to(torch.bfloat16).contiguous()

        # 4. Batched Group-32 INT4 KV Cache Write at [pos0 .. pos0+C-1]
        assert st.k_int4 is not None and st.v_int4 is not None
        self._mod.get_kernel("qsa_write_kv_int4_batch_kernel").launch(
            (C, eng.n_head_kv),
            (256,),
            (k_rot, v_in, st.k_int4, st.v_int4, st.k_scale_f16, st.v_scale_f16, int(pos0), int(eng.n_head_kv)),
        )

        # 5. Zero-Mask Memory-Efficient Tensor-Core Attention (constant <= 32 MiB VRAM even at 128K!)
        q_sdpa = q_rot.transpose(0, 1).unsqueeze(0).contiguous()  # [1, 16, C, 256] BF16
        gqa_rep = eng.n_head_q // eng.n_head_kv  # 8
        k_cur_16 = k_rot.transpose(0, 1).unsqueeze(0).unsqueeze(2).expand(1, eng.n_head_kv, gqa_rep, C, eng.head_dim).reshape(1, eng.n_head_q, C, eng.head_dim)
        v_cur_16 = v_in.transpose(0, 1).unsqueeze(0).unsqueeze(2).expand(1, eng.n_head_kv, gqa_rep, C, eng.head_dim).reshape(1, eng.n_head_q, C, eng.head_dim)

        eff_attn = torch.ops.aten._scaled_dot_product_efficient_attention
        if pos0 == 0:
            attn_out = eff_attn(q_sdpa, k_cur_16, v_cur_16, None, False, 0.0, True)[0]
        else:
            # Causal self-attention on current chunk [pos0 .. pos0+C-1]
            out_acc, lse_acc = eff_attn(q_sdpa, k_cur_16, v_cur_16, None, True, 0.0, True)[:2]
            out_acc = out_acc.float()
            lse_acc = lse_acc[:, :, :C]  # [1, 16, C] FP32

            # Tiled non-causal cross-attention over past INT4 KV [0 .. pos0-1] in 4096-token tiles!
            # (Zero [C, L] mask allocation, 100% CUTLASS Tensor-Core Efficient Attention!)
            kv_tile = 4096
            for t0 in range(0, pos0, kv_tile):
                t1 = min(t0 + kv_tile, pos0)
                L_tile = t1 - t0
                k_tile = torch.empty((L_tile, eng.n_head_kv, eng.head_dim), device=self.device, dtype=torch.bfloat16)
                v_tile = torch.empty((L_tile, eng.n_head_kv, eng.head_dim), device=self.device, dtype=torch.bfloat16)
                self._mod.get_kernel("qsa_dequant_kv_int4_kernel").launch(
                    (L_tile, eng.n_head_kv),
                    (128,),
                    (
                        st.k_int4[t0:], st.v_int4[t0:],
                        st.k_scale_f16[t0:], st.v_scale_f16[t0:],
                        k_tile, v_tile, int(eng.n_head_kv),
                    ),
                )
                k_t16 = k_tile.transpose(0, 1).unsqueeze(0).unsqueeze(2).expand(1, eng.n_head_kv, gqa_rep, L_tile, eng.head_dim).reshape(1, eng.n_head_q, L_tile, eng.head_dim)
                v_t16 = v_tile.transpose(0, 1).unsqueeze(0).unsqueeze(2).expand(1, eng.n_head_kv, gqa_rep, L_tile, eng.head_dim).reshape(1, eng.n_head_q, L_tile, eng.head_dim)
                out_t, lse_t = eff_attn(q_sdpa, k_t16, v_t16, None, True, 0.0, False)[:2]
                lse_t = lse_t[:, :, :C]

                # Exact online log-sum-exp merge
                m = torch.maximum(lse_acc, lse_t)
                w_acc = torch.exp(lse_acc - m)
                w_t = torch.exp(lse_t - m)
                denom = w_acc + w_t
                out_acc = (out_acc * w_acc.unsqueeze(-1) + out_t.float() * w_t.unsqueeze(-1)) / denom.unsqueeze(-1)
                lse_acc = m + torch.log(denom)

            attn_out = out_acc.to(torch.bfloat16)

        # 6. Apply sigmoid(gate) + Output Projection
        attn_out = attn_out.squeeze(0).transpose(0, 1)  # [C, 16, 256] BF16
        attn_gated = (attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).reshape(C, -1)
        return self._linear_gguf(attn_gated, bb["attn_output.weight"])

    def _run_moe_ffn_batch(
        self,
        il: int,
        cur: torch.Tensor,
        adaptive_top_mass: float = 0.0,
        adaptive_min_k: int = 4,
        moe_prof: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        """Expert-Grouped Bucketed Tensor-Core MoE + Shared Expert for C tokens."""
        eng = self.eng
        lw = eng.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts
        C = int(cur.shape[0])
        K_top = eng.top_k

        def _mt() -> float:
            if moe_prof is not None:
                torch.cuda.synchronize(self.device)
                return time.perf_counter()
            return 0.0

        t_m0 = _mt()
        # 1. Batched Router (FP32 softmax + Top-K + optional Wave 17 cold_prune_tau & adaptive_k!)
        w_router = eng.router_w_bf16.get(il)
        if w_router is not None:
            router_logits = F.linear(cur, w_router).float()
        else:
            router_logits = F.linear(cur.float(), bb["ffn_gate_inp.weight"].data)

        probs = torch.softmax(router_logits, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=K_top, dim=-1, largest=True, sorted=True)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # Optional confidence-gated adaptive K (e.g. min_k=4, top_mass=0.80)
        if adaptive_top_mass > 0.0 and adaptive_top_mass < 1.0:
            cum = torch.cumsum(topk_w, dim=-1)
            # Keep slot k if k < min_k OR cumulative mass BEFORE slot k is < top_mass
            prev_cum = torch.cat([torch.zeros((C, 1), device=self.device, dtype=topk_w.dtype), cum[:, :-1]], dim=-1)
            k_arange = torch.arange(K_top, device=self.device).unsqueeze(0)
            keep_adapt = (k_arange < int(adaptive_min_k)) | (prev_cum < float(adaptive_top_mass))
            topk_w = topk_w * keep_adapt.to(topk_w.dtype)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # Honor Wave 17's exact cold_prune_tau (prune low-weight Tier-3 Pinned RAM experts!)
        if eng.cold_prune_tau > 0.0:
            is_vram_sel = eng._is_vram_u8[il][topk_ids] > 0  # [C, K_top] bool
            keep_mask = is_vram_sel | (topk_w >= eng.cold_prune_tau)
            if eng.keep_exact_top > 0:
                keep_mask[:, : eng.keep_exact_top] = True
            topk_w = topk_w * keep_mask.to(topk_w.dtype)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # 2. Group all active (token, expert) pairs by expert_id on GPU via argsort!
        flat_eids = topk_ids.reshape(-1)
        flat_w = topk_w.reshape(-1)
        tok_idx = torch.arange(C, device=self.device, dtype=torch.int64).unsqueeze(1).expand(C, K_top).reshape(-1)

        if eng.cold_prune_tau > 0.0 or (adaptive_top_mass > 0.0 and adaptive_top_mass < 1.0):
            valid = flat_w > 0.0
            flat_eids = flat_eids[valid]
            flat_w = flat_w[valid]
            tok_idx = tok_idx[valid]

        order = torch.argsort(flat_eids)
        sorted_eids = flat_eids[order]
        sorted_tok = tok_idx[order]
        sorted_w = flat_w[order]

        x_sorted = cur.index_select(0, sorted_tok)  # [N_valid, 2048] BF16
        out_sorted = torch.empty_like(x_sorted)

        counts_list = torch.bincount(sorted_eids, minlength=eng.n_experts).cpu().tolist()
        if moe_prof is not None:
            moe_prof["sort_ms"] += (_mt() - t_m0) * 1000.0

        # Build (eid, start, count) lists partitioned into 3 tiers with tight buckets!
        is_w2_layer = self._is_w2_cpu[il]
        is_nat_vram = self._is_nat_vram_cpu[il]

        ht_g = exps["ffn_gate_exps.weight"]
        ht_u = exps["ffn_up_exps.weight"]
        ht_d = exps["ffn_down_exps.weight"]
        w2_ptrs = self.w17._w2_ptr_tables[il]
        n_ff = eng.n_ff_exp   # 512
        n_emb = eng.n_embd    # 2048
        n_u4 = n_emb // 8     # 256 uint4 per 2048-BF16 row
        w2_gshift = 1 if self.w17.w2_group_size == 128 else 0

        _TIGHT_BUCKETS = (8, 24, 48, 96, 192, 0)
        buckets_nat: Dict[int, List[Tuple[int, int, int]]] = {b: [] for b in _TIGHT_BUCKETS}
        buckets_w2: Dict[int, List[Tuple[int, int, int]]] = {b: [] for b in _TIGHT_BUCKETS}
        cold_items: List[Tuple[int, int, int]] = []

        off = 0
        for eid, cnt in enumerate(counts_list):
            if cnt == 0:
                continue
            if is_w2_layer[eid]:
                target = buckets_w2
            elif is_nat_vram[eid]:
                target = buckets_nat
            else:
                cold_items.append((eid, off, cnt))
                off += cnt
                continue
            placed = False
            for b_cap in (8, 24, 48, 96, 192):
                if cnt <= b_cap:
                    target[b_cap].append((eid, off, cnt))
                    placed = True
                    break
            if not placed:
                target[0].append((eid, off, cnt))
            off += cnt

        # 3A. Start async bulk DMA staging for Tier-3 Pinned RAM experts IMMEDIATELY on _dma_stream
        n_cold_prestage = min(len(cold_items), self._max_cold_stage)
        if n_cold_prestage > 0 and ht_g.pinned_buf is not None:
            g_stride = ht_g.expert_stride_bytes
            u_stride = ht_u.expert_stride_bytes
            d_stride = ht_d.expert_stride_bytes
            self._dma_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self._dma_stream):
                for s_i in range(n_cold_prestage):
                    eid = cold_items[s_i][0]
                    self._cold_stage_buf[s_i, 0, :g_stride].copy_(ht_g.pinned_buf[int(ht_g.slot_idx_cpu[eid])], non_blocking=True)
                    self._cold_stage_buf[s_i, 1, :u_stride].copy_(ht_u.pinned_buf[int(ht_u.slot_idx_cpu[eid])], non_blocking=True)
                    self._cold_stage_buf[s_i, 2, :d_stride].copy_(ht_d.pinned_buf[int(ht_d.slot_idx_cpu[eid])], non_blocking=True)

        B_max = self.moe_batch_experts
        pack_k = self._mod.get_kernel("moe_pack_x_batch_kernel")
        unpack_k = self._mod.get_kernel("moe_unpack_y_batch_kernel")

        def _dequant_dual_gu(is_w2: bool, g_ptrs: torch.Tensor, u_ptrs: torch.Tensor, W_gu: torch.Tensor, B: int) -> None:
            if is_w2:
                self._mod.get_kernel("dequant_dual_w2_to_bf16_kernel").launch(
                    ((n_ff + 7) // 8, B), (256,), (g_ptrs, u_ptrs, W_gu, n_ff, n_emb, w2_gshift)
                )
            elif ht_g.ggml_type_id == GGML_TYPE_IQ2_S and ht_u.ggml_type_id == GGML_TYPE_IQ2_S:
                self._mod.get_kernel("dequant_dual_iq2_s_to_bf16_kernel").launch(
                    ((n_ff + 31) // 32, B), (256,), (g_ptrs, u_ptrs, self._iq2s_grid, W_gu, n_ff, n_emb)
                )
            elif ht_g.ggml_type_id == GGML_TYPE_IQ3_S and ht_u.ggml_type_id == GGML_TYPE_IQ3_S:
                self._mod.get_kernel("dequant_dual_iq3_s_to_bf16_kernel").launch(
                    ((n_ff + 31) // 32, B), (256,), (g_ptrs, u_ptrs, self._iq3s_grid, W_gu, n_ff, n_emb)
                )
            else:
                self._dequant_ggml_to_buf(ht_g.ggml_type_id, None, g_ptrs, W_gu, n_ff, n_emb, B=B, out_row_stride=2 * n_ff, out_row_off=0)
                self._dequant_ggml_to_buf(ht_u.ggml_type_id, None, u_ptrs, W_gu, n_ff, n_emb, B=B, out_row_stride=2 * n_ff, out_row_off=n_ff)

        def _launch_small_m(ggml_type_id: int, is_w2: bool, ptrs: torch.Tensor, x_in: torch.Tensor, d_offs: torch.Tensor, d_cnts: torch.Tensor, out_buf: torch.Tensor, M: int, K: int, B: int) -> None:
            grid = ((M + 7) // 8, B)
            if is_w2:
                self._mod.get_kernel("moe_small_m_w2_kernel").launch(
                    grid, (256,), (ptrs, x_in, d_offs, d_cnts, out_buf, M, K, w2_gshift)
                )
            elif ggml_type_id == GGML_TYPE_IQ2_S:
                self._mod.get_kernel("moe_small_m_iq2_s_kernel").launch(
                    grid, (256,), (ptrs, self._iq2s_grid, x_in, d_offs, d_cnts, out_buf, M, K)
                )
            elif ggml_type_id == GGML_TYPE_IQ3_S:
                self._mod.get_kernel("moe_small_m_iq3_s_kernel").launch(
                    grid, (256,), (ptrs, self._iq3s_grid, x_in, d_offs, d_cnts, out_buf, M, K)
                )
            elif ggml_type_id == GGML_TYPE_IQ3_XXS:
                self._mod.get_kernel("moe_small_m_iq3_xxs_kernel").launch(
                    ((M + 31) // 32, B), (256,), (ptrs, self._iq3xxs_grid, x_in, d_offs, d_cnts, out_buf, M, K)
                )
            elif ggml_type_id == GGML_TYPE_Q4_K:
                self._mod.get_kernel("moe_small_m_q4_k_kernel").launch(
                    grid, (256,), (ptrs, x_in, d_offs, d_cnts, out_buf, M, K)
                )
            else:
                raise ValueError(f"Unsupported small_m ggml_type_id={ggml_type_id}")

        def _launch_small_m_gu_swiglu(is_w2: bool, g_ptrs: torch.Tensor, u_ptrs: torch.Tensor, d_offs: torch.Tensor, d_cnts: torch.Tensor, act_out: torch.Tensor, B: int) -> None:
            grid = ((n_ff + 7) // 8, B)
            if is_w2:
                self._mod.get_kernel("moe_small_m_dual_gu_swiglu_w2_kernel").launch(
                    grid, (256,), (g_ptrs, u_ptrs, x_sorted, d_offs, d_cnts, act_out, n_ff, n_emb, w2_gshift)
                )
            elif ht_g.ggml_type_id == GGML_TYPE_IQ2_S and ht_u.ggml_type_id == GGML_TYPE_IQ2_S:
                self._mod.get_kernel("moe_small_m_dual_gu_swiglu_iq2_s_kernel").launch(
                    ((n_ff + 31) // 32, B), (256,), (g_ptrs, u_ptrs, self._iq2s_grid, x_sorted, d_offs, d_cnts, act_out, n_ff, n_emb)
                )
            else:
                # Fallback for IQ3_S / Q4_K gate+up: reuse second half of _w_scratch
                n_tok_sm = int(x_sorted.shape[0])
                g_buf = self._w_scratch[: n_tok_sm * n_ff].view(n_tok_sm, n_ff)
                u_buf = self._w_scratch[n_tok_sm * n_ff : 2 * n_tok_sm * n_ff].view(n_tok_sm, n_ff)
                _launch_small_m(ht_g.ggml_type_id, False, g_ptrs, x_sorted, d_offs, d_cnts, g_buf, n_ff, n_emb, B)
                _launch_small_m(ht_u.ggml_type_id, False, u_ptrs, x_sorted, d_offs, d_cnts, u_buf, n_ff, n_emb, B)
                act_out.copy_(F.silu(g_buf) * u_buf)

        def _run_vram_tier(bmap: Dict[int, List[Tuple[int, int, int]]], is_w2: bool) -> None:
            ordered_eids: List[int] = []
            ordered_offs: List[int] = []
            ordered_cnts: List[int] = []
            bucket_ranges: List[Tuple[int, int, int]] = []
            for m_pad in _TIGHT_BUCKETS:
                items = bmap[m_pad]
                if not items:
                    continue
                s0 = len(ordered_eids)
                for eid, st_off, cnt in items:
                    ordered_eids.append(eid)
                    ordered_offs.append(st_off)
                    ordered_cnts.append(cnt)
                bucket_ranges.append((m_pad, s0, len(ordered_eids)))

            if not ordered_eids:
                return

            eids_gpu = torch.tensor(ordered_eids, device=self.device, dtype=torch.int64)
            offs_gpu = torch.tensor(ordered_offs, device=self.device, dtype=torch.int32)
            cnts_gpu = torch.tensor(ordered_cnts, device=self.device, dtype=torch.int32)
            if is_w2:
                ptrs_g = w2_ptrs["ffn_gate_exps.weight"].index_select(0, eids_gpu)
                ptrs_u = w2_ptrs["ffn_up_exps.weight"].index_select(0, eids_gpu)
                ptrs_d = w2_ptrs["ffn_down_exps.weight"].index_select(0, eids_gpu)
            else:
                ptrs_g = ht_g.ptr_table.index_select(0, eids_gpu)
                ptrs_u = ht_u.ptr_table.index_select(0, eids_gpu)
                ptrs_d = ht_d.ptr_table.index_select(0, eids_gpu)

            deq_key = "w2_deq_ms" if is_w2 else "nat_deq_ms"
            bmm_key = "w2_bmm_ms" if is_w2 else "nat_bmm_ms"

            for m_pad, s0, s1 in bucket_ranges:
                if m_pad == 8:
                    # Fused Dual Gate+Up+SwiGLU Small-M GEMM (ZERO extra VRAM: reuses _w_scratch!)
                    ts = _mt()
                    B_sm = s1 - s0
                    n_tok_sm = int(x_sorted.shape[0])
                    act_sm = self._w_scratch[: n_tok_sm * n_ff].view(n_tok_sm, n_ff)
                    _launch_small_m_gu_swiglu(is_w2, ptrs_g[s0:], ptrs_u[s0:], offs_gpu[s0:], cnts_gpu[s0:], act_sm, B_sm)
                    _launch_small_m(ht_d.ggml_type_id, is_w2, ptrs_d[s0:], act_sm, offs_gpu[s0:], cnts_gpu[s0:], out_sorted, n_emb, n_ff, B_sm)
                    if moe_prof is not None:
                        moe_prof["small_m_ms"] += (_mt() - ts) * 1000.0
                elif m_pad > 0:
                    for b0 in range(s0, s1, B_max):
                        b1 = min(b0 + B_max, s1)
                        B = b1 - b0
                        x_pad = self._x_pad_buf[: B * m_pad * n_emb].view(B, m_pad, n_emb)
                        y_pad = self._y_pad_buf[: B * m_pad * n_emb].view(B, m_pad, n_emb)

                        td = _mt()
                        pack_k.launch((B, m_pad), (256,), (x_sorted, offs_gpu[b0:], cnts_gpu[b0:], x_pad, m_pad, n_u4))
                        W_gu = self._w_scratch[: B * (2 * n_ff) * n_emb].view(B, 2 * n_ff, n_emb)
                        _dequant_dual_gu(is_w2, ptrs_g[b0:], ptrs_u[b0:], W_gu, B)
                        if moe_prof is not None: moe_prof[deq_key] += (_mt() - td) * 1000.0

                        tb = _mt()
                        gu = torch.bmm(x_pad, W_gu.transpose(1, 2))
                        act = F.silu(gu[:, :, :n_ff]) * gu[:, :, n_ff:]
                        if moe_prof is not None: moe_prof[bmm_key] += (_mt() - tb) * 1000.0

                        td = _mt()
                        W_d = self._w_scratch[: B * n_emb * n_ff].view(B, n_emb, n_ff)
                        if is_w2:
                            self._mod.get_kernel("dequant_w2_to_bf16_kernel").launch(
                                ((n_emb + 7) // 8, B), (256,), (ptrs_d[b0:], W_d, n_emb, n_ff, w2_gshift, n_emb, 0)
                            )
                        else:
                            self._dequant_ggml_to_buf(ht_d.ggml_type_id, None, ptrs_d[b0:], W_d, n_emb, n_ff, B=B, out_row_stride=n_emb, out_row_off=0)
                        if moe_prof is not None: moe_prof[deq_key] += (_mt() - td) * 1000.0

                        tb = _mt()
                        torch.bmm(act, W_d.transpose(1, 2), out=y_pad)
                        unpack_k.launch((B, m_pad), (256,), (y_pad, offs_gpu[b0:], cnts_gpu[b0:], out_sorted, m_pad, n_u4))
                        if moe_prof is not None: moe_prof[bmm_key] += (_mt() - tb) * 1000.0
                else:
                    for idx in range(s0, s1):
                        st_off = ordered_offs[idx]
                        cnt = ordered_cnts[idx]
                        x_e = x_sorted[st_off : st_off + cnt]
                        td = _mt()
                        W_gu = self._w_scratch[: (2 * n_ff) * n_emb].view(2 * n_ff, n_emb)
                        _dequant_dual_gu(is_w2, ptrs_g[idx:], ptrs_u[idx:], W_gu, 1)
                        if moe_prof is not None: moe_prof[deq_key] += (_mt() - td) * 1000.0

                        tb = _mt()
                        gu = F.linear(x_e, W_gu)
                        act = F.silu(gu[:, :n_ff]) * gu[:, n_ff:]
                        if moe_prof is not None: moe_prof[bmm_key] += (_mt() - tb) * 1000.0

                        td = _mt()
                        W_d = self._w_scratch[: n_emb * n_ff].view(n_emb, n_ff)
                        if is_w2:
                            self._mod.get_kernel("dequant_w2_to_bf16_kernel").launch(
                                ((n_emb + 7) // 8, 1), (256,), (ptrs_d[idx:], W_d, n_emb, n_ff, w2_gshift, n_emb, 0)
                            )
                        else:
                            self._dequant_ggml_to_buf(ht_d.ggml_type_id, None, ptrs_d[idx:], W_d, n_emb, n_ff, B=1, out_row_stride=n_emb, out_row_off=0)
                        if moe_prof is not None: moe_prof[deq_key] += (_mt() - td) * 1000.0

                        tb = _mt()
                        out_sorted[st_off : st_off + cnt].copy_(F.linear(act, W_d))
                        if moe_prof is not None: moe_prof[bmm_key] += (_mt() - tb) * 1000.0

        _run_vram_tier(buckets_nat, is_w2=False)
        _run_vram_tier(buckets_w2, is_w2=True)

        # 3C. Run Tier-3 Pinned RAM experts from bulk-staged GPU buffer (100% GDDR6 speed!)
        if cold_items and ht_g.pinned_buf is not None:
            tc = _mt()
            g_stride = ht_g.expert_stride_bytes
            u_stride = ht_u.expert_stride_bytes
            d_stride = ht_d.expert_stride_bytes
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_stream(self._dma_stream)

            for c0 in range(0, len(cold_items), self._max_cold_stage):
                sub_cold = cold_items[c0 : c0 + self._max_cold_stage]
                n_sub = len(sub_cold)
                if c0 > 0:
                    for s_i, (eid, _, _) in enumerate(sub_cold):
                        self._cold_stage_buf[s_i, 0, :g_stride].copy_(ht_g.pinned_buf[int(ht_g.slot_idx_cpu[eid])], non_blocking=True)
                        self._cold_stage_buf[s_i, 1, :u_stride].copy_(ht_u.pinned_buf[int(ht_u.slot_idx_cpu[eid])], non_blocking=True)
                        self._cold_stage_buf[s_i, 2, :d_stride].copy_(ht_d.pinned_buf[int(ht_d.slot_idx_cpu[eid])], non_blocking=True)

                for b0 in range(0, n_sub, B_max):
                    b1 = min(b0 + B_max, n_sub)
                    B = b1 - b0
                    batch_items = sub_cold[b0:b1]
                    max_cnt = max(x[2] for x in batch_items)
                    if max_cnt <= 8:
                        offs_t = torch.tensor([x[1] for x in batch_items], device=self.device, dtype=torch.int32)
                        cnts_t = torch.tensor([x[2] for x in batch_items], device=self.device, dtype=torch.int32)
                        n_tok_sm = int(x_sorted.shape[0])
                        act_sm = self._w_scratch[: n_tok_sm * n_ff].view(n_tok_sm, n_ff)
                        _launch_small_m_gu_swiglu(False, self._cold_stage_ptrs_g[b0:], self._cold_stage_ptrs_u[b0:], offs_t, cnts_t, act_sm, B)
                        _launch_small_m(ht_d.ggml_type_id, False, self._cold_stage_ptrs_d[b0:], act_sm, offs_t, cnts_t, out_sorted, n_emb, n_ff, B)
                        continue
                    m_pad = 16 if max_cnt <= 16 else (32 if max_cnt <= 32 else (64 if max_cnt <= 64 else (128 if max_cnt <= 128 else max_cnt)))
                    if m_pad <= 256:
                        offs_t = torch.tensor([x[1] for x in batch_items], device=self.device, dtype=torch.int32)
                        cnts_t = torch.tensor([x[2] for x in batch_items], device=self.device, dtype=torch.int32)
                        x_pad = self._x_pad_buf[: B * m_pad * n_emb].view(B, m_pad, n_emb)
                        y_pad = self._y_pad_buf[: B * m_pad * n_emb].view(B, m_pad, n_emb)
                        pack_k.launch((B, m_pad), (256,), (x_sorted, offs_t, cnts_t, x_pad, m_pad, n_u4))
                        W_gu = self._w_scratch[: B * (2 * n_ff) * n_emb].view(B, 2 * n_ff, n_emb)
                        _dequant_dual_gu(False, self._cold_stage_ptrs_g[b0:], self._cold_stage_ptrs_u[b0:], W_gu, B)
                        gu = torch.bmm(x_pad, W_gu.transpose(1, 2))
                        act = F.silu(gu[:, :, :n_ff]) * gu[:, :, n_ff:]
                        W_d = self._w_scratch[: B * n_emb * n_ff].view(B, n_emb, n_ff)
                        self._dequant_ggml_to_buf(ht_d.ggml_type_id, None, self._cold_stage_ptrs_d[b0:], W_d, n_emb, n_ff, B=B, out_row_stride=n_emb, out_row_off=0)
                        torch.bmm(act, W_d.transpose(1, 2), out=y_pad)
                        unpack_k.launch((B, m_pad), (256,), (y_pad, offs_t, cnts_t, out_sorted, m_pad, n_u4))
                    else:
                        for loc_i, (_, st_off, cnt) in enumerate(batch_items):
                            s_idx = b0 + loc_i
                            x_e = x_sorted[st_off : st_off + cnt]
                            W_gu = self._w_scratch[: (2 * n_ff) * n_emb].view(2 * n_ff, n_emb)
                            _dequant_dual_gu(False, self._cold_stage_ptrs_g[s_idx:], self._cold_stage_ptrs_u[s_idx:], W_gu, 1)
                            gu = F.linear(x_e, W_gu)
                            act = F.silu(gu[:, :n_ff]) * gu[:, n_ff:]
                            W_d = self._w_scratch[: n_emb * n_ff].view(n_emb, n_ff)
                            self._dequant_ggml_to_buf(ht_d.ggml_type_id, None, self._cold_stage_ptrs_d[s_idx:], W_d, n_emb, n_ff, B=1, out_row_stride=n_emb, out_row_off=0)
                            out_sorted[st_off : st_off + cnt].copy_(F.linear(act, W_d))
            if moe_prof is not None:
                moe_prof["cold_ms"] += (_mt() - tc) * 1000.0

        # 4. Zero-Malloc Weighted Scatter-Add back to [C, 2048] FP32 (saves 512 MiB at C=4096!)
        tr = _mt()
        moe_out = torch.zeros((C, n_emb), device=self.device, dtype=torch.float32)
        n_valid = int(out_sorted.shape[0])
        if n_valid > 0:
            self._mod.get_kernel("moe_weighted_scatter_add_kernel").launch(
                ((n_emb + 255) // 256, n_valid),
                (256,),
                (out_sorted, sorted_tok, sorted_w, moe_out, n_emb),
            )
        del x_sorted, out_sorted

        # 5. Gated Shared Expert (3 fast Tensor-Core GEMMs)
        sh_g = self._linear_gguf(cur, bb["ffn_gate_shexp.weight"])
        sh_u = self._linear_gguf(cur, bb["ffn_up_shexp.weight"])
        sh_act = F.silu(sh_g) * sh_u
        sh_down = self._linear_gguf(sh_act, bb["ffn_down_shexp.weight"])
        sh_gate = torch.sigmoid(F.linear(cur.float(), bb["ffn_gate_inp_shexp.weight"].data.unsqueeze(0)))  # [C, 1]
        moe_out.addcmul_(sh_down.float(), sh_gate)
        if moe_prof is not None:
            moe_prof["reduce_shexp_ms"] += (_mt() - tr) * 1000.0

        return moe_out.to(torch.bfloat16)

    # -------------------------------------------------------------------------
    # Chunk Forward & Full Prompt Prefill API
    # -------------------------------------------------------------------------

    def _prefill_chunk(
        self,
        chunk_ids: Sequence[int],
        pos0: int,
        ple_future: Optional[Future],
        compute_final_hidden: bool = False,
        profile: bool = False,
        adaptive_top_mass: float = 0.0,
        adaptive_min_k: int = 4,
    ) -> Optional[torch.Tensor]:
        eng = self.eng
        C = len(chunk_ids)
        prof: Dict[str, float] = {"embed_ms": 0.0, "ple_wait_ms": 0.0, "ple_gpu_ms": 0.0, "hc_ms": 0.0, "gdn_ms": 0.0, "qsa_ms": 0.0, "moe_ms": 0.0}
        moe_prof: Optional[Dict[str, float]] = (
            {"sort_ms": 0.0, "small_m_ms": 0.0, "nat_deq_ms": 0.0, "nat_bmm_ms": 0.0, "w2_deq_ms": 0.0, "w2_bmm_ms": 0.0, "cold_ms": 0.0, "reduce_shexp_ms": 0.0}
            if profile else None
        )

        def _t() -> float:
            if profile:
                torch.cuda.synchronize(self.device)
                return time.perf_counter()
            return 0.0

        # 1. Token embeddings -> [C, 4, 2048] BF16
        t0 = _t()
        emb = self._embed_chunk_bf16(chunk_ids)
        res_hc = emb.unsqueeze(1).expand(C, eng.hc, eng.n_embd).contiguous()
        xn_buf = torch.empty_like(res_hc)
        if profile: prof["embed_ms"] += (_t() - t0) * 1000.0

        # 2. Layer 0 (overlaps with parallel SSD PLE prefetch for this chunk!)
        t0 = _t()
        cur, attn_inj = self._hc_pre_batch(res_hc, xn_buf, eng.hc_attn_norm_bf16[0], 0, "hc_attn_down_inject.weight", "hc_attn_up.weight")
        if profile: prof["hc_ms"] += (_t() - t0) * 1000.0
        t0 = _t()
        attn_out = self._run_deltanet_batch(0, cur)
        if profile: prof["gdn_ms"] += (_t() - t0) * 1000.0
        t0 = _t()
        self._hc_combine_post_batch(res_hc, attn_out, attn_inj)
        cur, ffn_inj = self._hc_pre_batch(res_hc, xn_buf, eng.hc_ffn_norm_bf16[0], 0, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
        if profile: prof["hc_ms"] += (_t() - t0) * 1000.0
        t0 = _t()
        ffn_out = self._run_moe_ffn_batch(0, cur, adaptive_top_mass=adaptive_top_mass, adaptive_min_k=adaptive_min_k, moe_prof=moe_prof)
        if profile: prof["moe_ms"] += (_t() - t0) * 1000.0
        t0 = _t()
        self._hc_combine_post_batch(res_hc, ffn_out, ffn_inj)
        if profile: prof["hc_ms"] += (_t() - t0) * 1000.0

        # 3. Layer 1 PLE Engram (copy async-prefetched [C, 2048] BF16 to GPU)
        if 1 in eng.ple_layers:
            t0 = _t()
            if ple_future is not None:
                ple_emb_gpu = ple_future.result().to(self.device, non_blocking=True)
            else:
                ple_emb_gpu = torch.zeros((C, eng.n_embd), device=self.device, dtype=torch.bfloat16)
            if profile: prof["ple_wait_ms"] += (_t() - t0) * 1000.0
            t0 = _t()
            self._run_ple_engram_batch(1, res_hc, ple_emb_gpu)
            if profile: prof["ple_gpu_ms"] += (_t() - t0) * 1000.0

        # 4. Layers 1..39
        for il in range(1, eng.n_layers):
            t0 = _t()
            cur, attn_inj = self._hc_pre_batch(res_hc, xn_buf, eng.hc_attn_norm_bf16[il], il, "hc_attn_down_inject.weight", "hc_attn_up.weight")
            if profile: prof["hc_ms"] += (_t() - t0) * 1000.0
            t0 = _t()
            if eng.loader.layers[il].kind == "DeltaNet":
                attn_out = self._run_deltanet_batch(il, cur)
                if profile: prof["gdn_ms"] += (_t() - t0) * 1000.0
            else:
                attn_out = self._run_qsa_batch(il, cur, pos0=pos0)
                if profile: prof["qsa_ms"] += (_t() - t0) * 1000.0
            t0 = _t()
            self._hc_combine_post_batch(res_hc, attn_out, attn_inj)
            cur, ffn_inj = self._hc_pre_batch(res_hc, xn_buf, eng.hc_ffn_norm_bf16[il], il, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
            if profile: prof["hc_ms"] += (_t() - t0) * 1000.0
            t0 = _t()
            ffn_out = self._run_moe_ffn_batch(il, cur, adaptive_top_mass=adaptive_top_mass, adaptive_min_k=adaptive_min_k, moe_prof=moe_prof)
            if profile: prof["moe_ms"] += (_t() - t0) * 1000.0
            t0 = _t()
            self._hc_combine_post_batch(res_hc, ffn_out, ffn_inj)
            if profile: prof["hc_ms"] += (_t() - t0) * 1000.0

        if profile:
            self._last_profile = {k: round(v, 2) for k, v in prof.items()}
            if moe_prof is not None:
                self._last_moe_profile = {k: round(v, 2) for k, v in moe_prof.items()}

        if not compute_final_hidden:
            return None

        # 5. Final Output HC Mixer on the LAST token ONLY (saves work + populates eng._cur!)
        last_hc = res_hc[-1:].contiguous()  # [1, 4, 2048]
        last_xn = xn_buf[:1]
        self._mod.get_kernel("hc_rms_norm_batch_kernel").launch(
            (1, eng.hc), (256,), (last_hc, eng.output_hc_norm_bf16, last_xn, eng.hc, eng.n_embd, float(eng.eps))
        )
        if eng.output_hc_down_w4 is not None:
            lo = self._linear_w4(last_xn.view(1, eng.hc_dim), eng.output_hc_down_w4).float()
        else:
            lo = self._linear_gguf(last_xn.view(1, eng.hc_dim), eng.output_hc_down).float()
        lo_bf16 = F.silu(lo * (1.0 / float(eng.hc))).to(torch.bfloat16)

        if eng.output_hc_up_w4 is not None:
            gate = self._linear_w4(lo_bf16, eng.output_hc_up_w4)
        else:
            gate = self._linear_gguf(lo_bf16, eng.output_hc_up)

        final_cur = torch.empty((1, eng.n_embd), device=self.device, dtype=torch.bfloat16)
        self._mod.get_kernel("hc_mix_pre_batch_kernel").launch(
            ((eng.n_embd + 255) // 256, 1), (256,), (last_xn, gate, final_cur, eng.hc, eng.n_embd)
        )
        eng._cur.copy_(final_cur.squeeze(0))
        return eng._cur

    @torch.inference_mode()
    def prefill(
        self,
        token_ids: Sequence[int],
        reset: bool = True,
        chunk_size: Optional[int] = None,
        use_c2f: bool = False,
        profile: bool = False,
        adaptive_top_mass: float = 0.0,
        adaptive_min_k: int = 4,
    ) -> Tuple[int, torch.Tensor, Dict[str, Any]]:
        """Prefill `token_ids` in chunks, updating all engine states identically to token-by-token.

        Returns `(next_token_id, final_hidden_bf16, stats_dict)`.
        Engine is immediately ready for `w17.decode_step(next_token_id)`!
        """
        eng = self.eng
        if reset:
            eng.reset_state()

        n_tokens = len(token_ids)
        if n_tokens == 0:
            raise ValueError("token_ids must be non-empty")
        if eng.cur_pos + n_tokens > eng.max_ctx:
            raise ValueError(f"Prompt length {eng.cur_pos + n_tokens} exceeds max_ctx={eng.max_ctx}")

        cs = int(chunk_size) if chunk_size is not None else self.chunk_size
        t0 = time.perf_counter()

        # Partition into chunks & build prev_tokens snapshots for overlapped PLE prefetch
        chunks: List[Tuple[int, Sequence[int], List[int]]] = []
        hist = list(eng.prev_tokens)
        pos = eng.cur_pos
        for i in range(0, n_tokens, cs):
            sub = token_ids[i : i + cs]
            chunks.append((pos, sub, list(hist)))
            hist.extend(int(t) for t in sub)
            if len(hist) > eng.ple_ngram:
                hist = hist[-eng.ple_ngram :]
            pos += len(sub)

        # Kick off chunk 0's parallel SSD PLE gather BEFORE Layer 0!
        cur_ple_fut: Optional[Future] = self._ple_pool.submit(
            self._gather_ple_chunk_cpu, chunks[0][1], chunks[0][2]
        )

        final_hidden: Optional[torch.Tensor] = None
        for idx, (c_pos0, c_ids, _) in enumerate(chunks):
            # Overlap chunk idx+1's SSD PLE gather with chunk idx's GPU compute!
            next_ple_fut: Optional[Future] = None
            if idx + 1 < len(chunks):
                next_ple_fut = self._ple_pool.submit(
                    self._gather_ple_chunk_cpu, chunks[idx + 1][1], chunks[idx + 1][2]
                )
            is_last = (idx == len(chunks) - 1)
            final_hidden = self._prefill_chunk(
                c_ids, pos0=c_pos0, ple_future=cur_ple_fut, compute_final_hidden=is_last,
                profile=(profile and is_last),
                adaptive_top_mass=adaptive_top_mass,
                adaptive_min_k=adaptive_min_k,
            )
            cur_ple_fut = next_ple_fut

        # Update engine position & token history so decode_step() continues seamlessly!
        eng.cur_pos = pos
        eng._d_pos.fill_(pos)
        eng.prev_tokens = hist[-eng.ple_ngram :]

        # Compute next token ID via LM head on final hidden state
        assert final_hidden is not None
        if use_c2f and eng._c2f_head is not None:
            top1_id, _, _ = eng._c2f_head.forward(
                final_hidden, eng._lm_head.data, eng._lm_head.ggml_type_id, lm_head_dev_ptr=0
            )
            next_id = int(top1_id.item())
        else:
            from ggml_gemv_kernels import quantize_x_q8_1
            quantize_x_q8_1(final_hidden, eng._x_q8_2048)
            eng._gemv_maybe_dp4a(eng._lm_head, final_hidden, eng._x_q8_2048, eng._logits, eng.vocab_size, eng.n_embd)
            next_id = int(torch.argmax(eng._logits).item())

        torch.cuda.synchronize(self.device)
        elapsed_s = time.perf_counter() - t0
        tok_s = n_tokens / max(elapsed_s, 1e-9)

        stats = {
            "n_tokens": n_tokens,
            "chunk_size": cs,
            "n_chunks": len(chunks),
            "prefill_s": round(elapsed_s, 4),
            "tok_s": round(tok_s, 2),
            "vram_allocated_gb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
            "vram_reserved_gb": round(torch.cuda.memory_reserved(self.device) / (1024 ** 3), 3),
        }
        return next_id, final_hidden.detach().float().clone(), stats


__all__ = ["Qwen4ChunkedPrefill"]
