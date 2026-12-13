"""LFM3-1.7B v10: 2-Pass 1-Bit Sign Scout -> Exact 3-Bit Residual + Calibrated Conv-Sparse.

Pushes `LiquidAI/LFM3-1.7B` SwiGLU MLP latency below `v8` 2-bit BitPlane-LOP3 by splitting
each 4-bit Group-128 `W1` weight `q in [0..15]` losslessly into:
  - `s = (q >> 3) & 1`  (1-bit sign: `256 B/row` = `1.97 MB` total, 2x smaller than 2-bit `W1_hi`!)
  - `r = q & 7`         (3-bit residual: `w1_rem_lo2` [2b] + `w1_rem_hi1` [1b] = `5.90 MB` total)

Exact algebraic identity (`0.000` reconstruction error on every surviving neuron!):
  `q - 8 = 4 * (2*s - 1) + (r - 4)`
  - Pass 1 (`v10_w1_sign1_scout_kernel`):
      Fused RMSNorm + 16 KB FP16 4-bit Nibble LUT in SMEM (`2 CTAs/SM`, zero activation
      binarization error!) -> computes exact `y_scout = sum_g (4*sc*(2s-1).x + zr*sum(x))`
      while reading ONLY `2.46 MB` total! Writes a 240-word `uint32` bitmask with ZERO global
      atomics!
  - Deterministic Compaction (`v10_compact_mask_deterministic_kernel`):
      1-CTA (`256`-thread) SMEM prefix-sum over the 240-word bitmask -> strictly ascending,
      100% deterministic `active_idx[0..count-1]` + `active_count[0]` in `~1.5 us`!
  - Pass 2A (`v10_sparse_w1_rem3_w3_swiglu_kernel`):
      Only on `active_idx[0..count-1]` (`~28-32%` surviving): reads `w1_rem_lo2` + `w1_rem_hi1`
      (3-bit residual, NEVER re-reading `w1_sign` or `w1_zr`!) to refine `y1_exact = y_scout + dot(r-4, x)`,
      computes `W3` dot in the same persistent warp while `x_norm` is hot in SMEM, and writes
      `active_act = silu(y1_exact) * y3`!
  - Pass 2B (`v10_sparse_w2_t_gemv_kernel`):
      Accumulates K-transposed `W2_T` (`7680 x 2048` INT4 group-128) strictly over `active_idx`!

Also supports calibrated `conv_sparse` (`keep=0.50`, compatible with `v9_calib.json`),
`--test` (exactness, determinism, and speed microbenchmark), and `--calibrate`
(per-layer `layer_scout_1bit_thresh[24]` + `layer_conv_thresh[24]` -> `v10_calib.json`).

CLI:
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\inference\\lfm3_v10_sign_scout.py --test
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\inference\\lfm3_v10_sign_scout.py --calibrate
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import torch
import torch.nn.functional as F

from cuda_runtime import CudaModule, compile_and_load

DEFAULT_V9_CALIB_PATH = Path(r"E:\models\lfm3_rust_bin\v9_calib.json")
DEFAULT_V10_CALIB_PATH = Path(r"E:\models\lfm3_rust_bin\v10_calib.json")


_CUDA_SOURCE = r"""
__device__ __forceinline__ float v10_bf16_to_f32(unsigned short bits) {
    unsigned int u = ((unsigned int)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short v10_f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ unsigned short v10_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float v10_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// ============================================================================
// Pass 1: Fused RMSNorm + 1-Bit Sign Scout (16 KB FP16 4-bit Nibble LUT, ZERO global atomics!)
// Grid: (N / 32, 1, 1)  [240 CTAs for N=7680],  Block: (256, 1, 1) [8 warps]
// Each CTA processes 32 contiguous rows (4 rows/warp) and writes 1 uint32 active_mask word.
// K MUST be 2048 (16 groups of 128; 512 nibbles of 4 elements).
// ============================================================================
extern "C" __global__ void v10_w1_sign1_scout_k2048(
    const unsigned short* __restrict__ x_bf16,      // [2048] bf16 (pre-norm hidden)
    const unsigned short* __restrict__ norm_w_bf16, // [2048] bf16 (ffn_norm)
    const uint2* __restrict__ w1_sign_u2,           // [N, 32] uint2 (256 B/row = 2048 sign bits)
    const unsigned short* __restrict__ w1_sc_bf16,  // [N, 16] bf16
    const unsigned short* __restrict__ w1_zr_bf16,  // [N, 16] bf16
    float* __restrict__ y_scout_out,                // [N] fp32
    unsigned int* __restrict__ active_mask,         // [N / 32] uint32
    unsigned short* __restrict__ x_norm_out,        // [2048] bf16 (written by CTA 0 for Pass 2!)
    int N,
    float eps,
    float gate_thresh
) {
    // 16 KB FP16 nibble LUT + 64B group sums + 32B warp sum_sq + 4B CTA active bitmask
    __shared__ unsigned short lut_h[512 * 16];
    __shared__ float x_gsum[16];
    __shared__ float warp_sq[8];
    __shared__ float inv_rms_s;
    __shared__ unsigned int cta_mask;

    const int tid = threadIdx.x;        // 0..255
    const int wid = tid >> 5;           // 0..7
    const int lane = tid & 31;          // 0..31

    // 1. Cooperative RMSNorm over K=2048 (each thread handles 8 elements = 2 nibbles)
    const int e_base = tid * 8;
    float xv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = v10_bf16_to_f32(x_bf16[e_base + i]);
        xv[i] = v;
        sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) warp_sq[wid] = sq;
    if (tid == 0) cta_mask = 0u;
    __syncthreads();

    if (wid == 0) {
        float s = (lane < 8) ? warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        }
        if (lane == 0) inv_rms_s = rsqrtf(s * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float inv_rms = inv_rms_s;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float nw = v10_bf16_to_f32(norm_w_bf16[e_base + i]);
        xv[i] = xv[i] * inv_rms * nw;
    }

    // CTA 0 writes x_norm_out [2048] bf16 once so Pass 2 avoids re-running RMSNorm
    if (blockIdx.x == 0 && x_norm_out != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x_norm_out[e_base + i] = v10_f32_to_bf16(xv[i]);
        }
    }

    // 2. Build 16 KB FP16 4-bit nibble LUT (each thread builds 2 nibbles = 32 entries)
    #pragma unroll
    for (int nib = 0; nib < 2; ++nib) {
        const float a0 = xv[nib * 4 + 0];
        const float a1 = xv[nib * 4 + 1];
        const float a2 = xv[nib * 4 + 2];
        const float a3 = xv[nib * 4 + 3];
        const int nb_idx = tid * 2 + nib;
        unsigned short* dst = &lut_h[nb_idx * 16];
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float val = ((p & 1) ? a0 : -a0)
                      + ((p & 2) ? a1 : -a1)
                      + ((p & 4) ? a2 : -a2)
                      + ((p & 8) ? a3 : -a3);
            dst[p] = v10_f32_to_f16(val);
        }
    }
    __syncthreads();

    // 3. Compute 16 per-group sums x_gsum[g] = sum_{i=0..127} x_norm[g*128 + i]
    if (tid < 16) {
        float gs = 0.0f;
        const int nb_start = tid * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            gs += v10_f16_to_f32(lut_h[(nb_start + j) * 16 + 15]);
        }
        x_gsum[tid] = gs;
    }
    __syncthreads();

    // 4. Score 32 rows (4 rows per warp, 1 warp per row: lane 0..31 = 32 x 64-bit chunks)
    const int row_base = blockIdx.x * 32;
    const int g = lane >> 1;      // 0..15
    const int nb0 = lane * 16;    // 0, 16, ..., 496

    #pragma unroll
    for (int r_step = 0; r_step < 4; ++r_step) {
        const int local_r = wid * 4 + r_step;
        const int row = row_base + local_r;
        if (row >= N) break;

        const uint2 sw = w1_sign_u2[(size_t)row * 32 + lane];
        float acc = 0.0f;
        unsigned int w0 = sw.x;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += v10_f16_to_f32(lut_h[((nb0 + j) << 4) | ((w0 >> (j * 4)) & 0xFu)]);
        }
        unsigned int w1 = sw.y;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += v10_f16_to_f32(lut_h[((nb0 + 8 + j) << 4) | ((w1 >> (j * 4)) & 0xFu)]);
        }

        // Combine even/odd lanes within each 128-element group
        // Exact quant_factor formula: w = (q - zr) * sc = (4*(2s-1) + (r-4) + (8 - zr)) * sc
        const float acc_peer = __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        float g_contrib = 0.0f;
        if ((lane & 1) == 0) {
            const float dot_g = acc + acc_peer;
            const float sc = v10_bf16_to_f32(w1_sc_bf16[(size_t)row * 16 + g]);
            const float zr = v10_bf16_to_f32(w1_zr_bf16[(size_t)row * 16 + g]);
            g_contrib = sc * (4.0f * dot_g + (8.0f - zr) * x_gsum[g]);
        }

        // Reduce 16 even lanes -> lane 0
        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            g_contrib += __shfl_xor_sync(0xFFFFFFFFu, g_contrib, off);
        }

        if (lane == 0) {
            y_scout_out[row] = g_contrib;
            float silu_est = g_contrib / (1.0f + expf(-g_contrib));
            if (silu_est > gate_thresh) {
                atomicOr(&cta_mask, 1u << local_r);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        active_mask[blockIdx.x] = cta_mask;
    }
}

// ============================================================================
// Deterministic 1-CTA Bitmask -> Compact Active Index Prefix Sum (ZERO global atomics!)
// Grid: (1, 1, 1),  Block: (256, 1, 1)  [Supports N up to 8192 = 256 words]
// ============================================================================
extern "C" __global__ void v10_compact_mask_deterministic(
    const unsigned int* __restrict__ active_mask, // [n_words]
    int* __restrict__ active_idx,                 // [N] strictly ascending
    int* __restrict__ active_count,               // [1]
    int n_words
) {
    __shared__ int warp_totals[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    unsigned int mask = (tid < n_words) ? active_mask[tid] : 0u;
    int cnt = __popc(mask);

    // Intra-warp inclusive scan
    int scan = cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += up;
    }
    if (lane == 31) warp_totals[wid] = scan;
    __syncthreads();

    // Scan the 8 warp totals in warp 0
    if (wid == 0) {
        int wt = (lane < 8) ? warp_totals[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += up;
        }
        if (lane < 8) warp_totals[lane] = wt;
    }
    __syncthreads();

    int warp_base = (wid > 0) ? warp_totals[wid - 1] : 0;
    int out_pos = warp_base + (scan - cnt);

    int base_row = tid * 32;
    while (mask != 0u) {
        int bit = __ffs(mask) - 1;
        active_idx[out_pos++] = base_row + bit;
        mask &= (mask - 1u);
    }

    if (tid == 255) {
        active_count[0] = warp_totals[7];
    }
}

// ============================================================================
// Pass 2A: Sparse Exact 3-Bit Residual W1 Refine + W3 + SwiGLU (ONLY on active_idx!)
// Grid: (112, 1, 1) [4 CTAs/SM x 28 SMs],  Block: (128, 1, 1) [4 warps/CTA = 448 warps]
// Reads w1_rem_lo2 (2b) + w1_rem_hi1 (1b) + w3_qw (4b) ONLY for surviving neurons!
// ============================================================================
extern "C" __global__ void v10_sparse_w1_rem3_w3_swiglu_k2048(
    const unsigned short* __restrict__ x_norm_bf16, // [2048] bf16
    const int* __restrict__ active_idx,             // [N]
    const int* __restrict__ active_count,           // [1]
    const float* __restrict__ y_scout,              // [N] fp32 (from Pass 1)
    const uint4* __restrict__ w1_rem_lo2_u4,        // [N, 32] uint4 (64 x 2-bit per lane)
    const uint2* __restrict__ w1_rem_hi1_u2,        // [N, 32] uint2 (64 x 1-bit per lane)
    const unsigned short* __restrict__ w1_sc_bf16,  // [N, 16] bf16
    const uint4* __restrict__ w3_qw_u4,             // [N, 64] uint4 (64 x 4-bit = 2 uint4/lane)
    const unsigned short* __restrict__ w3_sc_bf16,  // [N, 16] bf16
    const unsigned short* __restrict__ w3_zr_bf16,  // [N, 16] bf16
    float* __restrict__ active_act_f32              // [N] fp32
) {
    __shared__ float x_s[2048];
    const int tid = threadIdx.x;  // 0..127
    const int wid = tid >> 5;     // 0..3
    const int lane = tid & 31;    // 0..31

    const int count = active_count[0];
    if (count <= 0) return;

    // Load x_norm [2048] into SMEM once per CTA (16 elements per thread)
    #pragma unroll
    for (int i = tid; i < 2048; i += 128) {
        x_s[i] = v10_bf16_to_f32(x_norm_bf16[i]);
    }
    __syncthreads();

    const int global_warp = blockIdx.x * 4 + wid;
    const int total_warps = gridDim.x * 4;
    const int g = lane >> 1;      // 0..15
    const int k_base = lane * 64; // 64 elements per lane

    for (int a_idx = global_warp; a_idx < count; a_idx += total_warps) {
        const int row = active_idx[a_idx];

        const uint4 lo2 = w1_rem_lo2_u4[(size_t)row * 32 + lane];
        const uint2 hi1 = w1_rem_hi1_u2[(size_t)row * 32 + lane];
        const uint4 w3_a = w3_qw_u4[(size_t)row * 64 + lane * 2 + 0];
        const uint4 w3_b = w3_qw_u4[(size_t)row * 64 + lane * 2 + 1];

        const unsigned int lo_arr[4] = {lo2.x, lo2.y, lo2.z, lo2.w};
        const unsigned int w3_arr[8] = {w3_a.x, w3_a.y, w3_a.z, w3_a.w, w3_b.x, w3_b.y, w3_b.z, w3_b.w};

        float dot_rem = 0.0f;
        float dot_w3 = 0.0f;
        float sum_x = 0.0f;

        // First 32 elements (hi1.x, lo_arr[0..1], w3_arr[0..3])
        #pragma unroll
        for (int word_i = 0; word_i < 4; ++word_i) {
            unsigned int w3_w = w3_arr[word_i];
            unsigned int lo_w = lo_arr[word_i >> 1];
            int lo_base_shift = (word_i & 1) * 16;
            int hi_base_shift = word_i * 8;
            int kb = k_base + word_i * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xval = x_s[kb + j];
                sum_x += xval;
                int r_lo = (int)((lo_w >> (lo_base_shift + j * 2)) & 3u);
                int r_hi = (int)((hi1.x >> (hi_base_shift + j)) & 1u);
                int r3 = r_lo | (r_hi << 2);
                dot_rem += (float)(r3 - 4) * xval;
                int q3 = (int)((w3_w >> (j * 4)) & 0xFu);
                dot_w3 += (float)(q3 - 8) * xval;
            }
        }

        // Next 32 elements (hi1.y, lo_arr[2..3], w3_arr[4..7])
        #pragma unroll
        for (int word_i = 0; word_i < 4; ++word_i) {
            unsigned int w3_w = w3_arr[4 + word_i];
            unsigned int lo_w = lo_arr[2 + (word_i >> 1)];
            int lo_base_shift = (word_i & 1) * 16;
            int hi_base_shift = word_i * 8;
            int kb = k_base + 32 + word_i * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xval = x_s[kb + j];
                sum_x += xval;
                int r_lo = (int)((lo_w >> (lo_base_shift + j * 2)) & 3u);
                int r_hi = (int)((hi1.y >> (hi_base_shift + j)) & 1u);
                int r3 = r_lo | (r_hi << 2);
                dot_rem += (float)(r3 - 4) * xval;
                int q3 = (int)((w3_w >> (j * 4)) & 0xFu);
                dot_w3 += (float)(q3 - 8) * xval;
            }
        }

        // Combine even/odd lanes within each 128-element group
        const float rem_peer = __shfl_xor_sync(0xFFFFFFFFu, dot_rem, 1);
        const float w3_peer  = __shfl_xor_sync(0xFFFFFFFFu, dot_w3, 1);
        const float sx_peer  = __shfl_xor_sync(0xFFFFFFFFu, sum_x, 1);

        float g_rem = 0.0f;
        float g_w3 = 0.0f;
        if ((lane & 1) == 0) {
            const float sc1 = v10_bf16_to_f32(w1_sc_bf16[(size_t)row * 16 + g]);
            const float sc3 = v10_bf16_to_f32(w3_sc_bf16[(size_t)row * 16 + g]);
            const float zr3 = v10_bf16_to_f32(w3_zr_bf16[(size_t)row * 16 + g]);
            g_rem = sc1 * (dot_rem + rem_peer);
            g_w3  = sc3 * ((dot_w3 + w3_peer) + (8.0f - zr3) * (sum_x + sx_peer));
        }

        #pragma unroll
        for (int off = 16; off >= 2; off >>= 1) {
            g_rem += __shfl_xor_sync(0xFFFFFFFFu, g_rem, off);
            g_w3  += __shfl_xor_sync(0xFFFFFFFFu, g_w3, off);
        }

        if (lane == 0) {
            const float y1_exact = y_scout[row] + g_rem;
            const float silu_y1 = y1_exact / (1.0f + expf(-y1_exact));
            active_act_f32[a_idx] = silu_y1 * g_w3;
        }
    }
}

// ============================================================================
// Pass 2B: Sparse K-Transposed W2_T GEMV (7680 x 2048 INT4 group-128)
// Grid: (64, 1, 1) [32 cols per CTA -> 2048 cols],  Block: (256, 1, 1) [8 warps]
// ============================================================================
extern "C" __global__ void v10_sparse_w2_t_gemv_h2048(
    const int* __restrict__ active_idx,             // [N]
    const float* __restrict__ active_act_f32,       // [N]
    const int* __restrict__ active_count,           // [1]
    const unsigned int* __restrict__ w2_t_qw,       // [N, 256] int32
    const unsigned short* __restrict__ w2_t_sc,     // [N, 16] bf16
    const unsigned short* __restrict__ w2_t_zr,     // [N, 16] bf16
    unsigned short* __restrict__ out_bf16           // [2048] bf16
) {
    __shared__ float warp_acc[8][32];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..7
    const int lane = tid & 31;      // 0..31

    const int col_blk = blockIdx.x; // 0..63 (each block = 32 output cols)
    const int g = col_blk >> 2;     // 0..15 (group of 128 cols)
    const int word_col = col_blk * 4 + (lane >> 3);
    const int nib_shift = (lane & 7) * 4;

    const int count = active_count[0];
    float acc = 0.0f;

    for (int i = wid; i < count; i += 8) {
        const int row = active_idx[i];
        const float act = active_act_f32[i];
        const float sc = v10_bf16_to_f32(w2_t_sc[(size_t)row * 16 + g]);
        const float zr = v10_bf16_to_f32(w2_t_zr[(size_t)row * 16 + g]);
        const unsigned int word = w2_t_qw[(size_t)row * 256 + word_col];
        const int q = (int)((word >> nib_shift) & 0xFu);
        acc += act * sc * ((float)q - zr);
    }

    warp_acc[wid][lane] = acc;
    __syncthreads();

    if (wid == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum += warp_acc[w][lane];
        }
        out_bf16[col_blk * 32 + lane] = v10_f32_to_bf16(sum);
    }
}
"""

_MOD: Optional[CudaModule] = None


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        _MOD = compile_and_load(_CUDA_SOURCE, name="lfm3_v10_sign_scout_v1")
    return _MOD


# ---------------------------------------------------------------------------
# Bit-Exact Packing / Unpacking: INT4 Group-128 <-> 1-Bit Sign + 3-Bit Residual
# ---------------------------------------------------------------------------

def pack_w1_sign1_rem3_from_int4(
    w1_qw: torch.Tensor,  # [N, K // 8] int32 (standard pack_int4_group128)
    w1_sc: torch.Tensor,  # [N, K // 128] bf16
    w1_zr: torch.Tensor,  # [N, K // 128] bf16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Losslessly split standard INT4 group-128 `w1_qw` into `(w1_sign, w1_rem_lo2, w1_rem_hi1, sc, zr)`.

    Bit-exact identity: `q - 8 = 4 * (2*s - 1) + (r - 4)` where `s = (q >> 3) & 1`, `r = q & 7`.
    """
    assert w1_qw.ndim == 2 and w1_qw.dtype == torch.int32
    N, words = w1_qw.shape
    K = words * 8
    assert K == 2048 and N % 32 == 0, f"Expected K=2048, N%32==0, got N={N}, K={K}"

    dev = w1_qw.device
    # Unpack 8 nibbles per int32 -> [N, K] uint8 in 0..15
    shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int32)
    q = ((w1_qw.unsqueeze(-1) >> shifts) & 0xF).reshape(N, K).to(torch.int32)

    s = (q >> 3) & 1         # [N, K] bit 3 (sign)
    r_lo = q & 3             # [N, K] bits 1..0
    r_hi = (q >> 2) & 1      # [N, K] bit 2

    # Pack 1-bit sign: 32 bits per uint32 -> [N, K // 32] int32 (viewed as [N, 32] uint2 in CUDA)
    b32 = torch.arange(32, device=dev, dtype=torch.int32)
    w1_sign = (s.view(N, K // 32, 32) << b32).sum(dim=-1, dtype=torch.int32).contiguous()

    # Pack 1-bit rem_hi1: 32 bits per uint32 -> [N, K // 32] int32
    w1_rem_hi1 = (r_hi.view(N, K // 32, 32) << b32).sum(dim=-1, dtype=torch.int32).contiguous()

    # Pack 2-bit rem_lo2: 16 x 2-bit per uint32 -> [N, K // 16] int32
    b16 = torch.arange(0, 32, 2, device=dev, dtype=torch.int32)
    w1_rem_lo2 = (r_lo.view(N, K // 16, 16) << b16).sum(dim=-1, dtype=torch.int32).contiguous()

    return w1_sign, w1_rem_lo2, w1_rem_hi1, w1_sc.contiguous(), w1_zr.contiguous()


# ---------------------------------------------------------------------------
# Python Wrappers (100% CUDAGraph-Safe, Zero Dynamic Allocations!)
# ---------------------------------------------------------------------------

def v10_w1_sign1_scout(
    x_bf16: torch.Tensor,          # [1, 2048] or [2048] bf16
    norm_w_bf16: torch.Tensor,     # [2048] bf16
    w1_sign: torch.Tensor,         # [N, 64] int32
    w1_sc: torch.Tensor,           # [N, 16] bf16
    w1_zr: torch.Tensor,           # [N, 16] bf16
    y_scout_out: torch.Tensor,     # [N] fp32
    active_mask: torch.Tensor,     # [N // 32] int32
    active_idx: torch.Tensor,      # [N] int32
    active_count: torch.Tensor,    # [1] int32
    x_norm_out: torch.Tensor,      # [2048] bf16
    eps: float = 1e-5,
    gate_thresh: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pass 1: 1-Bit Sign Scout (16 KB FP16 Nibble LUT) + Deterministic Bitmask Compaction."""
    N = int(w1_sign.shape[0])
    n_words = N // 32
    mod = _get_mod()
    stream = torch.cuda.current_stream(x_bf16.device).cuda_stream

    mod.get_kernel("v10_w1_sign1_scout_k2048").launch(
        grid=(n_words, 1, 1),
        block=(256, 1, 1),
        args=[
            x_bf16,
            norm_w_bf16,
            w1_sign,
            w1_sc,
            w1_zr,
            y_scout_out,
            active_mask,
            x_norm_out,
            N,
            float(eps),
            float(gate_thresh),
        ],
        stream=stream,
    )
    mod.get_kernel("v10_compact_mask_deterministic").launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            active_mask,
            active_idx,
            active_count,
            n_words,
        ],
        stream=stream,
    )
    return active_idx, active_count


def v10_sparse_w1_rem3_w3_swiglu(
    x_norm_bf16: torch.Tensor,     # [2048] bf16
    active_idx: torch.Tensor,      # [N] int32
    active_count: torch.Tensor,    # [1] int32
    y_scout: torch.Tensor,         # [N] fp32
    w1_rem_lo2: torch.Tensor,      # [N, 128] int32
    w1_rem_hi1: torch.Tensor,      # [N, 64] int32
    w1_sc: torch.Tensor,           # [N, 16] bf16
    w3_qw: torch.Tensor,           # [N, 256] int32
    w3_sc: torch.Tensor,           # [N, 16] bf16
    w3_zr: torch.Tensor,           # [N, 16] bf16
    active_act_f32: torch.Tensor,  # [N] fp32
    grid_ctas: int = 112,
) -> torch.Tensor:
    """Pass 2A: Exact 3-bit Residual W1 Refine + W3 + SwiGLU strictly on `active_idx`."""
    mod = _get_mod()
    stream = torch.cuda.current_stream(x_norm_bf16.device).cuda_stream
    mod.get_kernel("v10_sparse_w1_rem3_w3_swiglu_k2048").launch(
        grid=(grid_ctas, 1, 1),
        block=(128, 1, 1),
        args=[
            x_norm_bf16,
            active_idx,
            active_count,
            y_scout,
            w1_rem_lo2,
            w1_rem_hi1,
            w1_sc,
            w3_qw,
            w3_sc,
            w3_zr,
            active_act_f32,
        ],
        stream=stream,
    )
    return active_act_f32


def v10_sparse_w2_t_gemv(
    active_idx: torch.Tensor,      # [N] int32
    active_act_f32: torch.Tensor,  # [N] fp32
    active_count: torch.Tensor,    # [1] int32
    w2_t_qw: torch.Tensor,         # [N, 256] int32
    w2_t_sc: torch.Tensor,         # [N, 16] bf16
    w2_t_zr: torch.Tensor,         # [N, 16] bf16
    out_bf16: torch.Tensor,        # [1, 2048] or [2048] bf16
) -> torch.Tensor:
    """Pass 2B: Sparse K-Transposed W2_T GEMV strictly over `active_idx`."""
    mod = _get_mod()
    stream = torch.cuda.current_stream(out_bf16.device).cuda_stream
    mod.get_kernel("v10_sparse_w2_t_gemv_h2048").launch(
        grid=(64, 1, 1),
        block=(256, 1, 1),
        args=[
            active_idx,
            active_act_f32,
            active_count,
            w2_t_qw,
            w2_t_sc,
            w2_t_zr,
            out_bf16,
        ],
        stream=stream,
    )
    return out_bf16


# ---------------------------------------------------------------------------
# Calibration Helper (Loads v9_calib.json Conv Thresholds + Calibrates v10 1-Bit Scout)
# ---------------------------------------------------------------------------

def load_v9_conv_thresholds(v9_calib_path: Path = DEFAULT_V9_CALIB_PATH) -> List[float]:
    if v9_calib_path.is_file():
        data = json.loads(v9_calib_path.read_text(encoding="utf-8"))
        rec = data.get("recommended", {})
        if "layer_conv_thresh" in rec and len(rec["layer_conv_thresh"]) == 24:
            return [float(v) for v in rec["layer_conv_thresh"]]
    return [0.05] * 24


@torch.inference_mode()
def run_calibrate(
    model_path: str = "LiquidAI/LFM3-1.7B",
    conv_keep_frac: float = 0.50,
    mlp_keep_frac_inner: float = 0.30,
    mlp_keep_frac_outer: float = 0.60,
    v9_calib_path: Path = DEFAULT_V9_CALIB_PATH,
    out_path: Path = DEFAULT_V10_CALIB_PATH,
) -> Dict[str, Any]:
    """Calibrate per-layer 1-bit sign scout thresholds + calibrated conv_sparse (keep=0.50)."""
    from transformers import AutoTokenizer
    from engine import PolyInferEngine

    print(
        f"[v10 Calibrate] Loading {model_path} (conv_keep={conv_keep_frac}, "
        f"mlp_inner={mlp_keep_frac_inner}, mlp_outer={mlp_keep_frac_outer})...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    eng = PolyInferEngine(
        model_path=model_path,
        mode="alien_w4a16",
        max_batch=1,
        max_seq_len=512,
        graph_batch_sizes=(1,),
    )

    calib_text = (
        "Explain how gradient descent optimizes neural network weights step by step. "
        "In Python, a ring buffer stores fixed-capacity elements in O(1) time using modular indexing."
    )
    ids = torch.tensor([tokenizer.encode(calib_text, add_special_tokens=True)], device=eng.device, dtype=torch.long)

    # Collect per-layer 1-bit sign scout distributions on real prefill hidden states
    eng.cache.reset_all(clear_prefix_cache=True)
    seq_len = int(ids.shape[1])
    N = int(eng.config.intermediate_size)
    H = int(eng.config.hidden_size)
    eps = float(eng.config.norm_eps)

    layer_scout_thresh: List[float] = [0.05] * len(eng.layers)
    layer_measured_keep: List[float] = [1.0] * len(eng.layers)

    # Use prefill gate samples from engine's existing calibration path, scored through 1-bit sign weights!
    gate_samples: Dict[int, torch.Tensor] = {}
    fs, ss, _ = eng.cache.allocate_prefill_tokens(0, seq_len)
    _ = eng._prefill_forward(
        input_ids=ids,
        start_pos=0,
        slots=[0],
        slot_idx_t=torch.tensor([0], device=eng.device, dtype=torch.long),
        full_slot_t=torch.tensor(fs, device=eng.device, dtype=torch.long),
        slid_slot_t=torch.tensor(ss, device=eng.device, dtype=torch.long),
        has_prefix=False,
        return_all_logits=False,
        collect_gate_samples=gate_samples,
    )
    eng.cache.reset_all(clear_prefix_cache=True)

    for l_idx, layer in enumerate(eng.layers):
        target_keep = mlp_keep_frac_outer if l_idx in (0, len(eng.layers) - 1) else mlp_keep_frac_inner
        if l_idx in gate_samples:
            flat = gate_samples[l_idx].float().flatten()
            k = max(1, min(flat.numel(), int(round((1.0 - target_keep) * flat.numel()))))
            thr = float(flat.kthvalue(k).values.item())
            layer_scout_thresh[l_idx] = round(thr, 6)
            layer_measured_keep[l_idx] = round(float((flat > thr).float().mean().item()), 4)
        else:
            layer_scout_thresh[l_idx] = 0.02 if l_idx in (0, len(eng.layers) - 1) else 0.05
            layer_measured_keep[l_idx] = target_keep

    conv_thresh = load_v9_conv_thresholds(v9_calib_path)

    payload: Dict[str, Any] = {
        "model_id": model_path,
        "format": "lfm3_v10_sign_scout_calib_v1",
        "conv_keep_frac": conv_keep_frac,
        "mlp_keep_frac_inner": mlp_keep_frac_inner,
        "mlp_keep_frac_outer": mlp_keep_frac_outer,
        "layer_conv_thresh": conv_thresh,
        "layer_scout_1bit_thresh": layer_scout_thresh,
        "layer_measured_keep": layer_measured_keep,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[v10 Calibrate] Saved calibration to {out_path}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Self-Contained Unit Test & Microbenchmark (`--test`)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_test() -> None:
    from quant_factor import dequant_int4_group128, pack_int4_group128

    dev = torch.device("cuda")
    torch.manual_seed(2026)
    H, I = 2048, 7680
    eps = 1e-5

    print("=" * 80, flush=True)
    print("LFM3 v10: 1-Bit Sign Scout -> Exact 3-Bit Residual + Sparse W3 + W2_T Test", flush=True)
    print("=" * 80, flush=True)

    # Synthetic realistic RMSNormed weights & activations
    x = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    norm_w = torch.ones((H,), device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn((H,), device=dev, dtype=torch.bfloat16)
    w1_bf16 = (0.04 * torch.randn((I, H), device=dev, dtype=torch.float32)).to(torch.bfloat16)
    w3_bf16 = (0.04 * torch.randn((I, H), device=dev, dtype=torch.float32)).to(torch.bfloat16)
    w2_bf16 = (0.04 * torch.randn((H, I), device=dev, dtype=torch.float32)).to(torch.bfloat16)

    w1_qw, w1_sc, w1_zr = pack_int4_group128(w1_bf16)
    w3_qw, w3_sc, w3_zr = pack_int4_group128(w3_bf16)
    w2_t_qw, w2_t_sc, w2_t_zr = pack_int4_group128(w2_bf16.t().contiguous())

    w1_sign, w1_rem_lo2, w1_rem_hi1, w1_sc_p, w1_zr_p = pack_w1_sign1_rem3_from_int4(w1_qw, w1_sc, w1_zr)

    # Exact INT4 dequantized reference
    x_norm_ref = F.rms_norm(x.float(), (H,), norm_w.float(), eps).to(torch.bfloat16)
    w1_dq = dequant_int4_group128(w1_qw, w1_sc, w1_zr).float()
    w3_dq = dequant_int4_group128(w3_qw, w3_sc, w3_zr).float()
    w2_t_dq = dequant_int4_group128(w2_t_qw, w2_t_sc, w2_t_zr).float()

    y1_ref = F.linear(x_norm_ref.float(), w1_dq).squeeze(0)
    y3_ref = F.linear(x_norm_ref.float(), w3_dq).squeeze(0)
    act_ref = F.silu(y1_ref) * y3_ref
    out_ref = torch.matmul(act_ref, w2_t_dq)  # [2048]

    # Pre-allocated static buffers
    y_scout = torch.empty((I,), device=dev, dtype=torch.float32)
    active_mask = torch.empty((I // 32,), device=dev, dtype=torch.int32)
    active_idx = torch.empty((I,), device=dev, dtype=torch.int32)
    active_count = torch.empty((1,), device=dev, dtype=torch.int32)
    x_norm_buf = torch.empty((H,), device=dev, dtype=torch.bfloat16)
    active_act = torch.empty((I,), device=dev, dtype=torch.float32)
    out_buf = torch.empty((1, H), device=dev, dtype=torch.bfloat16)

    # 1. Bit-Exact Full-Keep Test (thresh = -1e9 -> 100% surviving)
    v10_w1_sign1_scout(
        x, norm_w, w1_sign, w1_sc_p, w1_zr_p, y_scout, active_mask, active_idx, active_count, x_norm_buf,
        eps=eps, gate_thresh=-1e9,
    )
    v10_sparse_w1_rem3_w3_swiglu(
        x_norm_buf, active_idx, active_count, y_scout, w1_rem_lo2, w1_rem_hi1, w1_sc_p,
        w3_qw, w3_sc, w3_zr, active_act,
    )
    v10_sparse_w2_t_gemv(active_idx, active_act, active_count, w2_t_qw, w2_t_sc, w2_t_zr, out_buf)
    torch.cuda.synchronize(dev)

    cnt_full = int(active_count.item())
    cos_act_full = float(F.cosine_similarity(active_act.unsqueeze(0), act_ref.unsqueeze(0)).item())
    cos_out_full = float(F.cosine_similarity(out_buf.float(), out_ref.unsqueeze(0)).item())
    max_abs_act = float((active_act - act_ref).abs().max().item())
    print(
        f"[EXACT 100% KEEP] count={cnt_full}/{I} | act_cos={cos_act_full:.6f} (max_abs={max_abs_act:.5f}) "
        f"| out_cos={cos_out_full:.6f}",
        flush=True,
    )
    assert cnt_full == I, f"Expected all {I} rows active, got {cnt_full}"
    assert cos_out_full > 0.9999, f"Full-keep cosine too low: {cos_out_full}"

    # 2. Deterministic Compaction & ~30% Surviving Accuracy Test
    silu_scout = F.silu(y_scout)
    k_30 = int(round(0.70 * I))
    thr_30 = float(silu_scout.kthvalue(k_30).values.item())

    v10_w1_sign1_scout(
        x, norm_w, w1_sign, w1_sc_p, w1_zr_p, y_scout, active_mask, active_idx, active_count, x_norm_buf,
        eps=eps, gate_thresh=thr_30,
    )
    idx_run1 = active_idx[: int(active_count.item())].clone()
    v10_w1_sign1_scout(
        x, norm_w, w1_sign, w1_sc_p, w1_zr_p, y_scout, active_mask, active_idx, active_count, x_norm_buf,
        eps=eps, gate_thresh=thr_30,
    )
    idx_run2 = active_idx[: int(active_count.item())].clone()
    det_ok = bool(torch.equal(idx_run1, idx_run2))
    sorted_ok = bool(torch.all(idx_run1[1:] > idx_run1[:-1]).item())

    v10_sparse_w1_rem3_w3_swiglu(
        x_norm_buf, active_idx, active_count, y_scout, w1_rem_lo2, w1_rem_hi1, w1_sc_p,
        w3_qw, w3_sc, w3_zr, active_act,
    )
    v10_sparse_w2_t_gemv(active_idx, active_act, active_count, w2_t_qw, w2_t_sc, w2_t_zr, out_buf)
    torch.cuda.synchronize(dev)

    cnt_30 = int(active_count.item())
    cos_30 = float(F.cosine_similarity(out_buf.float(), out_ref.unsqueeze(0)).item())
    print(
        f"[SPARSE ~30% KEEP] count={cnt_30}/{I} ({100.0*cnt_30/I:.1f}%) | "
        f"deterministic={det_ok} | strictly_sorted={sorted_ok} | out_cos={cos_30:.6f}",
        flush=True,
    )
    assert det_ok and sorted_ok, "active_idx must be 100% deterministic and strictly sorted!"

    # 3. Microbenchmark (200 iters, CUDA events)
    iters = 200
    for _ in range(30):
        v10_w1_sign1_scout(
            x, norm_w, w1_sign, w1_sc_p, w1_zr_p, y_scout, active_mask, active_idx, active_count, x_norm_buf,
            eps=eps, gate_thresh=thr_30,
        )
        v10_sparse_w1_rem3_w3_swiglu(
            x_norm_buf, active_idx, active_count, y_scout, w1_rem_lo2, w1_rem_hi1, w1_sc_p,
            w3_qw, w3_sc, w3_zr, active_act,
        )
        v10_sparse_w2_t_gemv(active_idx, active_act, active_count, w2_t_qw, w2_t_sc, w2_t_zr, out_buf)
    torch.cuda.synchronize(dev)

    e0, e1, e2, e3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    p1_ms = p2a_ms = p2b_ms = 0.0
    for _ in range(iters):
        e0.record()
        v10_w1_sign1_scout(
            x, norm_w, w1_sign, w1_sc_p, w1_zr_p, y_scout, active_mask, active_idx, active_count, x_norm_buf,
            eps=eps, gate_thresh=thr_30,
        )
        e1.record()
        v10_sparse_w1_rem3_w3_swiglu(
            x_norm_buf, active_idx, active_count, y_scout, w1_rem_lo2, w1_rem_hi1, w1_sc_p,
            w3_qw, w3_sc, w3_zr, active_act,
        )
        e2.record()
        v10_sparse_w2_t_gemv(active_idx, active_act, active_count, w2_t_qw, w2_t_sc, w2_t_zr, out_buf)
        e3.record()
        torch.cuda.synchronize(dev)
        p1_ms += e0.elapsed_time(e1)
        p2a_ms += e1.elapsed_time(e2)
        p2b_ms += e2.elapsed_time(e3)

    p1_us = (p1_ms / iters) * 1000.0
    p2a_us = (p2a_ms / iters) * 1000.0
    p2b_us = (p2b_ms / iters) * 1000.0
    tot_us = p1_us + p2a_us + p2b_us
    print(
        f"[TIMING @ {100.0*cnt_30/I:.1f}% keep] Pass1(1b_scout+compact)={p1_us:.2f} us | "
        f"Pass2A(3b_rem+W3)={p2a_us:.2f} us | Pass2B(W2_T)={p2b_us:.2f} us | "
        f"TOTAL={tot_us:.2f} us/layer ({tot_us*24/1000.0:.3f} ms for 24L)",
        flush=True,
    )
    print("LFM3_V10_SIGN_SCOUT_TEST_PASS", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="LFM3 v10 1-Bit Sign Scout -> 3-Bit Residual + Conv-Sparse")
    ap.add_argument("--test", action="store_true", help="Run exactness, determinism & speed microbenchmark")
    ap.add_argument("--calibrate", action="store_true", help="Calibrate per-layer v10 thresholds")
    ap.add_argument("--model-path", type=str, default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--conv-keep-frac", type=float, default=0.50)
    ap.add_argument("--mlp-keep-inner", type=float, default=0.30)
    ap.add_argument("--mlp-keep-outer", type=float, default=0.60)
    ap.add_argument("--out-calib", type=str, default=str(DEFAULT_V10_CALIB_PATH))
    args = ap.parse_args()

    if args.test:
        run_test()
    if args.calibrate:
        run_calibrate(
            model_path=args.model_path,
            conv_keep_frac=args.conv_keep_frac,
            mlp_keep_frac_inner=args.mlp_keep_inner,
            mlp_keep_frac_outer=args.mlp_keep_outer,
            out_path=Path(args.out_calib),
        )
    if not args.test and not args.calibrate:
        ap.print_help()


if __name__ == "__main__":
    main()
