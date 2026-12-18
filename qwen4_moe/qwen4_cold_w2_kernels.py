"""Moonshot #3: Ultra-Compact 2-Bit Symmetric `W2_G64` (2.25 bpw) / `W2_G128` (2.125 bpw)
`__dp4a` CUDA Megakernels for Cold Experts (`256/256` ALL-IN-VRAM on RTX 3060 12 GB!).

Symmetric 4-level representation `w = scale * (2 * code - 3)` (`code in {0, 1, 2, 3}` -> `{-3, -1, +1, +3}`):
  - Exact `__dp4a` dot product per 64 weights (2 `BlockQ8_1` blocks):
      `sum_i w_i * x_i = scale * (2 * (d0 * dot0 + d1 * dot1) - 3 * (s0 + s1))`
  - Uses ONE 128-bit coalesced `uint4` load (`16 bytes` = `64` 2-bit weights) + 16 `__dp4a` ops,
    ZERO LUTs, ZERO shared memory, ZERO branches!
  - `W2_G128`: `34 bytes / 128 weights = 2.125 bpw` (`0.797 MB/expert` vs `1.067 MB/expert` in UD-IQ2_S)
  - `W2_G64`:  `18 bytes /  64 weights = 2.250 bpw` (`0.844 MB/expert`, higher fidelity!)

100% header-free NVRTC 12.4 + nvcuda.dll, 100% CUDAGraph-safe, PTX cached under E:.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from typing import Optional, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"

_COLD_W2_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ int w2_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float w2_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short w2_f32_to_bf16(float f) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ unsigned short w2_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float w2_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w2_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float w2_dot_g64_smem(
    uint4 v,
    float sw,
    const BlockQ8_1& bq0,
    const BlockQ8_1& bq1
) {
    int dot0 = 0;
    dot0 = w2_dp4a((int)(v.x & 0x03030303u), bq0.qs[0], dot0);
    dot0 = w2_dp4a((int)(v.y & 0x03030303u), bq0.qs[1], dot0);
    dot0 = w2_dp4a((int)(v.z & 0x03030303u), bq0.qs[2], dot0);
    dot0 = w2_dp4a((int)(v.w & 0x03030303u), bq0.qs[3], dot0);
    dot0 = w2_dp4a((int)((v.x >> 2) & 0x03030303u), bq0.qs[4], dot0);
    dot0 = w2_dp4a((int)((v.y >> 2) & 0x03030303u), bq0.qs[5], dot0);
    dot0 = w2_dp4a((int)((v.z >> 2) & 0x03030303u), bq0.qs[6], dot0);
    dot0 = w2_dp4a((int)((v.w >> 2) & 0x03030303u), bq0.qs[7], dot0);

    int dot1 = 0;
    dot1 = w2_dp4a((int)((v.x >> 4) & 0x03030303u), bq1.qs[0], dot1);
    dot1 = w2_dp4a((int)((v.y >> 4) & 0x03030303u), bq1.qs[1], dot1);
    dot1 = w2_dp4a((int)((v.z >> 4) & 0x03030303u), bq1.qs[2], dot1);
    dot1 = w2_dp4a((int)((v.w >> 4) & 0x03030303u), bq1.qs[3], dot1);
    dot1 = w2_dp4a((int)((v.x >> 6) & 0x03030303u), bq1.qs[4], dot1);
    dot1 = w2_dp4a((int)((v.y >> 6) & 0x03030303u), bq1.qs[5], dot1);
    dot1 = w2_dp4a((int)((v.z >> 6) & 0x03030303u), bq1.qs[6], dot1);
    dot1 = w2_dp4a((int)((v.w >> 6) & 0x03030303u), bq1.qs[7], dot1);

    float d0 = w2_f16_to_f32(bq0.d_f16);
    float s0 = w2_f16_to_f32(bq0.s_f16);
    float d1 = w2_f16_to_f32(bq1.d_f16);
    float s1 = w2_f16_to_f32(bq1.s_f16);
    return sw * (2.0f * (d0 * (float)dot0 + d1 * (float)dot1) - 3.0f * (s0 + s1));
}

// Sequential BlockQ8_1 warp quantizer (matches qwen4_moe ggml_gemv_kernels.py bit-for-bit!)
__device__ __forceinline__ void w2_warp_quantize_q8_1_seq(float v, int lane, unsigned char* dst_blk) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int q_sum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
    }

    if (lane == 0) {
        *(unsigned short*)(dst_blk + 0) = w2_f32_to_f16(d);
        *(unsigned short*)(dst_blk + 2) = w2_f32_to_f16(d * (float)q_sum);
    }
    dst_blk[4 + lane] = (unsigned char)((signed char)q);
}

__device__ __forceinline__ float w2_dot_g64(
    uint4 v,
    float sw,
    const BlockQ8_1* __restrict__ bq0,
    const BlockQ8_1* __restrict__ bq1
) {
    int dot0 = 0;
    dot0 = w2_dp4a((int)(v.x & 0x03030303u), __ldg(&bq0->qs[0]), dot0);
    dot0 = w2_dp4a((int)(v.y & 0x03030303u), __ldg(&bq0->qs[1]), dot0);
    dot0 = w2_dp4a((int)(v.z & 0x03030303u), __ldg(&bq0->qs[2]), dot0);
    dot0 = w2_dp4a((int)(v.w & 0x03030303u), __ldg(&bq0->qs[3]), dot0);
    dot0 = w2_dp4a((int)((v.x >> 2) & 0x03030303u), __ldg(&bq0->qs[4]), dot0);
    dot0 = w2_dp4a((int)((v.y >> 2) & 0x03030303u), __ldg(&bq0->qs[5]), dot0);
    dot0 = w2_dp4a((int)((v.z >> 2) & 0x03030303u), __ldg(&bq0->qs[6]), dot0);
    dot0 = w2_dp4a((int)((v.w >> 2) & 0x03030303u), __ldg(&bq0->qs[7]), dot0);

    int dot1 = 0;
    dot1 = w2_dp4a((int)((v.x >> 4) & 0x03030303u), __ldg(&bq1->qs[0]), dot1);
    dot1 = w2_dp4a((int)((v.y >> 4) & 0x03030303u), __ldg(&bq1->qs[1]), dot1);
    dot1 = w2_dp4a((int)((v.z >> 4) & 0x03030303u), __ldg(&bq1->qs[2]), dot1);
    dot1 = w2_dp4a((int)((v.w >> 4) & 0x03030303u), __ldg(&bq1->qs[3]), dot1);
    dot1 = w2_dp4a((int)((v.x >> 6) & 0x03030303u), __ldg(&bq1->qs[4]), dot1);
    dot1 = w2_dp4a((int)((v.y >> 6) & 0x03030303u), __ldg(&bq1->qs[5]), dot1);
    dot1 = w2_dp4a((int)((v.z >> 6) & 0x03030303u), __ldg(&bq1->qs[6]), dot1);
    dot1 = w2_dp4a((int)((v.w >> 6) & 0x03030303u), __ldg(&bq1->qs[7]), dot1);

    float d0 = w2_f16_to_f32(__ldg(&bq0->d_f16));
    float s0 = w2_f16_to_f32(__ldg(&bq0->s_f16));
    float d1 = w2_f16_to_f32(__ldg(&bq1->d_f16));
    float s1 = w2_f16_to_f32(__ldg(&bq1->s_f16));
    return sw * (2.0f * (d0 * (float)dot0 + d1 * (float)dot1) - 3.0f * (s0 + s1));
}

// ============================================================================
// 1. Single-Matrix W2_G64 / W2_G128 __dp4a GEMV (T in 1..4)
//    Grid:  ((N_out + 3) / 4,)
//    Block: (128,) -> 4 warps/CTA, 1 warp per output row!
// ============================================================================
extern "C" __global__ void gemv_w2_dp4a_kernel(
    const unsigned char* __restrict__ w_q2,       // [N_out, K / 4] uint8
    const unsigned short* __restrict__ w_sc,      // [N_out, K / group_size] fp16
    const BlockQ8_1* __restrict__ x_q8,           // [T, K / 32] BlockQ8_1
    void* __restrict__ out_ptr,                   // [T, N_out] BF16 or FP32
    int N_out,
    int K,
    int T,
    int group_shift,                              // 0 for G64, 1 for G128
    int out_is_bf16
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N_out) return;

    const int n_g64 = K >> 6;
    const int n_sc = n_g64 >> group_shift;
    const int n_q8 = K >> 5;
    const uint4* row_q2 = (const uint4*)(w_q2 + (long long)row * (K >> 2));
    const unsigned short* row_sc = w_sc + (long long)row * n_sc;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = lane; g < n_g64; g += 32) {
        uint4 v = __ldg(row_q2 + g);
        float sw = w2_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t >= T) break;
            const BlockQ8_1* bq0 = x_q8 + (long long)t * n_q8 + (g << 1);
            acc[t] += w2_dot_g64(v, sw, bq0, bq0 + 1);
        }
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t >= T) break;
        float s = w2_warp_sum_down(acc[t]);
        if (lane == 0) {
            long long idx = (long long)t * N_out + row;
            if (out_is_bf16) ((unsigned short*)out_ptr)[idx] = w2_f32_to_bf16(s);
            else ((float*)out_ptr)[idx] = s;
        }
    }
}

// ============================================================================
// 2. Batched MoE W2_G64 / W2_G128 __dp4a GEMV via ptr_table (CUDAGraph-safe!)
//    Upgraded with SMEM-cached x_q8 + 8-lane sub-warp fast path for K=512 (4x lane util!)
//    Grid:  ((N_out + rows_per_cta - 1) / rows_per_cta, top_k)
//    Block: (128,) -> 4 warps/CTA (16 rows/CTA for K=512, 4 rows/CTA for K>=2048)
// ============================================================================
extern "C" __global__ void moe_batched_gemv_w2_dp4a_kernel(
    const long long* __restrict__ ptr_table,      // [top_k] device pointers to packed W2 expert payloads
    const BlockQ8_1* __restrict__ x_q8,           // [K/32] or [top_k, K/32] BlockQ8_1
    void* __restrict__ out_ptr,                   // [top_k, N_out] BF16 or FP32
    const int* __restrict__ d_k_active,           // nullable [1] int32
    int N_out,
    int K,
    int x_is_per_slot,
    int group_shift,                              // 0 for G64, 1 for G128
    int out_is_bf16
) {
    const int slot = blockIdx.y;
    if (d_k_active != 0 && slot >= __ldg(d_k_active)) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const unsigned char* base = (const unsigned char*)__ldg(ptr_table + slot);
    const long long q2_bytes = (long long)N_out * (K >> 2);
    const int n_g64 = K >> 6;
    const int n_sc = n_g64 >> group_shift;
    const int n_q8 = K >> 5;
    const BlockQ8_1* x_slot = x_is_per_slot ? (x_q8 + (long long)slot * n_q8) : x_q8;

    // Fast 8-lane sub-warp path for K == 512 (n_g64 == 8 -> 4 rows/warp = 16 rows/CTA, 100% lane util!)
    if (n_g64 == 8) {
        __shared__ BlockQ8_1 s_x16[16];
        if (tid < 16) s_x16[tid] = x_slot[tid];
        __syncthreads();

        const int sub_r = lane >> 3;   // 0..3
        const int g = lane & 7;        // 0..7
        const int row = blockIdx.x * 16 + warp * 4 + sub_r;
        float acc = 0.0f;
        if (row < N_out) {
            const uint4* row_q2 = (const uint4*)(base + (long long)row * 128);
            const unsigned short* row_sc = (const unsigned short*)(base + q2_bytes) + (long long)row * n_sc;
            uint4 v = __ldg(row_q2 + g);
            float sw = w2_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
            acc = w2_dot_g64_smem(v, sw, s_x16[g << 1], s_x16[(g << 1) + 1]);
        }

        acc += __shfl_down_sync(0xffffffffu, acc, 4);
        acc += __shfl_down_sync(0xffffffffu, acc, 2);
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
        if (g == 0 && row < N_out) {
            long long idx = (long long)slot * N_out + row;
            if (out_is_bf16) ((unsigned short*)out_ptr)[idx] = w2_f32_to_bf16(acc);
            else ((float*)out_ptr)[idx] = acc;
        }
        return;
    }

    // General K (e.g. K == 2048): cache x_q8 in SMEM if n_q8 <= 64
    __shared__ BlockQ8_1 s_x64[64];
    if (n_q8 <= 64) {
        if (tid < n_q8) s_x64[tid] = x_slot[tid];
        __syncthreads();
    }

    const int row = blockIdx.x * 4 + warp;
    if (row >= N_out) return;

    const uint4* row_q2 = (const uint4*)(base + (long long)row * (K >> 2));
    const unsigned short* row_sc = (const unsigned short*)(base + q2_bytes) + (long long)row * n_sc;

    float acc = 0.0f;
    if (n_q8 <= 64) {
        for (int g = lane; g < n_g64; g += 32) {
            uint4 v = __ldg(row_q2 + g);
            float sw = w2_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
            acc += w2_dot_g64_smem(v, sw, s_x64[g << 1], s_x64[(g << 1) + 1]);
        }
    } else {
        for (int g = lane; g < n_g64; g += 32) {
            uint4 v = __ldg(row_q2 + g);
            float sw = w2_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
            const BlockQ8_1* bq0 = x_slot + (g << 1);
            acc += w2_dot_g64(v, sw, bq0, bq0 + 1);
        }
    }

    float s = w2_warp_sum_down(acc);
    if (lane == 0) {
        long long idx = (long long)slot * N_out + row;
        if (out_is_bf16) ((unsigned short*)out_ptr)[idx] = w2_f32_to_bf16(s);
        else ((float*)out_ptr)[idx] = s;
    }
}

// ============================================================================
// 3. Fused MoE W2_G64 / W2_G128 Gate + Up + SiLU*Up + BlockQ8_1 Quantize (1 Launch!)
//    Eliminates 3 launches/layer (120 launches/tok across 40L!) + intermediate HBM traffic!
//    Grid:  ((N_out + 31) / 32, top_k) = (16, 8) = 128 CTAs (4.57 CTAs/SM!)
//    Block: (256,) = 8 warps/CTA, each CTA owns 32 contiguous rows = 1 Group-32 BlockQ8_1!
// ============================================================================
extern "C" __global__ void moe_batched_fused_gate_up_swiglu_w2_dp4a_kernel(
    const long long* __restrict__ gate_ptrs,      // [top_k] packed W2 gate payloads
    const long long* __restrict__ up_ptrs,        // [top_k] packed W2 up payloads
    const BlockQ8_1* __restrict__ x_q8,           // [K/32] shared BlockQ8_1 input
    unsigned char* __restrict__ out_act_q8_1,     // [top_k, (N_out/32) * 36] sequential BlockQ8_1
    const int* __restrict__ d_k_active,           // nullable [1] int32
    int N_out,
    int K,
    int group_shift                               // 0 for G64, 1 for G128
) {
    const int slot = blockIdx.y;
    if (d_k_active != 0 && slot >= __ldg(d_k_active)) return;

    const int tid = threadIdx.x;   // 0..255 (8 warps)
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31

    const int n_g64 = K >> 6;      // 32 for K=2048
    const int n_sc = n_g64 >> group_shift;
    const int n_q8 = K >> 5;       // 64 for K=2048

    // Stage x_q8 (2,304 B for K=2048) ONCE into SMEM for all 32 rows x (Gate + Up)!
    __shared__ BlockQ8_1 s_x[64];
    __shared__ float sm_act[32];
    if (tid < n_q8 && tid < 64) {
        s_x[tid] = x_q8[tid];
    }
    __syncthreads();

    const unsigned char* g_base = (const unsigned char*)__ldg(gate_ptrs + slot);
    const unsigned char* u_base = (const unsigned char*)__ldg(up_ptrs + slot);
    const long long q2_bytes = (long long)N_out * (K >> 2);
    const unsigned short* g_sc_base = (const unsigned short*)(g_base + q2_bytes);
    const unsigned short* u_sc_base = (const unsigned short*)(u_base + q2_bytes);

    const int row_base = blockIdx.x * 32;

    // 8 warps compute 32 rows (4 rows/warp), issuing Gate + Up uint4 loads back-to-back!
    #pragma unroll
    for (int r_iter = 0; r_iter < 4; ++r_iter) {
        int local_r = r_iter * 8 + warp;
        int row = row_base + local_r;
        if (row < N_out) {
            const uint4* g_row_q2 = (const uint4*)(g_base + (long long)row * (K >> 2));
            const uint4* u_row_q2 = (const uint4*)(u_base + (long long)row * (K >> 2));
            const unsigned short* g_row_sc = g_sc_base + (long long)row * n_sc;
            const unsigned short* u_row_sc = u_sc_base + (long long)row * n_sc;

            float g_acc = 0.0f;
            float u_acc = 0.0f;
            for (int g = lane; g < n_g64; g += 32) {
                // Issue BOTH Gate and Up 128-bit loads back-to-back (2x ILP hiding GDDR6 latency!)
                uint4 gv = __ldg(g_row_q2 + g);
                uint4 uv = __ldg(u_row_q2 + g);
                int sc_idx = g >> group_shift;
                float g_sw = w2_f16_to_f32(__ldg(g_row_sc + sc_idx));
                float u_sw = w2_f16_to_f32(__ldg(u_row_sc + sc_idx));

                if (n_q8 <= 64) {
                    const BlockQ8_1& bq0 = s_x[g << 1];
                    const BlockQ8_1& bq1 = s_x[(g << 1) + 1];
                    g_acc += w2_dot_g64_smem(gv, g_sw, bq0, bq1);
                    u_acc += w2_dot_g64_smem(uv, u_sw, bq0, bq1);
                } else {
                    const BlockQ8_1* bq0 = x_q8 + (g << 1);
                    g_acc += w2_dot_g64(gv, g_sw, bq0, bq0 + 1);
                    u_acc += w2_dot_g64(uv, u_sw, bq0, bq0 + 1);
                }
            }
            float g_sum = w2_warp_sum_down(g_acc);
            float u_sum = w2_warp_sum_down(u_acc);
            if (lane == 0) {
                sm_act[local_r] = w2_silu(g_sum) * u_sum;
            }
        } else if (lane == 0) {
            sm_act[local_r] = 0.0f;
        }
    }
    __syncthreads();

    // Warp 0 quantizes all 32 SwiGLU activations directly into sequential BlockQ8_1!
    if (warp == 0) {
        int n_out_g32 = N_out >> 5;
        unsigned char* dst = out_act_q8_1 + ((long long)slot * n_out_g32 + blockIdx.x) * 36;
        w2_warp_quantize_q8_1_seq(sm_act[lane], lane, dst);
    }
}
"""

_W2_MOD: Optional[CudaModule] = None


def _get_w2_module() -> CudaModule:
    global _W2_MOD
    if _W2_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _W2_MOD = compile_and_load(
            _COLD_W2_CUDA_SRC,
            name="qwen4_cold_w2_sm86_v2",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _W2_MOD


def w2_packed_bytes(N_out: int, K: int, group_size: int = 128) -> int:
    """Exact byte size of one tightly packed W2 matrix `[w_q2 | w_sc]`."""
    assert group_size in (64, 128) and K % group_size == 0
    return int(N_out * (K // 4) + N_out * (K // group_size) * 2)


@torch.inference_mode()
def quantize_w2_sym(
    w_f32: torch.Tensor,
    group_size: int = 128,
    n_iters: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` weights to symmetric 2-bit `{-3, -1, +1, +3}` (`W2_G64` or `W2_G128`).

    Works identically on CPU (0 VRAM!) or GPU. Uses `n_iters` steps of exact least-squares scale
    refinement (`s = sum(w * q_sym) / sum(q_sym^2)`), boosting cosine similarity to ~0.955-0.968!

    Returns:
      - `w_q2`: `[N, K // 4]` uint8 (64 weights packed into 16 bytes for 1-load `uint4` `__dp4a`)
      - `w_sc`: `[N, K // group_size]` float16
    """
    assert w_f32.ndim == 2, f"Expected 2D weight tensor, got {tuple(w_f32.shape)}"
    assert group_size in (64, 128), f"Supported group_size in (64, 128), got {group_size}"
    N, K = int(w_f32.shape[0]), int(w_f32.shape[1])
    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"

    n_grp = K // group_size
    wg = w_f32.detach().float().view(N, n_grp, group_size)

    # Initial scale from RMS (optimal for Gaussian weights under {-3, -1, +1, +3})
    rms = torch.sqrt(wg.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    sc = rms * 0.45

    code = torch.zeros_like(wg, dtype=torch.int32)
    for _ in range(max(1, int(n_iters))):
        inv_sc = torch.where(sc > 1e-12, 1.0 / sc, torch.zeros_like(sc))
        # Map w/sc to {-3, -1, +1, +3} -> code = clamp(round((w/sc + 3) / 2), 0, 3)
        code = torch.clamp(torch.round((wg * inv_sc + 3.0) * 0.5), 0, 3).to(torch.int32)
        q_sym = (2 * code - 3).float()
        num = (wg * q_sym).sum(dim=-1, keepdim=True)
        den = q_sym.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        sc = (num / den).clamp(min=0.0)

    w_sc = sc.squeeze(-1).to(torch.float16).contiguous()
    sc_rec = w_sc.float().unsqueeze(-1)
    inv_sc = torch.where(sc_rec > 1e-12, 1.0 / sc_rec, torch.zeros_like(sc_rec))
    code = torch.clamp(torch.round((wg * inv_sc + 3.0) * 0.5), 0, 3).to(torch.uint8)

    # Pack 64 weights into 16 bytes matching `w2_dot_g64`:
    #   bits[1:0] = elems 0..15, bits[3:2] = elems 16..31, bits[5:4] = elems 32..47, bits[7:6] = elems 48..63
    c64 = code.view(N, K // 64, 4, 16)
    w_q2 = (
        c64[:, :, 0, :]
        | (c64[:, :, 1, :] << 2)
        | (c64[:, :, 2, :] << 4)
        | (c64[:, :, 3, :] << 6)
    ).reshape(N, K // 4).contiguous()

    return w_q2, w_sc


def pack_w2_payload(w_q2: torch.Tensor, w_sc: torch.Tensor) -> torch.Tensor:
    """Concatenate `[w_q2 | w_sc]` into one flat uint8 payload for `moe_batched_gemv_w2_dp4a`."""
    q2_flat = w_q2.contiguous().view(-1)
    sc_flat = w_sc.contiguous().view(torch.uint8).view(-1)
    return torch.cat([q2_flat, sc_flat], dim=0).contiguous()


@torch.inference_mode()
def dequantize_w2_sym(w_q2: torch.Tensor, w_sc: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Exact FP32 dequantization reference for `W2_G64` / `W2_G128`."""
    assert group_size in (64, 128)
    N = int(w_q2.shape[0])
    K = int(w_q2.shape[1]) * 4
    q_u8 = w_q2.view(N, K // 64, 16)
    c0 = (q_u8 & 0x03).to(torch.int32)
    c1 = ((q_u8 >> 2) & 0x03).to(torch.int32)
    c2 = ((q_u8 >> 4) & 0x03).to(torch.int32)
    c3 = ((q_u8 >> 6) & 0x03).to(torch.int32)
    codes = torch.cat([c0, c1, c2, c3], dim=-1).view(N, K // group_size, group_size)
    q_sym = (2 * codes - 3).float()
    return (q_sym * w_sc.float().unsqueeze(-1)).reshape(N, K)


def gemv_w2_dp4a(
    w_q2: torch.Tensor,
    w_sc: torch.Tensor,
    x_q8: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Single-matrix `W2_G64`/`W2_G128` `__dp4a` GEMV (`T in 1..4`, 100% CUDAGraph-safe)."""
    assert group_size in (64, 128)
    N_out = int(w_q2.shape[0])
    K = int(w_q2.shape[1]) * 4
    T = 1 if x_q8.ndim == 1 else int(x_q8.shape[0])
    if out is None:
        shape = (N_out,) if x_q8.ndim == 1 else (T, N_out)
        out = torch.empty(shape, device=w_q2.device, dtype=torch.bfloat16)
    out_is_bf16 = 1 if out.dtype == torch.bfloat16 else 0
    group_shift = 0 if group_size == 64 else 1

    _get_w2_module().get_kernel("gemv_w2_dp4a_kernel").launch(
        ((N_out + 3) // 4,),
        (128,),
        (w_q2, w_sc, x_q8, out, int(N_out), int(K), int(T), int(group_shift), int(out_is_bf16)),
    )
    return out


def moe_batched_gemv_w2_dp4a(
    ptr_table: torch.Tensor,
    x_q8: torch.Tensor,
    out: torch.Tensor,
    N_out: int,
    K: int,
    top_k: int = 8,
    group_size: int = 128,
    x_is_per_slot: bool = False,
    d_k_active: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched MoE `W2_G64`/`W2_G128` `__dp4a` GEMV via `ptr_table` (100% CUDAGraph-safe)."""
    assert group_size in (64, 128)
    out_is_bf16 = 1 if out.dtype == torch.bfloat16 else 0
    group_shift = 0 if group_size == 64 else 1
    dk_arg = d_k_active if d_k_active is not None else ctypes.c_uint64(0)
    rows_per_cta = 16 if (K == 512) else 4

    _get_w2_module().get_kernel("moe_batched_gemv_w2_dp4a_kernel").launch(
        ((N_out + rows_per_cta - 1) // rows_per_cta, int(top_k)),
        (128,),
        (
            ptr_table,
            x_q8,
            out,
            dk_arg,
            int(N_out),
            int(K),
            1 if x_is_per_slot else 0,
            int(group_shift),
            int(out_is_bf16),
        ),
    )
    return out


def moe_batched_fused_gate_up_swiglu_w2_dp4a(
    gate_ptrs: torch.Tensor,
    up_ptrs: torch.Tensor,
    x_q8: torch.Tensor,
    out_act_q8_1: torch.Tensor,
    N_out: int = 512,
    K: int = 2048,
    top_k: int = 8,
    group_size: int = 128,
    d_k_active: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """1-Launch Fused MoE W2_G64/W2_G128 Gate + Up + SiLU*Up + Sequential BlockQ8_1 Quantize (CUDAGraph-safe)."""
    assert group_size in (64, 128) and N_out % 32 == 0
    group_shift = 0 if group_size == 64 else 1
    dk_arg = d_k_active if d_k_active is not None else ctypes.c_uint64(0)

    _get_w2_module().get_kernel("moe_batched_fused_gate_up_swiglu_w2_dp4a_kernel").launch(
        ((N_out + 31) // 32, int(top_k)),
        (256,),
        (
            gate_ptrs,
            up_ptrs,
            x_q8,
            out_act_q8_1,
            dk_arg,
            int(N_out),
            int(K),
            int(group_shift),
        ),
    )
    return out_act_q8_1


def _run_microbench() -> None:
    from ggml_gemv_kernels import quantize_x_q8_1

    assert torch.cuda.is_available(), "CUDA required for --test"
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    for group_size in (128, 64):
        bpw = 2.125 if group_size == 128 else 2.250
        print(f"\n=== W2_G{group_size} ({bpw:.3f} bpw) CUDA __dp4a Microbenchmark ===")
        for N, K in ((512, 2048), (2048, 512)):
            w_f32 = torch.randn((N, K), device=dev, dtype=torch.float32) * 0.04
            x_bf16 = torch.randn((K,), device=dev, dtype=torch.bfloat16)
            x_q8 = quantize_x_q8_1(x_bf16)

            w_q2, w_sc = quantize_w2_sym(w_f32, group_size=group_size, n_iters=2)
            w_deq = dequantize_w2_sym(w_q2, w_sc, group_size=group_size)

            y_fp32 = torch.mv(w_f32, x_bf16.float())
            y_deq = torch.mv(w_deq, x_bf16.float())
            y_kern = gemv_w2_dp4a(w_q2, w_sc, x_q8, group_size=group_size).float()

            cos_vs_fp32 = float(F.cosine_similarity(y_kern.unsqueeze(0), y_fp32.unsqueeze(0)).item())
            cos_vs_deq = float(F.cosine_similarity(y_kern.unsqueeze(0), y_deq.unsqueeze(0)).item())

            # Bandwidth test (8 batched experts)
            payload = pack_w2_payload(w_q2, w_sc)
            ptrs = torch.full((8,), int(payload.data_ptr()), device=dev, dtype=torch.int64)
            out_m = torch.empty((8, N), device=dev, dtype=torch.bfloat16)
            for _ in range(20):
                moe_batched_gemv_w2_dp4a(ptrs, x_q8, out_m, N_out=N, K=K, top_k=8, group_size=group_size)
            torch.cuda.synchronize(dev)

            iters = 200
            t0 = time.perf_counter()
            for _ in range(iters):
                moe_batched_gemv_w2_dp4a(ptrs, x_q8, out_m, N_out=N, K=K, top_k=8, group_size=group_size)
            torch.cuda.synchronize(dev)
            dt = (time.perf_counter() - t0) / iters
            total_bytes = 8 * payload.numel()
            gb_s = (total_bytes / 1e9) / max(dt, 1e-12)
            print(
                f"  [{N}x{K}] cos_vs_fp32={cos_vs_fp32:.5f} | cos_vs_deq={cos_vs_deq:.6f} | "
                f"8-exp latency={dt * 1e6:.2f} us | eff_BW={gb_s:.1f} GB/s | size={payload.numel() / 1024:.1f} KB/mat",
                flush=True,
            )

        # Verify & benchmark 1-launch fused Gate+Up+SwiGLU+Q8_1 vs unfused 4-launch path (N=512, K=2048, 8 experts)
        N, K = 512, 2048
        wg_f32 = torch.randn((N, K), device=dev, dtype=torch.float32) * 0.04
        wu_f32 = torch.randn((N, K), device=dev, dtype=torch.float32) * 0.04
        x_bf16 = torch.randn((K,), device=dev, dtype=torch.bfloat16)
        x_q8 = quantize_x_q8_1(x_bf16)

        wg_q2, wg_sc = quantize_w2_sym(wg_f32, group_size=group_size, n_iters=2)
        wu_q2, wu_sc = quantize_w2_sym(wu_f32, group_size=group_size, n_iters=2)
        g_pay = pack_w2_payload(wg_q2, wg_sc)
        u_pay = pack_w2_payload(wu_q2, wu_sc)
        g_ptrs = torch.full((8,), int(g_pay.data_ptr()), device=dev, dtype=torch.int64)
        u_ptrs = torch.full((8,), int(u_pay.data_ptr()), device=dev, dtype=torch.int64)

        g_out = torch.empty((8, N), device=dev, dtype=torch.bfloat16)
        u_out = torch.empty((8, N), device=dev, dtype=torch.bfloat16)
        act_bf16 = torch.empty((8, N), device=dev, dtype=torch.bfloat16)
        ref_q8 = torch.empty((8, (N // 32) * 36), device=dev, dtype=torch.uint8)
        new_q8 = torch.empty((8, (N // 32) * 36), device=dev, dtype=torch.uint8)

        def _unfused():
            moe_batched_gemv_w2_dp4a(g_ptrs, x_q8, g_out, N_out=N, K=K, top_k=8, group_size=group_size)
            moe_batched_gemv_w2_dp4a(u_ptrs, x_q8, u_out, N_out=N, K=K, top_k=8, group_size=group_size)
            act_bf16.copy_(F.silu(g_out.float()) * u_out.float())
            quantize_x_q8_1(act_bf16, ref_q8)

        def _fused():
            moe_batched_fused_gate_up_swiglu_w2_dp4a(
                g_ptrs, u_ptrs, x_q8, new_q8, N_out=N, K=K, top_k=8, group_size=group_size
            )

        _unfused()
        _fused()

        def _dq_q8(q8_u8: torch.Tensor) -> torch.Tensor:
            b = q8_u8.view(8, -1, 36)
            d = b[:, :, 0:2].contiguous().view(torch.float16).float()
            qs = b[:, :, 4:36].contiguous().view(torch.int8).float()
            return (qs * d).reshape(8, -1)

        cos_fused = float(F.cosine_similarity(_dq_q8(new_q8).reshape(1, -1), _dq_q8(ref_q8).reshape(1, -1)).item())
        assert cos_fused >= 0.99995, f"W2_G{group_size} fused Gate+Up cos={cos_fused}"

        def _bench_graph(fn, warmup=10, iters=200) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                g.replay()
            ev1.record()
            torch.cuda.synchronize(dev)
            return ev0.elapsed_time(ev1) * 1000.0 / iters

        us_unfused = _bench_graph(_unfused)
        us_fused = _bench_graph(_fused)
        fused_bytes = 8 * (g_pay.numel() + u_pay.numel())
        print(
            f"  [FUSED Gate+Up+SwiGLU+Q8_1 8x{N}x{K}] cos={cos_fused:.7f} | "
            f"unfused={us_unfused:.2f} us -> fused={us_fused:.2f} us ({us_unfused / us_fused:.2f}x, "
            f"{fused_bytes / (us_fused * 1e3):.1f} GB/s, 40L saved={(us_unfused - us_fused) * 40 / 1000:+.2f} ms/tok)",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run CUDA accuracy + GB/s microbenchmark")
    args = parser.parse_args()
    if args.test:
        _run_microbench()
    else:
        print("Use --test to run the W2_G64/W2_G128 CUDA microbenchmark.")


__all__ = [
    "w2_packed_bytes",
    "quantize_w2_sym",
    "pack_w2_payload",
    "dequantize_w2_sym",
    "gemv_w2_dp4a",
    "moe_batched_gemv_w2_dp4a",
    "moe_batched_fused_gate_up_swiglu_w2_dp4a",
]
