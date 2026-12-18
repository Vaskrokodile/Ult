"""Wave 25 W2_G128 / W2_G64 v3 Ultra-Fast CUDA `__dp4a` Megakernels for RTX 3060 (sm_86).

Upgrades over `qwen4_cold_w2_kernels.py` (v2):
  1. **Pre-Scaled SMEM `BlockQ8_1_Pre` (`d2 = 2*d`, `neg_s3 = -3*s`, `qs[8]`)**:
     - Converts FP16 `(d, s)` -> pre-scaled FP32 `(2*d, -3*s)` ONCE during CTA SMEM staging!
     - Eliminates `4x cvt.f32.f16` + `2x mul` + `2x add` per 64-weight dot product in the inner loop
       while keeping ZERO extra register pressure (vs register-cached `x_q8`).
     - Replaces `2.0f * (d0*dot0 + d1*dot1) - 3.0f * (s0 + s1)` with 2 fused `fmaf` + 1 `mul`!
  2. **`__launch_bounds__` Occupancy-Locked sm_86 Scheduling**:
     - `moe_batched_fused_gate_up_swiglu_w2_v3_kernel`: `__launch_bounds__(256, 4)` (1024 threads/SM,
       zero register spills, back-to-back Gate + Up `uint4` `LDG.E.128` loads + 1-cycle `__dp4a`).
     - `moe_batched_gemv_w2_v3_kernel`: `__launch_bounds__(128, 8)` (1024 threads/SM, 16 rows/CTA
       8-lane sub-warp fast path for `K == 512`, `uint4` `LDG.E.128` + 1-cycle `__dp4a`).

100% header-free NVRTC 12.4 + nvcuda.dll, 100% CUDAGraph-safe, PTX cached under E:.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from typing import Optional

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
from qwen4_cold_w2_kernels import (  # noqa: E402
    dequantize_w2_sym,
    moe_batched_fused_gate_up_swiglu_w2_dp4a,
    moe_batched_gemv_w2_dp4a,
    pack_w2_payload,
    quantize_w2_sym,
    w2_packed_bytes,
)

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"

_W2_V3_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

// Pre-scaled SMEM block (40 bytes = 10 ints, ZERO FP16->FP32 converts in inner loop!)
struct __align__(4) BlockQ8_1_Pre {
    float d2;
    float neg_s3;
    int qs[8];
};

__device__ __forceinline__ int w2v3_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float w2v3_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short w2v3_f32_to_bf16(float f) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ unsigned short w2v3_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float w2v3_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w2v3_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void w2v3_stage_q8_pre(
    const BlockQ8_1& src,
    BlockQ8_1_Pre& dst
) {
    dst.d2 = 2.0f * w2v3_f16_to_f32(__ldg(&src.d_f16));
    dst.neg_s3 = -3.0f * w2v3_f16_to_f32(__ldg(&src.s_f16));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst.qs[i] = __ldg(&src.qs[i]);
    }
}

__device__ __forceinline__ float w2v3_dot_g64_pre(
    uint4 v,
    float sw,
    const BlockQ8_1_Pre& bq0,
    const BlockQ8_1_Pre& bq1
) {
    int dot0 = 0;
    dot0 = w2v3_dp4a((int)(v.x & 0x03030303u), bq0.qs[0], dot0);
    dot0 = w2v3_dp4a((int)(v.y & 0x03030303u), bq0.qs[1], dot0);
    dot0 = w2v3_dp4a((int)(v.z & 0x03030303u), bq0.qs[2], dot0);
    dot0 = w2v3_dp4a((int)(v.w & 0x03030303u), bq0.qs[3], dot0);
    dot0 = w2v3_dp4a((int)((v.x >> 2) & 0x03030303u), bq0.qs[4], dot0);
    dot0 = w2v3_dp4a((int)((v.y >> 2) & 0x03030303u), bq0.qs[5], dot0);
    dot0 = w2v3_dp4a((int)((v.z >> 2) & 0x03030303u), bq0.qs[6], dot0);
    dot0 = w2v3_dp4a((int)((v.w >> 2) & 0x03030303u), bq0.qs[7], dot0);

    int dot1 = 0;
    dot1 = w2v3_dp4a((int)((v.x >> 4) & 0x03030303u), bq1.qs[0], dot1);
    dot1 = w2v3_dp4a((int)((v.y >> 4) & 0x03030303u), bq1.qs[1], dot1);
    dot1 = w2v3_dp4a((int)((v.z >> 4) & 0x03030303u), bq1.qs[2], dot1);
    dot1 = w2v3_dp4a((int)((v.w >> 4) & 0x03030303u), bq1.qs[3], dot1);
    dot1 = w2v3_dp4a((int)((v.x >> 6) & 0x03030303u), bq1.qs[4], dot1);
    dot1 = w2v3_dp4a((int)((v.y >> 6) & 0x03030303u), bq1.qs[5], dot1);
    dot1 = w2v3_dp4a((int)((v.z >> 6) & 0x03030303u), bq1.qs[6], dot1);
    dot1 = w2v3_dp4a((int)((v.w >> 6) & 0x03030303u), bq1.qs[7], dot1);

    float s = bq0.neg_s3 + bq1.neg_s3;
    return sw * fmaf(bq0.d2, (float)dot0, fmaf(bq1.d2, (float)dot1, s));
}

__device__ __forceinline__ float w2v3_dot_g64_gmem(
    uint4 v,
    float sw,
    const BlockQ8_1* __restrict__ bq0,
    const BlockQ8_1* __restrict__ bq1
) {
    int dot0 = 0;
    dot0 = w2v3_dp4a((int)(v.x & 0x03030303u), __ldg(&bq0->qs[0]), dot0);
    dot0 = w2v3_dp4a((int)(v.y & 0x03030303u), __ldg(&bq0->qs[1]), dot0);
    dot0 = w2v3_dp4a((int)(v.z & 0x03030303u), __ldg(&bq0->qs[2]), dot0);
    dot0 = w2v3_dp4a((int)(v.w & 0x03030303u), __ldg(&bq0->qs[3]), dot0);
    dot0 = w2v3_dp4a((int)((v.x >> 2) & 0x03030303u), __ldg(&bq0->qs[4]), dot0);
    dot0 = w2v3_dp4a((int)((v.y >> 2) & 0x03030303u), __ldg(&bq0->qs[5]), dot0);
    dot0 = w2v3_dp4a((int)((v.z >> 2) & 0x03030303u), __ldg(&bq0->qs[6]), dot0);
    dot0 = w2v3_dp4a((int)((v.w >> 2) & 0x03030303u), __ldg(&bq0->qs[7]), dot0);

    int dot1 = 0;
    dot1 = w2v3_dp4a((int)((v.x >> 4) & 0x03030303u), __ldg(&bq1->qs[0]), dot1);
    dot1 = w2v3_dp4a((int)((v.y >> 4) & 0x03030303u), __ldg(&bq1->qs[1]), dot1);
    dot1 = w2v3_dp4a((int)((v.z >> 4) & 0x03030303u), __ldg(&bq1->qs[2]), dot1);
    dot1 = w2v3_dp4a((int)((v.w >> 4) & 0x03030303u), __ldg(&bq1->qs[3]), dot1);
    dot1 = w2v3_dp4a((int)((v.x >> 6) & 0x03030303u), __ldg(&bq1->qs[4]), dot1);
    dot1 = w2v3_dp4a((int)((v.y >> 6) & 0x03030303u), __ldg(&bq1->qs[5]), dot1);
    dot1 = w2v3_dp4a((int)((v.z >> 6) & 0x03030303u), __ldg(&bq1->qs[6]), dot1);
    dot1 = w2v3_dp4a((int)((v.w >> 6) & 0x03030303u), __ldg(&bq1->qs[7]), dot1);

    float d0 = w2v3_f16_to_f32(__ldg(&bq0->d_f16));
    float s0 = w2v3_f16_to_f32(__ldg(&bq0->s_f16));
    float d1 = w2v3_f16_to_f32(__ldg(&bq1->d_f16));
    float s1 = w2v3_f16_to_f32(__ldg(&bq1->s_f16));
    return sw * (2.0f * (d0 * (float)dot0 + d1 * (float)dot1) - 3.0f * (s0 + s1));
}

__device__ __forceinline__ void w2v3_warp_quantize_q8_1_seq(float v, int lane, unsigned char* dst_blk) {
    if (!isfinite(v)) v = 0.0f;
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
        *(unsigned short*)(dst_blk + 0) = w2v3_f32_to_f16(d);
        *(unsigned short*)(dst_blk + 2) = w2v3_f32_to_f16(d * (float)q_sum);
    }
    dst_blk[4 + lane] = (unsigned char)((signed char)q);
}

// ============================================================================
// 1. W2_G64 / W2_G128 v3 Fused Gate + Up + SwiGLU + BlockQ8_1 (1 Launch!)
//    Grid:  ((N_out + 31) / 32, top_k) = (16, 8)
//    Block: (256,) = 8 warps/CTA, occupancy-locked __launch_bounds__(256, 4)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void moe_batched_fused_gate_up_swiglu_w2_v3_kernel(
    const long long* __restrict__ gate_ptrs,      // [top_k]
    const long long* __restrict__ up_ptrs,        // [top_k]
    const BlockQ8_1* __restrict__ x_q8,           // [K/32]
    unsigned char* __restrict__ out_act_q8_1,     // [top_k, (N_out/32) * 36]
    const int* __restrict__ d_k_active,           // nullable [1] int32
    int N_out,
    int K,
    int group_shift                               // 0 for G64, 1 for G128
) {
    const int slot = blockIdx.y;
    if (d_k_active != 0 && slot >= __ldg(d_k_active)) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_g64 = K >> 6;
    const int n_sc = n_g64 >> group_shift;
    const int n_q8 = K >> 5;

    __shared__ BlockQ8_1_Pre s_x[64];
    __shared__ float sm_act[32];
    if (tid < n_q8 && tid < 64) {
        w2v3_stage_q8_pre(x_q8[tid], s_x[tid]);
    }
    __syncthreads();

    const unsigned char* g_base = (const unsigned char*)__ldg(gate_ptrs + slot);
    const unsigned char* u_base = (const unsigned char*)__ldg(up_ptrs + slot);
    const long long q2_bytes = (long long)N_out * (K >> 2);
    const unsigned short* g_sc_base = (const unsigned short*)(g_base + q2_bytes);
    const unsigned short* u_sc_base = (const unsigned short*)(u_base + q2_bytes);

    const int row_base = blockIdx.x * 32;

    if (n_g64 == 32) {
        // Specialized K == 2048 fast path: 1 iteration per lane, zero loop overhead!
        const int sc_idx = lane >> group_shift;
        const BlockQ8_1_Pre& bq0 = s_x[lane << 1];
        const BlockQ8_1_Pre& bq1 = s_x[(lane << 1) + 1];

        #pragma unroll
        for (int r_iter = 0; r_iter < 4; ++r_iter) {
            int local_r = r_iter * 8 + warp;
            int row = row_base + local_r;
            if (row < N_out) {
                const uint4* g_row_q2 = ((const uint4*)g_base) + (long long)row * 32;
                const uint4* u_row_q2 = ((const uint4*)u_base) + (long long)row * 32;
                uint4 gv = __ldg(g_row_q2 + lane);
                uint4 uv = __ldg(u_row_q2 + lane);
                float g_sw = w2v3_f16_to_f32(__ldg(g_sc_base + (long long)row * n_sc + sc_idx));
                float u_sw = w2v3_f16_to_f32(__ldg(u_sc_base + (long long)row * n_sc + sc_idx));

                float g_sum = w2v3_warp_sum_down(w2v3_dot_g64_pre(gv, g_sw, bq0, bq1));
                float u_sum = w2v3_warp_sum_down(w2v3_dot_g64_pre(uv, u_sw, bq0, bq1));
                if (lane == 0) sm_act[local_r] = w2v3_silu(g_sum) * u_sum;
            } else if (lane == 0) {
                sm_act[local_r] = 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int r_iter = 0; r_iter < 4; ++r_iter) {
            int local_r = r_iter * 8 + warp;
            int row = row_base + local_r;
            if (row < N_out) {
                const uint4* g_row_q2 = (const uint4*)(g_base + (long long)row * (K >> 2));
                const uint4* u_row_q2 = (const uint4*)(u_base + (long long)row * (K >> 2));
                const unsigned short* g_row_sc = g_sc_base + (long long)row * n_sc;
                const unsigned short* u_row_sc = u_sc_base + (long long)row * n_sc;
                float g_acc = 0.0f, u_acc = 0.0f;
                for (int g = lane; g < n_g64; g += 32) {
                    uint4 gv = __ldg(g_row_q2 + g);
                    uint4 uv = __ldg(u_row_q2 + g);
                    int sc_idx = g >> group_shift;
                    float g_sw = w2v3_f16_to_f32(__ldg(g_row_sc + sc_idx));
                    float u_sw = w2v3_f16_to_f32(__ldg(u_row_sc + sc_idx));
                    if (n_q8 <= 64) {
                        g_acc += w2v3_dot_g64_pre(gv, g_sw, s_x[g << 1], s_x[(g << 1) + 1]);
                        u_acc += w2v3_dot_g64_pre(uv, u_sw, s_x[g << 1], s_x[(g << 1) + 1]);
                    } else {
                        const BlockQ8_1* bq0 = x_q8 + (g << 1);
                        g_acc += w2v3_dot_g64_gmem(gv, g_sw, bq0, bq0 + 1);
                        u_acc += w2v3_dot_g64_gmem(uv, u_sw, bq0, bq0 + 1);
                    }
                }
                float g_sum = w2v3_warp_sum_down(g_acc);
                float u_sum = w2v3_warp_sum_down(u_acc);
                if (lane == 0) sm_act[local_r] = w2v3_silu(g_sum) * u_sum;
            } else if (lane == 0) {
                sm_act[local_r] = 0.0f;
            }
        }
    }

    __syncthreads();
    if (warp == 0) {
        int n_out_g32 = N_out >> 5;
        unsigned char* dst = out_act_q8_1 + ((long long)slot * n_out_g32 + blockIdx.x) * 36;
        w2v3_warp_quantize_q8_1_seq(sm_act[lane], lane, dst);
    }
}

// ============================================================================
// 2. W2_G64 / W2_G128 v3 Batched MoE GEMV (Down K == 512 Fast Path!)
//    Grid:  ((N_out + 15) / 16, top_k) for K == 512, ((N_out + 3) / 4, top_k) otherwise
//    Block: (128,), occupancy-locked __launch_bounds__(128, 8)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8)
void moe_batched_gemv_w2_v3_kernel(
    const long long* __restrict__ ptr_table,      // [top_k]
    const BlockQ8_1* __restrict__ x_q8,           // [K/32] or [top_k, K/32]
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

    if (n_g64 == 8) {
        __shared__ BlockQ8_1_Pre s_x16[16];
        if (tid < 16) {
            w2v3_stage_q8_pre(x_slot[tid], s_x16[tid]);
        }
        __syncthreads();

        const int sub_r = lane >> 3;   // 0..3
        const int g = lane & 7;        // 0..7
        const int row = blockIdx.x * 16 + warp * 4 + sub_r;
        if (row >= N_out) return;

        const uint4* row_q2 = ((const uint4*)base) + (long long)row * 8;
        const unsigned short* row_sc = (const unsigned short*)(base + q2_bytes) + (long long)row * n_sc;

        uint4 v = __ldg(row_q2 + g);
        float sw = w2v3_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
        float acc = w2v3_dot_g64_pre(v, sw, s_x16[g << 1], s_x16[(g << 1) + 1]);

        acc += __shfl_down_sync(0xffffffffu, acc, 4);
        acc += __shfl_down_sync(0xffffffffu, acc, 2);
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
        if (g == 0) {
            long long idx = (long long)slot * N_out + row;
            if (out_is_bf16) ((unsigned short*)out_ptr)[idx] = w2v3_f32_to_bf16(acc);
            else ((float*)out_ptr)[idx] = acc;
        }
        return;
    }

    __shared__ BlockQ8_1_Pre s_x64[64];
    if (n_q8 <= 64) {
        if (tid < n_q8) w2v3_stage_q8_pre(x_slot[tid], s_x64[tid]);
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
            float sw = w2v3_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
            acc += w2v3_dot_g64_pre(v, sw, s_x64[g << 1], s_x64[(g << 1) + 1]);
        }
    } else {
        for (int g = lane; g < n_g64; g += 32) {
            uint4 v = __ldg(row_q2 + g);
            float sw = w2v3_f16_to_f32(__ldg(row_sc + (g >> group_shift)));
            const BlockQ8_1* bq0 = x_slot + (g << 1);
            acc += w2v3_dot_g64_gmem(v, sw, bq0, bq0 + 1);
        }
    }

    float s = w2v3_warp_sum_down(acc);
    if (lane == 0) {
        long long idx = (long long)slot * N_out + row;
        if (out_is_bf16) ((unsigned short*)out_ptr)[idx] = w2v3_f32_to_bf16(s);
        else ((float*)out_ptr)[idx] = s;
    }
}
"""

_W2_V3_MOD: Optional[CudaModule] = None


def _get_w2_v3_module() -> CudaModule:
    global _W2_V3_MOD
    if _W2_V3_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _W2_V3_MOD = compile_and_load(
            _W2_V3_CUDA_SRC,
            name="qwen4_cold_w2_sm86_v3d",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _W2_V3_MOD


def moe_batched_fused_gate_up_swiglu_w2_v3(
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
    """W2_G128/W2_G64 v3 1-Launch Fused Gate+Up+SwiGLU+BlockQ8_1 (Pre-Scaled SMEM + __launch_bounds__)."""
    assert group_size in (64, 128) and N_out % 32 == 0
    group_shift = 0 if group_size == 64 else 1
    dk_arg = d_k_active if d_k_active is not None else ctypes.c_uint64(0)

    _get_w2_v3_module().get_kernel("moe_batched_fused_gate_up_swiglu_w2_v3_kernel").launch(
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


def moe_batched_gemv_w2_v3(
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
    """W2_G128/W2_G64 v3 Batched MoE GEMV (Pre-Scaled SMEM + __launch_bounds__ + 16 rows/CTA for K=512)."""
    assert group_size in (64, 128)
    out_is_bf16 = 1 if out.dtype == torch.bfloat16 else 0
    group_shift = 0 if group_size == 64 else 1
    dk_arg = d_k_active if d_k_active is not None else ctypes.c_uint64(0)
    rows_per_cta = 16 if (K == 512) else 4

    _get_w2_v3_module().get_kernel("moe_batched_gemv_w2_v3_kernel").launch(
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


def unit_test_and_bench_w2_v3() -> dict:
    """Unit-test W2_G128 v3 vs v2 (`cos > 0.9999`) + Cold-GDDR6 CUDAGraph microbenchmark on RTX 3060."""
    from ggml_gemv_kernels import quantize_x_q8_1

    assert torch.cuda.is_available(), "CUDA required!"
    dev = torch.device("cuda:0")
    torch.manual_seed(2026)

    group_size = 128
    top_k = 8
    N_ff, K_emb = 512, 2048
    n_pool = 32  # 32 distinct experts (~26.7 MB >> 3 MB L2 cache -> true GDDR6 bandwidth!)

    stride = w2_packed_bytes(N_ff, K_emb, group_size)
    wg_pool = torch.randint(0, 256, (n_pool, stride), device=dev, dtype=torch.uint8)
    wu_pool = torch.randint(0, 256, (n_pool, stride), device=dev, dtype=torch.uint8)
    wd_pool = torch.randint(0, 256, (n_pool, stride), device=dev, dtype=torch.uint8)

    # Put real quantized weights into slots 0..7 for exact numerical unit test
    for s in range(top_k):
        wg_q2, wg_sc = quantize_w2_sym(torch.randn((N_ff, K_emb), device=dev) * 0.04, group_size=group_size, n_iters=1)
        wu_q2, wu_sc = quantize_w2_sym(torch.randn((N_ff, K_emb), device=dev) * 0.04, group_size=group_size, n_iters=1)
        wd_q2, wd_sc = quantize_w2_sym(torch.randn((K_emb, N_ff), device=dev) * 0.04, group_size=group_size, n_iters=1)
        wg_pool[s].copy_(pack_w2_payload(wg_q2, wg_sc))
        wu_pool[s].copy_(pack_w2_payload(wu_q2, wu_sc))
        wd_pool[s].copy_(pack_w2_payload(wd_q2, wd_sc))

    g_base, u_base, d_base = int(wg_pool.data_ptr()), int(wu_pool.data_ptr()), int(wd_pool.data_ptr())
    g_ptrs_list = [torch.tensor([g_base + ((b * top_k + i) % n_pool) * stride for i in range(top_k)], device=dev, dtype=torch.int64) for b in range(4)]
    u_ptrs_list = [torch.tensor([u_base + ((b * top_k + i) % n_pool) * stride for i in range(top_k)], device=dev, dtype=torch.int64) for b in range(4)]
    d_ptrs_list = [torch.tensor([d_base + ((b * top_k + i) % n_pool) * stride for i in range(top_k)], device=dev, dtype=torch.int64) for b in range(4)]

    x_bf16 = torch.randn((K_emb,), device=dev, dtype=torch.bfloat16)
    x_q8 = quantize_x_q8_1(x_bf16)

    act_v2 = torch.empty((top_k, (N_ff // 32) * 36), device=dev, dtype=torch.uint8)
    act_v3 = torch.empty_like(act_v2)
    down_v2 = torch.empty((top_k, K_emb), device=dev, dtype=torch.bfloat16)
    down_v3 = torch.empty_like(down_v2)

    d_k_full = torch.tensor([top_k], device=dev, dtype=torch.int32)
    moe_batched_fused_gate_up_swiglu_w2_dp4a(g_ptrs_list[0], u_ptrs_list[0], x_q8, act_v2, N_ff, K_emb, top_k, group_size, d_k_full)
    moe_batched_fused_gate_up_swiglu_w2_v3(g_ptrs_list[0], u_ptrs_list[0], x_q8, act_v3, N_ff, K_emb, top_k, group_size, d_k_full)

    moe_batched_gemv_w2_dp4a(d_ptrs_list[0], act_v2, down_v2, K_emb, N_ff, top_k, group_size, x_is_per_slot=True, d_k_active=d_k_full)
    moe_batched_gemv_w2_v3(d_ptrs_list[0], act_v3, down_v3, K_emb, N_ff, top_k, group_size, x_is_per_slot=True, d_k_active=d_k_full)
    torch.cuda.synchronize(dev)

    def _dq_q8(q8_u8: torch.Tensor) -> torch.Tensor:
        b = q8_u8.view(top_k, -1, 36)
        d = b[:, :, 0:2].contiguous().view(torch.float16).float()
        qs = b[:, :, 4:36].contiguous().view(torch.int8).float()
        return (qs * d).reshape(1, -1)

    cos_gu = float(F.cosine_similarity(_dq_q8(act_v3), _dq_q8(act_v2)).item())
    cos_dn = float(F.cosine_similarity(down_v3.float().reshape(1, -1), down_v2.float().reshape(1, -1)).item())
    max_abs_dn = float((down_v3.float() - down_v2.float()).abs().max().item())

    print(
        f"[W2_G128 v3 vs v2 Unit Test] Gate+Up+SwiGLU+Q8_1 cos={cos_gu:.7f} | "
        f"Down cos={cos_dn:.7f} | Down max_abs={max_abs_dn:.6f}",
        flush=True,
    )
    assert cos_gu > 0.9999, f"Gate+Up v3 vs v2 cos failed: {cos_gu}"
    assert cos_dn > 0.9999, f"Down v3 vs v2 cos failed: {cos_dn}"

    # Warm up GPU boost clocks (P0) before timing!
    _wm_a = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
    for _ in range(30):
        _ = torch.mm(_wm_a, _wm_a)
    torch.cuda.synchronize(dev)
    del _wm_a

    def _bench_4batch(fn_b, warmup=10, iters=120) -> float:
        for _ in range(warmup):
            for b in range(4):
                fn_b(b)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for b in range(4):
                fn_b(b)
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
        return ev0.elapsed_time(ev1) * 1000.0 / (iters * 4)

    perf = {}
    for k_act in (2, 4, 8):
        dk = torch.tensor([k_act], device=dev, dtype=torch.int32)
        gu_v2 = _bench_4batch(lambda b: moe_batched_fused_gate_up_swiglu_w2_dp4a(g_ptrs_list[b], u_ptrs_list[b], x_q8, act_v2, N_ff, K_emb, top_k, group_size, dk))
        gu_v3 = _bench_4batch(lambda b: moe_batched_fused_gate_up_swiglu_w2_v3(g_ptrs_list[b], u_ptrs_list[b], x_q8, act_v3, N_ff, K_emb, top_k, group_size, dk))
        dn_v2 = _bench_4batch(lambda b: moe_batched_gemv_w2_dp4a(d_ptrs_list[b], act_v2, down_v2, K_emb, N_ff, top_k, group_size, True, dk))
        dn_v3 = _bench_4batch(lambda b: moe_batched_gemv_w2_v3(d_ptrs_list[b], act_v3, down_v3, K_emb, N_ff, top_k, group_size, True, dk))
        tot_bytes = k_act * 3 * stride
        bw_v3 = tot_bytes / ((gu_v3 + dn_v3) * 1e3)
        print(
            f"  [Cold-GDDR6 k={k_act}] Gate+Up: v2={gu_v2:.2f} us -> v3={gu_v3:.2f} us ({gu_v2/gu_v3:.2f}x) | "
            f"Down: v2={dn_v2:.2f} us -> v3={dn_v3:.2f} us ({dn_v2/dn_v3:.2f}x) | "
            f"Total v3={gu_v3+dn_v3:.2f} us ({bw_v3:.1f} GB/s)",
            flush=True,
        )
        perf[f"k{k_act}"] = {
            "gu_v2_us": round(gu_v2, 2),
            "gu_v3_us": round(gu_v3, 2),
            "dn_v2_us": round(dn_v2, 2),
            "dn_v3_us": round(dn_v3, 2),
            "total_v3_us": round(gu_v3 + dn_v3, 2),
            "eff_bw_gb_s": round(bw_v3, 1),
        }

    return {
        "cos_gate_up_v3_vs_v2": round(cos_gu, 7),
        "cos_down_v3_vs_v2": round(cos_dn, 7),
        "max_abs_down": round(max_abs_dn, 6),
        "perf": perf,
        "passed": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run W2_G128 v3 unit test & microbenchmark under gpu_lock")
    args = parser.parse_args()
    if args.test:
        from gpu_lock import gpu_lock
        with gpu_lock("decode-kernel-god-w2v3-test"):
            unit_test_and_bench_w2_v3()
    else:
        print("Use --test to run W2_G128 v3 unit test & microbenchmark.")


__all__ = [
    "w2_packed_bytes",
    "quantize_w2_sym",
    "pack_w2_payload",
    "dequantize_w2_sym",
    "moe_batched_fused_gate_up_swiglu_w2_v3",
    "moe_batched_gemv_w2_v3",
    "unit_test_and_bench_w2_v3",
]
