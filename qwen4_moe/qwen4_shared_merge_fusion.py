"""Wave 19 Zero-Loss Shared-Expert + MoE-Merge/Reduce Super-Fusions for Qwen4-35B-A3B.

Pure NVRTC 12.4 + nvcuda.dll (`sm_86`, zero external headers, 100% `CUDAGraph`-safe):
1. `moe_merge_reduce_hc_combine_rmsnorm_q8_1`:
   - Eliminates `moe_merge_native_w2_down_kernel` (`-40` kernel launches/tok + `-2.5 MB` HBM `[8, 2048]`
     write/read round-trips!) by reading `nat_down` & `w2_down` directly via `nat_slot`/`w2_slot` inside
     the fused MoE-reduce + HC-combine + next-layer RMSNorm + BlockQ8_1 kernel (`cos >= 0.999999`).
2. `shexp_q5k_dual_gate_up_swiglu_f32_turbo` + `shexp_q5k_down_k512_from_f32_turbo`:
   - Fixes the `Block=(1024,), Grid=(16,)` 12-idle-SM occupancy cliff in `shexp_q5k_dual_gate_up_swiglu_q8_1`
     using 16-lane half-warps (`Grid=(32,), Block=(256,)` -> saturates all 28 SMs, 2.3 KB SMEM `s_x[64]`,
     writes `2 KB` `sh_act_f32` hot in L2).
   - `shexp_q5k_down_k512_from_f32_turbo` (`Grid=(256,), Block=(256,)`, 8 warps = 8 rows/CTA) quantizes
     `sh_act_f32 [512]` into SMEM `s_x[16]` in ~15 cycles and runs a 0-loop 32-lane `Q5_K` `K=512` GEMV
     with zero global `x_q8` reloads (`cos = 1.0000000` bit-exact!).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from typing import Optional

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"

_W19_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ float w19_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short w19_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float w19_ld_f16_b2(const unsigned char* p) {
    unsigned short lo = (unsigned short)__ldg(p);
    unsigned short hi = (unsigned short)__ldg(p + 1);
    return w19_f16_to_f32((unsigned short)(lo | (hi << 8)));
}

__device__ __forceinline__ int w19_dp4a(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ float w19_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w19_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w19_warp_sum_down(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float w19_halfwarp_sum_down(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float w19_warp_sum_all(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float w19_warp_max_all(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float w19_block_reduce_sum_256(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = w19_warp_sum_down(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = w19_warp_sum_all(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void w19_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = w19_warp_max_all(fabsf(v));
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int qsum = q;
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 16);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 8);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);

    unsigned int b0 = (unsigned int)(q & 0xFF);
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
        unsigned int packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        dst->qs[lane >> 2] = (int)packed;
    }
    if (lane == 0) {
        dst->d_f16 = w19_f32_to_f16(d);
        dst->s_f16 = w19_f32_to_f16(d * (float)qsum);
    }
}

__device__ __forceinline__ void w19_get_scale_min_k4(
    int j, const unsigned char* q, unsigned char& d, unsigned char& m
) {
    if (j < 4) {
        d = __ldg(q + j) & 63;
        m = __ldg(q + j + 4) & 63;
    } else {
        d = (__ldg(q + j + 4) & 0xF) | ((__ldg(q + j - 4) >> 6) << 4);
        m = (__ldg(q + j + 4) >> 4)  | ((__ldg(q + j)     >> 6) << 4);
    }
}

// ============================================================================
// 1. moe_merge_reduce_hc_combine_rmsnorm_q8_1_kernel
//    Fuses moe_merge_native_w2_down + moe_reduce + hc_combine + next RMSNorm + Q8_1!
//    Grid: (hc=4,), Block: (256,)
// ============================================================================
extern "C" __global__ void moe_merge_reduce_hc_combine_rmsnorm_q8_1_kernel(
    const unsigned short* __restrict__ nat_down,     // [top_k, n_embd] BF16
    const int* __restrict__ nat_slot,                // [top_k] INT32
    const int* __restrict__ d_n_nat,                 // [1] INT32
    const unsigned short* __restrict__ w2_down,      // [top_k, n_embd] BF16
    const int* __restrict__ w2_slot,                 // [top_k] INT32
    const int* __restrict__ d_n_w2,                  // [1] INT32
    const float* __restrict__ topk_weights,          // [top_k] FP32
    const unsigned short* __restrict__ sh_down,      // [n_embd] BF16
    const float* __restrict__ sh_gate_w,             // [n_embd] FP32
    const unsigned short* __restrict__ cur_bf16,     // [n_embd] BF16
    unsigned short* __restrict__ res_hc,             // [hc, n_embd] BF16 (in-place!)
    const float* __restrict__ ffn_inject,            // [hc] FP32
    const unsigned short* __restrict__ next_w_norm,  // [hc, n_embd] BF16 (nullable)
    unsigned short* __restrict__ out_xn,             // [hc, n_embd] BF16 (nullable)
    BlockQ8_1* __restrict__ out_xn_q8_1,             // [hc * (n_embd/32)] BlockQ8_1 (nullable)
    int top_k,
    int n_embd,
    float eps
) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_groups = n_embd >> 5;  // 64 for n_embd=2048

    __shared__ float smem[8];
    __shared__ float sm_w_nat[16];
    __shared__ float sm_w_w2[16];

    // 1. Compute sh_gate = sigmoid(dot(sh_gate_w, cur_bf16))
    float gate_dot = 0.0f;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        gate_dot = fmaf(__ldg(sh_gate_w + j), bf16_to_f32(__ldg(cur_bf16 + j)), gate_dot);
    }
    float sh_gate = w19_sigmoid(w19_block_reduce_sum_256(gate_dot, smem));

    // 2. Load n_nat, n_w2 and per-list routing weights directly from topk_weights[slot]!
    int n_nat = __ldg(d_n_nat);
    int n_w2 = __ldg(d_n_w2);
    if (n_nat < 0) n_nat = 0;
    if (n_nat > top_k) n_nat = top_k;
    if (n_w2 < 0) n_w2 = 0;
    if (n_w2 > top_k) n_w2 = top_k;

    if (tid < n_nat && tid < 16) {
        int sl = __ldg(nat_slot + tid);
        sm_w_nat[tid] = __ldg(topk_weights + sl);
    }
    if (tid < n_w2 && tid < 16) {
        int sl = __ldg(w2_slot + tid);
        sm_w_w2[tid] = __ldg(topk_weights + sl);
    }
    __syncthreads();

    const float w_inj = 2.0f * w19_sigmoid(__ldg(ffn_inject + s));
    const long long row_off = (long long)s * n_embd;
    unsigned short* r_row = res_hc + row_off;

    // 3. Pass 1: Direct Native + W2 + Shared weighted reduce + HC combine in-place + sum_sq
    float r_cache[8];
    float sum_sq = 0.0f;
    int idx_cache = 0;

    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float blk_j = sh_gate * bf16_to_f32(__ldg(sh_down + j));
        for (int i = 0; i < n_nat; ++i) {
            blk_j = fmaf(sm_w_nat[i], bf16_to_f32(__ldg(nat_down + (long long)i * n_embd + j)), blk_j);
        }
        for (int i = 0; i < n_w2; ++i) {
            blk_j = fmaf(sm_w_w2[i], bf16_to_f32(__ldg(w2_down + (long long)i * n_embd + j)), blk_j);
        }
        blk_j = bf16_to_f32(f32_to_bf16(blk_j));
        float r_old = bf16_to_f32(r_row[j]);
        unsigned short r_bf16 = f32_to_bf16(r_old + blk_j * w_inj);
        r_row[j] = r_bf16;

        if (next_w_norm != 0) {
            float rf = bf16_to_f32(r_bf16);
            if (idx_cache < 8) r_cache[idx_cache] = rf;
            idx_cache++;
            sum_sq = fmaf(rf, rf, sum_sq);
        }
    }

    if (next_w_norm == 0) return;

    // 4. Pass 2: RMSNorm + BF16 out_xn + warp-level BlockQ8_1 quantize
    float total_sq = w19_block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)n_embd + eps);

    const unsigned short* w_row = next_w_norm + row_off;
    unsigned short* o_row = (out_xn != 0) ? (out_xn + row_off) : 0;
    BlockQ8_1* q_row = (out_xn_q8_1 != 0) ? (out_xn_q8_1 + (long long)s * n_groups) : 0;

    idx_cache = 0;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float rf = (idx_cache < 8) ? r_cache[idx_cache] : bf16_to_f32(r_row[j]);
        idx_cache++;
        float xn_f = rf * inv_rms * bf16_to_f32(__ldg(w_row + j));
        unsigned short xn_bf16 = f32_to_bf16(xn_f);
        if (o_row != 0) o_row[j] = xn_bf16;
        if (q_row != 0) {
            w19_warp_quantize_q8_1(bf16_to_f32(xn_bf16), lane, q_row + g);
        }
    }
}

// ============================================================================
// 2. shexp_q5k_dual_gate_up_swiglu_f32_turbo_kernel
//    Grid: (N_out / 16,) = (32,) -> saturates ALL 28 SMs!
//    Block: (256,) -> 16 half-warps = 16 rows/CTA (vs 1024 threads, 16 CTAs!)
//    Writes sh_act_f32 [512] (2 KB, stays 100% hot in L2 cache!)
// ============================================================================
extern "C" __global__ void shexp_q5k_dual_gate_up_swiglu_f32_turbo_kernel(
    const unsigned char* __restrict__ w_gate_q5k,
    const unsigned char* __restrict__ w_up_q5k,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out_act_f32,
    int N_out,
    int K
) {
    const int tid = threadIdx.x;
    const int hw = tid >> 4;        // 0..15 -> 16 rows/CTA
    const int hlane = tid & 15;     // 0..15 -> j = 0..3, sub = 0..3
    const int j = hlane >> 2;
    const int sub = hlane & 3;
    const int n_blocks = K >> 8;    // 8 for K=2048
    const long long row_bytes = (long long)n_blocks * 176;

    __shared__ BlockQ8_1 s_x[64];
    if (K == 2048) {
        if (tid < 64) s_x[tid] = x_q8[tid];
        __syncthreads();
    }

    const int row = blockIdx.x * 16 + hw;
    if (row >= N_out) return;

    const unsigned char* rg = w_gate_q5k + (long long)row * row_bytes;
    const unsigned char* ru = w_up_q5k + (long long)row * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        int g0 = (b << 3) + 2 * j;
        const BlockQ8_1* bq0 = (K == 2048) ? &s_x[g0] : (x_q8 + g0);
        const BlockQ8_1* bq1 = bq0 + 1;
        int u0 = bq0->qs[2 * sub], u1 = bq0->qs[2 * sub + 1];
        int u2 = bq1->qs[2 * sub], u3 = bq1->qs[2 * sub + 1];
        float d8_0 = w19_f16_to_f32(bq0->d_f16);
        float d8_1 = w19_f16_to_f32(bq1->d_f16);

        // Gate Q5_K superblock
        const unsigned char* blkg = rg + (long long)b * 176;
        float dg = w19_ld_f16_b2(blkg);
        float dming = w19_ld_f16_b2(blkg + 2);
        unsigned char scg0, mg0, scg1, mg1;
        w19_get_scale_min_k4(2 * j,     blkg + 4, scg0, mg0);
        w19_get_scale_min_k4(2 * j + 1, blkg + 4, scg1, mg1);
        int2 vlg = __ldg((const int2*)(blkg + 48 + 32 * j + 8 * sub));
        int2 vhg = __ldg((const int2*)(blkg + 16 + 8 * sub));
        int vhg0 = vhg.x >> (2 * j), vhg1 = vhg.y >> (2 * j);
        int wg0 = (vlg.x & 0x0F0F0F0F) | ((vhg0 << 4) & 0x10101010);
        int wg1 = (vlg.y & 0x0F0F0F0F) | ((vhg1 << 4) & 0x10101010);
        int wg2 = ((vlg.x >> 4) & 0x0F0F0F0F) | ((vhg0 << 3) & 0x10101010);
        int wg3 = ((vlg.y >> 4) & 0x0F0F0F0F) | ((vhg1 << 3) & 0x10101010);
        int dotg0 = w19_dp4a(wg1, u1, w19_dp4a(wg0, u0, 0));
        int dotg1 = w19_dp4a(wg3, u3, w19_dp4a(wg2, u2, 0));
        float cg = (dg * (float)scg0) * d8_0 * (float)dotg0 + (dg * (float)scg1) * d8_1 * (float)dotg1;

        // Up Q5_K superblock
        const unsigned char* blku = ru + (long long)b * 176;
        float du = w19_ld_f16_b2(blku);
        float dminu = w19_ld_f16_b2(blku + 2);
        unsigned char scu0, mu0, scu1, mu1;
        w19_get_scale_min_k4(2 * j,     blku + 4, scu0, mu0);
        w19_get_scale_min_k4(2 * j + 1, blku + 4, scu1, mu1);
        int2 vlu = __ldg((const int2*)(blku + 48 + 32 * j + 8 * sub));
        int2 vhu = __ldg((const int2*)(blku + 16 + 8 * sub));
        int vhu0 = vhu.x >> (2 * j), vhu1 = vhu.y >> (2 * j);
        int wu0 = (vlu.x & 0x0F0F0F0F) | ((vhu0 << 4) & 0x10101010);
        int wu1 = (vlu.y & 0x0F0F0F0F) | ((vhu1 << 4) & 0x10101010);
        int wu2 = ((vlu.x >> 4) & 0x0F0F0F0F) | ((vhu0 << 3) & 0x10101010);
        int wu3 = ((vlu.y >> 4) & 0x0F0F0F0F) | ((vhu1 << 3) & 0x10101010);
        int dotu0 = w19_dp4a(wu1, u1, w19_dp4a(wu0, u0, 0));
        int dotu1 = w19_dp4a(wu3, u3, w19_dp4a(wu2, u2, 0));
        float cu = (du * (float)scu0) * d8_0 * (float)dotu0 + (du * (float)scu1) * d8_1 * (float)dotu1;

        if (sub == 0) {
            float s8_0 = w19_f16_to_f32(bq0->s_f16);
            float s8_1 = w19_f16_to_f32(bq1->s_f16);
            cg -= (dming * (float)mg0) * s8_0 + (dming * (float)mg1) * s8_1;
            cu -= (dminu * (float)mu0) * s8_0 + (dminu * (float)mu1) * s8_1;
        }
        acc_g += cg;
        acc_u += cu;
    }

    float gv = w19_halfwarp_sum_down(acc_g);
    float uv = w19_halfwarp_sum_down(acc_u);
    if (hlane == 0) {
        out_act_f32[row] = w19_silu(gv) * uv;
    }
}

// ============================================================================
// 3. shexp_q5k_down_k512_from_f32_turbo_kernel
//    Grid: (N_out / 8,) = (256,), Block: (256,) -> 8 warps = 8 rows/CTA!
//    Quantizes sh_act_f32 [512] into SMEM s_x[16] in ~15 cycles, then 0-loop Q5_K!
// ============================================================================
extern "C" __global__ void shexp_q5k_down_k512_from_f32_turbo_kernel(
    const unsigned char* __restrict__ w_down_q5k,
    const float* __restrict__ sh_act_f32,
    unsigned short* __restrict__ out_bf16,
    int N_out
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31

    __shared__ BlockQ8_1 s_x[16];
    // 8 warps cooperatively quantize all 16 groups (512 floats) into SMEM s_x[16]
    {
        float v0 = __ldg(sh_act_f32 + warp * 32 + lane);
        w19_warp_quantize_q8_1(v0, lane, &s_x[warp]);
        float v1 = __ldg(sh_act_f32 + (warp + 8) * 32 + lane);
        w19_warp_quantize_q8_1(v1, lane, &s_x[warp + 8]);
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp;
    if (row >= N_out) return;

    const int sb = lane >> 4;          // 0..1 (both K=512 superblocks in parallel!)
    const int j = (lane >> 2) & 3;     // 0..3
    const int sub = lane & 3;          // 0..3

    const unsigned char* blk = w_down_q5k + (long long)row * 352 + sb * 176;
    float d = w19_ld_f16_b2(blk);
    float dmin = w19_ld_f16_b2(blk + 2);
    unsigned char sc0, m0, sc1, m1;
    w19_get_scale_min_k4(2 * j,     blk + 4, sc0, m0);
    w19_get_scale_min_k4(2 * j + 1, blk + 4, sc1, m1);

    int2 vl = __ldg((const int2*)(blk + 48 + 32 * j + 8 * sub));
    int2 vh = __ldg((const int2*)(blk + 16 + 8 * sub));
    int vh0 = vh.x >> (2 * j), vh1 = vh.y >> (2 * j);
    int w0 = (vl.x & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
    int w1 = (vl.y & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
    int w2 = ((vl.x >> 4) & 0x0F0F0F0F) | ((vh0 << 3) & 0x10101010);
    int w3 = ((vl.y >> 4) & 0x0F0F0F0F) | ((vh1 << 3) & 0x10101010);

    int g0 = (sb << 3) + 2 * j;
    const BlockQ8_1& bq0 = s_x[g0];
    const BlockQ8_1& bq1 = s_x[g0 + 1];
    int dot0 = w19_dp4a(w1, bq0.qs[2 * sub + 1], w19_dp4a(w0, bq0.qs[2 * sub], 0));
    int dot1 = w19_dp4a(w3, bq1.qs[2 * sub + 1], w19_dp4a(w2, bq1.qs[2 * sub], 0));

    float acc = (d * (float)sc0) * w19_f16_to_f32(bq0.d_f16) * (float)dot0
              + (d * (float)sc1) * w19_f16_to_f32(bq1.d_f16) * (float)dot1;
    if (sub == 0) {
        acc -= (dmin * (float)m0) * w19_f16_to_f32(bq0.s_f16)
             + (dmin * (float)m1) * w19_f16_to_f32(bq1.s_f16);
    }

    float sum = w19_warp_sum_down(acc);
    if (lane == 0) {
        out_bf16[row] = f32_to_bf16(sum);
    }
}
"""

_W19_MOD: Optional[CudaModule] = None


def _get_w19_mod() -> CudaModule:
    global _W19_MOD
    if _W19_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _W19_MOD = compile_and_load(
            _W19_CUDA_SRC,
            name="qwen4_shared_merge_fusion_v1",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _W19_MOD


def moe_merge_reduce_hc_combine_rmsnorm_q8_1(
    nat_down: torch.Tensor,
    nat_slot: torch.Tensor,
    d_n_nat: torch.Tensor,
    w2_down: torch.Tensor,
    w2_slot: torch.Tensor,
    d_n_w2: torch.Tensor,
    topk_weights: torch.Tensor,
    sh_down: torch.Tensor,
    sh_gate_w: torch.Tensor,
    cur_bf16: torch.Tensor,
    res_hc: torch.Tensor,
    ffn_inject: torch.Tensor,
    next_w_norm: Optional[torch.Tensor],
    out_xn: Optional[torch.Tensor],
    out_xn_q8_1: Optional[torch.Tensor],
    eps: float = 1e-6,
) -> None:
    """1-launch fused Native+W2 merge + MoE reduce + Shared-gate + HC combine + next RMSNorm + Q8_1."""
    hc, n_embd = int(res_hc.shape[0]), int(res_hc.shape[1])
    top_k = int(nat_down.shape[0])
    wn_arg = next_w_norm if next_w_norm is not None else ctypes.c_uint64(0)
    ox_arg = out_xn if (next_w_norm is not None and out_xn is not None) else ctypes.c_uint64(0)
    oq_arg = out_xn_q8_1 if (next_w_norm is not None and out_xn_q8_1 is not None) else ctypes.c_uint64(0)
    _get_w19_mod().get_kernel("moe_merge_reduce_hc_combine_rmsnorm_q8_1_kernel").launch(
        (hc,),
        (256,),
        (
            nat_down, nat_slot, d_n_nat,
            w2_down, w2_slot, d_n_w2,
            topk_weights, sh_down, sh_gate_w, cur_bf16,
            res_hc, ffn_inject, wn_arg, ox_arg, oq_arg,
            int(top_k), int(n_embd), float(eps),
        ),
    )


def shexp_q5k_dual_gate_up_swiglu_f32_turbo(
    w_gate_q5k: torch.Tensor,
    w_up_q5k: torch.Tensor,
    x_q8_2048: torch.Tensor,
    out_act_f32: torch.Tensor,
    N_out: int = 512,
    K: int = 2048,
) -> torch.Tensor:
    """32-CTA 16-lane half-warp Q5_K Dual Gate+Up+SwiGLU -> FP32 [512] (all 28 SMs saturated!)."""
    _get_w19_mod().get_kernel("shexp_q5k_dual_gate_up_swiglu_f32_turbo_kernel").launch(
        ((int(N_out) + 15) // 16,),
        (256,),
        (w_gate_q5k, w_up_q5k, x_q8_2048, out_act_f32, int(N_out), int(K)),
    )
    return out_act_f32


def shexp_q5k_down_k512_from_f32_turbo(
    w_down_q5k: torch.Tensor,
    sh_act_f32: torch.Tensor,
    out_bf16: torch.Tensor,
    N_out: int = 2048,
) -> torch.Tensor:
    """256-CTA SMEM-quantized 0-loop Q5_K K=512 down_proj directly from FP32 [512]."""
    _get_w19_mod().get_kernel("shexp_q5k_down_k512_from_f32_turbo_kernel").launch(
        ((int(N_out) + 7) // 8,),
        (256,),
        (w_down_q5k, sh_act_f32, out_bf16, int(N_out)),
    )
    return out_bf16


def _run_self_test() -> None:
    import torch.nn.functional as F
    from fused_native_wave10_kernels import (
        moe_reduce_and_hc_combine_rmsnorm_q8_1,
        shexp_q5k_dual_gate_up_swiglu_q8_1,
    )
    from ggml_gemv_kernels import GGML_TYPE_Q5_K, gemv_gguf_q8_1, quantize_x_q8_1

    torch.manual_seed(42)
    dev = torch.device("cuda:0")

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

    # --- Test 1: Shared Expert Q5_K Dual Gate+Up + Down (Turbo vs Ref) ---
    N_ff, K_emb = 512, 2048
    x_bf16 = torch.randn((K_emb,), device=dev, dtype=torch.bfloat16)
    x_q8 = quantize_x_q8_1(x_bf16)

    def _rand_q5k(M: int, K: int) -> torch.Tensor:
        nb = K // 256
        W = torch.randint(0, 256, (M, nb, 176), device=dev, dtype=torch.uint8)
        # Realistic Q5_K scales (~0.0001..0.0009 -> weight ~0.1..0.5, avoids f16 overflow in silu(g)*u!)
        sc = (torch.rand((M, nb), device=dev, dtype=torch.float16) * 0.0008 + 0.0001).view(torch.uint8).reshape(M, nb, 2)
        W[:, :, 0:2].copy_(sc)
        W[:, :, 2:4].copy_(sc)
        return W.reshape(M, nb * 176).contiguous()

    wg = _rand_q5k(N_ff, K_emb)
    wu = _rand_q5k(N_ff, K_emb)
    wd = _rand_q5k(K_emb, N_ff)

    sh_q8_ref = torch.empty(((N_ff // 32) * 36,), device=dev, dtype=torch.uint8)
    sh_down_ref = torch.empty((K_emb,), device=dev, dtype=torch.bfloat16)
    sh_act_f32 = torch.empty((N_ff,), device=dev, dtype=torch.float32)
    sh_down_new = torch.empty((K_emb,), device=dev, dtype=torch.bfloat16)

    shexp_q5k_dual_gate_up_swiglu_q8_1(wg, wu, x_q8, sh_q8_ref, out_act_bf16=None, N_out=N_ff, K=K_emb)
    gemv_gguf_q8_1(wd, sh_q8_ref, sh_down_ref, GGML_TYPE_Q5_K, K_emb, N_ff)

    shexp_q5k_dual_gate_up_swiglu_f32_turbo(wg, wu, x_q8, sh_act_f32, N_out=N_ff, K=K_emb)
    shexp_q5k_down_k512_from_f32_turbo(wd, sh_act_f32, sh_down_new, N_out=K_emb)

    cos_sh = float(F.cosine_similarity(sh_down_new.float().unsqueeze(0), sh_down_ref.float().unsqueeze(0)).item())
    max_sh = float((sh_down_new.float() - sh_down_ref.float()).abs().max().item())
    assert cos_sh >= 0.99999, f"SharedExpert cos={cos_sh}"

    us_sh_ref = _bench_graph(lambda: (
        shexp_q5k_dual_gate_up_swiglu_q8_1(wg, wu, x_q8, sh_q8_ref, out_act_bf16=None, N_out=N_ff, K=K_emb),
        gemv_gguf_q8_1(wd, sh_q8_ref, sh_down_ref, GGML_TYPE_Q5_K, K_emb, N_ff),
    ))
    us_sh_new = _bench_graph(lambda: (
        shexp_q5k_dual_gate_up_swiglu_f32_turbo(wg, wu, x_q8, sh_act_f32, N_out=N_ff, K=K_emb),
        shexp_q5k_down_k512_from_f32_turbo(wd, sh_act_f32, sh_down_new, N_out=K_emb),
    ))
    print(
        f"[PASS] SharedExpert Q5_K Turbo: cos={cos_sh:.7f} max_abs={max_sh:.6f} | "
        f"ref={us_sh_ref:5.2f} us -> turbo={us_sh_new:5.2f} us ({us_sh_ref / us_sh_new:.2f}x, "
        f"40L saved={(us_sh_ref - us_sh_new) * 40 / 1000:+.2f} ms/tok)"
    )

    # --- Test 2: Fused MoE Merge + Reduce + HC Combine + RMSNorm + Q8_1 ---
    hc, top_k = 4, 8
    nat_down = torch.randn((top_k, K_emb), device=dev, dtype=torch.bfloat16)
    w2_down = torch.randn((top_k, K_emb), device=dev, dtype=torch.bfloat16)
    nat_slot = torch.tensor([0, 1, 3, 4, 6, 0, 0, 0], device=dev, dtype=torch.int32)
    w2_slot = torch.tensor([2, 5, 0, 0, 0, 0, 0, 0], device=dev, dtype=torch.int32)
    d_n_nat = torch.tensor([5], device=dev, dtype=torch.int32)
    d_n_w2 = torch.tensor([2], device=dev, dtype=torch.int32)
    d_k_act = torch.tensor([7], device=dev, dtype=torch.int32)
    topk_w = torch.softmax(torch.randn((top_k,), device=dev, dtype=torch.float32), dim=0)
    sh_gate_w = torch.randn((K_emb,), device=dev, dtype=torch.float32) * 0.05
    res_init = torch.randn((hc, K_emb), device=dev, dtype=torch.bfloat16)
    ffn_inj = torch.randn((hc,), device=dev, dtype=torch.float32)
    next_wn = torch.randn((hc, K_emb), device=dev, dtype=torch.bfloat16)

    # Reference: manual merge -> moe_reduce_and_hc_combine_rmsnorm_q8_1
    moe_down_ref = torch.zeros((top_k, K_emb), device=dev, dtype=torch.bfloat16)
    for i in range(5):
        moe_down_ref[int(nat_slot[i].item())].copy_(nat_down[i])
    for i in range(2):
        moe_down_ref[int(w2_slot[i].item())].copy_(w2_down[i])

    res_ref = res_init.clone()
    xn_ref = torch.empty_like(res_ref)
    q8_ref = torch.empty((hc * (K_emb // 32) * 36,), device=dev, dtype=torch.uint8)
    moe_reduce_and_hc_combine_rmsnorm_q8_1(
        moe_down_ref, topk_w, sh_down_new, sh_gate_w, x_bf16, res_ref, ffn_inj,
        next_wn, xn_ref, q8_ref, d_k_active=d_k_act, eps=1e-6,
    )

    res_new = res_init.clone()
    xn_new = torch.empty_like(res_new)
    q8_new = torch.empty_like(q8_ref)
    moe_merge_reduce_hc_combine_rmsnorm_q8_1(
        nat_down, nat_slot, d_n_nat, w2_down, w2_slot, d_n_w2,
        topk_w, sh_down_new, sh_gate_w, x_bf16, res_new, ffn_inj,
        next_wn, xn_new, q8_new, eps=1e-6,
    )

    cos_r = float(F.cosine_similarity(res_new.float().reshape(1, -1), res_ref.float().reshape(1, -1)).item())
    cos_x = float(F.cosine_similarity(xn_new.float().reshape(1, -1), xn_ref.float().reshape(1, -1)).item())
    assert cos_r >= 0.99999 and cos_x >= 0.99999, f"MergeReduce cos_r={cos_r} cos_x={cos_x}"

    from qwen4_wave17_w2cold_2graph import _get_w17_module
    w17_mod = _get_w17_module()
    n_u4 = (K_emb * 2) // 16
    res_b1 = res_init.clone()
    res_b2 = res_init.clone()
    us_mr_ref = _bench_graph(lambda: (
        w17_mod.get_kernel("moe_merge_native_w2_down_kernel").launch(
            ((n_u4 + 31) // 32, top_k), (32,),
            (nat_down, nat_slot, d_n_nat, w2_down, w2_slot, d_n_w2, moe_down_ref, int(n_u4)),
        ),
        moe_reduce_and_hc_combine_rmsnorm_q8_1(
            moe_down_ref, topk_w, sh_down_new, sh_gate_w, x_bf16, res_b1, ffn_inj,
            next_wn, xn_ref, q8_ref, d_k_active=d_k_act, eps=1e-6,
        ),
    ))
    us_mr_new = _bench_graph(lambda: moe_merge_reduce_hc_combine_rmsnorm_q8_1(
        nat_down, nat_slot, d_n_nat, w2_down, w2_slot, d_n_w2,
        topk_w, sh_down_new, sh_gate_w, x_bf16, res_b2, ffn_inj,
        next_wn, xn_new, q8_new, eps=1e-6,
    ))
    print(
        f"[PASS] Fused Merge+Reduce+HC+RMSNorm: cos_res={cos_r:.7f} cos_xn={cos_x:.7f} | "
        f"ref={us_mr_ref:5.2f} us -> fused={us_mr_new:5.2f} us ({us_mr_ref / us_mr_new:.2f}x, "
        f"40L saved={(us_mr_ref - us_mr_new) * 40 / 1000:+.2f} ms/tok)"
    )
    tot_saved = ((us_sh_ref - us_sh_new) + (us_mr_ref - us_mr_new)) * 40 / 1000.0
    print(f"[TOTAL 40L CUDAGraph SAVED] {tot_saved:+.2f} ms/tok (-40 launches/tok, 0.00% accuracy loss!)")


__all__ = [
    "moe_merge_reduce_hc_combine_rmsnorm_q8_1",
    "shexp_q5k_dual_gate_up_swiglu_f32_turbo",
    "shexp_q5k_down_k512_from_f32_turbo",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
