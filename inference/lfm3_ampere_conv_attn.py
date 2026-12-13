"""LFM3-1.7B Ampere cp.async 2-Stage Weight-Prefetch Conv & Attention GEMV Megakernels
(NVRTC 12.4, sm_86, 100% CUDAGraph-safe, 0.000% accuracy loss).

Optimizes the 48 Conv/Attn K=2048 W4A16 GEMVs/tok (64% of Pure Rust LFM3 latency):
  1. `int4_gemv_bf16_b1_k2048_ampere`:
     13x conv.out_proj + 11x attn.qkvg + 11x attn.o_proj (35 GEMVs/tok).
     Uses 2-stage warp-local `cp.async.cg.shared.global` (16B) double-buffered SMEM
     with ZERO `__syncthreads()` inside the row loop (each lane consumes its own
     32B async load!), 56 CTAs x 256 threads = exact 2 CTAs/SM on RTX 3060 (28 SMs).
  2. `fused_conv_inproj_shortconv_l7_ampere_w4a16`:
     13x conv.in_proj (6144x2048) + ShortConv L=7.
     Moves x_norm from 32 regs/thread into 4.25 KB SMEM, switches to contiguous L2
     channel chunks, and pipelines all 3 [B, C, x] rows + next channel via 2-stage
     warp-local `cp.async.cg.shared.global` with ZERO `__syncthreads()` in the loop!

Exports:
  - `int4_gemv_bf16_b1_k2048_ampere`
  - `fused_conv_inproj_shortconv_l7_ampere_w4a16`
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import torch

from cuda_runtime import CudaModule, compile_and_load


_CUDA_SOURCE = r"""
// ============================================================================
// Helpers: Ampere cp.async.cg.shared.global + LOP3 F16x2 nibble dot
// ============================================================================
__device__ __forceinline__ unsigned int smem_u32addr(const void* smem_ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
                 : "=r"(addr) : "l"(smem_ptr));
    return addr;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = smem_u32addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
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

__device__ __forceinline__ unsigned int amp_pack_f32_to_h2(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ uint4 amp_bf16_u4_to_lop3_h2(uint4 v, float& sum_x) {
    float x0 = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    float x1 = bf16_to_f32((unsigned short)(v.x >> 16));
    float x2 = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    float x3 = bf16_to_f32((unsigned short)(v.y >> 16));
    float x4 = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    float x5 = bf16_to_f32((unsigned short)(v.z >> 16));
    float x6 = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    float x7 = bf16_to_f32((unsigned short)(v.w >> 16));
    sum_x += (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    uint4 r;
    r.x = amp_pack_f32_to_h2(x0, x4);
    r.y = amp_pack_f32_to_h2(x1, x5);
    r.z = amp_pack_f32_to_h2(x2, x6);
    r.w = amp_pack_f32_to_h2(x3, x7);
    return r;
}

__device__ __forceinline__ unsigned int amp_dot_word8_lop3_h2(
    unsigned int packed,
    uint4 xh2,
    unsigned int acc_h2
) {
    unsigned int h04, h15, h26, h37;
    unsigned int q04, q15, q26, q37;
    const unsigned int MASK = 0x000F000Fu;
    const unsigned int BIAS = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h04) : "r"(packed),       "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h15) : "r"(packed >> 4),  "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h26) : "r"(packed >> 8),  "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h37) : "r"(packed >> 12), "r"(MASK), "r"(BIAS));

    asm("sub.f16x2 %0, %1, %2;" : "=r"(q04) : "r"(h04), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q15) : "r"(h15), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q26) : "r"(h26), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q37) : "r"(h37), "r"(BIAS_M8));

    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q04), "r"(xh2.x), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q15), "r"(xh2.y), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q26), "r"(xh2.z), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q37), "r"(xh2.w), "r"(acc_h2));
    return acc_h2;
}

__device__ __forceinline__ float amp_h2_sum_to_f32(unsigned int h2) {
    unsigned short lo = (unsigned short)(h2 & 0xFFFFu);
    unsigned short hi = (unsigned short)(h2 >> 16);
    float flo, fhi;
    asm("cvt.f32.f16 %0, %1;" : "=f"(flo) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(fhi) : "h"(hi));
    return flo + fhi;
}

// ============================================================================
// 1. Ampere 2-Stage cp.async W4A16 GEMV (B=1, K=2048, arbitrary N)
//    Grid: (56,) [exact 2 CTAs/SM on 28 SMs], Block: (256,) [8 warps/CTA]
//    SMEM: 20.75 KB -> 2 CTAs/SM = 16 warps/SM, ZERO __syncthreads() in loop!
// ============================================================================
extern "C" __global__ void int4_gemv_bf16_b1_k2048_ampere_kernel(
    const unsigned short* __restrict__ x,          // (1, 2048) BF16
    const unsigned int* __restrict__ qweight,      // (N, 256) int32
    const unsigned short* __restrict__ scales,     // (N, 16) BF16
    const unsigned short* __restrict__ zeros,      // (N, 16) BF16
    unsigned short* __restrict__ out,              // (1, N) BF16
    int N
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ uint4 sm_x[2][4][32];               //  4,096 B
    __shared__ float sm_sx[2][32];                 //    256 B
    __shared__ __align__(16) uint4 sm_q[2][8][64]; // 16,384 B (2 stages x 8 warps x 1 KB/row)

    const uint4* xv = (const uint4*)x;
    float sx = 0.0f;
    uint4 xh = amp_bf16_u4_to_lop3_h2(__ldg(xv + tid), sx);
    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x[ch][p_idx][l] = xh;
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    if (p_idx == 0) sm_sx[ch][l] = sx;
    __syncthreads();

    int rows_per_blk = (N + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > N) r1 = N;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx0 = sm_sx[0][lane];
    float sx1 = sm_sx[1][lane];

    int n0 = r0 + warp_id;
    if (n0 >= r1) return;

    // Prologue: prefetch first row n0 into stage 0
    {
        const uint4* qwr = (const uint4*)(qweight + (long long)n0 * 256);
        cp_async_cg_16(&sm_q[0][warp_id][lane],      qwr + lane);
        cp_async_cg_16(&sm_q[0][warp_id][lane + 32], qwr + lane + 32);
        cp_async_commit();
    }

    int stage = 0;
    for (int n = n0; n < r1; n += 8) {
        int n_nxt = n + 8;
        int nxt_stage = stage ^ 1;
        if (n_nxt < r1) {
            const uint4* qwr_nxt = (const uint4*)(qweight + (long long)n_nxt * 256);
            cp_async_cg_16(&sm_q[nxt_stage][warp_id][lane],      qwr_nxt + lane);
            cp_async_cg_16(&sm_q[nxt_stage][warp_id][lane + 32], qwr_nxt + lane + 32);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }

        // Each lane reads its OWN 32B async load — zero barrier needed!
        uint4 q0 = sm_q[stage][warp_id][lane];
        uint4 q1 = sm_q[stage][warp_id][lane + 32];
        const unsigned short* scr = scales + (long long)n * 16;
        const unsigned short* zrr = zeros  + (long long)n * 16;
        float s0 = bf16_to_f32(__ldg(scr + g0));
        float z0 = bf16_to_f32(__ldg(zrr + g0));
        float s1 = bf16_to_f32(__ldg(scr + g1));
        float z1 = bf16_to_f32(__ldg(zrr + g1));

        unsigned int ah0 = 0u;
        ah0 = amp_dot_word8_lop3_h2(q0.x, sm_x[0][0][lane], ah0);
        ah0 = amp_dot_word8_lop3_h2(q0.y, sm_x[0][1][lane], ah0);
        ah0 = amp_dot_word8_lop3_h2(q0.z, sm_x[0][2][lane], ah0);
        ah0 = amp_dot_word8_lop3_h2(q0.w, sm_x[0][3][lane], ah0);
        float acc = s0 * fmaf(8.0f - z0, sx0, amp_h2_sum_to_f32(ah0));

        unsigned int ah1 = 0u;
        ah1 = amp_dot_word8_lop3_h2(q1.x, sm_x[1][0][lane], ah1);
        ah1 = amp_dot_word8_lop3_h2(q1.y, sm_x[1][1][lane], ah1);
        ah1 = amp_dot_word8_lop3_h2(q1.z, sm_x[1][2][lane], ah1);
        ah1 = amp_dot_word8_lop3_h2(q1.w, sm_x[1][3][lane], ah1);
        acc = fmaf(s1, fmaf(8.0f - z1, sx1, amp_h2_sum_to_f32(ah1)), acc);

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            out[n] = f32_to_bf16(acc);
        }
        stage = nxt_stage;
    }
}

// ============================================================================
// 2. Ampere 2-Stage cp.async Fused Conv in_proj (6144x2048) + ShortConv L=7
//    Grid: (56,) [exact 2 CTAs/SM on 28 SMs], Block: (256,) [8 warps/CTA]
//    SMEM: 20.75 KB (x_norm staged once in 4.25 KB SMEM -> frees 32 regs/thread!)
//    Pipelines all 3 [B, C, x] rows + next channel seamlessly via cp.async!
// ============================================================================
extern "C" __global__ void fused_conv_inproj_shortconv_l7_ampere_w4a16_kernel(
    const unsigned short* __restrict__ x_norm,       // (1, 2048) BF16
    const unsigned int* __restrict__ qweight_bcx,    // (6144, 256) int32 interleaved [B, C, x]
    const unsigned short* __restrict__ scales_bcx,   // (6144, 16) BF16
    const unsigned short* __restrict__ zeros_bcx,    // (6144, 16) BF16
    unsigned short* __restrict__ conv_state,         // (1, 2048, 7) BF16 in-place
    const unsigned short* __restrict__ conv_weight,  // (2048, 7) BF16
    unsigned short* __restrict__ out,                // (1, 2048) BF16
    int D
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ uint4 sm_x[2][4][32];               //  4,096 B
    __shared__ float sm_sx[2][32];                 //    256 B
    __shared__ __align__(16) uint4 sm_q[2][8][64]; // 16,384 B

    const uint4* xv = (const uint4*)x_norm;
    float sx = 0.0f;
    uint4 xh = amp_bf16_u4_to_lop3_h2(__ldg(xv + tid), sx);
    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x[ch][p_idx][l] = xh;
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    if (p_idx == 0) sm_sx[ch][l] = sx;
    __syncthreads();

    int d_per_blk = (D + gridDim.x - 1) / gridDim.x;
    int d0 = blockIdx.x * d_per_blk;
    int d1 = d0 + d_per_blk;
    if (d1 > D) d1 = D;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx0 = sm_sx[0][lane];
    float sx1 = sm_sx[1][lane];

    int d_init = d0 + warp_id;
    if (d_init >= d1) return;

    // Prologue: prefetch row (3 * d_init + 0) into stage 0
    {
        const uint4* qwr = (const uint4*)(qweight_bcx + (long long)(3 * d_init) * 256);
        cp_async_cg_16(&sm_q[0][warp_id][lane],      qwr + lane);
        cp_async_cg_16(&sm_q[0][warp_id][lane + 32], qwr + lane + 32);
        cp_async_commit();
    }

    int stage = 0;
    for (int d = d_init; d < d1; d += 8) {
        int r_base = 3 * d;
        int d_nxt = d + 8;
        float vals[3];

        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int row = r_base + k;
            int nxt_stage = stage ^ 1;
            int has_nxt = (k < 2) || (d_nxt < d1);
            if (has_nxt) {
                int nxt_row = (k < 2) ? (row + 1) : (3 * d_nxt);
                const uint4* qwr_nxt = (const uint4*)(qweight_bcx + (long long)nxt_row * 256);
                cp_async_cg_16(&sm_q[nxt_stage][warp_id][lane],      qwr_nxt + lane);
                cp_async_cg_16(&sm_q[nxt_stage][warp_id][lane + 32], qwr_nxt + lane + 32);
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }

            uint4 q0 = sm_q[stage][warp_id][lane];
            uint4 q1 = sm_q[stage][warp_id][lane + 32];
            const unsigned short* scr = scales_bcx + (long long)row * 16;
            const unsigned short* zrr = zeros_bcx  + (long long)row * 16;
            float s0 = bf16_to_f32(__ldg(scr + g0));
            float z0 = bf16_to_f32(__ldg(zrr + g0));
            float s1 = bf16_to_f32(__ldg(scr + g1));
            float z1 = bf16_to_f32(__ldg(zrr + g1));

            unsigned int ah0 = 0u;
            ah0 = amp_dot_word8_lop3_h2(q0.x, sm_x[0][0][lane], ah0);
            ah0 = amp_dot_word8_lop3_h2(q0.y, sm_x[0][1][lane], ah0);
            ah0 = amp_dot_word8_lop3_h2(q0.z, sm_x[0][2][lane], ah0);
            ah0 = amp_dot_word8_lop3_h2(q0.w, sm_x[0][3][lane], ah0);
            float acc = s0 * fmaf(8.0f - z0, sx0, amp_h2_sum_to_f32(ah0));

            unsigned int ah1 = 0u;
            ah1 = amp_dot_word8_lop3_h2(q1.x, sm_x[1][0][lane], ah1);
            ah1 = amp_dot_word8_lop3_h2(q1.y, sm_x[1][1][lane], ah1);
            ah1 = amp_dot_word8_lop3_h2(q1.z, sm_x[1][2][lane], ah1);
            ah1 = amp_dot_word8_lop3_h2(q1.w, sm_x[1][3][lane], ah1);
            acc = fmaf(s1, fmaf(8.0f - z1, sx1, amp_h2_sum_to_f32(ah1)), acc);

            vals[k] = warp_reduce_sum(acc);
            stage = nxt_stage;
        }

        if (lane == 0) {
            float b_gate = bf16_to_f32(f32_to_bf16(vals[0]));
            float c_gate = bf16_to_f32(f32_to_bf16(vals[1]));
            float x_in   = bf16_to_f32(f32_to_bf16(vals[2]));
            unsigned short bx_h = f32_to_bf16(b_gate * x_in);

            unsigned short* st = conv_state + (long long)d * 7;
            const unsigned short* cw = conv_weight + (long long)d * 7;

            unsigned short s0 = st[1], s1 = st[2], s2 = st[3];
            unsigned short s3 = st[4], s4 = st[5], s5 = st[6], s6 = bx_h;
            st[0] = s0; st[1] = s1; st[2] = s2;
            st[3] = s3; st[4] = s4; st[5] = s5; st[6] = s6;

            float y = 0.0f;
            y = fmaf(bf16_to_f32(s0), bf16_to_f32(cw[0]), y);
            y = fmaf(bf16_to_f32(s1), bf16_to_f32(cw[1]), y);
            y = fmaf(bf16_to_f32(s2), bf16_to_f32(cw[2]), y);
            y = fmaf(bf16_to_f32(s3), bf16_to_f32(cw[3]), y);
            y = fmaf(bf16_to_f32(s4), bf16_to_f32(cw[4]), y);
            y = fmaf(bf16_to_f32(s5), bf16_to_f32(cw[5]), y);
            y = fmaf(bf16_to_f32(s6), bf16_to_f32(cw[6]), y);
            out[d] = f32_to_bf16(y * c_gate);
        }
    }
}
"""

_MOD: Optional[CudaModule] = None


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ptx_cache")
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = compile_and_load(
            name="lfm3_ampere_conv_attn_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def int4_gemv_bf16_b1_k2048_ampere(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Ampere 2-stage cp.async W4A16 GEMV for B=1, K=2048 (100% CUDAGraph-safe)."""
    N = int(qweight.shape[0])
    if out is None:
        out = torch.empty((1, N), device=x.device, dtype=torch.bfloat16)
    _get_mod().get_kernel("int4_gemv_bf16_b1_k2048_ampere_kernel").launch(
        (56, 1, 1),
        (256, 1, 1),
        (x, qweight, scales, zeros, out, int(N)),
    )
    return out


def fused_conv_inproj_shortconv_l7_ampere_w4a16(
    x_norm: torch.Tensor,
    qweight_bcx: torch.Tensor,
    scales_bcx: torch.Tensor,
    zeros_bcx: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Ampere 2-stage cp.async Fused Conv in_proj (6144x2048) + ShortConv L=7 (100% CUDAGraph-safe)."""
    D = int(x_norm.shape[-1])
    if out is None:
        out = torch.empty((1, D), device=x_norm.device, dtype=torch.bfloat16)
    _get_mod().get_kernel("fused_conv_inproj_shortconv_l7_ampere_w4a16_kernel").launch(
        (56, 1, 1),
        (256, 1, 1),
        (x_norm, qweight_bcx, scales_bcx, zeros_bcx, conv_state, conv_weight, out, int(D)),
    )
    return out


def _run_self_test() -> None:
    import torch.nn.functional as F
    from kernels import (
        fused_conv_inproj_shortconv_l7_w4a16,
        int4_gemv_bf16,
    )
    from quant_factor import pack_int4_group128

    torch.manual_seed(42)
    device = torch.device("cuda")

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.float().reshape(-1)
        b = b.float().reshape(-1)
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    def _bench_graph(fn, warmup=10, iters=300) -> float:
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

    x = torch.randn((1, 2048), device=device, dtype=torch.bfloat16)

    # 1. Benchmark int4_gemv_bf16_b1_k2048_ampere across LFM3 Conv/Attn shapes
    total_saved = 0.0
    for (name, N, count) in [
        ("out_proj/o_proj_2048x2048", 2048, 24),
        ("attn_qkvg_5120x2048",       5120, 11),
    ]:
        w_f = torch.randn((N, 2048), device=device, dtype=torch.bfloat16) * 0.03
        qw, sc, zr = pack_int4_group128(w_f)
        out_ref = torch.empty((1, N), device=device, dtype=torch.bfloat16)
        out_new = torch.empty((1, N), device=device, dtype=torch.bfloat16)

        int4_gemv_bf16(x, qw, sc, zr, out=out_ref)
        int4_gemv_bf16_b1_k2048_ampere(x, qw, sc, zr, out=out_new)

        c = cos(out_new, out_ref)
        max_abs = float((out_new.float() - out_ref.float()).abs().max().item())
        assert c >= 0.999999 and max_abs == 0.0, f"{name} mismatch: cos={c}, max_abs={max_abs}"

        us_ref = _bench_graph(lambda: int4_gemv_bf16(x, qw, sc, zr, out=out_ref))
        us_new = _bench_graph(lambda: int4_gemv_bf16_b1_k2048_ampere(x, qw, sc, zr, out=out_new))
        saved = (us_ref - us_new) * count
        total_saved += saved
        w_bytes = N * 1024 + 2 * N * 16 * 2
        print(
            f"[PASS] {name:26s}: cos={c:.7f} max_abs={max_abs:.5f} | "
            f"ref={us_ref:5.2f} us -> amp={us_new:5.2f} us ({w_bytes / (us_new * 1e3):5.1f} GB/s, {count}x saved={saved:+.1f} us)"
        )

    # 2. Benchmark fused_conv_inproj_shortconv_l7_ampere_w4a16 (13x)
    w_bcx_f = torch.randn((6144, 2048), device=device, dtype=torch.bfloat16) * 0.03
    qw_bcx, sc_bcx, zr_bcx = pack_int4_group128(w_bcx_f)
    st_init = torch.randn((1, 2048, 7), device=device, dtype=torch.bfloat16)
    cw = torch.randn((2048, 7), device=device, dtype=torch.bfloat16) * 0.1

    st_ref = st_init.clone()
    st_new = st_init.clone()
    c_ref = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)
    c_new = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)

    fused_conv_inproj_shortconv_l7_w4a16(x, qw_bcx, sc_bcx, zr_bcx, st_ref, cw, out=c_ref)
    fused_conv_inproj_shortconv_l7_ampere_w4a16(x, qw_bcx, sc_bcx, zr_bcx, st_new, cw, out=c_new)

    c_conv = cos(c_new, c_ref)
    max_conv = float((c_new.float() - c_ref.float()).abs().max().item())
    max_st = float((st_new.float() - st_ref.float()).abs().max().item())
    assert c_conv >= 0.999999 and max_conv == 0.0 and max_st == 0.0, f"Conv mismatch: {c_conv}, {max_conv}, {max_st}"

    us_c_ref = _bench_graph(lambda: fused_conv_inproj_shortconv_l7_w4a16(x, qw_bcx, sc_bcx, zr_bcx, st_ref, cw, out=c_ref))
    us_c_new = _bench_graph(lambda: fused_conv_inproj_shortconv_l7_ampere_w4a16(x, qw_bcx, sc_bcx, zr_bcx, st_new, cw, out=c_new))
    saved_c = (us_c_ref - us_c_new) * 13.0
    total_saved += saved_c
    w_bcx_bytes = 6144 * 1024 + 2 * 6144 * 16 * 2
    print(
        f"[PASS] conv_inproj_l7_6144x2048  : cos={c_conv:.7f} max_abs={max_conv:.5f} | "
        f"ref={us_c_ref:5.2f} us -> amp={us_c_new:5.2f} us ({w_bcx_bytes / (us_c_new * 1e3):5.1f} GB/s, 13x saved={saved_c:+.1f} us)"
    )
    print(f"[SUMMARY] Total 48 Conv/Attn GEMVs CUDAGraph delta: {total_saved:+.1f} us/tok (0-ULP bit-exact!)")


__all__ = [
    "int4_gemv_bf16_b1_k2048_ampere",
    "fused_conv_inproj_shortconv_l7_ampere_w4a16",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
