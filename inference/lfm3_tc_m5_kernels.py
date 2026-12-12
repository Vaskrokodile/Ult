"""LFM3-1.7B sm_86 INT8 Tensor Core (mma.sync.aligned.m16n8k32) + Ampere cp.async
2-Stage Double-Buffered M=4..8 Verifier Megakernels (NVRTC 12.4, CUDAGraph-safe).

Uses LFM3's exact W4 Group-128 weight layout from `quant_factor.pack_int4_group128`:
  - w_q4: int32 [N, K // 8]    (8 consecutive unsigned 4-bit nibbles q in [0..15])
  - w_sc: bfloat16 [N, K // 128]
  - w_zr: bfloat16 [N, K // 128]
  - Exact dequant: w = (q - zr) * sc = sc * q + (-sc * zr)

Uses self-contained sequential BlockQ8_1 activations ([M, K // 32 * 36] uint8):
  - Bytes 0..1:  half d  (scale)
  - Bytes 2..3:  half s  (= d * sum(qs), exact group sum of x)
  - Bytes 4..35: int8 qs[32] (sequential 32 quantized activations)

Exports:
  - quantize_x_q8_1_m8
  - rmsnorm_q8_1_m8
  - lfm3_w4_tc_gemv_m8
  - lfm3_w4_tc_fused_gate_up_swiglu_q8_m8
"""

from __future__ import annotations

import argparse
import ctypes
import os
from typing import Optional

import torch

from cuda_runtime import CudaModule, compile_and_load

Q8_1_BLOCK_BYTES = 36

_CUDA_SOURCE = r"""
// ============================================================================
// Helpers: f16 <-> f32, sm_86 cp.async.cg.shared.global, mma.m16n8k32.s8
// ============================================================================
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float out;
    asm volatile("cvt.f32.f16 %0, %1;\n" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short out;
    asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ unsigned int smem_u32addr(const void* smem_ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
                 : "=r"(addr) : "l"(smem_ptr));
    return addr;
}

__device__ __forceinline__ void cp_async_cg_16(unsigned int smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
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

// Unpack 4 consecutive unsigned 4-bit nibbles in low 16 bits of u16 -> packed int8x4
__device__ __forceinline__ unsigned int unpack_u4x4_seq(unsigned int u16) {
    return (u16 & 0x000Fu)
         | ((u16 & 0x00F0u) << 4)
         | ((u16 & 0x0F00u) << 8)
         | ((u16 & 0xF000u) << 12);
}

__device__ __forceinline__ float silu_exact(float x) {
    return x / (1.0f + expf(-x));
}

// Warp-level Group-32 sequential BlockQ8_1 quantization (1 lane = 1 element)
__device__ __forceinline__ void warp_quantize_q8_1_seq(
    float val,
    unsigned char* __restrict__ dst_blk
) {
    int lane = threadIdx.x & 31;
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off);
    }

    if (lane == 0) {
        *(unsigned short*)(dst_blk + 0) = f32_to_f16(d);
        *(unsigned short*)(dst_blk + 2) = f32_to_f16(d * (float)sum_q);
    }
    dst_blk[4 + lane] = (unsigned char)((signed char)q);
}

// ============================================================================
// 1. Standalone BlockQ8_1 Quantizer (BF16 [M, K] -> BlockQ8_1 [M, (K/32)*36])
// ============================================================================
extern "C" __global__ void quantize_x_q8_1_bf16_kernel(
    const unsigned short* __restrict__ x,
    unsigned char* __restrict__ out_q8,
    int M,
    int K
) {
    int n_g32 = K >> 5;
    int blk_id = blockIdx.x;
    int tok = blk_id / n_g32;
    int g32 = blk_id - tok * n_g32;
    if (tok >= M) return;

    int lane = threadIdx.x & 31;
    float v = bf16_to_f32(x[(long long)tok * K + (g32 << 5) + lane]);
    unsigned char* dst = out_q8 + ((long long)tok * n_g32 + g32) * 36;
    warp_quantize_q8_1_seq(v, dst);
}

// ============================================================================
// 2. Fused RMSNorm + BlockQ8_1 Quantizer (BF16 [M, K] -> BlockQ8_1 [M, (K/32)*36])
//    grid = (M,), block = (256,)
// ============================================================================
extern "C" __global__ void rmsnorm_q8_1_bf16_kernel(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ norm_w,
    unsigned char* __restrict__ out_q8,
    int K,
    float eps
) {
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const unsigned short* x_row = x + (long long)tok * K;
    float ss = 0.0f;
    for (int i = tid; i < K; i += 256) {
        float v = bf16_to_f32(x_row[i]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float smem_ss[8];
    if (lane == 0) smem_ss[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float s = (lane < 8) ? smem_ss[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (lane == 0) smem_ss[0] = rsqrtf(s / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = smem_ss[0];

    int n_g32 = K >> 5;
    unsigned char* out_row = out_q8 + (long long)tok * n_g32 * 36;
    for (int g32 = warp_id; g32 < n_g32; g32 += 8) {
        int col = (g32 << 5) + lane;
        float v = bf16_to_f32(x_row[col]) * inv_rms * bf16_to_f32(norm_w[col]);
        warp_quantize_q8_1_seq(v, out_row + g32 * 36);
    }
}

// ============================================================================
// 3. LFM3 W4 Group-128 Tensor Core GEMV (M = 1..8, 2-Stage cp.async + mma.m16n8k32)
//    grid = ((N + 63) / 64,), block = (128,) [4 warps = 64 output rows/CTA]
//    Each K-tile = 128 elements (1 Group-128 = 4 BlockQ8_1 = 4 mma.m16n8k32).
// ============================================================================
template<int ADD_RES>
__device__ __forceinline__ void lfm3_w4_tc_gemv_m8_impl(
    const unsigned int* __restrict__ w_q4,      // [N, K // 8] uint32
    const unsigned short* __restrict__ w_sc,    // [N, K // 128] bf16
    const unsigned short* __restrict__ w_zr,    // [N, K // 128] bf16
    const unsigned char* __restrict__ x_q8,     // [M, (K // 32) * 36] uint8
    unsigned short* __restrict__ out_bf16,      // [M, N] bf16
    int N,
    int K,
    int M
) {
    int base_row = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;  // 0..7
    int t = lane & 3;   // 0..3

    int n_g128 = K >> 7;
    int n_g32 = K >> 5;
    int row_stride_u32 = K >> 3;
    int x_tok_stride = n_g32 * 36;

    // 2-stage double-buffered SMEM:
    // smem_w: 2 * 64 * 16 uint32 = 8192 B (64 B / row = 4 uint4 / row)
    // smem_x_qs: 2 * 8 * 4 * 8 uint32 = 2048 B
    // smem_x_ds: 2 * 8 * 4 * 2 float = 512 B
    __shared__ __align__(16) unsigned int smem_w[2][64][16];
    __shared__ __align__(16) unsigned int smem_x_qs[2][8][4][8];
    __shared__ float smem_x_ds[2][8][4][2];

    auto issue_w_tile = [&](int stage, int g128) {
        // 128 threads x 2 uint4s = 256 uint4s = 64 rows x 4 uint4s
        int r0 = tid >> 2;          // 0..31
        int c4 = tid & 3;           // 0..3
        int gr0 = base_row + r0;
        if (gr0 >= N) gr0 = N - 1;
        unsigned int dst0 = smem_u32addr(&smem_w[stage][r0][c4 << 2]);
        const void* src0 = (const void*)(w_q4 + (long long)gr0 * row_stride_u32 + (g128 << 4) + (c4 << 2));
        cp_async_cg_16(dst0, src0);

        int r1 = r0 + 32;           // 32..63
        int gr1 = base_row + r1;
        if (gr1 >= N) gr1 = N - 1;
        unsigned int dst1 = smem_u32addr(&smem_w[stage][r1][c4 << 2]);
        const void* src1 = (const void*)(w_q4 + (long long)gr1 * row_stride_u32 + (g128 << 4) + (c4 << 2));
        cp_async_cg_16(dst1, src1);
    };

    auto load_x_tile = [&](int stage, int g128) {
        // 128 threads load 8 tokens x 4 sub-blocks x 8 uint32 (2 uint32 per thread)
        int tok = tid >> 4;         // 0..7
        int sb = (tid >> 2) & 3;    // 0..3
        int q2 = tid & 3;           // 0..3 -> uint32 indices (2*q2, 2*q2+1)
        if (tok < M) {
            const unsigned char* blk = x_q8 + (long long)tok * x_tok_stride + ((g128 << 2) + sb) * 36;
            const unsigned int* qs_ptr = (const unsigned int*)(blk + 4);
            smem_x_qs[stage][tok][sb][q2 * 2 + 0] = __ldg(qs_ptr + q2 * 2 + 0);
            smem_x_qs[stage][tok][sb][q2 * 2 + 1] = __ldg(qs_ptr + q2 * 2 + 1);
            if (q2 == 0) {
                smem_x_ds[stage][tok][sb][0] = f16_to_f32(__ldg((const unsigned short*)(blk + 0)));
                smem_x_ds[stage][tok][sb][1] = f16_to_f32(__ldg((const unsigned short*)(blk + 2)));
            }
        } else {
            smem_x_qs[stage][tok][sb][q2 * 2 + 0] = 0u;
            smem_x_qs[stage][tok][sb][q2 * 2 + 1] = 0u;
            if (q2 == 0) {
                smem_x_ds[stage][tok][sb][0] = 0.0f;
                smem_x_ds[stage][tok][sb][1] = 0.0f;
            }
        }
    };

    // Prologue
    issue_w_tile(0, 0);
    cp_async_commit();
    load_x_tile(0, 0);
    if (n_g128 > 1) {
        issue_w_tile(1, 1);
        cp_async_commit();
        cp_async_wait_1();
    } else {
        cp_async_wait_0();
    }
    __syncthreads();

    int local_r0 = warp_id * 16 + g;
    int local_r1 = local_r0 + 8;
    int row0 = base_row + local_r0;
    int row1 = base_row + local_r1;
    int r0_safe = (row0 < N) ? row0 : (N - 1);
    int r1_safe = (row1 < N) ? row1 : (N - 1);

    int tok0 = t * 2;
    int tok1 = tok0 + 1;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g128 = 0; g128 < n_g128; ++g128) {
        int cur = g128 & 1;
        int nxt = cur ^ 1;

        float sc0 = bf16_to_f32(__ldg(w_sc + (long long)r0_safe * n_g128 + g128));
        float zr0 = bf16_to_f32(__ldg(w_zr + (long long)r0_safe * n_g128 + g128));
        float mn0 = -sc0 * zr0;

        float sc1 = bf16_to_f32(__ldg(w_sc + (long long)r1_safe * n_g128 + g128));
        float zr1 = bf16_to_f32(__ldg(w_zr + (long long)r1_safe * n_g128 + g128));
        float mn1 = -sc1 * zr1;

        const unsigned short* wr0_u16 = (const unsigned short*)(&smem_w[cur][local_r0][0]);
        const unsigned short* wr1_u16 = (const unsigned short*)(&smem_w[cur][local_r1][0]);

        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int u16_off = sb * 8;
            unsigned int a0 = unpack_u4x4_seq((unsigned int)wr0_u16[u16_off + t]);
            unsigned int a1 = unpack_u4x4_seq((unsigned int)wr1_u16[u16_off + t]);
            unsigned int a2 = unpack_u4x4_seq((unsigned int)wr0_u16[u16_off + 4 + t]);
            unsigned int a3 = unpack_u4x4_seq((unsigned int)wr1_u16[u16_off + 4 + t]);

            unsigned int b0 = smem_x_qs[cur][g][sb][t];
            unsigned int b1 = smem_x_qs[cur][g][sb][4 + t];

            int d0, d1, d2, d3;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

            float dx0 = smem_x_ds[cur][tok0][sb][0];
            float sx0 = smem_x_ds[cur][tok0][sb][1];
            float dx1 = smem_x_ds[cur][tok1][sb][0];
            float sx1 = smem_x_ds[cur][tok1][sb][1];

            acc0 = fmaf(sc0 * dx0, (float)d0, fmaf(mn0, sx0, acc0));
            acc1 = fmaf(sc0 * dx1, (float)d1, fmaf(mn0, sx1, acc1));
            acc2 = fmaf(sc1 * dx0, (float)d2, fmaf(mn1, sx0, acc2));
            acc3 = fmaf(sc1 * dx1, (float)d3, fmaf(mn1, sx1, acc3));
        }

        if (g128 + 1 < n_g128) {
            load_x_tile(nxt, g128 + 1);
            __syncthreads();
            if (g128 + 2 < n_g128) {
                issue_w_tile(cur, g128 + 2);
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
            __syncthreads();
        }
    }

    if (row0 < N) {
        if (tok0 < M) {
            unsigned short* p = out_bf16 + (long long)tok0 * N + row0;
            float v = ADD_RES ? (bf16_to_f32(*p) + acc0) : acc0;
            *p = f32_to_bf16(v);
        }
        if (tok1 < M) {
            unsigned short* p = out_bf16 + (long long)tok1 * N + row0;
            float v = ADD_RES ? (bf16_to_f32(*p) + acc1) : acc1;
            *p = f32_to_bf16(v);
        }
    }
    if (row1 < N) {
        if (tok0 < M) {
            unsigned short* p = out_bf16 + (long long)tok0 * N + row1;
            float v = ADD_RES ? (bf16_to_f32(*p) + acc2) : acc2;
            *p = f32_to_bf16(v);
        }
        if (tok1 < M) {
            unsigned short* p = out_bf16 + (long long)tok1 * N + row1;
            float v = ADD_RES ? (bf16_to_f32(*p) + acc3) : acc3;
            *p = f32_to_bf16(v);
        }
    }
}

extern "C" __global__ void lfm3_w4_tc_gemv_m8_kernel(
    const unsigned int* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_zr,
    const unsigned char* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16,
    int N, int K, int M
) {
    lfm3_w4_tc_gemv_m8_impl<0>(w_q4, w_sc, w_zr, x_q8, out_bf16, N, K, M);
}

extern "C" __global__ void lfm3_w4_tc_gemv_add_res_m8_kernel(
    const unsigned int* __restrict__ w_q4,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_zr,
    const unsigned char* __restrict__ x_q8,
    unsigned short* __restrict__ out_bf16,
    int N, int K, int M
) {
    lfm3_w4_tc_gemv_m8_impl<1>(w_q4, w_sc, w_zr, x_q8, out_bf16, N, K, M);
}

// ============================================================================
// 4. LFM3 W4 Group-128 Fused Gate + Up + SwiGLU + BlockQ8_1 Quantize (M = 1..8)
//    1-Read X across both W1 and W3, 2-Stage cp.async + mma.m16n8k32.
//    grid = ((N + 63) / 64,), block = (128,) [4 warps = 64 rows = 2 Group-32 blks]
// ============================================================================
extern "C" __global__ void lfm3_w4_tc_fused_gate_up_swiglu_q8_m8_kernel(
    const unsigned int* __restrict__ w1_q4,     // [N, K // 8]
    const unsigned short* __restrict__ w1_sc,   // [N, K // 128]
    const unsigned short* __restrict__ w1_zr,   // [N, K // 128]
    const unsigned int* __restrict__ w3_q4,     // [N, K // 8]
    const unsigned short* __restrict__ w3_sc,   // [N, K // 128]
    const unsigned short* __restrict__ w3_zr,   // [N, K // 128]
    const unsigned char* __restrict__ x_q8,     // [M, (K // 32) * 36]
    unsigned char* __restrict__ out_q8,         // [M, (N // 32) * 36]
    int N,
    int K,
    int M
) {
    int base_row = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;  // 0..7
    int t = lane & 3;   // 0..3

    int n_g128 = K >> 7;
    int n_g32 = K >> 5;
    int row_stride_u32 = K >> 3;
    int x_tok_stride = n_g32 * 36;

    // 2-stage double-buffered SMEM for W1 + W3 (16 KB) + X (2.5 KB) = 18.5 KB
    __shared__ __align__(16) unsigned int smem_w1[2][64][16];
    __shared__ __align__(16) unsigned int smem_w3[2][64][16];
    __shared__ __align__(16) unsigned int smem_x_qs[2][8][4][8];
    __shared__ float smem_x_ds[2][8][4][2];

    auto issue_w13_tile = [&](int stage, int g128) {
        int r0 = tid >> 2;
        int c4 = tid & 3;
        int gr0 = base_row + r0;
        if (gr0 >= N) gr0 = N - 1;
        int r1 = r0 + 32;
        int gr1 = base_row + r1;
        if (gr1 >= N) gr1 = N - 1;

        long long off0 = (long long)gr0 * row_stride_u32 + (g128 << 4) + (c4 << 2);
        long long off1 = (long long)gr1 * row_stride_u32 + (g128 << 4) + (c4 << 2);

        cp_async_cg_16(smem_u32addr(&smem_w1[stage][r0][c4 << 2]), (const void*)(w1_q4 + off0));
        cp_async_cg_16(smem_u32addr(&smem_w1[stage][r1][c4 << 2]), (const void*)(w1_q4 + off1));
        cp_async_cg_16(smem_u32addr(&smem_w3[stage][r0][c4 << 2]), (const void*)(w3_q4 + off0));
        cp_async_cg_16(smem_u32addr(&smem_w3[stage][r1][c4 << 2]), (const void*)(w3_q4 + off1));
    };

    auto load_x_tile = [&](int stage, int g128) {
        int tok = tid >> 4;
        int sb = (tid >> 2) & 3;
        int q2 = tid & 3;
        if (tok < M) {
            const unsigned char* blk = x_q8 + (long long)tok * x_tok_stride + ((g128 << 2) + sb) * 36;
            const unsigned int* qs_ptr = (const unsigned int*)(blk + 4);
            smem_x_qs[stage][tok][sb][q2 * 2 + 0] = __ldg(qs_ptr + q2 * 2 + 0);
            smem_x_qs[stage][tok][sb][q2 * 2 + 1] = __ldg(qs_ptr + q2 * 2 + 1);
            if (q2 == 0) {
                smem_x_ds[stage][tok][sb][0] = f16_to_f32(__ldg((const unsigned short*)(blk + 0)));
                smem_x_ds[stage][tok][sb][1] = f16_to_f32(__ldg((const unsigned short*)(blk + 2)));
            }
        } else {
            smem_x_qs[stage][tok][sb][q2 * 2 + 0] = 0u;
            smem_x_qs[stage][tok][sb][q2 * 2 + 1] = 0u;
            if (q2 == 0) {
                smem_x_ds[stage][tok][sb][0] = 0.0f;
                smem_x_ds[stage][tok][sb][1] = 0.0f;
            }
        }
    };

    // Prologue
    issue_w13_tile(0, 0);
    cp_async_commit();
    load_x_tile(0, 0);
    if (n_g128 > 1) {
        issue_w13_tile(1, 1);
        cp_async_commit();
        cp_async_wait_1();
    } else {
        cp_async_wait_0();
    }
    __syncthreads();

    int local_r0 = warp_id * 16 + g;
    int local_r1 = local_r0 + 8;
    int row0 = base_row + local_r0;
    int row1 = base_row + local_r1;
    int r0_safe = (row0 < N) ? row0 : (N - 1);
    int r1_safe = (row1 < N) ? row1 : (N - 1);

    int tok0 = t * 2;
    int tok1 = tok0 + 1;

    float g_acc0 = 0.0f, g_acc1 = 0.0f, g_acc2 = 0.0f, g_acc3 = 0.0f;
    float u_acc0 = 0.0f, u_acc1 = 0.0f, u_acc2 = 0.0f, u_acc3 = 0.0f;

    for (int g128 = 0; g128 < n_g128; ++g128) {
        int cur = g128 & 1;
        int nxt = cur ^ 1;

        float g_sc0 = bf16_to_f32(__ldg(w1_sc + (long long)r0_safe * n_g128 + g128));
        float g_mn0 = -g_sc0 * bf16_to_f32(__ldg(w1_zr + (long long)r0_safe * n_g128 + g128));
        float g_sc1 = bf16_to_f32(__ldg(w1_sc + (long long)r1_safe * n_g128 + g128));
        float g_mn1 = -g_sc1 * bf16_to_f32(__ldg(w1_zr + (long long)r1_safe * n_g128 + g128));

        float u_sc0 = bf16_to_f32(__ldg(w3_sc + (long long)r0_safe * n_g128 + g128));
        float u_mn0 = -u_sc0 * bf16_to_f32(__ldg(w3_zr + (long long)r0_safe * n_g128 + g128));
        float u_sc1 = bf16_to_f32(__ldg(w3_sc + (long long)r1_safe * n_g128 + g128));
        float u_mn1 = -u_sc1 * bf16_to_f32(__ldg(w3_zr + (long long)r1_safe * n_g128 + g128));

        const unsigned short* w1_r0 = (const unsigned short*)(&smem_w1[cur][local_r0][0]);
        const unsigned short* w1_r1 = (const unsigned short*)(&smem_w1[cur][local_r1][0]);
        const unsigned short* w3_r0 = (const unsigned short*)(&smem_w3[cur][local_r0][0]);
        const unsigned short* w3_r1 = (const unsigned short*)(&smem_w3[cur][local_r1][0]);

        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int u16_off = sb * 8;
            unsigned int b0 = smem_x_qs[cur][g][sb][t];
            unsigned int b1 = smem_x_qs[cur][g][sb][4 + t];

            float dx0 = smem_x_ds[cur][tok0][sb][0];
            float sx0 = smem_x_ds[cur][tok0][sb][1];
            float dx1 = smem_x_ds[cur][tok1][sb][0];
            float sx1 = smem_x_ds[cur][tok1][sb][1];

            // W1 (gate)
            {
                unsigned int a0 = unpack_u4x4_seq((unsigned int)w1_r0[u16_off + t]);
                unsigned int a1 = unpack_u4x4_seq((unsigned int)w1_r1[u16_off + t]);
                unsigned int a2 = unpack_u4x4_seq((unsigned int)w1_r0[u16_off + 4 + t]);
                unsigned int a3 = unpack_u4x4_seq((unsigned int)w1_r1[u16_off + 4 + t]);
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                g_acc0 = fmaf(g_sc0 * dx0, (float)d0, fmaf(g_mn0, sx0, g_acc0));
                g_acc1 = fmaf(g_sc0 * dx1, (float)d1, fmaf(g_mn0, sx1, g_acc1));
                g_acc2 = fmaf(g_sc1 * dx0, (float)d2, fmaf(g_mn1, sx0, g_acc2));
                g_acc3 = fmaf(g_sc1 * dx1, (float)d3, fmaf(g_mn1, sx1, g_acc3));
            }
            // W3 (up) — reuses b0, b1, dx0, sx0, dx1, sx1 in registers!
            {
                unsigned int a0 = unpack_u4x4_seq((unsigned int)w3_r0[u16_off + t]);
                unsigned int a1 = unpack_u4x4_seq((unsigned int)w3_r1[u16_off + t]);
                unsigned int a2 = unpack_u4x4_seq((unsigned int)w3_r0[u16_off + 4 + t]);
                unsigned int a3 = unpack_u4x4_seq((unsigned int)w3_r1[u16_off + 4 + t]);
                int d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                u_acc0 = fmaf(u_sc0 * dx0, (float)d0, fmaf(u_mn0, sx0, u_acc0));
                u_acc1 = fmaf(u_sc0 * dx1, (float)d1, fmaf(u_mn0, sx1, u_acc1));
                u_acc2 = fmaf(u_sc1 * dx0, (float)d2, fmaf(u_mn1, sx0, u_acc2));
                u_acc3 = fmaf(u_sc1 * dx1, (float)d3, fmaf(u_mn1, sx1, u_acc3));
            }
        }

        if (g128 + 1 < n_g128) {
            load_x_tile(nxt, g128 + 1);
            __syncthreads();
            if (g128 + 2 < n_g128) {
                issue_w13_tile(cur, g128 + 2);
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
            __syncthreads();
        }
    }

    // Reuse smem_w1[0] as float smem_act[8][64] (2048 B <= 4096 B!)
    __syncthreads();
    float* smem_act = (float*)(&smem_w1[0][0][0]);

    smem_act[tok0 * 64 + local_r0] = silu_exact(g_acc0) * u_acc0;
    smem_act[tok1 * 64 + local_r0] = silu_exact(g_acc1) * u_acc1;
    smem_act[tok0 * 64 + local_r1] = silu_exact(g_acc2) * u_acc2;
    smem_act[tok1 * 64 + local_r1] = silu_exact(g_acc3) * u_acc3;
    __syncthreads();

    // 4 warps quantize M * 2 Group-32 blocks into out_q8 [M, (N/32)*36]
    int out_n_g32 = N >> 5;
    int base_g32 = base_row >> 5;
    int total_tasks = M * 2;
    for (int task = warp_id; task < total_tasks; task += 4) {
        int tok = task >> 1;
        int half_grp = task & 1; // 0 -> rows 0..31, 1 -> rows 32..63
        int g32_out = base_g32 + half_grp;
        if (g32_out < out_n_g32) {
            float v = smem_act[tok * 64 + (half_grp << 5) + lane];
            unsigned char* dst = out_q8 + ((long long)tok * out_n_g32 + g32_out) * 36;
            warp_quantize_q8_1_seq(v, dst);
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
            name="lfm3_tc_m5_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def quantize_x_q8_1_m8(
    x_bf16: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Quantize BF16 [M, K] (or [K]) into sequential BlockQ8_1 [M, (K//32)*36] uint8."""
    assert x_bf16.is_cuda and x_bf16.dtype == torch.bfloat16
    is_1d = x_bf16.ndim == 1
    x2 = x_bf16.unsqueeze(0) if is_1d else x_bf16
    M, K = int(x2.shape[0]), int(x2.shape[1])
    assert K % 32 == 0
    n_g32 = K // 32
    row_bytes = n_g32 * Q8_1_BLOCK_BYTES
    if out_q8 is None:
        out_q8 = torch.empty((M, row_bytes), device=x_bf16.device, dtype=torch.uint8)
    mod = _get_mod()
    mod.get_kernel("quantize_x_q8_1_bf16_kernel").launch(
        (M * n_g32, 1, 1),
        (32, 1, 1),
        (x2, out_q8, int(M), int(K)),
    )
    return out_q8.squeeze(0) if is_1d else out_q8


def rmsnorm_q8_1_m8(
    x_bf16: torch.Tensor,
    norm_w_bf16: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused RMSNorm + BlockQ8_1 quantizer for BF16 [M, K] (100% CUDAGraph-safe)."""
    assert x_bf16.is_cuda and x_bf16.dtype == torch.bfloat16
    assert norm_w_bf16.is_cuda and norm_w_bf16.dtype == torch.bfloat16
    is_1d = x_bf16.ndim == 1
    x2 = x_bf16.unsqueeze(0) if is_1d else x_bf16
    M, K = int(x2.shape[0]), int(x2.shape[1])
    assert K % 32 == 0
    row_bytes = (K // 32) * Q8_1_BLOCK_BYTES
    if out_q8 is None:
        out_q8 = torch.empty((M, row_bytes), device=x_bf16.device, dtype=torch.uint8)
    mod = _get_mod()
    mod.get_kernel("rmsnorm_q8_1_bf16_kernel").launch(
        (M, 1, 1),
        (256, 1, 1),
        (x2, norm_w_bf16, out_q8, int(K), float(eps)),
    )
    return out_q8.squeeze(0) if is_1d else out_q8


def lfm3_w4_tc_gemv_m8(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_zr: torch.Tensor,
    x_q8_m: torch.Tensor,
    out_bf16_m: torch.Tensor,
    N: int,
    K: int,
    add_res: bool = False,
) -> torch.Tensor:
    """1-Read sm_86 INT8 Tensor Core (mma.m16n8k32 + 2-stage cp.async) W4 Group-128 GEMV
    for M in 1..8 tokens (zero-padding unused token slots in SMEM).

    Args:
        w_q4:       int32 [N, K // 8]   (from quant_factor.pack_int4_group128)
        w_sc:       bfloat16 [N, K // 128]
        w_zr:       bfloat16 [N, K // 128]
        x_q8_m:     uint8 [M, (K // 32) * 36] sequential BlockQ8_1
        out_bf16_m: bfloat16 [M, N] (in-place added if add_res=True)
    """
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    M = 1 if x_q8_m.ndim == 1 else int(x_q8_m.shape[0])
    assert 1 <= M <= 8, f"Expected 1 <= M <= 8, got {M}"
    mod = _get_mod()
    kname = "lfm3_w4_tc_gemv_add_res_m8_kernel" if add_res else "lfm3_w4_tc_gemv_m8_kernel"
    mod.get_kernel(kname).launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (w_q4, w_sc, w_zr, x_q8_m, out_bf16_m, int(N), int(K), int(M)),
    )
    return out_bf16_m


def lfm3_w4_tc_fused_gate_up_swiglu_q8_m8(
    w1_q4: torch.Tensor,
    w1_sc: torch.Tensor,
    w1_zr: torch.Tensor,
    w3_q4: torch.Tensor,
    w3_sc: torch.Tensor,
    w3_zr: torch.Tensor,
    x_q8_m: torch.Tensor,
    out_q8_m: torch.Tensor,
    N: int = 8192,
    K: int = 2048,
) -> torch.Tensor:
    """1-Read sm_86 INT8 Tensor Core Fused W1 + W3 + SwiGLU + BlockQ8_1 Quantize (M in 1..8)."""
    assert K % 128 == 0 and N % 32 == 0
    M = 1 if x_q8_m.ndim == 1 else int(x_q8_m.shape[0])
    assert 1 <= M <= 8, f"Expected 1 <= M <= 8, got {M}"
    mod = _get_mod()
    mod.get_kernel("lfm3_w4_tc_fused_gate_up_swiglu_q8_m8_kernel").launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (w1_q4, w1_sc, w1_zr, w3_q4, w3_sc, w3_zr, x_q8_m, out_q8_m, int(N), int(K), int(M)),
    )
    return out_q8_m


def _dequant_q8_1_seq(q8_u8: torch.Tensor) -> torch.Tensor:
    M = q8_u8.shape[0]
    b = q8_u8.view(M, -1, 36)
    d = b[:, :, 0:2].contiguous().view(torch.float16).float()
    qs = b[:, :, 4:36].contiguous().view(torch.int8).float()
    return (qs * d).reshape(M, -1)


def _run_self_test() -> None:
    import torch.nn.functional as F
    from quant_factor import dequant_int4_group128, pack_int4_group128

    torch.manual_seed(42)
    device = torch.device("cuda")

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.float().reshape(-1)
        b = b.float().reshape(-1)
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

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

    for M in (5, 8):
        # 1. Test RMSNorm + Q8_1
        x = torch.randn((M, 2048), device=device, dtype=torch.bfloat16)
        nw = torch.randn((2048,), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        x_q8 = rmsnorm_q8_1_m8(x, nw, eps=1e-5)
        x_norm_ref = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw.float()
        c_rmsn = cos(_dequant_q8_1_seq(x_q8), x_norm_ref)
        assert c_rmsn >= 0.9999, f"M={M} rmsnorm_q8_1 cos={c_rmsn}"

        # 2. Test lfm3_w4_tc_gemv_m8 on K=2048 (qkvg/in_proj: N=6144, K=2048) & K=8192 (w2: N=2048, K=8192)
        for (name, N, K) in [("in_proj_6144x2048", 6144, 2048), ("w2_2048x8192", 2048, 8192), ("w2_2048x7680", 2048, 7680)]:
            w_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.03
            wq, wsc, wzr = pack_int4_group128(w_f)
            w_dq = dequant_int4_group128(wq, wsc, wzr)
            xm = torch.randn((M, K), device=device, dtype=torch.bfloat16)
            xm_q8 = quantize_x_q8_1_m8(xm)
            out = torch.empty((M, N), device=device, dtype=torch.bfloat16)
            lfm3_w4_tc_gemv_m8(wq, wsc, wzr, xm_q8, out, N, K, add_res=False)
            ref = xm.float() @ w_dq.float().t()
            c = cos(out, ref)
            assert c >= 0.99995, f"M={M} {name} cos={c}"
            us = _bench_graph(lambda: lfm3_w4_tc_gemv_m8(wq, wsc, wzr, xm_q8, out, N, K, add_res=False))
            w_bytes = N * (K // 2) + 2 * N * (K // 128) * 2
            print(f"[PASS] M={M} {name:20s}: cos={c:.7f} | {us:6.2f} us ({w_bytes / (us * 1e3):5.1f} GB/s)")

        # 3. Test lfm3_w4_tc_fused_gate_up_swiglu_q8_m8 (N=8192, K=2048 & N=7680, K=2048)
        for N in (7680, 8192):
            K = 2048
            w1_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.03
            w3_f = torch.randn((N, K), device=device, dtype=torch.bfloat16) * 0.03
            w1q, w1s, w1z = pack_int4_group128(w1_f)
            w3q, w3s, w3z = pack_int4_group128(w3_f)
            w1_dq = dequant_int4_group128(w1q, w1s, w1z)
            w3_dq = dequant_int4_group128(w3q, w3s, w3z)

            xm = torch.randn((M, K), device=device, dtype=torch.bfloat16)
            xm_q8 = quantize_x_q8_1_m8(xm)
            out_q8 = torch.empty((M, (N // 32) * Q8_1_BLOCK_BYTES), device=device, dtype=torch.uint8)
            lfm3_w4_tc_fused_gate_up_swiglu_q8_m8(w1q, w1s, w1z, w3q, w3s, w3z, xm_q8, out_q8, N=N, K=K)

            g_ref = xm.float() @ w1_dq.float().t()
            u_ref = xm.float() @ w3_dq.float().t()
            act_ref = F.silu(g_ref) * u_ref
            c = cos(_dequant_q8_1_seq(out_q8), act_ref)
            assert c >= 0.99995, f"M={M} fused_gate_up N={N} cos={c}"
            us = _bench_graph(lambda: lfm3_w4_tc_fused_gate_up_swiglu_q8_m8(w1q, w1s, w1z, w3q, w3s, w3z, xm_q8, out_q8, N=N, K=K))
            w_bytes = 2 * (N * (K // 2) + 2 * N * (K // 128) * 2)
            print(f"[PASS] M={M} fused_gate_up_{N}x2048: cos={c:.7f} | {us:6.2f} us ({w_bytes / (us * 1e3):5.1f} GB/s)")

        # 4. Estimate 24L M=5/8 verify total GEMV time
        print(f"[PASS] M={M} ALL LFM3 Tensor Core mma.m16n8k32 + cp.async tests PASSED!")


__all__ = [
    "Q8_1_BLOCK_BYTES",
    "quantize_x_q8_1_m8",
    "rmsnorm_q8_1_m8",
    "lfm3_w4_tc_gemv_m8",
    "lfm3_w4_tc_fused_gate_up_swiglu_q8_m8",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
