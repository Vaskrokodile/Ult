"""Track 3 (Qwen4-35B-A3B) Wave 13 CUDA Megakernels for sm_86 (RTX 3060, NVRTC 12.4).

100% header-free NVRTC 12.4 + nvcuda.dll, 100% CUDAGraph-safe, PTX cache under E:.

Implemented kernels:
  1. Asymmetric Group-32 Q5_1 (6.0 bpw: 362 MB -> 234 MB, -128 MB/tok vs Q8_0, cos >= 0.9994):
     - `quantize_q5_1_g32_gpu`, `dequantize_q5_1_g32_gpu`
     - `hc_q5_1_down_silu_q8_1` (drop-in replacement for `hc_w4_down_silu_q8_1` / Q8_0 `hc_down_inject`, T in 1..4)
  2. Exact-Zero Sparse IQ2_S MoE `down_proj` (|act| < 1e-3) + 2-Stage Ampere `cp.async` Prefetch:
     - `quantize_x_q8_1_sparse_zero` (dead-zone zeroing + sequential BlockQ8_1)
     - `moe_iq2_s_down_sparse_cpasync` (2-row ping-pong cp.async prefetch + exact-zero 8-elem LUT skip, T in 1..4)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Tuple

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from cuda_runtime import CudaModule, compile_and_load

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"
Q8_1_BLOCK_BYTES = 36

_WAVE13_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];  // sequential: qs[k] = [q(4k+0), q(4k+1), q(4k+2), q(4k+3)]
};

__device__ __forceinline__ int w13_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float w13_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short w13_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float w13_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w13_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ unsigned int w13_smem_u32addr(const void* smem_ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(smem_ptr));
    return addr;
}

__device__ __forceinline__ void w13_cp_async_ca_4(void* smem_dst, const void* gmem_src) {
    unsigned int saddr = w13_smem_u32addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void w13_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void w13_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void w13_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void w13_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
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
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
        dst->qs[lane >> 2] = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        dst->d_f16 = w13_f32_to_f16(d_sc);
        dst->s_f16 = w13_f32_to_f16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// 1. Asymmetric Group-32 Q5_1 (6.0 bpw) Fused hc_q5_1_down_silu_q8_1
//    w = q * sc + mn, q in [0..31]:
//      lo4 = (v >> 0/4) & 0x0F0F0F0F
//      hi1 = ((qh >> (4*k)) & 0xF) * 0x02040810u & 0x10101010u
//    Grid:  (hc_lr / 32 + (has_inject ? 1 : 0), T)
//    Block: (1024,) -> 32 warps/CTA = 1 warp per output row!
// ============================================================================
__device__ __forceinline__ int q5_1_dot_g32(
    uint4 v,
    unsigned int qh,
    const BlockQ8_1* __restrict__ bq
) {
    int dot = 0;
    unsigned int w0 = (v.x & 0x0F0F0F0Fu)        | ((((qh >>  0) & 0xFu) * 0x02040810u) & 0x10101010u);
    unsigned int w1 = (v.y & 0x0F0F0F0Fu)        | ((((qh >>  4) & 0xFu) * 0x02040810u) & 0x10101010u);
    unsigned int w2 = (v.z & 0x0F0F0F0Fu)        | ((((qh >>  8) & 0xFu) * 0x02040810u) & 0x10101010u);
    unsigned int w3 = (v.w & 0x0F0F0F0Fu)        | ((((qh >> 12) & 0xFu) * 0x02040810u) & 0x10101010u);
    unsigned int w4 = ((v.x >> 4) & 0x0F0F0F0Fu) | ((((qh >> 16) & 0xFu) * 0x02040810u) & 0x10101010u);
    unsigned int w5 = ((v.y >> 4) & 0x0F0F0F0Fu) | ((((qh >> 20) & 0xFu) * 0x02040810u) & 0x10101010u);
    unsigned int w6 = ((v.z >> 4) & 0x0F0F0F0Fu) | ((((qh >> 24) & 0xFu) * 0x02040810u) & 0x10101010u);
    unsigned int w7 = ((v.w >> 4) & 0x0F0F0F0Fu) | ((((qh >> 28) & 0xFu) * 0x02040810u) & 0x10101010u);

    dot = w13_dp4a((int)w0, __ldg(&bq->qs[0]), dot);
    dot = w13_dp4a((int)w1, __ldg(&bq->qs[1]), dot);
    dot = w13_dp4a((int)w2, __ldg(&bq->qs[2]), dot);
    dot = w13_dp4a((int)w3, __ldg(&bq->qs[3]), dot);
    dot = w13_dp4a((int)w4, __ldg(&bq->qs[4]), dot);
    dot = w13_dp4a((int)w5, __ldg(&bq->qs[5]), dot);
    dot = w13_dp4a((int)w6, __ldg(&bq->qs[6]), dot);
    dot = w13_dp4a((int)w7, __ldg(&bq->qs[7]), dot);
    return dot;
}

extern "C" __global__ void hc_q5_1_down_silu_q8_1_kernel(
    const unsigned char* __restrict__ w_q4,
    const unsigned int* __restrict__ w_qh,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_lo_q8,
    float* __restrict__ out_inject_f32,
    int hc,
    int hc_lr,
    int K
) {
    const int grp_idx = blockIdx.x;
    const int t = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_groups_k = K >> 5;
    const int n_lo_grps = hc_lr >> 5;
    const float inv_hc = 1.0f / (float)hc;
    const BlockQ8_1* x_tok = x_q8 + (long long)t * n_groups_k;

    if (grp_idx < n_lo_grps) {
        __shared__ float sm_act[32];
        const int row = grp_idx * 32 + warp_id;
        const uint4* row_q4 = (const uint4*)(w_q4 + (long long)row * (long long)n_groups_k * 16);
        const unsigned int* row_qh = w_qh + (long long)row * n_groups_k;
        const unsigned short* row_sc = w_sc + (long long)row * n_groups_k;
        const unsigned short* row_mn = w_mn + (long long)row * n_groups_k;

        float acc = 0.0f;
        for (int g = lane; g < n_groups_k; g += 32) {
            uint4 v = __ldg(row_q4 + g);
            unsigned int qh = __ldg(row_qh + g);
            float sw = w13_f16_to_f32(__ldg(row_sc + g));
            float mw = w13_f16_to_f32(__ldg(row_mn + g));
            const BlockQ8_1* bq = x_tok + g;
            int dot = q5_1_dot_g32(v, qh, bq);
            acc += fmaf(sw * w13_f16_to_f32(__ldg(&bq->d_f16)), (float)dot, mw * w13_f16_to_f32(__ldg(&bq->s_f16)));
        }

        float s = w13_warp_sum_down(acc);
        if (lane == 0) sm_act[warp_id] = w13_silu(s * inv_hc);
        __syncthreads();

        if (warp_id == 0) {
            w13_warp_quantize_q8_1(sm_act[lane], lane, out_lo_q8 + (long long)t * n_lo_grps + grp_idx);
        }
    } else if (out_inject_f32 != 0 && warp_id < hc) {
        const int row = hc_lr + warp_id;
        const uint4* row_q4 = (const uint4*)(w_q4 + (long long)row * (long long)n_groups_k * 16);
        const unsigned int* row_qh = w_qh + (long long)row * n_groups_k;
        const unsigned short* row_sc = w_sc + (long long)row * n_groups_k;
        const unsigned short* row_mn = w_mn + (long long)row * n_groups_k;

        float acc = 0.0f;
        for (int g = lane; g < n_groups_k; g += 32) {
            uint4 v = __ldg(row_q4 + g);
            unsigned int qh = __ldg(row_qh + g);
            float sw = w13_f16_to_f32(__ldg(row_sc + g));
            float mw = w13_f16_to_f32(__ldg(row_mn + g));
            const BlockQ8_1* bq = x_tok + g;
            int dot = q5_1_dot_g32(v, qh, bq);
            acc += fmaf(sw * w13_f16_to_f32(__ldg(&bq->d_f16)), (float)dot, mw * w13_f16_to_f32(__ldg(&bq->s_f16)));
        }

        float s = w13_warp_sum_down(acc);
        if (lane == 0) out_inject_f32[(long long)t * hc + warp_id] = s * inv_hc;
    }
}

// ============================================================================
// 2. Exact-Zero Sparse Q8_1 Quantizer (|v| < zero_thresh -> 0) +
//    Exact-Zero Sparse IQ2_S MoE `down_proj` with 2-Stage cp.async Prefetch!
// ============================================================================
extern "C" __global__ void quantize_x_q8_1_sparse_zero_kernel(
    const unsigned short* __restrict__ x_bf16,
    BlockQ8_1* __restrict__ out_q8,
    int n_blocks_total,
    float zero_thresh
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk_idx = blockIdx.x * 4 + warp_id;
    if (blk_idx >= n_blocks_total) return;

    long long elem_idx = (long long)blk_idx * 32 + lane;
    float val = bf16_to_f32(__ldg(x_bf16 + elem_idx));
    if (fabsf(val) < zero_thresh) val = 0.0f;
    w13_warp_quantize_q8_1(val, lane, out_q8 + blk_idx);
}

__device__ __forceinline__ int w13_apply_signs_i8x4(unsigned int g, unsigned int s4) {
    unsigned int u = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    unsigned int mask = (0x80808080u - u) ^ 0x80808080u;
    unsigned int neg_g = (0x80808080u - g) ^ 0x80808080u;
    return (int)((g & ~mask) | (neg_g & mask));
}

__device__ __forceinline__ float w13_ld_f16_sm(const unsigned char* p) {
    return w13_f16_to_f32(*(const unsigned short*)p);
}

__device__ __forceinline__ unsigned int w13_ld_u32_sm(const unsigned char* p) {
    const unsigned short* p16 = (const unsigned short*)p;
    return (unsigned int)p16[0] | ((unsigned int)p16[1] << 16);
}

__device__ __forceinline__ void w13_prefetch_row_async(
    unsigned char* sm_dst,
    const unsigned char* __restrict__ g_src,
    int n_bytes,
    int lane
) {
    unsigned long long addr = (unsigned long long)g_src;
    if (((addr & 3ull) == 0ull) && ((n_bytes & 3) == 0)) {
        int n4 = n_bytes >> 2;
        for (int i = lane; i < n4; i += 32) {
            w13_cp_async_ca_4(sm_dst + i * 4, g_src + i * 4);
        }
    } else {
        const unsigned short* s2 = (const unsigned short*)g_src;
        unsigned short* d2 = (unsigned short*)sm_dst;
        int n2 = n_bytes >> 1;
        for (int i = lane; i < n2; i += 32) {
            d2[i] = __ldg(s2 + i);
        }
    }
}

// Compute IQ2_S dot product for 1 row (K = 512 -> 2 superblocks = 164 B in sm_row)
// Skips dead Group-32s (d8 < eps_d8) AND dead 8-elem sub-groups ((u0 | u1) == 0)!
__device__ __forceinline__ float w13_iq2s_row_sparse_dot(
    const unsigned char* sm_row,
    const BlockQ8_1* __restrict__ x_row,
    const uint2* __restrict__ iq2s_grid,
    int n_blocks,
    int lane,
    float eps_d8
) {
    int sb = lane >> 3;   // 0..3 -> superblock stride
    int ib = lane & 7;    // 0..7 -> Group-32 inside 256-elem superblock
    float acc = 0.0f;

    for (int b = sb; b < n_blocks; b += 4) {
        const BlockQ8_1* bq = x_row + (b << 3) + ib;
        float d8 = w13_f16_to_f32(__ldg(&bq->d_f16));
        if (d8 < eps_d8) continue;  // Skip dead 32-channel block completely!

        const unsigned char* blk = sm_row + b * 82;
        float d_all = w13_ld_f16_sm(blk);
        unsigned int qs32  = w13_ld_u32_sm(blk + 2 + 4 * ib);
        unsigned int sgn32 = w13_ld_u32_sm(blk + 34 + 4 * ib);
        unsigned int qh_b  = blk[66 + ib];
        unsigned int sc_b  = blk[74 + ib];

        float s0 = d_all * (0.25f * (0.5f + (float)(sc_b & 0xFu)));
        float s1 = d_all * (0.25f * (0.5f + (float)(sc_b >> 4)));

        int sumi0 = 0;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            int u0 = __ldg(&bq->qs[2 * l + 0]);
            int u1 = __ldg(&bq->qs[2 * l + 1]);
            if ((u0 | u1) != 0) {
                unsigned int idx = ((qs32 >> (8 * l)) & 0xFFu) | (((qh_b >> (2 * l)) & 3u) << 8);
                uint2 g = __ldg(iq2s_grid + idx);
                unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
                sumi0 = w13_dp4a(w13_apply_signs_i8x4(g.x, sb_l & 0xFu), u0, sumi0);
                sumi0 = w13_dp4a(w13_apply_signs_i8x4(g.y, sb_l >> 4),   u1, sumi0);
            }
        }
        int sumi1 = 0;
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            int u0 = __ldg(&bq->qs[2 * l + 0]);
            int u1 = __ldg(&bq->qs[2 * l + 1]);
            if ((u0 | u1) != 0) {
                unsigned int idx = ((qs32 >> (8 * l)) & 0xFFu) | (((qh_b >> (2 * l)) & 3u) << 8);
                uint2 g = __ldg(iq2s_grid + idx);
                unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
                sumi1 = w13_dp4a(w13_apply_signs_i8x4(g.x, sb_l & 0xFu), u0, sumi1);
                sumi1 = w13_dp4a(w13_apply_signs_i8x4(g.y, sb_l >> 4),   u1, sumi1);
            }
        }
        acc = fmaf(d8, fmaf(s0, (float)sumi0, s1 * (float)sumi1), acc);
    }
    return w13_warp_sum_down(acc);
}

// Grid: ((M + 7) / 8, top_k), Block: (128,) -> 4 warps/CTA, 2 rows/warp with 2-stage cp.async ping-pong!
extern "C" __global__ void moe_iq2_s_down_sparse_cpasync_kernel(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const BlockQ8_1* __restrict__ x_q8,       // [top_k, K/32] BlockQ8_1 (or [T, top_k, K/32])
    unsigned short* __restrict__ out_bf16,    // [top_k, M] BF16 (or [T, top_k, M])
    const uint2* __restrict__ iq2s_grid,
    const int* __restrict__ d_k_active,
    int M, int K, int top_k,
    long long expert_stride_bytes,
    float eps_d8
) {
    int slot = blockIdx.y;
    if (d_k_active != 0 && slot >= __ldg(d_k_active)) return;

    int warp_id = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 8 + warp_id * 2;
    int row1 = row0 + 1;
    if (row0 >= M) return;

    const unsigned char* W_exp = (ptr_table != 0)
        ? (const unsigned char*)ptr_table[slot]
        : ((expert_ids != 0) ? (W_base + (long long)expert_ids[slot] * expert_stride_bytes) : W_base);

    int n_blocks = K >> 8;             // 2 for K=512
    int row_bytes = n_blocks * 82;     // 164 B for K=512 (exact multiple of 4B!)
    const BlockQ8_1* x_row = x_q8 + (long long)slot * (K >> 5);

    // 2-stage double-buffered SMEM per warp (supports K <= 1024 -> <= 4 superblocks = 328 B/stage!)
    __shared__ __align__(16) unsigned char sm_buf[2][4][336];

    // Stage 0: prefetch row0 asynchronously
    w13_prefetch_row_async(sm_buf[0][warp_id], W_exp + (long long)row0 * row_bytes, row_bytes, lane);
    w13_cp_async_commit();

    // Stage 1: prefetch row1 asynchronously while waiting for row0!
    if (row1 < M) {
        w13_prefetch_row_async(sm_buf[1][warp_id], W_exp + (long long)row1 * row_bytes, row_bytes, lane);
        w13_cp_async_commit();
        w13_cp_async_wait_1();
    } else {
        w13_cp_async_wait_0();
    }
    __syncwarp();

    float v0 = w13_iq2s_row_sparse_dot(sm_buf[0][warp_id], x_row, iq2s_grid, n_blocks, lane, eps_d8);
    if (lane == 0) out_bf16[(long long)slot * M + row0] = f32_to_bf16(v0);

    if (row1 < M) {
        w13_cp_async_wait_0();
        __syncwarp();
        float v1 = w13_iq2s_row_sparse_dot(sm_buf[1][warp_id], x_row, iq2s_grid, n_blocks, lane, eps_d8);
        if (lane == 0) out_bf16[(long long)slot * M + row1] = f32_to_bf16(v1);
    }
}
"""

_W13_MOD: Optional[CudaModule] = None


def _get_w13_module() -> CudaModule:
    global _W13_MOD
    if _W13_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _W13_MOD = compile_and_load(
            _WAVE13_CUDA_SRC,
            name="qwen4_wave13_kernels_v1",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _W13_MOD


# ============================================================================
# Python Wrappers — 1. Asymmetric Group-32 Q5_1 (6.0 bpw)
# ============================================================================

def quantize_q5_1_g32_gpu(
    w_f32_or_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] (K % 32 == 0) weight matrix to Asymmetric Group-32 Q5_1 (24 B / 32 w = 6.0 bpw).

    Returns (w_q4 [N, K//2] uint8, w_qh [N, K//32] int32, w_sc [N, K//32] fp16, w_mn [N, K//32] fp16).
    """
    if w_f32_or_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got {tuple(w_f32_or_bf16.shape)}")
    N, K = int(w_f32_or_bf16.shape[0]), int(w_f32_or_bf16.shape[1])
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")
    n_g32 = K // 32

    w = w_f32_or_bf16.detach().float().view(N, n_g32, 32)
    w_min = w.amin(dim=-1)
    w_max = w.amax(dim=-1)
    w_sc = ((w_max - w_min) / 31.0).clamp(min=0.0).to(torch.float16)
    w_mn = w_min.to(torch.float16)

    s_f32 = w_sc.float().unsqueeze(-1)
    m_f32 = w_mn.float().unsqueeze(-1)
    inv_s = torch.where(s_f32 > 0, 1.0 / s_f32, torch.zeros_like(s_f32))
    q = torch.round((w - m_f32) * inv_s).clamp(0, 31).to(torch.int32)  # [N, n_g32, 32]

    # Low 4 bits packed: byte b = (q[b] & 0xF) | ((q[b+16] & 0xF) << 4) (matches sequential qs[0..3]/qs[4..7]!)
    q_lo = (q & 0x0F).to(torch.uint8)
    w_q4 = (q_lo[:, :, :16] | (q_lo[:, :, 16:] << 4)).reshape(N, K // 2).contiguous()

    # High 1 bit packed into int32 per Group-32 (bit i = (q[i] >> 4) & 1)
    q_hi = (q >> 4) & 1
    shifts = torch.arange(0, 32, device=w.device, dtype=torch.int32)
    w_qh = (q_hi << shifts).sum(dim=-1, dtype=torch.int32).contiguous()

    return w_q4, w_qh, w_sc.contiguous(), w_mn.contiguous()


def dequantize_q5_1_g32_gpu(
    w_q4: torch.Tensor,
    w_qh: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 dequantization reference for Asymmetric Group-32 Q5_1."""
    N = int(w_q4.shape[0])
    K = int(w_q4.shape[1]) * 2
    n_g32 = K // 32
    q4_g = w_q4.view(N, n_g32, 16)
    lo0 = (q4_g & 0x0F).to(torch.int32)
    lo1 = ((q4_g >> 4) & 0x0F).to(torch.int32)
    q_lo = torch.cat([lo0, lo1], dim=-1)  # [N, n_g32, 32]
    shifts = torch.arange(0, 32, device=w_q4.device, dtype=torch.int32)
    q_hi = ((w_qh.unsqueeze(-1) >> shifts) & 1) << 4
    q = (q_lo | q_hi).float()
    return (q * w_sc.float().unsqueeze(-1) + w_mn.float().unsqueeze(-1)).reshape(N, K)


def hc_q5_1_down_silu_q8_1(
    w_q4: torch.Tensor,
    w_qh: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8_8192: torch.Tensor,
    out_lo_q8_256: torch.Tensor,
    out_inject_f32: Optional[torch.Tensor] = None,
    hc: int = 4,
    hc_lr: int = 256,
    K: int = 8192,
) -> None:
    """Fused Asymmetric Group-32 Q5_1 hc_down + 1/hc + SiLU + BlockQ8_1 + optional inject (T in 1..4, CUDAGraph-safe)."""
    T = 1 if x_q8_8192.ndim == 1 else int(x_q8_8192.shape[0])
    has_inject = out_inject_f32 is not None
    grid_x = (hc_lr // 32) + (1 if has_inject else 0)
    inject_arg = out_inject_f32 if has_inject else 0
    _get_w13_module().get_kernel("hc_q5_1_down_silu_q8_1_kernel").launch(
        (grid_x, T),
        (1024,),
        (w_q4, w_qh, w_sc, w_mn, x_q8_8192, out_lo_q8_256, inject_arg, int(hc), int(hc_lr), int(K)),
    )


# ============================================================================
# Python Wrappers — 2. Exact-Zero Sparse IQ2_S MoE down_proj + cp.async
# ============================================================================

def quantize_x_q8_1_sparse_zero(
    x_bf16: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
    zero_thresh: float = 1e-3,
) -> torch.Tensor:
    """Quantize [..., K] BF16 -> sequential BlockQ8_1 with dead-zone zeroing (|v| < zero_thresh -> 0)."""
    if not x_bf16.is_contiguous():
        x_bf16 = x_bf16.contiguous()
    K = int(x_bf16.shape[-1])
    row_bytes = (K // 32) * Q8_1_BLOCK_BYTES
    if out_q8 is None:
        out_q8 = torch.empty((*x_bf16.shape[:-1], row_bytes), device=x_bf16.device, dtype=torch.uint8)
    n_blks = x_bf16.numel() // 32
    _get_w13_module().get_kernel("quantize_x_q8_1_sparse_zero_kernel").launch(
        ((n_blks + 3) // 4,),
        (128,),
        (x_bf16, out_q8, int(n_blks), float(zero_thresh)),
    )
    return out_q8


def moe_iq2_s_down_sparse_cpasync(
    W_base: Optional[torch.Tensor],
    x_q8: torch.Tensor,
    out_bf16: torch.Tensor,
    M: int = 2048,
    K: int = 512,
    top_k: int = 8,
    ptr_table: Optional[torch.Tensor] = None,
    expert_ids: Optional[torch.Tensor] = None,
    expert_stride_bytes: int = 0,
    d_k_active: Optional[torch.Tensor] = None,
    zero_thresh: float = 1e-3,
) -> torch.Tensor:
    """Exact-Zero Sparse IQ2_S MoE down_proj with 2-stage cp.async row prefetch (CUDAGraph-safe)."""
    from ggml_gemv_kernels import _get_iq_dp4a_luts

    iq2s_grid, _, _ = _get_iq_dp4a_luts(x_q8.device)
    eps_d8 = zero_thresh / 127.0
    _get_w13_module().get_kernel("moe_iq2_s_down_sparse_cpasync_kernel").launch(
        ((M + 7) // 8, top_k),
        (128,),
        (
            W_base if W_base is not None else 0,
            ptr_table if ptr_table is not None else 0,
            expert_ids if expert_ids is not None else 0,
            x_q8,
            out_bf16,
            iq2s_grid,
            d_k_active if d_k_active is not None else 0,
            int(M),
            int(K),
            int(top_k),
            int(expert_stride_bytes),
            float(eps_d8),
        ),
    )
    return out_bf16


def _run_self_test() -> None:
    import torch.nn.functional as F
    from ggml_gemv_kernels import GGML_TYPE_IQ2_S, moe_batched_gemv_gguf_q8_1, quantize_x_q8_1

    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    def cos(a, b):
        return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())

    # 1. Test Q5_1 Group-32 quantization + hc_q5_1_down_silu_q8_1
    w_f32 = torch.randn((260, 8192), device=device, dtype=torch.bfloat16) * 0.03
    w_q4, w_qh, w_sc, w_mn = quantize_q5_1_g32_gpu(w_f32)
    w_dq = dequantize_q5_1_g32_gpu(w_q4, w_qh, w_sc, w_mn)
    c_q5 = cos(w_dq, w_f32)
    assert c_q5 >= 0.9992, f"Q5_1 quant cos too low: {c_q5}"

    x = torch.randn((8192,), device=device, dtype=torch.bfloat16)
    x_q8 = quantize_x_q8_1(x)
    out_lo_q8 = torch.empty((8 * Q8_1_BLOCK_BYTES,), device=device, dtype=torch.uint8)
    out_inj = torch.empty((4,), device=device, dtype=torch.float32)
    hc_q5_1_down_silu_q8_1(w_q4, w_qh, w_sc, w_mn, x_q8, out_lo_q8, out_inj, hc=4, hc_lr=256, K=8192)

    ref_full = (w_dq @ x.float()) * 0.25
    c_inj = cos(out_inj, ref_full[256:])
    assert c_inj >= 0.9995, f"hc_q5_1 inject cos={c_inj}"

    # Also verify out_lo_q8 (SiLU(ref_full[:256]) quantized to BlockQ8_1)
    def _dequant_q8_1(q8_u8: torch.Tensor) -> torch.Tensor:
        b = q8_u8.view(-1, 36)
        d = b[:, 0:2].contiguous().view(torch.float16).float()
        qs = b[:, 4:36].contiguous().view(torch.int8).float()
        return (qs * d).reshape(-1)

    lo_dq = _dequant_q8_1(out_lo_q8)
    ref_lo = torch.nn.functional.silu(ref_full[:256])
    c_lo = cos(lo_dq, ref_lo)
    assert c_lo >= 0.9994, f"hc_q5_1 lo_q8 cos={c_lo}"
    print(f"[PASS] Q5_1 Group-32: weight_cos={c_q5:.6f} | hc_q5_1 lo_cos={c_lo:.6f} | inject_cos={c_inj:.6f}")

    # 2. Test Exact-Zero Sparse IQ2_S MoE down_proj (M=2048, K=512, top_k=8, 25% exact zeros!)
    M, K, top_k = 2048, 512, 8
    n_exps = 16
    row_bytes = (K // 256) * 82
    W_exps = torch.randint(0, 256, (n_exps, M, row_bytes), device=device, dtype=torch.uint8)
    # Valid f16 scales at bytes 0..1 of each 82B block
    W_exps_blk = W_exps.view(n_exps, M, K // 256, 82)
    sc_bytes = (torch.rand((n_exps, M, K // 256), device=device, dtype=torch.float16) * 0.05 + 0.01).view(torch.uint8).reshape(n_exps, M, K // 256, 2)
    W_exps_blk[:, :, :, :2].copy_(sc_bytes)
    W_exps = W_exps.contiguous()

    eids = torch.arange(top_k, device=device, dtype=torch.int32)
    act = torch.randn((top_k, K), device=device, dtype=torch.bfloat16)
    act[act.abs() < 0.35] = 0.0  # ~25% exact-zero SwiGLU channels
    act_q8 = quantize_x_q8_1_sparse_zero(act, zero_thresh=1e-3)

    ref_out = torch.empty((top_k, M), device=device, dtype=torch.bfloat16)
    moe_batched_gemv_gguf_q8_1(W_exps, act_q8, eids, ref_out, GGML_TYPE_IQ2_S, M, K, top_k, M * row_bytes)

    got_out = torch.empty((top_k, M), device=device, dtype=torch.bfloat16)
    moe_iq2_s_down_sparse_cpasync(W_exps, act_q8, got_out, M=M, K=K, top_k=top_k, expert_ids=eids, expert_stride_bytes=M * row_bytes)

    c_moe = cos(got_out, ref_out)
    assert c_moe >= 0.99999, f"moe_iq2_s_down_sparse_cpasync cos={c_moe}"
    print(f"[PASS] moe_iq2_s_down_sparse_cpasync (25% zeros): cos={c_moe:.7f}")

    # 3. CUDAGraph micro-benchmarks (100% CUDAGraph-safe verification + us timing)
    def _bench_graph(fn, warmup=10, iters=100):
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

    us_hc = _bench_graph(lambda: hc_q5_1_down_silu_q8_1(w_q4, w_qh, w_sc, w_mn, x_q8, out_lo_q8, out_inj, hc=4, hc_lr=256, K=8192))
    us_ref_moe = _bench_graph(lambda: moe_batched_gemv_gguf_q8_1(W_exps, act_q8, eids, ref_out, GGML_TYPE_IQ2_S, M, K, top_k, M * row_bytes))
    us_new_moe = _bench_graph(lambda: moe_iq2_s_down_sparse_cpasync(W_exps, act_q8, got_out, M=M, K=K, top_k=top_k, expert_ids=eids, expert_stride_bytes=M * row_bytes))
    hc_bytes = 260 * (8192 // 32) * 24
    moe_bytes = top_k * M * row_bytes
    print(f"[BENCH] hc_q5_1_down_silu_q8_1 (260x8192): {us_hc:.2f} us ({hc_bytes / (us_hc * 1e3):.1f} GB/s)")
    print(f"[BENCH] IQ2_S MoE down_proj (8x2048x512, 25% zeros): ref={us_ref_moe:.2f} us -> cpasync_sparse={us_new_moe:.2f} us ({us_ref_moe / us_new_moe:.2f}x, {moe_bytes / (us_new_moe * 1e3):.1f} GB/s)")


__all__ = [
    "quantize_q5_1_g32_gpu",
    "dequantize_q5_1_g32_gpu",
    "hc_q5_1_down_silu_q8_1",
    "quantize_x_q8_1_sparse_zero",
    "moe_iq2_s_down_sparse_cpasync",
]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
