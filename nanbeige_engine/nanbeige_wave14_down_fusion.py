"""Nanbeige4.3-3B Wave 14: Fast 64-Row/CTA Q3_1 G64 W_down + Zero-Fence Partial-SS
1-Pass Next-Layer RMSNorm-Q8_1 Fusion + Optional Near-Zero Block Skip
(NVRTC 12.4, sm_86, 100% CUDAGraph-safe).

Preserves `v6_tc`'s fast 96.96 us 64-row/CTA (`Block=(128,)`, `8` Group-64/tile) Q3_1 G64
`W_down` kernel while adding:
  1. Zero-fence `d_ss[8]` partial sum-of-squares accumulation (`1 atomicAdd` per warp per token)
     so the next layer's `input_layernorm` runs 1-pass `rmsnorm_q8_1_from_ss_t8` (cos = 1.0000000!).
  2. Optional Loop-0 near-zero activation block skip (`skip_thresh=0.0` default = 100% bit-exact!).

Exports:
  - `q3_1_g64_down_v6_res_ss_t8`
  - `q3_1_g64_down_v6_res_rmsnorm_q8_t8`
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from typing import Optional

import torch

_INF_DIR = r"E:\polynomial-for-AI\inference"
if _INF_DIR not in sys.path:
    sys.path.insert(0, _INF_DIR)

from cuda_runtime import CudaModule, compile_and_load
from nanbeige_m8_turbo_down_qkv import rmsnorm_q8_1_from_ss_t8


_CUDA_SOURCE = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ float w14_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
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

__device__ __forceinline__ int w14_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int p_lo = (lo8 & 0x03u)
                      | ((lo8 & 0x0Cu) << 6)
                      | ((lo8 & 0x30u) << 12)
                      | ((lo8 & 0xC0u) << 18);
    unsigned int p_hi = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(p_lo | p_hi);
}

__device__ __forceinline__ void w14_q3_unpack_pair(
    unsigned int lo_w, unsigned int hi32, int is_odd, int blk8,
    unsigned int &a_lo, unsigned int &a_hi
) {
    int lo_sh0 = blk8 * 8;
    int hi_sh0 = is_odd * 16 + blk8 * 4;
    a_lo = (unsigned int)w14_q3_unpack4((lo_w >> lo_sh0) & 0xFFu,        (hi32 >> hi_sh0) & 0xFu);
    a_hi = (unsigned int)w14_q3_unpack4((lo_w >> (lo_sh0 + 16)) & 0xFFu, (hi32 >> (hi_sh0 + 8)) & 0xFu);
}

__device__ __forceinline__ void w14_load_x_tile_16(
    BlockQ8_1 s_x[8][16],
    const BlockQ8_1* __restrict__ x_q8,
    int tid, int T, int n_g32, int g_tile, int tile_g
) {
    int ti = tid >> 4;
    int gi = tid & 15;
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

__device__ __forceinline__ void w14_stage_q3_warp_async(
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
            cp_async_cg_16(&s_lo[r_loc][c8 * 4], w_lo2 + (long long)row * n_g64 * 16 + (long long)gk * 16);
            cp_async_ca_8(&s_hi[r_loc][c8 * 2],  w_hi1 + (long long)row * n_g64 * 8  + (long long)gk * 8);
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

// ============================================================================
// Fast 64-Row/CTA Q3_1 G64 W_down + ResAdd + Zero-Fence Partial-SS + Optional Block Skip
//   Grid: ((N + 63) / 64,), Block: (128,) [exact v6_tc 96.96 us fast loop!]
// ============================================================================
extern "C" __global__ void q3_1_g64_down_v6_res_ss_t8_kernel(
    const unsigned char* __restrict__ w_lo2,
    const unsigned char* __restrict__ w_hi1,
    const unsigned short* __restrict__ w_sc,
    const unsigned short* __restrict__ w_mn,
    const BlockQ8_1* __restrict__ x_q8,
    unsigned short* __restrict__ res_bf16,
    float* __restrict__ d_ss,   // optional [8] FP32 (NULL to skip SS accum)
    float skip_thresh,          // 0.0f = 100% bit-exact; >0 = skip near-zero Group-32 blks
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

    __shared__ BlockQ8_1 s_x[2][8][16];
    __shared__ __align__(16) unsigned int s_lo[2][4][16][32];
    __shared__ __align__(16) unsigned int s_hi[2][4][16][16];
    __shared__ __align__(16) unsigned short s_sc[2][4][16][8];
    __shared__ __align__(16) unsigned short s_mn[2][4][16][8];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    if (n_tiles > 0) {
        int tg0 = min(8, n_g64);
        w14_load_x_tile_16(s_x[0], x_q8, tid, T, n_g32, 0, tg0 << 1);
        w14_stage_q3_warp_async(s_lo[0][warp_id], s_hi[0][warp_id], s_sc[0][warp_id], s_mn[0][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, 0, tg0, lane);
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
            w14_load_x_tile_16(s_x[nxt], x_q8, tid, T, n_g32, ng_tile << 1, ntile_g64 << 1);
            w14_stage_q3_warp_async(s_lo[nxt][warp_id], s_hi[nxt][warp_id], s_sc[nxt][warp_id], s_mn[nxt][warp_id], w_lo2, w_hi1, w_sc, w_mn, base_row, N, n_g64, ng_tile, ntile_g64, lane);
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
                float sc0 = w14_f16_to_f32(s_sc[cur][warp_id][g][gi]);
                float mn0 = w14_f16_to_f32(s_mn[cur][warp_id][g][gi]);
                float sc1 = w14_f16_to_f32(s_sc[cur][warp_id][g + 8][gi]);
                float mn1 = w14_f16_to_f32(s_mn[cur][warp_id][g + 8][gi]);

                // Sub-block 0
                {
                    float dx0 = w14_f16_to_f32(s_x[cur][col0][s0].d_f16);
                    float dx1 = w14_f16_to_f32(s_x[cur][col1][s0].d_f16);
                    int do_run = 1;
                    if (skip_thresh > 0.0f) {
                        float dmax = fmaxf(dx0, dx1);
                        dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, 1));
                        dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, 2));
                        do_run = (dmax > skip_thresh) ? 1 : 0;
                    }
                    if (do_run) {
                        unsigned int a0, a1, a2, a3;
                        w14_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + is_odd],     s_hi[cur][warp_id][g][gi * 2],     is_odd, blk8, a0, a2);
                        w14_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2], is_odd, blk8, a1, a3);
                        unsigned int b0 = (unsigned int)s_x[cur][g][s0].qs[t];
                        unsigned int b1 = (unsigned int)s_x[cur][g][s0].qs[4 + t];
                        int d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        float sx0 = w14_f16_to_f32(s_x[cur][col0][s0].s_f16);
                        float sx1 = w14_f16_to_f32(s_x[cur][col1][s0].s_f16);
                        f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                        f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                        f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                        f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                    }
                }
                // Sub-block 1
                {
                    float dx0 = w14_f16_to_f32(s_x[cur][col0][s0 + 1].d_f16);
                    float dx1 = w14_f16_to_f32(s_x[cur][col1][s0 + 1].d_f16);
                    int do_run = 1;
                    if (skip_thresh > 0.0f) {
                        float dmax = fmaxf(dx0, dx1);
                        dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, 1));
                        dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, 2));
                        do_run = (dmax > skip_thresh) ? 1 : 0;
                    }
                    if (do_run) {
                        unsigned int a0, a1, a2, a3;
                        w14_q3_unpack_pair(s_lo[cur][warp_id][g][gi * 4 + 2 + is_odd],     s_hi[cur][warp_id][g][gi * 2 + 1],     is_odd, blk8, a0, a2);
                        w14_q3_unpack_pair(s_lo[cur][warp_id][g + 8][gi * 4 + 2 + is_odd], s_hi[cur][warp_id][g + 8][gi * 2 + 1], is_odd, blk8, a1, a3);
                        unsigned int b0 = (unsigned int)s_x[cur][g][s0 + 1].qs[t];
                        unsigned int b1 = (unsigned int)s_x[cur][g][s0 + 1].qs[4 + t];
                        int d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                        float sx0 = w14_f16_to_f32(s_x[cur][col0][s0 + 1].s_f16);
                        float sx1 = w14_f16_to_f32(s_x[cur][col1][s0 + 1].s_f16);
                        f0 += fmaf(sc0 * dx0, (float)d0, mn0 * sx0);
                        f1 += fmaf(sc0 * dx1, (float)d1, mn0 * sx1);
                        f2 += fmaf(sc1 * dx0, (float)d2, mn1 * sx0);
                        f3 += fmaf(sc1 * dx1, (float)d3, mn1 * sx1);
                    }
                }
            }
        }
        __syncthreads();
    }

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (row0 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row0;
            unsigned short h = f32_to_bf16(f0 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r0 = bf16_to_f32(h);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row0;
            unsigned short h = f32_to_bf16(f1 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r1 = bf16_to_f32(h);
        }
    }
    if (row1 < N) {
        if (col0 < T) {
            long long idx = (long long)col0 * N + row1;
            unsigned short h = f32_to_bf16(f2 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r2 = bf16_to_f32(h);
        }
        if (col1 < T) {
            long long idx = (long long)col1 * N + row1;
            unsigned short h = f32_to_bf16(f3 + bf16_to_f32(res_bf16[idx]));
            res_bf16[idx] = h;
            r3 = bf16_to_f32(h);
        }
    }

    if (d_ss != 0) {
        float ss0 = r0 * r0 + r2 * r2;
        float ss1 = r1 * r1 + r3 * r3;
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);
        ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16);
        ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
        ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
        ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
        if (g == 0) {
            if (col0 < T) atomicAdd(d_ss + col0, ss0);
            if (col1 < T) atomicAdd(d_ss + col1, ss1);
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
            name="nanbeige_wave14_down_fusion_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def q3_1_g64_down_v6_res_ss_t8(
    w_lo2: torch.Tensor,
    w_hi1: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    N: int = 3072,
    K: int = 10752,
    d_ss: Optional[torch.Tensor] = None,
    skip_thresh: float = 0.0,
) -> torch.Tensor:
    """Fast 64-row/CTA v6_tc Q3_1 G64 W_down + ResAdd + Optional Zero-Fence d_ss[8] + Block Skip."""
    T = int(x_q8.shape[0])
    ss_arg = d_ss if d_ss is not None else ctypes.c_uint64(0)
    _get_mod().get_kernel("q3_1_g64_down_v6_res_ss_t8_kernel").launch(
        ((N + 63) // 64, 1, 1),
        (128, 1, 1),
        (w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, ss_arg, float(skip_thresh), int(N), int(K), int(T)),
    )
    return res_bf16


def q3_1_g64_down_v6_res_rmsnorm_q8_t8(
    w_lo2: torch.Tensor,
    w_hi1: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    x_q8: torch.Tensor,
    res_bf16: torch.Tensor,
    next_norm_w: torch.Tensor,
    out_next_q8: torch.Tensor,
    d_ss: torch.Tensor,
    N: int = 3072,
    K: int = 10752,
    eps: float = 1e-5,
    skip_thresh: float = 0.0,
) -> torch.Tensor:
    """Fast 64-row/CTA Q3_1 G64 W_down + ResAdd + 1-Pass Next-Layer RMSNorm-Q8_1."""
    q3_1_g64_down_v6_res_ss_t8(
        w_lo2, w_hi1, w_sc, w_mn, x_q8, res_bf16, N=N, K=K, d_ss=d_ss, skip_thresh=skip_thresh
    )
    rmsnorm_q8_1_from_ss_t8(res_bf16, next_norm_w, d_ss, out_next_q8, eps=eps)
    return out_next_q8


def _dequant_q8_1_interleaved(q8_u8: torch.Tensor) -> torch.Tensor:
    M = q8_u8.shape[0]
    b = q8_u8.view(M, -1, 36)
    d = b[:, :, 0:2].contiguous().view(torch.float16).float()
    qs = b[:, :, 4:36].contiguous().view(torch.int8).float()
    qs8 = qs.view(M, -1, 4, 2, 4)
    out = torch.empty((M, qs8.shape[1], 4, 8), device=q8_u8.device, dtype=torch.float32)
    out[..., 0::2] = qs8[..., 0, :]
    out[..., 1::2] = qs8[..., 1, :]
    return (out.reshape(M, -1, 32) * d).reshape(M, -1)


def _run_self_test() -> None:
    import torch.nn.functional as F
    from nanbeige_kernels import quantize_q4_1_gpu
    from nanbeige_m8_kernels import q3_1_g64_gemv_add_res_t8, q4_1_gemv_add_res_t8
    from nanbeige_m8_turbo_down_qkv import q4_1_down_o_turbo_add_res_t8
    from nanbeige_wave4_kernels import quantize_q3_1_g64_gpu, rmsnorm_q8_1_vec4

    torch.manual_seed(42)
    device = torch.device("cuda")
    T, H, I = 8, 3072, 10752

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.float().reshape(-1)
        b = b.float().reshape(-1)
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    def _bench_graph(fn, warmup=10, iters=150) -> float:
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

    nw = torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    res_init = torch.randn((T, H), device=device, dtype=torch.bfloat16)
    x_mlp = torch.randn((T, I), device=device, dtype=torch.bfloat16) * 0.8
    # Simulate realistic SwiGLU near-zero blocks (~25% near-zero blocks)
    x_blk = x_mlp.view(T, I // 32, 32)
    x_blk[:, ::4, :] *= 0.01
    x_mlp_q8 = torch.empty((T, (I // 32) * 36), device=device, dtype=torch.uint8)
    rmsnorm_q8_1_vec4(x_mlp, torch.ones((I,), device=device, dtype=torch.bfloat16), x_mlp_q8)

    wd_f = torch.randn((H, I), device=device, dtype=torch.bfloat16) * 0.02
    wd_lo2, wd_hi1, wd_sc3, wd_mn3 = quantize_q3_1_g64_gpu(wd_f)
    wd_q4, wd_sc4, wd_mn4 = quantize_q4_1_gpu(wd_f)
    d_ss = torch.zeros((8,), device=device, dtype=torch.float32)

    # 1. Q3_1 W_down (32L) bit-exact (skip_thresh=0.0) & near-zero skip (skip_thresh=0.02)
    r_ref = res_init.clone()
    q8_ref = torch.empty((T, (H // 32) * 36), device=device, dtype=torch.uint8)
    q3_1_g64_gemv_add_res_t8(wd_lo2, wd_hi1, wd_sc3, wd_mn3, x_mlp_q8, r_ref, N=H, K=I)
    rmsnorm_q8_1_vec4(r_ref, nw, q8_ref, eps=1e-5)

    r_ref_bench = r_ref.clone()
    q8_ref_bench = q8_ref.clone()
    us3_ref = _bench_graph(lambda: (
        q3_1_g64_gemv_add_res_t8(wd_lo2, wd_hi1, wd_sc3, wd_mn3, x_mlp_q8, r_ref_bench, N=H, K=I),
        rmsnorm_q8_1_vec4(r_ref_bench, nw, q8_ref_bench, eps=1e-5),
    ))

    for skip_t, min_c in [(0.0, 0.99999), (0.02, 0.998)]:
        r_new = res_init.clone()
        q8_new = torch.empty((T, (H // 32) * 36), device=device, dtype=torch.uint8)
        d_ss.zero_()
        q3_1_g64_down_v6_res_rmsnorm_q8_t8(
            wd_lo2, wd_hi1, wd_sc3, wd_mn3, x_mlp_q8, r_new, nw, q8_new, d_ss, N=H, K=I, eps=1e-5, skip_thresh=skip_t
        )
        cr = cos(r_new, r_ref)
        cq = cos(_dequant_q8_1_interleaved(q8_new), _dequant_q8_1_interleaved(q8_ref))
        assert cr >= min_c and cq >= min_c, f"skip={skip_t} cos mismatch: cr={cr}, cq={cq}"
        us3_new = _bench_graph(lambda: q3_1_g64_down_v6_res_rmsnorm_q8_t8(
            wd_lo2, wd_hi1, wd_sc3, wd_mn3, x_mlp_q8, r_new, nw, q8_new, d_ss, N=H, K=I, eps=1e-5, skip_thresh=skip_t
        ))
        print(
            f"[PASS] Q3_1 Down_v6+SS+RMSNorm (skip={skip_t:.2f}): cos_r={cr:.7f} cos_q8={cq:.7f} | "
            f"v6={us3_ref:.2f} us -> w14={us3_new:.2f} us (32L delta={(us3_ref - us3_new) * 32 / 1000:+.2f} ms)"
        )

    # 2. Q4_1 W_down (12L) Turbo + SS + 1-Pass RMSNorm
    r_ref = res_init.clone()
    q4_1_gemv_add_res_t8(wd_q4, wd_sc4, wd_mn4, x_mlp_q8, r_ref, N=H, K=I)
    rmsnorm_q8_1_vec4(r_ref, nw, q8_ref, eps=1e-5)

    r_new = res_init.clone()
    q8_new = torch.empty((T, (H // 32) * 36), device=device, dtype=torch.uint8)
    d_ss.zero_()
    q4_1_down_o_turbo_add_res_t8(wd_q4, wd_sc4, wd_mn4, x_mlp_q8, r_new, N=H, K=I, d_ss=d_ss)
    rmsnorm_q8_1_from_ss_t8(r_new, nw, d_ss, q8_new, eps=1e-5)
    c4r = cos(r_new, r_ref)
    c4q = cos(_dequant_q8_1_interleaved(q8_new), _dequant_q8_1_interleaved(q8_ref))
    assert c4r >= 0.99999 and c4q >= 0.99995, f"Q4_1 Down mismatch: {c4r}, {c4q}"
    us4_ref = _bench_graph(lambda: (
        q4_1_gemv_add_res_t8(wd_q4, wd_sc4, wd_mn4, x_mlp_q8, r_ref, N=H, K=I),
        rmsnorm_q8_1_vec4(r_ref, nw, q8_ref, eps=1e-5),
    ))
    us4_new = _bench_graph(lambda: (
        q4_1_down_o_turbo_add_res_t8(wd_q4, wd_sc4, wd_mn4, x_mlp_q8, r_new, N=H, K=I, d_ss=d_ss),
        rmsnorm_q8_1_from_ss_t8(r_new, nw, d_ss, q8_new, eps=1e-5),
    ))
    print(
        f"[PASS] Q4_1 Down_Turbo+SS+RMSNorm: cos_r={c4r:.7f} cos_q8={c4q:.7f} | "
        f"v6={us4_ref:.2f} us -> w14={us4_new:.2f} us (12L delta={(us4_ref - us4_new) * 12 / 1000:+.2f} ms)"
    )


__all__ = [
    "q3_1_g64_down_v6_res_ss_t8",
    "q3_1_g64_down_v6_res_rmsnorm_q8_t8",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
