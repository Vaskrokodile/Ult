"""Nanbeige4.3-3B DFlash2 Super-Fusion Megakernels (NVRTC 12.4, sm_86, CUDAGraph-safe).

Replaces PyTorch `F.rms_norm + F.linear(conv_proj [768, 3072]) + .view().contiguous() + dflash2_grouped_conv_q8`
(called 10x per draft cycle across 5 DFlash2 layers) with 100% cuBLAS-free, zero-copy NVRTC kernels:
  1. `dflash2_rmsnorm_bf16_b8_kernel`: vectorized uint4 RMSNorm `[8, 3072]` -> L2-resident `h_in_bf16`.
  2. `dflash2_bf16_convproj_tc_kernel`: 2-stage Ampere `cp.async.cg.shared.global` + `sm_86` BF16 Tensor Core
     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`h_in [8, 3072] @ conv_proj^T [3072, 768]`),
     splitting output directly into L2-resident `tmp_proj_prep [8, 2, 192]` and `out_proj_finish_bf16 [8, 2, 192]`
     with ZERO `.contiguous()` copy!
  3. `dflash2_grouped_conv_q8_sf_kernel`: fused 2-tap grouped causal block conv + EVEN/ODD `BlockQ8_1` quantize.

Exports:
  - `fused_dflash2_rmsnorm_convproj_gconv_q8`
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Tuple

import torch

_INF_DIR = r"E:\polynomial-for-AI\inference"
if _INF_DIR not in sys.path:
    sys.path.insert(0, _INF_DIR)

from cuda_runtime import CudaModule, compile_and_load


_CUDA_SOURCE = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ unsigned short sf_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ float sf_warp_max_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void sf_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = sf_warp_max_xor(fabsf(v));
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
        dst->d_f16 = sf_f32_to_f16(d_sc);
        dst->s_f16 = sf_f32_to_f16(d_sc * (float)q_sum);
    }
}

__device__ __forceinline__ void sf_unpack_uint4_bf16(uint4 v, float out[8]) {
    out[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    out[1] = bf16_to_f32((unsigned short)(v.x >> 16));
    out[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    out[3] = bf16_to_f32((unsigned short)(v.y >> 16));
    out[4] = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    out[5] = bf16_to_f32((unsigned short)(v.z >> 16));
    out[6] = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    out[7] = bf16_to_f32((unsigned short)(v.w >> 16));
}

__device__ __forceinline__ uint4 sf_pack_uint4_bf16(const float in[8]) {
    uint4 v;
    v.x = ((unsigned int)f32_to_bf16(in[0])) | (((unsigned int)f32_to_bf16(in[1])) << 16);
    v.y = ((unsigned int)f32_to_bf16(in[2])) | (((unsigned int)f32_to_bf16(in[3])) << 16);
    v.z = ((unsigned int)f32_to_bf16(in[4])) | (((unsigned int)f32_to_bf16(in[5])) << 16);
    v.w = ((unsigned int)f32_to_bf16(in[6])) | (((unsigned int)f32_to_bf16(in[7])) << 16);
    return v;
}

// ============================================================================
// Kernel 1: Vectorized uint4 RMSNorm BF16 [B, H] (H % 8 == 0, e.g. B=8, H=3072)
//   Grid: (B,), Block: (256,) -> ~2.5 us
// ============================================================================
extern "C" __global__ void dflash2_rmsnorm_bf16_b8_kernel(
    const unsigned short* __restrict__ h_bf16,   // [B, H] BF16
    const unsigned short* __restrict__ norm_w,   // [H] BF16
    unsigned short* __restrict__ h_in_bf16,      // [B, H] BF16 (L2-resident scratch)
    int H,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int vec_h = H >> 3;  // 3072 / 8 = 384

    const uint4* x_row = (const uint4*)(h_bf16 + (long long)b * H);
    const uint4* w_vec = (const uint4*)norm_w;
    uint4* o_row = (uint4*)(h_in_bf16 + (long long)b * H);

    float ss = 0.0f;
    for (int i = tid; i < vec_h; i += 256) {
        float xf[8];
        sf_unpack_uint4_bf16(__ldg(x_row + i), xf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)H + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = tid; i < vec_h; i += 256) {
        float xf[8], wf[8], of[8];
        sf_unpack_uint4_bf16(__ldg(x_row + i), xf);
        sf_unpack_uint4_bf16(__ldg(w_vec + i), wf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) of[j] = xf[j] * inv_rms * wf[j];
        o_row[i] = sf_pack_uint4_bf16(of);
    }
}

// ============================================================================
// Kernel 2: BF16 Tensor Core (mma.m16n8k16) + 2-Stage cp.async conv_proj GEMV
//   Computes h_in [8, 3072] @ conv_proj^T [3072, 768] (1 weight read across B=8!)
//   Directly splits output into:
//     rows   0..383 -> tmp_proj_prep [8, 384]  (== [8, 2, 192] contiguous!)
//     rows 384..767 -> out_proj_fin  [8, 384]  (== [8, 2, 192] contiguous!)
//   Grid: (48,) [16 rows/CTA = 768 rows], Block: (64,) [2 warps splitting K_TILE=64]
//   SMEM: 6.1 KB -> 8 CTAs/SM occupancy!
// ============================================================================
extern "C" __global__ void dflash2_bf16_convproj_tc_kernel(
    const unsigned short* __restrict__ h_in_bf16,      // [8, H] BF16
    const unsigned short* __restrict__ conv_proj_bf16, // [768, H] BF16
    unsigned short* __restrict__ tmp_proj_prep,        // [8, 384] BF16
    unsigned short* __restrict__ out_proj_fin,         // [8, 384] BF16
    int H
) {
    int base_row = blockIdx.x * 16;  // 0, 16, ..., 752
    int tid = threadIdx.x;           // 0..63
    int warp_id = tid >> 5;          // 0 or 1
    int lane = tid & 31;
    int g = lane >> 2;               // 0..7
    int t = lane & 3;                // 0..3

    int n_tiles = H >> 6;            // H / 64 = 48 tiles of 64 BF16s (128 B/row)

    // 2-stage double-buffered SMEM (6,144 B total)
    // smem_w: 2 * 16 * 32 uint32 = 4,096 B (16 rows x 64 bf16 = 16 x 8 uint4)
    // smem_x: 2 *  8 * 32 uint32 = 2,048 B ( 8 toks x 64 bf16 =  8 x 8 uint4)
    __shared__ __align__(16) unsigned int smem_w[2][16][32];
    __shared__ __align__(16) unsigned int smem_x[2][8][32];

    auto issue_tile = [&](int stage, int tile) {
        int k_off = tile << 6;  // tile * 64 bf16
        // 64 threads x 2 uint4 = 128 uint4 = 16 rows x 8 uint4
        int r0 = tid >> 3;      // 0..7
        int c8 = tid & 7;       // 0..7 (8 uint4 = 64 bf16 = 128 B coalesced!)
        cp_async_cg_16(&smem_w[stage][r0][c8 * 4],
                       conv_proj_bf16 + (long long)(base_row + r0) * H + k_off + c8 * 8);
        cp_async_cg_16(&smem_w[stage][r0 + 8][c8 * 4],
                       conv_proj_bf16 + (long long)(base_row + r0 + 8) * H + k_off + c8 * 8);
        // 64 threads x 1 uint4 = 64 uint4 = 8 toks x 8 uint4
        cp_async_cg_16(&smem_x[stage][r0][c8 * 4],
                       h_in_bf16 + (long long)r0 * H + k_off + c8 * 8);
    };

    // Prologue
    if (n_tiles > 0) {
        issue_tile(0, 0);
        cp_async_commit();
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur = tile & 1;
        int nxt = cur ^ 1;
        if (tile + 1 < n_tiles) {
            issue_tile(nxt, tile + 1);
            cp_async_commit();
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        // Warp 0 computes k_step = 0, 1 (uint32 cols 0..15); Warp 1 computes k_step = 2, 3 (cols 16..31)
        int k_u32_base = warp_id * 16;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ko = k_u32_base + ks * 8;
            unsigned int a0 = smem_w[cur][g][ko + t];
            unsigned int a1 = smem_w[cur][g + 8][ko + t];
            unsigned int a2 = smem_w[cur][g][ko + 4 + t];
            unsigned int a3 = smem_w[cur][g + 8][ko + 4 + t];

            unsigned int b0 = smem_x[cur][g][ko + t];
            unsigned int b1 = smem_x[cur][g][ko + 4 + t];

            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
        __syncthreads();
    }

    // Reduce warp 0 + warp 1 partials in SMEM (reuse smem_x[0] as float[16][8] = 512 B)
    float* sm_red = (float*)(&smem_x[0][0][0]);
    int tok0 = t * 2;
    int tok1 = tok0 + 1;
    if (warp_id == 1) {
        sm_red[g * 8 + tok0]       = d0;
        sm_red[g * 8 + tok1]       = d1;
        sm_red[(g + 8) * 8 + tok0] = d2;
        sm_red[(g + 8) * 8 + tok1] = d3;
    }
    __syncthreads();

    if (warp_id == 0) {
        d0 += sm_red[g * 8 + tok0];
        d1 += sm_red[g * 8 + tok1];
        d2 += sm_red[(g + 8) * 8 + tok0];
        d3 += sm_red[(g + 8) * 8 + tok1];

        unsigned short* dst = (base_row < 384) ? tmp_proj_prep : out_proj_fin;
        int local_base = (base_row < 384) ? base_row : (base_row - 384);
        int r0 = local_base + g;
        int r1 = local_base + g + 8;

        dst[tok0 * 384 + r0] = f32_to_bf16(d0);
        dst[tok1 * 384 + r0] = f32_to_bf16(d1);
        dst[tok0 * 384 + r1] = f32_to_bf16(d2);
        dst[tok1 * 384 + r1] = f32_to_bf16(d3);
    }
}

// ============================================================================
// Kernel 3: Fused 2-Tap Grouped Causal Block Conv + EVEN/ODD BlockQ8_1 Quantize
//   Grid: (24, 8), Block: (128,) -> ~4 us
// ============================================================================
extern "C" __global__ void dflash2_grouped_conv_q8_sf_kernel(
    const unsigned short* __restrict__ x_bf16,      // [B, H] BF16
    const unsigned short* __restrict__ delta_bf16,  // [B, 2, 192] BF16
    const unsigned short* __restrict__ base_bf16,   // [2, H] BF16
    BlockQ8_1* __restrict__ out_q8,                 // [B, H/32] BlockQ8_1
    int H
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g32 = blockIdx.x * 4 + warp_id;
    int b = blockIdx.y;
    int n_g32 = H >> 5;
    if (g32 >= n_g32) return;

    int j = (g32 << 5) + lane;
    int n_g16 = H >> 4;
    int g16 = j >> 4;

    float c0 = bf16_to_f32(__ldg(base_bf16 + j)) + bf16_to_f32(__ldg(delta_bf16 + ((long long)b * 2) * n_g16 + g16));
    float val = c0 * bf16_to_f32(__ldg(x_bf16 + (long long)b * H + j));
    if (b > 0) {
        float c1 = bf16_to_f32(__ldg(base_bf16 + H + j)) + bf16_to_f32(__ldg(delta_bf16 + ((long long)b * 2 + 1) * n_g16 + g16));
        val = fmaf(c1, bf16_to_f32(__ldg(x_bf16 + (long long)(b - 1) * H + j)), val);
    }
    sf_warp_quantize_q8_1(val, lane, out_q8 + (long long)b * n_g32 + g32);
}
"""

_MOD: Optional[CudaModule] = None
_SCRATCH: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_mod() -> CudaModule:
    global _MOD
    if _MOD is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ptx_cache")
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = compile_and_load(
            name="nanbeige_dflash2_superfuse_v1",
            source=_CUDA_SOURCE,
            cache_dir=cache_dir,
        )
    return _MOD


def _get_scratch(device: torch.device, H: int) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, H)
    entry = _SCRATCH.get(key)
    if entry is None:
        h_in = torch.empty((8, H), device=device, dtype=torch.bfloat16)
        tmp_prep = torch.empty((8, 2, H // 16), device=device, dtype=torch.bfloat16)
        entry = (h_in, tmp_prep)
        _SCRATCH[key] = entry
    return entry


def fused_dflash2_rmsnorm_convproj_gconv_q8(
    h_bf16: torch.Tensor,
    norm_w: torch.Tensor,
    conv_proj_bf16: torch.Tensor,
    base0_bf16: torch.Tensor,
    out_proj_finish_bf16: torch.Tensor,
    out_q8: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """cuBLAS-free, zero-copy DFlash2 RMSNorm + BF16 Tensor Core conv_proj + GroupedConv + BlockQ8_1.

    Args:
        h_bf16:               [8, 3072] BF16
        norm_w:               [3072] BF16
        conv_proj_bf16:       [768, 3072] BF16
        base0_bf16:           [2, 3072] BF16
        out_proj_finish_bf16: [8, 2, 192] BF16 (written directly, zero .contiguous() copy!)
        out_q8:               [8, 96*36] uint8 (EVEN/ODD interleaved BlockQ8_1)
    """
    B, H = int(h_bf16.shape[0]), int(h_bf16.shape[1])
    assert B == 8 and H == 3072, f"Expected [8, 3072], got {[B, H]}"
    h_in, tmp_prep = _get_scratch(h_bf16.device, H)
    mod = _get_mod()

    # 1. Vectorized uint4 RMSNorm -> L2-resident h_in [8, 3072]
    mod.get_kernel("dflash2_rmsnorm_bf16_b8_kernel").launch(
        (B, 1, 1),
        (256, 1, 1),
        (h_bf16, norm_w, h_in, int(H), float(eps)),
    )
    # 2. BF16 Tensor Core mma.m16n8k16 + cp.async conv_proj -> tmp_prep + out_proj_finish_bf16
    mod.get_kernel("dflash2_bf16_convproj_tc_kernel").launch(
        (48, 1, 1),
        (64, 1, 1),
        (h_in, conv_proj_bf16, tmp_prep, out_proj_finish_bf16, int(H)),
    )
    # 3. Fused 2-tap grouped causal block conv + EVEN/ODD BlockQ8_1 quantize
    mod.get_kernel("dflash2_grouped_conv_q8_sf_kernel").launch(
        ((H // 32 + 3) // 4, B, 1),
        (128, 1, 1),
        (h_in, tmp_prep, base0_bf16, out_q8, int(H)),
    )
    return out_proj_finish_bf16, out_q8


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
    from nanbeige_m8_kernels import dflash2_grouped_conv_q8

    torch.manual_seed(42)
    device = torch.device("cuda")
    B, H = 8, 3072
    eps = 1e-5

    h = torch.randn((B, H), device=device, dtype=torch.bfloat16)
    nw = torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    conv_proj = torch.randn((768, H), device=device, dtype=torch.bfloat16) * 0.03
    base0 = torch.randn((2, H), device=device, dtype=torch.bfloat16) * 0.1

    # Reference PyTorch path
    h_in_ref = F.rms_norm(h, (H,), nw, eps)
    proj_ref = F.linear(h_in_ref, conv_proj).view(B, 2, 2, 192)
    fin_ref = proj_ref[:, 1].contiguous()
    q8_ref = torch.empty((B, 96 * 36), device=device, dtype=torch.uint8)
    dflash2_grouped_conv_q8(h_in_ref, proj_ref[:, 0].contiguous(), base0, q8_ref)

    # Super-fused NVRTC path
    fin_new = torch.empty((B, 2, 192), device=device, dtype=torch.bfloat16)
    q8_new = torch.empty((B, 96 * 36), device=device, dtype=torch.uint8)
    fused_dflash2_rmsnorm_convproj_gconv_q8(h, nw, conv_proj, base0, fin_new, q8_new, eps=eps)

    def cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.float().reshape(-1)
        b = b.float().reshape(-1)
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    c_fin = cos(fin_new, fin_ref)
    c_q8 = cos(_dequant_q8_1_interleaved(q8_new), _dequant_q8_1_interleaved(q8_ref))
    assert c_fin >= 0.9999 and c_q8 >= 0.9999, f"Mismatch: c_fin={c_fin}, c_q8={c_q8}"

    def _bench_graph(fn, warmup=10, iters=200) -> float:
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

    def _ref_fn():
        hi = F.rms_norm(h, (H,), nw, eps)
        pr = F.linear(hi, conv_proj).view(B, 2, 2, 192)
        fin_ref.copy_(pr[:, 1])
        dflash2_grouped_conv_q8(hi, pr[:, 0].contiguous(), base0, q8_ref)

    us_ref = _bench_graph(_ref_fn)
    us_new = _bench_graph(lambda: fused_dflash2_rmsnorm_convproj_gconv_q8(h, nw, conv_proj, base0, fin_new, q8_new, eps=eps))
    print(
        f"[PASS] fused_dflash2_rmsnorm_convproj_gconv_q8: fin_cos={c_fin:.7f} q8_cos={c_q8:.7f} | "
        f"ref={us_ref:.2f} us -> superfuse={us_new:.2f} us ({us_ref / us_new:.2f}x, 10x saved={(us_ref - us_new) * 10:.1f} us)"
    )


__all__ = [
    "fused_dflash2_rmsnorm_convproj_gconv_q8",
]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.test:
        _run_self_test()
