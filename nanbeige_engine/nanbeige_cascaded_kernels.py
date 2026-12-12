"""Track 4 (Nanbeige4.3-3B) Wave 3 Moonshot: BitPlane-Split Cascaded Asymmetric Q4_1 SwiGLU MLP.

Architecture (H=3072, I=10752, 100% CUDAGraph-safe, ZERO CPU syncs):
  1. `repack_mlp_bitplane_q4_1`:
     - Splits `gate_proj` Q4_1 nibbles q in [0..15] into 2-bit MSB `wg_hi_2b` (2.0 bpw payload)
       and 2-bit LSB `wg_lo_2b` (2.0 bpw payload), packed to match even/odd BlockQ8_1 with
       ZERO SMEM permutation and 1-cycle hardware `dp4a.s32.s32`!
     - Repacks `down_proj` [3072, 10752] into transposed Q4_1 `wd_t` [10752, 3072] so Stage 2
       streams ONLY surviving neurons' contiguous [3072] output rows!
  2. `bitplane_q4_1_mlp_stage1_scout_refine`:
     - 1 warp per neuron j in [0..10751]: computes fast 2-bit `W1_hi` scout `g_hi` (2x fewer bytes).
     - If `g_hi >= tau_gate` (uniform warp test, ZERO divergence): loads `wg_lo_2b` for 100%
       bit-exact 4-bit `g = g_hi + g_lo_corr`, loads `wu_q4`, computes `act = silu(g) * u`,
       and atomically appends `(j, act)` to `(active_idx, active_act, d_n_active)`.
  3. `q4_1_down_t_sparse_add_res`:
     - Static `grid=(H//64,)=(48,), block=(256,)` (8 warps/CTA split over `d_n_active[0]` active
       neurons): streams ONLY active rows of `wd_t` coalesced and adds into `residual_bf16` in-place!
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Tuple

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)

from cuda_runtime import CudaModule, compile_and_load
from nanbeige_kernels import PTX_CACHE_DIR_NANBEIGE, dequantize_q4_1_gpu, quantize_q4_1_gpu

_CASCADED_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];  // even/odd interleaved: qs[2k]=[q(8k+0,2,4,6)], qs[2k+1]=[q(8k+1,3,5,7)]
};

__device__ __forceinline__ int cs_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float cs_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ float cs_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float cs_warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float cs_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Dot product of 32 packed 2-bit weights (uint2: v.x=elems 0..15, v.y=elems 16..31) with BlockQ8_1
__device__ __forceinline__ int cs_dp4a_2bit_g32(uint2 v, const BlockQ8_1* bq) {
    int dot = 0;
    dot = cs_dp4a((int)(v.x & 0x03030303u),        bq->qs[0], dot);
    dot = cs_dp4a((int)((v.x >> 2) & 0x03030303u), bq->qs[1], dot);
    dot = cs_dp4a((int)((v.x >> 4) & 0x03030303u), bq->qs[2], dot);
    dot = cs_dp4a((int)((v.x >> 6) & 0x03030303u), bq->qs[3], dot);
    dot = cs_dp4a((int)(v.y & 0x03030303u),        bq->qs[4], dot);
    dot = cs_dp4a((int)((v.y >> 2) & 0x03030303u), bq->qs[5], dot);
    dot = cs_dp4a((int)((v.y >> 4) & 0x03030303u), bq->qs[6], dot);
    dot = cs_dp4a((int)((v.y >> 6) & 0x03030303u), bq->qs[7], dot);
    return dot;
}

__device__ __forceinline__ int cs_dp4a_4bit_g32(uint4 v, const BlockQ8_1* bq) {
    int dot = 0;
    dot = cs_dp4a((int)(v.x & 0x0F0F0F0Fu),        bq->qs[0], dot);
    dot = cs_dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), bq->qs[1], dot);
    dot = cs_dp4a((int)(v.y & 0x0F0F0F0Fu),        bq->qs[2], dot);
    dot = cs_dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), bq->qs[3], dot);
    dot = cs_dp4a((int)(v.z & 0x0F0F0F0Fu),        bq->qs[4], dot);
    dot = cs_dp4a((int)((v.z >> 4) & 0x0F0F0F0Fu), bq->qs[5], dot);
    dot = cs_dp4a((int)(v.w & 0x0F0F0F0Fu),        bq->qs[6], dot);
    dot = cs_dp4a((int)((v.w >> 4) & 0x0F0F0F0Fu), bq->qs[7], dot);
    return dot;
}

extern "C" __global__ void zero_int32_cs_kernel(int* __restrict__ ptr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) ptr[0] = 0;
}

// ============================================================================
// Stage 1: BitPlane-Split 2-bit W1_hi Scout -> Conditional 2-bit W1_lo Exact Refine + W3
// Grid:  ((I + 3) / 4,), Block: (128,) -> 4 warps/CTA = 4 neurons/CTA!
// ============================================================================
extern "C" __global__ void bitplane_q4_1_mlp_stage1_kernel(
    const unsigned char* __restrict__ wg_hi_2b,   // [I, K/4] uint8 (uint2 per Group-32)
    const unsigned char* __restrict__ wg_lo_2b,   // [I, K/4] uint8 (uint2 per Group-32)
    const unsigned short* __restrict__ wg_sc,     // [I, K/32] fp16
    const unsigned short* __restrict__ wg_mn,     // [I, K/32] fp16
    const unsigned char* __restrict__ wu_q4,      // [I, K/2] uint8 (uint4 per Group-32)
    const unsigned short* __restrict__ wu_sc,     // [I, K/32] fp16
    const unsigned short* __restrict__ wu_mn,     // [I, K/32] fp16
    const BlockQ8_1* __restrict__ x_q8,           // [K/32] BlockQ8_1
    float tau_gate,
    int* __restrict__ active_idx,                 // [I] int32
    float* __restrict__ active_act,               // [I] fp32
    int* __restrict__ d_n_active,                 // [1] int32
    int I,
    int K
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 4 + warp_id;
    int n_groups = K >> 5;  // 96 for K=3072

    // Cache x_q8 (96 * 36 = 3,456 B) in SMEM ONCE per CTA!
    __shared__ BlockQ8_1 s_x[96];
    if (K == 3072) {
        if (tid < 96) s_x[tid] = x_q8[tid];
        __syncthreads();
    }
    if (row >= I) return;

    const uint2* r_hi = (const uint2*)(wg_hi_2b + (long long)row * (long long)n_groups * 8);
    const unsigned short* r_gsc = wg_sc + (long long)row * n_groups;
    const unsigned short* r_gmn = wg_mn + (long long)row * n_groups;

    // Pass 1: Fast 2-bit MSB Scout (ONLY 8 bytes/group = HALF of Q4_1!)
    // Cache sg, dx, sx in registers (only 3 iterations for K=3072 -> 9 regs!)
    float sg_cache[4];
    float dx_cache[4];
    float sx_cache[4];
    float g_hi_part = 0.0f;
    int ci = 0;

    for (int g = lane; g < n_groups; g += 32) {
        uint2 vhi = __ldg(r_hi + g);
        float sg = cs_f16_to_f32(__ldg(r_gsc + g));
        float mg = cs_f16_to_f32(__ldg(r_gmn + g));
        const BlockQ8_1* bq = (K == 3072) ? &s_x[g] : (x_q8 + g);
        float dx = cs_f16_to_f32(bq->d_f16);
        float sx = cs_f16_to_f32(bq->s_f16);
        int d_hi = cs_dp4a_2bit_g32(vhi, bq);
        g_hi_part += fmaf(4.0f * sg * dx, (float)d_hi, (mg + 1.5f * sg) * sx);
        if (ci < 4) {
            sg_cache[ci] = sg;
            dx_cache[ci] = dx;
            sx_cache[ci] = sx;
        }
        ci++;
    }

    float g_hi = cs_warp_sum_xor(g_hi_part);
    if (g_hi < tau_gate) return;  // 100% uniform warp early exit!

    // Pass 2 (Surviving neurons ONLY): Exact 2-bit LSB Refine + Conditional W3 (up_proj)!
    const uint2* r_lo = (const uint2*)(wg_lo_2b + (long long)row * (long long)n_groups * 8);
    const uint4* r_up = (const uint4*)(wu_q4 + (long long)row * (long long)n_groups * 16);
    const unsigned short* r_usc = wu_sc + (long long)row * n_groups;
    const unsigned short* r_umn = wu_mn + (long long)row * n_groups;

    float g_lo_part = 0.0f;
    float u_part = 0.0f;
    ci = 0;

    for (int g = lane; g < n_groups; g += 32) {
        uint2 vlo = __ldg(r_lo + g);
        uint4 vup = __ldg(r_up + g);
        float su = cs_f16_to_f32(__ldg(r_usc + g));
        float mu = cs_f16_to_f32(__ldg(r_umn + g));
        const BlockQ8_1* bq = (K == 3072) ? &s_x[g] : (x_q8 + g);
        float sg = (ci < 4) ? sg_cache[ci] : cs_f16_to_f32(__ldg(r_gsc + g));
        float dx = (ci < 4) ? dx_cache[ci] : cs_f16_to_f32(bq->d_f16);
        float sx = (ci < 4) ? sx_cache[ci] : cs_f16_to_f32(bq->s_f16);
        ci++;

        int d_lo = cs_dp4a_2bit_g32(vlo, bq);
        g_lo_part += fmaf(sg * dx, (float)d_lo, -1.5f * sg * sx);

        int d_up = cs_dp4a_4bit_g32(vup, bq);
        u_part += fmaf(su * dx, (float)d_up, mu * sx);
    }

    float g_exact = g_hi + cs_warp_sum_down(g_lo_part);
    float u_val = cs_warp_sum_down(u_part);
    if (lane == 0) {
        float act = cs_silu(g_exact) * u_val;
        int pos = atomicAdd(d_n_active, 1);
        active_idx[pos] = row;
        active_act[pos] = act;
    }
}

// ============================================================================
// Stage 2: 128-bit uint4 Sparse Transposed Q4_1 Down Projection + Residual Add
// Grid:  (H / 64,) = (48,), Block: (256,) = 128 neuron-pairs/CTA!
// Each pair of threads (tid>>1) owns 1 active neuron j:
//   g_loc = tid & 1 loads ONE 128-bit uint4 (16 bytes = 32 cols = 1 full Group-32)
//   + 1 fp16 scale + 1 fp16 min -> 16x fewer load insts, 32x fewer scale loads!
// ============================================================================
extern "C" __global__ void q4_1_down_t_sparse_add_res_kernel(
    const unsigned char* __restrict__ wd_t_q4,   // [I, H/2] uint8
    const unsigned short* __restrict__ wd_t_sc,  // [I, H/32] fp16
    const unsigned short* __restrict__ wd_t_mn,  // [I, H/32] fp16
    const int* __restrict__ active_idx,          // [I] int32
    const float* __restrict__ active_act,        // [I] fp32
    const int* __restrict__ d_n_active,          // [1] int32
    unsigned short* __restrict__ residual_bf16,  // [H] BF16 (in-place!)
    int H
) {
    int col_base = blockIdx.x * 64;
    int grp_base = col_base >> 5;
    int tid = threadIdx.x;
    int pair_id = tid >> 1;   // 0..127 (which neuron lane in CTA)
    int g_loc = tid & 1;      // 0: cols 0..31, 1: cols 32..63
    int warp_id = tid >> 5;   // 0..7
    int lane = tid & 31;      // 0..31
    int n_groups_h = H >> 5;

    int n_act = __ldg(d_n_active);
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    for (int k = pair_id; k < n_act; k += 128) {
        int j = __ldg(active_idx + k);
        float a = __ldg(active_act + k);
        long long g_idx = (long long)j * n_groups_h + grp_base + g_loc;
        uint4 v = __ldg(((const uint4*)wd_t_q4) + g_idx);
        float s = a * cs_f16_to_f32(__ldg(wd_t_sc + g_idx));
        float m = a * cs_f16_to_f32(__ldg(wd_t_mn + g_idx));

        unsigned int w0 = v.x, w1 = v.y, w2 = v.z, w3 = v.w;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int sh = b * 8;
            acc[b * 2 +  0] = fmaf((float)((w0 >> sh) & 0xFu),       s, acc[b * 2 +  0] + m);
            acc[b * 2 +  1] = fmaf((float)((w0 >> (sh + 4)) & 0xFu), s, acc[b * 2 +  1] + m);
            acc[b * 2 +  8] = fmaf((float)((w1 >> sh) & 0xFu),       s, acc[b * 2 +  8] + m);
            acc[b * 2 +  9] = fmaf((float)((w1 >> (sh + 4)) & 0xFu), s, acc[b * 2 +  9] + m);
            acc[b * 2 + 16] = fmaf((float)((w2 >> sh) & 0xFu),       s, acc[b * 2 + 16] + m);
            acc[b * 2 + 17] = fmaf((float)((w2 >> (sh + 4)) & 0xFu), s, acc[b * 2 + 17] + m);
            acc[b * 2 + 24] = fmaf((float)((w3 >> sh) & 0xFu),       s, acc[b * 2 + 24] + m);
            acc[b * 2 + 25] = fmaf((float)((w3 >> (sh + 4)) & 0xFu), s, acc[b * 2 + 25] + m);
        }
    }

    // Reduce acc[0..31] across the 16 even lanes (g_loc==0) and 16 odd lanes (g_loc==1) in each warp!
    __shared__ float sm_red[8][64];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float v = acc[i];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        if (lane < 2) {
            sm_red[warp_id][lane * 32 + i] = v;
        }
    }
    __syncthreads();

    if (tid < 64) {
        float sum = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid]
                  + sm_red[4][tid] + sm_red[5][tid] + sm_red[6][tid] + sm_red[7][tid];
        int col = col_base + tid;
        residual_bf16[col] = f32_to_bf16(bf16_to_f32(residual_bf16[col]) + sum);
    }
}
"""

_CASC_MOD: Optional[CudaModule] = None


def _get_casc_module() -> CudaModule:
    global _CASC_MOD
    if _CASC_MOD is None:
        os.makedirs(PTX_CACHE_DIR_NANBEIGE, exist_ok=True)
        _CASC_MOD = compile_and_load(
            _CASCADED_CUDA_SRC,
            name="nanbeige_cascaded_wave3_v3",
            cache_dir=PTX_CACHE_DIR_NANBEIGE,
        )
    return _CASC_MOD


def _pack_2bit_evenodd_g32(q2: torch.Tensor) -> torch.Tensor:
    """Pack [I, K] uint8 (values in 0..3) into [I, K//4] uint8 matching BlockQ8_1 even/odd layout.

    Each Group-32 becomes 2 uint32s (8 bytes):
      u32[0] = elems 0..15:
        bits 0..1,8..9,16..17,24..25 = [e0, e2, e4, e6]
        bits 2..3,10..11,18..19,26..27 = [e1, e3, e5, e7]
        bits 4..5,12..13,20..21,28..29 = [e8, e10, e12, e14]
        bits 6..7,14..15,22..23,30..31 = [e9, e11, e13, e15]
      u32[1] = elems 16..31 (same pattern).
    """
    I, K = int(q2.shape[0]), int(q2.shape[1])
    # Reshape to [I, K//16, 2_halves_of_8, 4_pairs, 2_even_odd] -> [I, K//16, 4_bytes]
    g = q2.view(I, K // 16, 2, 4, 2)  # [I, G16, h8(0..1), byte(0..3), eo(0..1)]
    b = (
        g[:, :, 0, :, 0]
        | (g[:, :, 0, :, 1] << 2)
        | (g[:, :, 1, :, 0] << 4)
        | (g[:, :, 1, :, 1] << 6)
    ).to(torch.uint8)
    return b.reshape(I, K // 4).contiguous()


def repack_mlp_bitplane_q4_1(
    wg_q4: torch.Tensor, wg_sc: torch.Tensor, wg_mn: torch.Tensor,
    wu_q4: torch.Tensor, wu_sc: torch.Tensor, wu_mn: torch.Tensor,
    wd_q4: torch.Tensor, wd_sc: torch.Tensor, wd_mn: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Offline repack of Q4_1 MLP weights for BitPlane-Split Cascaded execution."""
    I = int(wg_q4.shape[0])
    K = int(wg_q4.shape[1]) * 2
    # Unpack gate nibbles [I, K]
    q_even = (wg_q4 & 0x0F).to(torch.uint8)
    q_odd = ((wg_q4 >> 4) & 0x0F).to(torch.uint8)
    q4 = torch.stack([q_even, q_odd], dim=-1).reshape(I, K)
    wg_hi_2b = _pack_2bit_evenodd_g32((q4 >> 2) & 0x03)
    wg_lo_2b = _pack_2bit_evenodd_g32(q4 & 0x03)

    # Transpose down_proj [H, I] -> [I, H] and quantize to Q4_1 along H!
    wd_f32_t = dequantize_q4_1_gpu(wd_q4, wd_sc, wd_mn).t().contiguous()
    wd_t_q4, wd_t_sc, wd_t_mn = quantize_q4_1_gpu(wd_f32_t)

    return {
        "wg_hi_2b": wg_hi_2b,
        "wg_lo_2b": wg_lo_2b,
        "wg_sc": wg_sc.contiguous(),
        "wg_mn": wg_mn.contiguous(),
        "wu_q4": wu_q4.contiguous(),
        "wu_sc": wu_sc.contiguous(),
        "wu_mn": wu_mn.contiguous(),
        "wd_t_q4": wd_t_q4,
        "wd_t_sc": wd_t_sc,
        "wd_t_mn": wd_t_mn,
    }


def bitplane_q4_1_mlp_stage1_scout_refine(
    wg_hi_2b: torch.Tensor,
    wg_lo_2b: torch.Tensor,
    wg_sc: torch.Tensor,
    wg_mn: torch.Tensor,
    wu_q4: torch.Tensor,
    wu_sc: torch.Tensor,
    wu_mn: torch.Tensor,
    x_q8: torch.Tensor,
    tau_gate: float,
    active_idx: torch.Tensor,
    active_act: torch.Tensor,
    d_n_active: torch.Tensor,
    I: int = 10752,
    K: int = 3072,
    reset_count: bool = True,
) -> torch.Tensor:
    """Stage 1: 2-bit W1_hi scout -> conditional 2-bit W1_lo exact refine + W3 (CUDAGraph-safe)."""
    mod = _get_casc_module()
    if reset_count:
        mod.get_kernel("zero_int32_cs_kernel").launch((1,), (1,), (d_n_active,))
    mod.get_kernel("bitplane_q4_1_mlp_stage1_kernel").launch(
        ((I + 3) // 4,),
        (128,),
        (
            wg_hi_2b, wg_lo_2b, wg_sc, wg_mn,
            wu_q4, wu_sc, wu_mn, x_q8,
            float(tau_gate), active_idx, active_act, d_n_active,
            int(I), int(K),
        ),
    )
    return d_n_active


def q4_1_down_t_sparse_add_res(
    wd_t_q4: torch.Tensor,
    wd_t_sc: torch.Tensor,
    wd_t_mn: torch.Tensor,
    active_idx: torch.Tensor,
    active_act: torch.Tensor,
    d_n_active: torch.Tensor,
    residual_bf16: torch.Tensor,
    H: int = 3072,
) -> torch.Tensor:
    """Stage 2: Sparse transposed Q4_1 down_proj over d_n_active[0] neurons + residual add (CUDAGraph-safe)."""
    mod = _get_casc_module()
    mod.get_kernel("q4_1_down_t_sparse_add_res_kernel").launch(
        (H // 64,),
        (256,),
        (wd_t_q4, wd_t_sc, wd_t_mn, active_idx, active_act, d_n_active, residual_bf16, int(H)),
    )
    return residual_bf16


__all__ = [
    "repack_mlp_bitplane_q4_1",
    "bitplane_q4_1_mlp_stage1_scout_refine",
    "q4_1_down_t_sparse_add_res",
]
