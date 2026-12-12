"""Track 4 (Nanbeige4.3-3B): Rank-128 Stride-256 Coarse-to-Fine (`C2F-128`) Q4_1 LM Head.

Compresses `lm_head.weight` (`166,144 x 3,072` BF16 = `1,020.8 MB`, Q4_1 = `319.0 MB`)
into a `~12.6 MB` VRAM Stage-1 factor + exact `Q4_1` `__dp4a` Stage-2 rescorer:
  - Exact Stride-256 permutation (`166,144 = 256 x 649`, zero BPE block collisions)
  - Stage 1a: `z = V_128 @ x` fused with Even/Odd `BlockQ8_1` quantization (ZERO extra launch!)
  - Stage 1b: 128-bit `uint4` INT4 `U_128_perm @ z` -> `stage1_per_block=4` (`1,024` cands)
  - Stage 2:  Exact Asymmetric Group-32 `Q4_1` `__dp4a` dot product on `1,024 + 1,024 = 2,048`
              candidates (supports BOTH VRAM and CUDA-Pinned Host RAM via UVA pointers!)
  - 100% `torch.cuda.CUDAGraph`-safe (zero CPU syncs, zero dynamic allocations),
    plus `.forward_batched_m(...)` for Wave 2 `M=4` speculative verification.

CLI:
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\nanbeige_engine\\c2f_lm_head_nanbeige.py --test
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\nanbeige_engine\\c2f_lm_head_nanbeige.py --build
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "inference"))
for _p in (_INFERENCE_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402
from quant_nanbeige import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    _SafetensorsReader,
    dequantize_q4_1,
    quantize_q4_1,
)

NANBEIGE_PTX_CACHE_DIR = os.path.join(_THIS_DIR, ".ptx_cache")
DEFAULT_C2F_PATH = r"E:\models\Nanbeige4.3-3B\c2f_lm_head_r128.pt"

_C2F_NB_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1_EO {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];  // qs[0..3] = 16 EVEN int8s (0,2..30), qs[4..7] = 16 ODD int8s (1,3..31)
};

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short f32_to_fp16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float ld_x_nb(const void* x_ptr, int idx, int x_is_bf16) {
    if (x_is_bf16) {
        return bf16_to_f32(__ldg(reinterpret_cast<const unsigned short*>(x_ptr) + idx));
    }
    return __ldg(reinterpret_cast<const float*>(x_ptr) + idx);
}

__device__ __forceinline__ float warp_max_all_nb(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    }
    return val;
}

__device__ __forceinline__ int warp_sum_int_all_nb(int val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

// Quantize 32 lanes -> BlockQ8_1_EO (qs[0..3]=even, qs[4..7]=odd) matching Q4_1 nibble layout!
__device__ __forceinline__ void warp_quantize_q8_1_eo(float v, int lane, BlockQ8_1_EO* dst) {
    float amax = warp_max_all_nb(fabsf(v));
    float d_sc = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int q_sum = warp_sum_int_all_nb(q);

    unsigned int b0 = (unsigned int)(q & 0xFF);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b4 = __shfl_down_sync(0xffffffffu, b0, 4);
    unsigned int b6 = __shfl_down_sync(0xffffffffu, b0, 6);

    // Lanes 0, 8, 16, 24 pack even bytes -> qs[0..3]; lanes 1, 9, 17, 25 pack odd bytes -> qs[4..7]
    int packed = (int)(b0 | (b2 << 8) | (b4 << 16) | (b6 << 24));
    if ((lane & 7) == 0) {
        dst->qs[lane >> 3] = packed;
    } else if ((lane & 7) == 1) {
        dst->qs[4 + (lane >> 3)] = packed;
    }
    if (lane == 0) {
        dst->d_f16 = f32_to_fp16(d_sc);
        dst->s_f16 = f32_to_fp16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// Stage 1a: z[r] = dot(V_r[r], x) + Fused x -> BlockQ8_1_EO (ZERO extra launch!)
// Grid: (max(rank, K/32),), Block: (128,)
// ============================================================================
extern "C" __global__ void c2f_nb_project_z_q8_kernel(
    const unsigned short* __restrict__ V_fp16,  // [rank, K] FP16
    const void* __restrict__ x_ptr,             // [K] BF16 or FP32
    float* __restrict__ z_out,                  // [rank] FP32
    BlockQ8_1_EO* __restrict__ x_q8_out,        // [K / 32] BlockQ8_1_EO
    int rank,
    int K,
    int x_is_bf16
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    if (warp == 0 && r < (K >> 5)) {
        float xv = ld_x_nb(x_ptr, (r << 5) + lane, x_is_bf16);
        warp_quantize_q8_1_eo(xv, lane, x_q8_out + r);
    }

    if (r >= rank) return;
    const unsigned short* v_row = V_fp16 + (long long)r * K;
    float acc = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        acc += fp16_to_f32(__ldg(v_row + k)) * ld_x_nb(x_ptr, k, x_is_bf16);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float smem[4];
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? smem[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) z_out[r] = tot;
    }
}

// ============================================================================
// Stage 1b: Coalesced uint4 INT4 U_r_perm @ z -> Top-2 (512) or Top-4 (1024)
// Grid: (256,), Block: (256,)
// ============================================================================
extern "C" __global__ void c2f_nb_stage1_int4_top1024_kernel(
    const int* __restrict__ U_qweight,          // [V, rank/8] int32 (stride-256 perm)
    const unsigned short* __restrict__ U_scales,// [V] FP16
    const unsigned short* __restrict__ U_zeros, // [V] FP16
    const int* __restrict__ perm_ids,           // [V] int32
    const float* __restrict__ z_in,             // [rank] FP32
    int* __restrict__ cand_ids_out,             // [256 * per_blk] int32
    int V,
    int rank,
    int per_blk                                 // 2 or 4
) {
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int rows_per_blk = V / 256;
    int row_start = blk * rows_per_blk;
    int row_end = row_start + rows_per_blk;
    int n_words = rank >> 3;

    __shared__ float smem_z[128];
    __shared__ float smem_sum_z;
    if (tid < rank) smem_z[tid] = z_in[tid];
    __syncthreads();
    if (tid == 0) {
        float sz = 0.0f;
        for (int i = 0; i < rank; ++i) sz += smem_z[i];
        smem_sum_z = sz;
    }
    __syncthreads();
    float sum_z = smem_sum_z;

    float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    int tr[4] = {row_start, row_start, row_start, row_start};
    int cnt = 0;

    for (int row = row_start + tid; row < row_end; row += blockDim.x) {
        const uint4* qw4 = reinterpret_cast<const uint4*>(U_qweight + (long long)row * n_words);
        int n_vec4 = n_words >> 2;
        float dot = 0.0f;
        for (int v = 0; v < n_vec4; ++v) {
            uint4 pk4 = __ldg(qw4 + v);
            unsigned int words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                unsigned int packed = words[u];
                int base = ((v << 2) + u) * 8;
                dot += (float)(packed & 0xFu) * smem_z[base + 0];
                dot += (float)((packed >> 4) & 0xFu) * smem_z[base + 1];
                dot += (float)((packed >> 8) & 0xFu) * smem_z[base + 2];
                dot += (float)((packed >> 12) & 0xFu) * smem_z[base + 3];
                dot += (float)((packed >> 16) & 0xFu) * smem_z[base + 4];
                dot += (float)((packed >> 20) & 0xFu) * smem_z[base + 5];
                dot += (float)((packed >> 24) & 0xFu) * smem_z[base + 6];
                dot += (float)((packed >> 28) & 0xFu) * smem_z[base + 7];
            }
        }
        float sc = fp16_to_f32(__ldg(U_scales + row));
        float zr = fp16_to_f32(__ldg(U_zeros + row));
        float score = sc * (dot - zr * sum_z);
        if (cnt < 4) {
            tv[cnt] = score;
            tr[cnt] = row;
            cnt++;
        } else {
            int min_i = 0;
            if (tv[1] < tv[min_i]) min_i = 1;
            if (tv[2] < tv[min_i]) min_i = 2;
            if (tv[3] < tv[min_i]) min_i = 3;
            if (score > tv[min_i]) { tv[min_i] = score; tr[min_i] = row; }
        }
    }

    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float smem_val[8];
    __shared__ int smem_row[8];
    __shared__ int smem_win_row;

    for (int pass = 0; pass < per_blk; ++pass) {
        float bv = tv[0];
        int br = tr[0];
        int bi = 0;
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            if (tv[k] > bv) { bv = tv[k]; br = tr[k]; bi = k; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int orow = __shfl_down_sync(0xffffffffu, br, off);
            if (ov > bv) { bv = ov; br = orow; }
        }
        if (lane == 0) { smem_val[warp] = bv; smem_row[warp] = br; }
        __syncthreads();
        if (tid == 0) {
            float gv = smem_val[0];
            int gr = smem_row[0];
            for (int w = 1; w < 8; ++w) {
                if (smem_val[w] > gv) { gv = smem_val[w]; gr = smem_row[w]; }
            }
            smem_win_row = gr;
            cand_ids_out[blk * per_blk + pass] = perm_ids[gr];
        }
        __syncthreads();
        int win_r = smem_win_row;
        if (br == win_r) {
            tv[bi] = -1e38f;
        }
    }
}

// ============================================================================
// Stage 2: Exact Asymmetric Group-32 Q4_1 __dp4a Dot Product (VRAM or Pinned!)
// Grid: ((n_total + 3) / 4,), Block: (128,) -> 4 warps/block, 1 warp/candidate
// ============================================================================
extern "C" __global__ void c2f_nb_stage2_q4_1_dp4a_kernel(
    const unsigned char* __restrict__ w_q4,     // [V, K/2] uint8 (even=lo, odd=hi)
    const unsigned short* __restrict__ w_sc,    // [V, K/32] fp16
    const unsigned short* __restrict__ w_mn,    // [V, K/32] fp16
    const BlockQ8_1_EO* __restrict__ x_q8,      // [K / 32] BlockQ8_1_EO
    const int* __restrict__ cand_ids,           // [n_cand] int32
    const int* __restrict__ hot_ids,            // [n_hot] int32
    int* __restrict__ out_tok_ids,              // [n_total] int32
    float* __restrict__ out_logits,             // [n_total] FP32
    int K,
    int n_cand,
    int n_hot
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp;
    int n_total = n_cand + n_hot;
    if (idx >= n_total) return;

    int tok_id = (idx < n_cand) ? cand_ids[idx] : hot_ids[idx - n_cand];
    int n_groups = K >> 5; // 96 for K=3072
    const uint4* q4_row = reinterpret_cast<const uint4*>(w_q4 + (long long)tok_id * (long long)(K >> 1));
    const unsigned short* sc_row = w_sc + (long long)tok_id * n_groups;
    const unsigned short* mn_row = w_mn + (long long)tok_id * n_groups;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        uint4 v = __ldg(q4_row + g);
        float sc = fp16_to_f32(__ldg(sc_row + g));
        float mn = fp16_to_f32(__ldg(mn_row + g));
        const BlockQ8_1_EO* bq = x_q8 + g;

        int dot = 0;
        dot = dp4a((int)(v.x & 0x0F0F0F0Fu), __ldg(&bq->qs[0]), dot);
        dot = dp4a((int)(v.y & 0x0F0F0F0Fu), __ldg(&bq->qs[1]), dot);
        dot = dp4a((int)(v.z & 0x0F0F0F0Fu), __ldg(&bq->qs[2]), dot);
        dot = dp4a((int)(v.w & 0x0F0F0F0Fu), __ldg(&bq->qs[3]), dot);
        dot = dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[4]), dot);
        dot = dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[5]), dot);
        dot = dp4a((int)((v.z >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[6]), dot);
        dot = dp4a((int)((v.w >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[7]), dot);

        acc += sc * fp16_to_f32(__ldg(&bq->d_f16)) * (float)dot
             + mn * fp16_to_f32(__ldg(&bq->s_f16));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_tok_ids[idx] = tok_id;
        out_logits[idx] = acc;
    }
}

// ============================================================================
// Stage 2 Argmax over n_total <= 4096 candidates (Grid: (1,), Block: (256,))
// ============================================================================
extern "C" __global__ void c2f_nb_argmax_kernel(
    const int* __restrict__ tok_ids,
    const float* __restrict__ logits,
    int* __restrict__ top1_id_out,
    float* __restrict__ top1_val_out,
    int n_total
) {
    int tid = threadIdx.x;
    float b_val = -1e38f;
    int b_id = 0;
    for (int i = tid; i < n_total; i += blockDim.x) {
        float v = logits[i];
        int id = tok_ids[i];
        if (v > b_val || (v == b_val && id < b_id)) {
            b_val = v;
            b_id = id;
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, b_val, off);
        int oid = __shfl_down_sync(0xffffffffu, b_id, off);
        if (ov > b_val || (ov == b_val && oid < b_id)) {
            b_val = ov;
            b_id = oid;
        }
    }
    __shared__ float smem_v[8];
    __shared__ int smem_i[8];
    if (lane == 0) { smem_v[warp] = b_val; smem_i[warp] = b_id; }
    __syncthreads();
    if (tid == 0) {
        float gv = smem_v[0];
        int gi = smem_i[0];
        for (int w = 1; w < 8; ++w) {
            if (smem_v[w] > gv || (smem_v[w] == gv && smem_i[w] < gi)) {
                gv = smem_v[w];
                gi = smem_i[w];
            }
        }
        top1_id_out[0] = gi;
        top1_val_out[0] = gv;
    }
}
"""

_C2F_NB_MOD: Optional[CudaModule] = None


def _get_c2f_nb_module() -> CudaModule:
    global _C2F_NB_MOD
    if _C2F_NB_MOD is None:
        os.makedirs(NANBEIGE_PTX_CACHE_DIR, exist_ok=True)
        _C2F_NB_MOD = compile_and_load(
            _C2F_NB_CUDA_SRC,
            name="nanbeige_c2f_lm_head_q4_1_v1",
            cache_dir=NANBEIGE_PTX_CACHE_DIR,
        )
    return _C2F_NB_MOD


def _orthonormalize_tall(Y: torch.Tensor) -> torch.Tensor:
    G = (Y.T @ Y).to(device="cpu", dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(G)
    inv_sqrt = torch.where(evals > 1e-12, evals.clamp_min(1e-12).rsqrt(), torch.zeros_like(evals))
    transform = (evecs * inv_sqrt.unsqueeze(0)).to(device=Y.device, dtype=Y.dtype)
    return Y @ transform


@torch.no_grad()
def build_c2f_from_weight_tensor(
    w_lm_cpu: torch.Tensor,
    rank: int = 128,
    n_hot: int = 1024,
    chunk_rows: int = 16384,
    device: str = "cuda",
) -> Dict[str, object]:
    """Compute Stride-256 Rank-r INT4 C2F factor from CPU `[V, K]` weight tensor (peak VRAM < 400 MB)."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    V, K = int(w_lm_cpu.shape[0]), int(w_lm_cpu.shape[1])
    assert V % 256 == 0, f"V={V} must be divisible by 256 for Stride-256 permutation"
    assert rank % 32 == 0 and rank <= 128, f"rank={rank} must be 32/64/96/128"

    torch.manual_seed(42)
    oversample = 16
    r_eff = rank + oversample
    Omega = torch.randn((K, r_eff), device=dev, dtype=torch.float32)

    # 2 power iterations of streaming randomized SVD: Y = W @ Omega, Z = W^T @ Q
    Y_cpu = torch.empty((V, r_eff), dtype=torch.float32)
    for r0 in range(0, V, chunk_rows):
        r1 = min(r0 + chunk_rows, V)
        wc = w_lm_cpu[r0:r1].to(device=dev, dtype=torch.float32)
        Y_cpu[r0:r1].copy_((wc @ Omega).cpu())
        del wc

    Q = _orthonormalize_tall(Y_cpu.to(dev)).cpu()
    del Y_cpu

    for _ in range(2):
        Z = torch.zeros((K, r_eff), device=dev, dtype=torch.float32)
        for r0 in range(0, V, chunk_rows):
            r1 = min(r0 + chunk_rows, V)
            wc = w_lm_cpu[r0:r1].to(device=dev, dtype=torch.float32)
            qc = Q[r0:r1].to(dev)
            Z.add_(wc.T @ qc)
            del wc, qc
        Z = _orthonormalize_tall(Z)
        Y_cpu = torch.empty((V, r_eff), dtype=torch.float32)
        for r0 in range(0, V, chunk_rows):
            r1 = min(r0 + chunk_rows, V)
            wc = w_lm_cpu[r0:r1].to(device=dev, dtype=torch.float32)
            Y_cpu[r0:r1].copy_((wc @ Z).cpu())
            del wc
        Q = _orthonormalize_tall(Y_cpu.to(dev)).cpu()
        del Y_cpu

    # Small projection B = Q^T @ W [r_eff, K]
    B = torch.zeros((r_eff, K), device=dev, dtype=torch.float32)
    for r0 in range(0, V, chunk_rows):
        r1 = min(r0 + chunk_rows, V)
        wc = w_lm_cpu[r0:r1].to(device=dev, dtype=torch.float32)
        qc = Q[r0:r1].to(dev)
        B.add_(qc.T @ wc)
        del wc, qc

    Ub, S, Vh = torch.linalg.svd(B.cpu().double(), full_matrices=False)
    Ub_r = Ub[:, :rank].float()
    S_r = S[:rank].float()
    V_r = Vh[:rank, :].float().to(torch.float16).contiguous()  # [rank, K]

    # U_r = (Q @ Ub_r) * S_r [V, rank]
    U_r = (Q @ Ub_r) * S_r.unsqueeze(0)

    # Stride-256 offline permutation: perm[blk * rows_per_blk + j] = j * 256 + blk
    rows_per_blk = V // 256
    perm_ids = torch.arange(V, dtype=torch.int32).reshape(rows_per_blk, 256).T.reshape(-1).contiguous()
    U_perm = U_r[perm_ids.long()]

    # Asymmetric per-row INT4 quantization of U_perm [V, rank]
    u_min = U_perm.amin(dim=-1)
    u_max = U_perm.amax(dim=-1)
    u_diff = u_max - u_min
    u_sc = torch.where(u_diff > 0.0, (u_diff / 15.0).clamp(min=1e-8), torch.zeros_like(u_diff))
    U_scales = u_sc.to(torch.float16)
    sc_f32 = U_scales.float()
    inv_sc = torch.where(sc_f32 > 0.0, 1.0 / sc_f32, torch.zeros_like(sc_f32))
    U_zeros = (-u_min * inv_sc).to(torch.float16)

    q = torch.round((U_perm - u_min.unsqueeze(-1)) * inv_sc.unsqueeze(-1)).clamp(0.0, 15.0).to(torch.int32)
    q8 = q.reshape(V, rank // 8, 8)
    U_qweight = (
        q8[..., 0]
        | (q8[..., 1] << 4)
        | (q8[..., 2] << 8)
        | (q8[..., 3] << 12)
        | (q8[..., 4] << 16)
        | (q8[..., 5] << 20)
        | (q8[..., 6] << 24)
        | (q8[..., 7] << 28)
    ).contiguous()

    hot_ids = torch.arange(n_hot, dtype=torch.int32).contiguous()
    dt = time.perf_counter() - t0
    vram_mb = (V_r.nbytes + U_qweight.nbytes + U_scales.nbytes + U_zeros.nbytes + perm_ids.nbytes + hot_ids.nbytes) / (1000 * 1000)
    print(f"[C2F-{rank} Nanbeige] Built factor in {dt:.2f}s | V={V}, K={K} | VRAM={vram_mb:.2f} MB", flush=True)

    return {
        "V": V,
        "K": K,
        "rank": rank,
        "V_r": V_r.cpu(),
        "U_qweight": U_qweight.cpu(),
        "U_scales": U_scales.cpu(),
        "U_zeros": U_zeros.cpu(),
        "perm_ids": perm_ids.cpu(),
        "hot_ids": hot_ids.cpu(),
    }


@torch.no_grad()
def build_c2f_nanbeige(
    model_dir: str = DEFAULT_MODEL_DIR,
    save_path: str = DEFAULT_C2F_PATH,
    rank: int = 128,
    n_hot: int = 1024,
) -> Dict[str, object]:
    """Stream `lm_head.weight` from Nanbeige4.3-3B safetensors and save `c2f_lm_head_r128.pt`."""
    reader = _SafetensorsReader(model_dir)
    w_lm = reader.get_tensor("lm_head.weight")
    payload = build_c2f_from_weight_tensor(w_lm, rank=rank, n_hot=n_hot)
    del w_lm
    reader.close()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(payload, save_path)
    print(f"[C2F-{rank} Nanbeige] Saved {save_path}", flush=True)
    return payload


class C2FLMHeadNanbeige:
    """Rank-128 Stride-256 Coarse-to-Fine Q4_1 LM Head for Nanbeige4.3-3B (100% CUDAGraph-safe)."""

    def __init__(
        self,
        V_r: torch.Tensor,
        U_qweight: torch.Tensor,
        U_scales: torch.Tensor,
        U_zeros: torch.Tensor,
        perm_ids: torch.Tensor,
        hot_ids: torch.Tensor,
        device: str = "cuda",
        stage1_per_block: int = 4,
    ) -> None:
        if stage1_per_block not in (2, 4):
            raise ValueError(f"stage1_per_block must be 2 or 4, got {stage1_per_block}")
        dev = torch.device(device)
        self.V = int(U_qweight.shape[0])
        self.rank = int(V_r.shape[0])
        self.K = int(V_r.shape[1])
        self.stage1_per_block = int(stage1_per_block)
        self.n_cand = 256 * self.stage1_per_block
        self.n_hot = int(hot_ids.numel())
        self.n_total = self.n_cand + self.n_hot

        self.V_r = V_r.to(device=dev, dtype=torch.float16).contiguous()
        self.U_qweight = U_qweight.to(device=dev, dtype=torch.int32).contiguous()
        self.U_scales = U_scales.to(device=dev, dtype=torch.float16).contiguous()
        self.U_zeros = U_zeros.to(device=dev, dtype=torch.float16).contiguous()
        self.perm_ids = perm_ids.to(device=dev, dtype=torch.int32).contiguous()
        self.hot_ids = hot_ids.to(device=dev, dtype=torch.int32).contiguous()

        # Pre-allocated static scratch buffers (ZERO dynamic allocations during replay!)
        self._z_buf = torch.empty((self.rank,), device=dev, dtype=torch.float32)
        self._x_q8_buf = torch.empty(((self.K // 32) * 36,), device=dev, dtype=torch.uint8)
        self._cand_ids = torch.empty((self.n_cand,), device=dev, dtype=torch.int32)
        self._stage2_tok_ids = torch.empty((self.n_total,), device=dev, dtype=torch.int32)
        self._stage2_logits = torch.empty((self.n_total,), device=dev, dtype=torch.float32)
        self._top1_id = torch.empty((1,), device=dev, dtype=torch.int32)
        self._top1_val = torch.empty((1,), device=dev, dtype=torch.float32)

    @classmethod
    def from_file(
        cls,
        path: str = DEFAULT_C2F_PATH,
        device: str = "cuda",
        stage1_per_block: int = 4,
    ) -> "C2FLMHeadNanbeige":
        p = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            V_r=p["V_r"],
            U_qweight=p["U_qweight"],
            U_scales=p["U_scales"],
            U_zeros=p["U_zeros"],
            perm_ids=p["perm_ids"],
            hot_ids=p["hot_ids"],
            device=device,
            stage1_per_block=stage1_per_block,
        )

    @property
    def vram_bytes(self) -> int:
        return (
            self.V_r.nbytes
            + self.U_qweight.nbytes
            + self.U_scales.nbytes
            + self.U_zeros.nbytes
            + self.perm_ids.nbytes
            + self.hot_ids.nbytes
        )

    def forward(
        self,
        x_bf16: torch.Tensor,
        w_q4: torch.Tensor,
        w_sc: torch.Tensor,
        w_mn: torch.Tensor,
        lm_head_is_pinned: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run Stage-1 (INT4 C2F-128) + Stage-2 (exact Q4_1 __dp4a) -> (top1_id, top1_val, (tok_ids, logits))."""
        x_flat = x_bf16.reshape(-1)
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        x_is_bf16 = 1 if x_flat.dtype == torch.bfloat16 else 0

        mod = _get_c2f_nb_module()
        # Stage 1a: z = V_r @ x + Fused x -> BlockQ8_1_EO
        mod.get_kernel("c2f_nb_project_z_q8_kernel").launch(
            (max(self.rank, self.K // 32),),
            (128,),
            (self.V_r, x_flat, self._z_buf, self._x_q8_buf, self.rank, self.K, x_is_bf16),
        )
        # Stage 1b: 128-bit uint4 INT4 U_r_perm @ z -> 1024 (or 512) candidates
        mod.get_kernel("c2f_nb_stage1_int4_top1024_kernel").launch(
            (256,),
            (256,),
            (
                self.U_qweight,
                self.U_scales,
                self.U_zeros,
                self.perm_ids,
                self._z_buf,
                self._cand_ids,
                self.V,
                self.rank,
                self.stage1_per_block,
            ),
        )
        # Stage 2: Exact Q4_1 __dp4a dot product (VRAM or CUDA-Pinned Host RAM via UVA ptrs!)
        if lm_head_is_pinned:
            q4_arg = ctypes.c_uint64(int(w_q4.data_ptr()))
            sc_arg = ctypes.c_uint64(int(w_sc.data_ptr()))
            mn_arg = ctypes.c_uint64(int(w_mn.data_ptr()))
        else:
            q4_arg, sc_arg, mn_arg = w_q4, w_sc, w_mn

        mod.get_kernel("c2f_nb_stage2_q4_1_dp4a_kernel").launch(
            ((self.n_total + 3) // 4,),
            (128,),
            (
                q4_arg,
                sc_arg,
                mn_arg,
                self._x_q8_buf,
                self._cand_ids,
                self.hot_ids,
                self._stage2_tok_ids,
                self._stage2_logits,
                self.K,
                self.n_cand,
                self.n_hot,
            ),
        )
        # Stage 2 Argmax
        mod.get_kernel("c2f_nb_argmax_kernel").launch(
            (1,),
            (256,),
            (self._stage2_tok_ids, self._stage2_logits, self._top1_id, self._top1_val, self.n_total),
        )
        return self._top1_id, self._top1_val, (self._stage2_tok_ids, self._stage2_logits)

    def forward_batched_m(
        self,
        x_m: torch.Tensor,
        w_q4: torch.Tensor,
        w_sc: torch.Tensor,
        w_mn: torch.Tensor,
        out_ids_i64: torch.Tensor,
        lm_head_is_pinned: bool = False,
    ) -> torch.Tensor:
        """100% CUDAGraph-safe batched M-token C2F LM Head (for Wave 2 M=4 verification)."""
        for m in range(int(x_m.shape[0])):
            top1_id, _, _ = self.forward(x_m[m], w_q4, w_sc, w_mn, lm_head_is_pinned=lm_head_is_pinned)
            out_ids_i64[m : m + 1].copy_(top1_id)
        return out_ids_i64


def _bench_graph_us(fn, warmup: int = 10, iters: int = 100) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / (5 * iters)


@torch.no_grad()
def run_synthetic_self_test() -> None:
    dev = torch.device("cuda")
    V, K, rank, n_hot = 166144, 3072, 128, 1024
    print(f"=== Nanbeige4.3-3B C2F-{rank} + Hot-{n_hot} Q4_1 Synthetic Self-Test (V={V}, K={K}) ===")
    torch.manual_seed(2026)

    # Synthetic low-rank + noise lm_head matching exact Nanbeige4.3-3B shape [166144, 3072]
    U_true = torch.randn((V, rank), dtype=torch.float32) * 0.08
    V_true = torch.randn((rank, K), dtype=torch.float32) * 0.08
    w_lm_cpu = (U_true @ V_true + torch.randn((V, K), dtype=torch.float32) * 0.015).to(torch.bfloat16)

    # Build C2F-128 factor
    payload = build_c2f_from_weight_tensor(w_lm_cpu, rank=rank, n_hot=n_hot, chunk_rows=16384, device="cuda")
    c2f = C2FLMHeadNanbeige(
        V_r=payload["V_r"],
        U_qweight=payload["U_qweight"],
        U_scales=payload["U_scales"],
        U_zeros=payload["U_zeros"],
        perm_ids=payload["perm_ids"],
        hot_ids=payload["hot_ids"],
        device="cuda",
        stage1_per_block=4,
    )

    # Quantize synthetic lm_head to Q4_1 on GPU (319 MB VRAM!)
    w_q4 = torch.empty((V, K // 2), device=dev, dtype=torch.uint8)
    w_sc = torch.empty((V, K // 32), device=dev, dtype=torch.float16)
    w_mn = torch.empty((V, K // 32), device=dev, dtype=torch.float16)
    for r0 in range(0, V, 16384):
        r1 = min(r0 + 16384, V)
        q4_c, sc_c, mn_c = quantize_q4_1(w_lm_cpu[r0:r1].to(dev))
        w_q4[r0:r1].copy_(q4_c)
        w_sc[r0:r1].copy_(sc_c)
        w_mn[r0:r1].copy_(mn_c)
        del q4_c, sc_c, mn_c

    # 1. Verify Stage-2 Q4_1 __dp4a vs exact dequantize_q4_1(w_q4, w_sc, w_mn) @ x
    x0 = torch.randn((K,), device=dev, dtype=torch.bfloat16)
    _, _, (s2_ids, s2_logits) = c2f.forward(x0, w_q4, w_sc, w_mn)
    sel = s2_ids.long()
    w_sel_f32 = dequantize_q4_1(w_q4[sel], w_sc[sel], w_mn[sel], out_dtype=torch.float32)
    ref_s2 = w_sel_f32 @ x0.float()
    s2_cos = float(F.cosine_similarity(s2_logits, ref_s2, dim=0).item())
    print(f"  [1] Stage-2 Q4_1 __dp4a vs exact dequantize_q4_1 matmul: cos = {s2_cos:.7f}")
    assert s2_cos >= 0.9998, f"Stage-2 Q4_1 cos too low: {s2_cos}"

    # 2. Verify Top-1 exact match on 64 realistic low-rank+noise queries against full Q4_1 matmul
    V_true_gpu = V_true.to(dev)
    hits = 0
    n_q = 64
    queries = []
    for i in range(n_q):
        z = torch.randn((rank,), device=dev)
        h = (z @ V_true_gpu + torch.randn((K,), device=dev) * 0.02).to(torch.bfloat16)
        queries.append(h)
        # Full exact Q4_1 logits in chunks
        best_val = -1e38
        best_id = 0
        for r0 in range(0, V, 16384):
            r1 = min(r0 + 16384, V)
            wd = dequantize_q4_1(w_q4[r0:r1], w_sc[r0:r1], w_mn[r0:r1], out_dtype=torch.float32)
            logits_c = wd @ h.float()
            mv, mi = logits_c.max(dim=0)
            if float(mv.item()) > best_val:
                best_val = float(mv.item())
                best_id = r0 + int(mi.item())
        pred_id, _, _ = c2f.forward(h, w_q4, w_sc, w_mn)
        if int(pred_id.item()) == best_id:
            hits += 1
    acc = 100.0 * hits / n_q
    print(f"  [2] Top-1 Exact Match vs Full Q4_1 (V={V}): {hits}/{n_q} ({acc:.2f}%)")
    assert acc == 100.0, f"Expected 100% synthetic top-1 match, got {acc:.2f}%"

    # 3. Verify forward_batched_m (M=4) inside CUDAGraph
    x_m4 = torch.stack(queries[:4], dim=0).contiguous()
    out_eager = torch.empty((4,), device=dev, dtype=torch.int64)
    out_graph = torch.empty((4,), device=dev, dtype=torch.int64)
    c2f.forward_batched_m(x_m4, w_q4, w_sc, w_mn, out_eager)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        c2f.forward_batched_m(x_m4, w_q4, w_sc, w_mn, out_graph)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        c2f.forward_batched_m(x_m4, w_q4, w_sc, w_mn, out_graph)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_graph), "forward_batched_m CUDAGraph mismatch!"
    print("  [3] forward_batched_m (M=4) CUDAGraph bit-exact replay: PASS")

    # 4. CUDAGraph latency benchmark (Stage-2 only + Total S1+S2)
    mod = _get_c2f_nb_module()
    us_s2 = _bench_graph_us(
        lambda: mod.get_kernel("c2f_nb_stage2_q4_1_dp4a_kernel").launch(
            ((c2f.n_total + 3) // 4,), (128,),
            (w_q4, w_sc, w_mn, c2f._x_q8_buf, c2f._cand_ids, c2f.hot_ids, c2f._stage2_tok_ids, c2f._stage2_logits, c2f.K, c2f.n_cand, c2f.n_hot),
        ),
        warmup=10, iters=100,
    )
    us_tot = _bench_graph_us(lambda: c2f.forward(x0, w_q4, w_sc, w_mn), warmup=10, iters=100)
    print(f"  [4] VRAM CUDAGraph Latency: Stage-2 = {us_s2:.2f} us | Total (S1+S2, n_total={c2f.n_total}) = {us_tot:.2f} us")
    print(f"  [5] C2F-{rank} Factor VRAM Footprint: {c2f.vram_bytes / (1000*1000):.2f} MB (vs 319.0 MB Q4_1 / 1020.8 MB BF16)")
    print("[PASS] c2f_lm_head_nanbeige.py synthetic self-test passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nanbeige4.3-3B C2F-128 Q4_1 LM Head")
    parser.add_argument("--test", action="store_true", help="Run synthetic self-test")
    parser.add_argument("--build", action="store_true", help="Build C2F factor from safetensors")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--save-path", default=DEFAULT_C2F_PATH)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--hot-k", type=int, default=1024)
    args = parser.parse_args()

    if not args.test and not args.build:
        args.test = True
    if args.test:
        run_synthetic_self_test()
    if args.build:
        build_c2f_nanbeige(
            model_dir=args.model_dir,
            save_path=args.save_path,
            rank=args.rank,
            n_hot=args.hot_k,
        )


if __name__ == "__main__":
    main()
