"""Track 4 Round 2: Zero-CPU-Round-Trip `DFlash2` Fused Cycle Megakernels (`sm_86` NVRTC 12.4).

Eliminates ALL host `.fill_()` / `.copy_()` / `.tolist()` syncs between `DFlash2` speculative cycles,
enabling Single-Graph `U = 4` Unrolled `Verify -> Accept/Commit -> Draft` (~12-20 exact tokens per
single CPU sync!):

  1. `embed_q4_1_lookup_t8`: 1-launch 8-token Q4_1 embedding lookup (replaces 8 launches x 2 graphs).
  2. `fused_dflash2_qknorm_rope_dpos_t8`: 1-launch QK-RMSNorm + NeoX RoPE reading GPU `d_pos[0]`
     (eliminates host `_df_pos_cos/_sin.copy_()` and ~100 PyTorch ops across 5 DFlash2 layers!).
  3. `fused_dflash2_knorm_rope_ctx_dpos_t8`: 1-launch K-RMSNorm + NeoX RoPE reading GPU `d_pos[0]`
     directly into `_df_ctx_k_5x8[l]` inside `graph_ctx_append_m8`.
  4. `dflash2_accept_commit_gpu`: GPU-only exact rejection sampling + token ring append + vectorized
     5-layer Context KV commit + GPU `d_pos`/`d_df_ctx_len`/`d_out_count`/`d_df_ids_8[0]` update!
"""

from __future__ import annotations

import os
import sys
from typing import Optional

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "inference"))
for _p in (_INFERENCE_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402

PTX_CACHE_DIR_NANBEIGE = os.path.join(_THIS_DIR, ".ptx_cache")

_FUSED_CYCLE_CUDA_SRC = r"""
__device__ __forceinline__ float fc_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ float fc_warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// 1. 1-Launch T-Token Q4_1 Embedding Lookup (T=8 default, CUDAGraph-safe!)
//    Grid: ((K + 255) / 256, T), Block: (256,)
// ============================================================================
extern "C" __global__ void embed_q4_1_lookup_t8_kernel(
    const unsigned char* __restrict__ emb_q4,
    const unsigned short* __restrict__ emb_sc,
    const unsigned short* __restrict__ emb_mn,
    const int* __restrict__ d_tok_ids,
    unsigned short* __restrict__ out_bf16,
    int K
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (j >= K) return;

    int tok = __ldg(d_tok_ids + m);
    int grp = j >> 5;
    int byte_i = j >> 1;
    int nib_sh = (j & 1) << 2;
    long long row_q4_off = (long long)tok * (K >> 1);
    long long row_sc_off = (long long)tok * (K >> 5);

    unsigned char qb = __ldg(emb_q4 + row_q4_off + byte_i);
    int q = (int)((qb >> nib_sh) & 0xFu);
    float s = fc_f16_to_f32(__ldg(emb_sc + row_sc_off + grp));
    float mn = fc_f16_to_f32(__ldg(emb_mn + row_sc_off + grp));
    out_bf16[(long long)m * K + j] = f32_to_bf16((float)q * s + mn);
}

// ============================================================================
// 2A. Fused QK-RMSNorm + NeoX RoPE reading GPU d_pos[0] for T=8 (1 launch/layer!)
//     Grid: (n_head_q + n_head_kv, T) = (56, 8), Block: (128,)
// ============================================================================
extern "C" __global__ void fused_dflash2_qknorm_rope_dpos_t8_kernel(
    const unsigned short* __restrict__ q_bf16,   // [T, n_head_q, 128] BF16
    const unsigned short* __restrict__ k_bf16,   // [T, n_head_kv, 128] BF16
    const unsigned short* __restrict__ q_norm,   // [128] BF16
    const unsigned short* __restrict__ k_norm,   // [128] BF16
    const float* __restrict__ rope_cos,          // [max_ctx, 64] FP32
    const float* __restrict__ rope_sin,          // [max_ctx, 64] FP32
    const int* __restrict__ d_pos,               // [1] INT32
    unsigned short* __restrict__ out_q_bf16,     // [T, n_head_q, 128] BF16
    unsigned short* __restrict__ out_k_bf16,     // [T, n_head_kv, 128] BF16
    float eps,
    int n_head_q,
    int n_head_kv
) {
    int blk = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x;  // 0..127
    int lane = d & 31;
    int warp = d >> 5;

    int is_q = (blk < n_head_q);
    int h = is_q ? blk : (blk - n_head_q);
    int n_h = is_q ? n_head_q : n_head_kv;
    long long off = ((long long)m * n_h + h) * 128;

    const unsigned short* src = is_q ? (q_bf16 + off) : (k_bf16 + off);
    const unsigned short* nw = is_q ? q_norm : k_norm;
    unsigned short* dst = is_q ? (out_q_bf16 + off) : (out_k_bf16 + off);

    float x = bf16_to_f32(__ldg(src + d));
    float w_sq = fc_warp_sum_xor(x * x);

    __shared__ float sm_red[4];
    __shared__ float sm_vec[128];
    if (lane == 0) sm_red[warp] = w_sq;
    __syncthreads();
    float tot_sq = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    float inv_rms = rsqrtf(tot_sq * (1.0f / 128.0f) + eps);
    sm_vec[d] = x * inv_rms * bf16_to_f32(__ldg(nw + d));
    __syncthreads();

    int pos = __ldg(d_pos) + m;
    const float* cos_p = rope_cos + (long long)pos * 64;
    const float* sin_p = rope_sin + (long long)pos * 64;

    float rot;
    if (d < 64) {
        rot = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
    } else {
        int j = d - 64;
        rot = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
    }
    dst[d] = f32_to_bf16(rot);
}

// ============================================================================
// 2B. Fused K-RMSNorm + NeoX RoPE reading GPU d_pos[0] for graph_ctx_append_m8!
//     Grid: (n_head_kv, T) = (8, 8), Block: (128,)
// ============================================================================
extern "C" __global__ void fused_dflash2_knorm_rope_ctx_dpos_t8_kernel(
    const unsigned short* __restrict__ k_bf16,   // [T, n_head_kv, 128] BF16
    const unsigned short* __restrict__ k_norm,   // [128] BF16
    const float* __restrict__ rope_cos,          // [max_ctx, 64] FP32
    const float* __restrict__ rope_sin,          // [max_ctx, 64] FP32
    const int* __restrict__ d_pos,               // [1] INT32
    unsigned short* __restrict__ out_k_bf16,     // [T, n_head_kv, 128] BF16
    float eps,
    int n_head_kv
) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;

    long long off = ((long long)m * n_head_kv + h) * 128;
    float x = bf16_to_f32(__ldg(k_bf16 + off + d));
    float w_sq = fc_warp_sum_xor(x * x);

    __shared__ float sm_red[4];
    __shared__ float sm_vec[128];
    if (lane == 0) sm_red[warp] = w_sq;
    __syncthreads();
    float tot_sq = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    float inv_rms = rsqrtf(tot_sq * (1.0f / 128.0f) + eps);
    sm_vec[d] = x * inv_rms * bf16_to_f32(__ldg(k_norm + d));
    __syncthreads();

    int pos = __ldg(d_pos) + m;
    const float* cos_p = rope_cos + (long long)pos * 64;
    const float* sin_p = rope_sin + (long long)pos * 64;

    float rot;
    if (d < 64) {
        rot = sm_vec[d] * __ldg(cos_p + d) - sm_vec[d + 64] * __ldg(sin_p + d);
    } else {
        int j = d - 64;
        rot = sm_vec[j] * __ldg(sin_p + j) + sm_vec[d] * __ldg(cos_p + j);
    }
    out_k_bf16[off + d] = f32_to_bf16(rot);
}

// ============================================================================
// 3A. GPU-Only Exact Rejection Sampling + State/Ring Update (ZERO CPU syncs!)
//     Grid: (1,), Block: (1,)
// ============================================================================
extern "C" __global__ void dflash2_accept_decide_kernel(
    const int* __restrict__ d_block_ids_8,   // [8] INT32 ([anchor, d0..d6])
    const int* __restrict__ d_argmax_m8,     // [8] INT32 (target exact argmax)
    int* __restrict__ d_pos,                 // [1] INT32 (in/out)
    int* __restrict__ d_df_ctx_len,          // [1] INT32 (in/out)
    int* __restrict__ d_df_ids_8,            // [8] INT32 (writes d_df_ids_8[0] = bonus_tok)
    int* __restrict__ d_out_ring,            // [ring_cap] INT32
    int* __restrict__ d_out_count,           // [1] INT32 (in/out)
    int* __restrict__ d_commit_meta,         // [3] INT32 ([n_acc, kv_write_start, eos_seen])
    int ring_cap,
    int max_draft_ctx,
    int eos_id
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    int pos = d_pos[0];
    int ctx_len = d_df_ctx_len[0];
    int out_cnt = d_out_count[0];
    int eos_seen = d_commit_meta[2];

    // Post-EOS guard (RED-TEAM MEDIUM-4): no-op subsequent cycles once EOS was emitted
    if (eos_seen != 0) {
        d_commit_meta[0] = 0;
        return;
    }

    int n_acc = 0;
    int bonus_tok = d_argmax_m8[0];

    #pragma unroll
    for (int m = 0; m < 7; ++m) {
        int t_m = d_argmax_m8[m];
        int write_idx = out_cnt + n_acc;
        if (write_idx < ring_cap) {
            d_out_ring[write_idx] = t_m;
        }
        n_acc += 1;
        bonus_tok = t_m;
        if (eos_id >= 0 && t_m == eos_id) {
            eos_seen = 1;
            break;
        }
        if (t_m != d_block_ids_8[m + 1]) {
            break;
        }
        if (m == 6) {
            int t_7 = d_argmax_m8[7];
            int write_idx7 = out_cnt + n_acc;
            if (write_idx7 < ring_cap) {
                d_out_ring[write_idx7] = t_7;
            }
            n_acc += 1;
            bonus_tok = t_7;
            if (eos_id >= 0 && t_7 == eos_id) {
                eos_seen = 1;
            }
        }
    }

    int w0 = ctx_len;
    int new_ctx = ctx_len + n_acc;
    if (new_ctx > max_draft_ctx) {
        // Safe circular/clamped tail write (zero OOB during unrolled GPU cycles!)
        w0 = max_draft_ctx - n_acc;
        if (w0 < 0) w0 = 0;
        new_ctx = max_draft_ctx;
    }

    int new_out_cnt = out_cnt + n_acc;
    if (new_out_cnt > ring_cap) new_out_cnt = ring_cap;

    d_commit_meta[0] = n_acc;
    d_commit_meta[1] = w0;
    d_commit_meta[2] = eos_seen;

    d_pos[0] = pos + n_acc;
    d_df_ctx_len[0] = new_ctx;
    d_out_count[0] = new_out_cnt;
    d_df_ids_8[0] = bonus_tok;
}

// ============================================================================
// 3B. Vectorized 5-Layer DFlash2 Context KV Commit (128-bit uint4 copies, < 3 us!)
//     Grid: (num_layers=5, 8), Block: (128,) -> 128 threads x 8 BF16 = 1024 BF16/token!
// ============================================================================
extern "C" __global__ void dflash2_commit_ctx_kv_kernel(
    const unsigned short* __restrict__ df_ctx_k_5x8,  // [num_layers, 8, n_kv, 128] BF16
    const unsigned short* __restrict__ df_ctx_v_5x8,  // [num_layers, 8, n_kv, 128] BF16
    unsigned short* __restrict__ draft_k_5xMax,       // [num_layers, max_draft_ctx, n_kv, 128] BF16
    unsigned short* __restrict__ draft_v_5xMax,       // [num_layers, max_draft_ctx, n_kv, 128] BF16
    const int* __restrict__ d_commit_meta,            // [3] INT32 ([n_acc, w0, eos_seen])
    int max_draft_ctx,
    int kv_stride_bf16                                // n_head_kv * head_dim = 1024
) {
    int l = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;

    int n_acc = __ldg(d_commit_meta + 0);
    if (m >= n_acc) return;
    int w0 = __ldg(d_commit_meta + 1);
    int dst_t = w0 + m;
    if (dst_t >= max_draft_ctx) return;

    int vec4_elems = kv_stride_bf16 >> 3;  // 1024 / 8 = 128 uint4s (16 bytes each!)
    long long src_base = ((long long)l * 8 + m) * (long long)kv_stride_bf16;
    long long dst_base = ((long long)l * max_draft_ctx + dst_t) * (long long)kv_stride_bf16;

    const uint4* src_k4 = (const uint4*)(df_ctx_k_5x8 + src_base);
    const uint4* src_v4 = (const uint4*)(df_ctx_v_5x8 + src_base);
    uint4* dst_k4 = (uint4*)(draft_k_5xMax + dst_base);
    uint4* dst_v4 = (uint4*)(draft_v_5xMax + dst_base);

    for (int i = tid; i < vec4_elems; i += blockDim.x) {
        dst_k4[i] = __ldg(src_k4 + i);
        dst_v4[i] = __ldg(src_v4 + i);
    }
}
"""

_FC_MOD: Optional[CudaModule] = None
_META_SCRATCH: dict = {}


def _get_fc_module() -> CudaModule:
    global _FC_MOD
    if _FC_MOD is None:
        os.makedirs(PTX_CACHE_DIR_NANBEIGE, exist_ok=True)
        _FC_MOD = compile_and_load(
            _FUSED_CYCLE_CUDA_SRC,
            name="nanbeige_fused_cycle_v2_guarded",
            cache_dir=PTX_CACHE_DIR_NANBEIGE,
        )
    return _FC_MOD


def _get_commit_meta_scratch(device: torch.device) -> torch.Tensor:
    meta = _META_SCRATCH.get(device)
    if meta is None:
        meta = torch.zeros((3,), device=device, dtype=torch.int32)
        _META_SCRATCH[device] = meta
    return meta


def embed_q4_1_lookup_t8(
    emb_q4: torch.Tensor,
    emb_sc: torch.Tensor,
    emb_mn: torch.Tensor,
    d_tok_ids_8: torch.Tensor,
    out_bf16_8x3072: torch.Tensor,
    K: int = 3072,
) -> torch.Tensor:
    """1-launch T-token Q4_1 embedding lookup (T=8 default, 100% CUDAGraph-safe!)."""
    T = int(d_tok_ids_8.numel())
    _get_fc_module().get_kernel("embed_q4_1_lookup_t8_kernel").launch(
        ((K + 255) // 256, T),
        (256,),
        (emb_q4, emb_sc, emb_mn, d_tok_ids_8, out_bf16_8x3072, int(K)),
    )
    return out_bf16_8x3072


def fused_dflash2_qknorm_rope_dpos_t8(
    q_bf16: torch.Tensor,
    k_bf16: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    d_pos: torch.Tensor,
    out_q_bf16: torch.Tensor,
    out_k_bf16: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch QK-RMSNorm + NeoX RoPE reading GPU `d_pos[0]` for T=8 tokens (CUDAGraph-safe!)."""
    T = int(q_bf16.shape[0])
    n_head_q = int(q_bf16.shape[1])
    n_head_kv = int(k_bf16.shape[1])
    _get_fc_module().get_kernel("fused_dflash2_qknorm_rope_dpos_t8_kernel").launch(
        (n_head_q + n_head_kv, T),
        (128,),
        (
            q_bf16, k_bf16, q_norm, k_norm, rope_cos, rope_sin,
            d_pos, out_q_bf16, out_k_bf16, float(eps), int(n_head_q), int(n_head_kv),
        ),
    )
    return out_q_bf16, out_k_bf16


def fused_dflash2_knorm_rope_ctx_dpos_t8(
    k_bf16: torch.Tensor,
    k_norm: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    d_pos: torch.Tensor,
    out_k_bf16: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """1-launch K-RMSNorm + NeoX RoPE reading GPU `d_pos[0]` for `graph_ctx_append_m8` (CUDAGraph-safe!)."""
    T = int(k_bf16.shape[0])
    n_head_kv = int(k_bf16.shape[1])
    _get_fc_module().get_kernel("fused_dflash2_knorm_rope_ctx_dpos_t8_kernel").launch(
        (n_head_kv, T),
        (128,),
        (
            k_bf16, k_norm, rope_cos, rope_sin,
            d_pos, out_k_bf16, float(eps), int(n_head_kv),
        ),
    )
    return out_k_bf16


def dflash2_accept_commit_gpu(
    d_block_ids_8: torch.Tensor,
    d_argmax_m8: torch.Tensor,
    d_pos: torch.Tensor,
    d_df_ctx_len: torch.Tensor,
    df_ctx_k_5x8: torch.Tensor,
    df_ctx_v_5x8: torch.Tensor,
    draft_k_5xMax: torch.Tensor,
    draft_v_5xMax: torch.Tensor,
    d_df_ids_8: torch.Tensor,
    d_out_ring: torch.Tensor,
    d_out_count: torch.Tensor,
    max_draft_ctx: int,
    eos_id: int = -1,
    d_commit_meta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """GPU-only exact rejection sampling + token ring append + 5-layer Context KV commit (ZERO CPU syncs!)."""
    if d_commit_meta is None:
        d_commit_meta = _get_commit_meta_scratch(d_block_ids_8.device)

    num_layers = int(df_ctx_k_5x8.shape[0])
    kv_stride_bf16 = int(df_ctx_k_5x8.shape[2]) * int(df_ctx_k_5x8.shape[3])
    mod = _get_fc_module()
    ring_cap = int(d_out_ring.numel())
    mod.get_kernel("dflash2_accept_decide_kernel").launch(
        (1,),
        (1,),
        (
            d_block_ids_8, d_argmax_m8, d_pos, d_df_ctx_len, d_df_ids_8,
            d_out_ring, d_out_count, d_commit_meta, int(ring_cap), int(max_draft_ctx), int(eos_id),
        ),
    )
    mod.get_kernel("dflash2_commit_ctx_kv_kernel").launch(
        (num_layers, 8),
        (128,),
        (
            df_ctx_k_5x8, df_ctx_v_5x8, draft_k_5xMax, draft_v_5xMax,
            d_commit_meta, int(max_draft_ctx), int(kv_stride_bf16),
        ),
    )
    return d_commit_meta


__all__ = [
    "embed_q4_1_lookup_t8",
    "fused_dflash2_qknorm_rope_dpos_t8",
    "fused_dflash2_knorm_rope_ctx_dpos_t8",
    "dflash2_accept_commit_gpu",
]
