"""Wave 17 (Moonshot #3): Mixed-Precision `100` Native `UD-IQ2_S` + `94-96` `W2_G128` (`194-196/256`
VRAM Experts = `>99.4%` Hit Rate!) on Wave 14's Pure 2-Graph Zero-Sync Engine @ `128K` (`<= 9.55 GiB`!).

Architecture:
  1. **Three-Tier Expert Hierarchy (Zero Fragmentation, `preserve_layer_capacities=True`)**:
     - Tier 1 (Ranks `0..99`, `100` hottest experts/layer, `~95%` of routing): **100% exact native `UD-IQ2_S`**
       in GPU VRAM (`4.17 GiB`).
     - Tier 2 (Ranks `100..195`, `94-96` warm/cold experts/layer, `~4.4%` of routing): **`W2_G128` (`2.125 bpw`)**
       loaded from `E:\\models\\Qwen4-35B-A3B-UD-IQ2_S\\cold_experts_w2.bin` into GPU VRAM (`~2.92-2.99 GiB`),
       executed via `moe_batched_gemv_w2_dp4a` at `300+ GB/s` GDDR6 (~19x faster than PCIe!).
     - Tier 3 (Ranks `196..255`, `60` coldest experts/layer, `< 0.6%` of routing): Pinned Host RAM
       (pruned by Wave 11D `cold_prune_tau=0.14` unless top-1 / heavy!).
  2. **Zero-Sync 2-Graph CUDAGraph Dispatch (`g_l0` + `g_l1_to_39`)**:
     - `moe_split_native_w2_kernel` (1 warp, `< 0.5 us`, zero CPU sync): partitions `topk_ids[0..k_active-1]`
       into Native (`d_n_nat`) and `W2_G128` (`d_n_w2`) pointer lists on GPU.
     - Native experts run `moe_fused_gate_up_swiglu_q8_1` + `moe_batched_gemv_gguf_q8_1(..., d_k_active=d_n_nat)`.
     - `W2_G128` experts run `moe_batched_gemv_w2_dp4a(..., d_k_active=d_n_w2)` (zero work when `d_n_w2 == 0`!).
     - `moe_merge_native_w2_down_kernel` (`< 1 us`) scatters both back into `moe_down[0..k_active-1]`
       for `moe_reduce_and_hc_combine_rmsnorm_q8_1`.
  3. **Keeps `output.weight` IN VRAM** + `C2F-128` + `128K` INT4 KV + `QSA 2048` + `-680` native fusions
     strictly inside `<= 9.55 GiB` VRAM (`<= 9.65 GiB` reserved)!
"""

from __future__ import annotations

import ctypes
import gc
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402
from engine_qwen4 import Qwen4MoEEngine  # noqa: E402
from fused_arch_kernels import (  # noqa: E402
    hc_combine_and_rmsnorm_q8_1,
    hc_w4_up_and_mix_pre,
    moe_router_topk_vram_aware,
)
from fused_moe_w4_kernels import (  # noqa: E402
    moe_fused_gate_up_swiglu_q8_1,
)
from fused_native_wave10_kernels import (  # noqa: E402
    hc_w4_down_silu_q8_1,
    moe_reduce_and_hc_combine_rmsnorm_q8_1,
    shexp_q5k_dual_gate_up_swiglu_q8_1,
)
from ggml_gemv_kernels import (  # noqa: E402
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    moe_batched_gemv_gguf_q8_1,
    quantize_x_q8_1,
)
from qwen4_native_down_turbo import (  # noqa: E402
    moe_native_down_k512_turbo,
)
from gguf_loader import (  # noqa: E402
    Qwen4HybridLoader,
)
from quant_cold_experts_w2 import (  # noqa: E402
    DEFAULT_OUT_BIN,
    EXPERT_PROJS,
    load_cold_experts_w2_header,
)
from qwen4_cold_w2_kernels import (  # noqa: E402
    moe_batched_fused_gate_up_swiglu_w2_dp4a,
    moe_batched_gemv_w2_dp4a,
)
from qwen4_ops_kernels import (  # noqa: E402
    advance_d_pos,
    hc_rms_norm,
    moe_router_topk,
    moe_swiglu_fuse,
    ple_ngram_hash_host,
)

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"
C2F_128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
MULTIDOMAIN_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_multidomain.pt")
FALLBACK_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")

_W17_DISPATCH_CUDA_SRC = r"""
// 1-warp (< 0.5 us) zero-sync partition of topk_ids[0..k_active-1] into Native vs W2_G128 lists!
extern "C" __global__ void moe_split_native_w2_kernel(
    const int* __restrict__ topk_ids,           // [top_k] int32
    const int* __restrict__ d_k_active,         // [1] int32 (nullable -> top_k)
    const unsigned char* __restrict__ is_w2,    // [256] uint8 (1=W2_G128 in VRAM, 0=Native)
    const long long* __restrict__ nat_tbl_g,
    const long long* __restrict__ nat_tbl_u,
    const long long* __restrict__ nat_tbl_d,
    const long long* __restrict__ w2_tbl_g,
    const long long* __restrict__ w2_tbl_u,
    const long long* __restrict__ w2_tbl_d,
    long long* __restrict__ out_nat_g,
    long long* __restrict__ out_nat_u,
    long long* __restrict__ out_nat_d,
    int* __restrict__ out_nat_slot,
    int* __restrict__ d_n_nat,
    long long* __restrict__ out_w2_g,
    long long* __restrict__ out_w2_u,
    long long* __restrict__ out_w2_d,
    int* __restrict__ out_w2_slot,
    int* __restrict__ d_n_w2,
    int* __restrict__ d_w2_hits_accum,          // nullable [1] int32
    int top_k
) {
    if (threadIdx.x != 0) return;
    int k_act = (d_k_active != 0) ? d_k_active[0] : top_k;
    if (k_act > top_k) k_act = top_k;
    int n_nat = 0;
    int n_w2 = 0;
    for (int k = 0; k < k_act; ++k) {
        int eid = topk_ids[k];
        if (is_w2[eid] != 0) {
            out_w2_g[n_w2] = w2_tbl_g[eid];
            out_w2_u[n_w2] = w2_tbl_u[eid];
            out_w2_d[n_w2] = w2_tbl_d[eid];
            out_w2_slot[n_w2] = k;
            n_w2++;
        } else {
            out_nat_g[n_nat] = nat_tbl_g[eid];
            out_nat_u[n_nat] = nat_tbl_u[eid];
            out_nat_d[n_nat] = nat_tbl_d[eid];
            out_nat_slot[n_nat] = k;
            n_nat++;
        }
    }
    d_n_nat[0] = n_nat;
    d_n_w2[0] = n_w2;
    if (d_w2_hits_accum != 0 && n_w2 > 0) {
        atomicAdd(d_w2_hits_accum, n_w2);
    }
}

// Scatter-merge nat_down[0..n_nat-1] and w2_down[0..n_w2-1] -> moe_down[slot, n_embd] (BF16, 128-bit uint4!)
// Grid: (n_embd / 256, top_k), Block: (32,) -> 8 BF16 (1 uint4) per thread!
extern "C" __global__ void moe_merge_native_w2_down_kernel(
    const uint4* __restrict__ nat_down,
    const int* __restrict__ nat_slot,
    const int* __restrict__ d_n_nat,
    const uint4* __restrict__ w2_down,
    const int* __restrict__ w2_slot,
    const int* __restrict__ d_n_w2,
    uint4* __restrict__ moe_down,
    int n_u4_per_row
) {
    const int idx = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_u4_per_row) return;

    int n_nat = __ldg(d_n_nat);
    if (idx < n_nat) {
        int dst_slot = __ldg(nat_slot + idx);
        moe_down[(long long)dst_slot * n_u4_per_row + col] = nat_down[(long long)idx * n_u4_per_row + col];
    }
    int n_w2 = __ldg(d_n_w2);
    if (idx < n_w2) {
        int dst_slot = __ldg(w2_slot + idx);
        moe_down[(long long)dst_slot * n_u4_per_row + col] = w2_down[(long long)idx * n_u4_per_row + col];
    }
}

struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ float w17_bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned short w17_f32_to_bf16(float f) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ unsigned short w17_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float w17_fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w17_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float w17_block_reduce_sum_256(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    v = w17_warp_sum_down(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) {
        tot = w17_warp_sum_down(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void w17_warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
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
    ((signed char*)dst->qs)[lane] = (signed char)q;
    if (lane == 0) {
        dst->d_f16 = w17_f32_to_f16(d_sc);
        dst->s_f16 = w17_f32_to_f16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// Wave 23 Zero-Loss Fused Split-Reduce: reads nat_down & w2_down directly!
// Eliminates 40x moe_merge_native_w2_down_kernel + 40x [8, 2048] HBM round-trips!
// Grid: (hc,), Block: (256,)
// ============================================================================
extern "C" __global__ void moe_reduce_split_nat_w2_hc_rmsnorm_q8_1_kernel(
    const unsigned short* __restrict__ nat_down,     // [top_k, n_embd] BF16
    const int* __restrict__ nat_slot_map,            // [top_k] INT32
    const int* __restrict__ d_n_nat,                 // [1] INT32
    const unsigned short* __restrict__ w2_down,      // [top_k, n_embd] BF16
    const int* __restrict__ w2_slot_map,             // [top_k] INT32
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
    const int n_groups = n_embd >> 5;

    __shared__ float smem[8];
    __shared__ float sm_w_nat[16];
    __shared__ float sm_w_w2[16];

    // 1. sh_gate = sigmoid(dot(sh_gate_w, cur_bf16))
    float gate_dot = 0.0f;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        gate_dot = fmaf(__ldg(sh_gate_w + j), w17_bf16_to_f32(__ldg(cur_bf16 + j)), gate_dot);
    }
    float sh_gate = w17_fast_sigmoid(w17_block_reduce_sum_256(gate_dot, smem));

    // 2. Load n_nat, n_w2 and mapped weights into SMEM
    int n_nat = __ldg(d_n_nat);
    int n_w2 = __ldg(d_n_w2);
    if (n_nat < 0) n_nat = 0;
    if (n_nat > top_k) n_nat = top_k;
    if (n_w2 < 0) n_w2 = 0;
    if (n_w2 > top_k) n_w2 = top_k;

    if (tid < n_nat && tid < 16) {
        sm_w_nat[tid] = __ldg(topk_weights + __ldg(nat_slot_map + tid));
    }
    if (tid < n_w2 && tid < 16) {
        sm_w_w2[tid] = __ldg(topk_weights + __ldg(w2_slot_map + tid));
    }
    __syncthreads();

    const float w_inj = 2.0f * w17_fast_sigmoid(__ldg(ffn_inject + s));
    const long long row_off = (long long)s * n_embd;
    unsigned short* r_row = res_hc + row_off;

    // 3. Pass 1: Direct Split MoE Reduce (nat_down + w2_down) + HC Combine in-place + sum_sq
    float r_cache[8];
    float sum_sq = 0.0f;
    int idx_cache = 0;

    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float blk_j = sh_gate * w17_bf16_to_f32(__ldg(sh_down + j));
        for (int i = 0; i < n_nat; ++i) {
            blk_j = fmaf(sm_w_nat[i], w17_bf16_to_f32(__ldg(nat_down + (long long)i * n_embd + j)), blk_j);
        }
        for (int i = 0; i < n_w2; ++i) {
            blk_j = fmaf(sm_w_w2[i], w17_bf16_to_f32(__ldg(w2_down + (long long)i * n_embd + j)), blk_j);
        }
        blk_j = w17_bf16_to_f32(w17_f32_to_bf16(blk_j));
        float r_old = w17_bf16_to_f32(r_row[j]);
        unsigned short r_bf16 = w17_f32_to_bf16(r_old + blk_j * w_inj);
        r_row[j] = r_bf16;

        if (next_w_norm != 0) {
            float rf = w17_bf16_to_f32(r_bf16);
            if (idx_cache < 8) r_cache[idx_cache] = rf;
            idx_cache++;
            sum_sq = fmaf(rf, rf, sum_sq);
        }
    }

    if (next_w_norm == 0) return;

    // 4. Pass 2: RMSNorm + BF16 out_xn + warp-level BlockQ8_1 quantize
    float total_sq = w17_block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)n_embd + eps);

    const unsigned short* w_row = next_w_norm + row_off;
    unsigned short* o_row = (out_xn != 0) ? (out_xn + row_off) : 0;
    BlockQ8_1* q_row = (out_xn_q8_1 != 0) ? (out_xn_q8_1 + (long long)s * n_groups) : 0;

    idx_cache = 0;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float rf = (idx_cache < 8) ? r_cache[idx_cache] : w17_bf16_to_f32(r_row[j]);
        idx_cache++;
        float xn_f = rf * inv_rms * w17_bf16_to_f32(__ldg(w_row + j));
        unsigned short xn_bf16 = w17_f32_to_bf16(xn_f);
        if (o_row != 0) o_row[j] = xn_bf16;
        if (q_row != 0) {
            w17_warp_quantize_q8_1(w17_bf16_to_f32(xn_bf16), lane, q_row + g);
        }
    }
}
"""

_W17_MOD: Optional[CudaModule] = None


def _get_w17_module() -> CudaModule:
    global _W17_MOD
    if _W17_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _W17_MOD = compile_and_load(
            _W17_DISPATCH_CUDA_SRC,
            name="qwen4_wave17_dispatch_sm86_v2",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _W17_MOD


def moe_reduce_split_nat_w2_hc_rmsnorm_q8_1(
    nat_down: torch.Tensor,
    nat_slot_map: torch.Tensor,
    d_n_nat: torch.Tensor,
    w2_down: torch.Tensor,
    w2_slot_map: torch.Tensor,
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
    """Zero-loss fused split-reduce (nat_down + w2_down) + sh_gate + HC combine + RMSNorm + BlockQ8_1."""
    top_k, n_embd = int(nat_down.shape[0]), int(nat_down.shape[1])
    hc = int(res_hc.shape[0])
    nw_arg = next_w_norm if next_w_norm is not None else ctypes.c_uint64(0)
    ox_arg = out_xn if (next_w_norm is not None and out_xn is not None) else ctypes.c_uint64(0)
    oq_arg = out_xn_q8_1 if (next_w_norm is not None and out_xn_q8_1 is not None) else ctypes.c_uint64(0)

    _get_w17_module().get_kernel("moe_reduce_split_nat_w2_hc_rmsnorm_q8_1_kernel").launch(
        (hc,),
        (256,),
        (
            nat_down,
            nat_slot_map,
            d_n_nat,
            w2_down,
            w2_slot_map,
            d_n_w2,
            topk_weights,
            sh_down,
            sh_gate_w,
            cur_bf16,
            res_hc,
            ffn_inject,
            nw_arg,
            ox_arg,
            oq_arg,
            int(top_k),
            int(n_embd),
            float(eps),
        ),
    )


class Qwen4Wave17W2ColdEngine:
    """Wave 17: `100` Native `UD-IQ2_S` + `94-96` `W2_G128` (`194-196/256` VRAM Experts!) on Pure 2-Graph Zero-Sync!"""

    def __init__(
        self,
        w2_bin_path: str = DEFAULT_OUT_BIN,
        vram_expert_budget_gb: float = 4.18,
        n_w2_per_layer: int = 94,
        max_ctx: int = 131072,
        cold_prune_tau: float = 0.14,
        keep_exact_top: int = 1,
        top6_mass: float = 0.0,
        min_k: int = 6,
        qsa_top_k: int = 2048,
        use_fused_split_reduce: bool = True,
        c2f_lm_head_path: str = C2F_128_PATH,
        freqs_path: Optional[str] = None,
        device: str = "cuda:0",
        verbose: bool = True,
    ) -> None:
        if not os.path.exists(w2_bin_path):
            raise FileNotFoundError(
                f"Missing W2 cold-expert cache: {w2_bin_path}. Run `quant_cold_experts_w2.py` first!"
            )

        self.w2_bin_path = w2_bin_path
        self.vram_expert_budget_gb = float(vram_expert_budget_gb)
        self.max_ctx = int(max_ctx)
        self.use_fused_split_reduce = bool(use_fused_split_reduce)
        self.verbose = bool(verbose)
        has_c2f = os.path.exists(c2f_lm_head_path)

        t_load0 = time.perf_counter()

        # 0. Read W2 cache header FIRST (0 VRAM!) so loader skips pinning Tier-2 W2 experts (-4.0 GiB Pinned RAM!)
        hdr_pre, _ = load_cold_experts_w2_header(w2_bin_path)
        n_layers_hdr = int(hdr_pre["n_layers"])
        hot_ids_hdr: List[List[int]] = hdr_pre["hot_ids_by_layer"]
        w2_ids_hdr: List[List[int]] = hdr_pre["cold_ids_by_layer"]
        tier_vram_ids: Dict[int, List[int]] = {il: list(hot_ids_hdr[il]) for il in range(n_layers_hdr)}
        tier_skip_ids: Dict[int, set] = {il: set(w2_ids_hdr[il][: int(n_w2_per_layer)]) for il in range(n_layers_hdr)}

        loader = Qwen4HybridLoader(
            vram_expert_budget_gb=self.vram_expert_budget_gb,
            load_mtp=False,
            token_embd_on_cpu=True,
            output_weight_on_pinned=False,   # Keep output.weight IN VRAM (Wave 14 winner!)
            tier_vram_ids_by_layer=tier_vram_ids,
            tier_skip_ids_by_layer=tier_skip_ids,
            device=device,
            verbose=verbose,
        )

        self.engine = Qwen4MoEEngine(
            loader=loader,
            vram_expert_budget_gb=self.vram_expert_budget_gb,
            max_ctx=self.max_ctx,
            load_mtp=False,
            token_embd_on_cpu=True,
            output_weight_on_pinned=False,   # Keep output.weight IN VRAM (Wave 14 winner!)
            kv_mode="int4",
            use_dp4a=True,
            compress_hc_w4=True,
            compress_backbone_w4=False,
            use_wave8_ultra=True,
            use_wave10_fusions=True,
            vram_router_mode="exact",
            cold_prune_tau=float(cold_prune_tau),
            keep_exact_top=int(keep_exact_top),
            adaptive_topk_tau=(float(top6_mass) if float(top6_mass) > 0.0 else 1.0),
            adaptive_topk_min_k=int(min_k),
            qsa_top_k=int(qsa_top_k),
            use_c2f_lm_head=has_c2f,
            c2f_lm_head_path=c2f_lm_head_path,
            device=device,
            verbose=verbose,
        )
        self.engine._owns_loader = True
        self.freqs_file = str(hdr_pre.get("freqs_file", os.path.basename(MULTIDOMAIN_FREQS_PT)))

        # 1. Tier-1 experts are ALREADY loaded in final Zipf order -> just refresh VRAM masks (0 swaps, 0 fragmentation!)
        self.engine._refresh_vram_masks()
        self.repack_stats = {
            "elapsed_s": 0.0,
            "total_swaps": 0.0,
            "projected_hit_rate": float(hdr_pre.get("combined_vram_hit_rate", 0.995)),
        }
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Load `W2_G128` warm-tier experts from `cold_experts_w2.bin` into GPU VRAM!
        self._load_w2_tier_to_vram(w2_bin_path, max_n_w2=int(n_w2_per_layer))
        gc.collect()
        torch.cuda.empty_cache()
        self.load_time_s = time.perf_counter() - t_load0

        # 3. Pre-allocated static dispatch & W2 scratch buffers (ZERO per-token mallocs!)
        dev = self.device
        k_max = self.engine.top_k
        self._nat_ptrs_g = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._nat_ptrs_u = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._nat_ptrs_d = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._nat_slot_map = torch.empty((k_max,), device=dev, dtype=torch.int32)
        self._d_n_nat = torch.zeros((1,), device=dev, dtype=torch.int32)

        self._w2_ptrs_g = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w2_ptrs_u = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w2_ptrs_d = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w2_slot_map = torch.empty((k_max,), device=dev, dtype=torch.int32)
        self._d_n_w2 = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._d_w2_hits_accum = torch.zeros((1,), device=dev, dtype=torch.int32)

        self._nat_down = torch.empty((k_max, self.engine.n_embd), device=dev, dtype=torch.bfloat16)
        self._w2_gate = torch.empty((k_max, self.engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._w2_up = torch.empty((k_max, self.engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._w2_act = torch.empty((k_max, self.engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._w2_act_q8 = torch.empty((k_max, (self.engine.n_ff_exp // 32) * 36), device=dev, dtype=torch.uint8)
        self._w2_down = torch.empty((k_max, self.engine.n_embd), device=dev, dtype=torch.bfloat16)

        self._pool = None
        self._g_l0: Optional[torch.cuda.CUDAGraph] = None
        self._g_l1_to_39_full: Optional[torch.cuda.CUDAGraph] = None
        self._g_l1_to_39_c2f: Optional[torch.cuda.CUDAGraph] = None
        self._captured: bool = False

    @property
    def device(self) -> torch.device:
        return self.engine.device

    def _load_w2_tier_to_vram(self, bin_path: str, max_n_w2: int) -> None:
        eng = self.engine
        dev = eng.device
        hdr, payload_base = load_cold_experts_w2_header(bin_path)
        self.w2_group_size = int(hdr["group_size"])
        n_file_cold = int(hdr["n_cold"])
        cold_ids_by_layer: List[List[int]] = hdr["cold_ids_by_layer"]
        entries: List[Dict[str, Any]] = hdr["entries"]

        entry_map = {(int(e["layer"]), str(e["proj"])): e for e in entries}

        self._w2_bufs: List[Dict[str, torch.Tensor]] = []
        self._w2_ptr_tables: List[Dict[str, torch.Tensor]] = []
        self._is_w2_u8: List[torch.Tensor] = []

        total_w2_loaded = 0
        total_w2_bytes = 0
        total_vram_experts = 0

        with open(bin_path, "rb") as f:
            for il in range(eng.n_layers):
                ht_nat = eng.loader.layers[il].routed_experts["ffn_gate_exps.weight"]
                nat_is_vram = ht_nat.is_vram_cpu  # bool[256]
                # Only load W2 experts that are NOT already in native VRAM!
                file_cids = cold_ids_by_layer[il]
                keep_pairs: List[Tuple[int, int]] = []  # (file_idx, eid)
                for f_idx, eid in enumerate(file_cids):
                    if not nat_is_vram[eid]:
                        keep_pairs.append((f_idx, int(eid)))
                        if len(keep_pairs) >= max_n_w2:
                            break

                n_keep = len(keep_pairs)
                layer_bufs: Dict[str, torch.Tensor] = {}
                layer_ptrs: Dict[str, torch.Tensor] = {}

                for proj in EXPERT_PROJS:
                    ent = entry_map[(il, proj)]
                    stride = int(ent["w2_stride_bytes"])
                    off_0 = payload_base + int(ent["offset_bytes"])

                    buf_cpu = torch.empty((n_keep, stride), dtype=torch.uint8)
                    for slot_i, (f_idx, _eid) in enumerate(keep_pairs):
                        f.seek(off_0 + f_idx * stride)
                        raw = f.read(stride)
                        buf_cpu[slot_i].copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8))

                    buf_gpu = buf_cpu.to(dev, non_blocking=False)
                    base_ptr = int(buf_gpu.data_ptr())
                    ptrs_cpu = np.zeros((eng.n_experts,), dtype=np.int64)
                    for slot_i, (_f_idx, eid) in enumerate(keep_pairs):
                        ptrs_cpu[eid] = base_ptr + slot_i * stride

                    layer_bufs[proj] = buf_gpu
                    layer_ptrs[proj] = torch.from_numpy(ptrs_cpu).to(dev)
                    total_w2_bytes += int(buf_gpu.nbytes)

                is_w2_np = np.zeros((eng.n_experts,), dtype=np.uint8)
                for _f_idx, eid in keep_pairs:
                    is_w2_np[eid] = 1
                is_w2_gpu = torch.from_numpy(is_w2_np).to(dev)
                self._is_w2_u8.append(is_w2_gpu)

                # Update engine._is_vram_u8[il] = 1 for BOTH native VRAM AND W2 VRAM experts!
                combined_vram_u8 = torch.clamp(eng._is_vram_u8[il] + is_w2_gpu, max=1).to(torch.uint8).contiguous()
                eng._is_vram_u8[il] = combined_vram_u8

                self._w2_bufs.append(layer_bufs)
                self._w2_ptr_tables.append(layer_ptrs)
                total_w2_loaded += n_keep
                total_vram_experts += int(combined_vram_u8.sum().item())

        self.w2_tier_stats = {
            "w2_group_size": self.w2_group_size,
            "native_vram_per_layer": eng.loader.n_vram_experts_per_layer,
            "w2_vram_per_layer": round(total_w2_loaded / max(1, eng.n_layers), 2),
            "total_vram_per_layer": round(total_vram_experts / max(1, eng.n_layers), 2),
            "w2_vram_gb": round(total_w2_bytes / (1024 ** 3), 3),
            "combined_vram_hit_rate": hdr.get("combined_vram_hit_rate"),
        }
        if self.verbose:
            print(
                f"[Wave17 W2-Tier] Loaded {self.w2_tier_stats['w2_vram_per_layer']:.1f} W2_G{self.w2_group_size} experts/layer "
                f"({self.w2_tier_stats['w2_vram_gb']:.3f} GiB) + {self.w2_tier_stats['native_vram_per_layer']} native/layer "
                f"-> {self.w2_tier_stats['total_vram_per_layer']:.1f}/256 IN VRAM!",
                flush=True,
            )

    def _run_moe_ffn_wave17(
        self,
        il: int,
        cur: torch.Tensor,
        ffn_inject: torch.Tensor,
        next_w_norm: Optional[torch.Tensor],
    ) -> None:
        """Wave 17 Mixed-Precision MoE: Zero-Sync Native + W2_G128 Dispatch inside 2-Graph CUDAGraph!"""
        eng = self.engine
        lw = eng.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts
        k_max = eng.top_k

        # 1. Router (treats all 194-196/256 Native + W2 experts as fast VRAM!)
        topk_ids = eng._topk_ids[:k_max]
        topk_weights = eng._topk_weights[:k_max]
        w_router_bf16 = eng.router_w_bf16.get(il)
        if w_router_bf16 is not None:
            torch.mv(w_router_bf16, cur, out=eng._router_logits_bf16)
            eng._router_logits.copy_(eng._router_logits_bf16)
        else:
            torch.mv(bb["ffn_gate_inp.weight"].data, cur.float(), out=eng._router_logits)

        if eng.cold_prune_tau <= 0.0 and eng.vram_router_mode == "exact" and eng.adaptive_topk_tau >= 1.0:
            moe_router_topk(
                eng._router_logits, top_k=k_max, renorm=True, weights_scale=1.0,
                topk_ids=topk_ids, topk_weights=topk_weights,
            )
            dk_arg: Optional[torch.Tensor] = None
        else:
            moe_router_topk_vram_aware(
                eng._router_logits,
                is_vram_mask=eng._is_vram_u8[il],
                top_k=k_max,
                min_k=eng.adaptive_topk_min_k,
                tau_cum=eng.adaptive_topk_tau,
                vram_only_tail=(eng.vram_router_mode in ("vram_tail", "vram_only")),
                keep_top1_exact=(eng.vram_router_mode != "vram_only"),
                vram_bonus=0.0,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                d_k_active=eng._d_k_active,
                d_k_accum=eng._d_k_accum,
                cold_prune_tau=eng.cold_prune_tau,
                keep_exact_top=eng.keep_exact_top,
            )
            dk_arg = eng._d_k_active

        # 2. 1-warp zero-sync split into Native (d_n_nat) vs W2_G128 (d_n_w2)
        ht_g = exps["ffn_gate_exps.weight"]
        ht_u = exps["ffn_up_exps.weight"]
        ht_d = exps["ffn_down_exps.weight"]
        w2_ptrs = self._w2_ptr_tables[il]

        mod = _get_w17_module()
        mod.get_kernel("moe_split_native_w2_kernel").launch(
            (1,),
            (32,),
            (
                topk_ids,
                dk_arg if dk_arg is not None else 0,
                self._is_w2_u8[il],
                ht_g.ptr_table,
                ht_u.ptr_table,
                ht_d.ptr_table,
                w2_ptrs["ffn_gate_exps.weight"],
                w2_ptrs["ffn_up_exps.weight"],
                w2_ptrs["ffn_down_exps.weight"],
                self._nat_ptrs_g,
                self._nat_ptrs_u,
                self._nat_ptrs_d,
                self._nat_slot_map,
                self._d_n_nat,
                self._w2_ptrs_g,
                self._w2_ptrs_u,
                self._w2_ptrs_d,
                self._w2_slot_map,
                self._d_n_w2,
                self._d_w2_hits_accum,
                int(k_max),
            ),
        )

        # 3A. Native experts (d_n_nat)
        moe_fused_gate_up_swiglu_q8_1(
            self._nat_ptrs_g, self._nat_ptrs_u, eng._x_q8_2048, eng._moe_act_q8[:k_max],
            ht_g.ggml_type_id, N_out=ht_g.N_out, K=ht_g.K, top_k=k_max, d_k_active=self._d_n_nat,
        )
        if ht_d.ggml_type_id == GGML_TYPE_Q4_K and ht_d.K == 512:
            moe_native_down_k512_turbo(
                None, eng._moe_act_q8[:k_max], None, self._nat_down,
                ht_d.ggml_type_id, ht_d.N_out, ht_d.K, k_max, 0,
                ptr_table=self._nat_ptrs_d, d_k_active=self._d_n_nat,
            )
        else:
            moe_batched_gemv_gguf_q8_1(
                None, eng._moe_act_q8[:k_max], None, self._nat_down,
                ht_d.ggml_type_id, ht_d.N_out, ht_d.K, k_max, 0,
                ptr_table=self._nat_ptrs_d, d_k_active=self._d_n_nat,
            )

        # 3B. W2_G128 experts: 1-Launch Fused Gate+Up+SwiGLU+Q8_1 (29 us, -120 launches/tok!) + 30.65 us Down!
        moe_batched_fused_gate_up_swiglu_w2_dp4a(
            self._w2_ptrs_g, self._w2_ptrs_u, eng._x_q8_2048, self._w2_act_q8,
            N_out=ht_g.N_out, K=ht_g.K, top_k=k_max, group_size=self.w2_group_size,
            d_k_active=self._d_n_w2,
        )
        moe_batched_gemv_w2_dp4a(
            self._w2_ptrs_d, self._w2_act_q8, self._w2_down,
            N_out=ht_d.N_out, K=ht_d.K, top_k=k_max, group_size=self.w2_group_size,
            x_is_per_slot=True, d_k_active=self._d_n_w2,
        )

        # 3C. Optional unfused scatter-merge fallback (skipped when use_fused_split_reduce=True -> -40 launches + -40 HBM trips!)
        if not getattr(self, "use_fused_split_reduce", True):
            n_u4 = (eng.n_embd * 2) // 16  # 256 uint4 per 2048 BF16 row
            mod.get_kernel("moe_merge_native_w2_down_kernel").launch(
                ((n_u4 + 31) // 32, k_max),
                (32,),
                (
                    self._nat_down,
                    self._nat_slot_map,
                    self._d_n_nat,
                    self._w2_down,
                    self._w2_slot_map,
                    self._d_n_w2,
                    eng._moe_down[:k_max],
                    int(n_u4),
                ),
            )

        # 4. Shared Expert (Wave 10A Native Q5_K Dual Gate+Up+SwiGLU+Q8_1!)
        t_gsh = bb["ffn_gate_shexp.weight"]
        t_ush = bb["ffn_up_shexp.weight"]
        if t_gsh.ggml_type_id == GGML_TYPE_Q5_K and t_ush.ggml_type_id == GGML_TYPE_Q5_K:
            shexp_q5k_dual_gate_up_swiglu_q8_1(
                t_gsh.data, t_ush.data, eng._x_q8_2048, eng._x_q8_512,
                out_act_bf16=None, N_out=eng.n_ff_shexp, K=eng.n_embd,
            )
        else:
            eng._gemv_backbone_w45(il, "ffn_gate_shexp.weight", cur, eng._x_q8_2048, eng._sh_gate, eng.n_ff_shexp, eng.n_embd)
            eng._gemv_backbone_w45(il, "ffn_up_shexp.weight", cur, eng._x_q8_2048, eng._sh_up, eng.n_ff_shexp, eng.n_embd)
            moe_swiglu_fuse(eng._sh_gate, eng._sh_up, out=eng._sh_act)
            quantize_x_q8_1(eng._sh_act, eng._x_q8_512)
        eng._gemv_backbone_w45(il, "ffn_down_shexp.weight", eng._sh_act, eng._x_q8_512, eng._sh_down, eng.n_embd, eng.n_ff_shexp)

        # 5. Fused Split-Reduce (Wave 23, ZERO-LOSS!) OR legacy Reduce + HC Combine + RMSNorm + Q8_1
        if getattr(self, "use_fused_split_reduce", True):
            moe_reduce_split_nat_w2_hc_rmsnorm_q8_1(
                nat_down=self._nat_down,
                nat_slot_map=self._nat_slot_map,
                d_n_nat=self._d_n_nat,
                w2_down=self._w2_down,
                w2_slot_map=self._w2_slot_map,
                d_n_w2=self._d_n_w2,
                topk_weights=topk_weights,
                sh_down=eng._sh_down,
                sh_gate_w=bb["ffn_gate_inp_shexp.weight"].data,
                cur_bf16=cur,
                res_hc=eng._res_hc,
                ffn_inject=ffn_inject,
                next_w_norm=next_w_norm,
                out_xn=(eng._hc_xn if next_w_norm is not None else None),
                out_xn_q8_1=(eng._x_q8_8192 if next_w_norm is not None else None),
                eps=eng.eps,
            )
        else:
            moe_reduce_and_hc_combine_rmsnorm_q8_1(
                moe_down=eng._moe_down[:k_max],
                topk_weights=topk_weights,
                sh_down=eng._sh_down,
                sh_gate_w=bb["ffn_gate_inp_shexp.weight"].data,
                cur_bf16=cur,
                res_hc=eng._res_hc,
                ffn_inject=ffn_inject,
                next_w_norm=next_w_norm,
                out_xn=(eng._hc_xn if next_w_norm is not None else None),
                out_xn_q8_1=(eng._x_q8_8192 if next_w_norm is not None else None),
                d_k_active=dk_arg,
                eps=eng.eps,
            )

    def _run_layer0(self) -> None:
        eng = self.engine
        hc_rms_norm(eng._res_hc, eng.hc_attn_norm_bf16[0], eps=eng.eps, out=eng._hc_xn)
        quantize_x_q8_1(eng._hc_xn.view(-1), eng._x_q8_8192)
        cur, attn_inj = eng._hc_pre_from_xn_q8_wave8(0, "hc_attn_down_inject.weight", "hc_attn_up.weight")
        attn_out = eng._run_deltanet_layer_wave8(0, cur)
        hc_combine_and_rmsnorm_q8_1(
            eng._res_hc, attn_out, attn_inj, eng.hc_ffn_norm_bf16[0],
            out_xn=eng._hc_xn, out_xn_q8_1=eng._x_q8_8192, eps=eng.eps,
        )
        cur, ffn_inj = eng._hc_pre_from_xn_q8_wave8(0, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
        self._run_moe_ffn_wave17(0, cur, ffn_inject=ffn_inj, next_w_norm=None)

    def _run_1_to_39(self, use_c2f: bool) -> None:
        eng = self.engine
        if 1 in eng.ple_layers:
            eng._run_ple_engram_from_static_gpu(1)

        hc_rms_norm(eng._res_hc, eng.hc_attn_norm_bf16[1], eps=eng.eps, out=eng._hc_xn)
        quantize_x_q8_1(eng._hc_xn.view(-1), eng._x_q8_8192)

        for il in range(1, eng.n_layers):
            cur, attn_inj = eng._hc_pre_from_xn_q8_wave8(il, "hc_attn_down_inject.weight", "hc_attn_up.weight")
            if eng.loader.layers[il].kind == "DeltaNet":
                attn_out = eng._run_deltanet_layer_wave8(il, cur)
            else:
                attn_out = eng._run_qsa_layer_wave8(il, cur)

            hc_combine_and_rmsnorm_q8_1(
                eng._res_hc, attn_out, attn_inj, eng.hc_ffn_norm_bf16[il],
                out_xn=eng._hc_xn, out_xn_q8_1=eng._x_q8_8192, eps=eng.eps,
            )
            cur, ffn_inj = eng._hc_pre_from_xn_q8_wave8(il, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
            next_norm = eng.hc_attn_norm_bf16[il + 1] if (il + 1 < eng.n_layers) else eng.output_hc_norm_bf16
            self._run_moe_ffn_wave17(il, cur, ffn_inject=ffn_inj, next_w_norm=next_norm)

        advance_d_pos(eng._d_pos)

        assert eng.output_hc_down_w4 is not None and eng.output_hc_up_w4 is not None
        hc_w4_down_silu_q8_1(
            eng.output_hc_down_w4[0], eng.output_hc_down_w4[1],
            eng._x_q8_8192, eng._x_q8_256,
            out_inject_f32=None, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
        )
        hc_w4_up_and_mix_pre(
            eng.output_hc_up_w4[0], eng.output_hc_up_w4[1], eng._x_q8_256, eng._hc_xn,
            out_cur=eng._cur, out_cur_q8_1=eng._x_q8_2048,
        )

        if use_c2f and eng._c2f_head is not None:
            top1_id, _, _ = eng._c2f_head.forward(
                eng._cur, eng._lm_head.data, eng._lm_head.ggml_type_id, lm_head_dev_ptr=0
            )
            eng._argmax_out.copy_(top1_id)
        else:
            eng._gemv_maybe_dp4a(eng._lm_head, eng._cur, eng._x_q8_2048, eng._logits, eng.vocab_size, eng.n_embd)
            torch.argmax(eng._logits, dim=0, keepdim=True, out=eng._argmax_out)

    @torch.inference_mode()
    def capture_graphs(self, capture_c2f: bool = True) -> Dict[str, Any]:
        """Capture strictly 2-Graph Zero-Split Wave 17 CUDAGraphs sharing ONE pool."""
        t0 = time.perf_counter()
        eng = self.engine
        has_c2f = bool(capture_c2f and eng._c2f_head is not None)

        vram_before = torch.cuda.memory_allocated(self.device)
        eng.reset_state()
        eng._ple_emb_gpu.zero_()
        emb = eng._embed_token_bf16(100)
        eng._res_hc.copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))

        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                self._run_layer0()
                self._run_1_to_39(use_c2f=False)
                if has_c2f:
                    eng._d_pos.zero_()
                    self._run_1_to_39(use_c2f=True)
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)

        self._g_l0 = None
        self._g_l1_to_39_full = None
        self._g_l1_to_39_c2f = None
        self._pool = None
        torch.cuda.empty_cache()

        self._pool = torch.cuda.graph_pool_handle()

        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g0, pool=self._pool):
                self._run_layer0()
        self._g_l0 = g0

        g1_full = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g1_full, pool=self._pool):
                self._run_1_to_39(use_c2f=False)
        self._g_l1_to_39_full = g1_full

        n_graphs = 2
        if has_c2f:
            g1_c2f = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream):
                with torch.cuda.graph(g1_c2f, pool=self._pool):
                    self._run_1_to_39(use_c2f=True)
            self._g_l1_to_39_c2f = g1_c2f
            n_graphs += 1

        torch.cuda.synchronize(self.device)
        self._captured = True
        eng.reset_state()
        self._d_w2_hits_accum.zero_()
        torch.cuda.empty_cache()

        vram_delta_mb = (torch.cuda.memory_allocated(self.device) - vram_before) / (1024 ** 2)
        elapsed_s = time.perf_counter() - t0
        if self.verbose:
            print(
                f"[Wave17 2-Graph W2-Cold] Captured {n_graphs} graphs (tau_cold={eng.cold_prune_tau}, "
                f"c2f={has_c2f}) in {elapsed_s:.2f}s | Pool VRAM delta={vram_delta_mb:.1f} MB",
                flush=True,
            )
        return {"capture_time_s": round(elapsed_s, 2), "n_graphs": n_graphs, "vram_delta_mb": round(vram_delta_mb, 1)}

    def vram_report(self) -> Dict[str, Any]:
        alloc_gb = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        res_gb = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
        pinned_gb = self.engine.loader.stats["total_pinned_ram_mb"] / 1024.0
        return {
            "vram_allocated_gb": round(alloc_gb, 3),
            "vram_reserved_gb": round(res_gb, 3),
            "vram_within_9_55_gb": bool(alloc_gb <= 9.55),
            "vram_within_9_65_gb": bool(alloc_gb <= 9.65),
            "pinned_ram_gb": round(pinned_gb, 3),
        }

    def set_top6_mass(self, top6_mass: float, min_k: int = 6, qsa_top_k: Optional[int] = None) -> None:
        """Configure confidence-gated K_active = 8 -> min_k (0.0 disables) and optional QSA top_k.
        Call `capture_graphs()` after changing these values.
        """
        m = float(top6_mass)
        self.engine.adaptive_topk_min_k = int(min_k)
        self.engine.adaptive_topk_tau = m if m > 0.0 else 1.0
        if qsa_top_k is not None:
            self.engine.qsa_top_k = int(qsa_top_k)

    def seed_kv_context(self, target_ctx: int) -> None:
        self.engine.seed_kv_context(target_ctx)

    @torch.inference_mode()
    def probe_hidden(self, prompt_text: str, use_c2f: bool = False) -> torch.Tensor:
        self.engine.reset_state()
        formatted = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
        ids = self.engine.loader.tokenizer.encode(formatted)
        for tid in ids:
            self.decode_step(tid, use_c2f=use_c2f)
        return self.engine._cur.detach().float().clone()

    @torch.inference_mode()
    def decode_step(self, token_id: int, use_c2f: bool = False) -> int:
        assert self._captured
        eng = self.engine

        ple_future = None
        if eng.ple_layers and eng.loader.engram.available and eng.ple_head_vocab_sizes:
            row_ids = ple_ngram_hash_host(
                int(token_id), eng.prev_tokens, eng.ple_ngram, eng.ple_heads_per_ngram,
                eng.ple_eos_token_id, eng.ple_multipliers, eng.ple_head_vocab_sizes, eng.ple_head_offsets,
            )
            ple_future = eng._ple_executor.submit(eng.loader.engram.gather_ple_rows, row_ids)

        emb = eng._embed_token_bf16(int(token_id))
        eng._res_hc.copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))

        assert self._g_l0 is not None
        self._g_l0.replay()

        if ple_future is not None:
            ple_f32 = ple_future.result()
            eng._ple_emb_gpu.copy_(ple_f32.reshape(eng.n_embd).to(dtype=torch.bfloat16), non_blocking=True)
        else:
            eng._ple_emb_gpu.zero_()

        g1 = self._g_l1_to_39_c2f if (use_c2f and self._g_l1_to_39_c2f is not None) else self._g_l1_to_39_full
        assert g1 is not None
        g1.replay()

        eng.prev_tokens.append(int(token_id))
        if len(eng.prev_tokens) > eng.ple_ngram:
            eng.prev_tokens = eng.prev_tokens[-eng.ple_ngram :]
        eng.cur_pos += 1
        return int(eng._argmax_out.item())

    @torch.inference_mode()
    def generate(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        use_c2f: bool = False,
        use_chat_template: bool = True,
    ) -> Dict[str, Any]:
        assert self._captured
        eng = self.engine
        eng.reset_state()
        eng._d_k_accum.zero_()
        self._d_w2_hits_accum.zero_()
        tok = eng.loader.tokenizer

        if use_chat_template and "<|im_start|>" not in prompt_text:
            formatted = (
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )
        else:
            formatted = prompt_text

        prompt_ids = tok.encode(formatted)
        if not prompt_ids:
            prompt_ids = [tok.eos_token_id]

        t_pf0 = time.perf_counter()
        next_id = prompt_ids[-1]
        for tid in prompt_ids:
            next_id = self.decode_step(tid, use_c2f=use_c2f)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        eng._d_k_accum.zero_()
        self._d_w2_hits_accum.zero_()
        gen_ids: List[int] = [next_id]
        t_dec0 = time.perf_counter()
        if next_id != tok.eos_token_id:
            for _ in range(1, max_new_tokens):
                next_id = self.decode_step(gen_ids[-1], use_c2f=use_c2f)
                gen_ids.append(next_id)
                if next_id == tok.eos_token_id:
                    break
        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0

        n_dec = max(1, len(gen_ids) - 1)
        tok_s = n_dec / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / n_dec
        k_avg = (
            round(float(eng._d_k_accum.item()) / float(n_dec * eng.n_layers), 2)
            if (eng.cold_prune_tau > 0.0 or eng.adaptive_topk_tau < 1.0)
            else float(eng.top_k)
        )
        w2_hits_per_layer = round(float(self._d_w2_hits_accum.item()) / float(n_dec * eng.n_layers), 2)

        return {
            "prompt": prompt_text,
            "use_c2f": bool(use_c2f),
            "generated_text": tok.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "k_avg": k_avg,
            "w2_hits_per_layer": w2_hits_per_layer,
            "vram_gb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
            "vram_reserved_gb": round(torch.cuda.memory_reserved(self.device) / (1024 ** 3), 3),
            "pinned_ram_gb": round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        }

    def close(self) -> None:
        self.engine.close()


__all__ = [
    "moe_reduce_split_nat_w2_hc_rmsnorm_q8_1",
    "Qwen4Wave17W2ColdEngine",
]
