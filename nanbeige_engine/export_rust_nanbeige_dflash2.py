"""Export Nanbeige4.3-3B Wave 6C `DFlash2` (Pure Q4_1 Target + DFlash2 Q3_1 Drafter, 128K RoPE)
weights, all 6 compiled PTX modules (`nanbeige_kernels.ptx`, `nanbeige_wave4_kernels.ptx`,
`nanbeige_m8_kernels.ptx`, `nanbeige_fused_cycle.ptx`, `nanbeige_lm_argmax_t8.ptx`,
`nanbeige_dflash2_aux.ptx`), and Direct-Code post-prefill reference state for Pure Native Rust
(`rust_polyinfer.exe --model nanbeige-dflash2`).

Writes all heavy binary artifacts to `E:\\models\\nanbeige_dflash2_rust_bin\\` (NEVER into git or C:).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

os.environ["TMP"] = r"E:\tmp"
os.environ["TEMP"] = r"E:\tmp"
os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = Path(__file__).resolve().parent
_INF_DIR = _THIS_DIR.parent / "inference"
for p in (str(_THIS_DIR), str(_INF_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

import cuda_runtime
import nanbeige_attn_tc_m8 as nb_attn_tc
import nanbeige_dflash2_superfuse as nb_sf
import nanbeige_dflash2_turbo_t8 as nb_dt
import nanbeige_fused_cycle_kernel as nb_fc
import nanbeige_kernels as nb_base
import nanbeige_lm_argmax_t8 as nb_lm
import nanbeige_m8_kernels as nb_m8
import nanbeige_shortlist_topk16_t7 as nb_sl
import nanbeige_wave4_kernels as nb_w4
from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine
from nanbeige_dflash2_engine import NanbeigeDFlash2Engine
from nanbeige_hybrid_sensitivity import (
    _middle_layer_indices,
    _repack_attn_layers_to_q3,
    _repack_mlp_layers_to_q3,
)
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT

DEFAULT_OUT_DIR = Path(r"E:\models\nanbeige_dflash2_rust_bin")
ALIGN = 256

DIRECT_CODE_PROMPT = (
    "def fibonacci(n: int) -> int:\n"
    "    \"\"\"Return the n-th Fibonacci number using dynamic programming.\"\"\"\n"
)

_AUX_CUDA_SRC = r"""
// Small BF16 GEMM for DFlash2 conv_proj: X [8, K] * W [2*half_N, K]^T -> out0 [8, half_N], out1 [8, half_N]
// Grid: ((2*half_N + 7)/8,), Block: (256,) -> 8 warps = 1 warp per output row!
extern "C" __global__ void bf16_gemm_t8_split2_kernel(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    unsigned short* __restrict__ out0,
    unsigned short* __restrict__ out1,
    int half_N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    int total_N = half_N * 2;
    if (row >= total_N) return;

    const unsigned short* w_row = W + (long long)row * K;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    for (int k = lane; k < K; k += 32) {
        float wv = bf16_to_f32(__ldg(w_row + k));
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc[t] = fmaf(bf16_to_f32(__ldg(X + (long long)t * K + k)), wv, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
    }
    if (lane == 0) {
        unsigned short* dst = (row < half_N) ? out0 : out1;
        int col = (row < half_N) ? row : (row - half_N);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            dst[(long long)t * half_N + col] = f32_to_bf16(acc[t]);
        }
    }
}

// Small BF16->FP32 GEMM for DFlash2 sel_hidden_proj: X [7, K] * W [R, K]^T -> out [7, R] FP32
extern "C" __global__ void bf16_gemm_t7_f32_kernel(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    float* __restrict__ out,
    int R,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= R) return;

    const unsigned short* w_row = W + (long long)row * K;
    float acc[7];
    #pragma unroll
    for (int t = 0; t < 7; ++t) acc[t] = 0.0f;

    for (int k = lane; k < K; k += 32) {
        float wv = bf16_to_f32(__ldg(w_row + k));
        #pragma unroll
        for (int t = 0; t < 7; ++t) {
            acc[t] = fmaf(bf16_to_f32(__ldg(X + (long long)t * K + k)), wv, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 7; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < 7; ++t) {
            out[(long long)t * R + row] = acc[t];
        }
    }
}

// Vectorized scatter: dst[m, slot*H .. (slot+1)*H] = src[m, 0..H] (uint4 = 8 BF16)
extern "C" __global__ void scatter_target_feat_t8_kernel(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    int slot,
    int n_feats,
    int H
) {
    int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    int vec_H = H >> 3;
    if (vec_idx >= vec_H) return;
    const uint4* s4 = (const uint4*)(src + (long long)m * H);
    uint4* d4 = (uint4*)(dst + ((long long)m * n_feats + slot) * H);
    d4[vec_idx] = __ldg(s4 + vec_idx);
}

extern "C" __global__ void argmax_bf16_i32_stage1_kernel(
    const unsigned short* __restrict__ logits,
    float* __restrict__ block_vals,
    int* __restrict__ block_idxs,
    int N
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = bid * blockDim.x + tid; i < N; i += stride) {
        float v = bf16_to_f32(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_val[tid + off];
            int oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[bid] = s_val[0];
        block_idxs[bid] = s_idx[0];
    }
}

extern "C" __global__ void argmax_bf16_i32_stage2_kernel(
    const float* __restrict__ block_vals,
    const int* __restrict__ block_idxs,
    int* __restrict__ out_idx,
    int n_blocks
) {
    int tid = threadIdx.x;
    __shared__ float s_val[128];
    __shared__ int s_idx[128];
    if (tid < n_blocks) {
        s_val[tid] = block_vals[tid];
        s_idx[tid] = block_idxs[tid];
    } else {
        s_val[tid] = -3.402823466e+38f;
        s_idx[tid] = 0;
    }
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_val[tid + off];
            int oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = s_idx[0];
}

// 1-warp-per-row merge of two Top-16 slices: [lo: 0..16] U [hi: 0..16 + hi_offset] -> top-16 in-place into (ids_lo, vals_lo)
// Grid: (7, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void merge_2slice_topk16_kernel(
    int* __restrict__ ids_lo,         // [R, 16] INT32 (in/out)
    float* __restrict__ vals_lo,      // [R, 16] FP32 (in/out)
    const int* __restrict__ ids_hi,   // [R, 16] INT32
    const float* __restrict__ vals_hi,// [R, 16] FP32
    int hi_offset
) {
    int r = blockIdx.x;
    int lane = threadIdx.x; // 0..31
    int base = r * 16;
    float v = (lane < 16) ? vals_lo[base + lane] : vals_hi[base + (lane - 16)];
    int id = (lane < 16) ? ids_lo[base + lane] : (ids_hi[base + (lane - 16)] + hi_offset);
    int best_id_out = 0;
    float best_v_out = -1e38f;
    for (int k = 0; k < 16; ++k) {
        float bv = v;
        int bi = id;
        int bl = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int ol = __shfl_xor_sync(0xffffffffu, bl, off);
            if (ov > bv || (ov == bv && ol < bl)) {
                bv = ov; bi = oi; bl = ol;
            }
        }
        if (lane == k) {
            best_v_out = bv;
            best_id_out = bi;
        }
        if (lane == bl) {
            v = -1e38f;
            id = -1;
        }
    }
    if (lane < 16) {
        ids_lo[base + lane] = best_id_out;
        vals_lo[base + lane] = best_v_out;
    }
}

extern "C" __global__ void fill_u16_pattern_kernel(
    unsigned short* __restrict__ dst,
    unsigned int val_u16,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (unsigned short)(val_u16 & 0xFFFFu);
}

extern "C" __global__ void seed_kv_i4_layer0_kernel(
    unsigned int* __restrict__ dst,
    unsigned int seed,
    int n_u32
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_u32) {
        unsigned int x = seed ^ ((unsigned int)i * 2654435761u);
        x ^= x >> 16;
        x *= 2246822519u;
        x ^= x >> 13;
        dst[i] = x;
    }
}
"""


class _BinaryPacker:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.fp = open(path, "wb")
        self.offset = 0
        self.entries: List[Tuple[str, int, int]] = []

    def add(self, name: str, t: torch.Tensor) -> None:
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad
        t_cpu = t.detach().contiguous().cpu()
        raw = t_cpu.view(torch.uint8).numpy().tobytes()
        nbytes = len(raw)
        self.fp.write(raw)
        self.entries.append((name, self.offset, nbytes))
        self.offset += nbytes

    def close(self) -> int:
        self.fp.close()
        return self.offset


def _compile_or_copy_ptx(source: str, name: str, cache_dir: str, out_path: Path) -> int:
    """100% CPU-only PTX export: copies from .ptx_cache if present, else compiles via NVRTC on CPU (zero GPU!)."""
    full_source = cuda_runtime.BF16_PREAMBLE + "\n" + source
    key_material = (
        f"{name}|{'|'.join(cuda_runtime.DEFAULT_NVRTC_OPTIONS)}|{full_source}"
    ).encode("utf-8")
    digest = hashlib.sha256(key_material).hexdigest()
    cache_path = Path(cache_dir) / f"{name}_{digest[:16]}.ptx"
    if cache_path.is_file():
        shutil.copy2(cache_path, out_path)
        return int(out_path.stat().st_size)
    ptx_bytes = cuda_runtime.get_nvrtc().compile_to_ptx(full_source, name=f"{name}.cu")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(ptx_bytes)
    out_path.write_bytes(ptx_bytes)
    return len(ptx_bytes)


def _export_cpu_only(args: argparse.Namespace, out_dir: Path) -> None:
    """100% CPU-only Wave 8/9/10 exporter (ZERO GPU context, ZERO VRAM!)."""
    print(
        f"[export_rust_nanbeige_dflash2] CPU-ONLY Wave 8/9/10 Export | "
        f"n_q3_mlp={args.n_q3_mlp} | n_q3_attn={args.n_q3_attn} | "
        f"drafter_vocab_limit={args.drafter_vocab_limit} + [{args.shortlist_hi_off}..{args.shortlist_hi_off + args.shortlist_hi_len})",
        flush=True,
    )

    # 1. Export all 8 PTX modules on CPU via cache / NVRTC DLL
    ptx_map = [
        (nb_base._NANBEIGE_CUDA_SRC, "nanbeige_wave1_kernels_v3", "nanbeige_kernels.ptx"),
        (nb_w4._WAVE4_CUDA_SRC, "nanbeige_wave4_kernels_v7", "nanbeige_wave4_kernels.ptx"),
        (nb_m8._M8_CUDA_SRC, "nanbeige_m8_kernels_v6_tc", "nanbeige_m8_kernels.ptx"),
        (nb_fc._FUSED_CYCLE_CUDA_SRC, "nanbeige_fused_cycle_v1", "nanbeige_fused_cycle.ptx"),
        (nb_lm._LM_ARGMAX_CUDA_SRC, "nanbeige_lm_argmax_t8_v1", "nanbeige_lm_argmax_t8.ptx"),
        (nb_attn_tc._CUDA_SOURCE, "nanbeige_attn_tc_m8_v1", "nanbeige_attn_tc_m8.ptx"),
        (nb_sf._CUDA_SOURCE, "nanbeige_dflash2_superfuse_v1", "nanbeige_dflash2_superfuse.ptx"),
        (nb_dt._CUDA_SOURCE, "nanbeige_dflash2_turbo_t8_v1", "nanbeige_dflash2_turbo_t8.ptx"),
        (nb_sl._CUDA_SRC, "nanbeige_shortlist_topk16_t7_v2", "nanbeige_shortlist_topk16_t7.ptx"),
    ]
    for src, cname, out_name in ptx_map:
        _compile_or_copy_ptx(src, cname, nb_base.PTX_CACHE_DIR_NANBEIGE, out_dir / out_name)

    aux_ptx = cuda_runtime.get_nvrtc().compile_to_ptx(
        cuda_runtime.BF16_PREAMBLE + "\n" + _AUX_CUDA_SRC, name="nanbeige_dflash2_aux.cu"
    )
    (out_dir / "nanbeige_dflash2_aux.ptx").write_bytes(aux_ptx)
    print(f"[export_rust_nanbeige_dflash2] Exported all 8 PTX modules (incl. superfuse!) to {out_dir}", flush=True)

    # 2. Load Q4_1 target + DFlash2 Q3_1 checkpoints strictly on CPU
    ckpt = torch.load(args.q4_ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    num_layers = int(ckpt.get("num_layers", cfg.get("num_hidden_layers", 22)))
    num_loops = int(cfg.get("num_loops", 2))
    hidden_size = int(cfg.get("hidden_size", 3072))
    intermediate_size = int(cfg.get("intermediate_size", 10752))
    n_head_q = int(cfg.get("num_attention_heads", 48))
    n_head_kv = int(cfg.get("num_key_value_heads", 8))
    head_dim = int(cfg.get("head_dim", 128))
    q_dim = n_head_q * head_dim
    kv_dim = n_head_kv * head_dim
    vocab_size = int(cfg.get("vocab_size", 166144))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 120000000.0))
    eos_token_id = int(cfg.get("eos_token_id", 166101))

    q3_mlp_set = set(_middle_layer_indices(args.n_q3_mlp, num_layers))
    q3_attn_set = set(_middle_layer_indices(args.n_q3_attn, num_layers))

    # Precompute 128K RoPE tables on CPU
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
    freqs = torch.outer(torch.arange(args.max_ctx, dtype=torch.float32), inv_freq)
    rope_cos_full = torch.cos(freqs).contiguous()
    rope_sin_full = torch.sin(freqs).contiguous()

    packer = _BinaryPacker(out_dir / "weights.bin")
    emb = ckpt["embed_tokens_q4"]
    packer.add("emb.q4", emb["q4"])
    packer.add("emb.sc", emb["sc"])
    packer.add("emb.mn", emb["mn"])
    packer.add("final_norm", ckpt["norm"].to(torch.bfloat16))
    lm = ckpt["lm_head"]
    packer.add("lm.q4", lm["q4"])
    packer.add("lm.sc", lm["sc"])
    packer.add("lm.mn", lm["mn"])
    packer.add("rope_cos", rope_cos_full)
    packer.add("rope_sin", rope_sin_full)

    for il, ld in enumerate(ckpt["layers"]):
        p = f"l{il}"
        packer.add(f"{p}.input_layernorm", ld["input_layernorm"].to(torch.bfloat16))
        packer.add(f"{p}.post_attn_layernorm", ld["post_attention_layernorm"].to(torch.bfloat16))

        qkv_q4, qkv_sc, qkv_mn = ld["qkv_proj.q4"], ld["qkv_proj.sc"], ld["qkv_proj.mn"]
        attn_mats = {
            "wq": (qkv_q4[:q_dim], qkv_sc[:q_dim], qkv_mn[:q_dim]),
            "wk": (qkv_q4[q_dim : q_dim + kv_dim], qkv_sc[q_dim : q_dim + kv_dim], qkv_mn[q_dim : q_dim + kv_dim]),
            "wv": (qkv_q4[q_dim + kv_dim :], qkv_sc[q_dim + kv_dim :], qkv_mn[q_dim + kv_dim :]),
            "wo": (ld["o_proj.q4"], ld["o_proj.sc"], ld["o_proj.mn"]),
        }
        if il in q3_attn_set:
            for nm, (tq, ts, tm) in attn_mats.items():
                lo2, hi1, sc3, mn3 = nb_w4.repack_q4_1_to_q3_1_g64(tq, ts, tm)
                packer.add(f"{p}.{nm}.lo2", lo2)
                packer.add(f"{p}.{nm}.hi1", hi1)
                packer.add(f"{p}.{nm}.sc", sc3)
                packer.add(f"{p}.{nm}.mn", mn3)
        else:
            for nm, (tq, ts, tm) in attn_mats.items():
                packer.add(f"{p}.{nm}.q4", tq)
                packer.add(f"{p}.{nm}.sc", ts)
                packer.add(f"{p}.{nm}.mn", tm)

        mlp_mats = {
            "wg": (ld["gate_proj.q4"], ld["gate_proj.sc"], ld["gate_proj.mn"]),
            "wu": (ld["up_proj.q4"], ld["up_proj.sc"], ld["up_proj.mn"]),
            "wd": (ld["down_proj.q4"], ld["down_proj.sc"], ld["down_proj.mn"]),
        }
        if il in q3_mlp_set:
            for nm, (tq, ts, tm) in mlp_mats.items():
                lo2, hi1, sc3, mn3 = nb_w4.repack_q4_1_to_q3_1_g64(tq, ts, tm)
                packer.add(f"{p}.{nm}.lo2", lo2)
                packer.add(f"{p}.{nm}.hi1", hi1)
                packer.add(f"{p}.{nm}.sc", sc3)
                packer.add(f"{p}.{nm}.mn", mn3)
        else:
            for nm, (tq, ts, tm) in mlp_mats.items():
                packer.add(f"{p}.{nm}.q4", tq)
                packer.add(f"{p}.{nm}.sc", ts)
                packer.add(f"{p}.{nm}.mn", tm)
    del ckpt

    # Pack DFlash2 drafter weights on CPU
    df_ckpt = torch.load(args.dflash2_ckpt, map_location="cpu", weights_only=True)
    df_cfg = df_ckpt.get("config", {})
    df_dcfg = df_cfg.get("dflash_config", {})
    df_num_layers = len(df_ckpt["layers"])
    mask_token_id = int(df_dcfg.get("mask_token_id", 166143))
    selector_rank = int(df_dcfg.get("selector_rank", 256))
    selector_top_k = int(df_dcfg.get("selector_top_k", 16))
    is_q3_df = bool(df_ckpt.get("is_q3_layers", False) or (df_num_layers > 0 and "wq.lo2" in df_ckpt["layers"][0]))

    fc = df_ckpt["fc"]
    packer.add("df.fc.q4", fc["q4"])
    packer.add("df.fc.sc", fc["sc"])
    packer.add("df.fc.mn", fc["mn"])
    packer.add("df.hidden_norm", df_ckpt["hidden_norm"].to(torch.bfloat16))
    packer.add("df.final_norm", df_ckpt["norm"].to(torch.bfloat16))
    sel = df_ckpt["candidate_selector"]
    packer.add("df.sel.hidden_proj", sel["hidden_projection"].to(torch.bfloat16))
    packer.add("df.sel.pred_cb_i8", sel["predecessor_codebook_i8"])
    packer.add("df.sel.pred_cb_sc", sel["predecessor_codebook_sc"])
    packer.add("df.sel.succ_cb_i8", sel["successor_codebook_i8"])
    packer.add("df.sel.succ_cb_sc", sel["successor_codebook_sc"])
    sc_is_f16 = 1 if sel["predecessor_codebook_sc"].dtype == torch.float16 else 0

    for l, ld in enumerate(df_ckpt["layers"]):
        p = f"df.l{l}"
        packer.add(f"{p}.input_layernorm", ld["input_layernorm"].to(torch.bfloat16))
        packer.add(f"{p}.post_attn_layernorm", ld["post_attention_layernorm"].to(torch.bfloat16))
        packer.add(f"{p}.q_norm", ld["q_norm"].to(torch.bfloat16))
        packer.add(f"{p}.k_norm", ld["k_norm"].to(torch.bfloat16))
        packer.add(f"{p}.attn_conv_base", ld["attention_conv.base_kernel"].to(torch.bfloat16))
        packer.add(f"{p}.attn_conv_proj", ld["attention_conv.kernel_projection"].to(torch.bfloat16))
        packer.add(f"{p}.mlp_conv_base", ld["mlp_conv.base_kernel"].to(torch.bfloat16))
        packer.add(f"{p}.mlp_conv_proj", ld["mlp_conv.kernel_projection"].to(torch.bfloat16))
        if is_q3_df:
            for nm in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                packer.add(f"{p}.{nm}.lo2", ld[f"{nm}.lo2"])
                packer.add(f"{p}.{nm}.hi1", ld[f"{nm}.hi1"])
                packer.add(f"{p}.{nm}.sc", ld[f"{nm}.sc"])
                packer.add(f"{p}.{nm}.mn", ld[f"{nm}.mn"])
        else:
            for nm in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                packer.add(f"{p}.{nm}.q4", ld[f"{nm}.q4"])
                packer.add(f"{p}.{nm}.sc", ld[f"{nm}.sc"])
                packer.add(f"{p}.{nm}.mn", ld[f"{nm}.mn"])
    del df_ckpt

    total_w = packer.close()
    manifest = [
        f"num_layers={num_layers}",
        f"num_loops={num_loops}",
        f"hidden_size={hidden_size}",
        f"intermediate_size={intermediate_size}",
        f"n_head_q={n_head_q}",
        f"n_head_kv={n_head_kv}",
        f"head_dim={head_dim}",
        f"vocab_size={vocab_size}",
        f"max_ctx={args.max_ctx}",
        f"max_draft_ctx={args.max_draft_ctx}",
        f"eps={eps}",
        f"quest_top_p={args.quest_top_p}",
        f"quest_sink_pages=2",
        f"quest_local_pages={args.quest_local_pages}",
        f"df_num_layers={df_num_layers}",
        f"mask_token_id={mask_token_id}",
        f"eos_token_id={eos_token_id}",
        f"selector_rank={selector_rank}",
        f"selector_top_k={selector_top_k}",
        f"sc_is_f16={sc_is_f16}",
        f"n_q3_mlp={args.n_q3_mlp}",
        f"n_q3_attn={args.n_q3_attn}",
        f"use_dflash2_superfuse=1",
        f"drafter_vocab_limit={args.drafter_vocab_limit}",
        f"drafter_shortlist_hi_off={args.shortlist_hi_off}",
        f"drafter_shortlist_hi_len={args.shortlist_hi_len}",
    ]
    for name, off, nbytes in packer.entries:
        manifest.append(f"tensor {name} {off} {nbytes}")
    (out_dir / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(
        f"[export_rust_nanbeige_dflash2] CPU-ONLY DONE: weights.bin ({total_w / (1024**3):.3f} GiB, "
        f"{len(packer.entries)} tensors) + manifest.txt + 8 PTX modules -> {out_dir}",
        flush=True,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Export Nanbeige4.3-3B Wave 6C DFlash2 for rust_polyinfer.exe")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--ref-tokens", type=int, default=128)
    parser.add_argument("--quest-top-p", type=int, default=32, help="40pg Quest: 32 top + 2 sink + 6 local")
    parser.add_argument("--quest-local-pages", type=int, default=6)
    parser.add_argument("--n-q3-mlp", type=int, default=16, help="Wave 8/10: symmetric middle MLP layers in Q3_1 G64 (default 16 = L3..L18)")
    parser.add_argument("--n-q3-attn", type=int, default=0, help="Wave 10: symmetric middle Attention layers in Q3_1 G64 (default 0 = Pure Q4_1 Attn)")
    parser.add_argument("--drafter-vocab-limit", type=int, default=32768, help="Wave 10: 2-Slice BPE shortlist N_lo (0 or 166144 = full vocab)")
    parser.add_argument("--shortlist-hi-off", type=int, default=151552, help="Wave 10: ASCII/punct/digit bank start offset")
    parser.add_argument("--shortlist-hi-len", type=int, default=2048, help="Wave 10: ASCII/punct/digit bank length")
    parser.add_argument("--cpu-only", action="store_true", help="100% CPU-only export (zero GPU context/VRAM; exports weights.bin + manifest.txt + all 8 PTX modules)")
    parser.add_argument("--wave5a-target", action="store_true", help="Use Wave 5A Q3_1 target instead of Hybrid/Pure Q4_1")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cpu_only:
        _export_cpu_only(args, out_dir)
        return

    use_w5 = bool(args.wave5a_target)
    export_kv_ctx = max(1024, args.ref_tokens + 256)
    print(
        f"[export_rust_nanbeige_dflash2] Loading Wave 8/9/10 "
        f"(q4_target={not use_w5}, n_q3_mlp={args.n_q3_mlp}, n_q3_attn={args.n_q3_attn}, "
        f"drafter_vlim={args.drafter_vocab_limit}, dflash2={args.dflash2_ckpt})..."
    )
    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=export_kv_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        use_wave5_max=use_w5,
        use_wave4_turbo=use_w5,
        quest_top_p=args.quest_top_p,
        quest_sink_pages=2,
        quest_local_pages=args.quest_local_pages,
        verbose=True,
    )
    if not use_w5:
        if args.n_q3_mlp > 0:
            _repack_mlp_layers_to_q3(eng, _middle_layer_indices(args.n_q3_mlp, eng.num_layers))
        if args.n_q3_attn > 0:
            _repack_attn_layers_to_q3(eng, _middle_layer_indices(args.n_q3_attn, eng.num_layers))
    df_vlim = args.drafter_vocab_limit if (0 < args.drafter_vocab_limit < eng.vocab_size) else None
    df_eng = NanbeigeDFlash2Engine(
        engine=eng,
        dflash2_ckpt_path=args.dflash2_ckpt,
        max_draft_ctx=args.max_draft_ctx,
        use_wave5_max=use_w5,
        use_wave4_turbo=use_w5,
        use_c2f_drafter=False,
        drafter_vocab_limit=df_vlim,
        use_fused_lm_argmax=True,
        use_tc_attn_m8=True,
        use_dflash2_superfuse=True,
        verbose=True,
    )

    # 1. Export all 8 compiled PTX modules (incl. superfuse!)
    ptx_map = [
        (nb_base._NANBEIGE_CUDA_SRC, "nanbeige_wave1_kernels_v3", "nanbeige_kernels.ptx"),
        (nb_w4._WAVE4_CUDA_SRC, "nanbeige_wave4_kernels_v7", "nanbeige_wave4_kernels.ptx"),
        (nb_m8._M8_CUDA_SRC, "nanbeige_m8_kernels_v6_tc", "nanbeige_m8_kernels.ptx"),
        (nb_fc._FUSED_CYCLE_CUDA_SRC, "nanbeige_fused_cycle_v1", "nanbeige_fused_cycle.ptx"),
        (nb_lm._LM_ARGMAX_CUDA_SRC, "nanbeige_lm_argmax_t8_v1", "nanbeige_lm_argmax_t8.ptx"),
        (nb_attn_tc._CUDA_SOURCE, "nanbeige_attn_tc_m8_v1", "nanbeige_attn_tc_m8.ptx"),
        (nb_sf._CUDA_SOURCE, "nanbeige_dflash2_superfuse_v1", "nanbeige_dflash2_superfuse.ptx"),
        (nb_dt._CUDA_SOURCE, "nanbeige_dflash2_turbo_t8_v1", "nanbeige_dflash2_turbo_t8.ptx"),
        (nb_sl._CUDA_SRC, "nanbeige_shortlist_topk16_t7_v2", "nanbeige_shortlist_topk16_t7.ptx"),
    ]
    for src, cname, out_name in ptx_map:
        _compile_or_copy_ptx(src, cname, nb_base.PTX_CACHE_DIR_NANBEIGE, out_dir / out_name)

    aux_ptx = cuda_runtime.get_nvrtc().compile_to_ptx(
        cuda_runtime.BF16_PREAMBLE + "\n" + _AUX_CUDA_SRC, name="nanbeige_dflash2_aux.cu"
    )
    (out_dir / "nanbeige_dflash2_aux.ptx").write_bytes(aux_ptx)
    print(f"[export_rust_nanbeige_dflash2] Exported all 8 PTX modules to {out_dir}")

    # 2. Precompute full 128K RoPE tables on CPU
    inv_freq = 1.0 / (
        eng.rope_theta ** (torch.arange(0, eng.head_dim, 2, dtype=torch.float32) / float(eng.head_dim))
    )
    pos_arange = torch.arange(args.max_ctx, dtype=torch.float32)
    freqs = torch.outer(pos_arange, inv_freq)
    rope_cos_full = torch.cos(freqs).contiguous()
    rope_sin_full = torch.sin(freqs).contiguous()

    # 3. Pack Target + DFlash2 Drafter weights into 256-byte-aligned weights.bin
    df = df_eng.drafter
    packer = _BinaryPacker(out_dir / "weights.bin")
    packer.add("emb.q4", eng.emb_q4)
    packer.add("emb.sc", eng.emb_sc)
    packer.add("emb.mn", eng.emb_mn)
    packer.add("final_norm", eng.final_norm_bf16)
    if eng.is_q3_lm and eng.lm_lo2 is not None:
        packer.add("lm.lo2", eng.lm_lo2)
        packer.add("lm.hi1", eng.lm_hi1)
        packer.add("lm.sc", eng.lm_q3_sc)
        packer.add("lm.mn", eng.lm_q3_mn)
    else:
        packer.add("lm.q4", eng.lm_q4)
        packer.add("lm.sc", eng.lm_sc)
        packer.add("lm.mn", eng.lm_mn)
    packer.add("rope_cos", rope_cos_full)
    packer.add("rope_sin", rope_sin_full)

    for il, lw in enumerate(eng.layers):
        p = f"l{il}"
        packer.add(f"{p}.input_layernorm", lw.input_layernorm)
        packer.add(f"{p}.post_attn_layernorm", lw.post_attn_layernorm)
        if lw.is_q3_attn:
            for nm in ("wq", "wk", "wv", "wo"):
                packer.add(f"{p}.{nm}.lo2", getattr(lw, f"{nm}_lo2"))
                packer.add(f"{p}.{nm}.hi1", getattr(lw, f"{nm}_hi1"))
                packer.add(f"{p}.{nm}.sc", getattr(lw, f"{nm}_q3_sc"))
                packer.add(f"{p}.{nm}.mn", getattr(lw, f"{nm}_q3_mn"))
        else:
            for nm in ("wq", "wk", "wv", "wo"):
                packer.add(f"{p}.{nm}.q4", getattr(lw, f"{nm}_q4"))
                packer.add(f"{p}.{nm}.sc", getattr(lw, f"{nm}_sc"))
                packer.add(f"{p}.{nm}.mn", getattr(lw, f"{nm}_mn"))
        if lw.is_q3_mlp:
            for nm in ("wg", "wu", "wd"):
                packer.add(f"{p}.{nm}.lo2", getattr(lw, f"{nm}_lo2"))
                packer.add(f"{p}.{nm}.hi1", getattr(lw, f"{nm}_hi1"))
                packer.add(f"{p}.{nm}.sc", getattr(lw, f"{nm}_q3_sc"))
                packer.add(f"{p}.{nm}.mn", getattr(lw, f"{nm}_q3_mn"))
        else:
            for nm in ("wg", "wu", "wd"):
                packer.add(f"{p}.{nm}.q4", getattr(lw, f"{nm}_q4"))
                packer.add(f"{p}.{nm}.sc", getattr(lw, f"{nm}_sc"))
                packer.add(f"{p}.{nm}.mn", getattr(lw, f"{nm}_mn"))

    # DFlash2 drafter weights
    packer.add("df.fc.q4", df.fc_q4)
    packer.add("df.fc.sc", df.fc_sc)
    packer.add("df.fc.mn", df.fc_mn)
    packer.add("df.hidden_norm", df.hidden_norm)
    packer.add("df.final_norm", df.final_norm)
    packer.add("df.sel.hidden_proj", df.sel_hidden_proj)
    packer.add("df.sel.pred_cb_i8", df.pred_cb_i8)
    packer.add("df.sel.pred_cb_sc", df.pred_cb_sc)
    packer.add("df.sel.succ_cb_i8", df.succ_cb_i8)
    packer.add("df.sel.succ_cb_sc", df.succ_cb_sc)

    for l, lw in enumerate(df.layers):
        p = f"df.l{l}"
        packer.add(f"{p}.input_layernorm", lw.input_layernorm)
        packer.add(f"{p}.post_attn_layernorm", lw.post_attn_layernorm)
        packer.add(f"{p}.q_norm", lw.q_norm)
        packer.add(f"{p}.k_norm", lw.k_norm)
        packer.add(f"{p}.attn_conv_base", lw.attn_conv_base)
        packer.add(f"{p}.attn_conv_proj", lw.attn_conv_proj)
        packer.add(f"{p}.mlp_conv_base", lw.mlp_conv_base)
        packer.add(f"{p}.mlp_conv_proj", lw.mlp_conv_proj)
        if lw.is_q3:
            for nm in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                packer.add(f"{p}.{nm}.lo2", getattr(lw, f"{nm}_lo2"))
                packer.add(f"{p}.{nm}.hi1", getattr(lw, f"{nm}_hi1"))
                packer.add(f"{p}.{nm}.sc", getattr(lw, f"{nm}_sc"))
                packer.add(f"{p}.{nm}.mn", getattr(lw, f"{nm}_mn"))
        else:
            for nm in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                packer.add(f"{p}.{nm}.q4", getattr(lw, f"{nm}_q4"))
                packer.add(f"{p}.{nm}.sc", getattr(lw, f"{nm}_sc"))
                packer.add(f"{p}.{nm}.mn", getattr(lw, f"{nm}_mn"))

    total_w = packer.close()
    manifest = [
        f"num_layers={eng.num_layers}",
        f"num_loops={eng.num_loops}",
        f"hidden_size={eng.hidden_size}",
        f"intermediate_size={eng.intermediate_size}",
        f"n_head_q={eng.n_head_q}",
        f"n_head_kv={eng.n_head_kv}",
        f"head_dim={eng.head_dim}",
        f"vocab_size={eng.vocab_size}",
        f"max_ctx={args.max_ctx}",
        f"max_draft_ctx={args.max_draft_ctx}",
        f"eps={eng.eps}",
        f"quest_top_p={eng.quest_top_p}",
        f"quest_sink_pages={eng.quest_sink_pages}",
        f"quest_local_pages={eng.quest_local_pages}",
        f"df_num_layers={df.num_layers}",
        f"mask_token_id={df.mask_token_id}",
        f"eos_token_id={eng.eos_token_id}",
        f"selector_rank={df.selector_rank}",
        f"selector_top_k={df.selector_top_k}",
        f"sc_is_f16={1 if df.pred_cb_sc.dtype == torch.float16 else 0}",
        f"n_q3_mlp={args.n_q3_mlp if not use_w5 else 18}",
        f"n_q3_attn={args.n_q3_attn if not use_w5 else 16}",
        f"use_dflash2_superfuse=1",
        f"drafter_vocab_limit={args.drafter_vocab_limit}",
        f"drafter_shortlist_hi_off={args.shortlist_hi_off}",
        f"drafter_shortlist_hi_len={args.shortlist_hi_len}",
    ]
    for name, off, nbytes in packer.entries:
        manifest.append(f"tensor {name} {off} {nbytes}")
    (out_dir / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"[export_rust_nanbeige_dflash2] Wrote weights.bin ({total_w / (1024**3):.3f} GiB, {len(packer.entries)} tensors)")

    # 4. Run Python Wave 6C reference on Direct Code prompt + snapshot post-prefill KV/Quest/DraftKV!
    df_eng.capture_graphs()
    p_ids = eng.tokenizer.encode(DIRECT_CODE_PROMPT, add_special_tokens=False)
    ref_res = df_eng.generate_dflash2(
        DIRECT_CODE_PROMPT, max_new_tokens=args.ref_tokens, prompt_ids=p_ids, stop_on_eos=True
    )
    ref_tokens = ref_res["generated_ids"]
    print(
        f"[export_rust_nanbeige_dflash2] Python Wave 6C Direct Code ref: {ref_res['tok_s']:.2f} tok/s "
        f"(tau={ref_res['tau']:.3f}, n_tok={len(ref_tokens)})"
    )

    # Re-run exact prefill to snapshot post-prefill target KV + Quest + DFlash2 Context KV
    df_eng.reset_state()
    feats_list = []
    anchor_tok = int(p_ids[-1])
    for tid in p_ids:
        anchor_tok, feat1 = df_eng._prefill_step_capture_5layers(int(tid))
        feats_list.append(feat1)
    df_eng.append_context_kv_fast(torch.cat(feats_list, dim=0), start_pos=0)
    torch.cuda.synchronize(eng.device)

    start_pos = int(eng.cur_pos)
    df_ctx_len = int(df.ctx_len)
    n_pages = (start_pos + 31) // 32

    rp = _BinaryPacker(out_dir / "ref_state.bin")
    for kv_l in range(eng.num_kv_layers):
        rp.add(f"k_i4.{kv_l}", eng.k_int4[kv_l, :start_pos])
        rp.add(f"v_i4.{kv_l}", eng.v_int4[kv_l, :start_pos])
        rp.add(f"k_sc.{kv_l}", eng.k_sc[kv_l, :start_pos])
        rp.add(f"v_sc.{kv_l}", eng.v_sc[kv_l, :start_pos])
    for ql in range(eng.num_layers):
        rp.add(f"k_pmin.{ql}", eng.k_pmin[ql, :n_pages])
        rp.add(f"k_pmax.{ql}", eng.k_pmax[ql, :n_pages])
        rp.add(f"k_psc.{ql}", eng.k_psc[ql, :n_pages])
    for l in range(df.num_layers):
        rp.add(f"draft_k.{l}", df.draft_k[l, :df_ctx_len])
        rp.add(f"draft_v.{l}", df.draft_v[l, :df_ctx_len])
    ref_bytes = rp.close()

    ref_manifest = [
        f"anchor_tok={anchor_tok}",
        f"start_pos={start_pos}",
        f"df_ctx_len={df_ctx_len}",
        f"py_tok_s={ref_res['tok_s']:.2f}",
        f"ref_tokens={','.join(str(x) for x in ref_tokens)}",
    ]
    for name, off, nbytes in rp.entries:
        ref_manifest.append(f"tensor {name} {off} {nbytes}")
    (out_dir / "ref_manifest.txt").write_text("\n".join(ref_manifest) + "\n", encoding="utf-8")
    print(f"[export_rust_nanbeige_dflash2] Wrote ref_state.bin ({ref_bytes / (1024**2):.2f} MB) + ref_manifest.txt")
    print(f"[export_rust_nanbeige_dflash2] DONE! Ready for rust_polyinfer.exe --model nanbeige-dflash2 --model-dir {out_dir}")


if __name__ == "__main__":
    main()
