"""Export Qwen4-35B-A3B Wave 11D Gold (100% Exact Native Backbone + Multi-Domain Zipfian
Sorted Routed Experts + 128K RoPE + Full Q5_K LM Head + Optional SSD BF16 Token Embeddings)
+ all 7 compiled PTX modules for Pure Native Rust (`rust_polyinfer.exe --model qwen4`).

100% CPU-ONLY GGUF MMAP EXPORTER:
  - 0 MB GPU VRAM (NEVER creates a CUDA context!)
  - 0 MB CUDA Pinned Host RAM (streams directly from read-only GGUF shard mmap!)
  - Writes all heavy binary artifacts to `E:\\models\\qwen4_rust_bin\\` (NEVER into git or C:).
"""

from __future__ import annotations

import argparse
import mmap
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["TMP"] = r"E:\tmp"
os.environ["TEMP"] = r"E:\tmp"
os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = Path(__file__).resolve().parent
_INF_DIR = _THIS_DIR.parent / "inference"
for p in (str(_THIS_DIR), str(_INF_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gguf
import gguf.quants as gq
import numpy as np
import torch

import cuda_runtime
import ggml_gemv_kernels as q_dp4a
from gguf_loader import DEFAULT_MODEL_DIR, SHARD1_NAME

DEFAULT_OUT_DIR = Path(r"E:\models\qwen4_rust_bin")
MULTIDOMAIN_FREQS_PT = _THIS_DIR / "expert_freqs_multidomain.pt"
FALLBACK_FREQS_PT = _THIS_DIR / "expert_freqs_wave1.pt"
ALIGN = 256

_QWEN4_AUX_CUDA_SRC = r"""
// Router MV: W_bf16 [M, K] * x_bf16 [K] -> out_f32 [M] (8 warps/block = 1 warp/row)
extern "C" __global__ void router_mv_bf16_f32_kernel(
    const unsigned short* __restrict__ W,
    const unsigned short* __restrict__ x,
    float* __restrict__ out,
    int M,
    int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    const unsigned short* wr = W + (long long)row * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(bf16_to_f32(__ldg(wr + k)), bf16_to_f32(__ldg(x + k)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// Small FP32-weight * BF16-x GEMV -> FP32 out (for ssm_beta_alpha, ple_key, ple_value)
extern "C" __global__ void gemv_f32_bf16_small_kernel(
    const float* __restrict__ W,
    const unsigned short* __restrict__ x,
    float* __restrict__ out,
    int M,
    int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    const float* wr = W + (long long)row * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__ldg(wr + k), bf16_to_f32(__ldg(x + k)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 1-launch GPU pointer gather for Top-K=8 experts
extern "C" __global__ void gather_moe_ptrs_k8_kernel(
    const unsigned long long* __restrict__ gate_tbl,
    const unsigned long long* __restrict__ up_tbl,
    const unsigned long long* __restrict__ down_tbl,
    const int* __restrict__ topk_ids,
    unsigned long long* __restrict__ out_g,
    unsigned long long* __restrict__ out_u,
    unsigned long long* __restrict__ out_d,
    int top_k
) {
    int i = threadIdx.x;
    if (i < top_k) {
        int eid = topk_ids[i];
        out_g[i] = gate_tbl[eid];
        out_u[i] = up_tbl[eid];
        out_d[i] = down_tbl[eid];
    }
}

// Split qfull [16, 2, 256] BF16 -> q_in [16, 256] & gate [16, 256]
extern "C" __global__ void split_qsa_qfull_kernel(
    const unsigned short* __restrict__ qfull,
    unsigned short* __restrict__ q_in,
    unsigned short* __restrict__ gate
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..255
    q_in[h * 256 + d] = qfull[(h * 2 + 0) * 256 + d];
    gate[h * 256 + d] = qfull[(h * 2 + 1) * 256 + d];
}

extern "C" __global__ void argmax_f32_i32_stage1_kernel(
    const float* __restrict__ logits,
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
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[tid] = best_v; s_idx[tid] = best_i;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_val[tid + off]; int oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov; s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) { block_vals[bid] = s_val[0]; block_idxs[bid] = s_idx[0]; }
}

extern "C" __global__ void argmax_f32_i32_stage2_kernel(
    const float* __restrict__ block_vals,
    const int* __restrict__ block_idxs,
    int* __restrict__ out_idx,
    int n_blocks
) {
    int tid = threadIdx.x;
    __shared__ float s_val[128];
    __shared__ int s_idx[128];
    if (tid < n_blocks) { s_val[tid] = block_vals[tid]; s_idx[tid] = block_idxs[tid]; }
    else { s_val[tid] = -3.402823466e+38f; s_idx[tid] = 0; }
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_val[tid + off]; int oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov; s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = s_idx[0];
}

// Fast GPU 128K QSA INT4 KV + 2-level Indexer seeder (initializes ALL bytes via 32-bit vectorized stores)
extern "C" __global__ void seed_qsa_128k_kernel(
    unsigned char* __restrict__ k_int4,
    unsigned char* __restrict__ v_int4,
    unsigned short* __restrict__ k_sc,
    unsigned short* __restrict__ v_sc,
    signed char* __restrict__ k_pool_i8,
    float* __restrict__ k_pool_sc,
    signed char* __restrict__ k_super_i8,
    float* __restrict__ k_super_sc,
    int n_ctx,
    int n_blocks,
    int n_super
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n_ctx) {
        unsigned int pat = (unsigned int)((t * 73 + 19) & 0xFF);
        unsigned int pat4 = pat | (((pat ^ 0x13u) & 0xFFu) << 8)
                                | (((pat ^ 0x27u) & 0xFFu) << 16)
                                | (((pat ^ 0x3Bu) & 0xFFu) << 24);
        unsigned int vpat4 = pat4 ^ 0x55555555u;
        unsigned int* k4 = reinterpret_cast<unsigned int*>(k_int4 + (long long)t * 256);
        unsigned int* v4 = reinterpret_cast<unsigned int*>(v_int4 + (long long)t * 256);
        for (int i = 0; i < 64; ++i) {
            k4[i] = pat4;
            v4[i] = vpat4;
        }
        int base_sc = t * 16;
        for (int i = 0; i < 16; ++i) {
            k_sc[base_sc + i] = 0x291Fu; // ~0.04 FP16
            v_sc[base_sc + i] = 0x291Fu;
        }
    }
    if (t < n_blocks) {
        k_pool_sc[t] = 0.05f;
        unsigned int kp = (unsigned int)((t * 31) & 127);
        unsigned int kp4 = kp | (kp << 8) | (kp << 16) | (kp << 24);
        unsigned int* dst = reinterpret_cast<unsigned int*>(k_pool_i8 + (long long)t * 128);
        for (int i = 0; i < 32; ++i) dst[i] = kp4;
    }
    if (t < n_super) {
        k_super_sc[t] = 0.05f;
        unsigned int ks = (unsigned int)((t * 17) & 127);
        unsigned int ks4 = ks | (ks << 8) | (ks << 16) | (ks << 24);
        unsigned int* dst = reinterpret_cast<unsigned int*>(k_super_i8 + (long long)t * 128);
        for (int i = 0; i < 32; ++i) dst[i] = ks4;
    }
}

// Count live runtime VRAM expert hits (native VRAM + W2 VRAM via is_vram_u8[eid]) into d_vram_hits_accum!
// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void count_vram_hits_kernel(
    const int* __restrict__ topk_ids,
    const int* __restrict__ d_k_active,
    const unsigned char* __restrict__ is_vram_u8,
    int* __restrict__ d_vram_hits_accum
) {
    int lane = threadIdx.x;
    int k = d_k_active[0];
    int hit = (lane < k) ? (int)(is_vram_u8[topk_ids[lane]] != 0) : 0;
    hit += __shfl_down_sync(0xffffffffu, hit, 16);
    hit += __shfl_down_sync(0xffffffffu, hit, 8);
    hit += __shfl_down_sync(0xffffffffu, hit, 4);
    hit += __shfl_down_sync(0xffffffffu, hit, 2);
    hit += __shfl_down_sync(0xffffffffu, hit, 1);
    if (lane == 0 && hit > 0) {
        atomicAdd(d_vram_hits_accum, hit);
    }
}

// Autonomous GPU token embedding lookup from Mapped Pinned RAM BF16 table -> res_hc [4, 2048] + record into out_ring!
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void embed_lookup_hc4_and_record_kernel(
    const unsigned short* __restrict__ emb_pinned, // [vocab_size, 2048] BF16 in Mapped Pinned RAM (or NULL)
    const int* __restrict__ d_tok_in,              // [1] INT32 (argmax_out from previous token)
    unsigned short* __restrict__ res_hc,           // [4, 2048] BF16
    int* __restrict__ out_ring,                    // [ring_cap] INT32
    int* __restrict__ d_ring_idx,                  // [1] INT32
    int vocab_size,
    int d
) {
    int tid = threadIdx.x;
    int tok = d_tok_in[0];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    if (tid == 0) {
        int idx = d_ring_idx[0];
        out_ring[idx] = tok;
        d_ring_idx[0] = idx + 1;
    }
    if (emb_pinned != 0) {
        const unsigned short* src = emb_pinned + (long long)tok * d;
        for (int i = tid; i < d; i += 256) {
            unsigned short v = __ldg(src + i);
            res_hc[0 * d + i] = v;
            res_hc[1 * d + i] = v;
            res_hc[2 * d + i] = v;
            res_hc[3 * d + i] = v;
        }
    }
}
"""


class _BinaryPacker:
    def __init__(self, path: Path) -> None:
        self.fp = open(path, "wb")
        self.offset = 0
        self.entries: List[Tuple[str, int, int, int]] = []

    def _align(self) -> None:
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad

    def add_tensor(self, name: str, t: torch.Tensor, tid: int = 0) -> None:
        self._align()
        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        self.fp.write(raw)
        self.entries.append((name, self.offset, len(raw), int(tid)))
        self.offset += len(raw)

    def add_mmap_slice(self, name: str, mm: mmap.mmap, file_off: int, n_bytes: int, tid: int = 0) -> None:
        self._align()
        chunk = 32 * 1024 * 1024
        pos = 0
        start_off = self.offset
        while pos < n_bytes:
            sz = min(chunk, n_bytes - pos)
            self.fp.write(memoryview(mm)[file_off + pos : file_off + pos + sz])
            pos += sz
        self.entries.append((name, start_off, n_bytes, int(tid)))
        self.offset += n_bytes

    def close(self) -> int:
        self.fp.close()
        return self.offset


def _copy_latest_ptx(prefix: str, dst: Path) -> None:
    cache_dir = _THIS_DIR / ".ptx_cache"
    cands = sorted(cache_dir.glob(f"{prefix}_*.ptx"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No cached PTX matching {prefix}_*.ptx in {cache_dir}")
    shutil.copy2(cands[0], dst)


def _extract_cfg(reader: gguf.GGUFReader) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}
    for k, field in reader.fields.items():
        if k.startswith("tokenizer.ggml.") and k not in (
            "tokenizer.ggml.model",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.padding_token_id",
        ):
            continue
        try:
            val = field.contents()
            if isinstance(val, np.ndarray):
                cfg[k] = val.tolist()
            elif isinstance(val, np.generic):
                cfg[k] = val.item()
            else:
                cfg[k] = val
        except Exception:
            pass
    return cfg


def _read_u8(mm: mmap.mmap, t: Any) -> torch.Tensor:
    arr = np.frombuffer(mm, dtype=np.uint8, count=int(t.n_bytes), offset=int(t.data_offset)).copy()
    return torch.from_numpy(arr)


def _read_f32(mm: mmap.mmap, t: Any) -> torch.Tensor:
    ttype = t.tensor_type.name
    pt_shape = tuple(reversed(tuple(int(x) for x in t.shape)))
    u8 = _read_u8(mm, t)
    if ttype == "F32":
        return u8.view(torch.float32).reshape(pt_shape).contiguous()
    if ttype == "F16":
        return u8.view(torch.float16).reshape(pt_shape).float().contiguous()
    if ttype == "BF16":
        return u8.view(torch.bfloat16).reshape(pt_shape).float().contiguous()
    deq = gq.dequantize(u8.numpy(), t.tensor_type).astype(np.float32, copy=False)
    return torch.from_numpy(np.ascontiguousarray(deq)).reshape(pt_shape).contiguous()


def _dequant_q8_0_cpu(raw_u8: torch.Tensor, M: int, K: int) -> torch.Tensor:
    blks = raw_u8.view(M, K // 32, 34)
    d = blks[..., :2].contiguous().view(torch.float16).float()
    qs = blks[..., 2:].view(torch.int8).float()
    return (qs * d).reshape(M, K)


def _quantize_hc_to_w4_cpu(mm: mmap.mmap, t: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    K, M = int(t.shape[0]), int(t.shape[1])
    raw_u8 = _read_u8(mm, t)
    if t.tensor_type.name == "Q8_0":
        w_f32 = _dequant_q8_0_cpu(raw_u8, M, K)
    else:
        deq = gq.dequantize(raw_u8.numpy(), t.tensor_type).astype(np.float32, copy=False)
        w_f32 = torch.from_numpy(np.ascontiguousarray(deq)).reshape(M, K)
    return q_dp4a.quantize_w4_g32(w_f32)


def _export_token_embd_bf16_cpu(mm: mmap.mmap, t: Any, dst_path: Path) -> int:
    """Stream-dequantize token_embd.weight [K, vocab] -> BF16 [vocab, K] on SSD (peak RAM < 32 MB)."""
    K, vocab = int(t.shape[0]), int(t.shape[1])
    row_bytes = int(t.n_bytes) // vocab
    chunk_rows = 4096
    total_written = 0
    with open(dst_path, "wb") as f:
        for start in range(0, vocab, chunk_rows):
            n_rows = min(chunk_rows, vocab - start)
            off = int(t.data_offset) + start * row_bytes
            raw_np = np.frombuffer(mm, dtype=np.uint8, count=n_rows * row_bytes, offset=off).reshape(n_rows, row_bytes)
            if t.tensor_type.name == "BF16":
                out_bytes = raw_np.tobytes()
            elif t.tensor_type.name == "F16":
                w = torch.from_numpy(raw_np.view(np.float16).copy()).to(torch.bfloat16)
                out_bytes = w.view(torch.uint8).numpy().tobytes()
            elif t.tensor_type.name == "F32":
                w = torch.from_numpy(raw_np.view(np.float32).copy()).to(torch.bfloat16)
                out_bytes = w.view(torch.uint8).numpy().tobytes()
            else:
                deq = gq.dequantize(raw_np, t.tensor_type).astype(np.float32, copy=False)
                w = torch.from_numpy(np.ascontiguousarray(deq)).to(torch.bfloat16)
                out_bytes = w.view(torch.uint8).numpy().tobytes()
            f.write(out_bytes)
            total_written += len(out_bytes)
    return total_written


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="100% CPU-only GGUF mmap exporter for Qwen4-35B-A3B Wave 11D Gold (0 MB VRAM, 0 MB Pinned RAM)"
    )
    parser.add_argument("--shard1-path", type=Path, default=Path(DEFAULT_MODEL_DIR) / SHARD1_NAME)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--cold-prune-tau", type=float, default=0.14)
    parser.add_argument("--skip-token-embd", action="store_true", help="Skip exporting token_embd.bin")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.shard1_path.is_file():
        raise FileNotFoundError(f"Shard 1 GGUF not found: {args.shard1_path}")

    print(f"[export_rust_qwen4] Opening GGUF directly on CPU (0 MB VRAM, 0 MB Pinned RAM): {args.shard1_path}")
    reader = gguf.GGUFReader(str(args.shard1_path), "r")
    cfg = _extract_cfg(reader)
    n_layers = int(cfg.get("qwen4exp.block_count", 41)) - int(cfg.get("qwen4exp.nextn_predict_layers", 1))
    n_embd = int(cfg.get("qwen4exp.embedding_length", 2048))
    hc = int(cfg.get("qwen4exp.hyper_connection.count", 4))
    hc_dim = hc * n_embd
    eps = float(cfg.get("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6))
    rope_dim = int(cfg.get("qwen4exp.rope.dimension_count", 64))
    rope_freq_base = float(cfg.get("qwen4exp.rope.freq_base", 10000000.0))
    n_experts = int(cfg.get("qwen4exp.expert_count", 256))
    ssm_conv_kernel = int(cfg.get("qwen4exp.ssm.conv_kernel", 4))
    ssm_head_dim = int(cfg.get("qwen4exp.ssm.state_size", 128))
    ssm_num_k_heads = int(cfg.get("qwen4exp.ssm.group_count", 16))
    ssm_num_v_heads = int(cfg.get("qwen4exp.ssm.time_step_rank", 32))
    ssm_conv_dim = (2 * ssm_num_k_heads + ssm_num_v_heads) * ssm_head_dim
    ple_conv_kernel = int(cfg.get("qwen4exp.ple.conv_kernel", 4))

    tensors_by_name: Dict[str, Any] = {t.name: t for t in reader.tensors}
    vocab_size = int(tensors_by_name["output.weight"].shape[1])
    print(
        f"[export_rust_qwen4] Config: n_layers={n_layers}, n_embd={n_embd}, vocab={vocab_size}, "
        f"n_experts={n_experts}, max_ctx={args.max_ctx}"
    )

    # 1. Copy all 6 pre-compiled PTX modules from .ptx_cache + compile qwen4_aux.ptx on CPU via NVRTC
    _copy_latest_ptx("qwen4_ggml_dp4a_kernels_v2", out_dir / "qwen4_dp4a.ptx")
    _copy_latest_ptx("qwen4_ops_kernels", out_dir / "qwen4_ops.ptx")
    _copy_latest_ptx("qwen4_fused_arch_sm86_v2", out_dir / "qwen4_fused_arch.ptx")
    _copy_latest_ptx("qwen4_fused_moe_w4_v3", out_dir / "qwen4_fused_moe.ptx")
    _copy_latest_ptx("qwen4_fused_native_wave10_v5", out_dir / "qwen4_wave10.ptx")
    _copy_latest_ptx("qwen4_qsa_fast_int4_v1", out_dir / "qwen4_qsa_fast.ptx")

    aux_ptx = cuda_runtime.get_nvrtc().compile_to_ptx(
        cuda_runtime.BF16_PREAMBLE + "\n" + _QWEN4_AUX_CUDA_SRC, name="qwen4_aux.cu"
    )
    (out_dir / "qwen4_aux.ptx").write_bytes(aux_ptx)
    print(f"[export_rust_qwen4] Exported all 7 PTX modules to {out_dir}")

    # 2. Compute IQ LUTs + 128K RoPE on CPU, then stream backbone.bin + experts_zipf.bin from GGUF mmap
    iq2s_lut, iq3xxs_lut, iq3s_lut = q_dp4a._get_iq_dp4a_luts(torch.device("cpu"))
    inv_freq = 1.0 / (rope_freq_base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / float(rope_dim)))
    freqs_rope = torch.outer(torch.arange(args.max_ctx, dtype=torch.float32), inv_freq)
    rope_cos_128k = torch.cos(freqs_rope).contiguous()
    rope_sin_128k = torch.sin(freqs_rope).contiguous()

    with open(args.shard1_path, "rb") as shard_fp:
        mm = mmap.mmap(shard_fp.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            bp = _BinaryPacker(out_dir / "backbone.bin")
            bp.add_tensor("lut.iq2_s", iq2s_lut)
            bp.add_tensor("lut.iq3_xxs", iq3xxs_lut)
            bp.add_tensor("lut.iq3_s", iq3s_lut)
            bp.add_tensor("rope_cos", rope_cos_128k)
            bp.add_tensor("rope_sin", rope_sin_128k)

            # Global output HC + Q5_K LM head
            bp.add_tensor(
                "output_hc_norm",
                _read_f32(mm, tensors_by_name["output_hc_norm.weight"]).to(torch.bfloat16).reshape(hc, n_embd).contiguous(),
            )
            q4, sc = _quantize_hc_to_w4_cpu(mm, tensors_by_name["output_hc_down.weight"])
            bp.add_tensor("output_hc_down.q4", q4)
            bp.add_tensor("output_hc_down.sc", sc)
            q4, sc = _quantize_hc_to_w4_cpu(mm, tensors_by_name["output_hc_up.weight"])
            bp.add_tensor("output_hc_up.q4", q4)
            bp.add_tensor("output_hc_up.sc", sc)

            t_lm = tensors_by_name["output.weight"]
            bp.add_mmap_slice("lm_head", mm, int(t_lm.data_offset), int(t_lm.n_bytes), tid=int(t_lm.tensor_type))

            # Per-layer trunk backbone (40 layers)
            for il in range(n_layers):
                p = f"l{il}"
                bp_key = lambda suf: tensors_by_name[f"blk.{il}.{suf}"]

                bp.add_tensor(
                    f"{p}.hc_attn_norm",
                    _read_f32(mm, bp_key("hc_attn_norm.weight")).to(torch.bfloat16).reshape(hc, n_embd).contiguous(),
                )
                q4, sc = _quantize_hc_to_w4_cpu(mm, bp_key("hc_attn_down_inject.weight"))
                bp.add_tensor(f"{p}.hc_attn_down.q4", q4)
                bp.add_tensor(f"{p}.hc_attn_down.sc", sc)
                q4, sc = _quantize_hc_to_w4_cpu(mm, bp_key("hc_attn_up.weight"))
                bp.add_tensor(f"{p}.hc_attn_up.q4", q4)
                bp.add_tensor(f"{p}.hc_attn_up.sc", sc)

                bp.add_tensor(
                    f"{p}.hc_ffn_norm",
                    _read_f32(mm, bp_key("hc_ffn_norm.weight")).to(torch.bfloat16).reshape(hc, n_embd).contiguous(),
                )
                q4, sc = _quantize_hc_to_w4_cpu(mm, bp_key("hc_ffn_down_inject.weight"))
                bp.add_tensor(f"{p}.hc_ffn_down.q4", q4)
                bp.add_tensor(f"{p}.hc_ffn_down.sc", sc)
                q4, sc = _quantize_hc_to_w4_cpu(mm, bp_key("hc_ffn_up.weight"))
                bp.add_tensor(f"{p}.hc_ffn_up.q4", q4)
                bp.add_tensor(f"{p}.hc_ffn_up.sc", sc)

                is_qsa = f"blk.{il}.attn_q.weight" in tensors_by_name
                if not is_qsa:
                    t = bp_key("attn_qkv_gate.weight")
                    bp.add_mmap_slice(f"{p}.attn_qkv_gate", mm, int(t.data_offset), int(t.n_bytes), tid=int(t.tensor_type))
                    bp.add_tensor(f"{p}.ssm_beta_alpha", _read_f32(mm, bp_key("ssm_beta_alpha.weight")))
                    bp.add_tensor(f"{p}.ssm_dt_bias", _read_f32(mm, bp_key("ssm_dt.bias")))
                    bp.add_tensor(f"{p}.ssm_a", _read_f32(mm, bp_key("ssm_a")))
                    w_conv = _read_f32(mm, bp_key("ssm_conv1d.weight"))
                    if tuple(w_conv.shape) == (ssm_conv_dim, ssm_conv_kernel):
                        w_conv = w_conv.t().contiguous()
                    bp.add_tensor(f"{p}.ssm_conv_w", w_conv.float().contiguous())
                    bp.add_tensor(f"{p}.ssm_norm", _read_f32(mm, bp_key("ssm_norm.weight")))
                    t = bp_key("ssm_out.weight")
                    bp.add_mmap_slice(f"{p}.ssm_out", mm, int(t.data_offset), int(t.n_bytes), tid=int(t.tensor_type))
                else:
                    for dst_name, src_suf in (
                        ("idx_k_proj", "indexer.k_proj.weight"),
                        ("idx_q_proj", "indexer.q_proj.weight"),
                    ):
                        t = bp_key(src_suf)
                        bp.add_mmap_slice(f"{p}.{dst_name}", mm, int(t.data_offset), int(t.n_bytes), tid=int(t.tensor_type))
                    bp.add_tensor(f"{p}.idx_k_norm", _read_f32(mm, bp_key("indexer.k_norm.weight")))
                    bp.add_tensor(f"{p}.idx_q_norm", _read_f32(mm, bp_key("indexer.q_norm.weight")))
                    for dst_name, src_suf in (
                        ("attn_q", "attn_q.weight"),
                        ("attn_k", "attn_k.weight"),
                        ("attn_v", "attn_v.weight"),
                    ):
                        t = bp_key(src_suf)
                        bp.add_mmap_slice(f"{p}.{dst_name}", mm, int(t.data_offset), int(t.n_bytes), tid=int(t.tensor_type))
                    bp.add_tensor(f"{p}.attn_q_norm", _read_f32(mm, bp_key("attn_q_norm.weight")))
                    bp.add_tensor(f"{p}.attn_k_norm", _read_f32(mm, bp_key("attn_k_norm.weight")))
                    t = bp_key("attn_output.weight")
                    bp.add_mmap_slice(f"{p}.attn_output", mm, int(t.data_offset), int(t.n_bytes), tid=int(t.tensor_type))

                # Router + Shared Expert
                bp.add_tensor(f"{p}.router_w_bf16", _read_f32(mm, bp_key("ffn_gate_inp.weight")).to(torch.bfloat16).contiguous())
                bp.add_tensor(f"{p}.sh_gate_w", _read_f32(mm, bp_key("ffn_gate_inp_shexp.weight")))
                for dst_name, src_suf in (
                    ("sh_gate_exp", "ffn_gate_shexp.weight"),
                    ("sh_up_exp", "ffn_up_shexp.weight"),
                    ("sh_down_exp", "ffn_down_shexp.weight"),
                ):
                    t = bp_key(src_suf)
                    bp.add_mmap_slice(f"{p}.{dst_name}", mm, int(t.data_offset), int(t.n_bytes), tid=int(t.tensor_type))

                # Layer 1 PLE Engram weights
                if il == 1 and "blk.1.ple_conv1d.weight" in tensors_by_name:
                    bp.add_tensor("l1.ple_key", _read_f32(mm, bp_key("ple_key.weight")))
                    bp.add_tensor("l1.ple_value", _read_f32(mm, bp_key("ple_value.weight")))
                    bp.add_tensor(
                        "l1.ple_norm_key",
                        _read_f32(mm, bp_key("ple_norm_key.weight")).to(torch.bfloat16).reshape(hc, n_embd).contiguous(),
                    )
                    bp.add_tensor(
                        "l1.ple_norm_query",
                        _read_f32(mm, bp_key("ple_norm_query.weight")).to(torch.bfloat16).reshape(hc, n_embd).contiguous(),
                    )
                    bp.add_tensor(
                        "l1.ple_norm_conv",
                        _read_f32(mm, bp_key("ple_norm_conv.weight")).to(torch.bfloat16).reshape(hc, n_embd).contiguous(),
                    )
                    pc_f32 = _read_f32(mm, bp_key("ple_conv1d.weight")).reshape(hc_dim, ple_conv_kernel).t().float().contiguous()
                    bp.add_tensor("l1.ple_conv_w", pc_f32)

            bb_total = bp.close()
            manifest = [
                f"n_layers={n_layers}",
                f"n_embd={n_embd}",
                f"vocab_size={vocab_size}",
                f"max_ctx={args.max_ctx}",
                f"cold_prune_tau={args.cold_prune_tau}",
                f"keep_exact_top=1",
                f"eps={eps}",
            ]
            for name, off, nbytes, tid in bp.entries:
                manifest.append(f"tensor {name} {off} {nbytes} {tid}")
            (out_dir / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
            print(f"[export_rust_qwen4] Wrote backbone.bin ({bb_total / (1024**3):.3f} GiB, {len(bp.entries)} tensors)")

            # 3. Stream Zipfian-sorted routed experts directly from GGUF mmap (0 MB VRAM, 0 MB Pinned RAM!)
            freqs_path = MULTIDOMAIN_FREQS_PT if MULTIDOMAIN_FREQS_PT.is_file() else FALLBACK_FREQS_PT
            freqs = torch.load(str(freqs_path), map_location="cpu", weights_only=True)
            exp_lines: List[str] = []
            triple_bytes_ref = 0
            mv = memoryview(mm)
            with open(out_dir / "experts_zipf.bin", "wb") as ef:
                for il in range(n_layers):
                    t_g = tensors_by_name[f"blk.{il}.ffn_gate_exps.weight"]
                    t_u = tensors_by_name[f"blk.{il}.ffn_up_exps.weight"]
                    t_d = tensors_by_name[f"blk.{il}.ffn_down_exps.weight"]
                    order = torch.argsort(freqs[il].float(), descending=True).tolist()
                    g_stride = int(t_g.n_bytes) // n_experts
                    u_stride = int(t_u.n_bytes) // n_experts
                    d_stride = int(t_d.n_bytes) // n_experts
                    triple_bytes_ref = g_stride + u_stride + d_stride

                    g_base = int(t_g.data_offset)
                    u_base = int(t_u.data_offset)
                    d_base = int(t_d.data_offset)

                    exp_lines.append(f"l{il}.gate_tid={int(t_g.tensor_type)}")
                    exp_lines.append(f"l{il}.down_tid={int(t_d.tensor_type)}")
                    exp_lines.append(f"l{il}.gate_stride={g_stride}")
                    exp_lines.append(f"l{il}.up_stride={u_stride}")
                    exp_lines.append(f"l{il}.down_stride={d_stride}")
                    exp_lines.append(f"l{il}.zipf_order=" + ",".join(str(x) for x in order))

                    for eid in order:
                        ef.write(mv[g_base + eid * g_stride : g_base + (eid + 1) * g_stride])
                        ef.write(mv[u_base + eid * u_stride : u_base + (eid + 1) * u_stride])
                        ef.write(mv[d_base + eid * d_stride : d_base + (eid + 1) * d_stride])
            mv.release()

            exp_lines.insert(0, f"bytes_per_expert_triple={triple_bytes_ref}")
            (out_dir / "experts_manifest.txt").write_text("\n".join(exp_lines) + "\n", encoding="utf-8")
            exp_gb = (out_dir / "experts_zipf.bin").stat().st_size / (1024 ** 3)
            print(f"[export_rust_qwen4] Wrote experts_zipf.bin ({exp_gb:.3f} GiB) from {freqs_path.name}")

            # 4. Optional BF16 token_embd.bin on SSD for 0-VRAM lookup
            if not args.skip_token_embd and "token_embd.weight" in tensors_by_name:
                emb_bytes = _export_token_embd_bf16_cpu(mm, tensors_by_name["token_embd.weight"], out_dir / "token_embd.bin")
                print(f"[export_rust_qwen4] Wrote token_embd.bin ({emb_bytes / (1024**3):.3f} GiB BF16 on SSD)")
        finally:
            mm.close()

    dt = time.perf_counter() - t0
    print(f"[export_rust_qwen4] DONE in {dt:.1f}s (0 MB VRAM, 0 MB Pinned RAM)! Output: {out_dir}")


if __name__ == "__main__":
    main()
