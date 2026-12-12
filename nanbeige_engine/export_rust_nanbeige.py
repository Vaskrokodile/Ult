"""Export Nanbeige4.3-3B Wave 5A (Hybrid Q3_1/Q4_1, 128K RoPE, Q3_1 LM Head) weights,
compiled PTX modules (`nanbeige_kernels.ptx`, `nanbeige_wave4_kernels.ptx`, `nanbeige_aux.ptx`),
and 64-token Python reference sequence for Pure Native Rust (`rust_polyinfer.exe --model nanbeige`).

Writes all heavy binary artifacts to `E:\\models\\nanbeige_rust_bin\\` (NEVER into git or C:).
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
import nanbeige_kernels as nb_base
import nanbeige_wave4_kernels as nb_w4
from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine

DEFAULT_OUT_DIR = Path(r"E:\models\nanbeige_rust_bin")
DEFAULT_REF_PATH = Path(r"E:\models\Nanbeige4.3-3B\base_ref_tensors.pt")
ALIGN = 256

_AUX_CUDA_SRC = r"""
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
    if (tid == 0) {
        out_idx[0] = s_idx[0];
    }
}

extern "C" __global__ void copy_tok_u_step_kernel(
    const int* __restrict__ next_tok,
    int* __restrict__ d_tok_id,
    int* __restrict__ u_out_tokens,
    int u_idx
) {
    int t = next_tok[0];
    d_tok_id[0] = t;
    u_out_tokens[u_idx] = t;
}

extern "C" __global__ void fill_u16_pattern_kernel(
    unsigned short* __restrict__ dst,
    unsigned int val_u16,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = (unsigned short)(val_u16 & 0xFFFFu);
    }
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


def _locate_ptx(source: str, name: str, cache_dir: str) -> Path:
    full_source = cuda_runtime.BF16_PREAMBLE + "\n" + source
    key_material = (
        f"{name}|{'|'.join(cuda_runtime.DEFAULT_NVRTC_OPTIONS)}|{full_source}"
    ).encode("utf-8")
    digest = hashlib.sha256(key_material).hexdigest()
    ptx_path = Path(cache_dir) / f"{name}_{digest[:16]}.ptx"
    if not ptx_path.is_file():
        raise FileNotFoundError(f"Expected compiled PTX at {ptx_path}")
    return ptx_path


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Export Nanbeige4.3-3B Wave 5A for rust_polyinfer.exe")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--quest-stride", type=int, default=4)
    parser.add_argument("--ref-tokens", type=int, default=64)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[export_rust_nanbeige] Loading NanbeigeEngine(use_wave5_max=True)...")
    # Load with small KV cache during export (we only need weights + 64-tok ref generation;
    # RoPE tables are exported for full --max-ctx=131072!)
    export_kv_ctx = max(2048, args.ref_tokens + 256)
    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=export_kv_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        use_wave5_max=True,
        quest_refresh_stride=args.quest_stride,
        verbose=True,
    )

    # 1. Copy compiled PTX modules + compile nanbeige_aux.ptx
    _ = nb_base._get_nb_module()
    _ = nb_w4._get_w4_module()
    p_base = _locate_ptx(nb_base._NANBEIGE_CUDA_SRC, "nanbeige_wave1_kernels_v3", nb_base.PTX_CACHE_DIR_NANBEIGE)
    p_w4 = _locate_ptx(nb_w4._WAVE4_CUDA_SRC, "nanbeige_wave4_kernels_v7", nb_w4.PTX_CACHE_DIR_NANBEIGE)
    shutil.copy2(p_base, out_dir / "nanbeige_kernels.ptx")
    shutil.copy2(p_w4, out_dir / "nanbeige_wave4_kernels.ptx")

    aux_full_src = cuda_runtime.BF16_PREAMBLE + "\n" + _AUX_CUDA_SRC
    aux_ptx = cuda_runtime.get_nvrtc().compile_to_ptx(aux_full_src, name="nanbeige_aux.cu")
    (out_dir / "nanbeige_aux.ptx").write_bytes(aux_ptx)
    print(
        f"[export_rust_nanbeige] Wrote PTX: base={p_base.stat().st_size:,}B, "
        f"w4={p_w4.stat().st_size:,}B, aux={len(aux_ptx):,}B"
    )

    # 2. Precompute full 128K RoPE tables on CPU (FP32 [max_ctx, 64] = 32 MB each)
    inv_freq = 1.0 / (
        eng.rope_theta ** (torch.arange(0, eng.head_dim, 2, dtype=torch.float32) / float(eng.head_dim))
    )
    pos_arange = torch.arange(args.max_ctx, dtype=torch.float32)
    freqs = torch.outer(pos_arange, inv_freq)
    rope_cos_full = torch.cos(freqs).contiguous()
    rope_sin_full = torch.sin(freqs).contiguous()

    # 3. Pack all weights into 256-byte-aligned weights.bin
    packer = _BinaryPacker(out_dir / "weights.bin")
    packer.add("emb.q4", eng.emb_q4)
    packer.add("emb.sc", eng.emb_sc)
    packer.add("emb.mn", eng.emb_mn)
    packer.add("final_norm", eng.final_norm_bf16)
    assert eng.is_q3_lm and eng.lm_lo2 is not None
    packer.add("lm.lo2", eng.lm_lo2)
    packer.add("lm.hi1", eng.lm_hi1)
    packer.add("lm.sc", eng.lm_q3_sc)
    packer.add("lm.mn", eng.lm_q3_mn)
    packer.add("rope_cos", rope_cos_full)
    packer.add("rope_sin", rope_sin_full)

    for il, lw in enumerate(eng.layers):
        p = f"l{il}"
        packer.add(f"{p}.input_layernorm", lw.input_layernorm)
        packer.add(f"{p}.post_attn_layernorm", lw.post_attn_layernorm)
        if lw.is_q3_attn:
            packer.add(f"{p}.wq.lo2", lw.wq_lo2)
            packer.add(f"{p}.wq.hi1", lw.wq_hi1)
            packer.add(f"{p}.wq.sc", lw.wq_q3_sc)
            packer.add(f"{p}.wq.mn", lw.wq_q3_mn)
            packer.add(f"{p}.wk.lo2", lw.wk_lo2)
            packer.add(f"{p}.wk.hi1", lw.wk_hi1)
            packer.add(f"{p}.wk.sc", lw.wk_q3_sc)
            packer.add(f"{p}.wk.mn", lw.wk_q3_mn)
            packer.add(f"{p}.wv.lo2", lw.wv_lo2)
            packer.add(f"{p}.wv.hi1", lw.wv_hi1)
            packer.add(f"{p}.wv.sc", lw.wv_q3_sc)
            packer.add(f"{p}.wv.mn", lw.wv_q3_mn)
            packer.add(f"{p}.wo.lo2", lw.wo_lo2)
            packer.add(f"{p}.wo.hi1", lw.wo_hi1)
            packer.add(f"{p}.wo.sc", lw.wo_q3_sc)
            packer.add(f"{p}.wo.mn", lw.wo_q3_mn)
        else:
            packer.add(f"{p}.wq.q4", lw.wq_q4)
            packer.add(f"{p}.wq.sc", lw.wq_sc)
            packer.add(f"{p}.wq.mn", lw.wq_mn)
            packer.add(f"{p}.wk.q4", lw.wk_q4)
            packer.add(f"{p}.wk.sc", lw.wk_sc)
            packer.add(f"{p}.wk.mn", lw.wk_mn)
            packer.add(f"{p}.wv.q4", lw.wv_q4)
            packer.add(f"{p}.wv.sc", lw.wv_sc)
            packer.add(f"{p}.wv.mn", lw.wv_mn)
            packer.add(f"{p}.wo.q4", lw.wo_q4)
            packer.add(f"{p}.wo.sc", lw.wo_sc)
            packer.add(f"{p}.wo.mn", lw.wo_mn)

        if lw.is_q3_mlp:
            packer.add(f"{p}.wg.lo2", lw.wg_lo2)
            packer.add(f"{p}.wg.hi1", lw.wg_hi1)
            packer.add(f"{p}.wg.sc", lw.wg_q3_sc)
            packer.add(f"{p}.wg.mn", lw.wg_q3_mn)
            packer.add(f"{p}.wu.lo2", lw.wu_lo2)
            packer.add(f"{p}.wu.hi1", lw.wu_hi1)
            packer.add(f"{p}.wu.sc", lw.wu_q3_sc)
            packer.add(f"{p}.wu.mn", lw.wu_q3_mn)
            packer.add(f"{p}.wd.lo2", lw.wd_lo2)
            packer.add(f"{p}.wd.hi1", lw.wd_hi1)
            packer.add(f"{p}.wd.sc", lw.wd_q3_sc)
            packer.add(f"{p}.wd.mn", lw.wd_q3_mn)
        else:
            packer.add(f"{p}.wg.q4", lw.wg_q4)
            packer.add(f"{p}.wg.sc", lw.wg_sc)
            packer.add(f"{p}.wg.mn", lw.wg_mn)
            packer.add(f"{p}.wu.q4", lw.wu_q4)
            packer.add(f"{p}.wu.sc", lw.wu_sc)
            packer.add(f"{p}.wu.mn", lw.wu_mn)
            packer.add(f"{p}.wd.q4", lw.wd_q4)
            packer.add(f"{p}.wd.sc", lw.wd_sc)
            packer.add(f"{p}.wd.mn", lw.wd_mn)

    total_bytes = packer.close()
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
        f"eps={eng.eps}",
        f"quest_top_p={eng.quest_top_p}",
        f"quest_sink_pages={eng.quest_sink_pages}",
        f"quest_local_pages={eng.quest_local_pages}",
        f"quest_refresh_stride={eng.quest_refresh_stride}",
    ]
    for name, off, nbytes in packer.entries:
        manifest.append(f"tensor {name} {off} {nbytes}")
    (out_dir / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(
        f"[export_rust_nanbeige] Wrote weights.bin ({total_bytes / (1024**3):.3f} GiB, {len(packer.entries)} tensors)"
    )

    # 4. Generate 64-token deterministic Python reference for 0-diff parity check
    eng.capture_cudagraphs(u_steps=16)
    prompt = "Explain how a hash table handles collisions:"
    if DEFAULT_REF_PATH.is_file():
        ref_t = torch.load(str(DEFAULT_REF_PATH), map_location="cpu", weights_only=True)
        p_ids = ref_t["prompt_ids_Prose"].tolist() if "prompt_ids_Prose" in ref_t else eng.format_prompt(prompt)
    else:
        p_ids = eng.format_prompt(prompt)

    res = eng.generate_u16(prompt, max_new_tokens=args.ref_tokens, prompt_ids=p_ids)
    gen_ids = res["generated_ids"]
    ref_lines = [
        f"prompt_ids={','.join(str(x) for x in p_ids)}",
        f"ref_tokens={','.join(str(x) for x in gen_ids)}",
        f"py_tok_s={res['tok_s']:.2f}",
    ]
    (out_dir / "ref_tokens.txt").write_text("\n".join(ref_lines) + "\n", encoding="utf-8")
    print(
        f"[export_rust_nanbeige] Python Wave 5A reference: {res['tok_s']:.2f} tok/s | "
        f"prompt_len={len(p_ids)} | gen_tokens={len(gen_ids)}"
    )
    print(f"[export_rust_nanbeige] DONE! Ready for rust_polyinfer.exe --model nanbeige --model-dir {out_dir}")


if __name__ == "__main__":
    main()
