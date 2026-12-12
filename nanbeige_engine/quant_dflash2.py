"""Track 4 Wave 6: Asymmetric Group-32 Q4_1 + Per-Row INT8 Codebook Quantizer
for Official `Nanbeige/Nanbeige4.3-3B-Dflash2` (5-Layer Block-8 Parallel Diffusion Drafter).

Reads `E:\\models\\Nanbeige4.3-3B-Dflash2\\model.safetensors` + `config.json` and builds
`E:\\models\\Nanbeige4.3-3B-Dflash2\\dflash2_q4_1.pt` (~480 MiB total):
  - `fc.weight [3072, 15360]` -> Q4_1
  - 5 layers x (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) -> Q4_1
  - Norms (`hidden_norm`, `norm`, `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`) -> BF16
  - Grouped convs (`attention_conv.{base_kernel,kernel_projection}`, `mlp_conv.{base_kernel,kernel_projection}`) -> BF16
  - `candidate_selector.hidden_projection.weight [256, 3072]` -> BF16
  - `candidate_selector.{predecessor,successor}_codebook [166144, 256]` -> per-row symmetric INT8 + FP16 scale (42.8 MiB each, cos > 0.9999!)

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\quant_dflash2.py --build
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from nanbeige_wave4_kernels import (  # noqa: E402
    dequantize_q3_1_g64_gpu,
    quantize_q3_1_g64_gpu,
)
from quant_nanbeige import quantize_q4_1_chunked  # noqa: E402

DEFAULT_DFLASH2_DIR = r"E:\models\Nanbeige4.3-3B-Dflash2"
DEFAULT_DFLASH2_OUT = r"E:\models\Nanbeige4.3-3B-Dflash2\dflash2_q4_1.pt"
DEFAULT_DFLASH2_Q3_OUT = r"E:\models\Nanbeige4.3-3B-Dflash2\dflash2_q3_1.pt"


@torch.no_grad()
def quantize_q3_1_g64_chunked(
    w_cpu: torch.Tensor,
    device: torch.device,
    chunk_rows: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Stream-quantize `[N, K]` (K % 64 == 0) into Asymmetric Group-64 Q3_1 (3.50 bpw)."""
    N, K = int(w_cpu.shape[0]), int(w_cpu.shape[1])
    lo2_cpu = torch.empty((N, K // 4), dtype=torch.uint8)
    hi1_cpu = torch.empty((N, K // 8), dtype=torch.uint8)
    sc_cpu = torch.empty((N, K // 64), dtype=torch.float16)
    mn_cpu = torch.empty((N, K // 64), dtype=torch.float16)

    dot_acc = 0.0
    n_ref_acc = 0.0
    n_hat_acc = 0.0

    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        wc = w_cpu[r0:r1].to(device=device, dtype=torch.float32)
        lo2_c, hi1_c, sc_c, mn_c = quantize_q3_1_g64_gpu(wc)
        w_hat = dequantize_q3_1_g64_gpu(lo2_c, hi1_c, sc_c, mn_c)

        dot_acc += float((wc * w_hat).sum().item())
        n_ref_acc += float((wc * wc).sum().item())
        n_hat_acc += float((w_hat * w_hat).sum().item())

        lo2_cpu[r0:r1].copy_(lo2_c.cpu())
        hi1_cpu[r0:r1].copy_(hi1_c.cpu())
        sc_cpu[r0:r1].copy_(sc_c.cpu())
        mn_cpu[r0:r1].copy_(mn_c.cpu())
        del wc, lo2_c, hi1_c, sc_c, mn_c, w_hat

    cos = dot_acc / max((n_ref_acc * n_hat_acc) ** 0.5, 1e-12)
    return lo2_cpu, hi1_cpu, sc_cpu, mn_cpu, cos


@torch.no_grad()
def quantize_per_row_int8_chunked(
    w_cpu: torch.Tensor,
    device: torch.device,
    chunk_rows: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Per-row symmetric INT8 quantizer for `[V, D]` codebooks (`int8 [V, D]` + `fp16 [V]`)."""
    V, D = int(w_cpu.shape[0]), int(w_cpu.shape[1])
    q_cpu = torch.empty((V, D), dtype=torch.int8)
    sc_cpu = torch.empty((V,), dtype=torch.float16)

    dot_acc = 0.0
    n_ref_acc = 0.0
    n_hat_acc = 0.0

    for r0 in range(0, V, chunk_rows):
        r1 = min(r0 + chunk_rows, V)
        wc = w_cpu[r0:r1].to(device=device, dtype=torch.float32)
        amax = wc.abs().amax(dim=-1)  # [nr]
        sc = torch.where(amax > 0.0, (amax / 127.0).clamp(min=1e-8), torch.zeros_like(amax))
        sc_f16 = sc.to(torch.float16)
        sc_f32 = sc_f16.float().unsqueeze(-1)
        inv_sc = torch.where(sc_f32 > 0.0, 1.0 / sc_f32, torch.zeros_like(sc_f32))
        q = torch.round(wc * inv_sc).clamp(-127.0, 127.0).to(torch.int8)
        w_hat = q.float() * sc_f32

        dot_acc += float((wc * w_hat).sum().item())
        n_ref_acc += float((wc * wc).sum().item())
        n_hat_acc += float((w_hat * w_hat).sum().item())

        q_cpu[r0:r1].copy_(q.cpu())
        sc_cpu[r0:r1].copy_(sc_f16.cpu())
        del wc, q, w_hat

    cos = dot_acc / max((n_ref_acc * n_hat_acc) ** 0.5, 1e-12)
    return q_cpu, sc_cpu, cos


def _get_tensor_flex(handle: Any, keys_set: set[str], name: str) -> torch.Tensor:
    if name in keys_set:
        return handle.get_tensor(name)
    alt = f"model.{name}"
    if alt in keys_set:
        return handle.get_tensor(alt)
    raise KeyError(f"Tensor '{name}' (or '{alt}') not found in safetensors")


@torch.no_grad()
def build_dflash2_checkpoint(
    model_dir: str = DEFAULT_DFLASH2_DIR,
    out_path: str = DEFAULT_DFLASH2_OUT,
    use_q3_layers: bool = False,
) -> Dict[str, Any]:
    """Quantize official Nanbeige4.3-3B-Dflash2 safetensors -> dflash2_q4_1.pt or dflash2_q3_1.pt."""
    from safetensors import safe_open

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_path = os.path.join(model_dir, "config.json")
    st_path = os.path.join(model_dir, "model.safetensors")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    num_layers = int(cfg.get("num_hidden_layers", 5))
    mode_tag = "Q3_1_G64 layers" if use_q3_layers else "Q4_1_G32 layers"
    print(f"[DFlash2 Quant ({mode_tag})] Loading {st_path} ({num_layers} layers) on {dev}...", flush=True)

    total_bytes = 0
    min_q4_cos = 1.0
    min_q3_cos = 1.0
    min_i8_cos = 1.0

    with safe_open(st_path, framework="pt", device="cpu") as f:
        keys_set = set(f.keys())

        # 1. Context projection fc.weight [3072, 15360] + hidden_norm + norm
        w_fc = _get_tensor_flex(f, keys_set, "fc.weight")
        fc_q4, fc_sc, fc_mn, fc_cos = quantize_q4_1_chunked(w_fc, dev, chunk_rows=4096)
        min_q4_cos = min(min_q4_cos, fc_cos)
        fc_bytes = fc_q4.nbytes + fc_sc.nbytes + fc_mn.nbytes
        total_bytes += fc_bytes
        print(f"  fc.weight          {str(tuple(w_fc.shape)):16s} | Q4_1 cos={fc_cos:.6f} | {fc_bytes / (1024**2):6.2f} MiB", flush=True)
        del w_fc

        hidden_norm = _get_tensor_flex(f, keys_set, "hidden_norm.weight").to(torch.bfloat16).contiguous()
        final_norm = _get_tensor_flex(f, keys_set, "norm.weight").to(torch.bfloat16).contiguous()
        total_bytes += hidden_norm.nbytes + final_norm.nbytes

        # 2. 5 Decoder Layers
        layers_out: List[Dict[str, torch.Tensor]] = []
        for i in range(num_layers):
            p = f"layers.{i}"
            ld: Dict[str, torch.Tensor] = {
                "input_layernorm": _get_tensor_flex(f, keys_set, f"{p}.input_layernorm.weight").to(torch.bfloat16).contiguous(),
                "post_attention_layernorm": _get_tensor_flex(f, keys_set, f"{p}.post_attention_layernorm.weight").to(torch.bfloat16).contiguous(),
                "q_norm": _get_tensor_flex(f, keys_set, f"{p}.self_attn.q_norm.weight").to(torch.bfloat16).contiguous(),
                "k_norm": _get_tensor_flex(f, keys_set, f"{p}.self_attn.k_norm.weight").to(torch.bfloat16).contiguous(),
                "attention_conv.base_kernel": _get_tensor_flex(f, keys_set, f"{p}.attention_conv.base_kernel").to(torch.bfloat16).contiguous(),
                "attention_conv.kernel_projection": _get_tensor_flex(f, keys_set, f"{p}.attention_conv.kernel_projection.weight").to(torch.bfloat16).contiguous(),
                "mlp_conv.base_kernel": _get_tensor_flex(f, keys_set, f"{p}.mlp_conv.base_kernel").to(torch.bfloat16).contiguous(),
                "mlp_conv.kernel_projection": _get_tensor_flex(f, keys_set, f"{p}.mlp_conv.kernel_projection.weight").to(torch.bfloat16).contiguous(),
            }
            for v in ld.values():
                total_bytes += v.nbytes

            proj_specs = [
                ("wq", f"{p}.self_attn.q_proj.weight"),
                ("wk", f"{p}.self_attn.k_proj.weight"),
                ("wv", f"{p}.self_attn.v_proj.weight"),
                ("wo", f"{p}.self_attn.o_proj.weight"),
                ("wg", f"{p}.mlp.gate_proj.weight"),
                ("wu", f"{p}.mlp.up_proj.weight"),
                ("wd", f"{p}.mlp.down_proj.weight"),
            ]
            cos_parts: List[str] = []
            for short_name, full_key in proj_specs:
                wt = _get_tensor_flex(f, keys_set, full_key)
                if use_q3_layers:
                    lo2, hi1, sc, mn, cos = quantize_q3_1_g64_chunked(wt, dev, chunk_rows=4096)
                    ld[f"{short_name}.lo2"] = lo2
                    ld[f"{short_name}.hi1"] = hi1
                    ld[f"{short_name}.sc"] = sc
                    ld[f"{short_name}.mn"] = mn
                    total_bytes += lo2.nbytes + hi1.nbytes + sc.nbytes + mn.nbytes
                    min_q3_cos = min(min_q3_cos, cos)
                else:
                    q4, sc, mn, cos = quantize_q4_1_chunked(wt, dev, chunk_rows=4096)
                    ld[f"{short_name}.q4"] = q4
                    ld[f"{short_name}.sc"] = sc
                    ld[f"{short_name}.mn"] = mn
                    total_bytes += q4.nbytes + sc.nbytes + mn.nbytes
                    min_q4_cos = min(min_q4_cos, cos)
                cos_parts.append(f"{short_name}={cos:.5f}")
                del wt

            layers_out.append(ld)
            print(f"  Layer {i}/{num_layers - 1}: " + " | ".join(cos_parts), flush=True)

        # 3. CandidateSelector: hidden_projection BF16 + predecessor/successor codebooks INT8
        sel_hproj = _get_tensor_flex(f, keys_set, "candidate_selector.hidden_projection.weight").to(torch.bfloat16).contiguous()
        total_bytes += sel_hproj.nbytes

        w_pred_cb = _get_tensor_flex(f, keys_set, "candidate_selector.predecessor_codebook")
        pred_i8, pred_sc, pred_cos = quantize_per_row_int8_chunked(w_pred_cb, dev)
        min_i8_cos = min(min_i8_cos, pred_cos)
        pred_bytes = pred_i8.nbytes + pred_sc.nbytes
        total_bytes += pred_bytes
        print(f"  predecessor_cb     {str(tuple(w_pred_cb.shape)):16s} | INT8 cos={pred_cos:.6f} | {pred_bytes / (1024**2):6.2f} MiB", flush=True)
        del w_pred_cb

        w_succ_cb = _get_tensor_flex(f, keys_set, "candidate_selector.successor_codebook")
        succ_i8, succ_sc, succ_cos = quantize_per_row_int8_chunked(w_succ_cb, dev)
        min_i8_cos = min(min_i8_cos, succ_cos)
        succ_bytes = succ_i8.nbytes + succ_sc.nbytes
        total_bytes += succ_bytes
        print(f"  successor_cb       {str(tuple(w_succ_cb.shape)):16s} | INT8 cos={succ_cos:.6f} | {succ_bytes / (1024**2):6.2f} MiB", flush=True)
        del w_succ_cb

    payload: Dict[str, Any] = {
        "format": "nanbeige_dflash2_q3_1_i8_v1" if use_q3_layers else "nanbeige_dflash2_q4_1_i8_v1",
        "is_q3_layers": bool(use_q3_layers),
        "config": cfg,
        "fc": {"q4": fc_q4, "sc": fc_sc, "mn": fc_mn},
        "hidden_norm": hidden_norm,
        "norm": final_norm,
        "layers": layers_out,
        "candidate_selector": {
            "hidden_projection": sel_hproj,
            "predecessor_codebook_i8": pred_i8,
            "predecessor_codebook_sc": pred_sc,
            "successor_codebook_i8": succ_i8,
            "successor_codebook_sc": succ_sc,
        },
        "metrics": {
            "total_mib": round(total_bytes / (1024 ** 2), 2),
            "min_q4_cos": round(min_q4_cos, 6),
            "min_q3_cos": round(min_q3_cos, 6) if use_q3_layers else None,
            "min_i8_cos": round(min_i8_cos, 6),
        },
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(payload, out_path)
    dt = time.perf_counter() - t0
    extra = f" | min_Q3_1_cos={min_q3_cos:.6f}" if use_q3_layers else ""
    print(
        f"[DFlash2 Quant] Saved {out_path} in {dt:.1f}s | Total={total_bytes / (1024**2):.2f} MiB | "
        f"min_Q4_1_cos={min_q4_cos:.6f}{extra} | min_INT8_cos={min_i8_cos:.6f}",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize Nanbeige4.3-3B-Dflash2 -> Q4_1 / Q3_1 + INT8 Codebooks")
    parser.add_argument("--build", action="store_true", help="Build quantized checkpoint from model.safetensors")
    parser.add_argument("--q3", action="store_true", help="Quantize 5 DFlash2 layers to Asymmetric Group-64 Q3_1 (3.50 bpw)")
    parser.add_argument("--model-dir", default=DEFAULT_DFLASH2_DIR)
    parser.add_argument("--out-path", default=None)
    args = parser.parse_args()

    out_path = args.out_path
    if out_path is None:
        out_path = DEFAULT_DFLASH2_Q3_OUT if args.q3 else DEFAULT_DFLASH2_OUT
    build_dflash2_checkpoint(model_dir=args.model_dir, out_path=out_path, use_q3_layers=bool(args.q3))


if __name__ == "__main__":
    main()
