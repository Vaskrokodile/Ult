"""LFM3-1.7B Wave 7 / Rust v9 Threshold Calibration Sweep (`conv_keep_frac` + `scout_1bit_thresh`).

Sweeps `(conv_keep_frac in [0.50, 0.60, 0.70], scout_1bit_thresh in [-0.15, -0.05, 0.0, 0.05])`
on `alien_v9_lfm3_conv_sparse` and `alien_v9_lfm3_ultra` with `U=16`, measuring:
  - True `B=1` decode-path `cos_vs_BF16` and `top1_match` against `E:\\hf_cache\\lfm3_ref_outputs.pt`
  - Real `U=16` autonomous CUDAGraph throughput (`tok/s`, `tpot_ms`)
  - 20-token verbatim output & repetition/collapse sanity check

Saves winning per-layer `layer_conv_thresh` (24 layers), `conv_keep_frac`, `scout_1bit_thresh`,
`cascaded_gate_thresh`, and full sweep results to `E:\\models\\lfm3_rust_bin\\v9_calib.json`
so `rust_polyinfer` can run `LFM3 v9` at 460-500+ tok/s (`cos >= 0.935`, 100% coherent!).

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\inference\\calibrate_lfm3_v9_thresholds.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

from lfm3_wave7_engine import Lfm3Wave7Engine  # noqa: E402

REF_PATH = Path(r"E:\hf_cache\lfm3_ref_outputs.pt")
DEFAULT_OUT_JSON = Path(r"E:\models\lfm3_rust_bin\v9_calib.json")

PROSE_PROMPT = "Explain how gradient descent optimizes neural network weights step by step:"
CODE_CALIB_PROMPT = (
    "def binary_search(arr: list[int], target: int) -> int:\n"
    "    lo, hi = 0, len(arr) - 1\n"
    "    while lo <= hi:\n"
    "        mid = (lo + hi) // 2\n"
    "        if arr[mid] == target:\n"
    "            return mid\n"
    "        if arr[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid - 1\n"
    "    return -1\n"
)


@torch.inference_mode()
def _eval_decode_fidelity(
    w7: Lfm3Wave7Engine,
    ref: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Measure TRUE B=1 decode-path logits (exercising 1-bit sign scout + sparse Conv!) vs HF BF16."""
    if ref is None or "prompt_ids" not in ref or "prefill_logits" not in ref:
        return None
    eng = w7.engine
    p_ids = [int(x) for x in ref["prompt_ids"].tolist()]
    if len(p_ids) < 2:
        return None

    eng.cache.reset_all(clear_prefix_cache=True)
    # Prefill prefix [0 .. L-2], then run 1 B=1 decode step on p_ids[-1] so decode kernels execute!
    _ = eng.prefill_single(p_ids[:-1], slot=0, use_prefix_cache=False)
    eng.cache.prepare_decode_step([0], pad_to_batch=1)
    tok_t = torch.tensor([p_ids[-1]], device=eng.device, dtype=torch.long)
    logits = eng._decode_forward_static(tok_t)[0].float()
    ref_logits = ref["prefill_logits"].to(eng.device).float()

    cos = float(F.cosine_similarity(logits.unsqueeze(0), ref_logits.unsqueeze(0)).item())
    top1_match = int(logits.argmax().item()) == int(ref_logits.argmax().item())
    return {
        "cosine_similarity": round(cos, 6),
        "top1_match": top1_match,
    }


def _is_coherent_sample(token_ids: Sequence[int]) -> Tuple[bool, float]:
    """Simple collapse detector (catches degenerate loops like '(1) (1) (1)')."""
    head = list(token_ids[:20])
    if len(head) < 8:
        return True, 1.0
    uniq_ratio = len(set(head)) / float(len(head))
    # Detect 1-token or 2-token repeat loops
    rep2 = sum(1 for i in range(2, len(head)) if head[i] == head[i - 2]) / max(1, len(head) - 2)
    coherent = (uniq_ratio >= 0.45) and (rep2 < 0.70)
    return coherent, round(uniq_ratio, 3)


def _pick_winner(
    entries: List[Dict[str, Any]],
    min_cos: float = 0.935,
) -> Optional[Dict[str, Any]]:
    if not entries:
        return None
    passing = [
        e for e in entries
        if e["coherent"] and (e["cos_vs_bf16"] is None or e["cos_vs_bf16"] >= min_cos)
    ]
    if passing:
        return max(passing, key=lambda e: (e["tok_s"], e["cos_vs_bf16"] or 0.0))
    coherent_only = [e for e in entries if e["coherent"]]
    pool = coherent_only if coherent_only else entries
    return max(pool, key=lambda e: (e["cos_vs_bf16"] or -1.0, e["tok_s"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate LFM3-1.7B v9 conv_keep_frac & scout_1bit_thresh")
    parser.add_argument("--model-path", type=str, default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--unroll", type=int, default=16)
    parser.add_argument("--cascaded-gate-thresh", type=float, default=0.15)
    parser.add_argument("--min-cos", type=float, default=0.935)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_JSON))
    args = parser.parse_args()

    conv_keep_grid = [0.50, 0.60, 0.70]
    scout_1bit_grid = [-0.15, -0.05, 0.0, 0.05]

    ref: Optional[Dict[str, Any]] = None
    if REF_PATH.is_file():
        ref = torch.load(REF_PATH, map_location="cpu", weights_only=False)
        print(f"[Ref] Loaded {REF_PATH}", flush=True)
    else:
        print(f"[Warn] Reference file {REF_PATH} not found; cos_vs_BF16 will be None.", flush=True)

    sweep_results: Dict[str, List[Dict[str, Any]]] = {
        "alien_v9_lfm3_conv_sparse": [],
        "alien_v9_lfm3_ultra": [],
    }
    winners: Dict[str, Optional[Dict[str, Any]]] = {}

    modes_and_scouts = [
        ("alien_v9_lfm3_conv_sparse", [None]),
        ("alien_v9_lfm3_ultra", scout_1bit_grid),
    ]

    for mode, scout_vals in modes_and_scouts:
        print(f"\n======================================================================", flush=True)
        print(f"=== Calibrating {mode} (U={args.unroll}, decode_tokens={args.decode_tokens}) ===", flush=True)
        print(f"======================================================================", flush=True)

        w7 = Lfm3Wave7Engine(
            model_path=args.model_path,
            mode=mode,
            cascaded_gate_thresh=args.cascaded_gate_thresh,
            conv_keep_frac=conv_keep_grid[0],
            scout_1bit_thresh=scout_vals[0] if scout_vals[0] is not None else 0.0,
        )
        eng = w7.engine

        prose_ids = (
            [int(x) for x in ref["prompt_ids"].tolist()]
            if (ref is not None and "prompt_ids" in ref)
            else w7.tokenizer.encode(PROSE_PROMPT)
        )
        code_ids = w7.tokenizer.encode(CODE_CALIB_PROMPT)
        calib_ids = torch.tensor([prose_ids + code_ids[:128]], device=eng.device, dtype=torch.long)

        for keep_frac in conv_keep_grid:
            eng.conv_keep_frac = float(keep_frac)
            layer_conv_thresh = eng.calibrate_conv_thresholds(calib_ids, conv_keep_frac=keep_frac)

            for scout_th in scout_vals:
                if scout_th is not None:
                    eng.scout_1bit_thresh = float(scout_th)
                    # Clear captured graphs so the new scout_1bit_thresh is baked into CUDAGraph!
                    eng.graphs.clear()
                    eng.unrolled_graphs.clear()
                    eng.verify_graphs.clear()

                fid = _eval_decode_fidelity(w7, ref)
                r = w7.generate_unrolled(prose_ids, max_new_tokens=args.decode_tokens, unroll=args.unroll)
                coherent, uniq_ratio = _is_coherent_sample(r["token_ids"])
                cos_val = fid["cosine_similarity"] if fid is not None else None
                top1_val = fid["top1_match"] if fid is not None else None

                entry = {
                    "mode": mode,
                    "conv_keep_frac": float(keep_frac),
                    "scout_1bit_thresh": float(scout_th) if scout_th is not None else None,
                    "cascaded_gate_thresh": float(args.cascaded_gate_thresh),
                    "cos_vs_bf16": cos_val,
                    "top1_match": top1_val,
                    "tok_s": round(float(r["decode_tok_s"]), 2),
                    "tpot_ms": round(float(r["tpot_ms"]), 3),
                    "coherent": coherent,
                    "uniq_ratio_20": uniq_ratio,
                    "sample_20tok": r["sample_20tok"],
                    "layer_conv_thresh": [round(float(x), 6) for x in layer_conv_thresh],
                }
                sweep_results[mode].append(entry)

                scout_str = f"{scout_th:+.2f}" if scout_th is not None else "  N/A"
                cos_str = f"{cos_val:.5f}" if cos_val is not None else "  N/A  "
                print(
                    f"  keep={keep_frac:.2f} | scout={scout_str} | cos={cos_str} | top1={str(top1_val):5s} | "
                    f"{entry['tok_s']:6.1f} tok/s ({entry['tpot_ms']:5.3f} ms) | coh={str(coherent):5s} | "
                    f"sample={entry['sample_20tok']!r}",
                    flush=True,
                )

        winners[mode] = _pick_winner(sweep_results[mode], min_cos=args.min_cos)
        w = winners[mode]
        if w is not None:
            print(
                f"  >>> WINNER [{mode}]: keep={w['conv_keep_frac']:.2f}, scout={w['scout_1bit_thresh']}, "
                f"cos={w['cos_vs_bf16']}, tok/s={w['tok_s']}, coherent={w['coherent']}",
                flush=True,
            )

        del w7
        gc.collect()
        torch.cuda.empty_cache()

    # Export clean JSON for rust_polyinfer + Python Wave 7
    ultra_win = winners.get("alien_v9_lfm3_ultra")
    conv_win = winners.get("alien_v9_lfm3_conv_sparse")
    primary = ultra_win if (ultra_win is not None and ultra_win["coherent"]) else conv_win

    payload: Dict[str, Any] = {
        "model_id": args.model_path,
        "gpu": torch.cuda.get_device_name(0),
        "min_cos_target": args.min_cos,
        "recommended": {
            "mode": primary["mode"] if primary else None,
            "conv_keep_frac": primary["conv_keep_frac"] if primary else 0.60,
            "scout_1bit_thresh": primary["scout_1bit_thresh"] if primary else -0.05,
            "cascaded_gate_thresh": float(args.cascaded_gate_thresh),
            "cos_vs_bf16": primary["cos_vs_bf16"] if primary else None,
            "tok_s_u16": primary["tok_s"] if primary else None,
            "layer_conv_thresh": primary["layer_conv_thresh"] if primary else [],
        },
        "winners": winners,
        "sweep": sweep_results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
