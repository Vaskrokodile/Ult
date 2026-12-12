"""Wave 8 Round 4 Benchmark: `LFM3-1.7B` `EAGLE-Conv-1` + `sm_86` INT8 Tensor Core `M=5` (`EXACT=True`).

Benchmarks Prose & Code (`128` tokens each, FULL verbatim text, `EXACT=True` parity vs `M=1` TC,
`tau`, `alpha`, `ms_draft`, `ms_verify_m5`, `tok/s`, peak VRAM) and saves results to
`E:\\polynomial-for-AI\\inference\\lfm3_eagle_conv1_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\inference\\bench_lfm3_eagle_conv1.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import torch
from transformers import AutoTokenizer

from lfm3_eagle_conv1_engine import Lfm3EagleConv1Engine
from train_lfm3_eagle_conv1 import DEFAULT_CKPT_PATH, EVAL_CODE, EVAL_PROSE

DEFAULT_OUT_JSON = _THIS_DIR / "lfm3_eagle_conv1_results.json"


def _exact_prefix_len(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark LFM3-1.7B EAGLE-Conv-1 + INT8 Tensor Core M=5 Verifier")
    ap.add_argument("--model-path", type=str, default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--mode", type=str, default="alien_v8_bitplane_lop3")
    ap.add_argument("--eagle-ckpt", type=str, default=str(DEFAULT_CKPT_PATH))
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    args = ap.parse_args()

    print("=" * 84, flush=True)
    print(f"LFM3-1.7B WAVE 8 BENCHMARK: EAGLE-Conv-1 (K={args.draft_k}) + sm_86 INT8 TC M={args.draft_k + 1}", flush=True)
    print("=" * 84, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    eng = Lfm3EagleConv1Engine(
        model_path=args.model_path,
        mode=args.mode,
        eagle_ckpt=args.eagle_ckpt,
        draft_k=args.draft_k,
        max_seq_len=args.max_seq_len,
    )
    eng.capture_all_graphs()

    # Short warmup (16 tokens) to stabilize clocks & CUDA graph pools
    warm_ids = tokenizer.encode("Hello world, this is a quick warmup.", add_special_tokens=True)
    _ = eng.generate_tc_baseline(warm_ids, max_new_tokens=16)
    _ = eng.generate_eagle_tc(warm_ids, max_new_tokens=16, profile_breakdown=False)
    torch.cuda.reset_peak_memory_stats(eng.device)

    prompts = [
        ("prose", EVAL_PROSE),
        ("code", EVAL_CODE),
    ]

    results: Dict[str, Any] = {
        "model_path": args.model_path,
        "mode": args.mode,
        "eagle_ckpt": args.eagle_ckpt,
        "draft_k": args.draft_k,
        "m_verify": args.draft_k + 1,
        "max_new_tokens": args.max_new_tokens,
        "tasks": {},
    }

    for name, prompt_text in prompts:
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        print(f"\n--- [{name.upper()}] prompt_len={len(p_ids)}, max_new_tokens={args.max_new_tokens} ---", flush=True)

        # 1. Exact M=1 Tensor Core baseline
        ref_ids, ref_stats = eng.generate_tc_baseline(p_ids, max_new_tokens=args.max_new_tokens)

        # 2. EAGLE-Conv-1 (K=4) + M=5 Tensor Core Speculative
        spec_ids, spec_stats = eng.generate_eagle_tc(
            p_ids, max_new_tokens=args.max_new_tokens, profile_breakdown=True
        )

        exact_match = (spec_ids == ref_ids)
        match_prefix = _exact_prefix_len(spec_ids, ref_ids)
        speedup = round(spec_stats["decode_tok_s"] / max(1e-6, ref_stats["decode_tok_s"]), 2)
        decoded_text = tokenizer.decode(spec_ids, skip_special_tokens=False)

        print(
            f"[{name.upper()}] TC_M1_BASE: {ref_stats['decode_tok_s']:6.1f} tok/s "
            f"({ref_stats['tpot_ms']:.3f} ms/tok)",
            flush=True,
        )
        print(
            f"[{name.upper()}] EAGLE_TC_M{args.draft_k + 1}: {spec_stats['decode_tok_s']:6.1f} tok/s "
            f"({spec_stats['tpot_ms']:.3f} ms/tok) | speedup={speedup:.2f}x | "
            f"EXACT={exact_match} ({match_prefix}/{len(ref_ids)}) | "
            f"tau={spec_stats['tau']:.3f} | alpha={spec_stats['alpha']*100:.2f}% | "
            f"ms_draft={spec_stats['ms_draft']:.3f}ms | ms_verify_m5={spec_stats['ms_verify_m5']:.3f}ms | "
            f"VRAM={spec_stats['peak_vram_mb']:.1f} MB",
            flush=True,
        )
        print(f"\n[{name.upper()} FULL VERBATIM OUTPUT ({len(spec_ids)} tokens)]:\n{decoded_text}\n", flush=True)

        results["tasks"][name] = {
            "prompt_len": len(p_ids),
            "exact_match": exact_match,
            "exact_prefix_tokens": match_prefix,
            "speedup_vs_tc_m1": speedup,
            "tc_m1_baseline": ref_stats,
            "eagle_tc_m5": spec_stats,
            "text": decoded_text,
        }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
