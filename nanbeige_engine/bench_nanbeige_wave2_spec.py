"""Track 4 Wave 2 Benchmark: Native Free Loop-0 Self-Speculative Drafting +
1-Read `M = K + 1` Batched Loop-1 Verification (`EXACT=True`) + Adaptive Early-Exit
for `Nanbeige/Nanbeige4.3-3B` across `512 -> 128K` context on RTX 3060 (12 GB).

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave2_spec.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from c2f_lm_head_nanbeige import DEFAULT_C2F_PATH, DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_loop_spec import NanbeigeLoopSpecEngine  # noqa: E402


DEFAULT_RESULTS_PATH = os.path.join(_THIS_DIR, "wave2_spec_results.json")
CONTEXT_SWEEP = [512, 4096, 16384, 32768, 65536, 131072]

BENCH_PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Solve step by step: If 3x + 7 = 28, what is x^2 + 2x?"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Nanbeige4.3-3B Wave 2 Loop-Spec + Early-Exit")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--c2f-path", type=str, default=DEFAULT_C2F_PATH)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--K", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--conf-thresh", type=float, default=0.95)
    parser.add_argument("--no-share-quest", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--out", type=str, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    share_quest = not args.no_share_quest
    print(
        f"=== Track 4 Wave 2 Benchmark (Nanbeige4.3-3B) | K={args.K} (M={args.K + 1}) | "
        f"max_ctx={args.max_ctx} | share_quest={share_quest} ===",
        flush=True,
    )

    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=args.c2f_path,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=share_quest,
        use_c2f=True,
        verbose=True,
    )
    eng.capture_cudagraphs(u_steps=16)

    spec = NanbeigeLoopSpecEngine(eng, K=args.K, verbose=True)
    spec.capture_graphs()

    vram_alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
    vram_res_gib = torch.cuda.memory_reserved(eng.device) / (1024 ** 3)
    print(f"[VRAM] Allocated = {vram_alloc_gib:.3f} GiB | Reserved = {vram_res_gib:.3f} GiB", flush=True)

    # 1. Baseline Wave 1 U=16 vs Wave 2 Exact Loop-Spec vs Adaptive Early-Exit
    prompt_results: Dict[str, Any] = {}
    all_exact = True
    seed_tokens: List[int] = [1]

    for label, prompt in BENCH_PROMPTS:
        print(f"\n--- Prompt [{label}]: {prompt!r} ---", flush=True)
        prompt_ids = eng.format_prompt(prompt)
        base_res = eng.generate_u16(prompt, max_new_tokens=args.max_new, prompt_ids=prompt_ids)
        spec_res = spec.generate_spec(prompt, max_new_tokens=args.max_new, stop_on_eos=False)
        ee_res = spec.generate_early_exit(
            prompt, max_new_tokens=args.max_new, conf_thresh=args.conf_thresh, stop_on_eos=False
        )

        base_ids = base_res["generated_ids"]
        exact_match = (spec_res["token_ids"] == base_ids)
        if not exact_match:
            all_exact = False
        n_match_prefix = 0
        for a, b in zip(base_ids, spec_res["token_ids"]):
            if a == b:
                n_match_prefix += 1
            else:
                break

        ee_agree = sum(a == b for a, b in zip(base_ids, ee_res["token_ids"]))
        ee_agree_pct = 100.0 * ee_agree / max(1, len(base_ids))
        speedup = spec_res["tok_per_s"] / max(base_res["tok_s"], 1e-9)

        if label == "Prose" and len(base_ids) > 0:
            seed_tokens = list(base_ids)

        print(
            f"  [Wave 1 U=16 ] {base_res['tok_s']:6.2f} tok/s ({base_res['ms_tok']:6.2f} ms/tok)",
            flush=True,
        )
        print(
            f"  [Wave 2 Spec ] {spec_res['tok_per_s']:6.2f} tok/s ({spec_res['ms_per_tok']:6.2f} ms/tok) | "
            f"EXACT={exact_match} ({n_match_prefix}/{len(base_ids)}) | "
            f"alpha={spec_res['accept_rate_alpha']:.3f} | tau={spec_res['mean_tokens_per_cycle_tau']:.2f} | "
            f"speedup={speedup:.2f}x",
            flush=True,
        )
        print(
            f"  [Early-Exit  ] {ee_res['tok_per_s']:6.2f} tok/s ({ee_res['ms_per_tok']:6.2f} ms/tok) | "
            f"exit_rate={100.0 * ee_res['early_exit_rate']:.1f}% | agree={ee_agree_pct:.1f}%",
            flush=True,
        )
        print(f"  [Spec Text   ] {spec_res['text']}", flush=True)
        print(f"  [EE Text     ] {ee_res['text']}", flush=True)

        prompt_results[label] = {
            "base_u16": {k: v for k, v in base_res.items() if k != "generated_ids"},
            "loop_spec": {
                **{k: v for k, v in spec_res.items() if k != "token_ids"},
                "exact_match": exact_match,
                "match_prefix": n_match_prefix,
                "speedup_vs_u16": float(speedup),
            },
            "early_exit": {
                **{k: v for k, v in ee_res.items() if k != "token_ids"},
                "agree_pct": float(ee_agree_pct),
            },
        }

    # 2. Multi-Context Sweep (512 -> 128K)
    sweep_results: List[Dict[str, Any]] = []
    if not args.skip_sweep:
        print(f"\n=== Multi-Context B=1 Speculative Sweep (K={args.K}, M={args.K + 1}) ===", flush=True)
        print(f"{'Context':>10} | {'tok/s':>8} | {'ms/tok':>8} | {'ms/cyc':>8} | {'alpha':>7} | {'tau':>6}", flush=True)
        print("-" * 64, flush=True)
        for ctx in CONTEXT_SWEEP:
            if ctx >= args.max_ctx:
                ctx_eff = args.max_ctx - 64
            else:
                ctx_eff = ctx
            r = spec.bench_context_spec(ctx_eff, seed_tokens=seed_tokens, warmup_cycles=2, bench_cycles=12)
            r["ctx_nominal"] = int(ctx)
            sweep_results.append(r)
            print(
                f"{ctx:>10d} | {r['tok_per_s']:>8.2f} | {r['ms_per_tok']:>8.2f} | "
                f"{r['ms_per_cycle']:>8.2f} | {r['accept_rate_alpha']:>7.3f} | "
                f"{r['mean_tokens_per_cycle_tau']:>6.2f}",
                flush=True,
            )

    payload = {
        "K": args.K,
        "M": args.K + 1,
        "max_ctx": args.max_ctx,
        "share_quest_across_loops": share_quest,
        "conf_thresh": args.conf_thresh,
        "all_exact": all_exact,
        "vram_allocated_gib": float(vram_alloc_gib),
        "vram_reserved_gib": float(vram_res_gib),
        "prompts": prompt_results,
        "context_sweep": sweep_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out} | ALL_EXACT={all_exact}", flush=True)


if __name__ == "__main__":
    main()
