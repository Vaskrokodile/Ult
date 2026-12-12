"""Track 4 Wave 4 Benchmark: `T=4` Cross-Loop Lockstep Tree (`EXACT=True`, 0 extra model weights)
vs Wave 1 `U=16` Full Exact `Q4_1` Baseline for `Nanbeige/Nanbeige4.3-3B` across `512 -> 128K` context.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave4_lockstep.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_lockstep_tree import DEFAULT_BRIDGE_PATH, NanbeigeLockstepTreeEngine  # noqa: E402

DEFAULT_RESULTS_PATH = os.path.join(_THIS_DIR, "wave4_lockstep_results.json")
CONTEXT_SWEEP = [512, 4096, 16384, 32768, 65536, 131072]

BENCH_PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]


def _bench_wave1_u16_context(eng: NanbeigeEngine, target_ctx: int) -> Dict[str, Any]:
    ctx_eff = min(target_ctx, eng.max_ctx - 64)
    eng.seed_kv_context(ctx_eff)
    c0 = eng.decode_u16_chunk(1)
    torch.cuda.synchronize(eng.device)
    t0 = time.perf_counter()
    c1 = eng.decode_u16_chunk(int(c0[-1]))
    c2 = eng.decode_u16_chunk(int(c1[-1]))
    torch.cuda.synchronize(eng.device)
    dt = time.perf_counter() - t0
    n_tok = len(c1) + len(c2)
    return {
        "tok_s": round(n_tok / max(dt, 1e-9), 2),
        "ms_tok": round((dt * 1000.0) / max(1, n_tok), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Nanbeige4.3-3B T=4 Cross-Loop Lockstep Tree")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--bridge-path", type=str, default=DEFAULT_BRIDGE_PATH)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--out", type=str, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    print(
        f"=== Track 4 Wave 4 Benchmark (Nanbeige4.3-3B T=4 Lockstep Tree, EXACT=True) | "
        f"max_ctx={args.max_ctx} | max_new={args.max_new} ===",
        flush=True,
    )

    # Single load: Full Exact Q4_1 LM head (`use_c2f=False`), share_quest_across_loops=True -> <= 9.00 GiB @ 128K!
    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        verbose=True,
    )
    eng.capture_cudagraphs(u_steps=16)

    ls = NanbeigeLockstepTreeEngine(eng, bridge_path=args.bridge_path, verbose=True)
    ls.capture_graphs()

    vram_alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
    vram_res_gib = torch.cuda.memory_reserved(eng.device) / (1024 ** 3)
    print(f"[VRAM] Allocated = {vram_alloc_gib:.3f} GiB | Reserved = {vram_res_gib:.3f} GiB", flush=True)

    # 1. Wave 1 U=16 vs T=4 Lockstep Tree on Prose / Code / Math (64 tokens each)
    prompt_results: Dict[str, Any] = {}
    total_hits = 0
    total_trans = 0
    all_exact = True

    for label, prompt in BENCH_PROMPTS:
        print(f"\n--- Prompt [{label}]: {prompt!r} ---", flush=True)
        p_ids = eng.format_prompt(prompt)
        w1 = eng.generate_u16(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids)
        w4 = ls.generate_lockstep(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids, stop_on_eos=True)

        w1_ids = w1["generated_ids"]
        w4_ids = w4["generated_ids"]
        n_cmp = min(len(w1_ids), len(w4_ids))
        n_exact = sum(1 for a, b in zip(w1_ids[:n_cmp], w4_ids[:n_cmp]) if a == b)
        exact_match = (w1_ids == w4_ids)
        if not exact_match:
            all_exact = False

        speedup = w4["tok_s"] / max(w1["tok_s"], 1e-9)
        total_hits += int(w4["hits"])
        total_trans += int(w4["hits"] + w4["misses"])

        print(
            f"  [Wave 1 U=16   ] {w1['tok_s']:6.2f} tok/s ({w1['ms_tok']:6.2f} ms/tok) | n_tok={len(w1_ids)}",
            flush=True,
        )
        print(
            f"  [Lockstep T=4  ] {w4['tok_s']:6.2f} tok/s ({w4['ms_tok']:6.2f} ms/tok) | "
            f"EXACT={exact_match} ({n_exact}/{len(w1_ids)}) | "
            f"top3_hit={w4['hit_pct']:5.1f}% (top1={w4['top1_pct']:5.1f}%) | speedup={speedup:.2f}x",
            flush=True,
        )
        print(f"  [Lockstep Text ] {w4['generated_text']}", flush=True)

        prompt_results[label] = {
            "wave1_u16": {k: v for k, v in w1.items() if k != "generated_ids"},
            "lockstep_t4": {
                **{k: v for k, v in w4.items() if k != "generated_ids"},
                "exact_match": exact_match,
                "exact_token_matches": n_exact,
                "expected_tokens": len(w1_ids),
                "speedup_vs_wave1": round(speedup, 3),
            },
        }

    avg_hit_rate = total_hits / max(1, total_trans)
    print(
        f"\n[Summary] ALL_EXACT={all_exact} | Real Avg Top-3 Hit Rate = {100.0 * avg_hit_rate:.2f}% "
        f"({total_hits}/{total_trans})",
        flush=True,
    )

    # 2. Multi-Context Sweep (512 -> 128K)
    sweep_results: List[Dict[str, Any]] = []
    if not args.skip_sweep:
        print(f"\n=== Multi-Context B=1 Sweep (512 -> 128K, avg_hit={100.0 * avg_hit_rate:.1f}%) ===", flush=True)
        print(
            f"{'Context':>10} | {'W1 tok/s':>9} | {'ms_hit':>7} | {'ms_miss':>7} | "
            f"{'Eff tok/s':>9} | {'100%Hit':>8} | {'Speedup':>7}",
            flush=True,
        )
        print("-" * 76, flush=True)
        for ctx in CONTEXT_SWEEP:
            w1_ctx = _bench_wave1_u16_context(eng, ctx)
            ls_ctx = ls.bench_context_latencies(ctx, avg_hit_rate=avg_hit_rate, warmup_steps=4, bench_steps=24)
            sp = ls_ctx["tok_s_effective"] / max(w1_ctx["tok_s"], 1e-9)
            row = {
                "ctx": int(ctx),
                "wave1_u16_tok_s": w1_ctx["tok_s"],
                "wave1_u16_ms_tok": w1_ctx["ms_tok"],
                **ls_ctx,
                "speedup_effective": round(sp, 3),
            }
            sweep_results.append(row)
            print(
                f"{ctx:>10d} | {w1_ctx['tok_s']:>9.2f} | {ls_ctx['ms_hit']:>7.2f} | "
                f"{ls_ctx['ms_miss_total']:>7.2f} | {ls_ctx['tok_s_effective']:>9.2f} | "
                f"{ls_ctx['tok_s_100pct_hit']:>8.2f} | {sp:>6.2f}x",
                flush=True,
            )

    payload = {
        "max_ctx": args.max_ctx,
        "max_new": args.max_new,
        "bridge_path": args.bridge_path,
        "all_exact": all_exact,
        "avg_top3_hit_rate": round(avg_hit_rate, 4),
        "vram_allocated_gib": round(vram_alloc_gib, 3),
        "vram_reserved_gib": round(vram_res_gib, 3),
        "prompts": prompt_results,
        "context_sweep": sweep_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out} | ALL_EXACT={all_exact}", flush=True)


if __name__ == "__main__":
    main()
