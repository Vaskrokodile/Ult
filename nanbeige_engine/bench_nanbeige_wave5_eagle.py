"""Track 4 Wave 5 Crown-Jewel Benchmark: `Nanbeige-EAGLE` (`K=3` Draft + `M=4` 1-Read Exact
Wave 4 Turbo 44-Layer Verifier + Suffix Matcher, `EXACT=True`) vs Wave 4 Turbo `U=16`
for `Nanbeige/Nanbeige4.3-3B` across `512 -> 128K` context on RTX 3060 (12 GB).

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave5_eagle.py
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
from nanbeige_eagle_spec import DEFAULT_EAGLE_CKPT_PATH, NanbeigeEagleSpecEngine  # noqa: E402

DEFAULT_RESULTS_PATH = os.path.join(_THIS_DIR, "wave5_eagle_results.json")
BASE_JSON_PATH = os.path.join(_THIS_DIR, "base_nanbeige_results.json")
CONTEXT_SWEEP = [512, 4096, 16384, 32768, 65536, 131072]

BENCH_PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]


def _load_bf16_baseline_tok_s() -> float:
    if os.path.isfile(BASE_JSON_PATH):
        try:
            with open(BASE_JSON_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            vals = [float(v["tok_s"]) for v in data.get("prompts", {}).values() if "tok_s" in v]
            if vals:
                return sum(vals) / len(vals)
        except Exception:
            pass
    return 0.0


def _bench_w4_u16_context(eng: NanbeigeEngine, target_ctx: int) -> Dict[str, Any]:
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
    parser = argparse.ArgumentParser(description="Benchmark Nanbeige4.3-3B Wave 5 EAGLE Speculative Engine")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--eagle-ckpt", type=str, default=DEFAULT_EAGLE_CKPT_PATH)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--no-suffix", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--out", type=str, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    bf16_tok_s = _load_bf16_baseline_tok_s()
    print(
        f"=== Track 4 Wave 5 Crown-Jewel Benchmark (Nanbeige-EAGLE K=3, M=4, EXACT=True) | "
        f"max_ctx={args.max_ctx} | suffix={not args.no_suffix} | max_new={args.max_new} ===",
        flush=True,
    )

    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        use_wave4_turbo=True,
        verbose=True,
    )
    eng.capture_cudagraphs(u_steps=16)

    eagle = NanbeigeEagleSpecEngine(
        eng,
        eagle_ckpt=args.eagle_ckpt,
        K=3,
        use_suffix=not args.no_suffix,
        verbose=True,
    )
    eagle.capture_graphs()

    vram_alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
    vram_res_gib = torch.cuda.memory_reserved(eng.device) / (1024 ** 3)
    print(f"[VRAM] Allocated = {vram_alloc_gib:.3f} GiB | Reserved = {vram_res_gib:.3f} GiB", flush=True)

    # 1. Wave 4 Turbo U=16 vs Wave 5 Nanbeige-EAGLE on Prose / Code / Math (64 tokens each)
    prompt_results: Dict[str, Any] = {}
    all_exact = True
    tau_list: List[float] = []
    alpha_list: List[float] = []

    for label, prompt in BENCH_PROMPTS:
        print(f"\n--- Prompt [{label}]: {prompt!r} ---", flush=True)
        p_ids = eng.format_prompt(prompt)
        w4 = eng.generate_u16(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids)
        w5 = eagle.generate_eagle(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids, stop_on_eos=True)

        w4_ids = w4["generated_ids"]
        w5_ids = w5["generated_ids"]
        n_cmp = min(len(w4_ids), len(w5_ids))
        n_exact = sum(1 for a, b in zip(w4_ids[:n_cmp], w5_ids[:n_cmp]) if a == b)
        exact_match = (w4_ids == w5_ids)
        if not exact_match:
            all_exact = False

        sp_w4 = w5["tok_s"] / max(w4["tok_s"], 1e-9)
        sp_bf16 = (w5["tok_s"] / bf16_tok_s) if bf16_tok_s > 0 else 0.0
        tau_list.append(float(w5["tau"]))
        alpha_list.append(float(w5["alpha"]))

        bf16_str = f" | vs_BF16={sp_bf16:.2f}x" if sp_bf16 > 0 else ""
        print(
            f"  [Wave 4 Turbo U=16] {w4['tok_s']:6.2f} tok/s ({w4['ms_tok']:5.2f} ms/tok) | n_tok={len(w4_ids)}",
            flush=True,
        )
        print(
            f"  [Wave 5 EAGLE M=4 ] {w5['tok_s']:6.2f} tok/s ({w5['ms_tok']:5.2f} ms/tok) | "
            f"EXACT={exact_match} ({n_exact}/{len(w4_ids)}) | "
            f"alpha={w5['alpha']:.3f} | tau={w5['tau']:.2f} | suffix={w5['suffix_cycles']}/{w5['cycles']} | "
            f"vs_W4={sp_w4:.2f}x{bf16_str}",
            flush=True,
        )
        print(f"  [EAGLE Text       ] {w5['generated_text']}", flush=True)

        prompt_results[label] = {
            "wave4_u16": {k: v for k, v in w4.items() if k != "generated_ids"},
            "wave5_eagle": {
                **{k: v for k, v in w5.items() if k != "generated_ids"},
                "exact_match": exact_match,
                "exact_token_matches": n_exact,
                "expected_tokens": len(w4_ids),
                "speedup_vs_wave4": round(sp_w4, 3),
                "speedup_vs_bf16": round(sp_bf16, 3) if sp_bf16 > 0 else None,
            },
        }

    tau_avg = sum(tau_list) / max(1, len(tau_list))
    alpha_avg = sum(alpha_list) / max(1, len(alpha_list))
    print(
        f"\n[Summary] ALL_EXACT={all_exact} | Avg alpha={alpha_avg:.3f} | Avg tau={tau_avg:.2f}",
        flush=True,
    )

    # 2. Multi-Context Sweep (512 -> 128K)
    sweep_results: List[Dict[str, Any]] = []
    if not args.skip_sweep:
        print(f"\n=== Multi-Context B=1 Sweep (Wave 5 EAGLE M=4, tau_avg={tau_avg:.2f}) ===", flush=True)
        print(
            f"{'Context':>10} | {'W4 tok/s':>9} | {'ms_dft':>7} | {'ms_ver':>7} | "
            f"{'Eff tok/s':>9} | {'vs W4':>7}",
            flush=True,
        )
        print("-" * 64, flush=True)
        for ctx in CONTEXT_SWEEP:
            w4_c = _bench_w4_u16_context(eng, ctx)
            w5_c = eagle.bench_context_latencies(ctx, tau_avg=tau_avg, warmup_iters=4, bench_iters=20)
            sp = w5_c["tok_s_effective"] / max(w4_c["tok_s"], 1e-9)
            row = {
                "ctx": int(ctx),
                "wave4_u16_tok_s": w4_c["tok_s"],
                "wave4_u16_ms_tok": w4_c["ms_tok"],
                **w5_c,
                "speedup_vs_wave4": round(sp, 3),
            }
            sweep_results.append(row)
            print(
                f"{ctx:>10d} | {w4_c['tok_s']:>9.2f} | {w5_c['ms_draft_k3']:>7.2f} | "
                f"{w5_c['ms_verify_m4']:>7.2f} | {w5_c['tok_s_effective']:>9.2f} | {sp:>6.2f}x",
                flush=True,
            )

    payload = {
        "max_ctx": args.max_ctx,
        "max_new": args.max_new,
        "eagle_ckpt": args.eagle_ckpt,
        "use_suffix": not args.no_suffix,
        "all_exact": all_exact,
        "avg_alpha": round(alpha_avg, 4),
        "avg_tau": round(tau_avg, 3),
        "bf16_ref_tok_s": round(bf16_tok_s, 2) if bf16_tok_s > 0 else None,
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
