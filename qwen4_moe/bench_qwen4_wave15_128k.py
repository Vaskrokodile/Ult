"""Wave 15 Benchmark: `output.weight` Pinned-RAM Swap under `C2F-128` + `7.42 GB` Global 40x256
Zipfian Knapsack Hot VRAM Experts (`<= 9.60 GiB` @ `128K`) + Pure 2-Graph Zero-Split CUDAGraph.

Single-load session (`max_ctx=131072`):
  1. Loads Wave 15 (`output_weight_on_pinned=True`, `vram_expert_budget_gb=7.42`, Global Knapsack).
  2. Probes exact `K=8` (`tau=0.0`) hidden states for `cos` fidelity verification.
  3. Captures Wave 15 Gold (`tau_cold=0.14`, ONLY 2 CUDAGraphs: `g_l0` + `g_l1_to_39_c2f`).
  4. Runs Prose + Code (`128` tokens, FULL verbatim text, `cos` vs Exact K=8, `K_avg`, `tok/s`).
  5. Runs `512 -> 32K -> 64K -> 128K` multi-context sweep.
  6. Saves clean JSON to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave15_128k_results.json`.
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

from qwen4_wave15_200exp_128k import Qwen4Wave15Engine  # noqa: E402

RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave15_128k_results.json")

PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
]
CONTEXT_LENGTHS = [512, 32768, 65536, 131072]


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 15 output.weight Pinned + 7.30 GB In-Place Zipf Experts @ 128K")
    p.add_argument("--budget-gb", type=float, default=7.30, help="Trunk VRAM expert budget (default 7.30 GB -> 175/256 uniform, VRAM res <= 9.65 GiB!)")
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--keep-exact-top", type=int, default=1)
    p.add_argument("--global-knapsack", action="store_true", help="Enable variable-capacity global knapsack (default: in-place uniform to prevent VRAM fragmentation)")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    print(
        f"=== Qwen4-35B-A3B WAVE 15 (output.weight Pinned + C2F-128 + In-Place Zipf Hot Experts @ 128K) ===\n"
        f"  budget_gb={args.budget_gb} | max_ctx={args.max_ctx} | cold_prune_tau={args.cold_prune_tau} | "
        f"global_knapsack={args.global_knapsack} | max_new={args.max_new}",
        flush=True,
    )

    w15 = Qwen4Wave15Engine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=args.max_ctx,
        cold_prune_tau=0.0,
        keep_exact_top=args.keep_exact_top,
        qsa_top_k=2048,
        global_knapsack=args.global_knapsack,
        verbose=True,
    )

    # 1. Probe Exact K=8 (tau=0.0) reference hidden states (also warms CUDA & SSD Engram caches!)
    w15.capture_graphs()
    ref_hiddens: Dict[str, torch.Tensor] = {}
    for label, prompt in PROMPTS:
        h_ref, _ = w15.probe_hidden(prompt)
        ref_hiddens[label] = h_ref

    # 2. Switch to Wave 15 Gold (tau_cold=0.14) & capture strictly 2 CUDAGraphs!
    w15.engine.cold_prune_tau = float(args.cold_prune_tau)
    cap_stats = w15.capture_graphs()
    mem = w15.vram_report()
    print(
        f"\n[Memory After Capture] VRAM alloc={mem['vram_allocated_gb']:.3f} GiB "
        f"(<=9.60: {mem['vram_within_9_60_gb']}, <=9.65: {mem['vram_within_9_65_gb']}) | "
        f"VRAM res={mem['vram_reserved_gb']:.3f} GiB | PinnedRAM={mem['pinned_ram_gb']:.3f} GiB | "
        f"Graphs={cap_stats['n_graphs']} | "
        f"Experts={w15.expert_placement['mean_vram_experts_per_layer']:.1f}/256 "
        f"(hit_rate={w15.expert_placement['projected_hit_rate']*100:.2f}%)",
        flush=True,
    )

    # 3. Prose + Code 128-token Real Generation + Hidden-State Cosine vs Exact K=8
    print(
        f"\n==========================================================================\n"
        f"  WAVE 15 PROSE + CODE ({args.max_new} tokens, tau_cold={args.cold_prune_tau}, C2F-128)\n"
        f"==========================================================================",
        flush=True,
    )
    prompt_rows: List[Dict[str, Any]] = []
    real_pool: List[int] = []

    for label, prompt in PROMPTS:
        h_cur, _ = w15.probe_hidden(prompt)
        cos_val = round(float(F.cosine_similarity(h_cur.unsqueeze(0), ref_hiddens[label].unsqueeze(0)).item()), 6)

        got = w15.generate(prompt, max_new_tokens=args.max_new)
        real_pool.extend(got["generated_ids"])

        print(
            f"\n  [Wave15 | {label}] {got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms/tok) | "
            f"cos_vs_K8={cos_val:.6f} | K_avg={got['k_avg']:.2f} | VRAM={got['vram_gb']:.3f} GiB",
            flush=True,
        )
        print(f"\n  [Wave15 | {label} FULL VERBATIM OUTPUT ({got['generated_tokens']} tokens)]:\n{got['generated_text']}\n", flush=True)

        prompt_rows.append({
            "label": label,
            "tok_s": got["tok_s"],
            "ms_tok": got["ms_tok"],
            "cos_vs_exact_k8": cos_val,
            "k_avg": got["k_avg"],
            "generated_tokens": got["generated_tokens"],
            "generated_text": got["generated_text"],
        })

    # 4. Multi-Context Sweep (512 -> 32K -> 64K -> 128K)
    if not real_pool:
        real_pool = [100, 200, 300]
    n_pool = len(real_pool)
    ctx_sweep: List[Dict[str, Any]] = []

    print("  [Wave15] Multi-Context Sweep (512 -> 32K -> 64K -> 128K):", flush=True)
    print(f"    {'Context':>8s} | {'tok/s':>10s} | {'ms/tok':>10s} | {'K_avg':>7s} | {'VRAM (GiB)':>10s}")
    print("    " + "-" * 58)

    for ctx in CONTEXT_LENGTHS:
        seed_len = min(ctx, w15.max_ctx - 40)
        w15.seed_kv_context(seed_len)
        for w in range(4):
            w15.decode_step(real_pool[w % n_pool])
        torch.cuda.synchronize(w15.device)

        w15.engine._d_k_accum.zero_()
        t0 = time.perf_counter()
        for m in range(32):
            w15.decode_step(real_pool[(4 + m) % n_pool])
        torch.cuda.synchronize(w15.device)
        dt = time.perf_counter() - t0

        ms_tok = round((dt * 1000.0) / 32.0, 2)
        tok_s = round(32.0 / max(dt, 1e-9), 2)
        k_avg_ctx = (
            round(float(w15.engine._d_k_accum.item()) / float(32 * w15.engine.n_layers), 2)
            if args.cold_prune_tau > 0.0
            else float(w15.engine.top_k)
        )
        cur_vram = round(torch.cuda.memory_allocated(w15.device) / (1024 ** 3), 3)
        print(f"    {ctx:>8d} | {tok_s:>10.2f} | {ms_tok:>10.2f} | {k_avg_ctx:>7.2f} | {cur_vram:>10.3f}", flush=True)
        ctx_sweep.append({
            "ctx": ctx,
            "tok_s": tok_s,
            "ms_tok": ms_tok,
            "k_avg": k_avg_ctx,
            "vram_gb": cur_vram,
        })

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "budget_gb": args.budget_gb,
        "max_ctx": args.max_ctx,
        "cold_prune_tau": args.cold_prune_tau,
        "keep_exact_top": args.keep_exact_top,
        "output_weight_on_pinned": True,
        "use_c2f_lm_head": True,
        "freqs_file": w15.freqs_file,
        "load_time_s": round(w15.load_time_s, 2),
        "expert_placement": w15.expert_placement,
        "memory": mem,
        "capture": cap_stats,
        "prompts": prompt_rows,
        "ctx_sweep": ctx_sweep,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    w15.close()


if __name__ == "__main__":
    main()
