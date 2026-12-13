"""Wave 17 Benchmark (Moonshot #3): `100` Native `UD-IQ2_S` + `94-96` `W2_G128` (`194-196/256`
VRAM Experts = `>99.4%` Hit Rate!) on Pure 2-Graph Zero-Sync @ `131,072` (`128K`) Context (`<= 9.55 GiB`!).

Single-load session (`max_ctx=131072`):
  1. Loads `100` hottest native `UD-IQ2_S` experts/layer (`4.18 GB`) + `94` `W2_G128` experts/layer
     from `E:\\models\\Qwen4-35B-A3B-UD-IQ2_S\\cold_experts_w2.bin` (`~2.92 GB`), keeping `output.weight`
     IN VRAM + `C2F-128` + `128K` INT4 KV (`<= 9.55 GiB` total!).
  2. Captures strictly 2-Graph Zero-Split CUDAGraphs (`Full Q5_K` & `C2F-128`).
  3. Evaluates Prose + Code (`128` tokens, FULL verbatim text, `K_avg`, `w2_hits_per_layer`, `tok/s`).
  4. Runs `512 -> 32K -> 64K -> 128K` multi-context sweep for BOTH `Full Q5_K` and `C2F-128`.
  5. Saves clean JSON to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave17_128k_results.json`.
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

from quant_cold_experts_w2 import DEFAULT_OUT_BIN  # noqa: E402
from qwen4_wave17_w2cold_2graph import Qwen4Wave17W2ColdEngine  # noqa: E402

RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave17_128k_results.json")

PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
]
CONTEXT_LENGTHS = [512, 32768, 65536, 131072]


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 17 Mixed-Precision 100 Native + 94 W2_G128 (194/256 VRAM) @ 128K")
    p.add_argument("--w2-bin", type=str, default=DEFAULT_OUT_BIN)
    p.add_argument("--budget-gb", type=float, default=4.18, help="Native UD-IQ2_S VRAM budget (default 4.18 GB -> 100/256)")
    p.add_argument("--n-w2", type=int, default=94, help="W2_G128 experts/layer in VRAM (default 94 -> 194/256 in <= 9.55 GiB)")
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--keep-exact-top", type=int, default=1)
    p.add_argument("--modes", type=str, default="full,c2f")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    modes_req = [m.strip().lower() for m in args.modes.split(",") if m.strip()]

    print(
        f"=== Qwen4-35B-A3B WAVE 17 (100 Native + {args.n_w2} W2_G128 = {100 + args.n_w2}/256 VRAM @ 128K) ===\n"
        f"  budget_gb={args.budget_gb} | n_w2={args.n_w2} | max_ctx={args.max_ctx} | "
        f"cold_prune_tau={args.cold_prune_tau} | modes={modes_req}",
        flush=True,
    )

    w17 = Qwen4Wave17W2ColdEngine(
        w2_bin_path=args.w2_bin,
        vram_expert_budget_gb=args.budget_gb,
        n_w2_per_layer=args.n_w2,
        max_ctx=args.max_ctx,
        cold_prune_tau=args.cold_prune_tau,
        keep_exact_top=args.keep_exact_top,
        qsa_top_k=2048,
        verbose=True,
    )
    cap_stats = w17.capture_graphs(capture_c2f=("c2f" in modes_req))
    mem = w17.vram_report()
    print(
        f"\n[Memory After Capture] VRAM alloc={mem['vram_allocated_gb']:.3f} GiB "
        f"(<=9.55: {mem['vram_within_9_55_gb']}, <=9.65: {mem['vram_within_9_65_gb']}) | "
        f"VRAM res={mem['vram_reserved_gb']:.3f} GiB | PinnedRAM={mem['pinned_ram_gb']:.3f} GiB | "
        f"Experts={w17.w2_tier_stats['total_vram_per_layer']:.1f}/256 IN VRAM",
        flush=True,
    )

    mode_results: Dict[str, Any] = {}
    for mode_key in modes_req:
        use_c2f = (mode_key == "c2f")
        if use_c2f and w17.engine._c2f_head is None:
            print("[WARN] Skipping C2F-128 mode (artifact not loaded).", flush=True)
            continue
        mode_name = "Wave17_W2Cold_C2F128" if use_c2f else "Wave17_W2Cold_FullQ5K"

        print(
            f"\n==========================================================================\n"
            f"  MODE: {mode_name} | tau_cold={args.cold_prune_tau} | {w17.w2_tier_stats['total_vram_per_layer']:.1f}/256 VRAM\n"
            f"==========================================================================",
            flush=True,
        )

        # Warmup 1 short pass
        _ = w17.generate("Hello", max_new_tokens=8, use_c2f=use_c2f)

        prompt_rows: List[Dict[str, Any]] = []
        real_pool: List[int] = []
        for label, prompt in PROMPTS:
            got = w17.generate(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
            real_pool.extend(got["generated_ids"])

            print(
                f"\n  [{mode_name} | {label}] {got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms/tok) | "
                f"K_avg={got['k_avg']:.2f} | W2_hits/L={got['w2_hits_per_layer']:.2f} | VRAM={got['vram_gb']:.3f} GiB",
                flush=True,
            )
            print(f"\n  [{mode_name} | {label} FULL VERBATIM OUTPUT ({got['generated_tokens']} tokens)]:\n{got['generated_text']}\n", flush=True)

            prompt_rows.append({
                "label": label,
                "tok_s": got["tok_s"],
                "ms_tok": got["ms_tok"],
                "k_avg": got["k_avg"],
                "w2_hits_per_layer": got["w2_hits_per_layer"],
                "generated_tokens": got["generated_tokens"],
                "generated_text": got["generated_text"],
            })

        if not real_pool:
            real_pool = [100, 200, 300]
        n_pool = len(real_pool)
        ctx_sweep: List[Dict[str, Any]] = []

        print(f"  [{mode_name}] Multi-Context Sweep (512 -> 32K -> 64K -> 128K):", flush=True)
        print(f"    {'Context':>8s} | {'tok/s':>10s} | {'ms/tok':>10s} | {'K_avg':>7s} | {'W2/L':>6s} | {'VRAM (GiB)':>10s}")
        print("    " + "-" * 65)

        for ctx in CONTEXT_LENGTHS:
            seed_len = min(ctx, w17.max_ctx - 40)
            w17.seed_kv_context(seed_len)
            for w in range(4):
                w17.decode_step(real_pool[w % n_pool], use_c2f=use_c2f)
            torch.cuda.synchronize(w17.device)

            w17.engine._d_k_accum.zero_()
            w17._d_w2_hits_accum.zero_()
            t0 = time.perf_counter()
            for m in range(32):
                w17.decode_step(real_pool[(4 + m) % n_pool], use_c2f=use_c2f)
            torch.cuda.synchronize(w17.device)
            dt = time.perf_counter() - t0

            ms_tok = round((dt * 1000.0) / 32.0, 2)
            tok_s = round(32.0 / max(dt, 1e-9), 2)
            k_avg_ctx = (
                round(float(w17.engine._d_k_accum.item()) / float(32 * w17.engine.n_layers), 2)
                if args.cold_prune_tau > 0.0
                else float(w17.engine.top_k)
            )
            w2_l = round(float(w17._d_w2_hits_accum.item()) / float(32 * w17.engine.n_layers), 2)
            cur_vram = round(torch.cuda.memory_allocated(w17.device) / (1024 ** 3), 3)
            print(f"    {ctx:>8d} | {tok_s:>10.2f} | {ms_tok:>10.2f} | {k_avg_ctx:>7.2f} | {w2_l:>6.2f} | {cur_vram:>10.3f}", flush=True)
            ctx_sweep.append({
                "ctx": ctx,
                "tok_s": tok_s,
                "ms_tok": ms_tok,
                "k_avg": k_avg_ctx,
                "w2_hits_per_layer": w2_l,
                "vram_gb": cur_vram,
            })

        mode_results[mode_name] = {
            "use_c2f": use_c2f,
            "prompts": prompt_rows,
            "ctx_sweep": ctx_sweep,
        }

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "budget_gb": args.budget_gb,
        "n_w2_per_layer": args.n_w2,
        "max_ctx": args.max_ctx,
        "cold_prune_tau": args.cold_prune_tau,
        "output_weight_in_vram": True,
        "freqs_file": w17.freqs_file,
        "load_time_s": round(w17.load_time_s, 2),
        "w2_tier_stats": w17.w2_tier_stats,
        "memory": mem,
        "capture": cap_stats,
        "modes": mode_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    w17.close()


if __name__ == "__main__":
    main()
