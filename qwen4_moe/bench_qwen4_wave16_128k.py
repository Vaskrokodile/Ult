"""Wave 16 Benchmark: Native `blk.40` `K=2 (M=3)` MTP + GPU-Coalesced `M=3` MoE (Cold-Tail Prune
`tau=0.14`) on Wave 14 2-Graph Zero-Sync (`output.weight` IN VRAM + `C2F-128`, `<= 9.60 GiB` @ `128K`).

Single-load session (`max_ctx=131072`):
  1. Loads `output.weight` IN VRAM + `C2F-128` + `blk.40` (`128/256` VRAM-only drafter, `0` PCIe misses)
     + `6.70 GB` uniform in-place Zipf trunk experts (`preserve_layer_capacities=True` + `empty_cache()`).
  2. Captures Wave 14 2-Graph Zero-Split + Wave 16 `K=2, M=3` MTP Graphs (both `C2F-128` & `Full Q5_K`).
  3. Evaluates Prose + Code (`128` tokens):
     - Prints FULL VERBATIM outputs
     - Reports `EXACT` / prefix parity vs Wave 14 non-speculative, real `alpha`, real `tau`, `U_avg`, `tok/s`, speedup
  4. Runs `512 -> 32K -> 64K -> 128K` context sweep using real measured `mean_real_tau`.
  5. Saves clean JSON to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave16_128k_results.json`.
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

from qwen4_wave16_mtp_2graph import Qwen4Wave16MTP2GraphEngine  # noqa: E402

RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave16_128k_results.json")

PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
]
CONTEXT_LENGTHS = [512, 32768, 65536, 131072]


def _prefix_match_len(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 16 K=2/M=3 Native blk.40 MTP on Wave 14 2-Graph @ 128K")
    p.add_argument("--budget-gb", type=float, default=6.70, help="Trunk VRAM expert budget (default 6.70 GB -> <= 9.60 GiB alloc / <= 9.65 GiB res)")
    p.add_argument("--mtp-vram-experts", type=int, default=128, help="blk.40 VRAM-only experts (default 128, drop_cold=True -> 0 PCIe stalls)")
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--keep-exact-top", type=int, default=1)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--sweep-cycles", type=int, default=16)
    p.add_argument("--modes", type=str, default="c2f,full", help="Comma-separated modes: c2f,full")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    modes_req = [m.strip().lower() for m in args.modes.split(",") if m.strip()]

    print(
        f"=== Qwen4-35B-A3B WAVE 16 (K={args.K}/M={args.K + 1} blk.40 MTP on Wave 14 2-Graph @ 128K) ===\n"
        f"  budget_gb={args.budget_gb} | mtp_vram_experts={args.mtp_vram_experts} | max_ctx={args.max_ctx} | "
        f"cold_prune_tau={args.cold_prune_tau} | max_new={args.max_new} | modes={modes_req}",
        flush=True,
    )

    w16 = Qwen4Wave16MTP2GraphEngine(
        vram_expert_budget_gb=args.budget_gb,
        mtp_vram_experts=args.mtp_vram_experts,
        max_ctx=args.max_ctx,
        K=args.K,
        cold_prune_tau=args.cold_prune_tau,
        keep_exact_top=args.keep_exact_top,
        qsa_top_k=2048,
        verbose=True,
    )
    cap_stats = w16.capture_all_graphs(capture_c2f=("c2f" in modes_req))
    mem = w16.vram_report()
    print(
        f"\n[Memory After Capture] VRAM alloc={mem['vram_allocated_gb']:.3f} GiB (<=9.60: {mem['vram_within_9_60_gb']}) | "
        f"VRAM res={mem['vram_reserved_gb']:.3f} GiB (<=9.65: {mem['vram_within_9_65_reserved']}) | "
        f"PinnedRAM={mem['pinned_ram_gb']:.3f} GiB | "
        f"TrunkVRAMExperts={w16.engine.loader.n_vram_experts_per_layer}/256 | "
        f"MTPVRAMExperts={args.mtp_vram_experts}/256",
        flush=True,
    )

    mode_results: Dict[str, Any] = {}
    for mode_key in modes_req:
        use_c2f = (mode_key == "c2f")
        if use_c2f and w16.engine._c2f_head is None:
            print("[WARN] Skipping C2F-128 mode (artifact not loaded).", flush=True)
            continue
        mode_name = "Wave16_MTP_M3_C2F128" if use_c2f else "Wave16_MTP_M3_FullQ5K"
        base_name = "Wave14_Base_C2F128" if use_c2f else "Wave14_Base_FullQ5K"

        print(
            f"\n==========================================================================\n"
            f"  MODE: {mode_name} vs {base_name} (K={args.K}, M={w16.M}, tau_cold={args.cold_prune_tau})\n"
            f"==========================================================================",
            flush=True,
        )

        # Warmup 1 short pass so SSD Engram & GPU clocks are warm
        _ = w16.generate_wave16("Hello", max_new_tokens=8, use_c2f=use_c2f)

        parity_rows: List[Dict[str, Any]] = []
        real_tokens: List[int] = []
        measured_taus: List[float] = []

        for label, prompt in PROMPTS:
            ref = w16.engine.generate_zero_split(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
            got = w16.generate_wave16(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)

            ref_ids = list(ref["generated_ids"])
            got_ids = list(got["generated_ids"])
            exact_match = (ref_ids == got_ids)
            n_match = sum(1 for a, b in zip(ref_ids, got_ids) if a == b)
            prefix_match = _prefix_match_len(ref_ids, got_ids)
            speedup = got["tok_s"] / max(ref["tok_s"], 1e-6)

            print(
                f"\n  [{mode_name} | {label}] EXACT={exact_match} (match={n_match}/{len(ref_ids)}, prefix={prefix_match}) | "
                f"{base_name}={ref['tok_s']:.2f} tok/s ({ref['ms_tok']:.2f} ms) -> "
                f"{mode_name}={got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms) | "
                f"Speedup={speedup:.2f}x | alpha={got['alpha']:.3f} | tau={got['tau']:.2f} | "
                f"U_avg={got['u_avg']:.2f} ({got['dedup_ratio_vs_m1']:.2f}x M=1) | K_avg={got['k_avg']:.2f}",
                flush=True,
            )
            print(f"\n  [{mode_name} | {label} FULL VERBATIM OUTPUT ({got['generated_tokens']} tokens)]:\n{got['generated_text']}\n", flush=True)

            real_tokens.extend(got_ids)
            measured_taus.append(float(got["tau"]))
            parity_rows.append({
                "label": label,
                "exact_match": exact_match,
                "matched_tokens": n_match,
                "prefix_match": prefix_match,
                "total_tokens": len(ref_ids),
                "base_tok_s": ref["tok_s"],
                "base_ms_tok": ref["ms_tok"],
                "wave16_tok_s": got["tok_s"],
                "wave16_ms_tok": got["ms_tok"],
                "speedup": round(speedup, 3),
                "alpha": got["alpha"],
                "tau": got["tau"],
                "cycles": got["cycles"],
                "k_avg": got["k_avg"],
                "u_avg": got["u_avg"],
                "dedup_ratio_vs_m1": got["dedup_ratio_vs_m1"],
                "generated_text": got["generated_text"],
            })

        mean_real_tau = sum(measured_taus) / max(1, len(measured_taus))
        if len(real_tokens) < 4:
            real_tokens = [100, 200, 300, 400]
        n_pool = len(real_tokens)

        # Multi-Context Sweep (512 -> 32K -> 64K -> 128K)
        print(
            f"  [{mode_name}] Multi-Context Sweep (512 -> 32K -> 64K -> 128K, "
            f"{args.sweep_cycles} cycles, real mean tau={mean_real_tau:.3f}):",
            flush=True,
        )
        print(f"    {'Context':>8s} | {'ms/cycle':>10s} | {'eff ms/tok':>10s} | {'eff tok/s':>10s} | {'U_avg':>7s} | {'VRAM (GiB)':>10s}")
        print("    " + "-" * 70)

        sweep_rows: List[Dict[str, Any]] = []
        n_acc_sim = max(0, min(args.K, int(round(mean_real_tau)) - 1))
        committed_sim = n_acc_sim + 1

        for ctx in CONTEXT_LENGTHS:
            if ctx > args.max_ctx:
                continue
            seed_len = min(ctx, w16.max_ctx - (args.sweep_cycles + 4) * w16.M - 8)
            w16.seed_kv_context(seed_len)
            h_seed = w16.engine._res_hc.clone()

            # 2 warmup cycles
            for w in range(2):
                tok_start = real_tokens[(w * w16.M) % n_pool]
                drafts = w16.mtp.drafter.draft_k_tokens(tok_start, h_seed, start_pos=w16.engine.cur_pos - 1, K=args.K, use_c2f=use_c2f)
                v_toks = [tok_start] + drafts
                s_pos = w16.engine.cur_pos
                _, h_m3 = w16.verify_m3_zero_malloc(v_toks, start_pos=s_pos, use_c2f=use_c2f)
                w16.mtp.rollback_to(accepted=committed_sim, start_pos=s_pos, verified_tokens=v_toks)
                w16.mtp.drafter.sync_after_commit(v_toks, h_m3, start_pos=s_pos, n_acc_drafts=n_acc_sim)
            torch.cuda.synchronize(w16.device)

            w16.mtp._d_unique_accum.zero_()
            t0 = time.perf_counter()
            for c in range(args.sweep_cycles):
                tok_start = real_tokens[((c + 2) * w16.M) % n_pool]
                drafts = w16.mtp.drafter.draft_k_tokens(tok_start, h_seed, start_pos=w16.engine.cur_pos - 1, K=args.K, use_c2f=use_c2f)
                v_toks = [tok_start] + drafts
                s_pos = w16.engine.cur_pos
                _, h_m3 = w16.verify_m3_zero_malloc(v_toks, start_pos=s_pos, use_c2f=use_c2f)
                w16.mtp.rollback_to(accepted=committed_sim, start_pos=s_pos, verified_tokens=v_toks)
                w16.mtp.drafter.sync_after_commit(v_toks, h_m3, start_pos=s_pos, n_acc_drafts=n_acc_sim)
            torch.cuda.synchronize(w16.device)
            dt = time.perf_counter() - t0

            ms_cycle = (dt * 1000.0) / args.sweep_cycles
            eff_ms_tok = ms_cycle / max(mean_real_tau, 1.0)
            eff_tok_s = 1000.0 / max(eff_ms_tok, 1e-6)
            u_avg_ctx = float(w16.mtp._d_unique_accum.item()) / float(args.sweep_cycles * w16.engine.n_layers)
            cur_vram = round(torch.cuda.memory_allocated(w16.device) / (1024 ** 3), 3)
            print(
                f"    {ctx:>8d} | {ms_cycle:>10.2f} | {eff_ms_tok:>10.2f} | {eff_tok_s:>10.2f} | {u_avg_ctx:>7.2f} | {cur_vram:>10.3f}",
                flush=True,
            )
            sweep_rows.append({
                "ctx": ctx,
                "seed_len": seed_len,
                "cycles": args.sweep_cycles,
                "ms_cycle": round(ms_cycle, 2),
                "mean_real_tau": round(mean_real_tau, 3),
                "eff_ms_tok": round(eff_ms_tok, 2),
                "eff_tok_s": round(eff_tok_s, 2),
                "u_avg": round(u_avg_ctx, 2),
                "vram_gb": cur_vram,
            })

        mode_results[mode_name] = {
            "use_c2f": use_c2f,
            "mean_real_tau": round(mean_real_tau, 3),
            "parity_and_generations": parity_rows,
            "context_sweep": sweep_rows,
        }

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "budget_gb": args.budget_gb,
        "mtp_vram_experts": args.mtp_vram_experts,
        "trunk_vram_experts": w16.engine.loader.n_vram_experts_per_layer,
        "max_ctx": args.max_ctx,
        "K": args.K,
        "M": w16.M,
        "cold_prune_tau": args.cold_prune_tau,
        "keep_exact_top": args.keep_exact_top,
        "output_weight_in_vram": True,
        "freqs_file": w16.freqs_file,
        "load_time_s": round(w16.load_time_s, 2),
        "zipf_repack": w16.repack_stats,
        "memory": mem,
        "capture": cap_stats,
        "modes": mode_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    w16.close()


if __name__ == "__main__":
    main()
