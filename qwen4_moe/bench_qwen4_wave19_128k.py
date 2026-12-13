"""Wave 19 Final Boss Benchmark: `100` Native `UD-IQ2_S` + `86` `W2_G128` (`186/256` VRAM!)
+ `top6_mass=0.90` + `K=2 (M=3)` Native `blk.40` MTP (`64` VRAM-only drafter experts) @ `128K`!

Single-load session (`max_ctx=131072`, `VRAM <= 9.60 GiB`, `PinnedRAM ~ 2.9 GiB`):
  1. Loads Wave 19 (`output.weight` IN VRAM + `C2F-128` + `186/256` VRAM experts + `64/256` `blk.40` VRAM).
  2. Evaluates BOTH `C2F-128` and `Full Q5_K` on Prose + Code (`128` tokens):
     - Prints FULL VERBATIM outputs
     - Verifies `EXACT` / prefix parity vs Wave 18 non-speculative (`_w17_prefill`), real `alpha`, real `tau`,
       `u_nat_avg`, `w2_hits`, `K_avg`, `tok/s`, speedup!
  3. Runs `512 -> 32K -> 64K -> 128K` context sweep using real measured `mean_real_tau`.
  4. Saves clean JSON to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave19_128k_results.json`.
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
from qwen4_wave19_w2cold_mtp import Qwen4Wave19W2ColdMTPEngine  # noqa: E402

RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave19_128k_results.json")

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
    p = argparse.ArgumentParser(description="Wave 19 Final Boss: 186/256 VRAM W2_G128 + K=2/M=3 blk.40 MTP @ 128K")
    p.add_argument("--w2-bin", type=str, default=DEFAULT_OUT_BIN)
    p.add_argument("--budget-gb", type=float, default=4.18)
    p.add_argument("--n-w2", type=int, default=86, help="Tier-2 W2_G128 experts/layer (default 86 -> 186/256 in <= 9.60 GiB w/ MTP)")
    p.add_argument("--mtp-vram-experts", type=int, default=64, help="blk.40 VRAM-only experts (default 64, 0 PCIe stalls)")
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--top6-mass", type=float, default=0.90)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--sweep-cycles", type=int, default=16)
    p.add_argument("--modes", type=str, default="c2f,full")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    modes_req = [m.strip().lower() for m in args.modes.split(",") if m.strip()]

    print(
        f"=== Qwen4-35B-A3B WAVE 19 FINAL BOSS (100 Native + {args.n_w2} W2_G128 + K={args.K}/M={args.K + 1} MTP @ 128K) ===\n"
        f"  budget_gb={args.budget_gb} | n_w2={args.n_w2} | mtp_vram_experts={args.mtp_vram_experts} | "
        f"top6_mass={args.top6_mass} | tau_cold={args.cold_prune_tau} | modes={modes_req}",
        flush=True,
    )

    w19 = Qwen4Wave19W2ColdMTPEngine(
        w2_bin_path=args.w2_bin,
        vram_expert_budget_gb=args.budget_gb,
        n_w2_per_layer=args.n_w2,
        mtp_vram_experts=args.mtp_vram_experts,
        max_ctx=args.max_ctx,
        K=args.K,
        cold_prune_tau=args.cold_prune_tau,
        top6_mass=args.top6_mass,
        keep_exact_top=1,
        qsa_top_k=2048,
        verbose=True,
    )
    cap_stats = w19.capture_all_graphs(capture_c2f=("c2f" in modes_req))
    mem = w19.vram_report()
    print(
        f"\n[Memory After Capture] VRAM alloc={mem['vram_allocated_gb']:.3f} GiB (<=9.60: {mem['vram_within_9_60_gb']}) | "
        f"VRAM res={mem['vram_reserved_gb']:.3f} GiB (<=9.65: {mem['vram_within_9_65_reserved']}) | "
        f"PinnedRAM={mem['pinned_ram_gb']:.3f} GiB | "
        f"TrunkVRAM={w19.w2_tier_stats['total_vram_per_layer']:.1f}/256 | MTPVRAM={args.mtp_vram_experts}/256",
        flush=True,
    )

    mode_results: Dict[str, Any] = {}
    for mode_key in modes_req:
        use_c2f = (mode_key == "c2f")
        if use_c2f and w19.engine._c2f_head is None:
            continue
        mode_name = "Wave19_W2MTP_M3_C2F128" if use_c2f else "Wave19_W2MTP_M3_FullQ5K"

        print(
            f"\n==========================================================================\n"
            f"  MODE: {mode_name} (K={args.K}, M={w19.M}, top6_mass={args.top6_mass}, tau_cold={args.cold_prune_tau})\n"
            f"==========================================================================",
            flush=True,
        )

        # Warmup 1 short pass
        _ = w19.generate_wave19("Hello", max_new_tokens=8, use_c2f=use_c2f)

        parity_rows: List[Dict[str, Any]] = []
        real_tokens: List[int] = []
        measured_taus: List[float] = []

        for label, prompt in PROMPTS:
            ref = w19._w17_prefill.generate(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
            got = w19.generate_wave19(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)

            ref_ids = list(ref["generated_ids"])
            got_ids = list(got["generated_ids"])
            exact_match = (ref_ids == got_ids)
            n_match = sum(1 for a, b in zip(ref_ids, got_ids) if a == b)
            prefix_match = _prefix_match_len(ref_ids, got_ids)
            speedup = got["tok_s"] / max(ref["tok_s"], 1e-6)

            print(
                f"\n  [{mode_name} | {label}] EXACT={exact_match} (match={n_match}/{len(ref_ids)}, prefix={prefix_match}) | "
                f"Wave18_1tok={ref['tok_s']:.2f} tok/s ({ref['ms_tok']:.2f} ms) -> "
                f"{mode_name}={got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms) | "
                f"Speedup={speedup:.2f}x | alpha={got['alpha']:.3f} | tau={got['tau']:.2f} | "
                f"U_nat={got['u_nat_avg']:.2f} | W2/cycL={got['w2_hits_per_cycle_layer']:.2f} | K_avg={got['k_avg']:.2f}",
                flush=True,
            )
            print(
                f"\n  [{mode_name} | {label} FULL VERBATIM OUTPUT ({got['generated_tokens']} tokens)]:\n"
                f"{got['generated_text']}\n",
                flush=True,
            )

            real_tokens.extend(got_ids)
            measured_taus.append(float(got["tau"]))
            parity_rows.append({
                "label": label,
                "exact_match": exact_match,
                "matched_tokens": n_match,
                "prefix_match": prefix_match,
                "total_tokens": len(ref_ids),
                "wave18_tok_s": ref["tok_s"],
                "wave18_ms_tok": ref["ms_tok"],
                "wave19_tok_s": got["tok_s"],
                "wave19_ms_tok": got["ms_tok"],
                "speedup": round(speedup, 3),
                "alpha": got["alpha"],
                "tau": got["tau"],
                "cycles": got["cycles"],
                "k_avg": got["k_avg"],
                "u_nat_avg": got["u_nat_avg"],
                "w2_hits_per_cycle_layer": got["w2_hits_per_cycle_layer"],
                "generated_text": got["generated_text"],
            })

        mean_real_tau = sum(measured_taus) / max(1, len(measured_taus))
        if len(real_tokens) < 4:
            real_tokens = [100, 200, 300, 400]
        n_pool = len(real_tokens)

        print(
            f"  [{mode_name}] Multi-Context Sweep (512 -> 32K -> 64K -> 128K, "
            f"{args.sweep_cycles} cycles, real mean tau={mean_real_tau:.3f}):",
            flush=True,
        )
        print(f"    {'Context':>8s} | {'ms/cycle':>10s} | {'eff ms/tok':>10s} | {'eff tok/s':>10s} | {'U_nat':>7s} | {'VRAM (GiB)':>10s}")
        print("    " + "-" * 70)

        sweep_rows: List[Dict[str, Any]] = []
        n_acc_sim = max(0, min(args.K, int(round(mean_real_tau)) - 1))
        committed_sim = n_acc_sim + 1

        for ctx in CONTEXT_LENGTHS:
            if ctx > args.max_ctx:
                continue
            seed_len = min(ctx, w19.max_ctx - (args.sweep_cycles + 4) * w19.M - 8)
            w19.seed_kv_context(seed_len)
            h_seed = w19.engine._res_hc.clone()

            for w in range(2):
                tok_start = real_tokens[(w * w19.M) % n_pool]
                drafts = w19.mtp.drafter.draft_k_tokens(tok_start, h_seed, start_pos=w19.engine.cur_pos - 1, K=args.K, use_c2f=use_c2f)
                v_toks = [tok_start] + drafts
                s_pos = w19.engine.cur_pos
                _, h_m3 = w19.verify_m3_zero_malloc(v_toks, start_pos=s_pos, use_c2f=use_c2f)
                w19.mtp.rollback_to(accepted=committed_sim, start_pos=s_pos, verified_tokens=v_toks)
                w19.mtp.drafter.sync_after_commit(v_toks, h_m3, start_pos=s_pos, n_acc_drafts=n_acc_sim)
            torch.cuda.synchronize(w19.device)

            w19.mtp._d_unique_accum.zero_()
            t0 = time.perf_counter()
            for c in range(args.sweep_cycles):
                tok_start = real_tokens[((c + 2) * w19.M) % n_pool]
                drafts = w19.mtp.drafter.draft_k_tokens(tok_start, h_seed, start_pos=w19.engine.cur_pos - 1, K=args.K, use_c2f=use_c2f)
                v_toks = [tok_start] + drafts
                s_pos = w19.engine.cur_pos
                _, h_m3 = w19.verify_m3_zero_malloc(v_toks, start_pos=s_pos, use_c2f=use_c2f)
                w19.mtp.rollback_to(accepted=committed_sim, start_pos=s_pos, verified_tokens=v_toks)
                w19.mtp.drafter.sync_after_commit(v_toks, h_m3, start_pos=s_pos, n_acc_drafts=n_acc_sim)
            torch.cuda.synchronize(w19.device)
            dt = time.perf_counter() - t0

            ms_cycle = (dt * 1000.0) / args.sweep_cycles
            eff_ms_tok = ms_cycle / max(mean_real_tau, 1.0)
            eff_tok_s = 1000.0 / max(eff_ms_tok, 1e-6)
            u_nat_ctx = float(w19.mtp._d_unique_accum.item()) / float(args.sweep_cycles * w19.engine.n_layers)
            cur_vram = round(torch.cuda.memory_allocated(w19.device) / (1024 ** 3), 3)
            print(
                f"    {ctx:>8d} | {ms_cycle:>10.2f} | {eff_ms_tok:>10.2f} | {eff_tok_s:>10.2f} | {u_nat_ctx:>7.2f} | {cur_vram:>10.3f}",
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
                "u_nat_avg": round(u_nat_ctx, 2),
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
        "n_w2_per_layer": args.n_w2,
        "mtp_vram_experts": args.mtp_vram_experts,
        "max_ctx": args.max_ctx,
        "K": args.K,
        "M": w19.M,
        "top6_mass": args.top6_mass,
        "cold_prune_tau": args.cold_prune_tau,
        "w2_tier_stats": w19.w2_tier_stats,
        "memory": mem,
        "capture": cap_stats,
        "modes": mode_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    w19.close()


if __name__ == "__main__":
    main()
