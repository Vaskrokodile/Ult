"""Wave 12 Benchmark: Native `blk.40` MTP (`K=3`, `M=4`) + GPU-Coalesced `M=4` Expert Deduplication
on Wave 11D Gold (`-680` Native Fusions + 8-Domain Zipf + Cold-Tail Prune `tau=0.14` + `QSA 2048`
+ `128K` INT4 KV) for Qwen4-35B-A3B.

Single-load session (`max_ctx=131072`, VRAM <= 9.65 GiB):
  1. Loads Wave 11D Gold + native `blk.40` MTP (`256/256` experts in VRAM, `output.weight` IN VRAM).
  2. Applies 8-domain Zipfian repack (`expert_freqs_multidomain.pt`).
  3. Captures Wave 11D Gold 2-Graph Zero-Split + Wave 12 6-Graph MTP (`Full Q5_K` & `C2F-128`).
  4. Evaluates Prose + Code (`128` tokens) for BOTH `Full Q5_K` and `C2F-128`:
     - Prints FULL verbatim 128-token output
     - Verifies `EXACT` parity & prefix match vs Wave 11D Gold
     - Reports real `alpha`, real `tau`, `U_avg` (dedup ratio vs `M=1`), `K_avg`, `tok/s`, speedup
  5. Runs `512 -> 32K -> 64K -> 128K` context sweep for BOTH `Full Q5_K` and `C2F-128`.
  6. Saves results to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave12_mtp_results.json`.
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

from engine_qwen4 import Qwen4MoEEngine  # noqa: E402
from qwen4_wave12_mtp_128k import Qwen4Wave12MTPEngine  # noqa: E402

C2F_128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
MULTIDOMAIN_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_multidomain.pt")
FALLBACK_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")
RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave12_mtp_results.json")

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
    p = argparse.ArgumentParser(description="Wave 12 Native blk.40 MTP K=3/M=4 @ 128K Benchmark")
    p.add_argument("--budget-gb", type=float, default=6.60, help="Trunk VRAM expert budget (default 6.60 GB -> ~9.48 GiB total w/ 256/256 blk.40)")
    p.add_argument("--mtp-vram-experts", type=int, default=256, help="Number of blk.40 experts in VRAM (default 256 = 100% exact)")
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--keep-exact-top", type=int, default=1)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--sweep-cycles", type=int, default=16)
    p.add_argument("--modes", type=str, default="full,c2f", help="Comma-separated modes: full,c2f")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    modes_req = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    use_c2f_load = ("c2f" in modes_req) and os.path.exists(C2F_128_PATH)

    print(
        f"=== Qwen4-35B-A3B WAVE 12 NATIVE blk.40 MTP (K={args.K}/M={args.K + 1}) @ 128K BENCHMARK ===\n"
        f"  budget_gb={args.budget_gb} | mtp_vram_experts={args.mtp_vram_experts} | max_ctx={args.max_ctx} | "
        f"cold_prune_tau={args.cold_prune_tau} | max_new={args.max_new} | modes={modes_req}",
        flush=True,
    )

    t_load0 = time.perf_counter()
    engine = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=args.max_ctx,
        load_mtp=True,
        mtp_on_vram=True,
        mtp_vram_experts=args.mtp_vram_experts,
        drop_cold_mtp_experts=(args.mtp_vram_experts < 256),
        token_embd_on_cpu=True,
        output_weight_on_pinned=False,
        kv_mode="int4",
        use_dp4a=True,
        compress_hc_w4=True,
        compress_backbone_w4=False,
        use_wave8_ultra=True,
        use_wave10_fusions=True,
        vram_router_mode="exact",
        cold_prune_tau=args.cold_prune_tau,
        keep_exact_top=args.keep_exact_top,
        qsa_top_k=2048,
        use_c2f_lm_head=use_c2f_load,
        c2f_lm_head_path=C2F_128_PATH,
        verbose=True,
    )
    load_s = time.perf_counter() - t_load0

    # 1. Apply 8-domain Zipfian repack BEFORE graph capture!
    freqs_path = MULTIDOMAIN_FREQS_PT if os.path.exists(MULTIDOMAIN_FREQS_PT) else FALLBACK_FREQS_PT
    freqs = torch.load(freqs_path, map_location="cpu", weights_only=True)
    repack_stats = engine.apply_zipf_repack(freqs, preserve_layer_capacities=True)
    torch.cuda.empty_cache()
    print(f"[Zipfian Repack] Applied {os.path.basename(freqs_path)}: {repack_stats}", flush=True)

    # 2. Capture Wave 11D Gold 2-Graph Zero-Split + Wave 12 6-Graph MTP!
    zs_cap = engine.capture_zero_split_cuda_graphs(use_c2f=use_c2f_load)
    spec = Qwen4Wave12MTPEngine(engine, K=args.K, mtp_max_ctx=4096)
    mtp_cap = spec.capture_all_graphs(capture_c2f=use_c2f_load)

    vram_alloc_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
    vram_res_gb = torch.cuda.memory_reserved(engine.device) / (1024 ** 3)
    pinned_gb = engine.loader.stats["total_pinned_ram_mb"] / 1024.0
    vram_ok = vram_alloc_gb <= 9.65
    print(
        f"\n[Memory After Capture] VRAM alloc={vram_alloc_gb:.3f} GiB (<=9.65: {vram_ok}) | "
        f"VRAM res={vram_res_gb:.3f} GiB | PinnedRAM={pinned_gb:.3f} GiB | "
        f"TrunkVRAMExperts={engine.loader.n_vram_experts_per_layer}/256 | "
        f"MTPVRAMExperts={args.mtp_vram_experts}/256",
        flush=True,
    )

    mode_results: Dict[str, Any] = {}
    for mode_key in modes_req:
        if mode_key == "c2f" and not use_c2f_load:
            print("[WARN] Skipping C2F-128 mode (artifact not found).", flush=True)
            continue
        use_c2f = (mode_key == "c2f")
        mode_name = "Wave12_MTP_C2F128" if use_c2f else "Wave12_MTP_FullQ5K"
        base_name = "Wave11D_Gold_C2F128" if use_c2f else "Wave11D_Gold_FullQ5K"

        print(
            f"\n==========================================================================\n"
            f"  MODE: {mode_name} vs {base_name} (K={args.K}, M={args.K + 1}, tau_cold={args.cold_prune_tau})\n"
            f"==========================================================================",
            flush=True,
        )

        # A. Prose + Code 128-token Parity & Real Speed
        parity_rows: List[Dict[str, Any]] = []
        real_tokens: List[int] = []
        measured_taus: List[float] = []

        for label, prompt in PROMPTS:
            ref = engine.generate_zero_split(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
            got = spec.generate_speculative_wave12(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)

            ref_ids = list(ref["generated_ids"])
            got_ids = list(got["generated_ids"])
            exact_match = (ref_ids == got_ids)
            n_match = sum(1 for a, b in zip(ref_ids, got_ids) if a == b)
            prefix_match = _prefix_match_len(ref_ids, got_ids)
            speedup = got["tok_s"] / max(ref["tok_s"], 1e-6)

            print(
                f"\n  [{mode_name} | {label}] EXACT={exact_match} (match={n_match}/{len(ref_ids)}, prefix={prefix_match}) | "
                f"{base_name}={ref['tok_s']:.2f} tok/s ({ref['ms_tok']:.2f} ms/tok) -> "
                f"{mode_name}={got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms/tok) | "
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
                "wave11d_tok_s": ref["tok_s"],
                "wave11d_ms_tok": ref["ms_tok"],
                "wave12_tok_s": got["tok_s"],
                "wave12_ms_tok": got["ms_tok"],
                "speedup": round(speedup, 3),
                "alpha": got["alpha"],
                "tau": got["tau"],
                "cycles": got["cycles"],
                "k_avg": got["k_avg"],
                "u_avg": got["u_avg"],
                "dedup_ratio_vs_m1": got["dedup_ratio_vs_m1"],
                "generated_text": got["generated_text"],
                "ref_generated_text": ref["generated_text"],
            })

        mean_real_tau = sum(measured_taus) / max(1, len(measured_taus))
        if len(real_tokens) < 4:
            real_tokens = [100, 200, 300, 400]
        n_pool = len(real_tokens)

        # B. Multi-Context Sweep (512 -> 32K -> 64K -> 128K)
        print(
            f"\n  [{mode_name}] Multi-Context Sweep (512 -> 32K -> 64K -> 128K, "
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
            seed_len = min(ctx, engine.max_ctx - (args.sweep_cycles + 4) * spec.M - 8)
            spec.seed_kv_context(seed_len)
            h_seed = engine._res_hc.clone()

            # 2 warmup cycles
            for w in range(2):
                tok_start = real_tokens[(w * spec.M) % n_pool]
                drafts = spec.drafter.draft_k_tokens(tok_start, h_seed, start_pos=engine.cur_pos - 1, K=args.K, use_c2f=use_c2f)
                v_toks = [tok_start] + drafts
                s_pos = engine.cur_pos
                _, h_m4 = spec.verify_m4_graphed(v_toks, start_pos=s_pos, use_c2f=use_c2f)
                spec.rollback_to(accepted=committed_sim, start_pos=s_pos, verified_tokens=v_toks)
                spec.drafter.sync_after_commit(v_toks, h_m4, start_pos=s_pos, n_acc_drafts=n_acc_sim)
            torch.cuda.synchronize(engine.device)

            # Measured cycles
            spec._d_unique_accum.zero_()
            t0 = time.perf_counter()
            for c in range(args.sweep_cycles):
                tok_start = real_tokens[((c + 2) * spec.M) % n_pool]
                drafts = spec.drafter.draft_k_tokens(tok_start, h_seed, start_pos=engine.cur_pos - 1, K=args.K, use_c2f=use_c2f)
                v_toks = [tok_start] + drafts
                s_pos = engine.cur_pos
                _, h_m4 = spec.verify_m4_graphed(v_toks, start_pos=s_pos, use_c2f=use_c2f)
                spec.rollback_to(accepted=committed_sim, start_pos=s_pos, verified_tokens=v_toks)
                spec.drafter.sync_after_commit(v_toks, h_m4, start_pos=s_pos, n_acc_drafts=n_acc_sim)
            torch.cuda.synchronize(engine.device)
            dt = time.perf_counter() - t0

            ms_cycle = (dt * 1000.0) / args.sweep_cycles
            eff_ms_tok = ms_cycle / max(mean_real_tau, 1.0)
            eff_tok_s = 1000.0 / max(eff_ms_tok, 1e-6)
            u_avg_ctx = float(spec._d_unique_accum.item()) / float(args.sweep_cycles * engine.n_layers)
            cur_vram_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
            print(
                f"    {ctx:>8d} | {ms_cycle:>10.2f} | {eff_ms_tok:>10.2f} | {eff_tok_s:>10.2f} | {u_avg_ctx:>7.2f} | {cur_vram_gb:>10.3f}",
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
                "vram_gb": round(cur_vram_gb, 3),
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
        "trunk_vram_experts": engine.loader.n_vram_experts_per_layer,
        "max_ctx": args.max_ctx,
        "K": args.K,
        "M": spec.M,
        "cold_prune_tau": args.cold_prune_tau,
        "keep_exact_top": args.keep_exact_top,
        "qsa_top_k": 2048,
        "freqs_file": os.path.basename(freqs_path),
        "load_time_s": round(load_s, 2),
        "vram_allocated_gb": round(vram_alloc_gb, 3),
        "vram_reserved_gb": round(vram_res_gb, 3),
        "vram_within_9_65_gb": vram_ok,
        "pinned_ram_gb": round(pinned_gb, 3),
        "ssd_engram_available": engine.loader.engram.available,
        "zipf_repack": repack_stats,
        "zero_split_capture": zs_cap,
        "mtp_cudagraph_capture": mtp_cap,
        "modes": mode_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    engine.close()


if __name__ == "__main__":
    main()
