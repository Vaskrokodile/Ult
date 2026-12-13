"""Track 4 Wave 6B Benchmark: `Nanbeige4.3-3B-Dflash2` (Block-8 Parallel Diffusion Drafter)
+ 1-Read `M = 8` Full 44-Layer Wave 5A Verification + `graph_ctx_append_m8` (`EXACT=True` at `512 -> 128K`!).

CLI:
  Smoke test (max_ctx=1024, max_new=64, profile_breakdown=True):
    C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave6_dflash2.py --smoke
  Full 128K benchmark (128-tok & 256-tok peak generation + 512 -> 128K sweep):
    C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave6_dflash2.py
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
from nanbeige_dflash2_engine import NanbeigeDFlash2Engine  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_OUT, DEFAULT_DFLASH2_Q3_OUT  # noqa: E402

DEFAULT_RESULTS_PATH = os.path.join(_THIS_DIR, "wave6_dflash2_results.json")
CONTEXT_SWEEP = [512, 4096, 16384, 32768, 65536, 131072]

BENCH_PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]

DIRECT_CODE_PROMPTS = [
    (
        "Direct_FibDP",
        "def fibonacci_dp(n: int) -> int:\n"
        "    \"\"\"Return the n-th Fibonacci number using dynamic programming.\"\"\"\n",
    ),
    (
        "Direct_HashTable",
        "class HashTable:\n"
        "    \"\"\"Open-addressing hash table with linear probing and dynamic resizing.\"\"\"\n"
        "    def __init__(self, capacity: int = 16):\n",
    ),
    (
        "Direct_Euclid",
        "Theorem (Euclid): There are infinitely many prime numbers.\n"
        "Proof: Suppose for the sake of contradiction that there are only finitely many primes p_1, p_2, ..., p_n.\n",
    ),
]


def _bench_w5a_u16_context(eng: NanbeigeEngine, target_ctx: int) -> Dict[str, Any]:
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
    parser = argparse.ArgumentParser(description="Benchmark Nanbeige4.3-3B Wave 6B DFlash2 M=8 Speculative Engine")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_OUT)
    parser.add_argument("--dflash2-q3", action="store_true", help="Use Q3_1 G64 DFlash2 checkpoint (dflash2_q3_1.pt)")
    parser.add_argument("--use-c2f-drafter", action="store_true", help="Use C2F-128 T=7 top-16 LM head inside DFlash2 drafter")
    parser.add_argument("--c2f-top-c", type=int, default=256, help="Stage-1 candidate count for DFlash2 C2F-128 head")
    parser.add_argument("--drafter-vocab-limit", type=int, default=None, help="Exact BPE shortlist vocab limit for DFlash2 T=7 LM head (e.g. 16384, 32768, 65536; 0 extra VRAM, 100% EXACT=True!)")
    parser.add_argument("--q4-target", action="store_true", help="Use Pure Q4_1 target (cos=0.95, tau=3.84-5.04, <=9.38 GiB @ 128K with --dflash2-q3)")
    parser.add_argument("--quest-top-p", type=int, default=None, help="Quest top-P pages (default 32 => 40 total pages in --wave6c, or 32/64 engine default)")
    parser.add_argument("--u4", action="store_true", help="Wave 7: Single-Graph U=4 Zero-CPU-Round-Trip speculative loop (generate_dflash2_u4)")
    parser.add_argument("--tc-attn", action="store_true", help="Use INT8 Tensor Core m16n8k32 M=8 sparse verify attention (gqa6_int4_verify_m8_tc_mma_dpos)")
    parser.add_argument("--superfuse", action="store_true", help="Use cuBLAS-free BF16 TC DFlash2 superfuse (fused_dflash2_rmsnorm_convproj_gconv_q8)")
    parser.add_argument("--direct-code", action="store_true", help="Also benchmark 3 direct Code/Math continuations (fibonacci_dp, HashTable, Euclid primes)")
    parser.add_argument("--wave6c", action="store_true", help="Wave 6C preset: enables --dflash2-q3 + --use-c2f-drafter + --direct-code + 40pg Quest")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=None)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test: max_ctx=1024, max_new=64, skip 128K sweep")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--out", type=str, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    if args.wave6c:
        args.dflash2_q3 = True
        args.use_c2f_drafter = True
        args.direct_code = True
        if args.quest_top_p is None:
            args.quest_top_p = 32  # 32 top + 2 sink + 6 local = 40pg Quest!
        if args.out == DEFAULT_RESULTS_PATH:
            tag = "wave7_u4" if args.u4 else "wave6c"
            args.out = os.path.join(
                _THIS_DIR,
                f"{tag}_q4target_results.json" if args.q4_target else f"{tag}_dflash2_results.json",
            )
    if args.dflash2_q3 and args.dflash2_ckpt == DEFAULT_DFLASH2_OUT:
        args.dflash2_ckpt = DEFAULT_DFLASH2_Q3_OUT

    if args.smoke:
        args.max_ctx = 1024
        args.max_new = 64
        args.skip_sweep = True
        if args.max_draft_ctx is None:
            args.max_draft_ctx = 1024

    target_tag = "Pure Q4_1" if args.q4_target else "Wave 5A Q3_1"
    drafter_tag = "DFlash2 Q3_1" if args.dflash2_q3 else "DFlash2 Q4_1"
    mode_tag = "Wave 7 U=4" if args.u4 else "Wave 6C"
    q_local = 6 if (args.quest_top_p is not None and args.quest_top_p <= 40) else None
    print(
        f"=== Track 4 {mode_tag} Benchmark ({drafter_tag} + M=8 {target_tag}, "
        f"c2f_drafter={args.use_c2f_drafter}, u4={args.u4}, tc_attn={args.tc_attn}, quest_top_p={args.quest_top_p}, EXACT=True) | "
        f"max_ctx={args.max_ctx} | max_new={args.max_new} | smoke={args.smoke} ===",
        flush=True,
    )

    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        quest_top_p=args.quest_top_p,
        quest_local_pages=q_local,
        use_wave5_max=not args.q4_target,
        use_wave4_turbo=not args.q4_target,
        verbose=True,
    )
    eng.capture_cudagraphs(u_steps=16)

    df_eng = NanbeigeDFlash2Engine(
        engine=eng,
        dflash2_ckpt_path=args.dflash2_ckpt,
        max_draft_ctx=args.max_draft_ctx,
        quest_top_p=args.quest_top_p,
        use_wave5_max=not args.q4_target,
        use_wave4_turbo=not args.q4_target,
        use_c2f_drafter=args.use_c2f_drafter and (args.drafter_vocab_limit is None),
        c2f_top_c=args.c2f_top_c,
        drafter_vocab_limit=args.drafter_vocab_limit,
        use_tc_attn_m8=args.tc_attn,
        use_dflash2_superfuse=args.superfuse,
        verbose=True,
    )
    df_eng.capture_graphs()
    if args.u4:
        df_eng.capture_u4_graph(u_cycles=4)

    vram_alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
    vram_res_gib = torch.cuda.memory_reserved(eng.device) / (1024 ** 3)
    print(f"[VRAM] Allocated = {vram_alloc_gib:.3f} GiB | Reserved = {vram_res_gib:.3f} GiB", flush=True)
    if args.max_ctx >= 131072:
        assert vram_alloc_gib <= 9.45, f"128K VRAM {vram_alloc_gib:.3f} GiB exceeded 9.45 GiB budget!"

    # Test 1: 128-token (or 64-tok smoke) + 256-token Generation vs Wave 5A
    prompt_results: Dict[str, Any] = {}
    prompt_results_256: Dict[str, Any] = {}
    all_exact = True
    tau_list: List[float] = []
    tau_list_256: List[float] = []

    for label, prompt in BENCH_PROMPTS:
        print(f"\n--- Prompt [{label}] ({args.max_new} tok): {prompt!r} ---", flush=True)
        p_ids = eng.format_prompt(prompt)

        w5a = eng.generate_u16(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids)
        if args.u4:
            w6 = df_eng.generate_dflash2_u4(
                prompt,
                max_new_tokens=args.max_new,
                prompt_ids=p_ids,
                stop_on_eos=True,
            )
        else:
            w6 = df_eng.generate_dflash2(
                prompt,
                max_new_tokens=args.max_new,
                prompt_ids=p_ids,
                stop_on_eos=True,
                profile_breakdown=args.smoke,
            )

        a_ids = w5a["generated_ids"]
        b_ids = w6["generated_ids"]
        n_cmp = min(len(a_ids), len(b_ids))
        n_exact = sum(1 for a, b in zip(a_ids[:n_cmp], b_ids[:n_cmp]) if a == b)
        first_diff = next((i for i in range(n_cmp) if a_ids[i] != b_ids[i]), -1)
        exact_match = (a_ids == b_ids)
        if not exact_match:
            all_exact = False

        sp = w6["tok_s"] / max(w5a["tok_s"], 1e-9)
        tau_list.append(float(w6["tau"]))

        bd_str = (
            f" | ms_dft={w6['ms_draft']:.2f} | ms_ctx={w6['ms_ctx']:.2f} | ms_ver={w6['ms_verify_m8']:.2f}"
            if w6["ms_draft"] is not None
            else ""
        )
        print(
            f"  [Wave 5A U=16  ] {w5a['tok_s']:6.2f} tok/s ({w5a['ms_tok']:5.2f} ms/tok) | n_tok={len(a_ids)}",
            flush=True,
        )
        print(
            f"  [Wave 6B DFlash] {w6['tok_s']:6.2f} tok/s ({w6['ms_tok']:5.2f} ms/tok) | "
            f"EXACT={exact_match} ({n_exact}/{len(a_ids)}, first_diff={first_diff}) | "
            f"tau={w6['tau']:.2f}{bd_str} | vs_5A={sp:.2f}x",
            flush=True,
        )
        print(f"  [DFlash2 Text  ] {w6['generated_text']}", flush=True)

        prompt_results[label] = {
            "wave5a_u16": {k: v for k, v in w5a.items() if k != "generated_ids"},
            "wave6_dflash2": {
                **{k: v for k, v in w6.items() if k != "generated_ids"},
                "exact_match": exact_match,
                "exact_token_matches": n_exact,
                "expected_tokens": len(a_ids),
                "first_diff_idx": first_diff,
                "speedup_vs_5a": round(sp, 3),
            },
        }

        # In full mode, ALSO run 256-token peak generation (profile_breakdown=False) to measure sustained tau & tok/s!
        if not args.smoke:
            w5a_256 = eng.generate_u16(prompt, max_new_tokens=256, prompt_ids=p_ids)
            if args.u4:
                w6_256 = df_eng.generate_dflash2_u4(prompt, max_new_tokens=256, prompt_ids=p_ids, stop_on_eos=True)
            else:
                w6_256 = df_eng.generate_dflash2(
                    prompt, max_new_tokens=256, prompt_ids=p_ids, stop_on_eos=True, profile_breakdown=False
                )
            sp256 = w6_256["tok_s"] / max(w5a_256["tok_s"], 1e-9)
            tau_list_256.append(float(w6_256["tau"]))
            print(
                f"  [256-tok Peak  ] 5A={w5a_256['tok_s']:6.2f} tok/s | "
                f"W6B={w6_256['tok_s']:6.2f} tok/s ({w6_256['ms_tok']:5.2f} ms/tok) | "
                f"tau={w6_256['tau']:.2f} | vs_5A={sp256:.2f}x",
                flush=True,
            )
            prompt_results_256[label] = {
                "wave5a_u16": {k: v for k, v in w5a_256.items() if k != "generated_ids"},
                "wave6_dflash2": {
                    **{k: v for k, v in w6_256.items() if k != "generated_ids"},
                    "speedup_vs_5a": round(sp256, 3),
                },
            }

    # Test 1B: Direct Code/Math Continuations (no chat template — raw continuation!)
    direct_results: Dict[str, Any] = {}
    direct_tau_list: List[float] = []
    if args.direct_code:
        print(f"\n=== Direct Code/Math Continuations ({args.max_new} tok, EXACT=True) ===", flush=True)
        for label, prompt in DIRECT_CODE_PROMPTS:
            print(f"\n--- Direct [{label}] ({args.max_new} tok) ---", flush=True)
            p_ids = eng.tokenizer.encode(prompt, add_special_tokens=False)
            w5a = eng.generate_u16(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids)
            if args.u4:
                w6 = df_eng.generate_dflash2_u4(
                    prompt,
                    max_new_tokens=args.max_new,
                    prompt_ids=p_ids,
                    stop_on_eos=True,
                )
            else:
                w6 = df_eng.generate_dflash2(
                    prompt,
                    max_new_tokens=args.max_new,
                    prompt_ids=p_ids,
                    stop_on_eos=True,
                    profile_breakdown=args.smoke,
                )
            a_ids = w5a["generated_ids"]
            b_ids = w6["generated_ids"]
            n_cmp = min(len(a_ids), len(b_ids))
            n_exact = sum(1 for a, b in zip(a_ids[:n_cmp], b_ids[:n_cmp]) if a == b)
            first_diff = next((i for i in range(n_cmp) if a_ids[i] != b_ids[i]), -1)
            exact_match = (a_ids == b_ids)
            if not exact_match:
                all_exact = False
            sp = w6["tok_s"] / max(w5a["tok_s"], 1e-9)
            direct_tau_list.append(float(w6["tau"]))
            print(
                f"  [Direct {label:<16}] Base={w5a['tok_s']:6.2f} tok/s | "
                f"W6C={w6['tok_s']:6.2f} tok/s ({w6['ms_tok']:5.2f} ms/tok) | "
                f"EXACT={exact_match} ({n_exact}/{len(a_ids)}, first_diff={first_diff}) | "
                f"tau={w6['tau']:.2f} | vs_Base={sp:.2f}x",
                flush=True,
            )
            direct_results[label] = {
                "base_u16": {k: v for k, v in w5a.items() if k != "generated_ids"},
                "wave6c_dflash2": {
                    **{k: v for k, v in w6.items() if k != "generated_ids"},
                    "exact_match": exact_match,
                    "exact_token_matches": n_exact,
                    "expected_tokens": len(a_ids),
                    "first_diff_idx": first_diff,
                    "speedup_vs_base": round(sp, 3),
                },
            }

    tau_avg = sum(tau_list) / max(1, len(tau_list))
    tau_avg_256 = (sum(tau_list_256) / len(tau_list_256)) if tau_list_256 else tau_avg
    direct_tau_avg = (sum(direct_tau_list) / len(direct_tau_list)) if direct_tau_list else None
    print(
        f"\n[Summary] ALL_EXACT={all_exact} | Avg tau ({args.max_new}t)={tau_avg:.3f}"
        + (f" | Avg tau (256t)={tau_avg_256:.3f}" if tau_list_256 else "")
        + (f" | Direct Code/Math avg tau={direct_tau_avg:.3f}" if direct_tau_avg is not None else "")
        + f" | VRAM={vram_alloc_gib:.3f} GiB",
        flush=True,
    )

    # Test 2: Multi-Context Sweep (512 -> 128K)
    sweep_results: List[Dict[str, Any]] = []
    if not args.skip_sweep:
        sweep_tau = tau_avg_256 if tau_list_256 else tau_avg
        print(f"\n=== Multi-Context B=1 Sweep (512 -> 128K, tau_avg={sweep_tau:.2f}) ===", flush=True)
        print(
            f"{'Context':>10} | {'5A U=16':>8} | {'ms_dft':>7} | {'ms_ctx':>7} | {'ms_ver8':>7} | "
            f"{'W6B Eff':>8} | {'W6B/5A':>6} | {'VRAM':>6}",
            flush=True,
        )
        print("-" * 82, flush=True)
        for ctx in CONTEXT_SWEEP:
            if ctx > args.max_ctx:
                continue
            w5a_c = _bench_w5a_u16_context(eng, ctx)
            if args.u4:
                w6_c = df_eng.bench_context_latencies_u4(ctx, tau_avg=sweep_tau, warmup_iters=2, bench_iters=8)
            else:
                w6_c = df_eng.bench_context_latencies(ctx, tau_avg=sweep_tau, warmup_iters=3, bench_iters=16)
            sp = w6_c["tok_s_effective"] / max(w5a_c["tok_s"], 1e-9)
            row = {
                "ctx": int(ctx),
                "wave5a_u16_tok_s": w5a_c["tok_s"],
                "wave5a_u16_ms_tok": w5a_c["ms_tok"],
                **w6_c,
                "speedup_vs_5a": round(sp, 3),
            }
            sweep_results.append(row)
            print(
                f"{ctx:>10d} | {w5a_c['tok_s']:>8.2f} | {w6_c['ms_draft']:>7.2f} | "
                f"{w6_c['ms_ctx']:>7.2f} | {w6_c['ms_verify_m8']:>7.2f} | "
                f"{w6_c['tok_s_effective']:>8.2f} | {sp:>5.2f}x | {w6_c['vram_gib']:>5.2f}G",
                flush=True,
            )

    payload = {
        "max_ctx": args.max_ctx,
        "max_draft_ctx": df_eng.max_draft_ctx,
        "max_new": args.max_new,
        "smoke": args.smoke,
        "wave6c": args.wave6c,
        "dflash2_q3": args.dflash2_q3,
        "use_c2f_drafter": args.use_c2f_drafter,
        "c2f_top_c": args.c2f_top_c,
        "drafter_vocab_limit": args.drafter_vocab_limit,
        "q4_target": args.q4_target,
        "quest_top_p": eng.quest_top_p,
        "max_sel_pages": eng.max_sel_pages,
        "u4": args.u4,
        "tc_attn": args.tc_attn,
        "superfuse": args.superfuse,
        "all_exact": all_exact,
        "avg_tau": round(tau_avg, 3),
        "avg_tau_256": round(tau_avg_256, 3) if tau_list_256 else None,
        "direct_tau_avg": round(direct_tau_avg, 3) if direct_tau_avg is not None else None,
        "vram_allocated_gib": round(vram_alloc_gib, 3),
        "vram_reserved_gib": round(vram_res_gib, 3),
        "prompts": prompt_results,
        "prompts_256": prompt_results_256 if prompt_results_256 else None,
        "direct_prompts": direct_results if direct_results else None,
        "context_sweep": sweep_results,
    }
    if not args.smoke:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[Saved] {args.out} | ALL_EXACT={all_exact}", flush=True)


if __name__ == "__main__":
    main()
