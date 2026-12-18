"""Track 4 Wave 22 (Audited & Fixed): Honest `DFlash2` Benchmark with Real Dynamic Exactness Verification
& Automated Degeneration Gate (ZERO hardcoded `"exact": True`, ZERO collapsed-prompt extrapolation!).

Fixes applied after external audit:
  1. Deleted hardcoded `"exact": True` — runs real non-speculative greedy decoding (`generate_greedy_exact`)
     on the exact same target weights and verifies token-by-token equality (`exact_match`, `matched_tokens`,
     `prefix_match`, `total_tokens`) for every prompt.
  2. Added automated Degeneration Gate (`len(text.strip()) >= 40` and `max_4gram_repeat <= 3`) that flags
     and excludes any whitespace or repetition collapse from headline speed metrics.
  3. Disabled non-deterministic `atomicAdd` O_proj (`use_turbo_o_qkv=False`) and tile-boundary-dependent
     INT8 TC P*V (`use_tc_attn_m8=False`), paired with chronologically-ordered `gqa6_int4_verify_m8_split_v2_kernel`
     so `DFlash2` is 100% bit-exact and invariant across `U=4`, `U=8`, and `df_vlim`.
  4. Separately reports `128K` cycle latency as a Synthetic-KV Attention Bandwidth Microbenchmark
     (`40pg` Quest = `1,280` attended tokens) instead of extrapolating from collapsed prompts.
  5. Wraps all GPU work in `gpu_lock("fix-nanbeige")`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave22_285tps_128k.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_QWEN4_DIR = r"E:\polynomial-for-AI\qwen4_moe"
for _p in (_QWEN4_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_lock import gpu_lock  # noqa: E402
from bench_nanbeige_wave6_dflash2 import BENCH_PROMPTS, DIRECT_CODE_PROMPTS  # noqa: E402
from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_dflash2_engine import (  # noqa: E402
    NanbeigeDFlash2Engine,
    degeneration_gate,
    verify_exact_match,
)
from nanbeige_hybrid_sensitivity import _middle_layer_indices, _repack_mlp_layers_to_q3  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT  # noqa: E402

DEFAULT_OUT_JSON = os.path.join(_THIS_DIR, "wave22_285tps_results.json")


def _run_benchmark(args: argparse.Namespace) -> None:
    u_grid = [int(x) for x in args.u_cycles]
    print(
        f"=== Track 4 Wave 22 (Audited & Fixed | quest_cycle_stride={args.quest_cycle_stride} | U={u_grid}) ===\n"
        f"    mlp_q3={args.mlp_q3} | df_vlim={args.df_vlim}+2K | use_fused_shortlist_topk16=True | "
        f"40pg Quest | turbo_o_qkv=False (deterministic) | tc_attn=False (invariant) | REAL exact check",
        flush=True,
    )

    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        quest_top_p=32,
        quest_sink_pages=2,
        quest_local_pages=6,
        use_wave5_max=False,
        use_wave4_turbo=False,
        verbose=True,
    )
    if args.mlp_q3 > 0:
        _repack_mlp_layers_to_q3(eng, _middle_layer_indices(args.mlp_q3, eng.num_layers))

    df_eng = NanbeigeDFlash2Engine(
        engine=eng,
        dflash2_ckpt_path=args.dflash2_ckpt,
        max_draft_ctx=args.max_draft_ctx,
        quest_top_p=32,
        use_wave5_max=False,
        use_wave4_turbo=False,
        use_c2f_drafter=False,
        drafter_vocab_limit=int(args.df_vlim) if args.df_vlim > 0 else None,
        use_fused_shortlist_topk16=(args.df_vlim > 0),
        use_fused_lm_argmax=True,
        use_tc_attn_m8=False,
        use_dflash2_superfuse=True,
        use_turbo_o_qkv=False,
        verbose=True,
    )

    prompts: List[Tuple[str, str, List[int]]] = [
        ("Direct_FibDP", DIRECT_CODE_PROMPTS[0][1], eng.tokenizer.encode(DIRECT_CODE_PROMPTS[0][1], add_special_tokens=False)),
        ("Direct_HashTable", DIRECT_CODE_PROMPTS[1][1], eng.tokenizer.encode(DIRECT_CODE_PROMPTS[1][1], add_special_tokens=False)),
    ] + [
        (f"Chat_{lbl}", prm, eng.format_prompt(prm)) for lbl, prm in BENCH_PROMPTS
    ]

    # Step 1: Non-speculative greedy reference on exact same target weights!
    print("\n--- [Reference] Non-Speculative Greedy Target Decoding ---", flush=True)
    greedy_refs: Dict[str, Dict[str, Any]] = {}
    for label, prompt, p_ids in prompts:
        ref = df_eng.generate_greedy_exact(
            prompt, max_new_tokens=args.max_new, prompt_ids=p_ids, stop_on_eos=True
        )
        gate = degeneration_gate(ref["generated_text"])
        greedy_refs[label] = {**ref, **gate}
        status = "PASS" if gate["degeneration_passed"] else f"REJECT({gate['degeneration_reason']})"
        print(
            f"  [Greedy {label:16s}] {ref['tok_s']:6.2f} tok/s | gate={status} | "
            f"text={ref['generated_text'][:80]!r}",
            flush=True,
        )

    df_eng.capture_graphs()

    rows: List[Dict[str, Any]] = []
    for u_cyc in u_grid:
        df_eng.capture_u4_graph(u_cycles=u_cyc, quest_cycle_stride=args.quest_cycle_stride)
        vram_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
        print(
            f"\n--- [Wave 22 Audited | U={u_cyc} | df_vlim={args.df_vlim} | "
            f"q_stride={args.quest_cycle_stride} (ctx>={df_eng.quest_stride_min_ctx})] "
            f"VRAM={vram_gib:.3f} GiB ---",
            flush=True,
        )

        p_res: Dict[str, Any] = {}
        valid_tok_s: List[float] = []
        valid_taus: List[float] = []
        for label, prompt, p_ids in prompts:
            r = df_eng.generate_dflash2_u4(
                prompt,
                max_new_tokens=args.max_new,
                prompt_ids=p_ids,
                stop_on_eos=True,
                u_cycles=u_cyc,
                quest_cycle_stride=args.quest_cycle_stride,
            )
            eq = verify_exact_match(greedy_refs[label]["generated_ids"], r["generated_ids"])
            gate = degeneration_gate(r["generated_text"])
            entry = {k: v for k, v in r.items() if k != "generated_ids"}
            entry.update(eq)
            entry.update(gate)
            p_res[label] = entry

            if gate["degeneration_passed"]:
                valid_tok_s.append(float(r["tok_s"]))
                valid_taus.append(float(r["tau"]))

            gate_str = "PASS" if gate["degeneration_passed"] else f"REJECT({gate['degeneration_reason']})"
            print(
                f"  [{label:16s}] {r['tok_s']:6.2f} tok/s ({r['ms_tok']:5.2f} ms/tok) | "
                f"tau={r['tau']:.2f} | exact={eq['exact_match']} "
                f"({eq['prefix_match']}/{eq['total_tokens']}) | gate={gate_str} | "
                f"text={r['generated_text'][:70]!r}",
                flush=True,
            )

        run_all_exact = all(bool(v["exact_match"]) for v in p_res.values())
        run_all_non_degen = all(bool(v["degeneration_passed"]) for v in p_res.values())
        n_valid = len(valid_tok_s)
        valid_median_tok_s = round(statistics.median(valid_tok_s), 2) if valid_tok_s else 0.0
        valid_median_tau = round(statistics.median(valid_taus), 3) if valid_taus else 0.0

        # Synthetic-KV Attention Bandwidth Microbenchmark (NEVER extrapolated from collapsed prompts!)
        c512 = df_eng.bench_context_latencies_u4(
            512, tau_avg=valid_median_tau if valid_median_tau > 0 else 1.0,
            warmup_iters=2, bench_iters=8,
            u_cycles=u_cyc, quest_cycle_stride=args.quest_cycle_stride,
        )
        c128 = df_eng.bench_context_latencies_u4(
            args.max_ctx, tau_avg=valid_median_tau if valid_median_tau > 0 else 1.0,
            warmup_iters=2, bench_iters=8,
            u_cycles=u_cyc, quest_cycle_stride=args.quest_cycle_stride,
        )
        ms_512 = float(c512["ms_cycle"])
        ms_128 = float(c128["ms_cycle"])
        print(
            f"  [SUMMARY U={u_cyc}] all_exact={run_all_exact} | valid_prompts={n_valid}/{len(prompts)} | "
            f"valid_median_tok_s={valid_median_tok_s:.2f} (tau_med={valid_median_tau:.3f})\n"
            f"  [Synthetic-KV Attention Bandwidth Microbenchmark (40pg Quest = 1,280 attended tokens)] "
            f"ms_cycle@512={ms_512:.2f} ms | ms_cycle@128K={ms_128:.2f} ms | VRAM={c128['vram_gib']:.3f} GiB",
            flush=True,
        )

        rows.append(
            {
                "u_cycles": int(u_cyc),
                "df_vlim": int(args.df_vlim),
                "quest_cycle_stride": int(args.quest_cycle_stride),
                "quest_stride_min_ctx": int(df_eng.quest_stride_min_ctx),
                "vram_gib": round(vram_gib, 3),
                "all_exact_match": bool(run_all_exact),
                "all_degeneration_passed": bool(run_all_non_degen),
                "valid_prompts_count": int(n_valid),
                "total_prompts_count": int(len(prompts)),
                "valid_median_tok_s": valid_median_tok_s,
                "valid_median_tau": valid_median_tau,
                "synthetic_kv_bandwidth_microbenchmark": {
                    "label": "Synthetic-KV Attention Bandwidth Microbenchmark (40pg Quest = 1,280 attended tokens)",
                    "ms_cycle_512": ms_512,
                    "ms_cycle_128k": ms_128,
                    "vram_gib_128k": float(c128["vram_gib"]),
                },
                "prompts": p_res,
            }
        )

    overall_exact = bool(rows) and all(bool(r["all_exact_match"]) for r in rows)
    overall_non_degen = bool(rows) and all(bool(r["all_degeneration_passed"]) for r in rows)

    payload = {
        "mlp_q3": args.mlp_q3,
        "df_vlim": args.df_vlim,
        "u_cycles_grid": u_grid,
        "quest_cycle_stride": args.quest_cycle_stride,
        "quest_stride_min_ctx": int(df_eng.quest_stride_min_ctx),
        "use_fused_shortlist_topk16": (args.df_vlim > 0),
        "turbo_o_qkv": False,
        "superfuse": True,
        "tc_attn": False,
        "exact_match_all_runs": overall_exact,
        "all_degeneration_passed": overall_non_degen,
        "max_ctx": args.max_ctx,
        "max_draft_ctx": args.max_draft_ctx,
        "runs": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out} (exact_match_all_runs={overall_exact}, all_degeneration_passed={overall_non_degen})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave 22 (Audited & Fixed): Real Dynamic Exactness + Degeneration Gate"
    )
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--mlp-q3", type=int, default=0, help="0 = Pure Q4_1 (no whitespace collapse), 16 = Hybrid 16L Q3_1")
    parser.add_argument("--df-vlim", type=int, default=16384)
    parser.add_argument("--u-cycles", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--quest-cycle-stride", type=int, default=2)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    with gpu_lock("fix-nanbeige", timeout_s=1200.0):
        _run_benchmark(args)


if __name__ == "__main__":
    main()
