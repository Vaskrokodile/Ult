"""Track 4 Wave 17: Pushing `Nanbeige4.3-3B` from `278.65 -> 300+ tok/s` (`250.47 -> 270+ tok/s` @ `128K`,
`100% EXACT=True`, Pure `Q4_1` Attn & LM Head, `VRAM <= 9.15 GiB`)!

Sweeps (loading the 128K Wave 15/16 champion ONCE):
  1. `quest_cycle_stride in [1, 2]` (`stride=1` = every cycle vs `stride=2` = every 2 M=8 cycles -> 2x fewer
     Quest page-index scans at `128K`!)
  2. `u_cycles in [4, 8]` (`U=4` vs `U=8` Autonomous Zero-Sync CUDAGraph -> halves WDDM launch overhead!)
  3. Tighter 2-Slice Zero-VRAM BPE Shortlists `df_vlim in [10240, 12288, 16384]` (+ `2K` `[151552..153600)` bank)

Tests `Direct_FibDP`, `Direct_HashTable`, `Chat_Prose`, `Chat_Code`, `Chat_Math`, printing FULL verbatim
outputs, `Chat_avg@128K`, `Direct_Fib@128K`, `ms_cycle@128K`, `VRAM`, and saving
`E:\\polynomial-for-AI\\nanbeige_engine\\wave17_300tps_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\nanbeige_wave17_300tps.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_nanbeige_wave6_dflash2 import BENCH_PROMPTS, DIRECT_CODE_PROMPTS  # noqa: E402
from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_dflash2_engine import NanbeigeDFlash2Engine  # noqa: E402
from nanbeige_hybrid_sensitivity import _middle_layer_indices, _repack_mlp_layers_to_q3  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT  # noqa: E402

DEFAULT_OUT_JSON = os.path.join(_THIS_DIR, "wave17_300tps_results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 17: 300+ tok/s Sweep (U=4/8 x Quest Stride x 2-Slice Shortlist)")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--mlp-q3", type=int, default=16)
    parser.add_argument("--df-vlim", type=int, nargs="+", default=[10240, 12288, 16384])
    parser.add_argument("--u-cycles", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--quest-cycle-stride", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    vlim_grid = [int(x) for x in args.df_vlim]
    u_grid = [int(x) for x in args.u_cycles]
    qstr_grid = [int(x) for x in args.quest_cycle_stride]

    print(
        f"=== Track 4 Wave 17: 300+ tok/s Sweep (Pure Q4_1 Attn/LM + 16L Q3_1 MLP + Turbo DFlash2) ===\n"
        f"    df_vlim={vlim_grid} (+2K ASCII bank) | u_cycles={u_grid} | quest_cycle_stride={qstr_grid} | "
        f"40pg Quest | max_ctx={args.max_ctx}",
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
    _repack_mlp_layers_to_q3(eng, _middle_layer_indices(args.mlp_q3, eng.num_layers))

    df_eng = NanbeigeDFlash2Engine(
        engine=eng,
        dflash2_ckpt_path=args.dflash2_ckpt,
        max_draft_ctx=args.max_draft_ctx,
        quest_top_p=32,
        use_wave5_max=False,
        use_wave4_turbo=False,
        use_c2f_drafter=False,
        drafter_vocab_limit=vlim_grid[0],
        use_fused_lm_argmax=True,
        use_tc_attn_m8=True,
        use_dflash2_superfuse=True,
        use_turbo_o_qkv=True,
        verbose=True,
    )

    prompts: List[Tuple[str, str, List[int]]] = [
        ("Direct_FibDP", DIRECT_CODE_PROMPTS[0][1], eng.tokenizer.encode(DIRECT_CODE_PROMPTS[0][1], add_special_tokens=False)),
        ("Direct_HashTable", DIRECT_CODE_PROMPTS[1][1], eng.tokenizer.encode(DIRECT_CODE_PROMPTS[1][1], add_special_tokens=False)),
    ] + [
        (f"Chat_{lbl}", prm, eng.format_prompt(prm)) for lbl, prm in BENCH_PROMPTS
    ]

    rows: List[Dict[str, Any]] = []
    for v_lim in vlim_grid:
        df_eng.drafter_vocab_limit = int(v_lim) if int(v_lim) < eng.vocab_size else None
        df_eng.capture_graphs()

        for u_cyc in u_grid:
            for q_str in qstr_grid:
                df_eng.capture_u4_graph(u_cycles=u_cyc, quest_cycle_stride=q_str)
                vram_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
                print(
                    f"\n--- [df_vlim={v_lim}+2K | U={u_cyc} | q_stride={q_str}] VRAM={vram_gib:.3f} GiB ---",
                    flush=True,
                )

                p_res: Dict[str, Any] = {}
                for label, prompt, p_ids in prompts:
                    r = df_eng.generate_dflash2_u4(
                        prompt,
                        max_new_tokens=args.max_new,
                        prompt_ids=p_ids,
                        stop_on_eos=True,
                        u_cycles=u_cyc,
                        quest_cycle_stride=q_str,
                    )
                    p_res[label] = {k: v for k, v in r.items() if k != "generated_ids"}
                    print(
                        f"  [{label:16s}] {r['tok_s']:6.2f} tok/s ({r['ms_tok']:5.2f} ms/tok) | "
                        f"tau={r['tau']:.2f} | text={r['generated_text']!r}",
                        flush=True,
                    )

                chat_tau_avg = sum(float(p_res[f"Chat_{k}"]["tau"]) for k in ("Prose", "Code", "Math")) / 3.0
                chat_tok_avg = sum(float(p_res[f"Chat_{k}"]["tok_s"]) for k in ("Prose", "Code", "Math")) / 3.0
                fib_tau = float(p_res["Direct_FibDP"]["tau"])
                hash_tau = float(p_res["Direct_HashTable"]["tau"])

                c128 = df_eng.bench_context_latencies_u4(
                    args.max_ctx,
                    tau_avg=chat_tau_avg,
                    warmup_iters=2,
                    bench_iters=6,
                    u_cycles=u_cyc,
                    quest_cycle_stride=q_str,
                )
                ms_cycle_128k = float(c128["ms_cycle"])
                chat_avg_128k = round((chat_tau_avg * 1000.0) / max(ms_cycle_128k, 1e-9), 2)
                direct_fib_128k = round((fib_tau * 1000.0) / max(ms_cycle_128k, 1e-9), 2)
                direct_hash_128k = round((hash_tau * 1000.0) / max(ms_cycle_128k, 1e-9), 2)
                print(
                    f"  [128K U={u_cyc} qs={q_str}] ms_cycle@128K={ms_cycle_128k:.2f} ms | "
                    f"Chat_avg@128K={chat_avg_128k:.2f} | Direct_Fib@128K={direct_fib_128k:.2f} | "
                    f"Direct_Hash@128K={direct_hash_128k:.2f} tok/s | VRAM={c128['vram_gib']:.3f} GiB",
                    flush=True,
                )

                rows.append(
                    {
                        "df_vlim": int(v_lim),
                        "u_cycles": int(u_cyc),
                        "quest_cycle_stride": int(q_str),
                        "vram_gib": round(vram_gib, 3),
                        "chat_tau_avg": round(chat_tau_avg, 3),
                        "chat_tok_s_avg": round(chat_tok_avg, 2),
                        "chat_code_tok_s": p_res["Chat_Code"]["tok_s"],
                        "direct_fib_tok_s": p_res["Direct_FibDP"]["tok_s"],
                        "direct_fib_tau": fib_tau,
                        "direct_hash_tok_s": p_res["Direct_HashTable"]["tok_s"],
                        "direct_hash_tau": hash_tau,
                        "ms_cycle_128k": ms_cycle_128k,
                        "chat_avg_128k": chat_avg_128k,
                        "direct_fib_128k": direct_fib_128k,
                        "direct_hash_128k": direct_hash_128k,
                        "prompts": p_res,
                    }
                )

    print("\n=== Wave 17 Summary (128K Zero-Sync U=4/8 x Quest Stride x 2-Slice Shortlist) ===", flush=True)
    print(
        f"{'vlim':>6} | {'U':>2} | {'qs':>2} | {'VRAM':>6} | {'Chat tau':>8} | {'ChatAvg':>7} | "
        f"{'Fib tau':>7} | {'DirectFib':>9} | {'128K ms/c':>9} | {'128K Chat':>9} | {'128K Fib':>8}",
        flush=True,
    )
    print("-" * 107, flush=True)
    for r in rows:
        print(
            f"{r['df_vlim']:>6d} | {r['u_cycles']:>2d} | {r['quest_cycle_stride']:>2d} | {r['vram_gib']:>5.3f}G | "
            f"{r['chat_tau_avg']:>8.3f} | {r['chat_tok_s_avg']:>7.2f} | {r['direct_fib_tau']:>7.2f} | "
            f"{r['direct_fib_tok_s']:>9.2f} | {r['ms_cycle_128k']:>9.2f} | "
            f"{r['chat_avg_128k']:>9.2f} | {r['direct_fib_128k']:>8.2f}",
            flush=True,
        )

    payload = {
        "mlp_q3": args.mlp_q3,
        "max_ctx": args.max_ctx,
        "max_draft_ctx": args.max_draft_ctx,
        "turbo_o_qkv": True,
        "superfuse": True,
        "tc_attn": True,
        "sweep": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
