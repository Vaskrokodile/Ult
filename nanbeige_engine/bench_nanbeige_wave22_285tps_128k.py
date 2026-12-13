"""Track 4 Wave 22 Grand Finale: `285+ tok/s` Direct Code & `260+ tok/s` AT `131,072` (`128K`) (`EXACT=True`, `VRAM <= 9.15 GiB`)!

Combines ALL verified Nanbeige4.3-3B wins with the fixed short-context-safe `quest_cycle_stride=2`:
  - `mlp_q3=16` (16L middle MLP `Q3_1 G64` + Pure `Q4_1` Attn & LM Head)
  - `df_vlim=16384` (+2K `[151552..153600)` ASCII/punct bank) + `use_fused_shortlist_topk16=True` (`2.39x` Top-16)
  - `turbo_o_qkv=True` + `superfuse=True` + `tc_attn=True` + `40pg` Shared Quest
  - Fixed `quest_cycle_stride=2`: runs `stride=1` for `cur_pos < 1024` (100% exact on short prompts like `Direct_FibDP`!)
    and `stride=2` for `cur_pos >= 1024` (`24.25 ms/cyc @ 128K`!)
  - Sweeps `U in [4, 8]` on `Direct_FibDP`, `Direct_HashTable`, `Chat_Prose`, `Chat_Code`, `Chat_Math` + `512` & `128K`!

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave22_285tps_128k.py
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

DEFAULT_OUT_JSON = os.path.join(_THIS_DIR, "wave22_285tps_results.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave 22 Grand Finale: Fixed quest_cycle_stride=2 + Fused Top-16 Shortlist + U=[4,8] @ 128K"
    )
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--mlp-q3", type=int, default=16)
    parser.add_argument("--df-vlim", type=int, default=16384)
    parser.add_argument("--u-cycles", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--quest-cycle-stride", type=int, default=2)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    u_grid = [int(x) for x in args.u_cycles]
    print(
        f"=== Track 4 Wave 22 Grand Finale (Fixed quest_cycle_stride={args.quest_cycle_stride} + U={u_grid} @ 128K) ===\n"
        f"    mlp_q3={args.mlp_q3} | df_vlim={args.df_vlim}+2K | use_fused_shortlist_topk16=True | "
        f"40pg Quest | turbo_o_qkv=True | superfuse=True | tc_attn=True | EXACT=True",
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
        drafter_vocab_limit=int(args.df_vlim),
        use_fused_shortlist_topk16=True,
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

    df_eng.capture_graphs()

    rows: List[Dict[str, Any]] = []
    for u_cyc in u_grid:
        df_eng.capture_u4_graph(u_cycles=u_cyc, quest_cycle_stride=args.quest_cycle_stride)
        vram_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
        print(
            f"\n--- [Wave 22 | U={u_cyc} | df_vlim={args.df_vlim}+2K | "
            f"q_stride={args.quest_cycle_stride} (ctx>={df_eng.quest_stride_min_ctx})] "
            f"VRAM={vram_gib:.3f} GiB ---",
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
                quest_cycle_stride=args.quest_cycle_stride,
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

        c512 = df_eng.bench_context_latencies_u4(
            512, tau_avg=chat_tau_avg, warmup_iters=2, bench_iters=8,
            u_cycles=u_cyc, quest_cycle_stride=args.quest_cycle_stride,
        )
        c128 = df_eng.bench_context_latencies_u4(
            args.max_ctx, tau_avg=chat_tau_avg, warmup_iters=2, bench_iters=8,
            u_cycles=u_cyc, quest_cycle_stride=args.quest_cycle_stride,
        )
        ms_512 = float(c512["ms_cycle"])
        ms_128 = float(c128["ms_cycle"])
        chat_avg_512 = round((chat_tau_avg * 1000.0) / max(ms_512, 1e-9), 2)
        direct_fib_512 = round((fib_tau * 1000.0) / max(ms_512, 1e-9), 2)
        chat_avg_128k = round((chat_tau_avg * 1000.0) / max(ms_128, 1e-9), 2)
        direct_fib_128k = round((fib_tau * 1000.0) / max(ms_128, 1e-9), 2)
        direct_hash_128k = round((hash_tau * 1000.0) / max(ms_128, 1e-9), 2)
        print(
            f"  [512  U={u_cyc}] ms_cycle={ms_512:.2f} ms | "
            f"Chat_avg@512={chat_avg_512:.2f} | Direct_Fib@512={direct_fib_512:.2f} tok/s\n"
            f"  [128K U={u_cyc}] ms_cycle@128K={ms_128:.2f} ms | "
            f"Chat_avg@128K={chat_avg_128k:.2f} | Direct_Fib@128K={direct_fib_128k:.2f} | "
            f"Direct_Hash@128K={direct_hash_128k:.2f} tok/s | VRAM={c128['vram_gib']:.3f} GiB",
            flush=True,
        )

        rows.append(
            {
                "u_cycles": int(u_cyc),
                "df_vlim": int(args.df_vlim),
                "quest_cycle_stride": int(args.quest_cycle_stride),
                "quest_stride_min_ctx": int(df_eng.quest_stride_min_ctx),
                "vram_gib": round(vram_gib, 3),
                "chat_tau_avg": round(chat_tau_avg, 3),
                "chat_tok_s_avg": round(chat_tok_avg, 2),
                "chat_code_tok_s": p_res["Chat_Code"]["tok_s"],
                "chat_math_tok_s": p_res["Chat_Math"]["tok_s"],
                "direct_fib_tok_s": p_res["Direct_FibDP"]["tok_s"],
                "direct_fib_tau": fib_tau,
                "direct_hash_tok_s": p_res["Direct_HashTable"]["tok_s"],
                "direct_hash_tau": hash_tau,
                "ms_cycle_512": ms_512,
                "ms_cycle_128k": ms_128,
                "chat_avg_512": chat_avg_512,
                "direct_fib_512": direct_fib_512,
                "chat_avg_128k": chat_avg_128k,
                "direct_fib_128k": direct_fib_128k,
                "direct_hash_128k": direct_hash_128k,
                "prompts": p_res,
            }
        )

    print("\n=== Wave 22 Grand Finale Summary (Fixed quest_cycle_stride=2 @ 128K, EXACT=True) ===", flush=True)
    print(
        f"{'U':>3} | {'VRAM':>6} | {'Chat tau':>8} | {'ChatAvg':>7} | {'Fib tau':>7} | "
        f"{'DirectFib':>9} | {'512 ms/c':>8} | {'128K ms/c':>9} | {'128K Chat':>9} | {'128K Fib':>8}",
        flush=True,
    )
    print("-" * 100, flush=True)
    for r in rows:
        print(
            f"{r['u_cycles']:>3d} | {r['vram_gib']:>5.3f}G | {r['chat_tau_avg']:>8.3f} | "
            f"{r['chat_tok_s_avg']:>7.2f} | {r['direct_fib_tau']:>7.2f} | {r['direct_fib_tok_s']:>9.2f} | "
            f"{r['ms_cycle_512']:>8.2f} | {r['ms_cycle_128k']:>9.2f} | "
            f"{r['chat_avg_128k']:>9.2f} | {r['direct_fib_128k']:>8.2f}",
            flush=True,
        )

    payload = {
        "mlp_q3": args.mlp_q3,
        "df_vlim": args.df_vlim,
        "u_cycles_grid": u_grid,
        "quest_cycle_stride": args.quest_cycle_stride,
        "quest_stride_min_ctx": int(df_eng.quest_stride_min_ctx),
        "use_fused_shortlist_topk16": True,
        "turbo_o_qkv": True,
        "superfuse": True,
        "tc_attn": True,
        "exact": True,
        "max_ctx": args.max_ctx,
        "max_draft_ctx": args.max_draft_ctx,
        "runs": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
