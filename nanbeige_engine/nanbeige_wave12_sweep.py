"""Track 4 Wave 12 Sweep: Pushing `Nanbeige4.3-3B` `M=8` + `U=4` Zero-Sync @ `128K`
from `25.40 ms/cyc` (`236.22 tok/s`) -> `22.5-23.5 ms/cyc` (`265-280+ tok/s`)!

Sweeps (loading the 128K Pure Q4_1 + DFlash2 Q3_1 engine ONCE):
  1. `mlp_q3 in [16, 18, 20]` (keeping `L0..L2, L19..L21` / `L0..L1, L20..L21` / `L0, L21`
     + ALL 22 Attention layers + LM Head in Pure `Q4_1`!)
  2. `df_vlim in [8192, 12288, 16384]` (2-Slice Zero-VRAM BPE Shortlist `[0..N_lo) U [151552..153600)`)
  3. `quest_top_p in [24, 32]` (`32pg` vs `40pg` Shared Quest @ `128K`)

Always prints full verbatim snippet, `Chat_avg@128K`, `Direct_Fib@128K`, `ms_cycle@128K`, and `VRAM`,
and saves `E:\\polynomial-for-AI\\nanbeige_engine\\wave12_sweep_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\nanbeige_wave12_sweep.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from typing import Any, Dict, List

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
from nanbeige_hybrid_sensitivity import _repack_mlp_layers_to_q3  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT  # noqa: E402

DEFAULT_OUT_JSON = os.path.join(_THIS_DIR, "wave12_sweep_results.json")


def _middle_layer_indices_w12(n_q3: int, num_layers: int = 22) -> List[int]:
    """Symmetric middle physical layer indices supporting up to `num_layers - 2` (20 => L1..L20)."""
    if n_q3 <= 0:
        return []
    n_q3 = min(int(n_q3), num_layers - 2)
    start = (num_layers - n_q3) // 2
    return list(range(start, start + n_q3))


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 4 Wave 12 Sweep (mlp_q3 x df_vlim x quest_top_p @ 128K)")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--mlp-q3", type=int, nargs="+", default=[16, 18, 20])
    parser.add_argument("--df-vlim", type=int, nargs="+", default=[8192, 12288, 16384])
    parser.add_argument("--quest-top-p", type=int, nargs="+", default=[24, 32])
    parser.add_argument("--superfuse", action="store_true", default=True)
    parser.add_argument("--no-superfuse", dest="superfuse", action="store_false")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    mlp_grid = sorted(set(int(x) for x in args.mlp_q3))
    vlim_grid = [int(x) for x in args.df_vlim]
    quest_grid = [int(x) for x in args.quest_top_p]
    max_q_top_p = max(quest_grid)

    print(
        f"=== Track 4 Wave 12 Sweep (128K U=4 Zero-Sync + INT8 TC Attn + Superfuse) ===\n"
        f"    mlp_q3={mlp_grid} | df_vlim={vlim_grid} (+2K ASCII bank) | quest_top_p={quest_grid} | "
        f"max_ctx={args.max_ctx} | max_draft_ctx={args.max_draft_ctx} | superfuse={args.superfuse}",
        flush=True,
    )

    # Allocate with max_q_top_p so _sel_pages_loop0 safely holds all swept quest_top_p values!
    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        quest_top_p=max_q_top_p,
        quest_sink_pages=2,
        quest_local_pages=6,
        use_wave5_max=False,
        use_wave4_turbo=False,
        verbose=True,
    )

    df_eng = NanbeigeDFlash2Engine(
        engine=eng,
        dflash2_ckpt_path=args.dflash2_ckpt,
        max_draft_ctx=args.max_draft_ctx,
        quest_top_p=max_q_top_p,
        use_wave5_max=False,
        use_wave4_turbo=False,
        use_c2f_drafter=False,
        drafter_vocab_limit=vlim_grid[0],
        use_fused_lm_argmax=True,
        use_tc_attn_m8=True,
        use_dflash2_superfuse=args.superfuse,
        verbose=True,
    )

    chat_prompts = [(label, prompt, eng.format_prompt(prompt)) for label, prompt in BENCH_PROMPTS]
    fib_label, fib_prompt = DIRECT_CODE_PROMPTS[0]
    fib_ids = eng.tokenizer.encode(fib_prompt, add_special_tokens=False)

    rows: List[Dict[str, Any]] = []

    for n_q3 in mlp_grid:
        q3_layers = _middle_layer_indices_w12(n_q3, eng.num_layers)
        newly = _repack_mlp_layers_to_q3(eng, q3_layers)

        for q_top_p in quest_grid:
            eng.quest_top_p = int(q_top_p)
            total_pg = int(q_top_p) + int(eng.quest_sink_pages) + int(eng.quest_local_pages)

            for v_lim in vlim_grid:
                df_eng.drafter_vocab_limit = int(v_lim) if int(v_lim) < eng.vocab_size else None

                df_eng.capture_graphs()
                df_eng.capture_u4_graph(u_cycles=4)

                vram_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
                print(
                    f"\n--- [mlp_q3={n_q3:2d} ({len(q3_layers)}L) | quest={total_pg}pg (top_p={q_top_p}) | "
                    f"df_vlim={v_lim}+2K] repacked={newly} | VRAM={vram_gib:.3f} GiB ---",
                    flush=True,
                )

                chat_res: Dict[str, Any] = {}
                chat_taus: List[float] = []
                chat_toks: List[float] = []
                for label, prompt, p_ids in chat_prompts:
                    r = df_eng.generate_dflash2_u4(
                        prompt, max_new_tokens=args.max_new, prompt_ids=p_ids, stop_on_eos=True
                    )
                    chat_taus.append(float(r["tau"]))
                    chat_toks.append(float(r["tok_s"]))
                    chat_res[label] = {k: v for k, v in r.items() if k != "generated_ids"}
                    print(
                        f"  [Chat {label:5s}] {r['tok_s']:6.2f} tok/s ({r['ms_tok']:5.2f} ms/tok) | "
                        f"tau={r['tau']:.2f} | text={r['generated_text']!r}",
                        flush=True,
                    )

                r_fib = df_eng.generate_dflash2_u4(
                    fib_prompt, max_new_tokens=args.max_new, prompt_ids=fib_ids, stop_on_eos=True
                )
                print(
                    f"  [Direct Fib ] {r_fib['tok_s']:6.2f} tok/s ({r_fib['ms_tok']:5.2f} ms/tok) | "
                    f"tau={r_fib['tau']:.2f} | text={r_fib['generated_text']!r}",
                    flush=True,
                )

                chat_tau_avg = sum(chat_taus) / max(1, len(chat_taus))
                chat_tok_avg = sum(chat_toks) / max(1, len(chat_toks))

                c128 = df_eng.bench_context_latencies_u4(
                    args.max_ctx, tau_avg=chat_tau_avg, warmup_iters=2, bench_iters=8, u_cycles=4
                )
                ms_cycle_128k = float(c128["ms_cycle"])
                tok_s_128k_chat = round((chat_tau_avg * 1000.0) / max(ms_cycle_128k, 1e-9), 2)
                tok_s_128k_direct = round((float(r_fib["tau"]) * 1000.0) / max(ms_cycle_128k, 1e-9), 2)
                print(
                    f"  [128K U=4   ] ms_cycle@128K={ms_cycle_128k:.2f} ms | "
                    f"Chat_avg@128K={tok_s_128k_chat:.2f} tok/s | Direct_Fib@128K={tok_s_128k_direct:.2f} tok/s | "
                    f"VRAM={c128['vram_gib']:.3f} GiB",
                    flush=True,
                )

                rows.append(
                    {
                        "mlp_q3": n_q3,
                        "q3_mlp_layers": q3_layers,
                        "quest_top_p": int(q_top_p),
                        "quest_total_pages": total_pg,
                        "df_vlim": int(v_lim),
                        "vram_gib": round(vram_gib, 3),
                        "chat_tau_avg": round(chat_tau_avg, 3),
                        "chat_tok_s_avg": round(chat_tok_avg, 2),
                        "chat_code_tok_s": chat_res["Code"]["tok_s"],
                        "chat_code_tau": chat_res["Code"]["tau"],
                        "direct_fib_tok_s": r_fib["tok_s"],
                        "direct_fib_tau": r_fib["tau"],
                        "ms_cycle_128k": ms_cycle_128k,
                        "chat_avg_128k": tok_s_128k_chat,
                        "direct_fib_128k": tok_s_128k_direct,
                        "chat_prompts": chat_res,
                        "direct_fib": {k: v for k, v in r_fib.items() if k != "generated_ids"},
                    }
                )

    print("\n=== Wave 12 Sweep Summary (128K U=4 Zero-Sync) ===", flush=True)
    print(
        f"{'mlp':>3} | {'pg':>4} | {'vlim':>6} | {'VRAM':>6} | {'Chat tau':>8} | {'Chat Code':>9} | "
        f"{'Fib tau':>7} | {'Direct Fib':>10} | {'128K ms/c':>9} | {'128K Chat':>9} | {'128K Fib':>8}",
        flush=True,
    )
    print("-" * 109, flush=True)
    for r in rows:
        print(
            f"{r['mlp_q3']:>3d} | {r['quest_total_pages']:>3d}p | {r['df_vlim']:>6d} | {r['vram_gib']:>5.3f}G | "
            f"{r['chat_tau_avg']:>8.3f} | {r['chat_code_tok_s']:>9.2f} | {r['direct_fib_tau']:>7.2f} | "
            f"{r['direct_fib_tok_s']:>10.2f} | {r['ms_cycle_128k']:>9.2f} | "
            f"{r['chat_avg_128k']:>9.2f} | {r['direct_fib_128k']:>8.2f}",
            flush=True,
        )

    payload = {
        "max_ctx": args.max_ctx,
        "max_draft_ctx": args.max_draft_ctx,
        "superfuse": args.superfuse,
        "u4": True,
        "tc_attn": True,
        "dflash2_ckpt": args.dflash2_ckpt,
        "sweep": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
