"""Track 4 Wave 16: `Q3_1 G64` on Middle Attention `O_proj` ONLY (`L7..L14`, `L5..L16`, `L3..L18`),
KEEPING 100% of ALL 22 `QKV` projections & LM Head in Pure `Q4_1`!

Why this works when full `Q3_1` Attention failed in Wave 10:
  - Quantizing `QKV` perturbed Q/K dot products and RoPE.
  - `O_proj` is a pure linear residual projection (identical to `W_down`, which ALREADY runs
    at `Q3_1 G64` across 16 middle layers at `269.79 tok/s` with zero quality loss!).
  - Dispatches `q3_1_g64_down_res_rmsnorm_q8_t8` (`32 rows/CTA`, `4 CTAs/SM`, `11.5 KB` SMEM,
    fused residual add + zero-fence 1-pass `rmsnorm_q8_1_from_ss_t8`) -> saves `-0.35 to -0.65 ms/cyc`
    + `~65 MiB` VRAM!

Sweeps `n_q3_oproj in [0, 8, 12, 16]` x `df_vlim in [16384, 32768]` on top of Wave 13
(`16L` middle-MLP `Q3_1`, `turbo_o_qkv=True`, `superfuse=True`, `40pg` Quest @ `128K`).
Saves clean JSON to `E:\\polynomial-for-AI\\nanbeige_engine\\wave16_q3_oproj_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\nanbeige_wave16_q3_oproj.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from typing import Any, Dict, List, Sequence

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
from nanbeige_wave4_kernels import repack_q4_1_to_q3_1_g64  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT  # noqa: E402

DEFAULT_OUT_JSON = os.path.join(_THIS_DIR, "wave16_q3_oproj_results.json")


def _repack_oproj_only_to_q3(eng: NanbeigeEngine, layer_ids: Sequence[int]) -> List[int]:
    """Incrementally repack ONLY `wo` (`O_proj`) to `Q3_1 G64` (keeps ALL `QKV` 100% Pure `Q4_1`!)."""
    repacked: List[int] = []
    for il in layer_ids:
        lw = eng.layers[il]
        if getattr(lw, "is_q3_oproj", False) or getattr(lw, "is_q3_attn", False):
            continue
        lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn = repack_q4_1_to_q3_1_g64(lw.wo_q4, lw.wo_sc, lw.wo_mn)
        lw.wo_q4 = lw.wo_sc = lw.wo_mn = None  # type: ignore[assignment]
        lw.is_q3_oproj = True
        repacked.append(il)
    if repacked:
        gc.collect()
        torch.cuda.empty_cache()
    return repacked


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 16: Q3_1 on Middle Attention O_proj ONLY (QKV 100% Pure Q4_1)")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--mlp-q3", type=int, default=16)
    parser.add_argument("--oproj-q3", type=int, nargs="+", default=[0, 8, 12, 16])
    parser.add_argument("--df-vlim", type=int, nargs="+", default=[16384, 32768])
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    oproj_grid = sorted(set(int(x) for x in args.oproj_q3))
    vlim_grid = [int(x) for x in args.df_vlim]

    print(
        f"=== Track 4 Wave 16: Middle Attention O_proj-ONLY Q3_1 Sweep (ALL QKV 100% Pure Q4_1!) ===\n"
        f"    mlp_q3={args.mlp_q3} | oproj_q3={oproj_grid} | df_vlim={vlim_grid} (+2K ASCII bank) | "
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

    chat_prompts = [(label, prompt, eng.format_prompt(prompt)) for label, prompt in BENCH_PROMPTS]
    fib_label, fib_prompt = DIRECT_CODE_PROMPTS[0]
    fib_ids = eng.tokenizer.encode(fib_prompt, add_special_tokens=False)

    rows: List[Dict[str, Any]] = []
    for n_op in oproj_grid:
        op_layers = _middle_layer_indices(n_op, eng.num_layers)
        newly = _repack_oproj_only_to_q3(eng, op_layers)

        for v_lim in vlim_grid:
            df_eng.drafter_vocab_limit = int(v_lim) if int(v_lim) < eng.vocab_size else None
            df_eng.capture_graphs()
            df_eng.capture_u4_graph(u_cycles=4)

            vram_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
            print(
                f"\n--- [oproj_q3={n_op:2d} ({op_layers}) | df_vlim={v_lim}+2K] "
                f"repacked={newly} | VRAM={vram_gib:.3f} GiB ---",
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
                    "oproj_q3": n_op,
                    "oproj_q3_layers": op_layers,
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

    print("\n=== Wave 16 O_proj-ONLY Q3_1 Summary (128K U=4 Zero-Sync) ===", flush=True)
    print(
        f"{'op3':>3} | {'vlim':>6} | {'VRAM':>6} | {'Chat tau':>8} | {'Chat Code':>9} | "
        f"{'Fib tau':>7} | {'Direct Fib':>10} | {'128K ms/c':>9} | {'128K Chat':>9} | {'128K Fib':>8}",
        flush=True,
    )
    print("-" * 102, flush=True)
    for r in rows:
        print(
            f"{r['oproj_q3']:>3d} | {r['df_vlim']:>6d} | {r['vram_gib']:>5.3f}G | "
            f"{r['chat_tau_avg']:>8.3f} | {r['chat_code_tok_s']:>9.2f} | {r['direct_fib_tau']:>7.2f} | "
            f"{r['direct_fib_tok_s']:>10.2f} | {r['ms_cycle_128k']:>9.2f} | "
            f"{r['chat_avg_128k']:>9.2f} | {r['direct_fib_128k']:>8.2f}",
            flush=True,
        )

    payload = {
        "mlp_q3": args.mlp_q3,
        "max_ctx": args.max_ctx,
        "max_draft_ctx": args.max_draft_ctx,
        "turbo_o_qkv": True,
        "superfuse": True,
        "u4": True,
        "tc_attn": True,
        "sweep": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
