"""Track 4 Wave 8: Sensitivity-Guided Middle-MLP `Q3_1` + Pure `Q4_1` Attn/LM Sweep
on `Nanbeige4.3-3B` + `DFlash2 Q3_1` (`U=4` Single-Graph + `40pg` Quest + `INT8 TC Attn_M8` @ `128K`!).

Loads the Pure `Q4_1` 128K engine + `DFlash2 Q3_1` ONCE, then monotonically repacks ONLY the
`K` middle physical MLP layers (`n_q3_mlps in [0, 8, 12, 16]`, symmetric around `L3..L18`,
keeping ALL 22 Attention layers, ALL LM Head rows, and sensitive outer layers `L0, L1, L2,
L19, L20, L21` in Pure `Q4_1`!), measuring:
  - `tau`, `tok/s`, `ms/tok` on Chat `Prose` / `Code` / `Math` + `Direct_FibDP`
  - `128K` (`131,072`) `U=4` cycle latency (`ms_cycle`) and effective `128K` `tok/s`
  - Exact VRAM footprint (`GiB`) as each middle MLP is compressed `Q4_1 -> Q3_1 G64`

Saves results to `E:\\polynomial-for-AI\\nanbeige_engine\\wave8_hybrid_sensitivity_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\nanbeige_hybrid_sensitivity.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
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
from nanbeige_wave4_kernels import repack_q4_1_to_q3_1_g64  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT  # noqa: E402

DEFAULT_OUT_JSON = os.path.join(_THIS_DIR, "wave8_hybrid_sensitivity_results.json")


def _middle_layer_indices(n_q3: int, num_layers: int = 22) -> List[int]:
    """Symmetric middle physical layer indices (keeps outer layers L0..L2, L19..L21 in Pure Q4_1)."""
    if n_q3 <= 0:
        return []
    n_q3 = min(n_q3, num_layers - 4)
    start = (num_layers - n_q3) // 2
    return list(range(start, start + n_q3))


def _repack_mlp_layers_to_q3(eng: NanbeigeEngine, layer_ids: Sequence[int]) -> List[int]:
    """Incrementally repack specified MLP layers from Q4_1 -> Q3_1 G64 in-place and free Q4_1 tensors."""
    repacked: List[int] = []
    for il in layer_ids:
        lw = eng.layers[il]
        if getattr(lw, "is_q3_mlp", False):
            continue
        lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn = repack_q4_1_to_q3_1_g64(lw.wg_q4, lw.wg_sc, lw.wg_mn)
        lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn = repack_q4_1_to_q3_1_g64(lw.wu_q4, lw.wu_sc, lw.wu_mn)
        lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn = repack_q4_1_to_q3_1_g64(lw.wd_q4, lw.wd_sc, lw.wd_mn)
        lw.wg_q4 = lw.wg_sc = lw.wg_mn = None  # type: ignore[assignment]
        lw.wu_q4 = lw.wu_sc = lw.wu_mn = None  # type: ignore[assignment]
        lw.wd_q4 = lw.wd_sc = lw.wd_mn = None  # type: ignore[assignment]
        lw.is_q3_mlp = True
        repacked.append(il)
    if repacked:
        gc.collect()
        torch.cuda.empty_cache()
    return repacked


def _repack_attn_layers_to_q3(eng: NanbeigeEngine, layer_ids: Sequence[int]) -> List[int]:
    """Incrementally repack specified Attention layers (Q/K/V/O) from Q4_1 -> Q3_1 G64 and free Q4_1 tensors."""
    repacked: List[int] = []
    for il in layer_ids:
        lw = eng.layers[il]
        if getattr(lw, "is_q3_attn", False):
            continue
        lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn = repack_q4_1_to_q3_1_g64(lw.wq_q4, lw.wq_sc, lw.wq_mn)
        lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn = repack_q4_1_to_q3_1_g64(lw.wk_q4, lw.wk_sc, lw.wk_mn)
        lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn = repack_q4_1_to_q3_1_g64(lw.wv_q4, lw.wv_sc, lw.wv_mn)
        lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn = repack_q4_1_to_q3_1_g64(lw.wo_q4, lw.wo_sc, lw.wo_mn)
        lw.wq_q4 = lw.wq_sc = lw.wq_mn = None  # type: ignore[assignment]
        lw.wk_q4 = lw.wk_sc = lw.wk_mn = None  # type: ignore[assignment]
        lw.wv_q4 = lw.wv_sc = lw.wv_mn = None  # type: ignore[assignment]
        lw.wo_q4 = lw.wo_sc = lw.wo_mn = None  # type: ignore[assignment]
        lw.is_q3_attn = True
        repacked.append(il)
    if repacked:
        gc.collect()
        torch.cuda.empty_cache()
    return repacked


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave 8 Sensitivity-Guided Middle-MLP Q3_1 + Pure Q4_1 Attn/LM Sweep"
    )
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--quest-top-p", type=int, default=32, help="32 top + 2 sink + 6 local = 40pg Quest")
    parser.add_argument("--use-c2f-drafter", action="store_true", default=True)
    parser.add_argument("--no-c2f-drafter", dest="use_c2f_drafter", action="store_false")
    parser.add_argument("--superfuse", action="store_true", help="Use cuBLAS-free BF16 TC DFlash2 superfuse")
    parser.add_argument("--turbo-o-qkv", action="store_true", default=True, help="Use high-occupancy Turbo Q4_1 QKV + O_proj+Res+1-pass RMSNorm (default ON)")
    parser.add_argument("--no-turbo-o-qkv", dest="turbo_o_qkv", action="store_false")
    parser.add_argument("--sweep", type=int, nargs="+", default=[0, 8, 12, 16], help="Middle MLP layers to repack to Q3_1")
    parser.add_argument("--q3-attn-layers", type=int, nargs="+", default=[0], help="Middle Attention layers to repack to Q3_1 (e.g. 0 12 16; keeps L0..L2, L19..L21 & LM in Q4_1)")
    parser.add_argument("--drafter-vocab-limit", type=int, nargs="+", default=[166144], help="DFlash2 T=7 exact BPE shortlist vocab limits to sweep (e.g. 16384 32768 65536 166144)")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    sweep_counts = sorted(set(int(x) for x in args.sweep))
    attn_counts = sorted(set(int(x) for x in args.q3_attn_layers))
    vocab_limits = [int(x) for x in args.drafter_vocab_limit]
    print(
        f"=== Track 4 Wave 8/10: Hybrid Middle-MLP/Attn Q3_1 + DFlash2 Vocab Shortlist Sweep ===\n"
        f"    mlp_sweep={sweep_counts} | attn_sweep={attn_counts} | vocab_limits={vocab_limits} | "
        f"max_ctx={args.max_ctx} | max_draft_ctx={args.max_draft_ctx} | quest_top_p={args.quest_top_p} | "
        f"u4=True | tc_attn=True | superfuse={args.superfuse} | turbo_o_qkv={args.turbo_o_qkv} | c2f_drafter={args.use_c2f_drafter}",
        flush=True,
    )

    # Load Pure Q4_1 target ONCE (all 22 Attn, all 22 MLP, LM Head in Q4_1)
    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        quest_top_p=args.quest_top_p,
        quest_local_pages=6 if args.quest_top_p <= 40 else 8,
        use_wave5_max=False,
        use_wave4_turbo=False,
        verbose=True,
    )

    df_eng = NanbeigeDFlash2Engine(
        engine=eng,
        dflash2_ckpt_path=args.dflash2_ckpt,
        max_draft_ctx=args.max_draft_ctx,
        quest_top_p=args.quest_top_p,
        use_wave5_max=False,
        use_wave4_turbo=False,
        use_c2f_drafter=args.use_c2f_drafter,
        use_fused_lm_argmax=True,
        use_tc_attn_m8=True,
        use_dflash2_superfuse=args.superfuse,
        use_turbo_o_qkv=args.turbo_o_qkv,
        verbose=True,
    )

    # Pre-tokenize prompts once
    chat_prompts = [(label, prompt, eng.format_prompt(prompt)) for label, prompt in BENCH_PROMPTS]
    fib_label, fib_prompt = DIRECT_CODE_PROMPTS[0]
    fib_ids = eng.tokenizer.encode(fib_prompt, add_special_tokens=False)

    rows: List[Dict[str, Any]] = []
    for n_q3 in sweep_counts:
        q3_layers = _middle_layer_indices(n_q3, eng.num_layers)
        newly_mlp = _repack_mlp_layers_to_q3(eng, q3_layers)

        for n_q3_attn in attn_counts:
            q3_attn_layers = _middle_layer_indices(n_q3_attn, eng.num_layers)
            newly_attn = _repack_attn_layers_to_q3(eng, q3_attn_layers)

            for v_lim in vocab_limits:
                df_eng.drafter_vocab_limit = int(v_lim) if int(v_lim) < eng.vocab_size else None

                # Re-capture Wave 7B graphs so newly repacked Q3_1 MLP/Attn pointers & vocab limit are bound!
                df_eng.capture_graphs()
                df_eng.capture_u4_graph(u_cycles=4)

                vram_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
                print(
                    f"\n--- [mlp_q3={n_q3:2d} | attn_q3={n_q3_attn:2d} | df_vlim={v_lim}] "
                    f"repacked_mlp={newly_mlp} repacked_attn={newly_attn} | VRAM={vram_gib:.3f} GiB ---",
                    flush=True,
                )

                chat_res: Dict[str, Any] = {}
                chat_taus: List[float] = []
                chat_toks: List[float] = []
                for label, prompt, p_ids in chat_prompts:
                    r = df_eng.generate_dflash2_u4(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids, stop_on_eos=True)
                    chat_taus.append(float(r["tau"]))
                    chat_toks.append(float(r["tok_s"]))
                    chat_res[label] = {k: v for k, v in r.items() if k != "generated_ids"}
                    preview = r["generated_text"].replace("\n", " ")[:90]
                    print(
                        f"  [Chat {label:5s}] {r['tok_s']:6.2f} tok/s ({r['ms_tok']:5.2f} ms/tok) | "
                        f"tau={r['tau']:.2f} | {preview!r}",
                        flush=True,
                    )

                r_fib = df_eng.generate_dflash2_u4(
                    fib_prompt, max_new_tokens=args.max_new, prompt_ids=fib_ids, stop_on_eos=True
                )
                print(
                    f"  [Direct Fib ] {r_fib['tok_s']:6.2f} tok/s ({r_fib['ms_tok']:5.2f} ms/tok) | "
                    f"tau={r_fib['tau']:.2f}",
                    flush=True,
                )

                chat_tau_avg = sum(chat_taus) / max(1, len(chat_taus))
                chat_tok_avg = sum(chat_toks) / max(1, len(chat_toks))

                # Benchmark 128K U=4 cycle latency!
                c128 = df_eng.bench_context_latencies_u4(
                    args.max_ctx, tau_avg=chat_tau_avg, warmup_iters=2, bench_iters=8, u_cycles=4
                )
                ms_cycle_128k = float(c128["ms_cycle"])
                tok_s_128k_chat = round((chat_tau_avg * 1000.0) / max(ms_cycle_128k, 1e-9), 2)
                tok_s_128k_direct = round((float(r_fib["tau"]) * 1000.0) / max(ms_cycle_128k, 1e-9), 2)
                print(
                    f"  [128K U=4   ] ms_cycle={ms_cycle_128k:.2f} ms | "
                    f"Chat_avg@128K={tok_s_128k_chat:.2f} tok/s | Direct_Fib@128K={tok_s_128k_direct:.2f} tok/s | "
                    f"VRAM={c128['vram_gib']:.3f} GiB",
                    flush=True,
                )

                rows.append(
                    {
                        "n_q3_mlps": n_q3,
                        "n_q3_attn": n_q3_attn,
                        "drafter_vocab_limit": int(v_lim),
                        "q3_mlp_layers": q3_layers,
                        "q3_attn_layers": q3_attn_layers,
                        "vram_gib": round(vram_gib, 3),
                        "chat_tau_avg": round(chat_tau_avg, 3),
                        "chat_tok_s_avg": round(chat_tok_avg, 2),
                        "chat_code_tok_s": chat_res["Code"]["tok_s"],
                        "chat_code_tau": chat_res["Code"]["tau"],
                        "direct_fib_tok_s": r_fib["tok_s"],
                        "direct_fib_tau": r_fib["tau"],
                        "ms_cycle_128k": ms_cycle_128k,
                        "tok_s_128k_chat": tok_s_128k_chat,
                        "tok_s_128k_direct": tok_s_128k_direct,
                        "chat_prompts": chat_res,
                        "direct_fib": {k: v for k, v in r_fib.items() if k != "generated_ids"},
                    }
                )

    print("\n=== Wave 8/10 Hybrid Middle-MLP/Attn Q3_1 + Vocab Shortlist Summary ===", flush=True)
    print(
        f"{'mlp':>3} | {'atn':>3} | {'vlim':>6} | {'VRAM':>6} | {'Chat tau':>8} | {'Chat Code':>9} | "
        f"{'Fib tau':>7} | {'Direct Fib':>10} | {'128K ms/c':>9} | {'128K Chat':>9} | {'128K Fib':>8}",
        flush=True,
    )
    print("-" * 108, flush=True)
    for r in rows:
        print(
            f"{r['n_q3_mlps']:>3d} | {r['n_q3_attn']:>3d} | {r['drafter_vocab_limit']:>6d} | {r['vram_gib']:>5.3f}G | "
            f"{r['chat_tau_avg']:>8.3f} | {r['chat_code_tok_s']:>9.2f} | {r['direct_fib_tau']:>7.2f} | "
            f"{r['direct_fib_tok_s']:>10.2f} | {r['ms_cycle_128k']:>9.2f} | "
            f"{r['tok_s_128k_chat']:>9.2f} | {r['tok_s_128k_direct']:>8.2f}",
            flush=True,
        )

    payload = {
        "max_ctx": args.max_ctx,
        "max_draft_ctx": args.max_draft_ctx,
        "quest_top_p": eng.quest_top_p,
        "max_sel_pages": eng.max_sel_pages,
        "use_c2f_drafter": args.use_c2f_drafter,
        "u4": True,
        "tc_attn": True,
        "superfuse": args.superfuse,
        "dflash2_ckpt": args.dflash2_ckpt,
        "sweep": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
