"""Wave 11 Benchmark: Adaptive Chained 2x Block-8 DFlash2 -> Full-Occupancy 1-Read M=16 Verify
(`Nanbeige4.3-3B`, `EXACT=True`, Wave 10 Winning Setup: Pure Q4_1 Base + Middle 16L Q3_1 MLPs
+ DFlash2 Q3_1 + BF16 TC Superfuse + 32K 2-Slice BPE Shortlist + 40pg Quest @ 128K).

Prints FULL VERBATIM generated outputs + exact `tau`, `ms/cyc`, `tok/s`, `m16/m8` split, and `VRAM`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from nanbeige_hybrid_sensitivity import (  # noqa: E402
    _middle_layer_indices,
    _repack_mlp_layers_to_q3,
)
from nanbeige_wave11_m16 import NanbeigeWave11M16Engine  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT  # noqa: E402


DIRECT_FIBDP_PROMPT = (
    "def fibonacci_dp(n: int) -> int:\n"
    "    \"\"\"Return the n-th Fibonacci number using dynamic programming.\"\"\"\n"
)

DIRECT_HASHTABLE_PROMPT = (
    "class HashTable:\n"
    "    \"\"\"Open-addressing hash table with linear probing and dynamic resizing.\"\"\"\n"
    "    def __init__(self, capacity: int = 16):\n"
)

BENCH_CASES = [
    ("Direct_FibDP", DIRECT_FIBDP_PROMPT, True),
    ("Direct_HashTable", DIRECT_HASHTABLE_PROMPT, True),
    ("ChatCode", "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq.", False),
    ("ChatMath", "Prove that the sum of the first n odd positive integers equals n^2.", False),
    ("ChatProse", "Explain in three concise paragraphs how speculative decoding accelerates LLM inference without changing the output distribution.", False),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 11 M=16 Adaptive Chained DFlash2 Benchmark (Wave 10 Winning Setup)")
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-draft-ctx", type=int, default=1024)
    p.add_argument("--quest-top-p", type=int, default=32)
    p.add_argument("--df-vlim", type=int, default=32768)
    p.add_argument("--n-q3-mlps", type=int, default=16, help="Middle physical MLP layers to repack to Q3_1 G64 (L3..L18)")
    p.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--force-m16", action="store_true", help="Force M=16 chained drafting on all prompts")
    p.add_argument("--conf-thresh", type=float, default=0.65, help="Adaptive Pass-1 top-1 confidence threshold for M=16")
    p.add_argument("--out-json", type=str, default=os.path.join(_THIS_DIR, "wave11_m16_results.json"))
    args = p.parse_args()

    # Wave 10 winning setup: Pure Q4_1 base + middle 16L Q3_1 MLPs + DFlash2 Q3_1 + BF16 TC Superfuse + 32K Shortlist!
    eng = NanbeigeWave11M16Engine(
        dflash2_ckpt_path=args.dflash2_ckpt,
        max_ctx=args.max_ctx,
        max_draft_ctx=args.max_draft_ctx,
        quest_top_p=args.quest_top_p,
        use_wave5_max=False,
        use_wave4_turbo=False,
        drafter_vocab_limit=args.df_vlim,
        use_fused_lm_argmax=True,
        use_tc_attn_m8=True,
        use_dflash2_superfuse=True,
        verbose=True,
    )
    if args.n_q3_mlps > 0:
        repacked = _repack_mlp_layers_to_q3(eng.engine, _middle_layer_indices(args.n_q3_mlps))
        print(f"[Wave11] Repacked {len(repacked)} middle MLPs to Q3_1 G64: {repacked}", flush=True)

    eng.capture_m16_graphs()

    results = {"prompts": {}, "context_sweep_m16": []}
    direct_fib_tau = 9.0

    for label, prompt, is_raw in BENCH_CASES:
        force = args.force_m16 or is_raw
        prompt_ids = eng.engine.tokenizer.encode(prompt, add_special_tokens=False) if is_raw else None
        res = eng.generate_wave11_m16(
            prompt_text=prompt,
            max_new_tokens=args.max_new_tokens,
            prompt_ids=prompt_ids,
            stop_on_eos=True,
            force_m16=force,
            conf_thresh=args.conf_thresh,
        )
        results["prompts"][label] = res
        if label == "Direct_FibDP":
            direct_fib_tau = float(res["tau"])

        print("=" * 80, flush=True)
        print(
            f"[{label}] force_m16={force} | tau={res['tau']:.3f} | "
            f"cycles={res['cycles']} (m16={res['m16_cycles']}, m8={res['m8_cycles']}) | "
            f"ms/cyc={res['ms_cycle']:.2f} | tok/s={res['tok_s']:.2f} | VRAM={res['vram_gib']:.3f} GiB",
            flush=True,
        )
        print("--- VERBATIM OUTPUT ---", flush=True)
        print(res["generated_text"], flush=True)
        print("--- END VERBATIM ---", flush=True)

    # Context sweep at 512 and 131,072 (128K) using measured DirectFib tau!
    print("=" * 80, flush=True)
    print(f"[CONTEXT SWEEP M=16] Using measured DirectFib tau={direct_fib_tau:.3f}:", flush=True)
    for ctx in (512, 131072):
        if ctx <= args.max_ctx:
            sw = eng.bench_context_latencies_m16(target_ctx=ctx, tau_avg=direct_fib_tau)
            results["context_sweep_m16"].append(sw)
            print(
                f"  ctx={sw['ctx']:6d}: 2x_draft={sw['ms_draft_2x']:5.2f} ms | "
                f"verify_m16={sw['ms_verify_m16']:5.2f} ms | ctx_m16={sw['ms_ctx_m16']:4.2f} ms | "
                f"cyc={sw['ms_cycle']:5.2f} ms -> {sw['tok_s_effective']:6.2f} tok/s @ tau={sw['tau_avg']:.3f} | "
                f"VRAM={sw['vram_gib']:.3f} GiB",
                flush=True,
            )

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
