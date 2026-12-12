"""Track 4 Wave 5A + 5B Benchmark (`Nanbeige/Nanbeige4.3-3B`, `~8.30 GiB` VRAM @ `128K`):
  - **Wave 5A (`U=16` Pure Non-Speculative)**: Hybrid-18L `Q3_1` MLPs + Hybrid-16L `Q3_1` Attn +
    `Q3_1` `lm_head` + `40pg` Fast Quest refreshed every 4 steps (`quest_refresh_stride=4`).
  - **Wave 5B (`T=4` Lockstep Tree, `EXACT=True`)**: Wave 5 Max + 15K Ridge Bridge (`5.90 MB`) +
    Zero-Cost 2/3-Gram Suffix Booster!

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave5_max.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_lockstep_tree import NanbeigeLockstepTreeEngine  # noqa: E402

DEFAULT_BRIDGE_15K_PATH = r"E:\models\Nanbeige4.3-3B\loop0_to_loop1_bridge_15k.pt"
DEFAULT_REF_PATH = r"E:\models\Nanbeige4.3-3B\base_ref_tensors.pt"
DEFAULT_RESULTS_PATH = os.path.join(_THIS_DIR, "wave5_max_results.json")
CONTEXT_SWEEP = [512, 4096, 16384, 32768, 65536, 131072]

BENCH_PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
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
    parser = argparse.ArgumentParser(description="Benchmark Nanbeige4.3-3B Wave 5A (U=16) & Wave 5B (T=4 Lockstep)")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--bridge-path", type=str, default=DEFAULT_BRIDGE_15K_PATH)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ref-path", type=str, default=DEFAULT_REF_PATH)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--quest-stride", type=int, default=4)
    parser.add_argument("--no-suffix-boost", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--out", type=str, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    ref_tensors: Optional[Dict[str, torch.Tensor]] = None
    if os.path.isfile(args.ref_path):
        ref_tensors = torch.load(args.ref_path, map_location="cpu", weights_only=True)
        print(f"[Ref] Loaded {args.ref_path}", flush=True)
    else:
        print(f"[Ref] Not found at {args.ref_path} (cos vs HF BF16 will be skipped)", flush=True)

    print(
        f"=== Track 4 Wave 5A + 5B Benchmark (Nanbeige4.3-3B) | max_ctx={args.max_ctx} | "
        f"quest_stride={args.quest_stride} | suffix_boost={not args.no_suffix_boost} ===",
        flush=True,
    )

    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        use_wave5_max=True,
        quest_refresh_stride=args.quest_stride,
        verbose=True,
    )
    eng.capture_cudagraphs(u_steps=16)

    ls = NanbeigeLockstepTreeEngine(eng, bridge_path=args.bridge_path, verbose=True)
    ls.capture_graphs()

    vram_alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
    vram_res_gib = torch.cuda.memory_reserved(eng.device) / (1024 ** 3)
    print(f"[VRAM] Allocated = {vram_alloc_gib:.3f} GiB | Reserved = {vram_res_gib:.3f} GiB", flush=True)

    # 1. Wave 5A (U=16) & Wave 5B (T=4 Lockstep + 15K Bridge + Suffix Boost) on Prose / Code / Math
    prompt_results: Dict[str, Any] = {}
    total_hits = 0
    total_trans = 0
    all_exact = True

    for label, prompt in BENCH_PROMPTS:
        print(f"\n--- Prompt [{label}]: {prompt!r} ---", flush=True)
        if ref_tensors is not None and f"prompt_ids_{label}" in ref_tensors:
            p_ids = ref_tensors[f"prompt_ids_{label}"].tolist()
        else:
            p_ids = eng.format_prompt(prompt)

        cos_val: Optional[float] = None
        if ref_tensors is not None and f"h_{label}" in ref_tensors:
            h_probe, _ = eng.probe_hidden(p_ids)
            h_ref = ref_tensors[f"h_{label}"].to(device=h_probe.device, dtype=torch.float32)
            cos_val = float(F.cosine_similarity(h_probe.unsqueeze(0), h_ref.unsqueeze(0)).item())

        w5a = eng.generate_u16(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids)
        w5b = ls.generate_lockstep(
            prompt,
            max_new_tokens=args.max_new,
            prompt_ids=p_ids,
            stop_on_eos=True,
            use_suffix_boost=not args.no_suffix_boost,
        )

        a_ids = w5a["generated_ids"]
        b_ids = w5b["generated_ids"]
        n_cmp = min(len(a_ids), len(b_ids))
        n_exact = sum(1 for a, b in zip(a_ids[:n_cmp], b_ids[:n_cmp]) if a == b)
        exact_match = (a_ids == b_ids)
        if not exact_match:
            all_exact = False

        sp = w5b["tok_s"] / max(w5a["tok_s"], 1e-9)
        total_hits += int(w5b["hits"])
        total_trans += int(w5b["hits"] + w5b["misses"])
        cos_str = f"{cos_val:.6f}" if cos_val is not None else "N/A"

        print(
            f"  [Wave 5A U=16  ] {w5a['tok_s']:6.2f} tok/s ({w5a['ms_tok']:5.2f} ms/tok) | "
            f"cos_vs_HF_BF16={cos_str} | n_tok={len(a_ids)}",
            flush=True,
        )
        print(
            f"  [Wave 5B T=4 LS] {w5b['tok_s']:6.2f} tok/s ({w5b['ms_tok']:5.2f} ms/tok) | "
            f"EXACT_vs_5A={exact_match} ({n_exact}/{len(a_ids)}) | "
            f"top3_hit={w5b['hit_pct']:5.1f}% (top1={w5b['top1_pct']:5.1f}%, suf_hits={w5b['suffix_hits']}) | "
            f"vs_5A={sp:.2f}x",
            flush=True,
        )
        print(f"  [5A Text] {w5a['generated_text']}", flush=True)
        print(f"  [5B Text] {w5b['generated_text']}", flush=True)

        prompt_results[label] = {
            "cos_vs_hf_bf16": cos_val,
            "wave5a_u16": {k: v for k, v in w5a.items() if k != "generated_ids"},
            "wave5b_lockstep": {
                **{k: v for k, v in w5b.items() if k != "generated_ids"},
                "exact_match_vs_5a": exact_match,
                "exact_token_matches": n_exact,
                "expected_tokens": len(a_ids),
                "speedup_vs_5a": round(sp, 3),
            },
        }

    avg_hit_rate = total_hits / max(1, total_trans)
    print(
        f"\n[Summary] ALL_EXACT_5B_vs_5A={all_exact} | Real Avg Top-3 Hit Rate = {100.0 * avg_hit_rate:.2f}% "
        f"({total_hits}/{total_trans})",
        flush=True,
    )

    # 2. Multi-Context Sweep (512 -> 128K) for BOTH Wave 5A and Wave 5B
    sweep_results: List[Dict[str, Any]] = []
    if not args.skip_sweep:
        print(f"\n=== Multi-Context B=1 Sweep (512 -> 128K, avg_hit={100.0 * avg_hit_rate:.1f}%) ===", flush=True)
        print(
            f"{'Context':>10} | {'5A U=16':>8} | {'5B hit':>7} | {'5B miss':>7} | "
            f"{'5B Eff':>8} | {'100%Hit':>8} | {'5B/5A':>6}",
            flush=True,
        )
        print("-" * 72, flush=True)
        for ctx in CONTEXT_SWEEP:
            w5a_c = _bench_w5a_u16_context(eng, ctx)
            w5b_c = ls.bench_context_latencies(ctx, avg_hit_rate=avg_hit_rate, warmup_steps=4, bench_steps=24)
            sp = w5b_c["tok_s_effective"] / max(w5a_c["tok_s"], 1e-9)
            row = {
                "ctx": int(ctx),
                "wave5a_u16_tok_s": w5a_c["tok_s"],
                "wave5a_u16_ms_tok": w5a_c["ms_tok"],
                **w5b_c,
                "speedup_5b_vs_5a": round(sp, 3),
            }
            sweep_results.append(row)
            print(
                f"{ctx:>10d} | {w5a_c['tok_s']:>8.2f} | {w5b_c['ms_hit']:>7.2f} | "
                f"{w5b_c['ms_miss_total']:>7.2f} | {w5b_c['tok_s_effective']:>8.2f} | "
                f"{w5b_c['tok_s_100pct_hit']:>8.2f} | {sp:>5.2f}x",
                flush=True,
            )

    payload = {
        "max_ctx": args.max_ctx,
        "max_new": args.max_new,
        "quest_refresh_stride": args.quest_stride,
        "bridge_path": args.bridge_path,
        "use_suffix_boost": not args.no_suffix_boost,
        "all_exact_5b_vs_5a": all_exact,
        "avg_top3_hit_rate": round(avg_hit_rate, 4),
        "vram_allocated_gib": round(vram_alloc_gib, 3),
        "vram_reserved_gib": round(vram_res_gib, 3),
        "prompts": prompt_results,
        "context_sweep": sweep_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out} | ALL_EXACT={all_exact}", flush=True)


if __name__ == "__main__":
    main()
