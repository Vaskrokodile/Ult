"""Track 4 Wave 3 Benchmark: BitPlane-Split Cascaded `Q4_1` MLP Sweep +
Optional Combined Wave 2 + Wave 3 (Cascaded Loop-0 Draft + Exact Dense `M=4` Loop-1 Verify)
for `Nanbeige/Nanbeige4.3-3B` on RTX 3060 (12 GB, `<= 9.40 GB` VRAM at `128K`!).

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave3_cascaded.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from c2f_lm_head_nanbeige import DEFAULT_C2F_PATH, DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_loop_spec import NanbeigeLoopSpecEngine  # noqa: E402


DEFAULT_REF_PATH = r"E:\models\Nanbeige4.3-3B\base_ref_tensors.pt"
DEFAULT_RESULTS_PATH = os.path.join(_THIS_DIR, "wave3_cascaded_results.json")

TAU_SWEEP: List[Tuple[float, float]] = [
    (-100.0, -100.0),
    (0.0, 0.0),
    (0.15, 0.0),
    (0.25, 0.10),
    (0.35, 0.15),
]
CTX_SWEEP = [4096, 65536, 131072]

BENCH_PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]


def _bench_u16_context(eng: NanbeigeEngine, target_ctx: int, seed_tok: int = 1) -> Dict[str, Any]:
    ctx_eff = min(target_ctx, eng.max_ctx - 64)
    eng.seed_kv_context(ctx_eff)
    # 1 warmup U=16 replay + 2 measured U=16 replays = 32 tokens
    chunk = eng.decode_u16_chunk(seed_tok)
    torch.cuda.synchronize(eng.device)
    t0 = time.perf_counter()
    c1 = eng.decode_u16_chunk(int(chunk[-1]))
    c2 = eng.decode_u16_chunk(int(c1[-1]))
    torch.cuda.synchronize(eng.device)
    dt = time.perf_counter() - t0
    n_tok = len(c1) + len(c2)
    return {
        "ctx": int(target_ctx),
        "tokens": int(n_tok),
        "tok_s": round(n_tok / max(dt, 1e-9), 2),
        "ms_tok": round((dt * 1000.0) / max(1, n_tok), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Nanbeige4.3-3B Wave 3 BitPlane-Split Cascaded MLP")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--c2f-path", type=str, default=DEFAULT_C2F_PATH)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ref-path", type=str, default=DEFAULT_REF_PATH)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--no-share-quest", action="store_true")
    parser.add_argument("--keep-dense", action="store_true", help="Keep dense gate/down for Combined Wave 2+3")
    parser.add_argument("--combined-tau0", type=float, default=0.15)
    parser.add_argument("--combined-K", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--out", type=str, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    share_quest = not args.no_share_quest
    ref_tensors: Optional[Dict[str, torch.Tensor]] = None
    if os.path.isfile(args.ref_path):
        ref_tensors = torch.load(args.ref_path, map_location="cpu", weights_only=True)
        print(f"[Ref] Loaded {args.ref_path}", flush=True)
    else:
        print(f"[Ref] Not found at {args.ref_path} (cos vs BF16 will be skipped)", flush=True)

    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=args.c2f_path,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=share_quest,
        use_c2f=False,
        verbose=True,
    )

    # Pure Wave 3 drops dense gate/down so VRAM stays ~8.95 GiB at 128K (ZERO WDDM eviction!)
    # Combined Wave 2+3 keeps dense weights when --keep-dense is set (recommended with max_ctx<=98304 or >=10 GB budget)
    drop_dense = not args.keep_dense
    eng.enable_cascaded_mlp(
        tau_loop0=0.0,
        tau_loop1=0.0,
        drop_dense_gate=drop_dense,
        drop_dense_down=drop_dense,
    )
    vram_alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
    vram_res_gib = torch.cuda.memory_reserved(eng.device) / (1024 ** 3)
    print(
        f"[VRAM] Allocated = {vram_alloc_gib:.3f} GiB | Reserved = {vram_res_gib:.3f} GiB | "
        f"drop_dense={drop_dense}",
        flush=True,
    )

    sweep_entries: List[Dict[str, Any]] = []
    for tau0, tau1 in TAU_SWEEP:
        print(f"\n======================================================================", flush=True)
        print(f"=== Wave 3 Cascaded Sweep: tau_loop0={tau0:.2f}, tau_loop1={tau1:.2f} ===", flush=True)
        print(f"======================================================================", flush=True)
        eng.set_cascaded_tau(tau0, tau1)
        eng.capture_cudagraphs(u_steps=16)

        prompt_out: Dict[str, Any] = {}
        seed_tok = 1
        for label, prompt in BENCH_PROMPTS:
            if ref_tensors is not None and f"prompt_ids_{label}" in ref_tensors:
                p_ids = ref_tensors[f"prompt_ids_{label}"].tolist()
            else:
                p_ids = eng.format_prompt(prompt)

            # 1. Measure real keep % per loop
            keep_info = eng.measure_cascaded_keep_rates(p_ids)

            # 2. Hidden-state cosine vs HF Eager BF16 reference
            cos_val: Optional[float] = None
            if ref_tensors is not None and f"h_{label}" in ref_tensors:
                h_probe, _ = eng.probe_hidden(p_ids)
                h_ref = ref_tensors[f"h_{label}"].to(device=h_probe.device, dtype=torch.float32)
                cos_val = float(F.cosine_similarity(h_probe.unsqueeze(0), h_ref.unsqueeze(0)).item())

            # 3. 64-token greedy U=16 generation
            gen_res = eng.generate_u16(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids)
            if label == "Prose" and gen_res["generated_ids"]:
                seed_tok = int(gen_res["generated_ids"][0])

            cos_str = f"{cos_val:.6f}" if cos_val is not None else "N/A"
            print(
                f"  [{label:5s}] {gen_res['tok_s']:6.2f} tok/s ({gen_res['ms_tok']:5.2f} ms/tok) | "
                f"cos={cos_str} | keep L0={keep_info['loop0_keep_pct']:5.1f}% "
                f"L1={keep_info['loop1_keep_pct']:5.1f}% (avg={keep_info['overall_keep_pct']:5.1f}%)",
                flush=True,
            )
            print(f"          Text: {gen_res['generated_text']}", flush=True)

            prompt_out[label] = {
                "tok_s": gen_res["tok_s"],
                "ms_tok": gen_res["ms_tok"],
                "cos_vs_bf16": cos_val,
                "loop0_keep_pct": keep_info["loop0_keep_pct"],
                "loop1_keep_pct": keep_info["loop1_keep_pct"],
                "overall_keep_pct": keep_info["overall_keep_pct"],
                "generated_text": gen_res["generated_text"],
            }

        # 4. Multi-context U=16 sweep (4K, 64K, 128K)
        ctx_out = []
        for ctx in CTX_SWEEP:
            r = _bench_u16_context(eng, ctx, seed_tok=seed_tok)
            ctx_out.append(r)
            print(f"  [U=16 ctx={ctx:>6d}] {r['tok_s']:6.2f} tok/s ({r['ms_tok']:5.2f} ms/tok)", flush=True)

        sweep_entries.append(
            {
                "tau_loop0": tau0,
                "tau_loop1": tau1,
                "prompts": prompt_out,
                "context_sweep": ctx_out,
            }
        )

    # Optional Combined Wave 2 + Wave 3 (Cascaded Loop-0 Draft + Exact Dense M=4 Loop-1 Verify)
    combined_result: Optional[Dict[str, Any]] = None
    if args.keep_dense and vram_alloc_gib <= 9.40:
        print(
            f"\n=== Combined Wave 2 + Wave 3 (Cascaded L0 tau={args.combined_tau0:.2f} + "
            f"Exact Dense M={args.combined_K + 1} L1 Verify) ===",
            flush=True,
        )
        eng.set_cascaded_tau(args.combined_tau0, 0.0)
        spec = NanbeigeLoopSpecEngine(eng, K=args.combined_K, verbose=True)
        spec.capture_graphs()
        comb_prompts: Dict[str, Any] = {}
        for label, prompt in BENCH_PROMPTS:
            r = spec.generate_spec(prompt, max_new_tokens=args.max_new, stop_on_eos=False)
            print(
                f"  [W2+W3 {label:5s}] {r['tok_per_s']:6.2f} tok/s ({r['ms_per_tok']:5.2f} ms/tok) | "
                f"alpha={r['accept_rate_alpha']:.3f} | tau={r['mean_tokens_per_cycle_tau']:.2f}",
                flush=True,
            )
            print(f"                Text: {r['text']}", flush=True)
            comb_prompts[label] = {k: v for k, v in r.items() if k != "token_ids"}
        combined_result = {
            "tau_loop0": args.combined_tau0,
            "K": args.combined_K,
            "M": args.combined_K + 1,
            "prompts": comb_prompts,
        }

    payload = {
        "max_ctx": args.max_ctx,
        "share_quest_across_loops": share_quest,
        "drop_dense": drop_dense,
        "vram_allocated_gib": round(vram_alloc_gib, 3),
        "vram_reserved_gib": round(vram_res_gib, 3),
        "tau_sweep": sweep_entries,
        "combined_wave2_wave3": combined_result,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
