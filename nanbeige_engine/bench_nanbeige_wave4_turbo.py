"""Track 4 Wave 4 Turbo Benchmark (`Nanbeige/Nanbeige4.3-3B`):
Hybrid-18L `Q3_1` G64 (3.50 bpw) MLPs + `rmsnorm_q8_1_vec4` + Fused RoPE/KV/QuantQ +
Fused Attn->BlockQ8_1 + Fast 128K Quest (`40pg`: top_p=32, sink=2, local=6) + `U=16` CUDAGraph!

Total VRAM at `max_ctx = 131,072` (`128K`): **`~8.50 GiB`** (ZERO WDDM eviction on RTX 3060 12 GB!).

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave4_turbo.py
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

DEFAULT_REF_PATH = r"E:\models\Nanbeige4.3-3B\base_ref_tensors.pt"
DEFAULT_RESULTS_PATH = os.path.join(_THIS_DIR, "wave4_turbo_results.json")
CONTEXT_SWEEP = [512, 4096, 16384, 32768, 65536, 131072]

BENCH_PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]


def _bench_u16_context(eng: NanbeigeEngine, target_ctx: int, seed_tok: int = 1) -> Dict[str, Any]:
    ctx_eff = min(target_ctx, eng.max_ctx - 64)
    eng.seed_kv_context(ctx_eff)
    c0 = eng.decode_u16_chunk(seed_tok)
    torch.cuda.synchronize(eng.device)
    t0 = time.perf_counter()
    c1 = eng.decode_u16_chunk(int(c0[-1]))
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
    parser = argparse.ArgumentParser(description="Benchmark Nanbeige4.3-3B Wave 4 Turbo Engine")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ref-path", type=str, default=DEFAULT_REF_PATH)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--no-share-quest", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--out", type=str, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    share_quest = not args.no_share_quest
    ref_tensors: Optional[Dict[str, torch.Tensor]] = None
    if os.path.isfile(args.ref_path):
        ref_tensors = torch.load(args.ref_path, map_location="cpu", weights_only=True)
        print(f"[Ref] Loaded {args.ref_path}", flush=True)
    else:
        print(f"[Ref] Not found at {args.ref_path} (cos vs HF BF16 will be skipped)", flush=True)

    print(
        f"=== Track 4 Wave 4 Turbo Benchmark (Nanbeige4.3-3B) | "
        f"max_ctx={args.max_ctx} | share_quest={share_quest} | max_new={args.max_new} ===",
        flush=True,
    )

    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=share_quest,
        use_c2f=False,
        use_wave4_turbo=True,
        verbose=True,
    )
    eng.capture_cudagraphs(u_steps=16)

    vram_alloc_gib = torch.cuda.memory_allocated(eng.device) / (1024 ** 3)
    vram_res_gib = torch.cuda.memory_reserved(eng.device) / (1024 ** 3)
    print(f"[VRAM] Allocated = {vram_alloc_gib:.3f} GiB | Reserved = {vram_res_gib:.3f} GiB", flush=True)

    # 1. Prose / Code / Math Quality & Speed Evaluation (64 tokens each)
    prompt_results: Dict[str, Any] = {}
    seed_tok = 1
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

        gen_res = eng.generate_u16(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids)
        if label == "Prose" and gen_res["generated_ids"]:
            seed_tok = int(gen_res["generated_ids"][0])

        cos_str = f"{cos_val:.6f}" if cos_val is not None else "N/A"
        print(
            f"  [Wave 4 Turbo U=16] {gen_res['tok_s']:6.2f} tok/s ({gen_res['ms_tok']:5.2f} ms/tok) | "
            f"cos_vs_HF_BF16={cos_str} | n_tok={gen_res['generated_tokens']}",
            flush=True,
        )
        print(f"  [Text] {gen_res['generated_text']}", flush=True)

        prompt_results[label] = {
            **{k: v for k, v in gen_res.items() if k != "generated_ids"},
            "cos_vs_hf_bf16": cos_val,
        }

    # 2. Multi-Context U=16 Sweep (512 -> 128K)
    sweep_results: List[Dict[str, Any]] = []
    if not args.skip_sweep:
        print(f"\n=== Multi-Context B=1 U=16 Sweep (Wave 4 Turbo, 40pg Quest) ===", flush=True)
        print(f"{'Context':>10} | {'tok/s':>8} | {'ms/tok':>8}", flush=True)
        print("-" * 34, flush=True)
        for ctx in CONTEXT_SWEEP:
            r = _bench_u16_context(eng, ctx, seed_tok=seed_tok)
            sweep_results.append(r)
            print(f"{ctx:>10d} | {r['tok_s']:>8.2f} | {r['ms_tok']:>8.2f}", flush=True)

    payload = {
        "max_ctx": args.max_ctx,
        "max_new": args.max_new,
        "share_quest_across_loops": share_quest,
        "use_wave4_turbo": True,
        "quest_pages": eng.max_sel_pages,
        "vram_allocated_gib": round(vram_alloc_gib, 3),
        "vram_reserved_gib": round(vram_res_gib, 3),
        "prompts": prompt_results,
        "context_sweep": sweep_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
