"""Wave 1 Benchmark for `Nanbeige/Nanbeige4.3-3B` (22L x 2 Loops, Q4_1 + INT4-KV + Quest + C2F-128 + U=16 CUDAGraph).

Measures:
  1. Exact hidden-state cosine similarity vs Wave 0 HF Eager BF16 (`base_ref_tensors.pt`) across
     Prose, Code, and Math prompts.
  2. Real 64-token greedy generation (`U=16` Autonomous GPU-Feedback CUDAGraph!) on Prose, Code, Math
     printing FULL raw generated text, tok/s, ms/tok, and cos.
  3. Multi-context B=1 decode sweep across 512, 4096, 16384, 32768, 65536 (64K), 131072 (128K)
     (1 warmup U=16 replay + 2 measured U=16 replays = 32 measured tokens each).
  4. Saves full JSON telemetry to `E:\\polynomial-for-AI\\nanbeige_engine\\wave1_results.json`.
"""

from __future__ import annotations

import argparse
import gc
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

from engine_nanbeige import (  # noqa: E402
    DEFAULT_C2F_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_Q4_CKPT_PATH,
    NanbeigeEngine,
)


REF_TENSORS_PT = r"E:\models\Nanbeige4.3-3B\base_ref_tensors.pt"
RESULTS_JSON = os.path.join(_THIS_DIR, "wave1_results.json")

PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]
CONTEXT_LENGTHS = [512, 4096, 16384, 32768, 65536, 131072]


def run_config(
    share_quest: bool,
    use_c2f: bool,
    max_ctx: int,
    max_new: int,
    q4_ckpt: str,
    c2f_path: str,
    model_dir: str,
    ref_tensors: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    label_cfg = f"share_quest={share_quest}, use_c2f={use_c2f}, max_ctx={max_ctx}"
    print(f"\n==========================================================================")
    print(f"  Nanbeige4.3-3B Wave 1 ({label_cfg})")
    print(f"==========================================================================", flush=True)

    engine = NanbeigeEngine(
        q4_ckpt_path=q4_ckpt,
        c2f_path=c2f_path,
        model_dir=model_dir,
        max_ctx=max_ctx,
        share_quest_across_loops=share_quest,
        use_c2f=use_c2f,
        device="cuda:0",
        verbose=True,
    )
    cap_stats = engine.capture_cudagraphs(u_steps=16)

    vram_alloc_gib = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
    vram_res_gib = torch.cuda.memory_reserved(engine.device) / (1024 ** 3)
    print(f"[Memory After Capture] VRAM alloc={vram_alloc_gib:.3f} GiB (res={vram_res_gib:.3f} GiB)", flush=True)

    # 1. Hidden-State Cosine vs HF Eager BF16 (`base_ref_tensors.pt`) + Real 64-Token Generation
    print(f"\n=== 1. Fidelity vs HF BF16 & Real {max_new}-Token Generation (U=16 CUDAGraph) ===")
    gen_rows: List[Dict[str, Any]] = []
    fid_rows: List[Dict[str, Any]] = []
    real_seed_tok = 100

    for label, prompt in PROMPTS:
        p_ids = None
        if ref_tensors is not None and f"prompt_ids_{label}" in ref_tensors:
            p_ids = ref_tensors[f"prompt_ids_{label}"].tolist()
        else:
            p_ids = engine.format_prompt(prompt)

        h_probe, t1_probe = engine.probe_hidden(p_ids)
        cos_val = None
        if ref_tensors is not None and f"h_{label}" in ref_tensors:
            h_ref = ref_tensors[f"h_{label}"].to(device=engine.device, dtype=torch.float32)
            cos_val = float(F.cosine_similarity(h_probe.unsqueeze(0), h_ref.unsqueeze(0)).item())
            fid_rows.append({"label": label, "cos_vs_hf_bf16": round(cos_val, 6), "top1": t1_probe})

        g = engine.generate_u16(prompt, max_new_tokens=max_new, prompt_ids=p_ids)
        if label == "Prose" and g["generated_ids"]:
            real_seed_tok = int(g["generated_ids"][0])

        cos_str = f"{cos_val:.6f}" if cos_val is not None else "N/A"
        print(
            f"\n[{label} | {g['tok_s']:.2f} tok/s | {g['ms_tok']:.2f} ms/tok | "
            f"cos_vs_HF_BF16={cos_str} | {g['generated_tokens']} tok]:"
        )
        print(g["generated_text"], flush=True)

        row_clean = {k: v for k, v in g.items() if k != "generated_ids"}
        row_clean["label"] = label
        row_clean["cos_vs_hf_bf16"] = round(cos_val, 6) if cos_val is not None else None
        gen_rows.append(row_clean)

    # 2. Multi-Context Sweep (512 -> 128K): 1 warmup U=16 replay + 2 measured U=16 replays (32 tokens!)
    print(f"\n=== 2. Multi-Context U=16 CUDAGraph Sweep (512 -> {max_ctx}, 1 warmup + 2 measured U=16 = 32 tok) ===")
    print(f"  {'Context':>8s} | {'ms/tok':>10s} | {'tok/s':>10s} | {'VRAM (GiB)':>10s}")
    print("  " + "-" * 48)

    ctx_rows: List[Dict[str, Any]] = []
    for ctx in CONTEXT_LENGTHS:
        if ctx > max_ctx:
            continue
        seed_len = min(ctx, max_ctx - 16 * 3 - 4)
        engine.seed_kv_context(seed_len)

        # 1 warmup U=16 replay
        chunk_w = engine.decode_u16_chunk(real_seed_tok)
        torch.cuda.synchronize(engine.device)

        # 2 measured U=16 replays = 32 tokens!
        cur_tok = int(chunk_w[-1])
        t0 = time.perf_counter()
        c1 = engine.decode_u16_chunk(cur_tok)
        c2 = engine.decode_u16_chunk(int(c1[-1]))
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t0
        _ = c2

        ms_tok = (dt * 1000.0) / 32.0
        tok_s = 32.0 / max(dt, 1e-9)
        cur_vram_gib = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
        print(f"  {ctx:>8d} | {ms_tok:>10.2f} | {tok_s:>10.2f} | {cur_vram_gib:>10.3f}", flush=True)
        ctx_rows.append(
            {
                "ctx": ctx,
                "seed_len": seed_len,
                "measured_tokens": 32,
                "ms_tok": round(ms_tok, 2),
                "tok_s": round(tok_s, 2),
                "vram_gib": round(cur_vram_gib, 3),
            }
        )

    out = {
        "share_quest_across_loops": share_quest,
        "use_c2f": use_c2f,
        "max_ctx": max_ctx,
        "load_time_s": round(engine.load_time_s, 2),
        "capture": cap_stats,
        "vram_allocated_gib": round(vram_alloc_gib, 3),
        "vram_reserved_gib": round(vram_res_gib, 3),
        "fidelity_vs_hf_bf16": fid_rows,
        "generations": gen_rows,
        "context_sweep": ctx_rows,
    }

    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Nanbeige4.3-3B Wave 1 U=16 CUDAGraph 128K Benchmark")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--c2f-path", type=str, default=DEFAULT_C2F_PATH)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--share-quest", choices=["true", "false", "both"], default="true")
    parser.add_argument("--use-c2f", action="store_true", help="Enable C2F-128 LM head (default: Full Exact Q4_1 LM head)")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    ref_tensors = None
    if os.path.isfile(REF_TENSORS_PT):
        ref_tensors = torch.load(REF_TENSORS_PT, map_location="cpu", weights_only=True)
        print(f"[Wave 1] Loaded HF BF16 reference tensors from {REF_TENSORS_PT}", flush=True)
    else:
        print(f"[Wave 1] Warning: {REF_TENSORS_PT} not found; skipping HF BF16 cosine check.", flush=True)

    use_c2f = bool(args.use_c2f)
    share_modes = [True] if args.share_quest == "true" else ([False] if args.share_quest == "false" else [True, False])

    runs = []
    for sq in share_modes:
        runs.append(
            run_config(
                share_quest=sq,
                use_c2f=use_c2f,
                max_ctx=args.max_ctx,
                max_new=args.max_new,
                q4_ckpt=args.q4_ckpt,
                c2f_path=args.c2f_path,
                model_dir=args.model_dir,
                ref_tensors=ref_tensors,
            )
        )

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Nanbeige/Nanbeige4.3-3B",
        "runs": runs,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Nanbeige4.3-3B Wave 1 results to {RESULTS_JSON}", flush=True)


if __name__ == "__main__":
    main()
