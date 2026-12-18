"""Synthetic-KV Attention Bandwidth Microbenchmark (512 / 32K / 128K) for LiquidAI/LFM3-1.7B.

IMPORTANT: This script seeds the KV cache with replicated non-zero INT8 blocks to measure
attention memory-bandwidth scaling at 512 / 32K / 128K context lengths. It is a
Synthetic-KV Attention Bandwidth Microbenchmark (NOT a coherent 128K prose generation eval —
use eval_lfm3_honest.py for real end-to-end prefill + needle-in-a-haystack retrieval!).

Reports MEDIAN tok/s across 5 runs (NEVER max!) under gpu_lock("fix-lfm3").
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\hf_cache\hub")

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, r"E:\polynomial-for-AI\qwen4_moe")

from gpu_lock import gpu_lock

import torch
from transformers import AutoTokenizer

from engine import PolyInferEngine


MODEL_PATH = r"E:\models\LFM3-1.7B"
OUT_JSON = Path(r"E:\polynomial-for-AI\inference\lfm3_128k_results.json")

PROMPT_TEXT = (
    "Explain in clear technical detail how paged KV caching and grouped-query attention "
    "reduce GPU memory bandwidth bottlenecks during long-context autoregressive decoding:\n"
)


def seed_context_kv(
    engine: PolyInferEngine,
    prompt_ids: torch.Tensor,
    target_ctx: int,
) -> int:
    """Prefill real prompt, then extend slot 0 KV cache to exact `target_ctx` tokens.

    Existing prefilled KV blocks are replicated across the extended physical blocks so
    INT8 keys/values and per-head scales have realistic non-zero distributions (exact
    full-scan attention cost across all 6 full-attention layers, zero eviction).
    """
    cache = engine.cache
    cache.reset_all(clear_prefix_cache=True)

    # 1. Real prefill of prompt tokens to initialize conv states, sliding KV, and full KV
    logits = engine.prefill_batch(prompt_ids, slots=[0])
    first_tok = int(logits[0].argmax(dim=-1).item())
    prompt_len = int(prompt_ids.shape[1])

    if target_ctx <= prompt_len:
        return first_tok

    bs = cache.block_size
    prompt_blocks = max(1, len(cache.slot_full_blocks[0]))
    target_blocks = (target_ctx + bs - 1) // bs

    # 2. Allocate physical full-attention blocks up to target_blocks
    new_phys: List[int] = []
    while len(cache.slot_full_blocks[0]) < target_blocks:
        phys = cache._alloc_full_block()
        cache.slot_full_blocks[0].append(phys)
        new_phys.append(phys)

    # Write full block table in one H2D copy
    bt_tensor = torch.tensor(cache.slot_full_blocks[0], dtype=torch.int32, device=engine.device)
    cache.full_block_tables[0, :target_blocks].copy_(bt_tensor)

    # Copy realistic INT8 K/V + scales from prefilled prompt block 0 into newly allocated blocks
    if new_phys:
        src_phys = cache.slot_full_blocks[0][0]
        dst_idx = torch.tensor(new_phys, dtype=torch.long, device=engine.device)
        for li in range(len(cache.full_layer_indices)):
            if cache.use_int8_kv:
                cache.full_k_cache_i8[li][dst_idx] = cache.full_k_cache_i8[li][src_phys].clone().unsqueeze(0)
                cache.full_v_cache_i8[li][dst_idx] = cache.full_v_cache_i8[li][src_phys].clone().unsqueeze(0)
                cache.full_k_scales[li][dst_idx] = cache.full_k_scales[li][src_phys].clone().unsqueeze(0)
                cache.full_v_scales[li][dst_idx] = cache.full_v_scales[li][src_phys].clone().unsqueeze(0)
            else:
                cache.full_k_cache[li][dst_idx] = cache.full_k_cache[li][src_phys].clone().unsqueeze(0)
                cache.full_v_cache[li][dst_idx] = cache.full_v_cache[li][src_phys].clone().unsqueeze(0)

    # 3. Populate Quest 64-token super-page min/max bounds if enabled
    if cache.quest_top_k_sp > 0 and cache.full_k_sp_min_i8:
        num_sp = (target_ctx + 63) // 64
        for li in range(len(cache.full_layer_indices)):
            # Use realistic bounds derived from prefilled block 0 across all super-pages
            k_blk = cache.full_k_cache_i8[li][cache.slot_full_blocks[0][0]].float()
            s_blk = cache.full_k_scales[li][cache.slot_full_blocks[0][0]].float().unsqueeze(-1)
            kd = k_blk * s_blk  # (16, nkv, 128)
            sp_sc = kd.abs().amax(dim=(0, 2)).clamp(min=1e-6) / 127.0  # (nkv,)
            kmin = torch.floor(kd.amin(dim=0) / sp_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            kmax = torch.ceil(kd.amax(dim=0) / sp_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            cache.full_k_sp_min_i8[li][:num_sp] = kmin.unsqueeze(0)
            cache.full_k_sp_max_i8[li][:num_sp] = kmax.unsqueeze(0)
            cache.full_k_sp_sc[li][:num_sp] = sp_sc.to(torch.bfloat16).unsqueeze(0)

    # 4. Populate sliding-window active blocks around target_ctx (window=256 => 17 blocks)
    # Free old sliding blocks first so we don't leak across contexts
    for lb_old, phys_old in list(cache.slot_sliding_blocks[0].items()):
        cache._dec_sliding_ref(phys_old)
        cache.sliding_block_tables[0, lb_old] = 0
    cache.slot_sliding_blocks[0].clear()

    end_lb = (target_ctx - 1) // bs
    start_slid_lb = max(0, end_lb - cache.max_active_sliding_blocks + 1)
    for lb in range(start_slid_lb, end_lb + 1):
        phys = cache._alloc_sliding_block()
        cache.slot_sliding_blocks[0][lb] = phys
        cache.sliding_block_tables[0, lb] = phys

    cache.slot_seq_lens[0] = target_ctx
    return first_tok


@torch.inference_mode()
def bench_ctx(
    engine: PolyInferEngine,
    prompt_ids: torch.Tensor,
    tokenizer: Any,
    ctx: int,
    decode_tokens: int = 128,
    unroll: int = 16,
    runs: int = 5,
) -> Dict[str, Any]:
    u_bkt = engine.capture_unrolled_b1_graph(unroll)
    n_chunks = decode_tokens // unroll
    actual_tokens = n_chunks * unroll

    # Warmup
    first_tok = seed_context_kv(engine, prompt_ids, ctx)
    engine.cache.preallocate_decode_blocks(0, actual_tokens)
    u_bkt.token_ids.fill_(first_tok)
    for _ in range(min(2, n_chunks)):
        u_bkt.graph.replay()
    torch.cuda.synchronize(engine.device)

    run_tps: List[float] = []
    run_ms: List[float] = []
    sample_ids: List[int] = []

    for r in range(runs):
        first_tok = seed_context_kv(engine, prompt_ids, ctx)
        engine.cache.preallocate_decode_blocks(0, actual_tokens)
        u_bkt.token_ids.fill_(first_tok)
        out_buf = torch.empty((actual_tokens,), device=engine.device, dtype=torch.long)

        torch.cuda.synchronize(engine.device)
        t0 = time.perf_counter()
        cursor = 0
        for _ in range(n_chunks):
            u_bkt.graph.replay()
            out_buf[cursor : cursor + unroll].copy_(u_bkt.out_tokens, non_blocking=True)
            cursor += unroll
        torch.cuda.synchronize(engine.device)
        dt = max(1e-6, time.perf_counter() - t0)

        tps = actual_tokens / dt
        tpot = (dt / actual_tokens) * 1000.0
        run_tps.append(tps)
        run_ms.append(tpot)
        if r == 0:
            sample_ids = out_buf[:32].cpu().tolist()

    best_idx = max(range(len(run_tps)), key=lambda i: run_tps[i])
    med_tps = sorted(run_tps)[len(run_tps) // 2]
    med_ms = sorted(run_ms)[len(run_ms) // 2]
    vram_alloc_gib = torch.cuda.memory_allocated(engine.device) / (1024**3)
    vram_peak_gib = torch.cuda.max_memory_allocated(engine.device) / (1024**3)
    sample_text = tokenizer.decode(sample_ids, skip_special_tokens=True) if tokenizer is not None else ""

    res = {
        "ctx": ctx,
        "benchmark_type": "synthetic_kv_attention_bandwidth_microbenchmark",
        "decode_tokens": actual_tokens,
        "runs": runs,
        "median_tok_s": round(med_tps, 2),
        "median_tpot_ms": round(med_ms, 3),
        "all_run_tok_s": [round(x, 2) for x in run_tps],
        "vram_alloc_gib": round(vram_alloc_gib, 3),
        "vram_peak_gib": round(vram_peak_gib, 3),
    }
    print(
        f"  [Synthetic-KV BW] ctx={ctx:>6d} | med={res['median_tok_s']:6.2f} tok/s "
        f"({res['median_tpot_ms']:6.3f} ms/tok, {runs} runs) | VRAM={res['vram_peak_gib']:.3f} GiB"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="alien_v8_bitplane_lop3")
    ap.add_argument("--max-seq-len", type=int, default=131328)
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--unroll", type=int, default=16)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--ctxs", default="512,32768,131072")
    ap.add_argument("--quest-top-k-sp", type=int, default=0, help="0=Exact Full-Scan; 32/64=Quest Super-Page Top-K")
    ap.add_argument("--gate-thresh", type=float, default=0.05)
    ap.add_argument("--coarse-lm-rank", type=int, default=128)
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()

    ctxs = [int(x.strip()) for x in args.ctxs.split(",") if x.strip()]
    with gpu_lock("fix-lfm3"):
        gpu_name = torch.cuda.get_device_name(0)
        print(
            f"=== LFM3-1.7B Synthetic-KV Attention Bandwidth Microbenchmark "
            f"({args.mode}, INT8 KV, exact SiLU, gt={args.gate_thresh}, lm_rank={args.coarse_lm_rank}, "
            f"quest_sp={args.quest_top_k_sp}, U={args.unroll}) ==="
        )
        print(f"GPU: {gpu_name} | max_seq_len={args.max_seq_len} | ctxs={ctxs} | runs={args.runs} (MEDIAN)")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        prompt_ids = tokenizer.encode(PROMPT_TEXT, return_tensors="pt").to("cuda", dtype=torch.long)

        torch.cuda.reset_peak_memory_stats()
        t_load = time.perf_counter()
        engine = PolyInferEngine(
            model_path=MODEL_PATH,
            mode=args.mode,
            max_batch=1,
            max_seq_len=args.max_seq_len,
            use_int8_kv=True,
            use_poly_swiglu=False,
            cascaded_gate_thresh=args.gate_thresh,
            outer_gate_thresh=min(0.06, args.gate_thresh),
            coarse_lm_rank=args.coarse_lm_rank,
        )
        if args.quest_top_k_sp > 0:
            engine.cache.quest_top_k_sp = int(args.quest_top_k_sp)
            n_kv = engine.config.num_key_value_heads
            hd = engine.config.head_dim
            max_sp = engine.cache.max_sp_per_seq
            engine.cache.full_k_sp_min_i8 = [
                torch.zeros((max_sp, n_kv, hd), device=engine.device, dtype=torch.int8)
                for _ in engine.cache.full_layer_indices
            ]
            engine.cache.full_k_sp_max_i8 = [
                torch.zeros((max_sp, n_kv, hd), device=engine.device, dtype=torch.int8)
                for _ in engine.cache.full_layer_indices
            ]
            engine.cache.full_k_sp_sc = [
                torch.ones((max_sp, n_kv), device=engine.device, dtype=torch.bfloat16)
                for _ in engine.cache.full_layer_indices
            ]
        load_s = time.perf_counter() - t_load
        print(
            f"Loaded in {load_s:.2f}s | num_full_blocks={engine.cache.num_full_blocks} "
            f"(cap={engine.cache.num_full_blocks * engine.cache.block_size} tok) | "
            f"use_int8_kv={engine.cache.use_int8_kv} | "
            f"VRAM_alloc={torch.cuda.memory_allocated() / (1024**3):.3f} GiB"
        )

        engine.capture_graph(1)

        results = []
        for ctx in ctxs:
            results.append(
                bench_ctx(
                    engine,
                    prompt_ids,
                    tokenizer,
                    ctx=ctx,
                    decode_tokens=args.decode_tokens,
                    unroll=args.unroll,
                    runs=args.runs,
                )
            )

        payload = {
            "benchmark_type": "synthetic_kv_attention_bandwidth_microbenchmark",
            "gpu": gpu_name,
            "model": "LiquidAI/LFM3-1.7B",
            "mode": args.mode,
            "use_poly_swiglu": False,
            "gate_thresh": args.gate_thresh,
            "coarse_lm_rank": args.coarse_lm_rank,
            "quest_top_k_sp": args.quest_top_k_sp,
            "use_int8_kv": bool(engine.cache.use_int8_kv),
            "unroll": args.unroll,
            "runs": args.runs,
            "max_seq_len": args.max_seq_len,
            "num_full_blocks": engine.cache.num_full_blocks,
            "load_s": round(load_s, 2),
            "results": results,
        }
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
