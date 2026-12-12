"""Wave 13 Benchmark (`Qwen4 #2` + optional `Qwen4 #3` `--q5-hc`):
Predictive 1-Layer Router Lookahead + Async `stream_dma` Cold-Expert Prefetch (`cos = 1.000000`!)
on Wave 11D Gold @ `128K` Context (`<= 9.65 GiB` VRAM).

Single-load session (`max_ctx=131072`, `budget_gb=7.05`):
  1. Loads Wave 11D Gold (`169/256` trunk experts, `output.weight` IN VRAM, `128K` INT4 KV, `QSA 2048`).
  2. Applies 8-domain Zipfian repack (`expert_freqs_multidomain.pt`).
  3. Optionally applies Asymmetric `Q5_0_G32` HC quantization (`--q5-hc` via `quant_hc_q5_0.py`).
  4. Evaluates BOTH Exact `K=8` (`tau=0.0`) AND Wave 11D Gold (`tau=0.14`):
     - Verifies hidden-state `cos = 1.000000` & `EXACT=True` 100% token-for-token parity vs Wave 11!
     - Measures exact Lookahead Cold-Expert Hit Rate (`dma_hits / (dma_hits + pcie_misses)`).
     - Prints FULL verbatim Prose + Code outputs + `ms/tok` saved vs Wave 11!
     - Runs `512 -> 32K -> 64K -> 128K` context sweep.
  5. Saves results to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave13_lookahead_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

from engine_qwen4 import Qwen4MoEEngine  # noqa: E402
from quant_hc_q5_0 import apply_q5_hc_to_engine  # noqa: E402
from qwen4_wave13_lookahead_dma import Wave13LookaheadDMAEngine  # noqa: E402

C2F_128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
MULTIDOMAIN_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_multidomain.pt")
FALLBACK_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")
RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave13_lookahead_results.json")

PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
]
CONTEXT_LENGTHS = [512, 32768, 65536, 131072]


def _format_chat(prompt: str) -> str:
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


@torch.inference_mode()
def _probe_hidden_base(eng: Qwen4MoEEngine, prompt: str, use_c2f: bool) -> Tuple[torch.Tensor, int]:
    eng.reset_state()
    ids = eng.loader.tokenizer.encode(_format_chat(prompt))
    top1 = -1
    for tid in ids:
        top1 = eng.decode_step_zero_split(tid, use_c2f=use_c2f)
    return eng._cur.detach().float().clone(), top1


@torch.inference_mode()
def _probe_hidden_w13(w13: Wave13LookaheadDMAEngine, prompt: str, use_c2f: bool) -> Tuple[torch.Tensor, int]:
    w13.engine.reset_state()
    ids = w13.engine.loader.tokenizer.encode(_format_chat(prompt))
    top1 = -1
    for tid in ids:
        top1 = w13.decode_step_lookahead(tid, use_c2f=use_c2f, collect_telemetry=False)
    return w13.engine._cur.detach().float().clone(), top1


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 13 Predictive 1-Layer Lookahead DMA @ 128K Benchmark")
    p.add_argument("--budget-gb", type=float, default=7.05)
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--lookahead-topk", type=int, default=8)
    p.add_argument("--ring-mb", type=float, default=24.0)
    p.add_argument("--q5-hc", action="store_true", help="Use Asymmetric Q5_0_G32 for hc_down_inject instead of W4_G32")
    p.add_argument("--taus", type=str, default="0.0,0.14", help="Comma-separated cold_prune_tau values to benchmark")
    p.add_argument("--use-c2f", action="store_true", help="Benchmark C2F-128 LM head (default: Full Exact Q5_K)")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    taus = [float(x.strip()) for x in args.taus.split(",") if x.strip()]
    use_c2f_load = os.path.exists(C2F_128_PATH)
    use_c2f = bool(args.use_c2f and use_c2f_load)

    print(
        f"=== Qwen4-35B-A3B WAVE 13 PREDICTIVE 1-LAYER LOOKAHEAD DMA @ 128K ===\n"
        f"  budget_gb={args.budget_gb} | max_ctx={args.max_ctx} | lookahead_topk={args.lookahead_topk} | "
        f"ring_mb={args.ring_mb} | q5_hc={args.q5_hc} | taus={taus} | use_c2f={use_c2f}",
        flush=True,
    )

    t_load0 = time.perf_counter()
    engine = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=args.max_ctx,
        load_mtp=False,
        token_embd_on_cpu=True,
        output_weight_on_pinned=False,
        kv_mode="int4",
        use_dp4a=True,
        compress_hc_w4=(not args.q5_hc),
        compress_backbone_w4=False,
        use_wave8_ultra=True,
        use_wave10_fusions=True,
        vram_router_mode="exact",
        qsa_top_k=2048,
        use_c2f_lm_head=use_c2f_load,
        c2f_lm_head_path=C2F_128_PATH,
        verbose=True,
    )
    load_s = time.perf_counter() - t_load0

    q5_stats = None
    if args.q5_hc:
        q5_stats = apply_q5_hc_to_engine(engine)

    freqs_path = MULTIDOMAIN_FREQS_PT if os.path.exists(MULTIDOMAIN_FREQS_PT) else FALLBACK_FREQS_PT
    freqs = torch.load(freqs_path, map_location="cpu", weights_only=True)
    repack_stats = engine.apply_zipf_repack(freqs, preserve_layer_capacities=True)
    torch.cuda.empty_cache()
    print(f"[Zipfian Repack] Applied {os.path.basename(freqs_path)}: {repack_stats}", flush=True)

    w13 = Wave13LookaheadDMAEngine(
        engine,
        lookahead_top_k=args.lookahead_topk,
        ring_budget_mb=args.ring_mb,
    )

    all_tau_results: List[Dict[str, Any]] = []
    for tau in taus:
        engine.cold_prune_tau = tau
        engine.keep_exact_top = 1
        zs_cap = engine.capture_zero_split_cuda_graphs(use_c2f=use_c2f_load)
        w13_cap = w13.capture_all_graphs(capture_c2f=use_c2f_load)

        vram_alloc_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
        vram_res_gb = torch.cuda.memory_reserved(engine.device) / (1024 ** 3)
        pinned_gb = engine.loader.stats["total_pinned_ram_mb"] / 1024.0
        vram_ok = vram_alloc_gb <= 9.65

        print(
            f"\n==========================================================================\n"
            f"  WAVE 13 (tau_cold={tau}, c2f={use_c2f}) | VRAM={vram_alloc_gb:.3f} GiB (<=9.65: {vram_ok}) | "
            f"Res={vram_res_gb:.3f} GiB | Pin={pinned_gb:.3f} GiB | Ring={w13.ring_mb:.1f} MB\n"
            f"==========================================================================",
            flush=True,
        )

        # 1. Exact Hidden-State Cosine + 64-Token Parity & Speed vs Wave 11 Baseline
        prompt_rows: List[Dict[str, Any]] = []
        real_pool: List[int] = []
        for label, prompt in PROMPTS:
            h_ref, _ = _probe_hidden_base(engine, prompt, use_c2f=use_c2f)
            h_w13, _ = _probe_hidden_w13(w13, prompt, use_c2f=use_c2f)
            cos_val = round(float(F.cosine_similarity(h_ref.unsqueeze(0), h_w13.unsqueeze(0)).item()), 6)

            ref = engine.generate_zero_split(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
            got = w13.generate_lookahead(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f, collect_telemetry=False)
            # Separate telemetry pass (so timed run has zero telemetry sync overhead)
            tel_run = w13.generate_lookahead(prompt, max_new_tokens=min(32, args.max_new), use_c2f=use_c2f, collect_telemetry=True)
            tel = tel_run["telemetry"]

            ref_ids = list(ref["generated_ids"])
            got_ids = list(got["generated_ids"])
            exact_match = (ref_ids == got_ids)
            n_match = sum(1 for a, b in zip(ref_ids, got_ids) if a == b)
            ms_saved = round(ref["ms_tok"] - got["ms_tok"], 2)

            print(
                f"\n  [{label} | tau={tau}] cos={cos_val:.6f} | EXACT={exact_match} ({n_match}/{len(ref_ids)}) | "
                f"Wave11={ref['tok_s']:.2f} tok/s ({ref['ms_tok']:.2f} ms) -> "
                f"Wave13={got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms, delta={-ms_saved:+.2f} ms/tok) | "
                f"LookaheadColdHit={tel['lookahead_cold_hit_rate_pct']:.1f}% | "
                f"GDDR6Rate={tel['effective_gddr6_rate_pct']:.2f}%",
                flush=True,
            )
            print(f"  [{label} FULL VERBATIM OUTPUT]:\n{got['generated_text']}\n", flush=True)

            real_pool.extend(got_ids)
            prompt_rows.append({
                "label": label,
                "cos": cos_val,
                "exact_match": exact_match,
                "matched_tokens": n_match,
                "total_tokens": len(ref_ids),
                "wave11_tok_s": ref["tok_s"],
                "wave11_ms_tok": ref["ms_tok"],
                "wave13_tok_s": got["tok_s"],
                "wave13_ms_tok": got["ms_tok"],
                "ms_saved": ms_saved,
                "telemetry": tel,
                "generated_text": got["generated_text"],
            })

        # 2. Multi-Context Sweep (512 -> 32K -> 64K -> 128K)
        if not real_pool:
            real_pool = [100, 200, 300]
        n_pool = len(real_pool)
        ctx_sweep: List[Dict[str, Any]] = []
        print(f"  [tau={tau}] Multi-Context Sweep (512 -> 32K -> 64K -> 128K):", flush=True)
        print(f"    {'Context':>8s} | {'Wave11 tok/s':>12s} | {'Wave13 tok/s':>12s} | {'ms saved':>10s}")
        print("    " + "-" * 50)
        for ctx in CONTEXT_LENGTHS:
            seed_len = min(ctx, engine.max_ctx - 40)

            engine.seed_kv_context(seed_len)
            for w in range(4):
                engine.decode_step_zero_split(real_pool[w % n_pool], use_c2f=use_c2f)
            torch.cuda.synchronize(engine.device)
            t0 = time.perf_counter()
            for m in range(32):
                engine.decode_step_zero_split(real_pool[(4 + m) % n_pool], use_c2f=use_c2f)
            torch.cuda.synchronize(engine.device)
            dt_base = time.perf_counter() - t0
            base_ms = (dt_base * 1000.0) / 32.0
            base_tps = 32.0 / max(dt_base, 1e-9)

            engine.seed_kv_context(seed_len)
            for w in range(4):
                w13.decode_step_lookahead(real_pool[w % n_pool], use_c2f=use_c2f, collect_telemetry=False)
            torch.cuda.synchronize(engine.device)
            t0 = time.perf_counter()
            for m in range(32):
                w13.decode_step_lookahead(real_pool[(4 + m) % n_pool], use_c2f=use_c2f, collect_telemetry=False)
            torch.cuda.synchronize(engine.device)
            dt_w13 = time.perf_counter() - t0
            w13_ms = (dt_w13 * 1000.0) / 32.0
            w13_tps = 32.0 / max(dt_w13, 1e-9)

            ms_saved = round(base_ms - w13_ms, 2)
            print(f"    {ctx:>8d} | {base_tps:>12.2f} | {w13_tps:>12.2f} | {ms_saved:>+10.2f}", flush=True)
            ctx_sweep.append({
                "ctx": ctx,
                "wave11_tok_s": round(base_tps, 2),
                "wave11_ms_tok": round(base_ms, 2),
                "wave13_tok_s": round(w13_tps, 2),
                "wave13_ms_tok": round(w13_ms, 2),
                "ms_saved": ms_saved,
            })

        all_tau_results.append({
            "cold_prune_tau": tau,
            "use_c2f": use_c2f,
            "vram_alloc_gb": round(vram_alloc_gb, 3),
            "vram_reserved_gb": round(vram_res_gb, 3),
            "vram_within_9_65_gb": vram_ok,
            "pinned_ram_gb": round(pinned_gb, 3),
            "zero_split_capture": zs_cap,
            "wave13_capture": w13_cap,
            "prompts": prompt_rows,
            "ctx_sweep": ctx_sweep,
        })

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "budget_gb": args.budget_gb,
        "trunk_vram_experts": engine.loader.n_vram_experts_per_layer,
        "max_ctx": args.max_ctx,
        "lookahead_topk": args.lookahead_topk,
        "ring_mb": w13.ring_mb,
        "q5_hc": args.q5_hc,
        "q5_stats": q5_stats,
        "freqs_file": os.path.basename(freqs_path),
        "load_time_s": round(load_s, 2),
        "zipf_repack": repack_stats,
        "results_by_tau": all_tau_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    engine.close()


if __name__ == "__main__":
    main()
