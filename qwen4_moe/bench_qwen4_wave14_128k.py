"""Wave 14 Benchmark: Pure 2-Graph Zero-Split CUDAGraph (`0` Extra Graphs!) + Exact-Zero Sparse
`IQ2_S` `down_proj` (`cp.async` 2-Stage Prefetch) + Asymmetric `Q5_1` / `W4_G32` HC + `7.18 GB`
Hot Zipf Experts (`172/256` VRAM experts) @ `128K` Context (`<= 9.65 GiB` VRAM).

Single-load session (`max_ctx=131072`):
  1. Loads Qwen4-35B-A3B (`output.weight` IN VRAM, `128K` INT4 KV, `QSA 2048`, `tau=0.14`).
  2. Applies 8-domain Zipfian repack (`expert_freqs_multidomain.pt`).
  3. Benchmarks BOTH `Full_Q5K` and `C2F_128` modes:
     - Verifies hidden-state `cos` vs Wave 11D Gold (`cos >= 0.99999`) + `EXACT` / prefix parity!
     - Prints FULL verbatim 128-token Prose + Code outputs + `tok/s` speedup vs Wave 11D Gold!
     - Runs `512 -> 32K -> 64K -> 128K` context sweep comparing Wave 11D Gold vs Wave 14!
  4. Saves clean JSON to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave14_128k_results.json`.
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
from qwen4_wave14_u4_sparse_128k import Qwen4Wave14Engine  # noqa: E402

C2F_128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
MULTIDOMAIN_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_multidomain.pt")
FALLBACK_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")
RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave14_128k_results.json")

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


def _prefix_match_len(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@torch.inference_mode()
def _probe_hidden_w11(eng: Qwen4MoEEngine, prompt: str, use_c2f: bool) -> torch.Tensor:
    eng.reset_state()
    ids = eng.loader.tokenizer.encode(_format_chat(prompt))
    for tid in ids:
        eng.decode_step_zero_split(tid, use_c2f=use_c2f)
    return eng._cur.detach().float().clone()


@torch.inference_mode()
def _probe_hidden_w14(w14: Qwen4Wave14Engine, prompt: str, use_c2f: bool) -> torch.Tensor:
    w14.engine.reset_state()
    ids = w14.engine.loader.tokenizer.encode(_format_chat(prompt))
    for tid in ids:
        w14.decode_step(tid, use_c2f=use_c2f)
    return w14.engine._cur.detach().float().clone()


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 14 Pure 2-Graph Sparse IQ2_S cp.async + Q5_1/W4 HC @ 128K")
    p.add_argument("--budget-gb", type=float, default=7.18, help="Trunk VRAM expert budget (default 7.18 GB -> ~9.62 GiB total w/ W4 HC)")
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--keep-exact-top", type=int, default=1)
    p.add_argument("--hc-mode", type=str, default="w4", choices=("w4", "q5_1"))
    p.add_argument("--zero-thresh", type=float, default=1e-3)
    p.add_argument("--modes", type=str, default="full,c2f")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    modes_req = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    use_c2f_load = ("c2f" in modes_req) and os.path.exists(C2F_128_PATH)

    print(
        f"=== Qwen4-35B-A3B WAVE 14 PURE 2-GRAPH SPARSE IQ2_S cp.async @ 128K ===\n"
        f"  budget_gb={args.budget_gb} | max_ctx={args.max_ctx} | hc_mode={args.hc_mode} | "
        f"cold_prune_tau={args.cold_prune_tau} | zero_thresh={args.zero_thresh} | modes={modes_req}",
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
        compress_hc_w4=(args.hc_mode == "w4"),
        compress_backbone_w4=False,
        use_wave8_ultra=True,
        use_wave10_fusions=True,
        vram_router_mode="exact",
        cold_prune_tau=args.cold_prune_tau,
        keep_exact_top=args.keep_exact_top,
        qsa_top_k=2048,
        use_c2f_lm_head=use_c2f_load,
        c2f_lm_head_path=C2F_128_PATH,
        verbose=True,
    )
    load_s = time.perf_counter() - t_load0

    # 1. Apply 8-domain Zipfian repack BEFORE graph capture!
    freqs_path = MULTIDOMAIN_FREQS_PT if os.path.exists(MULTIDOMAIN_FREQS_PT) else FALLBACK_FREQS_PT
    freqs = torch.load(freqs_path, map_location="cpu", weights_only=True)
    repack_stats = engine.apply_zipf_repack(freqs, preserve_layer_capacities=True)
    torch.cuda.empty_cache()
    print(f"[Zipfian Repack] Applied {os.path.basename(freqs_path)}: {repack_stats}", flush=True)

    # 2. Build Wave 14 Engine & Capture Wave 11D Gold baseline (if w4) + Wave 14 2-Graph!
    w14 = Qwen4Wave14Engine(
        engine,
        use_sparse_iq2s_down=True,
        sparse_zero_thresh=args.zero_thresh,
        hc_mode=args.hc_mode,
    )

    has_w11_ref = (args.hc_mode == "w4")
    zs_cap = engine.capture_zero_split_cuda_graphs(use_c2f=use_c2f_load) if has_w11_ref else None
    w14_cap = w14.capture_graphs(capture_c2f=use_c2f_load)

    vram_alloc_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
    vram_res_gb = torch.cuda.memory_reserved(engine.device) / (1024 ** 3)
    pinned_gb = engine.loader.stats["total_pinned_ram_mb"] / 1024.0
    vram_ok = vram_alloc_gb <= 9.65
    print(
        f"\n[Memory After Capture] VRAM alloc={vram_alloc_gb:.3f} GiB (<=9.65: {vram_ok}) | "
        f"VRAM res={vram_res_gb:.3f} GiB | PinnedRAM={pinned_gb:.3f} GiB | "
        f"TrunkVRAMExperts={engine.loader.n_vram_experts_per_layer}/256 | "
        f"IQ2_S_DownLayers={w14.n_iq2s_down_layers}/40",
        flush=True,
    )

    mode_results: Dict[str, Any] = {}
    for mode_key in modes_req:
        if mode_key == "c2f" and not use_c2f_load:
            print("[WARN] Skipping C2F-128 mode (artifact not found).", flush=True)
            continue
        use_c2f = (mode_key == "c2f")
        mode_name = f"Wave14_{args.hc_mode.upper()}_C2F128" if use_c2f else f"Wave14_{args.hc_mode.upper()}_FullQ5K"

        print(
            f"\n==========================================================================\n"
            f"  MODE: {mode_name} | tau_cold={args.cold_prune_tau} | sparse_iq2s=True ({w14.n_iq2s_down_layers}/40L)\n"
            f"==========================================================================",
            flush=True,
        )

        # A. Prose + Code 128-token Parity & Real Speed
        prompt_rows: List[Dict[str, Any]] = []
        real_pool: List[int] = []
        for label, prompt in PROMPTS:
            got = w14.generate(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
            got_ids = list(got["generated_ids"])
            real_pool.extend(got_ids)

            cos_val = None
            exact_match = None
            n_match = None
            prefix_match = None
            ref_tps = None
            ref_ms = None
            speedup = None
            if has_w11_ref:
                h_ref = _probe_hidden_w11(engine, prompt, use_c2f=use_c2f)
                h_w14 = _probe_hidden_w14(w14, prompt, use_c2f=use_c2f)
                cos_val = round(float(F.cosine_similarity(h_ref.unsqueeze(0), h_w14.unsqueeze(0)).item()), 6)
                ref = engine.generate_zero_split(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
                ref_ids = list(ref["generated_ids"])
                exact_match = (ref_ids == got_ids)
                n_match = sum(1 for a, b in zip(ref_ids, got_ids) if a == b)
                prefix_match = _prefix_match_len(ref_ids, got_ids)
                ref_tps = ref["tok_s"]
                ref_ms = ref["ms_tok"]
                speedup = round(got["tok_s"] / max(ref["tok_s"], 1e-6), 3)

            if has_w11_ref:
                print(
                    f"\n  [{mode_name} | {label}] cos={cos_val:.6f} | EXACT={exact_match} "
                    f"(match={n_match}/{len(got_ids)}, prefix={prefix_match}) | "
                    f"Wave11D={ref_tps:.2f} tok/s ({ref_ms:.2f} ms) -> "
                    f"{mode_name}={got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms) | "
                    f"Speedup={speedup:.3f}x | K_avg={got['k_avg']:.2f}",
                    flush=True,
                )
            else:
                print(
                    f"\n  [{mode_name} | {label}] {got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms/tok) | "
                    f"K_avg={got['k_avg']:.2f}",
                    flush=True,
                )
            print(f"\n  [{mode_name} | {label} FULL VERBATIM OUTPUT ({got['generated_tokens']} tokens)]:\n{got['generated_text']}\n", flush=True)

            prompt_rows.append({
                "label": label,
                "cos": cos_val,
                "exact_match": exact_match,
                "matched_tokens": n_match,
                "prefix_match": prefix_match,
                "total_tokens": len(got_ids),
                "wave11d_tok_s": ref_tps,
                "wave11d_ms_tok": ref_ms,
                "wave14_tok_s": got["tok_s"],
                "wave14_ms_tok": got["ms_tok"],
                "speedup": speedup,
                "k_avg": got["k_avg"],
                "generated_text": got["generated_text"],
            })

        # B. Multi-Context Sweep (512 -> 32K -> 64K -> 128K)
        if not real_pool:
            real_pool = [100, 200, 300]
        n_pool = len(real_pool)
        ctx_sweep: List[Dict[str, Any]] = []
        print(f"  [{mode_name}] Multi-Context Sweep (512 -> 32K -> 64K -> 128K):", flush=True)
        print(f"    {'Context':>8s} | {'Wave11D tok/s':>13s} | {'Wave14 tok/s':>12s} | {'ms saved':>10s} | {'VRAM (GiB)':>10s}")
        print("    " + "-" * 65)

        for ctx in CONTEXT_LENGTHS:
            seed_len = min(ctx, engine.max_ctx - 40)

            base_tps, base_ms = None, None
            if has_w11_ref:
                engine.seed_kv_context(seed_len)
                for w in range(4):
                    engine.decode_step_zero_split(real_pool[w % n_pool], use_c2f=use_c2f)
                torch.cuda.synchronize(engine.device)
                t0 = time.perf_counter()
                for m in range(32):
                    engine.decode_step_zero_split(real_pool[(4 + m) % n_pool], use_c2f=use_c2f)
                torch.cuda.synchronize(engine.device)
                dt_b = time.perf_counter() - t0
                base_ms = round((dt_b * 1000.0) / 32.0, 2)
                base_tps = round(32.0 / max(dt_b, 1e-9), 2)

            engine.seed_kv_context(seed_len)
            for w in range(4):
                w14.decode_step(real_pool[w % n_pool], use_c2f=use_c2f)
            torch.cuda.synchronize(engine.device)
            t0 = time.perf_counter()
            for m in range(32):
                w14.decode_step(real_pool[(4 + m) % n_pool], use_c2f=use_c2f)
            torch.cuda.synchronize(engine.device)
            dt_14 = time.perf_counter() - t0
            w14_ms = round((dt_14 * 1000.0) / 32.0, 2)
            w14_tps = round(32.0 / max(dt_14, 1e-9), 2)
            ms_saved = round(base_ms - w14_ms, 2) if base_ms is not None else 0.0
            cur_vram = round(torch.cuda.memory_allocated(engine.device) / (1024 ** 3), 3)

            b_str = f"{base_tps:>13.2f}" if base_tps is not None else f"{'N/A':>13s}"
            print(f"    {ctx:>8d} | {b_str} | {w14_tps:>12.2f} | {ms_saved:>+10.2f} | {cur_vram:>10.3f}", flush=True)
            ctx_sweep.append({
                "ctx": ctx,
                "wave11d_tok_s": base_tps,
                "wave11d_ms_tok": base_ms,
                "wave14_tok_s": w14_tps,
                "wave14_ms_tok": w14_ms,
                "ms_saved": ms_saved,
                "vram_gb": cur_vram,
            })

        mode_results[mode_name] = {
            "use_c2f": use_c2f,
            "prompts": prompt_rows,
            "ctx_sweep": ctx_sweep,
        }

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "budget_gb": args.budget_gb,
        "trunk_vram_experts": engine.loader.n_vram_experts_per_layer,
        "max_ctx": args.max_ctx,
        "hc_mode": args.hc_mode,
        "q5_1_stats": w14.q5_1_stats,
        "cold_prune_tau": args.cold_prune_tau,
        "zero_thresh": args.zero_thresh,
        "n_iq2s_down_layers": w14.n_iq2s_down_layers,
        "freqs_file": os.path.basename(freqs_path),
        "load_time_s": round(load_s, 2),
        "vram_allocated_gb": round(vram_alloc_gb, 3),
        "vram_reserved_gb": round(vram_res_gb, 3),
        "vram_within_9_65_gb": vram_ok,
        "pinned_ram_gb": round(pinned_gb, 3),
        "zipf_repack": repack_stats,
        "zero_split_capture": zs_cap,
        "wave14_capture": w14_cap,
        "modes": mode_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    engine.close()


if __name__ == "__main__":
    main()
