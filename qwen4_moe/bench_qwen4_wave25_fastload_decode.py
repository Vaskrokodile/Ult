"""Wave 25 Benchmark: `< 8 s` Flat-Binary Cold Startup + `W2_G128 v3` + `208/256` VRAM (`99.84%` hit rate)
on RTX 3060 12 GB + 16 GB RAM for `Qwen4-35B-A3B-UD-IQ2_S`!

Measures:
  1. **Exact Cold Startup Time (`s`)**: from process start (line 1!) through Python/PyTorch imports,
     flat-binary slab streaming (`backbone`, `64` Native VRAM, `144` W2_G128 VRAM, `48` Pinned RAM),
     `Qwen4MoEEngine` init, and 2-Graph CUDAGraph capture — ready to decode!
  2. **Non-Speculative `B=1` Decode (`tok/s`)** on `E:\\strata_bench\\prompts\\{prose,code}.tok`
     for BOTH `Full Q5_K` and `C2F-128` across `Wave25A` (`min_k=4, mass=0.80, qsa=1024`) and
     `Wave25B` (`min_k=4, mass=0.78, qsa=512`).
  3. **Multi-Context Sweep (`512 / 32K / 128K`)** + VRAM (`GiB`) + Pinned RAM (`GiB`).
  4. **W2_G128 v3 vs v2 Numerical Equivalence Unit Test (`cos > 0.9999`)**.

Saves full JSON report to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave25_fastload_results.json`.
"""

from __future__ import annotations

import time as _time

_T_PROC_START = _time.perf_counter()

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, List

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch  # noqa: E402

from gpu_lock import gpu_lock  # noqa: E402
from qwen4_cold_w2_v3_kernels import unit_test_and_bench_w2_v3  # noqa: E402
from qwen4_fast_loader import (  # noqa: E402
    DEFAULT_FAST_CACHE_DIR,
    FastQwen4Wave25Engine,
    load_tok_file,
)

_T_IMPORTS_DONE = _time.perf_counter()

RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave25_fastload_results.json")
PROMPTS_TOK = [
    ("Prose", r"E:\strata_bench\prompts\prose.tok"),
    ("Code", r"E:\strata_bench\prompts\code.tok"),
]
CONTEXT_LENGTHS = [512, 32768, 131072]

CONFIGS = [
    {"name": "Wave25A_208Exp_W2v3_MinK4_Mass0.80_QSA1024", "min_k": 4, "top_mass": 0.80, "qsa_top_k": 1024},
    {"name": "Wave25B_208Exp_W2v3_MinK4_Mass0.78_QSA512", "min_k": 4, "top_mass": 0.78, "qsa_top_k": 512},
]


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 25 Fast-Load + W2_G128 v3 Decode Benchmark")
    p.add_argument("--cache-dir", type=str, default=DEFAULT_FAST_CACHE_DIR)
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--keep-exact-top", type=int, default=1)
    p.add_argument("--modes", type=str, default="c2f,full")
    args = p.parse_args()

    modes_req = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    import_s = _T_IMPORTS_DONE - _T_PROC_START

    with gpu_lock("decode-kernel-god"):
        assert torch.cuda.is_available(), "CUDA is required!"

        # =====================================================================
        # 1. PURE COLD LOAD + CUDAGRAPH CAPTURE TIMING (FIRST GPU OPERATION!)
        # =====================================================================
        t_load_start = _time.perf_counter()
        w25 = FastQwen4Wave25Engine(
            cache_dir=args.cache_dir,
            max_ctx=args.max_ctx,
            cold_prune_tau=args.cold_prune_tau,
            keep_exact_top=args.keep_exact_top,
            top6_mass=CONFIGS[0]["top_mass"],
            min_k=CONFIGS[0]["min_k"],
            qsa_top_k=CONFIGS[0]["qsa_top_k"],
            use_w2_v3=True,
            async_pinned=True,
            verbose=True,
        )
        cap0 = w25.capture_graphs(capture_c2f=("c2f" in modes_req))
        torch.cuda.synchronize(w25.device)
        t_ready = _time.perf_counter()

        load_plus_capture_s = t_ready - t_load_start
        total_cold_startup_s = import_s + load_plus_capture_s
        mem0 = w25.vram_report()

        print(
            f"\n==========================================================================\n"
            f"  WAVE 25 ROUND 2 COLD STARTUP RESULT (Win32 NO_BUFFERING + Async Tier-3!):\n"
            f"    Python+PyTorch imports : {import_s:.2f} s\n"
            f"    Flat-binary loader     : {w25.loader_timing['total_loader_s']:.2f} s "
            f"(tok={w25.loader_timing['tokenizer_s']:.2f}s, bb={w25.loader_timing['backbone_h2d_s']:.2f}s, "
            f"nat={w25.loader_timing['native_exp_h2d_s']:.2f}s, w2={w25.loader_timing['w2_exp_h2d_s']:.2f}s, "
            f"pin_alloc={w25.loader_timing['pinned_ram_s']:.2f}s [async bg])\n"
            f"    Engine init            : {w25.loader_timing['engine_init_s']:.2f} s\n"
            f"    CUDAGraph capture      : {cap0['capture_time_s']:.2f} s\n"
            f"    Load+Capture (Ready!)  : {load_plus_capture_s:.2f} s\n"
            f"    TOTAL COLD STARTUP     : {total_cold_startup_s:.2f} s (vs 130.5s Python / 25-42s Strata!)\n"
            f"    Memory                 : VRAM={mem0['vram_allocated_gb']:.3f} GiB alloc / "
            f"{mem0['vram_reserved_gb']:.3f} GiB res | PinnedRAM={mem0['pinned_ram_gb']:.3f} GiB\n"
            f"    Experts in VRAM        : {w25.w2_tier_stats['total_vram_per_layer']}/256 "
            f"({w25.w2_tier_stats['native_vram_per_layer']} Native + {w25.w2_tier_stats['w2_vram_per_layer']} W2_G128, "
            f"hit_rate={w25.w2_tier_stats['combined_vram_hit_rate']*100:.2f}%)\n"
            f"==========================================================================\n",
            flush=True,
        )

        # Ensure background Tier-3 Pinned-RAM thread finishes before full benchmark sweep
        pinned_bg_s = w25.wait_pinned_ready()
        print(f"  [Async Tier-3 Pinned-RAM] Background load completed in {pinned_bg_s:.2f} s (overlapped with engine init + capture!)", flush=True)

        # Load exact Strata benchmark .tok prompts
        prompt_ids_map = [(label, path, load_tok_file(path)) for label, path in PROMPTS_TOK]

        # =====================================================================
        # 2. DECODE BENCHMARK: PROSE & CODE (.tok) + 512 / 32K / 128K SWEEP
        # =====================================================================
        all_cfg_results: List[Dict[str, Any]] = []
        for idx_cfg, cfg in enumerate(CONFIGS):
            cname = cfg["name"]
            min_k = int(cfg["min_k"])
            top_mass = float(cfg["top_mass"])
            qsa_k = int(cfg["qsa_top_k"])

            if idx_cfg > 0:
                w25.set_routing(top_mass=top_mass, min_k=min_k, qsa_top_k=qsa_k)
                cap_stats = w25.capture_graphs(capture_c2f=("c2f" in modes_req))
            else:
                cap_stats = cap0
            cur_mem = w25.vram_report()

            mode_entries: Dict[str, Any] = {}
            for mode_key in modes_req:
                use_c2f = (mode_key == "c2f")
                if use_c2f and w25.engine._c2f_head is None:
                    continue
                mode_name = f"{cname}_{'C2F128' if use_c2f else 'FullQ5K'}"

                print(
                    f"\n--------------------------------------------------------------------------\n"
                    f"  CONFIG: {mode_name} | min_k={min_k} | mass={top_mass:.2f} | qsa={qsa_k}\n"
                    f"--------------------------------------------------------------------------",
                    flush=True,
                )

                # Warmup 8 steps
                _ = w25.generate_from_ids(prompt_ids_map[0][2][:8], max_new_tokens=8, use_c2f=use_c2f)

                prompt_rows: List[Dict[str, Any]] = []
                real_pool: List[int] = []
                for label, tok_path, pids in prompt_ids_map:
                    got = w25.generate_from_ids(pids, max_new_tokens=args.max_new, use_c2f=use_c2f)
                    real_pool.extend(got["generated_ids"])
                    print(
                        f"  [{mode_name} | {label}] {got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms/tok) | "
                        f"K_avg={got['k_avg']:.2f} | W2/L={got['w2_hits_per_layer']:.2f} | "
                        f"VRAM={got['vram_gb']:.3f} GiB | Pin={got['pinned_ram_gb']:.3f} GiB",
                        flush=True,
                    )
                    print(f"    Snippet: {got['generated_text'][:180].replace(chr(10), ' ')}", flush=True)
                    prompt_rows.append({
                        "label": label,
                        "tok_path": tok_path,
                        "prompt_tokens": got["prompt_tokens"],
                        "generated_tokens": got["generated_tokens"],
                        "tok_s": got["tok_s"],
                        "ms_tok": got["ms_tok"],
                        "k_avg": got["k_avg"],
                        "w2_hits_per_layer": got["w2_hits_per_layer"],
                        "generated_text": got["generated_text"],
                    })

                # Multi-context sweep (512 / 32K / 128K)
                if not real_pool:
                    real_pool = [100, 200, 300]
                n_pool = len(real_pool)
                ctx_sweep: List[Dict[str, Any]] = []
                print(f"  [{mode_name}] Context Sweep (512 / 32K / 128K):", flush=True)
                for ctx in CONTEXT_LENGTHS:
                    seed_len = min(ctx, w25.max_ctx - 40)
                    w25.seed_kv_context(seed_len)
                    for w in range(4):
                        w25.decode_step(real_pool[w % n_pool], use_c2f=use_c2f)
                    torch.cuda.synchronize(w25.device)

                    w25.engine._d_k_accum.zero_()
                    w25._d_w2_hits_accum.zero_()
                    t0 = _time.perf_counter()
                    for m in range(32):
                        w25.decode_step(real_pool[(4 + m) % n_pool], use_c2f=use_c2f)
                    torch.cuda.synchronize(w25.device)
                    dt = _time.perf_counter() - t0

                    tok_s = round(32.0 / max(dt, 1e-9), 2)
                    ms_tok = round((dt * 1000.0) / 32.0, 2)
                    k_avg_ctx = round(float(w25.engine._d_k_accum.item()) / float(32 * w25.engine.n_layers), 2)
                    w2_l = round(float(w25._d_w2_hits_accum.item()) / float(32 * w25.engine.n_layers), 2)
                    cur_vram = round(torch.cuda.memory_allocated(w25.device) / (1024 ** 3), 3)
                    print(
                        f"    ctx={ctx:>6d} | {tok_s:>7.2f} tok/s ({ms_tok:>5.2f} ms/tok) | "
                        f"K_avg={k_avg_ctx:.2f} | W2/L={w2_l:.2f} | VRAM={cur_vram:.3f} GiB",
                        flush=True,
                    )
                    ctx_sweep.append({
                        "ctx": ctx,
                        "tok_s": tok_s,
                        "ms_tok": ms_tok,
                        "k_avg": k_avg_ctx,
                        "w2_hits_per_layer": w2_l,
                        "vram_gb": cur_vram,
                    })

                mode_entries[mode_name] = {
                    "use_c2f": use_c2f,
                    "prompts": prompt_rows,
                    "ctx_sweep": ctx_sweep,
                }

            all_cfg_results.append({
                "name": cname,
                "min_k": min_k,
                "top_mass": top_mass,
                "qsa_top_k": qsa_k,
                "memory": cur_mem,
                "capture": cap_stats,
                "modes": mode_entries,
            })

        # Close engine to free VRAM before standalone W2 v3 vs v2 unit test
        w25_tier = w25.w2_tier_stats
        w25_timing = w25.loader_timing
        w25.close()
        del w25
        torch.cuda.empty_cache()

        # =====================================================================
        # 3. STANDALONE W2_G128 v3 vs v2 UNIT TEST (`cos > 0.9999`)
        # =====================================================================
        print("\n=== Running W2_G128 v3 vs v2 Unit Test & Cold-GDDR6 Microbench ===", flush=True)
        w2_v3_unit = unit_test_and_bench_w2_v3()

        e_free_gb = round(shutil.disk_usage("E:\\").free / (1024 ** 3), 2)
        payload = {
            "gpu": torch.cuda.get_device_name(0),
            "cold_startup": {
                "python_pytorch_import_s": round(import_s, 3),
                "loader_breakdown_s": w25_timing,
                "capture_s": cap0["capture_time_s"],
                "load_plus_capture_s": round(load_plus_capture_s, 3),
                "total_cold_startup_from_proc_start_s": round(total_cold_startup_s, 3),
                "async_pinned_bg_s": round(pinned_bg_s, 3),
            },
            "memory": mem0,
            "w2_tier_stats": w25_tier,
            "w2_v3_unit_test": w2_v3_unit,
            "e_drive_free_gb": e_free_gb,
            "configs": all_cfg_results,
        }
        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[SAVED] {RESULTS_JSON} (E: free={e_free_gb:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
