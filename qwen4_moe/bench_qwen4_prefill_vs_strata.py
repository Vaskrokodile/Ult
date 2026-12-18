"""End-to-End Fidelity & Speed Benchmark: Chunked Tensor-Core Prefill + Prefix Cache vs Strata.

Targets Qwen4-35B-A3B-UD-IQ2_S on NVIDIA RTX 3060 12 GB (sm_86) + 16 GB RAM.
Always acquires `E:\\tmp\\gpu_bench.lock` via `gpu_lock("prefill-titan")`.
Saves full verified JSON results to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_chunked_prefill_results.json`.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

from gpu_lock import gpu_lock  # noqa: E402
from qwen4_wave17_w2cold_2graph import Qwen4Wave17W2ColdEngine  # noqa: E402
from qwen4_chunked_prefill import Qwen4ChunkedPrefill  # noqa: E402
from qwen4_prefix_cache import Qwen4PrefixCache  # noqa: E402

PROMPTS_DIR = r"E:\strata_bench\prompts"
RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_chunked_prefill_r2_results.json")

STRATA_BASELINE = {
    "pp512_tok_s": 16.84,
    "pp512_s": 30.35,
    "pp4096_tok_s": 782.38,
    "pp4096_s": 5.23,
    "multiturn_followup_ttft_s": 0.50,
    "wave23_tok_by_tok_pp512_tok_s": 70.96,
    "wave23_tok_by_tok_pp4096_tok_s": 75.01,
}


def _load_tok_file(name: str) -> List[int]:
    path = os.path.join(PROMPTS_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip()
    return [int(x) for x in txt.split(",") if x.strip()]


def _get_process_rss_gb() -> float:
    """Return current process RSS in GiB on Windows without external dependencies."""
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.WinDLL("kernel32.dll")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi.dll")
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    hproc = k32.GetCurrentProcess()
    if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / (1024.0 ** 3)
    return 0.0


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().view(-1)
    bf = b.detach().float().view(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _wait_for_free_vram(min_free_mib: int = 9800, timeout_s: float = 900.0) -> None:
    import subprocess
    t0 = time.perf_counter()
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            ).strip()
            free_mib = int(out.splitlines()[0].strip())
            if free_mib >= min_free_mib:
                return
        except Exception:
            return
        if (time.perf_counter() - t0) > timeout_s:
            return
        time.sleep(5.0)


def main() -> None:
    print("[Bench] Waiting for GPU VRAM >= 9.8 GiB free & acquiring GPU lock (prefill-titan)...", flush=True)
    _wait_for_free_vram(min_free_mib=9800)
    with gpu_lock("prefill-titan"):
        print("[Bench] GPU lock acquired! Loading Qwen4Wave17W2ColdEngine...", flush=True)
        w17 = Qwen4Wave17W2ColdEngine(
            max_ctx=32768,
            cold_prune_tau=0.14,
            keep_exact_top=1,
            verbose=True,
        )
        w17.capture_graphs(capture_c2f=True)

        prefiller = Qwen4ChunkedPrefill(w17, chunk_size=512, moe_batch_experts=16, ple_workers=8)
        prefix_cache = Qwen4PrefixCache(max_ram_mb=512.0)
        tok = w17.engine.loader.tokenizer

        torch.cuda.reset_peak_memory_stats(w17.device)

        prose_ids = _load_tok_file("prose.tok")
        pp512_ids = _load_tok_file("pp512.tok")
        pp4096_ids = _load_tok_file("pp4096.tok")
        pp16384_ids = _load_tok_file("pp16384.tok")
        print(
            f"[Bench] Loaded prompts: prose={len(prose_ids)}, pp512={len(pp512_ids)}, "
            f"pp4096={len(pp4096_ids)}, pp16384={len(pp16384_ids)}",
            flush=True,
        )

        # Warmup chunked prefill kernels (compiles/warms cuBLAS + NVRTC PTX)
        print("[Bench] Warming up chunked prefill kernels...", flush=True)
        prefiller.prefill(prose_ids, reset=True, chunk_size=512, use_c2f=False)
        torch.cuda.synchronize(w17.device)

        # =====================================================================
        # 1. Numerical Fidelity Verification (Chunked vs Token-by-Token)
        # =====================================================================
        print("\n=== 1. NUMERICAL FIDELITY (Chunked vs Token-by-Token) ===", flush=True)
        fidelity_results: Dict[str, Any] = {}

        for name, ids in (("prose", prose_ids), ("pp512", pp512_ids)):
            # Reference: token-by-token Wave 17 decode_step
            w17.engine.reset_state()
            t_ref0 = time.perf_counter()
            ref_next = ids[-1]
            for tid in ids:
                ref_next = w17.decode_step(tid, use_c2f=False)
            torch.cuda.synchronize(w17.device)
            ref_s = time.perf_counter() - t_ref0
            ref_hidden = w17.engine._cur.detach().float().clone()

            # Candidate: Chunked Tensor-Core Prefill
            cp_next, cp_hidden, cp_stats = prefiller.prefill(ids, reset=True, chunk_size=512, use_c2f=False)
            cos = _cosine(ref_hidden, cp_hidden)

            # Decode 32 tokens after chunked prefill to verify coherent continuation!
            gen_ids = [cp_next]
            cur_id = cp_next
            for _ in range(31):
                if cur_id == tok.eos_token_id:
                    break
                cur_id = w17.decode_step(cur_id, use_c2f=False)
                gen_ids.append(cur_id)
            decoded_text = tok.decode(gen_ids, skip_special_tokens=True)

            fidelity_results[name] = {
                "n_tokens": len(ids),
                "cos_hidden": round(cos, 6),
                "ref_top1_id": ref_next,
                "chunked_top1_id": cp_next,
                "top1_match": bool(ref_next == cp_next),
                "ref_tok_s": round(len(ids) / max(ref_s, 1e-9), 2),
                "chunked_tok_s": cp_stats["tok_s"],
                "speedup_vs_ref": round((len(ids) / max(cp_stats["prefill_s"], 1e-9)) / (len(ids) / max(ref_s, 1e-9)), 2),
                "sample_decode_32tok": decoded_text[:200],
            }
            print(
                f"  [{name} ({len(ids)} tok)] cos={cos:.6f} | top1_match={ref_next == cp_next} "
                f"({cp_next} vs {ref_next}) | ref={fidelity_results[name]['ref_tok_s']} tok/s -> "
                f"chunked={cp_stats['tok_s']} tok/s ({fidelity_results[name]['speedup_vs_ref']}x)",
                flush=True,
            )
            print(f"    sample decode: {decoded_text[:140]!r}", flush=True)

        # =====================================================================
        # 2. Fresh Prefill Speed Sweep (prose, pp512, pp4096, pp16384)
        # =====================================================================
        print("\n=== 2. FRESH CHUNKED PREFILL BENCHMARKS ===", flush=True)
        fresh_results: Dict[str, Any] = {}

        # Test chunk_size=1024 vs 2048 on pp4096 (keeps peak VRAM <= 10.5 GiB!)
        pp4096_sweep: Dict[str, Any] = {}
        best_cs = 2048
        best_tps = -1.0
        for cs in (1024, 2048):
            gc.collect()
            torch.cuda.empty_cache()
            _, _, st = prefiller.prefill(pp4096_ids, reset=True, chunk_size=cs, use_c2f=False)
            pp4096_sweep[f"chunk_{cs}"] = st
            print(
                f"  [pp4096 chunk={cs:4d}] {st['tok_s']:8.2f} tok/s | TTFT={st['prefill_s']:.4f} s | "
                f"VRAM={st['vram_allocated_gb']:.3f} GiB (res {st['vram_reserved_gb']:.3f} GiB)",
                flush=True,
            )
            if st["tok_s"] > best_tps:
                best_tps = st["tok_s"]
                best_cs = cs
        print(f"  -> Selected optimal chunk_size={best_cs}", flush=True)

        for name, ids in (
            ("prose", prose_ids),
            ("pp512", pp512_ids),
            ("pp4096", pp4096_ids),
            ("pp16384", pp16384_ids),
        ):
            gc.collect()
            torch.cuda.empty_cache()
            _, _, st = prefiller.prefill(ids, reset=True, chunk_size=best_cs, use_c2f=False)
            fresh_results[name] = st
            print(
                f"  [{name:7s} ({len(ids):5d} tok)] {st['tok_s']:8.2f} tok/s | TTFT={st['prefill_s']:7.4f} s | "
                f"VRAM={st['vram_allocated_gb']:.3f} GiB (res {st['vram_reserved_gb']:.3f} GiB)",
                flush=True,
            )

        # Quick 1-chunk profile on pp512 (512 tok) including MoE sub-breakdown!
        prefiller.prefill(pp512_ids, reset=True, chunk_size=512, use_c2f=False, profile=True)
        prof_512 = getattr(prefiller, "_last_profile", {})
        moe_prof_512 = getattr(prefiller, "_last_moe_profile", {})
        print(f"  [Profile pp512 ms] {prof_512}", flush=True)
        print(f"  [MoE Sub-Profile pp512 ms] {moe_prof_512}", flush=True)

        # =====================================================================
        # 2B. Optional Adaptive-K Prefill Mode (min_k=4, top_mass=0.80)
        # =====================================================================
        print("\n=== 2B. ADAPTIVE-K PREFILL MODE (min_k=4, top_mass=0.80) ===", flush=True)
        adaptive_results: Dict[str, Any] = {}
        # Verify fidelity on pp512 vs Exact K=8 chunked prefill
        exact_512_next, exact_512_h, _ = prefiller.prefill(pp512_ids, reset=True, chunk_size=512, use_c2f=False)
        adapt_512_next, adapt_512_h, adapt_512_st = prefiller.prefill(
            pp512_ids, reset=True, chunk_size=512, use_c2f=False, adaptive_top_mass=0.80, adaptive_min_k=4
        )
        adapt_512_cos = _cosine(exact_512_h, adapt_512_h)
        adaptive_results["pp512"] = {
            **adapt_512_st,
            "cos_vs_exact_k8": round(adapt_512_cos, 6),
            "top1_match_vs_exact": bool(adapt_512_next == exact_512_next),
            "top1_id": adapt_512_next,
        }
        print(
            f"  [adapt pp512  ] {adapt_512_st['tok_s']:8.2f} tok/s | TTFT={adapt_512_st['prefill_s']:.4f} s | "
            f"cos={adapt_512_cos:.6f} | top1_match={adapt_512_next == exact_512_next} ({adapt_512_next} vs {exact_512_next})",
            flush=True,
        )
        for name, ids in (("pp4096", pp4096_ids), ("pp16384", pp16384_ids)):
            gc.collect()
            torch.cuda.empty_cache()
            _, _, ast = prefiller.prefill(
                ids, reset=True, chunk_size=best_cs, use_c2f=False, adaptive_top_mass=0.80, adaptive_min_k=4
            )
            adaptive_results[name] = ast
            print(
                f"  [adapt {name:7s}] {ast['tok_s']:8.2f} tok/s | TTFT={ast['prefill_s']:7.4f} s | "
                f"VRAM={ast['vram_allocated_gb']:.3f} GiB",
                flush=True,
            )

        # =====================================================================
        # 3. Multi-Turn Prefix Cache Benchmark (4,096 cached + 64 new tokens)
        # =====================================================================
        print("\n=== 3. MULTI-TURN PREFIX CACHE (4,096 cached + 64 new tokens) ===", flush=True)
        prefix_cache.clear()
        followup_64 = pp16384_ids[4096 : 4096 + 64]
        turn2_ids = pp4096_ids + followup_64  # 4,160 tokens (98.46% prefix overlap!)

        # Turn 1: fresh 4,096 prefill + auto-snapshot to Pinned RAM
        _, _, t1_stats = prefix_cache.prefill_with_cache(
            prefiller, pp4096_ids, chunk_size=best_cs, use_c2f=False, auto_save=True
        )
        print(
            f"  [Turn 1 (4096 tok)] TTFT={t1_stats['ttft_s']:.4f} s | "
            f"snapshot={t1_stats['snapshot_mb']:.2f} MiB in {t1_stats['snapshot_ms']:.2f} ms",
            flush=True,
        )

        # Turn 2 (Exact K=8): restore 4,096 state + delta-prefill 64 new tokens!
        t2_next, t2_hidden, t2_stats = prefix_cache.prefill_with_cache(
            prefiller, turn2_ids, chunk_size=best_cs, use_c2f=True, auto_save=False
        )
        print(
            f"  [Turn 2 Exact K=8 (4096+64)] hit={t2_stats['hit_ratio']*100:.2f}% | "
            f"restore={t2_stats['restore_ms']:.2f} ms | delta_prefill={t2_stats['delta_prefill_ms']:.2f} ms | "
            f"TOTAL TTFT={t2_stats['ttft_s']:.4f} s ({t2_stats['ttft_s']*1000:.1f} ms!)",
            flush=True,
        )

        # Turn 2 (Adaptive-K min_k=4, mass=0.80): restore 4,096 state + delta-prefill 64 new tokens!
        t2a_next, t2a_hidden, t2a_stats = prefix_cache.prefill_with_cache(
            prefiller, turn2_ids, chunk_size=best_cs, use_c2f=True, auto_save=False,
            adaptive_top_mass=0.80, adaptive_min_k=4,
        )
        t2a_cos = _cosine(t2_hidden, t2a_hidden)
        print(
            f"  [Turn 2 Adapt-K   (4096+64)] hit={t2a_stats['hit_ratio']*100:.2f}% | "
            f"restore={t2a_stats['restore_ms']:.2f} ms | delta_prefill={t2a_stats['delta_prefill_ms']:.2f} ms | "
            f"TOTAL TTFT={t2a_stats['ttft_s']:.4f} s ({t2a_stats['ttft_s']*1000:.1f} ms!) | "
            f"cos={t2a_cos:.5f} | top1_match={t2a_next == t2_next}",
            flush=True,
        )

        # Verify Turn 2 numerical fidelity vs fresh 4,160-token prefill!
        fresh_t2_next, fresh_t2_hidden, _ = prefiller.prefill(
            turn2_ids, reset=True, chunk_size=best_cs, use_c2f=False
        )
        t2_cos = _cosine(fresh_t2_hidden, t2_hidden)
        print(
            f"  [Turn 2 Fidelity vs Fresh 4160] cos={t2_cos:.6f} | top1_match={t2_next == fresh_t2_next} "
            f"({t2_next} vs {fresh_t2_next})",
            flush=True,
        )

        # =====================================================================
        # 4. Peak Memory & Summary Report
        # =====================================================================
        peak_vram_alloc_gb = round(torch.cuda.max_memory_allocated(w17.device) / (1024 ** 3), 3)
        peak_vram_res_gb = round(torch.cuda.max_memory_reserved(w17.device) / (1024 ** 3), 3)
        rss_gb = round(_get_process_rss_gb(), 3)

        summary = {
            "strata_baseline": STRATA_BASELINE,
            "optimal_chunk_size": best_cs,
            "fidelity": fidelity_results,
            "pp4096_chunk_sweep": pp4096_sweep,
            "fresh_prefill": fresh_results,
            "profile_pp512_ms": prof_512,
            "moe_subprofile_pp512_ms": moe_prof_512,
            "adaptive_k_prefill": adaptive_results,
            "multiturn_prefix_cache": {
                "turn1_4096": t1_stats,
                "turn2_4096_plus_64": t2_stats,
                "turn2_adaptive_4096_plus_64": {**t2a_stats, "cos_vs_exact": round(t2a_cos, 6), "top1_match": bool(t2a_next == t2_next)},
                "turn2_cos_vs_fresh": round(t2_cos, 6),
                "turn2_top1_match": bool(t2_next == fresh_t2_next),
            },
            "memory": {
                "peak_vram_allocated_gb": peak_vram_alloc_gb,
                "peak_vram_reserved_gb": peak_vram_res_gb,
                "process_rss_gb": rss_gb,
                "vram_within_10_5_gb": bool(peak_vram_alloc_gb <= 10.5),
            },
            "speedups_vs_strata": {
                "pp512_vs_strata": round(fresh_results["pp512"]["tok_s"] / STRATA_BASELINE["pp512_tok_s"], 2),
                "pp4096_vs_strata": round(fresh_results["pp4096"]["tok_s"] / STRATA_BASELINE["pp4096_tok_s"], 2),
                "multiturn_ttft_vs_strata": round(STRATA_BASELINE["multiturn_followup_ttft_s"] / max(t2_stats["ttft_s"], 1e-6), 2),
            },
        }

        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print("\n=== SUMMARY vs STRATA ===", flush=True)
        print(f"  pp512  : {fresh_results['pp512']['tok_s']:.2f} tok/s ({fresh_results['pp512']['prefill_s']:.3f} s) vs Strata 16.84 tok/s ({summary['speedups_vs_strata']['pp512_vs_strata']}x!)", flush=True)
        print(f"  pp4096 : {fresh_results['pp4096']['tok_s']:.2f} tok/s ({fresh_results['pp4096']['prefill_s']:.3f} s) vs Strata 782.38 tok/s ({summary['speedups_vs_strata']['pp4096_vs_strata']}x!)", flush=True)
        print(f"  pp16384: {fresh_results['pp16384']['tok_s']:.2f} tok/s ({fresh_results['pp16384']['prefill_s']:.3f} s)", flush=True)
        print(f"  Turn 2 : {t2_stats['ttft_s']:.4f} s TTFT (restore {t2_stats['restore_ms']:.1f} ms) vs Strata 0.50 s ({summary['speedups_vs_strata']['multiturn_ttft_vs_strata']}x!)", flush=True)
        print(f"  Peak VRAM: {peak_vram_alloc_gb:.3f} GiB alloc / {peak_vram_res_gb:.3f} GiB res | Process RSS: {rss_gb:.3f} GiB", flush=True)
        print(f"  Saved JSON: {RESULTS_JSON}", flush=True)

        prefiller.close()
        w17.close()


if __name__ == "__main__":
    main()
