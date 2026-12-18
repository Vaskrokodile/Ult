"""Wave 24 Benchmark: All-256-W2 `blk.40` MTP (`K=3/M=4` & `K=2/M=3`) + Coalesced `M=4` Native/W2_G128 v2
Verification + Zero-VRAM Suffix-Trie Hybrid Drafter on `E:\\strata_bench\\prompts\\{prose,code,pp512}.tok`
and `512 -> 128K` (`131,072`) Context!

ALWAYS serializes GPU access via `from gpu_lock import gpu_lock; with gpu_lock("mtp-spec-god"):`.
Saves full empirical JSON to `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave24_mtp_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch

from gpu_lock import gpu_lock  # noqa: E402
from qwen4_mtp_w2_kernels import DEFAULT_MTP_W2_BIN  # noqa: E402
from qwen4_wave24_mtp_w2_turbo import (  # noqa: E402
    DEFAULT_W2_208_BIN,
    Qwen4Wave24MTPW2TurboEngine,
)

PROMPTS_DIR = Path(r"E:\strata_bench\prompts")
RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave24_mtp_results.json")
CONTEXT_LENGTHS = [512, 32768, 65536, 131072]


def load_tok_file(path: Path) -> List[int]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def greedy_parity(got_ids: List[int], ref_ids: List[int]) -> Dict[str, Any]:
    n = min(len(got_ids), len(ref_ids))
    matched = sum(1 for i in range(n) if got_ids[i] == ref_ids[i])
    prefix = 0
    for i in range(n):
        if got_ids[i] == ref_ids[i]:
            prefix += 1
        else:
            break
    return {
        "exact_match": bool(len(got_ids) == len(ref_ids) and matched == n),
        "matched_tokens": matched,
        "prefix_match": prefix,
        "total_tokens": n,
    }


@torch.inference_mode()
def run_context_sweep(
    w24: Qwen4Wave24MTPW2TurboEngine,
    real_pool: List[int],
    mean_real_tau: float,
    use_c2f: bool,
    drafter_use_c2f: bool = False,
    n_cycles: int = 16,
) -> List[Dict[str, Any]]:
    """Measure real end-to-end speculative cycle latency (blk.40 K-draft + M-verify + rollback + sync)
    at 512, 32K, 64K, and 128K context!"""
    eng = w24.engine
    mtp = w24.mtp
    K = w24.K
    M = w24.M
    n_pool = max(1, len(real_pool))
    rows: List[Dict[str, Any]] = []

    print(f"    {'Context':>8s} | {'ms/cyc':>8s} | {'tau':>6s} | {'eff tok/s':>10s} | {'u_nat':>6s} | {'u_w2':>6s} | {'VRAM (GiB)':>10s}", flush=True)
    print("    " + "-" * 72, flush=True)

    for ctx in CONTEXT_LENGTHS:
        seed_len = min(ctx, w24.max_ctx - 80)
        w24.seed_kv_context(seed_len)
        h_trunk = eng._res_hc.clone()

        # Warmup 2 cycles
        for c in range(2):
            s_tok = real_pool[c % n_pool]
            start_pos = eng.cur_pos
            drafts = mtp.drafter.draft_k_tokens(s_tok, h_trunk, start_pos=start_pos - 1, K=K, use_c2f=drafter_use_c2f)
            v_toks = [s_tok] + drafts
            _, h_m = w24.verify_m_zero_malloc(v_toks, start_pos=start_pos, use_c2f=use_c2f)
            mtp.rollback_to(accepted=1, start_pos=start_pos, verified_tokens=v_toks)
            mtp.drafter.sync_after_commit(v_toks, h_m, start_pos=start_pos, n_acc_drafts=0)
            h_trunk.copy_(h_m[0])
        torch.cuda.synchronize(w24.device)

        mtp._d_unique_accum.zero_()
        mtp._d_u_w2_accum.zero_()
        t0 = time.perf_counter()
        for c in range(n_cycles):
            s_tok = real_pool[(2 + c) % n_pool]
            start_pos = eng.cur_pos
            drafts = mtp.drafter.draft_k_tokens(s_tok, h_trunk, start_pos=start_pos - 1, K=K, use_c2f=drafter_use_c2f)
            v_toks = [s_tok] + drafts
            _, h_m = w24.verify_m_zero_malloc(v_toks, start_pos=start_pos, use_c2f=use_c2f)
            mtp.rollback_to(accepted=1, start_pos=start_pos, verified_tokens=v_toks)
            mtp.drafter.sync_after_commit(v_toks, h_m, start_pos=start_pos, n_acc_drafts=0)
            h_trunk.copy_(h_m[0])
        torch.cuda.synchronize(w24.device)
        dt = time.perf_counter() - t0

        ms_cyc = (dt * 1000.0) / float(n_cycles)
        eff_ms_tok = ms_cyc / max(mean_real_tau, 1.0)
        eff_tok_s = 1000.0 / max(eff_ms_tok, 1e-6)
        u_nat = float(mtp._d_unique_accum.item()) / float(n_cycles * eng.n_layers)
        u_w2 = float(mtp._d_u_w2_accum.item()) / float(n_cycles * eng.n_layers)
        cur_vram = round(torch.cuda.memory_allocated(w24.device) / (1024 ** 3), 3)

        print(
            f"    {ctx:>8d} | {ms_cyc:>8.2f} | {mean_real_tau:>6.3f} | {eff_tok_s:>10.2f} | "
            f"{u_nat:>6.2f} | {u_w2:>6.2f} | {cur_vram:>10.3f}",
            flush=True,
        )
        rows.append({
            "ctx": ctx,
            "seed_len": seed_len,
            "cycles": n_cycles,
            "ms_cycle": round(ms_cyc, 2),
            "mean_real_tau": round(mean_real_tau, 3),
            "eff_ms_tok": round(eff_ms_tok, 2),
            "eff_tok_s": round(eff_tok_s, 2),
            "u_nat_avg": round(u_nat, 2),
            "u_w2_avg": round(u_w2, 2),
            "vram_gb": cur_vram,
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 24 All-256-W2 blk.40 MTP + Suffix-Trie Benchmark")
    p.add_argument("--w2-bin", type=str, default=DEFAULT_W2_208_BIN)
    p.add_argument("--mtp-w2-bin", type=str, default=DEFAULT_MTP_W2_BIN)
    p.add_argument("--n-nat", type=int, default=64)
    p.add_argument("--n-w2", type=int, default=136)
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--k-list", type=str, default="3,2", help="Comma-separated K values to test (e.g. 3,2)")
    p.add_argument("--modes", type=str, default="full,full_c2fdraft", help="Comma-separated modes: full,full_c2fdraft,c2f")
    p.add_argument("--top-mass", type=float, default=0.80)
    p.add_argument("--min-k", type=int, default=4)
    p.add_argument("--qsa-top-k", type=int, default=512)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--vram-router-mode", type=str, default="vram_tail")
    p.add_argument("--drafter-c2f", action="store_true", help="Force C2F-128 LM head in blk.40 drafter for all modes")
    p.add_argument("--out-json", type=str, default=os.path.join(_THIS_DIR, "qwen4_wave24_mtp_r2_results.json"))
    args = p.parse_args()

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    modes_req = [m.strip().lower() for m in args.modes.split(",") if m.strip()]

    prompt_specs: List[Tuple[str, List[int]]] = [
        ("prose", load_tok_file(PROMPTS_DIR / "prose.tok")),
        ("code", load_tok_file(PROMPTS_DIR / "code.tok")),
        ("pp512", load_tok_file(PROMPTS_DIR / "pp512.tok")),
    ]

    with gpu_lock("mtp-spec-god", timeout_s=1800.0):
        assert torch.cuda.is_available(), "CUDA is required!"
        print(
            f"=== QWEN4-35B-A3B WAVE 24: ALL-256-W2 blk.40 MTP + COALESCED M=4 W2 v2 + SUFFIX-TRIE ===\n"
            f"  GPU={torch.cuda.get_device_name(0)} | n_nat={args.n_nat} + n_w2={args.n_w2} ({args.n_nat+args.n_w2}/256 VRAM)\n"
            f"  K_list={k_list} | modes={modes_req} | top_mass={args.top_mass} | min_k={args.min_k} | qsa={args.qsa_top_k}\n"
            f"  max_ctx={args.max_ctx} | max_new={args.max_new}",
            flush=True,
        )

        w24 = Qwen4Wave24MTPW2TurboEngine(
            w2_bin_path=args.w2_bin,
            mtp_w2_bin_path=args.mtp_w2_bin,
            n_nat_per_layer=args.n_nat,
            n_w2_per_layer=args.n_w2,
            max_ctx=args.max_ctx,
            K=k_list[0],
            cold_prune_tau=args.cold_prune_tau,
            vram_router_mode=args.vram_router_mode,
            top_mass=args.top_mass,
            min_k=args.min_k,
            qsa_top_k=args.qsa_top_k,
            verbose=True,
        )

        need_c2f = any(m in ("c2f", "full_c2fdraft") for m in modes_req) or args.drafter_c2f
        cap_init = w24.capture_all_graphs(capture_c2f=need_c2f)
        mem = w24.vram_report()
        print(
            f"\n[Memory] VRAM alloc={mem['vram_allocated_gb']:.3f} GiB (<=9.80: {mem['vram_within_9_80_gb']}) | "
            f"VRAM res={mem['vram_reserved_gb']:.3f} GiB | "
            f"PinnedRAM={mem['pinned_ram_gb']:.3f} GiB (<=2.70: {mem['pinned_within_2_70_gb']}) | "
            f"TrunkVRAM={w24.w2_tier_stats['total_vram_per_layer']:.0f}/256 | blk.40=256/256 W2_G128",
            flush=True,
        )

        # 1. Compute Wave 23 non-speculative reference on the SAME loaded weights for exact greedy parity!
        ref_by_ver_c2f: Dict[bool, Dict[str, Dict[str, Any]]] = {}
        ver_c2f_needed = sorted(set(m == "c2f" for m in modes_req))
        for use_c2f_ref in ver_c2f_needed:
            if use_c2f_ref and w24.engine._c2f_head is None:
                continue
            _ = w24.generate_non_spec_from_ids(prompt_specs[0][1][:16], max_new_tokens=8, use_c2f=use_c2f_ref)
            ref_by_ver_c2f[use_c2f_ref] = {}
            print(f"\n[Wave23 Non-Spec Reference | verify={'c2f' if use_c2f_ref else 'full'}]", flush=True)
            for label, pids in prompt_specs:
                r = w24.generate_non_spec_from_ids(pids, max_new_tokens=args.max_new, use_c2f=use_c2f_ref)
                ref_by_ver_c2f[use_c2f_ref][label] = r
                print(
                    f"  [{label:5s}] W23 non-spec: {r['tok_s']:6.2f} tok/s ({r['ms_tok']:5.2f} ms/tok) | "
                    f"gen={r['generated_tokens']} toks",
                    flush=True,
                )

        all_k_results: Dict[str, Any] = {}

        for idx_k, K_val in enumerate(k_list):
            if idx_k > 0:
                w24.switch_k(K_val, capture_c2f=need_c2f)
            cur_mem = w24.vram_report()
            k_key = f"K{K_val}_M{K_val + 1}"
            mode_results: Dict[str, Any] = {}

            for mode_key in modes_req:
                use_c2f = (mode_key == "c2f")
                draft_c2f = bool(mode_key in ("c2f", "full_c2fdraft") or args.drafter_c2f)
                if (use_c2f or draft_c2f) and w24.engine._c2f_head is None:
                    continue
                if mode_key == "full_c2fdraft":
                    tag = "FullQ5K_C2FDraft"
                elif use_c2f:
                    tag = "C2F128"
                else:
                    tag = "FullQ5K"
                mode_label = f"Wave24R2_{k_key}_{tag}"
                print(
                    f"\n==========================================================================\n"
                    f"  {mode_label} | VRAM={cur_mem['vram_allocated_gb']:.3f} GiB | "
                    f"Pin={cur_mem['pinned_ram_gb']:.3f} GiB | verify_c2f={use_c2f} | draft_c2f={draft_c2f}\n"
                    f"==========================================================================",
                    flush=True,
                )

                # Warmup
                _ = w24.generate_from_ids(prompt_specs[0][1][:16], max_new_tokens=8, use_c2f=use_c2f, drafter_use_c2f=draft_c2f, use_suffix_trie=True)

                prompt_rows: List[Dict[str, Any]] = []
                real_pool: List[int] = []
                taus: List[float] = []

                for label, pids in prompt_specs:
                    got = w24.generate_from_ids(pids, max_new_tokens=args.max_new, use_c2f=use_c2f, drafter_use_c2f=draft_c2f, use_suffix_trie=True)
                    ref = ref_by_ver_c2f[use_c2f][label]
                    par = greedy_parity(got["generated_ids"], ref["generated_ids"])
                    speedup = round(got["tok_s"] / max(ref["tok_s"], 1e-6), 3)
                    real_pool.extend(got["generated_ids"])
                    taus.append(got["tau"])

                    print(
                        f"\n  [{mode_label} | {label:5s}] {got['tok_s']:6.2f} tok/s ({got['ms_tok']:5.2f} ms/tok) | "
                        f"vs W23={speedup:.2f}x ({ref['tok_s']:.2f}) | alpha={got['alpha']*100:.1f}% | "
                        f"tau={got['tau']:.3f} | trie_hits={got['trie_hits']}/{got['cycles']} | "
                        f"u_nat={got['u_nat_avg']:.2f}, u_w2={got['u_w2_avg']:.2f} | "
                        f"parity={par['prefix_match']}/{par['total_tokens']} (exact={par['exact_match']})",
                        flush=True,
                    )
                    preview = got["generated_text"][:280].replace("\n", "\\n")
                    print(f"    text: {preview}", flush=True)

                    prompt_rows.append({
                        "label": label,
                        "prompt_tokens": got["prompt_tokens"],
                        "generated_tokens": got["generated_tokens"],
                        "w23_non_spec_tok_s": ref["tok_s"],
                        "w24_tok_s": got["tok_s"],
                        "w24_ms_tok": got["ms_tok"],
                        "speedup_vs_w23": speedup,
                        "alpha": got["alpha"],
                        "tau": got["tau"],
                        "cycles": got["cycles"],
                        "trie_hits": got["trie_hits"],
                        "trie_misses": got["trie_misses"],
                        "trie_alpha": got["trie_alpha"],
                        "k_avg": got["k_avg"],
                        "u_nat_avg": got["u_nat_avg"],
                        "u_w2_avg": got["u_w2_avg"],
                        "w2_hits_per_cycle_layer": got["w2_hits_per_cycle_layer"],
                        "parity": par,
                        "vram_gb": got["vram_gb"],
                        "pinned_ram_gb": got["pinned_ram_gb"],
                        "generated_text": got["generated_text"],
                    })

                mean_tau = sum(taus) / max(1, len(taus))
                print(f"\n  [{mode_label}] Context Sweep (512 -> 32K -> 64K -> 128K, mean_real_tau={mean_tau:.3f}):", flush=True)
                ctx_sweep = run_context_sweep(w24, real_pool, mean_tau, use_c2f=use_c2f, drafter_use_c2f=draft_c2f, n_cycles=16)

                mode_results[mode_label] = {
                    "use_c2f": use_c2f,
                    "mean_real_tau": round(mean_tau, 3),
                    "prompts": prompt_rows,
                    "context_sweep": ctx_sweep,
                }

            all_k_results[k_key] = {
                "K": K_val,
                "M": K_val + 1,
                "memory": cur_mem,
                "modes": mode_results,
            }

        payload = {
            "gpu": torch.cuda.get_device_name(0),
            "w2_bin": args.w2_bin,
            "mtp_w2_bin": args.mtp_w2_bin,
            "n_nat_per_layer": args.n_nat,
            "n_w2_per_layer": args.n_w2,
            "max_ctx": args.max_ctx,
            "top_mass": args.top_mass,
            "min_k": args.min_k,
            "qsa_top_k": args.qsa_top_k,
            "cold_prune_tau": args.cold_prune_tau,
            "load_time_s": round(w24.load_time_s, 2),
            "w2_tier_stats": w24.w2_tier_stats,
            "capture_init": cap_init,
            "memory_init": mem,
            "results_by_K": all_k_results,
        }
        out_json = args.out_json
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[SAVED] {out_json}", flush=True)
        w24.close()


if __name__ == "__main__":
    main()
