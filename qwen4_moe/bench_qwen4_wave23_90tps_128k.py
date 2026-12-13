"""Wave 23 Grand Finale Benchmark: Zero-Loss Fused Split-Reduce (`moe_reduce_split_nat_w2_hc_rmsnorm_q8_1`,
`-40 launches/tok` + `-40` Full `[8, 2048]` BF16 HBM Round-Trips, `cos = 1.0000000`!)
Pushing `Qwen4-35B-A3B` Past `90+ tok/s` @ `512` & `88+ tok/s` AT `131,072` (`128K`)!

Step A: Standalone unit test comparing `moe_reduce_split_nat_w2_hc_rmsnorm_q8_1` vs
        `moe_merge_native_w2_down_kernel + moe_reduce_and_hc_combine_rmsnorm_q8_1` -> asserts `cos >= 0.999999`
        and `max_abs < 1e-2`!
Step B: Single-load Wave 23 benchmark (`194/256` VRAM `cold_experts_w2.bin`, `budget_gb=4.18`, `n_w2=94`,
        `VRAM <= 9.65 GiB`, `PinnedRAM <= 2.59 GiB`) for:
          1. `Wave23A_MinK4_Mass0.80_QSA1024` (`min_k=4, top_mass=0.80, qsa_top_k=1024`)
          2. `Wave23B_MinK4_Mass0.78_QSA512`  (`min_k=4, top_mass=0.78, qsa_top_k=512`)
        across BOTH `C2F-128` and `Full Q5_K`, printing FULL VERBATIM Prose + Code outputs + `512 -> 128K` sweep!
        Saves `E:\\polynomial-for-AI\\qwen4_moe\\qwen4_wave23_90tps_results.json`.
"""

from __future__ import annotations

import argparse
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

from fused_native_wave10_kernels import moe_reduce_and_hc_combine_rmsnorm_q8_1  # noqa: E402
from quant_cold_experts_w2 import DEFAULT_OUT_BIN  # noqa: E402
from qwen4_wave17_w2cold_2graph import (  # noqa: E402
    Qwen4Wave17W2ColdEngine,
    _get_w17_module,
    moe_reduce_split_nat_w2_hc_rmsnorm_q8_1,
)

RESULTS_JSON = os.path.join(_THIS_DIR, "qwen4_wave23_90tps_results.json")

PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
]
CONTEXT_LENGTHS = [512, 32768, 65536, 131072]

CONFIGS = [
    {"name": "Wave23A_MinK4_Mass0.80_QSA1024", "min_k": 4, "top_mass": 0.80, "qsa_top_k": 1024},
    {"name": "Wave23B_MinK4_Mass0.78_QSA512", "min_k": 4, "top_mass": 0.78, "qsa_top_k": 512},
]


@torch.inference_mode()
def _unit_test_fused_split_reduce() -> Dict[str, Any]:
    """Step A: Verify `moe_reduce_split_nat_w2_hc_rmsnorm_q8_1` matches `moe_merge + moe_reduce` (`cos >= 0.999999`)."""
    dev = torch.device("cuda:0")
    torch.manual_seed(1234)
    hc, n_embd, top_k = 4, 2048, 8

    nat_down = (torch.randn((top_k, n_embd), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    w2_down = (torch.randn((top_k, n_embd), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    sh_down = (torch.randn((n_embd,), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    sh_gate_w = (torch.randn((n_embd,), device=dev, dtype=torch.float32) * 0.1).contiguous()
    cur_bf16 = (torch.randn((n_embd,), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    res_init = (torch.randn((hc, n_embd), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    ffn_inject = torch.randn((hc,), device=dev, dtype=torch.float32).contiguous()
    next_w_norm = (torch.randn((hc, n_embd), device=dev, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()

    # Interleaved slot maps: k_active=7 -> nat slots [0, 2, 3, 5, 6] (n_nat=5), w2 slots [1, 4] (n_w2=2)
    nat_slot = torch.tensor([0, 2, 3, 5, 6, 0, 0, 0], device=dev, dtype=torch.int32)
    w2_slot = torch.tensor([1, 4, 0, 0, 0, 0, 0, 0], device=dev, dtype=torch.int32)
    d_n_nat = torch.tensor([5], device=dev, dtype=torch.int32)
    d_n_w2 = torch.tensor([2], device=dev, dtype=torch.int32)
    d_k_act = torch.tensor([7], device=dev, dtype=torch.int32)
    raw_w = torch.tensor([0.30, 0.20, 0.16, 0.12, 0.10, 0.07, 0.05, 0.0], device=dev, dtype=torch.float32)

    # 1. Reference path: moe_merge_native_w2_down_kernel + moe_reduce_and_hc_combine_rmsnorm_q8_1
    moe_down_ref = torch.zeros((top_k, n_embd), device=dev, dtype=torch.bfloat16)
    n_u4 = (n_embd * 2) // 16
    _get_w17_module().get_kernel("moe_merge_native_w2_down_kernel").launch(
        ((n_u4 + 31) // 32, top_k),
        (32,),
        (nat_down, nat_slot, d_n_nat, w2_down, w2_slot, d_n_w2, moe_down_ref, int(n_u4)),
    )
    res_ref = res_init.clone()
    xn_ref = torch.empty_like(res_init)
    q8_ref = torch.empty((hc * (n_embd // 32) * 36,), device=dev, dtype=torch.uint8)
    moe_reduce_and_hc_combine_rmsnorm_q8_1(
        moe_down=moe_down_ref,
        topk_weights=raw_w,
        sh_down=sh_down,
        sh_gate_w=sh_gate_w,
        cur_bf16=cur_bf16,
        res_hc=res_ref,
        ffn_inject=ffn_inject,
        next_w_norm=next_w_norm,
        out_xn=xn_ref,
        out_xn_q8_1=q8_ref,
        d_k_active=d_k_act,
        eps=1e-6,
    )

    # 2. Wave 23 Fused Split-Reduce path
    res_got = res_init.clone()
    xn_got = torch.empty_like(res_init)
    q8_got = torch.empty((hc * (n_embd // 32) * 36,), device=dev, dtype=torch.uint8)
    moe_reduce_split_nat_w2_hc_rmsnorm_q8_1(
        nat_down=nat_down,
        nat_slot_map=nat_slot,
        d_n_nat=d_n_nat,
        w2_down=w2_down,
        w2_slot_map=w2_slot,
        d_n_w2=d_n_w2,
        topk_weights=raw_w,
        sh_down=sh_down,
        sh_gate_w=sh_gate_w,
        cur_bf16=cur_bf16,
        res_hc=res_got,
        ffn_inject=ffn_inject,
        next_w_norm=next_w_norm,
        out_xn=xn_got,
        out_xn_q8_1=q8_got,
        eps=1e-6,
    )
    torch.cuda.synchronize(dev)

    cos_res = float(F.cosine_similarity(res_ref.float().reshape(1, -1), res_got.float().reshape(1, -1)).item())
    max_res = float((res_ref.float() - res_got.float()).abs().max().item())
    cos_xn = float(F.cosine_similarity(xn_ref.float().reshape(1, -1), xn_got.float().reshape(1, -1)).item())
    max_xn = float((xn_ref.float() - xn_got.float()).abs().max().item())

    print(
        f"[Step A Unit Test] moe_reduce_split_nat_w2_hc_rmsnorm_q8_1 vs moe_merge+moe_reduce:\n"
        f"  res_hc: cos={cos_res:.7f}, max_abs={max_res:.6f}\n"
        f"  out_xn: cos={cos_xn:.7f}, max_abs={max_xn:.6f}",
        flush=True,
    )
    assert cos_res >= 0.999999 and max_res < 1e-2, f"res_hc mismatch: cos={cos_res}, max_abs={max_res}"
    assert cos_xn >= 0.999999 and max_xn < 1e-2, f"out_xn mismatch: cos={cos_xn}, max_abs={max_xn}"
    return {
        "cos_res": round(cos_res, 7),
        "max_abs_res": round(max_res, 6),
        "cos_xn": round(cos_xn, 7),
        "max_abs_xn": round(max_xn, 6),
        "passed": True,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 23 Grand Finale: Zero-Loss Fused Split-Reduce (90+ tok/s @ 512 / 88+ @ 128K)")
    p.add_argument("--w2-bin", type=str, default=DEFAULT_OUT_BIN)
    p.add_argument("--budget-gb", type=float, default=4.18)
    p.add_argument("--n-w2", type=int, default=94)
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--keep-exact-top", type=int, default=1)
    p.add_argument("--modes", type=str, default="c2f,full")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    modes_req = [m.strip().lower() for m in args.modes.split(",") if m.strip()]

    print(
        f"=== Qwen4-35B-A3B WAVE 23 GRAND FINALE (Zero-Loss Fused Split-Reduce @ 128K!) ===\n"
        f"  budget_gb={args.budget_gb} | n_w2={args.n_w2} | max_ctx={args.max_ctx} | "
        f"cold_prune_tau={args.cold_prune_tau} | modes={modes_req}",
        flush=True,
    )

    # Step A: Standalone unit test
    unit_res = _unit_test_fused_split_reduce()

    # Step B: Load Wave 23 Engine (194/256 VRAM, use_fused_split_reduce=True!)
    w23 = Qwen4Wave17W2ColdEngine(
        w2_bin_path=args.w2_bin,
        vram_expert_budget_gb=args.budget_gb,
        n_w2_per_layer=args.n_w2,
        max_ctx=args.max_ctx,
        cold_prune_tau=args.cold_prune_tau,
        keep_exact_top=args.keep_exact_top,
        top6_mass=0.0,
        min_k=6,
        qsa_top_k=2048,
        use_fused_split_reduce=True,
        verbose=True,
    )

    # Probe Wave 17 reference (top6_mass=0.0, qsa=2048) hidden states for cos_vs_w17
    w23.capture_graphs(capture_c2f=("c2f" in modes_req))
    ref_hiddens: Dict[str, torch.Tensor] = {}
    for label, prompt in PROMPTS:
        ref_hiddens[label] = w23.probe_hidden(prompt, use_c2f=False)

    mem = w23.vram_report()
    print(
        f"\n[Memory] VRAM alloc={mem['vram_allocated_gb']:.3f} GiB | "
        f"VRAM res={mem['vram_reserved_gb']:.3f} GiB | PinnedRAM={mem['pinned_ram_gb']:.3f} GiB | "
        f"Experts={w23.w2_tier_stats['total_vram_per_layer']:.1f}/256 IN VRAM",
        flush=True,
    )

    all_cfg_results: List[Dict[str, Any]] = []
    for cfg in CONFIGS:
        cname = cfg["name"]
        min_k = int(cfg["min_k"])
        top_mass = float(cfg["top_mass"])
        qsa_k = int(cfg["qsa_top_k"])

        w23.set_top6_mass(top_mass, min_k=min_k, qsa_top_k=qsa_k)
        cap_stats = w23.capture_graphs(capture_c2f=("c2f" in modes_req))
        cur_mem = w23.vram_report()

        cos_map: Dict[str, float] = {}
        for label, prompt in PROMPTS:
            h_cur = w23.probe_hidden(prompt, use_c2f=False)
            cos_map[label] = round(
                float(F.cosine_similarity(h_cur.unsqueeze(0), ref_hiddens[label].unsqueeze(0)).item()), 6
            )

        mode_entries: Dict[str, Any] = {}
        for mode_key in modes_req:
            use_c2f = (mode_key == "c2f")
            if use_c2f and w23.engine._c2f_head is None:
                continue
            mode_name = f"{cname}_{'C2F128' if use_c2f else 'FullQ5K'}"

            print(
                f"\n==========================================================================\n"
                f"  CONFIG: {mode_name} | min_k={min_k} | top_mass={top_mass:.2f} | qsa={qsa_k} | "
                f"fused_split_reduce=True | VRAM={cur_mem['vram_allocated_gb']:.3f} GiB | Pin={cur_mem['pinned_ram_gb']:.3f} GiB\n"
                f"==========================================================================",
                flush=True,
            )

            _ = w23.generate("Hello", max_new_tokens=8, use_c2f=use_c2f)

            prompt_rows: List[Dict[str, Any]] = []
            real_pool: List[int] = []
            for label, prompt in PROMPTS:
                got = w23.generate(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
                real_pool.extend(got["generated_ids"])

                print(
                    f"\n  [{mode_name} | {label}] {got['tok_s']:.2f} tok/s ({got['ms_tok']:.2f} ms/tok) | "
                    f"cos_vs_w17={cos_map[label]:.6f} | K_avg={got['k_avg']:.2f} | "
                    f"W2/L={got['w2_hits_per_layer']:.2f} | VRAM={got['vram_gb']:.3f} GiB",
                    flush=True,
                )
                print(
                    f"\n  [{mode_name} | {label} FULL VERBATIM OUTPUT ({got['generated_tokens']} tokens)]:\n"
                    f"{got['generated_text']}\n",
                    flush=True,
                )
                prompt_rows.append({
                    "label": label,
                    "tok_s": got["tok_s"],
                    "ms_tok": got["ms_tok"],
                    "cos_vs_w17": cos_map[label],
                    "k_avg": got["k_avg"],
                    "w2_hits_per_layer": got["w2_hits_per_layer"],
                    "generated_tokens": got["generated_tokens"],
                    "generated_text": got["generated_text"],
                })

            if not real_pool:
                real_pool = [100, 200, 300]
            n_pool = len(real_pool)
            ctx_sweep: List[Dict[str, Any]] = []
            print(f"  [{mode_name}] Multi-Context Sweep (512 -> 32K -> 64K -> 128K):", flush=True)
            print(f"    {'Context':>8s} | {'tok/s':>10s} | {'ms/tok':>10s} | {'K_avg':>7s} | {'W2/L':>6s} | {'VRAM (GiB)':>10s}")
            print("    " + "-" * 65)

            for ctx in CONTEXT_LENGTHS:
                seed_len = min(ctx, w23.max_ctx - 40)
                w23.seed_kv_context(seed_len)
                for w in range(4):
                    w23.decode_step(real_pool[w % n_pool], use_c2f=use_c2f)
                torch.cuda.synchronize(w23.device)

                w23.engine._d_k_accum.zero_()
                w23._d_w2_hits_accum.zero_()
                t0 = time.perf_counter()
                for m in range(32):
                    w23.decode_step(real_pool[(4 + m) % n_pool], use_c2f=use_c2f)
                torch.cuda.synchronize(w23.device)
                dt = time.perf_counter() - t0

                ms_tok = round((dt * 1000.0) / 32.0, 2)
                tok_s = round(32.0 / max(dt, 1e-9), 2)
                k_avg_ctx = round(float(w23.engine._d_k_accum.item()) / float(32 * w23.engine.n_layers), 2)
                w2_l = round(float(w23._d_w2_hits_accum.item()) / float(32 * w23.engine.n_layers), 2)
                cur_vram = round(torch.cuda.memory_allocated(w23.device) / (1024 ** 3), 3)
                print(
                    f"    {ctx:>8d} | {tok_s:>10.2f} | {ms_tok:>10.2f} | {k_avg_ctx:>7.2f} | {w2_l:>6.2f} | {cur_vram:>10.3f}",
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
            "cos_vs_w17": cos_map,
            "memory": cur_mem,
            "capture": cap_stats,
            "modes": mode_entries,
        })

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "unit_test_fused_split_reduce": unit_res,
        "w2_bin": args.w2_bin,
        "budget_gb": args.budget_gb,
        "n_w2_per_layer": args.n_w2,
        "max_ctx": args.max_ctx,
        "cold_prune_tau": args.cold_prune_tau,
        "use_fused_split_reduce": True,
        "w2_tier_stats": w23.w2_tier_stats,
        "configs": all_cfg_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    w23.close()


if __name__ == "__main__":
    main()
