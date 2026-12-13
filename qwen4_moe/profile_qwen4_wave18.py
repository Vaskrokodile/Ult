"""Surgical CUDA-Event Profiler for Qwen4-35B-A3B Wave 18 (`128K` Context).

Prints exact GPU `us/tok` & `ms/tok` breakdown across ALL components:
  - HC Pre / Combine / Output-HC
  - DeltaNet (30L) vs QSA @ 128K (10L)
  - MoE Router + Split
  - Native MoE Gate+Up vs Down (with per-quant-type breakdown: IQ2_S / IQ3_XXS / IQ3_S / Q4_K!)
  - W2_G128 MoE Gate+Up vs Down
  - MoE Merge + Shared Expert + Reduce/Combine
  - LM Head (C2F-128 vs Full Q5_K)
  - End-to-end 2-Graph CUDAGraph Replay @ 128K (C2F-128 & Full Q5_K)

Usage:
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\qwen4_moe\\profile_qwen4_wave18.py
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch

from fused_arch_kernels import (  # noqa: E402
    hc_combine_and_rmsnorm_q8_1,
    hc_w4_up_and_mix_pre,
    moe_router_topk_vram_aware,
)
from fused_moe_w4_kernels import (  # noqa: E402
    moe_fused_gate_up_swiglu_q8_1,
)
from fused_native_wave10_kernels import (  # noqa: E402
    hc_w4_down_silu_q8_1,
    moe_reduce_and_hc_combine_rmsnorm_q8_1,
    shexp_q5k_dual_gate_up_swiglu_q8_1,
)
from ggml_gemv_kernels import (  # noqa: E402
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    moe_batched_gemv_gguf_q8_1,
    quantize_x_q8_1,
)
from quant_cold_experts_w2 import DEFAULT_OUT_BIN  # noqa: E402
from qwen4_cold_w2_kernels import (  # noqa: E402
    moe_batched_fused_gate_up_swiglu_w2_dp4a,
    moe_batched_gemv_w2_dp4a,
)
from qwen4_native_down_turbo import moe_native_down_k512_turbo  # noqa: E402
from qwen4_ops_kernels import (  # noqa: E402
    advance_d_pos,
    hc_rms_norm,
    moe_router_topk,
    moe_swiglu_fuse,
)
from qwen4_wave17_w2cold_2graph import (  # noqa: E402
    Qwen4Wave17W2ColdEngine,
    _get_w17_module,
)

_TYPE_NAMES = {
    GGML_TYPE_IQ2_S: "IQ2_S",
    GGML_TYPE_IQ3_XXS: "IQ3_XXS",
    GGML_TYPE_IQ3_S: "IQ3_S",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q5_K: "Q5_K",
}


class _EventTimer:
    def __init__(self) -> None:
        self.records: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def mark(self, name: str):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        self.records.append((name, e0, e1))
        return _EventScope(e0, e1)

    def summarize_ms(self) -> Dict[str, float]:
        torch.cuda.synchronize()
        totals: Dict[str, float] = collections.defaultdict(float)
        for name, e0, e1 in self.records:
            totals[name] += float(e0.elapsed_time(e1))
        return dict(totals)


class _EventScope:
    __slots__ = ("e0", "e1")

    def __init__(self, e0: torch.cuda.Event, e1: torch.cuda.Event) -> None:
        self.e0 = e0
        self.e1 = e1

    def __enter__(self) -> None:
        self.e0.record()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.e1.record()


@torch.inference_mode()
def profile_one_eager_step(
    w17: Qwen4Wave17W2ColdEngine,
    token_id: int,
    timer: _EventTimer,
) -> None:
    eng = w17.engine
    k_max = eng.top_k
    mod = _get_w17_module()

    with timer.mark("00_embed_init"):
        emb = eng._embed_token_bf16(int(token_id))
        eng._res_hc.copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))
        eng._ple_emb_gpu.zero_()

    for il in range(eng.n_layers):
        lw = eng.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts

        if il == 0:
            with timer.mark("01_hc_pre_and_norm"):
                hc_rms_norm(eng._res_hc, eng.hc_attn_norm_bf16[0], eps=eng.eps, out=eng._hc_xn)
                quantize_x_q8_1(eng._hc_xn.view(-1), eng._x_q8_8192)
                cur, attn_inj = eng._hc_pre_from_xn_q8_wave8(0, "hc_attn_down_inject.weight", "hc_attn_up.weight")
        else:
            if il == 1:
                with timer.mark("01_hc_pre_and_norm"):
                    if 1 in eng.ple_layers:
                        eng._run_ple_engram_from_static_gpu(1)
                    hc_rms_norm(eng._res_hc, eng.hc_attn_norm_bf16[1], eps=eng.eps, out=eng._hc_xn)
                    quantize_x_q8_1(eng._hc_xn.view(-1), eng._x_q8_8192)
                    cur, attn_inj = eng._hc_pre_from_xn_q8_wave8(1, "hc_attn_down_inject.weight", "hc_attn_up.weight")
            else:
                with timer.mark("01_hc_pre_and_norm"):
                    cur, attn_inj = eng._hc_pre_from_xn_q8_wave8(il, "hc_attn_down_inject.weight", "hc_attn_up.weight")

        if lw.kind == "DeltaNet":
            with timer.mark("02_deltanet_30L"):
                attn_out = eng._run_deltanet_layer_wave8(il, cur)
        else:
            with timer.mark("03_qsa_10L"):
                attn_out = eng._run_qsa_layer_wave8(il, cur)

        with timer.mark("01_hc_pre_and_norm"):
            hc_combine_and_rmsnorm_q8_1(
                eng._res_hc, attn_out, attn_inj, eng.hc_ffn_norm_bf16[il],
                out_xn=eng._hc_xn, out_xn_q8_1=eng._x_q8_8192, eps=eng.eps,
            )
            cur, ffn_inj = eng._hc_pre_from_xn_q8_wave8(il, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")

        # --- MoE FFN ---
        topk_ids = eng._topk_ids[:k_max]
        topk_weights = eng._topk_weights[:k_max]
        ht_g = exps["ffn_gate_exps.weight"]
        ht_u = exps["ffn_up_exps.weight"]
        ht_d = exps["ffn_down_exps.weight"]
        w2_ptrs = w17._w2_ptr_tables[il]

        with timer.mark("04_moe_router_split"):
            w_router_bf16 = eng.router_w_bf16.get(il)
            if w_router_bf16 is not None:
                torch.mv(w_router_bf16, cur, out=eng._router_logits_bf16)
                eng._router_logits.copy_(eng._router_logits_bf16)
            else:
                torch.mv(bb["ffn_gate_inp.weight"].data, cur.float(), out=eng._router_logits)

            if eng.cold_prune_tau <= 0.0 and eng.vram_router_mode == "exact" and eng.adaptive_topk_tau >= 1.0:
                moe_router_topk(
                    eng._router_logits, top_k=k_max, renorm=True, weights_scale=1.0,
                    topk_ids=topk_ids, topk_weights=topk_weights,
                )
                dk_arg: Optional[torch.Tensor] = None
            else:
                moe_router_topk_vram_aware(
                    eng._router_logits,
                    is_vram_mask=eng._is_vram_u8[il],
                    top_k=k_max,
                    min_k=eng.adaptive_topk_min_k,
                    tau_cum=eng.adaptive_topk_tau,
                    vram_only_tail=(eng.vram_router_mode in ("vram_tail", "vram_only")),
                    keep_top1_exact=(eng.vram_router_mode != "vram_only"),
                    vram_bonus=0.0,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    d_k_active=eng._d_k_active,
                    d_k_accum=eng._d_k_accum,
                    cold_prune_tau=eng.cold_prune_tau,
                    keep_exact_top=eng.keep_exact_top,
                )
                dk_arg = eng._d_k_active

            mod.get_kernel("moe_split_native_w2_kernel").launch(
                (1,),
                (32,),
                (
                    topk_ids,
                    dk_arg if dk_arg is not None else 0,
                    w17._is_w2_u8[il],
                    ht_g.ptr_table,
                    ht_u.ptr_table,
                    ht_d.ptr_table,
                    w2_ptrs["ffn_gate_exps.weight"],
                    w2_ptrs["ffn_up_exps.weight"],
                    w2_ptrs["ffn_down_exps.weight"],
                    w17._nat_ptrs_g,
                    w17._nat_ptrs_u,
                    w17._nat_ptrs_d,
                    w17._nat_slot_map,
                    w17._d_n_nat,
                    w17._w2_ptrs_g,
                    w17._w2_ptrs_u,
                    w17._w2_ptrs_d,
                    w17._w2_slot_map,
                    w17._d_n_w2,
                    w17._d_w2_hits_accum,
                    int(k_max),
                ),
            )

        tg_name = _TYPE_NAMES.get(ht_g.ggml_type_id, f"T{ht_g.ggml_type_id}")
        td_name = _TYPE_NAMES.get(ht_d.ggml_type_id, f"T{ht_d.ggml_type_id}")

        with timer.mark(f"05_nat_gate_up_{tg_name}"):
            moe_fused_gate_up_swiglu_q8_1(
                w17._nat_ptrs_g, w17._nat_ptrs_u, eng._x_q8_2048, eng._moe_act_q8[:k_max],
                ht_g.ggml_type_id, N_out=ht_g.N_out, K=ht_g.K, top_k=k_max, d_k_active=w17._d_n_nat,
            )

        with timer.mark(f"06_nat_down_{td_name}"):
            if ht_d.ggml_type_id == GGML_TYPE_Q4_K and ht_d.K == 512:
                moe_native_down_k512_turbo(
                    None, eng._moe_act_q8[:k_max], None, w17._nat_down,
                    ht_d.ggml_type_id, ht_d.N_out, ht_d.K, k_max, 0,
                    ptr_table=w17._nat_ptrs_d, d_k_active=w17._d_n_nat,
                )
            else:
                moe_batched_gemv_gguf_q8_1(
                    None, eng._moe_act_q8[:k_max], None, w17._nat_down,
                    ht_d.ggml_type_id, ht_d.N_out, ht_d.K, k_max, 0,
                    ptr_table=w17._nat_ptrs_d, d_k_active=w17._d_n_nat,
                )

        with timer.mark("07_w2_gate_up"):
            moe_batched_fused_gate_up_swiglu_w2_dp4a(
                w17._w2_ptrs_g, w17._w2_ptrs_u, eng._x_q8_2048, w17._w2_act_q8,
                N_out=ht_g.N_out, K=ht_g.K, top_k=k_max, group_size=w17.w2_group_size,
                d_k_active=w17._d_n_w2,
            )

        with timer.mark("08_w2_down"):
            moe_batched_gemv_w2_dp4a(
                w17._w2_ptrs_d, w17._w2_act_q8, w17._w2_down,
                N_out=ht_d.N_out, K=ht_d.K, top_k=k_max, group_size=w17.w2_group_size,
                x_is_per_slot=True, d_k_active=w17._d_n_w2,
            )

        with timer.mark("09_moe_merge"):
            n_u4 = (eng.n_embd * 2) // 16
            mod.get_kernel("moe_merge_native_w2_down_kernel").launch(
                ((n_u4 + 31) // 32, k_max),
                (32,),
                (
                    w17._nat_down,
                    w17._nat_slot_map,
                    w17._d_n_nat,
                    w17._w2_down,
                    w17._w2_slot_map,
                    w17._d_n_w2,
                    eng._moe_down[:k_max],
                    int(n_u4),
                ),
            )

        with timer.mark("10_shared_expert"):
            t_gsh = bb["ffn_gate_shexp.weight"]
            t_ush = bb["ffn_up_shexp.weight"]
            if t_gsh.ggml_type_id == GGML_TYPE_Q5_K and t_ush.ggml_type_id == GGML_TYPE_Q5_K:
                shexp_q5k_dual_gate_up_swiglu_q8_1(
                    t_gsh.data, t_ush.data, eng._x_q8_2048, eng._x_q8_512,
                    out_act_bf16=None, N_out=eng.n_ff_shexp, K=eng.n_embd,
                )
            else:
                eng._gemv_backbone_w45(il, "ffn_gate_shexp.weight", cur, eng._x_q8_2048, eng._sh_gate, eng.n_ff_shexp, eng.n_embd)
                eng._gemv_backbone_w45(il, "ffn_up_shexp.weight", cur, eng._x_q8_2048, eng._sh_up, eng.n_ff_shexp, eng.n_embd)
                moe_swiglu_fuse(eng._sh_gate, eng._sh_up, out=eng._sh_act)
                quantize_x_q8_1(eng._sh_act, eng._x_q8_512)
            eng._gemv_backbone_w45(il, "ffn_down_shexp.weight", eng._sh_act, eng._x_q8_512, eng._sh_down, eng.n_embd, eng.n_ff_shexp)

        next_norm = None if il == 0 else (eng.hc_attn_norm_bf16[il + 1] if (il + 1 < eng.n_layers) else eng.output_hc_norm_bf16)
        with timer.mark("11_moe_reduce_hc_norm"):
            moe_reduce_and_hc_combine_rmsnorm_q8_1(
                moe_down=eng._moe_down[:k_max],
                topk_weights=topk_weights,
                sh_down=eng._sh_down,
                sh_gate_w=bb["ffn_gate_inp_shexp.weight"].data,
                cur_bf16=cur,
                res_hc=eng._res_hc,
                ffn_inject=ffn_inj,
                next_w_norm=next_norm,
                out_xn=(eng._hc_xn if next_norm is not None else None),
                out_xn_q8_1=(eng._x_q8_8192 if next_norm is not None else None),
                d_k_active=dk_arg,
                eps=eng.eps,
            )

    with timer.mark("12_output_hc"):
        advance_d_pos(eng._d_pos)
        assert eng.output_hc_down_w4 is not None and eng.output_hc_up_w4 is not None
        hc_w4_down_silu_q8_1(
            eng.output_hc_down_w4[0], eng.output_hc_down_w4[1],
            eng._x_q8_8192, eng._x_q8_256,
            out_inject_f32=None, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
        )
        hc_w4_up_and_mix_pre(
            eng.output_hc_up_w4[0], eng.output_hc_up_w4[1], eng._x_q8_256, eng._hc_xn,
            out_cur=eng._cur, out_cur_q8_1=eng._x_q8_2048,
        )

    if eng._c2f_head is not None:
        with timer.mark("13a_lm_head_c2f128"):
            top1_id, _, _ = eng._c2f_head.forward(
                eng._cur, eng._lm_head.data, eng._lm_head.ggml_type_id, lm_head_dev_ptr=0
            )
            eng._argmax_out.copy_(top1_id)

    with timer.mark("13b_lm_head_full_q5k"):
        eng._gemv_maybe_dp4a(eng._lm_head, eng._cur, eng._x_q8_2048, eng._logits, eng.vocab_size, eng.n_embd)
        torch.argmax(eng._logits, dim=0, keepdim=True, out=eng._argmax_out)


def main() -> None:
    p = argparse.ArgumentParser(description="Surgical CUDA-Event Profiler for Qwen4 Wave 18 @ 128K")
    p.add_argument("--w2-bin", type=str, default=DEFAULT_OUT_BIN)
    p.add_argument("--budget-gb", type=float, default=4.18)
    p.add_argument("--n-w2", type=int, default=94)
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--ctx", type=int, default=131072)
    p.add_argument("--cold-prune-tau", type=float, default=0.14)
    p.add_argument("--top6-mass", type=float, default=0.88)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()

    w17 = Qwen4Wave17W2ColdEngine(
        w2_bin_path=args.w2_bin,
        vram_expert_budget_gb=args.budget_gb,
        n_w2_per_layer=args.n_w2,
        max_ctx=args.max_ctx,
        cold_prune_tau=args.cold_prune_tau,
        keep_exact_top=1,
        top6_mass=args.top6_mass,
        qsa_top_k=2048,
        verbose=True,
    )
    w17.capture_graphs(capture_c2f=True)

    # Print layer quant-type inventory for down_proj
    d_counts: Dict[str, int] = collections.Counter()
    g_counts: Dict[str, int] = collections.Counter()
    for il in range(w17.engine.n_layers):
        exps = w17.engine.loader.layers[il].routed_experts
        g_counts[_TYPE_NAMES.get(exps["ffn_gate_exps.weight"].ggml_type_id, "?")] += 1
        d_counts[_TYPE_NAMES.get(exps["ffn_down_exps.weight"].ggml_type_id, "?")] += 1
    print(f"\n[Inventory] Gate/Up types: {dict(g_counts)} | Down types: {dict(d_counts)}", flush=True)

    seed_len = min(args.ctx, w17.max_ctx - 64)
    w17.seed_kv_context(seed_len)

    # 1. Measure 2-Graph CUDAGraph Replay @ ctx
    toks = [791, 1492, 315, 279, 4382, 11, 323, 539, 1024, 2048, 3072, 4096]
    for mode_name, use_c2f in [("C2F-128", True), ("FullQ5K", False)]:
        if use_c2f and w17.engine._c2f_head is None:
            continue
        w17.seed_kv_context(seed_len)
        for i in range(4):
            w17.decode_step(toks[i % len(toks)], use_c2f=use_c2f)
        torch.cuda.synchronize(w17.device)
        w17.engine._d_k_accum.zero_()
        w17._d_w2_hits_accum.zero_()
        t0 = time.perf_counter()
        for i in range(32):
            w17.decode_step(toks[(4 + i) % len(toks)], use_c2f=use_c2f)
        torch.cuda.synchronize(w17.device)
        dt = time.perf_counter() - t0
        ms = dt * 1000.0 / 32.0
        k_avg = float(w17.engine._d_k_accum.item()) / (32.0 * w17.engine.n_layers)
        w2_l = float(w17._d_w2_hits_accum.item()) / (32.0 * w17.engine.n_layers)
        print(
            f"[CUDAGraph @ {args.ctx}] {mode_name:8s}: {1000.0 / ms:6.2f} tok/s ({ms:5.2f} ms/tok) | "
            f"K_avg={k_avg:.2f} | W2/L={w2_l:.2f}",
            flush=True,
        )

    # 2. Surgical Eager CUDA-Event Breakdown averaged over `args.steps` tokens @ ctx
    w17.seed_kv_context(seed_len)
    for i in range(2):
        w17.decode_step(toks[i % len(toks)], use_c2f=True)
    torch.cuda.synchronize(w17.device)

    timer = _EventTimer()
    for i in range(args.steps):
        profile_one_eager_step(w17, toks[(2 + i) % len(toks)], timer)
    totals_ms = timer.summarize_ms()

    per_tok_us = {k: (v * 1000.0) / float(args.steps) for k, v in totals_ms.items()}
    # Compute total excluding FullQ5K LM head (i.e. C2F-128 total) and excluding C2F-128 (FullQ5K total)
    c2f_total_us = sum(v for k, v in per_tok_us.items() if k != "13b_lm_head_full_q5k")
    full_total_us = sum(v for k, v in per_tok_us.items() if k != "13a_lm_head_c2f128")

    print(f"\n=== EAGER GPU KERNEL BREAKDOWN @ {args.ctx} (avg of {args.steps} tok, top6_mass={args.top6_mass}) ===", flush=True)
    print(f"  {'Component':<28s} | {'us/tok':>9s} | {'ms/tok':>8s} | {'% C2F':>7s}")
    print("  " + "-" * 62)
    for k in sorted(per_tok_us.keys()):
        us = per_tok_us[k]
        pct = 100.0 * us / max(c2f_total_us, 1e-6)
        print(f"  {k:<28s} | {us:9.1f} | {us / 1000.0:8.3f} | {pct:6.1f}%")
    print("  " + "-" * 62)
    print(f"  {'SUM (C2F-128 GPU kernels)':<28s} | {c2f_total_us:9.1f} | {c2f_total_us / 1000.0:8.3f} | 100.0%")
    print(f"  {'SUM (Full Q5_K GPU kernels)':<28s} | {full_total_us:9.1f} | {full_total_us / 1000.0:8.3f} |")

    # Grouped high-level summary
    g_hc = per_tok_us.get("01_hc_pre_and_norm", 0.0) + per_tok_us.get("12_output_hc", 0.0)
    g_gdn = per_tok_us.get("02_deltanet_30L", 0.0)
    g_qsa = per_tok_us.get("03_qsa_10L", 0.0)
    g_nat_moe = sum(v for k, v in per_tok_us.items() if k.startswith("05_nat_") or k.startswith("06_nat_"))
    g_w2_moe = per_tok_us.get("07_w2_gate_up", 0.0) + per_tok_us.get("08_w2_down", 0.0)
    g_moe_misc = (
        per_tok_us.get("04_moe_router_split", 0.0)
        + per_tok_us.get("09_moe_merge", 0.0)
        + per_tok_us.get("10_shared_expert", 0.0)
        + per_tok_us.get("11_moe_reduce_hc_norm", 0.0)
    )
    g_lm = per_tok_us.get("13a_lm_head_c2f128", 0.0)

    print("\n=== HIGH-LEVEL BUCKETS (C2F-128 @ 128K) ===", flush=True)
    for label, us in [
        ("GDN (30L DeltaNet)", g_gdn),
        ("QSA (10L @ 128K)", g_qsa),
        ("HC (Pre+Norm+Output)", g_hc),
        ("Native MoE (Gate+Up+Down)", g_nat_moe),
        ("W2_G128 MoE (Gate+Up+Down)", g_w2_moe),
        ("MoE Misc (Router/Merge/ShExp/Red)", g_moe_misc),
        ("LM Head (C2F-128)", g_lm),
    ]:
        print(f"  {label:<34s}: {us / 1000.0:6.3f} ms/tok ({100.0 * us / max(c2f_total_us, 1e-6):5.1f}%)")

    w17.close()


if __name__ == "__main__":
    main()
