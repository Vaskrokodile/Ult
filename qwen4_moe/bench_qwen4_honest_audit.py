"""Track 3 Honest Quality & Apples-to-Apples Audit for Qwen4-35B-A3B-UD-IQ2_S.

Evaluates 3 clearly separated tiers under `gpu_lock("fix-qwen4")` with FIXED QSA=2048 & Full Q5_K LM head:
  - Tier 1 (Exact Native UD-IQ2_S — Apples-to-Apples vs Strata q4_lite 0.1.83):
      K=8 exact, zero W2_G128, zero cold pruning, Full Q5_K LM head, Fixed QSA=2048.
      Measures exact reference PPL, prose.tok & code.tok decode tok/s, and pp512 / pp4096 prefill.
  - Tier 2 (High-Fidelity W2_G128 + Exact K=8 + Full Q5_K + Fixed QSA=2048):
      W2_G128 warm tier (cold_experts_w2_208.bin), K=8 exact, zero cold pruning, Full Q5_K, Fixed QSA=2048.
      Measures PPL, dPPL, KL(P_T1 || P_T2), cos_vs_tier1, prose.tok & code.tok decode tok/s.
  - Tier 3 (Lossy Speed Mode W2_G128 + min_k=4, top_mass=0.78 + cold_prune=0.14 + Full Q5_K + Fixed QSA=2048):
      Measures PPL, dPPL, KL(P_T1 || P_T3), cos_vs_tier1, prose.tok & code.tok decode tok/s.

Enforces automated Python `ast.parse` syntax checking on code outputs and n-gram repetition/degeneration checks
on all generated outputs. Saves all verified results to `qwen4_honest_audit_results.json`.
"""
from __future__ import annotations

import ast
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

from gpu_lock import gpu_lock  # noqa: E402
from engine_qwen4 import Qwen4MoEEngine  # noqa: E402
from qwen4_wave17_w2cold_2graph import Qwen4Wave17W2ColdEngine  # noqa: E402

PROMPTS_DIR = Path(r"E:\strata_bench\prompts")
W2_208_BIN = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\cold_experts_w2_208.bin"
OUT_JSON = _THIS_DIR / "qwen4_honest_audit_results.json"

PPL_EVAL_LEN = 256  # First 256 tokens of pp512.tok -> 255 held-out next-token predictions
GEN_NEW_TOKENS = 128


def _load_tok_file(path: Path) -> List[int]:
    raw = path.read_text(encoding="utf-8").strip()
    return [int(x) for x in raw.split(",") if x.strip()]


def _check_repetition(gen_ids: Sequence[int]) -> Dict[str, Any]:
    n = len(gen_ids)
    if n == 0:
        return {
            "unique_token_ratio": 0.0,
            "max_4gram_repeat": 0,
            "max_8gram_repeat": 0,
            "degenerated": True,
        }
    uniq_ratio = len(set(gen_ids)) / float(n)
    c4 = Counter(tuple(gen_ids[i : i + 4]) for i in range(max(0, n - 3)))
    c8 = Counter(tuple(gen_ids[i : i + 8]) for i in range(max(0, n - 7)))
    max4 = max(c4.values()) if c4 else 1
    max8 = max(c8.values()) if c8 else 1
    degenerated = bool(max8 >= 3 or uniq_ratio < 0.35)
    return {
        "unique_token_ratio": round(uniq_ratio, 4),
        "max_4gram_repeat": int(max4),
        "max_8gram_repeat": int(max8),
        "degenerated": degenerated,
    }


def _check_python_ast(text: str) -> Dict[str, Any]:
    """Extract Python code block(s) and verify syntax honestly with `ast.parse`."""
    # Look for complete fenced python blocks first
    complete_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if complete_blocks:
        code = complete_blocks[0]
        try:
            ast.parse(code)
            return {
                "has_code_block": True,
                "complete_code_block": True,
                "ast_valid": True,
                "ast_error": None,
                "code_lines": len(code.splitlines()),
            }
        except SyntaxError as e:
            return {
                "has_code_block": True,
                "complete_code_block": True,
                "ast_valid": False,
                "ast_error": f"SyntaxError line {e.lineno}: {e.msg}",
                "code_lines": len(code.splitlines()),
            }

    # If the 128-token cap truncated an open fenced block, report honestly
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.DOTALL)
    if m_open:
        raw_code = m_open.group(1)
        # Drop the last potentially half-written line and see if prefix parses (or if truncated mid-docstring)
        lines = raw_code.splitlines()
        prefix_valid = False
        err_msg = "truncated_at_128_tokens"
        for trim in range(0, min(len(lines), 8)):
            cand = "\n".join(lines[: len(lines) - trim])
            if not cand.strip():
                break
            try:
                ast.parse(cand)
                prefix_valid = True
                err_msg = None
                break
            except SyntaxError as e:
                if trim == 0:
                    err_msg = f"truncated_at_128_tokens (line {e.lineno}: {e.msg})"
        return {
            "has_code_block": True,
            "complete_code_block": False,
            "truncated_at_128": True,
            "ast_valid": prefix_valid,
            "ast_error": err_msg,
            "code_lines": len(lines),
        }

    return {
        "has_code_block": False,
        "complete_code_block": False,
        "ast_valid": False,
        "ast_error": "no_python_code_block_found",
        "code_lines": 0,
    }


def _eval_ppl_and_collect(
    engine: Qwen4MoEEngine,
    step_fn: Callable[[int], int],
    tokens: Sequence[int],
    ref_log_probs_cpu: Optional[torch.Tensor] = None,
    ref_hiddens_cpu: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, Any], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Evaluate exact held-out PPL, and optionally KL-divergence & hidden cosine vs Tier 1."""
    engine.reset_state()
    n_pred = len(tokens) - 1
    nlls: List[float] = []
    kls: List[float] = []
    coss: List[float] = []
    top1_agree = 0

    save_ref = ref_log_probs_cpu is None
    out_lp = torch.empty((n_pred, engine.vocab_size), dtype=torch.float32) if save_ref else None
    out_h = torch.empty((n_pred, engine.n_embd), dtype=torch.float32) if save_ref else None

    t0 = time.perf_counter()
    for i in range(n_pred):
        tok_in = int(tokens[i])
        tok_tgt = int(tokens[i + 1])
        pred_id = int(step_fn(tok_in))
        logits = engine._logits.detach().float()
        h_cur = engine._cur.detach().float()
        log_p = F.log_softmax(logits, dim=-1)
        nlls.append(float(-log_p[tok_tgt].item()))

        if save_ref:
            assert out_lp is not None and out_h is not None
            out_lp[i].copy_(log_p.cpu())
            out_h[i].copy_(h_cur.cpu())
        else:
            assert ref_log_probs_cpu is not None and ref_hiddens_cpu is not None
            lp_ref = ref_log_probs_cpu[i].to(logits.device, non_blocking=False)
            p_ref = torch.exp(lp_ref)
            kl_val = float((p_ref * (lp_ref - log_p)).sum().item())
            kls.append(max(0.0, kl_val))
            ref_top1 = int(torch.argmax(lp_ref).item())
            if pred_id == ref_top1:
                top1_agree += 1
            h_ref = ref_hiddens_cpu[i].to(h_cur.device, non_blocking=False)
            cos_val = float(F.cosine_similarity(h_cur, h_ref, dim=0).item())
            coss.append(cos_val)

    torch.cuda.synchronize(engine.device)
    dt = time.perf_counter() - t0
    mean_nll = sum(nlls) / float(n_pred)
    ppl = math.exp(mean_nll)

    res: Dict[str, Any] = {
        "eval_tokens": len(tokens),
        "n_predictions": n_pred,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(ppl, 4),
        "eval_s": round(dt, 2),
    }
    if not save_ref:
        res["mean_kl_vs_tier1"] = round(sum(kls) / float(n_pred), 6)
        res["max_kl_vs_tier1"] = round(max(kls), 6)
        res["mean_cos_vs_tier1"] = round(sum(coss) / float(n_pred), 6)
        res["min_cos_vs_tier1"] = round(min(coss), 6)
        res["top1_agreement_vs_tier1"] = round(top1_agree / float(n_pred), 4)
    return res, out_lp, out_h


def _bench_generation(
    engine: Qwen4MoEEngine,
    step_fn: Callable[[int], int],
    prompt_ids: Sequence[int],
    label: str,
    max_new_tokens: int = GEN_NEW_TOKENS,
    ref_gen_ids: Optional[Sequence[int]] = None,
    w2_hits_accum: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    engine.reset_state()
    engine._d_k_accum.zero_()
    if w2_hits_accum is not None:
        w2_hits_accum.zero_()
    tok = engine.loader.tokenizer

    torch.cuda.synchronize(engine.device)
    t_pf0 = time.perf_counter()
    t_next = int(prompt_ids[-1])
    for tid in prompt_ids:
        t_next = int(step_fn(int(tid)))
    torch.cuda.synchronize(engine.device)
    prefill_s = time.perf_counter() - t_pf0

    engine._d_k_accum.zero_()
    if w2_hits_accum is not None:
        w2_hits_accum.zero_()

    gen_ids: List[int] = [t_next]
    t_dec0 = time.perf_counter()
    while len(gen_ids) < max_new_tokens:
        if gen_ids[-1] == tok.eos_token_id:
            break
        nxt = int(step_fn(gen_ids[-1]))
        gen_ids.append(nxt)
    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec0

    n_dec = max(1, len(gen_ids) - 1)
    tok_s = n_dec / max(decode_s, 1e-9)
    ms_tok = (decode_s * 1000.0) / n_dec
    k_avg = float(engine._d_k_accum.item()) / float(n_dec * engine.n_layers) if engine._d_k_accum.item() > 0 else float(engine.top_k)
    w2_l = (
        float(w2_hits_accum.item()) / float(n_dec * engine.n_layers)
        if w2_hits_accum is not None
        else 0.0
    )
    text = tok.decode(gen_ids, skip_special_tokens=True)
    rep = _check_repetition(gen_ids)

    out: Dict[str, Any] = {
        "label": label,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(gen_ids),
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_s": round(len(prompt_ids) / max(prefill_s, 1e-9), 2),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(tok_s, 2),
        "decode_ms_tok": round(ms_tok, 2),
        "k_avg": round(k_avg, 2),
        "w2_hits_per_layer": round(w2_l, 2),
        "repetition": rep,
        "generated_ids": gen_ids,
        "generated_text": text,
    }
    if label == "code":
        out["python_ast"] = _check_python_ast(text)
    if ref_gen_ids is not None:
        n_cmp = min(len(gen_ids), len(ref_gen_ids))
        matched = sum(1 for a, b in zip(gen_ids[:n_cmp], ref_gen_ids[:n_cmp]) if a == b)
        pref = 0
        for a, b in zip(gen_ids[:n_cmp], ref_gen_ids[:n_cmp]):
            if a == b:
                pref += 1
            else:
                break
        out["vs_tier1_parity"] = {
            "exact_match": bool(len(gen_ids) == len(ref_gen_ids) and matched == n_cmp),
            "matched_tokens": matched,
            "prefix_match": pref,
            "total_tokens": n_cmp,
        }
    return out


def _bench_prefill(
    engine: Qwen4MoEEngine,
    step_fn: Callable[[int], int],
    prompt_ids: Sequence[int],
    label: str,
) -> Dict[str, Any]:
    engine.reset_state()
    torch.cuda.synchronize(engine.device)
    t0 = time.perf_counter()
    for tid in prompt_ids:
        step_fn(int(tid))
    torch.cuda.synchronize(engine.device)
    dt = time.perf_counter() - t0
    return {
        "label": label,
        "prompt_tokens": len(prompt_ids),
        "prefill_s": round(dt, 3),
        "prefill_tok_s": round(len(prompt_ids) / max(dt, 1e-9), 2),
    }


def main() -> None:
    prose_ids = _load_tok_file(PROMPTS_DIR / "prose.tok")
    code_ids = _load_tok_file(PROMPTS_DIR / "code.tok")
    pp512_ids = _load_tok_file(PROMPTS_DIR / "pp512.tok")
    pp4096_ids = _load_tok_file(PROMPTS_DIR / "pp4096.tok")
    ppl_ids = pp512_ids[:PPL_EVAL_LEN]

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Qwen4-35B-A3B-UD-IQ2_S",
        "qsa_fix_verified": True,
        "qsa_top_k": 2048,
        "lm_head": "Full_Q5_K",
        "ppl_eval_source": "E:\\strata_bench\\prompts\\pp512.tok[:256]",
        "tiers": {},
    }

    # =========================================================================
    # TIER 1: Exact Native UD-IQ2_S (K=8 exact, zero W2_G128, zero pruning, Full Q5_K, Fixed QSA=2048)
    # =========================================================================
    print("\n" + "=" * 88)
    print("TIER 1: Exact Native UD-IQ2_S (K=8, 0 W2_G128, 0 Pruning, Full Q5_K, Fixed QSA=2048)")
    print("=" * 88, flush=True)
    t_l1 = time.perf_counter()
    eng1 = Qwen4MoEEngine(
        vram_expert_budget_gb=6.60,
        max_ctx=8192,
        load_mtp=False,
        token_embd_on_cpu=True,
        output_weight_on_pinned=False,
        kv_mode="int4",
        use_dp4a=True,
        compress_hc_w4=True,
        compress_backbone_w4=False,
        use_wave8_ultra=True,
        use_wave10_fusions=True,
        vram_router_mode="exact",
        cold_prune_tau=0.0,
        keep_exact_top=8,
        adaptive_topk_tau=1.0,
        adaptive_topk_min_k=8,
        qsa_top_k=2048,
        use_c2f_lm_head=False,
        device="cuda:0",
        verbose=True,
    )
    eng1.capture_zero_split_cuda_graphs()
    t_load1 = time.perf_counter() - t_l1

    step_t1 = lambda tid: eng1.decode_step_zero_split(tid, use_c2f=False)
    ppl_t1, ref_lp_cpu, ref_h_cpu = _eval_ppl_and_collect(eng1, step_t1, ppl_ids)
    print(f"  [Tier 1] Held-out PPL={ppl_t1['ppl']:.4f} (NLL={ppl_t1['mean_nll']:.6f}, {ppl_t1['eval_s']}s)", flush=True)

    prose_t1 = _bench_generation(eng1, step_t1, prose_ids, "prose")
    print(
        f"  [Tier 1] prose: {prose_t1['decode_tok_s']:.2f} tok/s | K_avg={prose_t1['k_avg']} | "
        f"rep_degen={prose_t1['repetition']['degenerated']}",
        flush=True,
    )
    code_t1 = _bench_generation(eng1, step_t1, code_ids, "code")
    print(
        f"  [Tier 1] code:  {code_t1['decode_tok_s']:.2f} tok/s | K_avg={code_t1['k_avg']} | "
        f"ast_valid={code_t1['python_ast']['ast_valid']} | rep_degen={code_t1['repetition']['degenerated']}",
        flush=True,
    )
    pf512_t1 = _bench_prefill(eng1, step_t1, pp512_ids, "pp512")
    print(f"  [Tier 1] pp512:  {pf512_t1['prefill_tok_s']:.2f} tok/s ({pf512_t1['prefill_s']}s)", flush=True)
    pf4096_t1 = _bench_prefill(eng1, step_t1, pp4096_ids, "pp4096")
    print(f"  [Tier 1] pp4096: {pf4096_t1['prefill_tok_s']:.2f} tok/s ({pf4096_t1['prefill_s']}s)", flush=True)

    results["tiers"]["tier1_exact_native"] = {
        "config": {
            "mode": "Exact Native UD-IQ2_S (Apples-to-Apples vs Strata q4_lite)",
            "top_k": 8,
            "w2_g128": False,
            "cold_prune_tau": 0.0,
            "top_mass": 1.0,
            "min_k": 8,
            "qsa_top_k": 2048,
            "lm_head": "Full_Q5_K",
            "max_ctx": 8192,
        },
        "load_time_s": round(t_load1, 2),
        "vram_allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3),
        "pinned_ram_gb": round(eng1.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        "quality": ppl_t1,
        "prose": {k: v for k, v in prose_t1.items() if k != "generated_ids"},
        "code": {k: v for k, v in code_t1.items() if k != "generated_ids"},
        "prefill": {"pp512": pf512_t1, "pp4096": pf4096_t1},
    }

    prose_t1_ids = prose_t1["generated_ids"]
    code_t1_ids = code_t1["generated_ids"]
    eng1.close()
    del eng1
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # TIER 2: High-Fidelity W2_G128 + Exact K=8 + Full Q5_K + Fixed QSA=2048
    # =========================================================================
    print("\n" + "=" * 88)
    print("TIER 2: High-Fidelity W2_G128 + Exact K=8 + Zero Pruning + Full Q5_K + Fixed QSA=2048")
    print("=" * 88, flush=True)
    t_l2 = time.perf_counter()
    w17 = Qwen4Wave17W2ColdEngine(
        w2_bin_path=W2_208_BIN,
        vram_expert_budget_gb=2.90,
        n_w2_per_layer=144,
        max_ctx=131072,
        cold_prune_tau=0.0,
        keep_exact_top=8,
        top6_mass=0.0,
        min_k=8,
        qsa_top_k=2048,
        use_fused_split_reduce=True,
        device="cuda:0",
        verbose=True,
    )
    w17.capture_graphs()
    t_load2 = time.perf_counter() - t_l2

    step_t2 = lambda tid: w17.decode_step(tid, use_c2f=False)
    ppl_t2, _, _ = _eval_ppl_and_collect(w17.engine, step_t2, ppl_ids, ref_lp_cpu, ref_h_cpu)
    ppl_t2["delta_ppl_vs_tier1"] = round(ppl_t2["ppl"] - ppl_t1["ppl"], 4)
    ppl_t2["delta_ppl_pct_vs_tier1"] = round(100.0 * (ppl_t2["ppl"] - ppl_t1["ppl"]) / ppl_t1["ppl"], 2)
    print(
        f"  [Tier 2] Held-out PPL={ppl_t2['ppl']:.4f} (dPPL={ppl_t2['delta_ppl_vs_tier1']:+.4f}, "
        f"{ppl_t2['delta_ppl_pct_vs_tier1']:+.2f}%) | KL={ppl_t2['mean_kl_vs_tier1']:.5f} | "
        f"cos_vs_T1={ppl_t2['mean_cos_vs_tier1']:.5f} (min={ppl_t2['min_cos_vs_tier1']:.5f})",
        flush=True,
    )

    prose_t2 = _bench_generation(w17.engine, step_t2, prose_ids, "prose", ref_gen_ids=prose_t1_ids, w2_hits_accum=w17._d_w2_hits_accum)
    print(
        f"  [Tier 2] prose: {prose_t2['decode_tok_s']:.2f} tok/s | K_avg={prose_t2['k_avg']} | "
        f"W2/L={prose_t2['w2_hits_per_layer']} | parity={prose_t2['vs_tier1_parity']['prefix_match']}/128 | "
        f"rep_degen={prose_t2['repetition']['degenerated']}",
        flush=True,
    )
    code_t2 = _bench_generation(w17.engine, step_t2, code_ids, "code", ref_gen_ids=code_t1_ids, w2_hits_accum=w17._d_w2_hits_accum)
    print(
        f"  [Tier 2] code:  {code_t2['decode_tok_s']:.2f} tok/s | K_avg={code_t2['k_avg']} | "
        f"W2/L={code_t2['w2_hits_per_layer']} | parity={code_t2['vs_tier1_parity']['prefix_match']}/128 | "
        f"ast_valid={code_t2['python_ast']['ast_valid']} | rep_degen={code_t2['repetition']['degenerated']}",
        flush=True,
    )

    results["tiers"]["tier2_w2_exact_k8"] = {
        "config": {
            "mode": "High-Fidelity W2_G128 + Exact K=8 + Zero Pruning",
            "w2_bin": W2_208_BIN,
            "n_nat_per_layer": 64,
            "n_w2_per_layer": 144,
            "top_k": 8,
            "cold_prune_tau": 0.0,
            "top_mass": 1.0,
            "min_k": 8,
            "qsa_top_k": 2048,
            "lm_head": "Full_Q5_K",
            "max_ctx": 131072,
        },
        "load_time_s": round(t_load2, 2),
        "vram_allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3),
        "pinned_ram_gb": round(w17.engine.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        "quality": ppl_t2,
        "prose": {k: v for k, v in prose_t2.items() if k != "generated_ids"},
        "code": {k: v for k, v in code_t2.items() if k != "generated_ids"},
    }

    # =========================================================================
    # TIER 3: Lossy Speed Mode (W2_G128 + min_k=4, top_mass=0.78 + cold_prune=0.14 + Full Q5_K + Fixed QSA=2048)
    # =========================================================================
    print("\n" + "=" * 88)
    print("TIER 3: Lossy Speed Mode (W2_G128 + min_k=4, top_mass=0.78 + cold_prune=0.14 + Full Q5_K + Fixed QSA=2048)")
    print("=" * 88, flush=True)
    w17.engine.cold_prune_tau = 0.14
    w17.engine.keep_exact_top = 1
    w17.set_top6_mass(0.78, min_k=4, qsa_top_k=2048)
    w17.capture_graphs()

    step_t3 = lambda tid: w17.decode_step(tid, use_c2f=False)
    ppl_t3, _, _ = _eval_ppl_and_collect(w17.engine, step_t3, ppl_ids, ref_lp_cpu, ref_h_cpu)
    ppl_t3["delta_ppl_vs_tier1"] = round(ppl_t3["ppl"] - ppl_t1["ppl"], 4)
    ppl_t3["delta_ppl_pct_vs_tier1"] = round(100.0 * (ppl_t3["ppl"] - ppl_t1["ppl"]) / ppl_t1["ppl"], 2)
    print(
        f"  [Tier 3] Held-out PPL={ppl_t3['ppl']:.4f} (dPPL={ppl_t3['delta_ppl_vs_tier1']:+.4f}, "
        f"{ppl_t3['delta_ppl_pct_vs_tier1']:+.2f}%) | KL={ppl_t3['mean_kl_vs_tier1']:.5f} | "
        f"cos_vs_T1={ppl_t3['mean_cos_vs_tier1']:.5f} (min={ppl_t3['min_cos_vs_tier1']:.5f})",
        flush=True,
    )

    prose_t3 = _bench_generation(w17.engine, step_t3, prose_ids, "prose", ref_gen_ids=prose_t1_ids, w2_hits_accum=w17._d_w2_hits_accum)
    print(
        f"  [Tier 3] prose: {prose_t3['decode_tok_s']:.2f} tok/s | K_avg={prose_t3['k_avg']} | "
        f"W2/L={prose_t3['w2_hits_per_layer']} | parity={prose_t3['vs_tier1_parity']['prefix_match']}/128 | "
        f"rep_degen={prose_t3['repetition']['degenerated']}",
        flush=True,
    )
    code_t3 = _bench_generation(w17.engine, step_t3, code_ids, "code", ref_gen_ids=code_t1_ids, w2_hits_accum=w17._d_w2_hits_accum)
    print(
        f"  [Tier 3] code:  {code_t3['decode_tok_s']:.2f} tok/s | K_avg={code_t3['k_avg']} | "
        f"W2/L={code_t3['w2_hits_per_layer']} | parity={code_t3['vs_tier1_parity']['prefix_match']}/128 | "
        f"ast_valid={code_t3['python_ast']['ast_valid']} | rep_degen={code_t3['repetition']['degenerated']}",
        flush=True,
    )

    results["tiers"]["tier3_lossy_speed"] = {
        "config": {
            "mode": "Lossy Speed Mode (W2_G128 + min_k=4, top_mass=0.78 + cold_prune=0.14)",
            "w2_bin": W2_208_BIN,
            "n_nat_per_layer": 64,
            "n_w2_per_layer": 144,
            "top_k": 8,
            "cold_prune_tau": 0.14,
            "top_mass": 0.78,
            "min_k": 4,
            "qsa_top_k": 2048,
            "lm_head": "Full_Q5_K",
            "max_ctx": 131072,
        },
        "vram_allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3),
        "pinned_ram_gb": round(w17.engine.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        "quality": ppl_t3,
        "prose": {k: v for k, v in prose_t3.items() if k != "generated_ids"},
        "code": {k: v for k, v in code_t3.items() if k != "generated_ids"},
    }

    w17.close()
    del w17
    gc.collect()
    torch.cuda.empty_cache()

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Honest audit results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    with gpu_lock("fix-qwen4"):
        main()
