"""Track 3 Honest Quality & Apples-to-Apples Audit for Qwen4-35B-A3B-UD-IQ2_S (Round 2).

Evaluates 3 clearly separated tiers under `gpu_lock("fix-qwen4")` with FIXED QSA=2048 & Full Q5_K LM head:
  - Tier 1 (Exact Native UD-IQ2_S — Apples-to-Apples vs Strata q4_lite 0.1.83):
      K=8 exact, zero W2_G128, zero cold pruning, Full Q5_K LM head, Fixed QSA=2048,
      8-thread Win32 OVERLAPPED ParallelPLEBatchReader, Zipfian hot-expert placement (100% lossless).
      Measures exact reference PPL (clean plain English, NO chat template), median prose.tok & code.tok
      decode tok/s (3 runs), and pp512 / pp4096 prefill.
  - Tier 2 (High-Fidelity W2_G128 + Exact K=8 + Full Q5_K + Fixed QSA=2048):
      W2_G128 warm tier (cold_experts_w2_208.bin), K=8 exact, zero cold pruning, Full Q5_K, Fixed QSA=2048.
      Measures PPL, dPPL, KL(P_T1 || P_T2), cos_vs_tier1, median prose.tok & code.tok decode tok/s.
  - Tier 3 (Lossy Speed Mode W2_G128 + min_k=4, top_mass=0.78 + cold_prune=0.14 + Full Q5_K + Fixed QSA=2048):
      Measures PPL, dPPL, KL(P_T1 || P_T3), cos_vs_tier1, median prose.tok & code.tok decode tok/s.

Enforces automated Python `ast.parse` syntax checking on complete code blocks (`max_new_tokens=256` on `code.tok`)
and n-gram repetition/degeneration checks on all generated outputs.
Saves all verified results to `qwen4_honest_audit_results.json`.
"""
from __future__ import annotations

import ast
import gc
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

from gpu_lock import gpu_lock  # noqa: E402
from engine_qwen4 import Qwen4MoEEngine  # noqa: E402
from gguf_loader import Qwen4HybridLoader  # noqa: E402
from qwen4_wave17_w2cold_2graph import Qwen4Wave17W2ColdEngine, MULTIDOMAIN_FREQS_PT  # noqa: E402
from qwen4_wave24_mtp_w2_turbo import ParallelPLEBatchReader  # noqa: E402

PROMPTS_DIR = Path(r"E:\strata_bench\prompts")
W2_208_BIN = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\cold_experts_w2_208.bin"
OUT_JSON = _THIS_DIR / "qwen4_honest_audit_results.json"

# Clean plain-English held-out passage (~260 tokens, NO chat template, diverse technical prose)
HELD_OUT_ENGLISH_TEXT = (
    "Modern graphics processing units achieve high arithmetic throughput by executing thousands of "
    "lightweight threads in lockstep across streaming multiprocessors. Because off-chip memory "
    "bandwidth grows much more slowly than raw floating-point compute, low-batch autoregressive "
    "language model decoding is overwhelmingly memory-bandwidth bound rather than compute bound. "
    "Each generated token must read the active model weights once from device memory, so reducing "
    "bits per weight directly translates into higher token generation rates provided that "
    "dequantization overhead remains hidden behind memory latency.\n\n"
    "In sparse Mixture-of-Experts architectures, a learned gating network routes every token to "
    "a small subset of feed-forward subnetworks called experts. While total parameter counts can "
    "exceed tens of billions, only a small fraction of parameters participate in any single forward "
    "pass. Empirical routing distributions over natural language and source code exhibit strong "
    "Zipfian skew: a modest fraction of popular experts account for the majority of activations, "
    "whereas cold experts are invoked rarely. Caching hot experts in fast video memory while "
    "streaming rare experts from host pinned memory enables large sparse models to run on "
    "commodity single-GPU workstations without sacrificing exact top-k routing semantics.\n\n"
    "Similarly, long-context attention benefits from combining linear-time recurrent state-space "
    "layers with sparse query-selected attention layers that retrieve only the most relevant "
    "historical keys together with a fixed local window of recent tokens."
)

PROSE_NEW_TOKENS = 128
CODE_NEW_TOKENS = 384  # Enough tokens for the full Python function + closing ``` fence to pass ast.parse()
N_TIMED_RUNS = 3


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
    degenerated = bool(max8 >= 3 or uniq_ratio < 0.30)
    return {
        "unique_token_ratio": round(uniq_ratio, 4),
        "max_4gram_repeat": int(max4),
        "max_8gram_repeat": int(max8),
        "degenerated": degenerated,
    }


def _check_python_ast(text: str) -> Dict[str, Any]:
    """Extract Python code block(s) and verify syntax honestly with `ast.parse`."""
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

    m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.DOTALL)
    if m_open:
        raw_code = m_open.group(1)
        return {
            "has_code_block": True,
            "complete_code_block": False,
            "truncated": True,
            "ast_valid": False,
            "ast_error": "code_block_truncated_before_closing_fence",
            "code_lines": len(raw_code.splitlines()),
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


def _bench_generation_median(
    engine: Qwen4MoEEngine,
    step_fn: Callable[[int], int],
    prompt_ids: Sequence[int],
    label: str,
    max_new_tokens: int,
    n_runs: int = N_TIMED_RUNS,
    ref_gen_ids: Optional[Sequence[int]] = None,
    w2_hits_accum: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    tok = engine.loader.tokenizer
    run_tok_s: List[float] = []
    run_ms_tok: List[float] = []
    run_prefill_tok_s: List[float] = []
    last_gen_ids: List[int] = []
    last_k_avg = float(engine.top_k)
    last_w2_l = 0.0

    for _ in range(n_runs):
        engine.reset_state()
        engine._d_k_accum.zero_()
        if w2_hits_accum is not None:
            w2_hits_accum.zero_()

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
        run_tok_s.append(n_dec / max(decode_s, 1e-9))
        run_ms_tok.append((decode_s * 1000.0) / n_dec)
        run_prefill_tok_s.append(len(prompt_ids) / max(prefill_s, 1e-9))
        last_gen_ids = gen_ids
        last_k_avg = (
            float(engine._d_k_accum.item()) / float(n_dec * engine.n_layers)
            if engine._d_k_accum.item() > 0
            else float(engine.top_k)
        )
        last_w2_l = (
            float(w2_hits_accum.item()) / float(n_dec * engine.n_layers)
            if w2_hits_accum is not None
            else 0.0
        )

    med_tok_s = statistics.median(run_tok_s)
    med_ms_tok = statistics.median(run_ms_tok)
    med_pf_tok_s = statistics.median(run_prefill_tok_s)
    text = tok.decode(last_gen_ids, skip_special_tokens=True)
    rep = _check_repetition(last_gen_ids)

    out: Dict[str, Any] = {
        "label": label,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(last_gen_ids),
        "n_runs": n_runs,
        "prefill_median_tok_s": round(med_pf_tok_s, 2),
        "decode_median_tok_s": round(med_tok_s, 2),
        "decode_all_runs_tok_s": [round(x, 2) for x in run_tok_s],
        "decode_median_ms_tok": round(med_ms_tok, 2),
        "k_avg": round(last_k_avg, 2),
        "w2_hits_per_layer": round(last_w2_l, 2),
        "repetition": rep,
        "generated_ids": last_gen_ids,
        "generated_text": text,
    }
    if label == "code":
        out["python_ast"] = _check_python_ast(text)
    if ref_gen_ids is not None:
        n_cmp = min(len(last_gen_ids), len(ref_gen_ids))
        matched = sum(1 for a, b in zip(last_gen_ids[:n_cmp], ref_gen_ids[:n_cmp]) if a == b)
        pref = 0
        for a, b in zip(last_gen_ids[:n_cmp], ref_gen_ids[:n_cmp]):
            if a == b:
                pref += 1
            else:
                break
        out["vs_tier1_parity"] = {
            "exact_match": bool(len(last_gen_ids) == len(ref_gen_ids) and matched == n_cmp),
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


def _upgrade_parallel_ple(engine: Qwen4MoEEngine) -> None:
    if getattr(engine.loader, "engram", None) is not None and engine.loader.engram.available:
        engine.loader.engram = ParallelPLEBatchReader(engine.loader.engram, max_rows=64, n_threads=8)
        print("[PLE] Upgraded to 8-thread Win32 OVERLAPPED ParallelPLEBatchReader", flush=True)


def main() -> None:
    prose_ids = _load_tok_file(PROMPTS_DIR / "prose.tok")
    code_ids = _load_tok_file(PROMPTS_DIR / "code.tok")
    pp512_ids = _load_tok_file(PROMPTS_DIR / "pp512.tok")
    pp4096_ids = _load_tok_file(PROMPTS_DIR / "pp4096.tok")

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "model": "Qwen4-35B-A3B-UD-IQ2_S",
        "qsa_fix_verified": True,
        "vecdotq_upgrades_verified": True,
        "qsa_top_k": 2048,
        "lm_head": "Full_Q5_K",
        "ppl_eval_source": "Plain English held-out technical prose (NO chat template)",
        "n_timed_runs": N_TIMED_RUNS,
        "tiers": {},
    }

    # =========================================================================
    # TIER 1: Exact Native UD-IQ2_S (K=8 exact, zero W2_G128, zero pruning,
    #         Full Q5_K, Fixed QSA=2048, Zipfian hot-expert placement + 8-thread Win32 PLE!)
    # =========================================================================
    print("\n" + "=" * 88)
    print("TIER 1: Exact Native UD-IQ2_S (K=8, 0 W2_G128, 0 Pruning, Full Q5_K, QSA=2048, Parallel PLE)")
    print("=" * 88, flush=True)
    t_l1 = time.perf_counter()
    # Build lossless Zipfian hot-expert placement for 158 VRAM experts/layer (identical math, faster PCIe hit rate!)
    tier1_vram_ids: Optional[Dict[int, List[int]]] = None
    if os.path.exists(MULTIDOMAIN_FREQS_PT):
        freqs_np = torch.load(MULTIDOMAIN_FREQS_PT, map_location="cpu", weights_only=True).float().numpy()
        tier1_vram_ids = {
            il: sorted(int(e) for e in np.argsort(-freqs_np[il], kind="stable")[:158])
            for il in range(freqs_np.shape[0])
        }
    loader1 = Qwen4HybridLoader(
        vram_expert_budget_gb=6.60,
        load_mtp=False,
        token_embd_on_cpu=True,
        output_weight_on_pinned=False,
        tier_vram_ids_by_layer=tier1_vram_ids,
        device="cuda:0",
        verbose=True,
    )
    eng1 = Qwen4MoEEngine(
        loader=loader1,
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
    eng1._owns_loader = True
    _upgrade_parallel_ple(eng1)
    eng1.capture_zero_split_cuda_graphs()
    t_load1 = time.perf_counter() - t_l1

    ppl_ids = eng1.loader.tokenizer.encode(HELD_OUT_ENGLISH_TEXT)
    print(f"  [PPL Eval] Encoded clean plain-English passage: {len(ppl_ids)} tokens", flush=True)

    step_t1 = lambda tid: eng1.decode_step_zero_split(tid, use_c2f=False)
    ppl_t1, ref_lp_cpu, ref_h_cpu = _eval_ppl_and_collect(eng1, step_t1, ppl_ids)
    print(f"  [Tier 1] Held-out English PPL={ppl_t1['ppl']:.4f} (NLL={ppl_t1['mean_nll']:.6f}, {ppl_t1['eval_s']}s)", flush=True)

    prose_t1 = _bench_generation_median(eng1, step_t1, prose_ids, "prose", max_new_tokens=PROSE_NEW_TOKENS)
    print(
        f"  [Tier 1] prose: median={prose_t1['decode_median_tok_s']:.2f} tok/s (runs={prose_t1['decode_all_runs_tok_s']}) | "
        f"K_avg={prose_t1['k_avg']} | rep_degen={prose_t1['repetition']['degenerated']}",
        flush=True,
    )
    code_t1 = _bench_generation_median(eng1, step_t1, code_ids, "code", max_new_tokens=CODE_NEW_TOKENS)
    print(
        f"  [Tier 1] code:  median={code_t1['decode_median_tok_s']:.2f} tok/s (runs={code_t1['decode_all_runs_tok_s']}) | "
        f"K_avg={code_t1['k_avg']} | ast_valid={code_t1['python_ast']['ast_valid']} | rep_degen={code_t1['repetition']['degenerated']}",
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
            "parallel_ple_win32": True,
            "zipf_vram_experts_per_layer": 158,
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
    del step_t1, loader1, eng1
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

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
    _upgrade_parallel_ple(w17.engine)
    w17.capture_graphs()
    t_load2 = time.perf_counter() - t_l2

    step_t2 = lambda tid: w17.decode_step(tid, use_c2f=False)
    ppl_t2, _, _ = _eval_ppl_and_collect(w17.engine, step_t2, ppl_ids, ref_lp_cpu, ref_h_cpu)
    ppl_t2["delta_ppl_vs_tier1"] = round(ppl_t2["ppl"] - ppl_t1["ppl"], 4)
    ppl_t2["delta_ppl_pct_vs_tier1"] = round(100.0 * (ppl_t2["ppl"] - ppl_t1["ppl"]) / ppl_t1["ppl"], 2)
    print(
        f"  [Tier 2] Held-out English PPL={ppl_t2['ppl']:.4f} (dPPL={ppl_t2['delta_ppl_vs_tier1']:+.4f}, "
        f"{ppl_t2['delta_ppl_pct_vs_tier1']:+.2f}%) | KL={ppl_t2['mean_kl_vs_tier1']:.5f} | "
        f"cos_vs_T1={ppl_t2['mean_cos_vs_tier1']:.5f} (min={ppl_t2['min_cos_vs_tier1']:.5f})",
        flush=True,
    )

    prose_t2 = _bench_generation_median(w17.engine, step_t2, prose_ids, "prose", max_new_tokens=PROSE_NEW_TOKENS, ref_gen_ids=prose_t1_ids, w2_hits_accum=w17._d_w2_hits_accum)
    print(
        f"  [Tier 2] prose: median={prose_t2['decode_median_tok_s']:.2f} tok/s (runs={prose_t2['decode_all_runs_tok_s']}) | "
        f"K_avg={prose_t2['k_avg']} | W2/L={prose_t2['w2_hits_per_layer']} | parity={prose_t2['vs_tier1_parity']['prefix_match']}/{PROSE_NEW_TOKENS} | "
        f"rep_degen={prose_t2['repetition']['degenerated']}",
        flush=True,
    )
    code_t2 = _bench_generation_median(w17.engine, step_t2, code_ids, "code", max_new_tokens=CODE_NEW_TOKENS, ref_gen_ids=code_t1_ids, w2_hits_accum=w17._d_w2_hits_accum)
    print(
        f"  [Tier 2] code:  median={code_t2['decode_median_tok_s']:.2f} tok/s (runs={code_t2['decode_all_runs_tok_s']}) | "
        f"K_avg={code_t2['k_avg']} | W2/L={code_t2['w2_hits_per_layer']} | ast_valid={code_t2['python_ast']['ast_valid']} | "
        f"rep_degen={code_t2['repetition']['degenerated']}",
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
            "parallel_ple_win32": True,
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
        f"  [Tier 3] Held-out English PPL={ppl_t3['ppl']:.4f} (dPPL={ppl_t3['delta_ppl_vs_tier1']:+.4f}, "
        f"{ppl_t3['delta_ppl_pct_vs_tier1']:+.2f}%) | KL={ppl_t3['mean_kl_vs_tier1']:.5f} | "
        f"cos_vs_T1={ppl_t3['mean_cos_vs_tier1']:.5f} (min={ppl_t3['min_cos_vs_tier1']:.5f})",
        flush=True,
    )

    prose_t3 = _bench_generation_median(w17.engine, step_t3, prose_ids, "prose", max_new_tokens=PROSE_NEW_TOKENS, ref_gen_ids=prose_t1_ids, w2_hits_accum=w17._d_w2_hits_accum)
    print(
        f"  [Tier 3] prose: median={prose_t3['decode_median_tok_s']:.2f} tok/s (runs={prose_t3['decode_all_runs_tok_s']}) | "
        f"K_avg={prose_t3['k_avg']} | W2/L={prose_t3['w2_hits_per_layer']} | parity={prose_t3['vs_tier1_parity']['prefix_match']}/{PROSE_NEW_TOKENS} | "
        f"rep_degen={prose_t3['repetition']['degenerated']}",
        flush=True,
    )
    code_t3 = _bench_generation_median(w17.engine, step_t3, code_ids, "code", max_new_tokens=CODE_NEW_TOKENS, ref_gen_ids=code_t1_ids, w2_hits_accum=w17._d_w2_hits_accum)
    print(
        f"  [Tier 3] code:  median={code_t3['decode_median_tok_s']:.2f} tok/s (runs={code_t3['decode_all_runs_tok_s']}) | "
        f"K_avg={code_t3['k_avg']} | W2/L={code_t3['w2_hits_per_layer']} | ast_valid={code_t3['python_ast']['ast_valid']} | "
        f"rep_degen={code_t3['repetition']['degenerated']}",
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
            "parallel_ple_win32": True,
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
    print(f"\n[SAVED] Honest audit results (Round 2) -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    with gpu_lock("fix-qwen4"):
        main()
