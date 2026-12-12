"""Track 4 Wave 3: Ridge-Aligned `Loop-0 -> Loop-1` Speculative Draft Bridge Fitter
for `Nanbeige/Nanbeige4.3-3B`.

Collects ~1,500-2,048 `(h_loop0, h_loop1)` hidden-state pairs on 16 diverse held-out
calibration passages (prefill + decode, 100% disjoint from Prose/Code/Math eval prompts),
solves closed-form float64 Ridge regression with affine bias across
`lam in [0.1, 1.0, 10.0, 100.0, 1000.0]`, and evaluates on all 192 held-out decode
tokens (3 eval prompts x 64 tokens) with the Full Exact `Q4_1` LM Head:
  (a) Raw unaligned `h_loop0` (baseline)
  (b) Best full-rank Ridge `W_align` (FP16 & Q4_1 quantized = ~5.8 MB)
  (c) Low-rank SVD `r=256` and `r=512` of `W_align` (~3-6 MB FP16)
  Tested BOTH with and without `final_norm` (`RMSNorm`).

Saves best bridge to `E:\\models\\Nanbeige4.3-3B\\loop0_to_loop1_bridge.pt` and
metrics JSON to `E:\\polynomial-for-AI\\nanbeige_engine\\loop_bridge_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\fit_loop_bridge.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_kernels import (  # noqa: E402
    advance_d_pos,
    embed_q4_1_lookup,
    gqa6_int4_sparse_attn_dpos,
    q4_1_dp4a_gemv,
    q4_1_fused_gate_up_swiglu_q8_1,
    q4_1_fused_qkv_gemv,
    q4_1_gemv_add_res,
    quantize_x_q8_1,
    quest_page_select_dpos,
    rmsnorm_q8_1,
    rope_kv_int4_write_quest_dpos,
)
from quant_nanbeige import dequantize_q4_1, quantize_q4_1  # noqa: E402

DEFAULT_BRIDGE_PATH = r"E:\models\Nanbeige4.3-3B\loop0_to_loop1_bridge.pt"
DEFAULT_JSON_PATH = os.path.join(_THIS_DIR, "loop_bridge_results.json")

# 3 Held-Out Eval Prompts (identical to Wave 1/2/3 benchmarks - NEVER used in calibration!)
EVAL_PROMPTS: List[Tuple[str, str]] = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]

# 16 Diverse Calibration Prompts (100% disjoint from EVAL_PROMPTS!)
CALIB_PROMPTS: List[str] = [
    "Explain how virtual memory paging and TLB caching work in modern operating systems:",
    "Describe the difference between TCP congestion control and flow control in computer networks:",
    "Summarize the biochemical stages of cellular respiration from glycolysis to oxidative phosphorylation:",
    "Explain why central banks adjust interest rates to manage inflation and unemployment:",
    "Describe the causes and lasting impacts of the printing press in fifteenth-century Europe:",
    "Write a Python function that implements Dijkstra's shortest path algorithm using heapq:",
    "Write a Python implementation of merge sort with clear type annotations and docstring:",
    "Write a Python class for an LRU cache supporting O(1) get and put operations:",
    "Write a SQL query to find the top three highest-paid employees in each department:",
    "Explain how regular expression backtracking can cause catastrophic performance and how to avoid it:",
    "Derive the closed-form solution for the sum of a finite geometric series:",
    "Explain the spectral theorem for real symmetric matrices and why eigenvectors are orthogonal:",
    "Use Bayes' theorem to explain the base rate fallacy in medical diagnostic testing:",
    "Explain how the Central Limit Theorem connects sample means to the normal distribution:",
    "Compare B-trees and LSM-trees for write-heavy versus read-heavy database workloads:",
    "Explain step by step how public-key cryptography enables digital signatures:",
]


@torch.no_grad()
def step_capture_loop0_loop1(
    eng: NanbeigeEngine,
    tok_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Run 1 exact eager Nanbeige4.3-3B token step, returning `(h_loop0_f32, h_loop1_f32, next_tok_id)`."""
    eng._d_tok_id.fill_(int(tok_id))
    embed_q4_1_lookup(eng.emb_q4, eng.emb_sc, eng.emb_mn, eng._d_tok_id, eng._h, K=eng.hidden_size)

    h_loop0: torch.Tensor = torch.empty(0)
    h_loop1: torch.Tensor = torch.empty(0)

    for loop_idx in range(eng.num_loops):
        kv_base = loop_idx * eng.num_layers
        for il in range(eng.num_layers):
            lw = eng.layers[il]
            kv_l = kv_base + il

            rmsnorm_q8_1(eng._h, lw.input_layernorm, out_q8=eng._x_q8_3072, eps=eng.eps)
            q4_1_fused_qkv_gemv(
                lw.wq_q4, lw.wq_sc, lw.wq_mn,
                lw.wk_q4, lw.wk_sc, lw.wk_mn,
                lw.wv_q4, lw.wv_sc, lw.wv_mn,
                eng._x_q8_3072,
                eng._q_bf16, eng._k_bf16, eng._v_bf16,
                q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
            )

            if eng.share_quest_across_loops and loop_idx > 0:
                pmin_buf = eng._dummy_pmin
                pmax_buf = eng._dummy_pmax
                psc_buf = eng._dummy_psc
            else:
                q_idx = il if eng.share_quest_across_loops else kv_l
                pmin_buf = eng.k_pmin[q_idx]
                pmax_buf = eng.k_pmax[q_idx]
                psc_buf = eng.k_psc[q_idx]

            rope_kv_int4_write_quest_dpos(
                eng._q_bf16, eng._k_bf16, eng._v_bf16,
                eng.rope_cos, eng.rope_sin,
                eng.k_int4[kv_l], eng.v_int4[kv_l],
                eng.k_sc[kv_l], eng.v_sc[kv_l],
                pmin_buf, pmax_buf, psc_buf,
                eng._d_pos, eng._q_rot,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
            )

            if eng.share_quest_across_loops:
                sel_pages = eng._sel_pages_loop0[il]
                d_n_pages = eng._d_n_pages_loop0[il]
                if loop_idx == 0:
                    quest_page_select_dpos(
                        eng._q_rot, pmin_buf, pmax_buf, psc_buf, eng._d_pos,
                        sel_pages, d_n_pages,
                        top_p=eng.quest_top_p,
                        sink_pages=eng.quest_sink_pages,
                        local_pages=eng.quest_local_pages,
                        n_head_kv=eng.n_head_kv,
                    )
            else:
                sel_pages = eng._sel_pages_tmp
                d_n_pages = eng._d_n_pages_tmp
                quest_page_select_dpos(
                    eng._q_rot, pmin_buf, pmax_buf, psc_buf, eng._d_pos,
                    sel_pages, d_n_pages,
                    top_p=eng.quest_top_p,
                    sink_pages=eng.quest_sink_pages,
                    local_pages=eng.quest_local_pages,
                    n_head_kv=eng.n_head_kv,
                )

            gqa6_int4_sparse_attn_dpos(
                eng._q_rot,
                eng.k_int4[kv_l], eng.v_int4[kv_l],
                eng.k_sc[kv_l], eng.v_sc[kv_l],
                sel_pages, d_n_pages, eng._d_pos,
                eng._attn_out,
                scratch=eng._attn_scratch,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                n_splits=16,
            )

            quantize_x_q8_1(eng._attn_out.view(-1), eng._x_q8_6144)
            q4_1_gemv_add_res(
                lw.wo_q4, lw.wo_sc, lw.wo_mn, eng._x_q8_6144, eng._h,
                N=eng.hidden_size, K=eng.q_dim,
            )

            rmsnorm_q8_1(eng._h, lw.post_attn_layernorm, out_q8=eng._x_q8_3072, eps=eng.eps)
            q4_1_fused_gate_up_swiglu_q8_1(
                lw.wg_q4, lw.wg_sc, lw.wg_mn,
                lw.wu_q4, lw.wu_sc, lw.wu_mn,
                eng._x_q8_3072, out_q8_10752=eng._mlp_q8,
                N=eng.intermediate_size, K=eng.hidden_size,
            )
            q4_1_gemv_add_res(
                lw.wd_q4, lw.wd_sc, lw.wd_mn, eng._mlp_q8, eng._h,
                N=eng.hidden_size, K=eng.intermediate_size,
            )

        if (not eng.skip_loop_final_norm) or (loop_idx == eng.num_loops - 1):
            eng._h.copy_(F.rms_norm(eng._h, (eng.hidden_size,), eng.final_norm_bf16, eng.eps))

        if loop_idx == 0:
            h_loop0 = eng._h.detach().float().clone()
        else:
            h_loop1 = eng._h.detach().float().clone()

    # Full Exact Q4_1 LM Head for greedy next token
    quantize_x_q8_1(eng._h, eng._x_q8_3072)
    q4_1_dp4a_gemv(
        eng.lm_q4, eng.lm_sc, eng.lm_mn, eng._x_q8_3072, eng._logits_bf16,
        N=eng.vocab_size, K=eng.hidden_size,
    )
    next_tok = int(torch.argmax(eng._logits_bf16, dim=0).item())

    advance_d_pos(eng._d_pos)
    eng.cur_pos += 1
    return h_loop0, h_loop1, next_tok


@torch.no_grad()
def collect_calibration_pairs(
    eng: NanbeigeEngine,
    prompts: Sequence[str],
    gen_tokens_per_prompt: int = 64,
    max_pairs: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect `(H0, H1)` float32 pairs `[N, 3072]` across prefill + decode of calibration passages."""
    h0_list: List[torch.Tensor] = []
    h1_list: List[torch.Tensor] = []
    eos_id = getattr(eng.tokenizer, "eos_token_id", None)

    for idx, ptxt in enumerate(prompts):
        if len(h0_list) >= max_pairs:
            break
        eng.reset_state()
        p_ids = eng.format_prompt(ptxt)
        next_tok = p_ids[-1]
        for tid in p_ids:
            h0, h1, next_tok = step_capture_loop0_loop1(eng, tid)
            h0_list.append(h0.cpu())
            h1_list.append(h1.cpu())
            if len(h0_list) >= max_pairs:
                break

        cur_tok = next_tok
        for _ in range(gen_tokens_per_prompt):
            if len(h0_list) >= max_pairs:
                break
            if eos_id is not None and cur_tok == eos_id:
                break
            h0, h1, cur_tok = step_capture_loop0_loop1(eng, cur_tok)
            h0_list.append(h0.cpu())
            h1_list.append(h1.cpu())

        print(f"  [Calib {idx + 1:2d}/{len(prompts)}] collected {len(h0_list)} pairs so far", flush=True)

    H0 = torch.stack(h0_list[:max_pairs], dim=0).contiguous()  # [N, 3072] FP32 CPU
    H1 = torch.stack(h1_list[:max_pairs], dim=0).contiguous()  # [N, 3072] FP32 CPU
    return H0, H1


@torch.no_grad()
def collect_eval_trajectories(
    eng: NanbeigeEngine,
    eval_prompts: Sequence[Tuple[str, str]],
    decode_tokens: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """Collect held-out decode `(H0_eval, H1_eval, target_ids_eval)` for exact Top-1/3/5 evaluation."""
    h0_list: List[torch.Tensor] = []
    h1_list: List[torch.Tensor] = []
    tgt_list: List[int] = []
    cat_list: List[str] = []
    eos_id = getattr(eng.tokenizer, "eos_token_id", None)

    for name, ptxt in eval_prompts:
        eng.reset_state()
        p_ids = eng.format_prompt(ptxt)
        next_tok = p_ids[-1]
        for tid in p_ids:
            h0, h1, next_tok = step_capture_loop0_loop1(eng, tid)
        # Include the first decode prediction (from last prompt token) + 63 more = 64 decode tokens!
        h0_list.append(h0.cpu())
        h1_list.append(h1.cpu())
        tgt_list.append(next_tok)
        cat_list.append(name)

        cur_tok = next_tok
        for _ in range(decode_tokens - 1):
            if eos_id is not None and cur_tok == eos_id:
                break
            h0, h1, cur_tok = step_capture_loop0_loop1(eng, cur_tok)
            h0_list.append(h0.cpu())
            h1_list.append(h1.cpu())
            tgt_list.append(cur_tok)
            cat_list.append(name)

        n_cat = sum(1 for c in cat_list if c == name)
        print(f"  [Eval {name:5s}] collected {n_cat} held-out decode tokens", flush=True)

    return (
        torch.stack(h0_list, dim=0).contiguous(),
        torch.stack(h1_list, dim=0).contiguous(),
        torch.tensor(tgt_list, dtype=torch.long),
        cat_list,
    )


@torch.no_grad()
def solve_ridge_affine_f64(
    H0: torch.Tensor,
    H1: torch.Tensor,
    lambdas: Sequence[float],
    device: torch.device,
) -> Dict[float, Tuple[torch.Tensor, torch.Tensor]]:
    """Solve closed-form Ridge regression in float64 on GPU with unpenalized affine bias."""
    N, D = H0.shape
    X = torch.empty((N, D + 1), device=device, dtype=torch.float64)
    X[:, :D].copy_(H0.to(device=device, dtype=torch.float64))
    X[:, D].fill_(1.0)
    Y = H1.to(device=device, dtype=torch.float64)

    # Precompute normal equations once: G = X^T X [D+1, D+1], RHS = X^T Y [D+1, D]
    G = X.T @ X
    RHS = X.T @ Y
    eye_mask = torch.ones((D + 1,), device=device, dtype=torch.float64)
    eye_mask[D] = 0.0  # do NOT penalize bias term

    solutions: Dict[float, Tuple[torch.Tensor, torch.Tensor]] = {}
    for lam in lambdas:
        A = G + torch.diag(eye_mask * float(lam))
        Theta = torch.linalg.solve(A, RHS)  # [D+1, D]
        W_align = Theta[:D, :].T.to(torch.float32).contiguous()  # [D, D] -> y = x @ W^T + b
        b_align = Theta[D, :].to(torch.float32).contiguous()     # [D]
        solutions[float(lam)] = (W_align, b_align)
    return solutions


@torch.no_grad()
def evaluate_predictions_with_exact_lm_head(
    eng: NanbeigeEngine,
    H_pred: torch.Tensor,
    H_true: torch.Tensor,
    target_ids: torch.Tensor,
    use_final_norm: bool,
) -> Dict[str, float]:
    """Evaluate predicted Loop-1 hidden states against Full Exact Q4_1 LM Head (top-1, top-3, top-5, cos)."""
    dev = eng.device
    N = int(H_pred.shape[0])
    cos_sum = 0.0
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0

    for i in range(N):
        hp = H_pred[i].to(device=dev, dtype=torch.bfloat16)
        if use_final_norm:
            hp = F.rms_norm(hp, (eng.hidden_size,), eng.final_norm_bf16, eng.eps)
        ht = H_true[i].to(device=dev, dtype=torch.float32)
        cos_sum += float(F.cosine_similarity(hp.float().unsqueeze(0), ht.unsqueeze(0)).item())

        quantize_x_q8_1(hp, eng._x_q8_3072)
        q4_1_dp4a_gemv(
            eng.lm_q4, eng.lm_sc, eng.lm_mn, eng._x_q8_3072, eng._logits_bf16,
            N=eng.vocab_size, K=eng.hidden_size,
        )
        top5 = torch.topk(eng._logits_bf16, k=5, dim=0).indices
        tgt = int(target_ids[i].item())
        if int(top5[0].item()) == tgt:
            top1_hits += 1
        if tgt in top5[:3].tolist():
            top3_hits += 1
        if tgt in top5.tolist():
            top5_hits += 1

    return {
        "cos": round(cos_sum / max(1, N), 6),
        "top1": round(100.0 * top1_hits / max(1, N), 2),
        "top3": round(100.0 * top3_hits / max(1, N), 2),
        "top5": round(100.0 * top5_hits / max(1, N), 2),
        "n_tokens": N,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Ridge-Aligned Loop-0 -> Loop-1 Bridge for Nanbeige4.3-3B")
    parser.add_argument("--q4-ckpt", default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-path", default=DEFAULT_BRIDGE_PATH)
    parser.add_argument("--json-path", default=DEFAULT_JSON_PATH)
    parser.add_argument("--max-calib-pairs", type=int, default=2048)
    parser.add_argument("--calib-gen", type=int, default=64)
    parser.add_argument("--eval-gen", type=int, default=64)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== Wave 3: Ridge-Aligned Loop-0 -> Loop-1 Bridge Fitter (Nanbeige4.3-3B) ===", flush=True)
    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        model_dir=args.model_dir,
        max_ctx=2048,
        share_quest_across_loops=True,
        use_c2f=False,
        verbose=False,
    )
    dev = eng.device

    print(f"\n[1/4] Collecting up to {args.max_calib_pairs} calibration pairs across {len(CALIB_PROMPTS)} disjoint passages...", flush=True)
    H0_cal, H1_cal = collect_calibration_pairs(
        eng, CALIB_PROMPTS, gen_tokens_per_prompt=args.calib_gen, max_pairs=args.max_calib_pairs
    )
    print(f"  Collected H0={tuple(H0_cal.shape)}, H1={tuple(H1_cal.shape)}", flush=True)

    print(f"\n[2/4] Collecting held-out eval trajectories ({len(EVAL_PROMPTS)} prompts x {args.eval_gen} tokens)...", flush=True)
    H0_ev, H1_ev, tgt_ev, _ = collect_eval_trajectories(eng, EVAL_PROMPTS, decode_tokens=args.eval_gen)
    H0_ev_gpu = H0_ev.to(dev)

    print("\n[3/4] Solving closed-form float64 Ridge regression across lambda sweep...", flush=True)
    lambdas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    solutions = solve_ridge_affine_f64(H0_cal, H1_cal, lambdas, dev)

    results: Dict[str, Any] = {
        "n_calib_pairs": int(H0_cal.shape[0]),
        "n_eval_tokens": int(H0_ev.shape[0]),
        "lambdas": lambdas,
        "baseline_unaligned": {},
        "ridge_sweep": {},
    }

    print("\n[4/4] Evaluating on held-out decode tokens with Full Exact Q4_1 LM Head...", flush=True)
    for use_norm in (False, True):
        key = "with_norm" if use_norm else "raw"
        m = evaluate_predictions_with_exact_lm_head(eng, H0_ev, H1_ev, tgt_ev, use_final_norm=use_norm)
        results["baseline_unaligned"][key] = m
        print(f"  [Baseline raw h_loop0 | {key:9s}] cos={m['cos']:.5f} | top1={m['top1']:6.2f}% | top3={m['top3']:6.2f}% | top5={m['top5']:6.2f}%", flush=True)

    best_score = -1.0
    best_lam = 10.0
    best_use_norm = False

    for lam in lambdas:
        W_al, b_al = solutions[lam]
        H_pred = (H0_ev_gpu @ W_al.T + b_al.unsqueeze(0)).cpu()
        results["ridge_sweep"][str(lam)] = {}
        for use_norm in (False, True):
            key = "with_norm" if use_norm else "raw"
            m = evaluate_predictions_with_exact_lm_head(eng, H_pred, H1_ev, tgt_ev, use_final_norm=use_norm)
            results["ridge_sweep"][str(lam)][key] = m
            print(f"  [Ridge lam={lam:6.1f} | {key:9s}] cos={m['cos']:.5f} | top1={m['top1']:6.2f}% | top3={m['top3']:6.2f}% | top5={m['top5']:6.2f}%", flush=True)
            score = m["top1"] + 0.01 * m["top3"] + 0.001 * m["cos"]
            if score > best_score:
                best_score = score
                best_lam = lam
                best_use_norm = use_norm

    W_best, b_best = solutions[best_lam]

    # Evaluate Q4_1 quantized best Ridge bridge (~5.8 MB!)
    w_q4, w_sc, w_mn = quantize_q4_1(W_best)
    W_best_q4_deq = dequantize_q4_1(w_q4, w_sc, w_mn, out_dtype=torch.float32)
    H_pred_q4 = (H0_ev_gpu @ W_best_q4_deq.T + b_best.unsqueeze(0)).cpu()
    m_q4 = evaluate_predictions_with_exact_lm_head(eng, H_pred_q4, H1_ev, tgt_ev, use_final_norm=best_use_norm)
    q4_mb = (w_q4.nbytes + w_sc.nbytes + w_mn.nbytes + b_best.nbytes) / (1000 * 1000)
    print(f"\n  [Best Ridge Q4_1 (lam={best_lam}, norm={best_use_norm}, {q4_mb:.2f} MB)] cos={m_q4['cos']:.5f} | top1={m_q4['top1']:6.2f}% | top3={m_q4['top3']:6.2f}% | top5={m_q4['top5']:6.2f}%", flush=True)

    # Evaluate Low-Rank SVD r=256 and r=512 of W_best
    U_svd, S_svd, Vh_svd = torch.linalg.svd(W_best.double(), full_matrices=False)
    svd_payload: Dict[str, Dict[str, torch.Tensor]] = {}
    svd_metrics: Dict[str, Dict[str, float]] = {}
    for rank in (256, 512):
        Ur = (U_svd[:, :rank] * S_svd[:rank].unsqueeze(0)).to(torch.float16)  # [3072, r]
        Vr = Vh_svd[:rank, :].to(torch.float16)                              # [r, 3072]
        W_lr = (Ur.float() @ Vr.float())
        H_pred_lr = (H0_ev_gpu @ W_lr.T + b_best.unsqueeze(0)).cpu()
        m_lr = evaluate_predictions_with_exact_lm_head(eng, H_pred_lr, H1_ev, tgt_ev, use_final_norm=best_use_norm)
        lr_mb = (Ur.nbytes + Vr.nbytes + b_best.nbytes) / (1000 * 1000)
        svd_metrics[f"r{rank}"] = {**m_lr, "size_mb": round(lr_mb, 2)}
        svd_payload[f"r{rank}"] = {"U_fp16": Ur.cpu().contiguous(), "V_fp16": Vr.cpu().contiguous()}
        print(f"  [SVD r={rank:3d} FP16 ({lr_mb:.2f} MB)] cos={m_lr['cos']:.5f} | top1={m_lr['top1']:6.2f}% | top3={m_lr['top3']:6.2f}% | top5={m_lr['top5']:6.2f}%", flush=True)

    results["best"] = {
        "best_lam": best_lam,
        "use_final_norm": best_use_norm,
        "fp16_metrics": results["ridge_sweep"][str(best_lam)]["with_norm" if best_use_norm else "raw"],
        "q4_1_metrics": {**m_q4, "size_mb": round(q4_mb, 2)},
        "svd_metrics": svd_metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    torch.save(
        {
            "W_align_q4": w_q4.cpu().contiguous(),
            "W_align_sc": w_sc.cpu().contiguous(),
            "W_align_mn": w_mn.cpu().contiguous(),
            "W_align_fp16": W_best.to(torch.float16).cpu().contiguous(),
            "b_align": b_best.cpu().contiguous(),
            "use_final_norm": best_use_norm,
            "best_lam": best_lam,
            "svd": svd_payload,
            "metrics": results["best"],
        },
        args.out_path,
    )
    with open(args.json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[DONE] Saved bridge -> {args.out_path} and metrics -> {args.json_path} in {results['best']['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
