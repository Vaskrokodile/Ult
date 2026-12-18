"""Honest Quality, Perplexity, Degeneration-Gate, and Real Needle-in-a-Haystack Audit for LFM3-1.7B.

Measures REAL generation quality (NEVER calling logit cosine similarity "accuracy"!):
  1. Held-Out Perplexity (PPL) over >= 1,024 tokens of real English technical prose via exact
     step-by-step B=1 decode path (exercising the actual decode kernels: bitplane scout,
     gate_thresh, use_poly_swiglu, INT8 KV).
  2. Logit cos, max_abs_diff, and top1_match rate vs Official BF16 reference.
  3. greedy_32 exact token match vs Official BF16 reference.
  4. 128-token generation on both prose and code prompts with automated Degeneration Gate:
       - len(text.strip()) >= 40
       - max_4gram_repeat <= 3 (checked on BOTH whitespace words and token IDs!)
  5. Median decode tok/s across 3 measured runs (NEVER max!).
  6. Real end-to-end long-context prefill + Needle-in-a-Haystack retrieval at 4,096 and 16,384
     real prefilled tokens using the winning non-degenerating high-fidelity operating point.

Wraps ALL GPU work in E:\\polynomial-for-AI\\qwen4_moe\\gpu_lock.py (`gpu_lock("fix-lfm3")`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\hf_cache\hub")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, r"E:\polynomial-for-AI\qwen4_moe")

from gpu_lock import gpu_lock

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from engine import PolyInferEngine

MODEL_PATH = r"E:\models\LFM3-1.7B"
DEFAULT_OUT_JSON = _THIS_DIR / "lfm3_honest_eval_results.json"

# Rich, non-repetitive real English technical prose (> 1,100 tokens with LFM3 tokenizer).
HELD_OUT_PROSE = """
Modern graphics processing units achieve extraordinary arithmetic throughput by organizing thousands
of lightweight threads into warps that execute instructions in lockstep across streaming
multiprocessors. However, autoregressive language model decoding at batch size one is rarely bound
by floating-point multiply-accumulate throughput. Instead, every generated token requires streaming
the entire set of model weights from off-chip high-bandwidth memory into on-chip registers and
shared memory, performing only a small number of operations per loaded byte. This low arithmetic
intensity places single-sequence decoding squarely in the memory-bandwidth-bound regime of the
roofline model.

Quantization directly attacks this memory wall by reducing the number of bits stored per weight
element. In group-wise four-bit weight quantization, each contiguous block of one hundred twenty-eight
weights shares a floating-point scale and zero-point, compressing storage by roughly a factor of four
compared to sixteen-bit bfloat16 formats. When dequantization is fused into the matrix-vector
product kernel using bitwise logical operations such as LOP3, unpacked values move straight into
tensor or scalar registers without ever materializing a full-precision weight matrix in global
memory. Careful attention must still be paid to numerical fidelity: aggressive approximations in
activation functions, such as clamping polynomial SiLU approximations outside a narrow interval, or
overly aggressive neuron pruning in feed-forward layers can compound across twenty-four transformer
and convolution layers and push the output distribution far away from the reference model.

Hybrid sequence architectures combine short depthwise causal convolutions, sliding-window grouped
query attention, and sparse full-context attention layers to balance expressive long-range recall
against bounded memory footprint. During decoding, each short convolution layer maintains only a
fixed-width ring buffer of recent hidden states, costing kilobytes rather than megabytes regardless
of sequence length. Sliding-window attention layers similarly cap their key-value cache at a fixed
number of physical blocks by recycling evicted pages once tokens fall outside the active window.
Only the few full-attention layers grow linearly with context length, and storing their keys and
values in per-head symmetric eight-bit integer format halves their footprint and memory traffic
while preserving high retrieval accuracy across tens of thousands of tokens.

In distributed systems and storage engines, durability and concurrency control rely on similar
tradeoffs between latency, bandwidth, and consistency. Write-ahead logging appends state mutations
sequentially to an immutable journal before modifying in-place index structures, turning random disk
writes into sequential throughput while guaranteeing crash recovery. Multi-version concurrency
control allows read-only analytical queries to inspect a consistent snapshot of the database without
blocking concurrent writers, at the cost of periodic garbage collection to reclaim obsolete tuple
versions. Consensus protocols such as Raft separate leader election from log replication so that a
quorum of nodes can agree on a totally ordered sequence of commands even when individual servers
crash or network partitions temporarily isolate minority replicas.

Compiler optimization pipelines bridge the gap between high-level algorithmic intent and low-level
hardware execution. After parsing source code into an abstract syntax tree and lowering it into
static single-assignment intermediate representation, optimization passes perform constant folding,
dead code elimination, loop-invariant code motion, and common subexpression elimination. Register
allocation maps an unbounded set of virtual values onto a finite bank of physical registers using
graph coloring or linear scan heuristics, spilling excess live variables to stack memory only when
register pressure exceeds hardware capacity. Instruction scheduling then reorders independent
operations to hide memory load latency and functional unit stalls without violating data or control
dependencies.

Numerical linear algebra underpins scientific simulation, signal processing, and machine learning.
Direct solvers for dense linear systems factorize matrices using Gaussian elimination with partial
pivoting, Cholesky decomposition for symmetric positive-definite operators, or Householder QR
factorization when numerical stability is paramount. For large sparse systems arising from finite
element discretizations of partial differential equations, iterative Krylov subspace methods such as
conjugate gradient and generalized minimal residual avoid forming dense fill-in matrices, converging
rapidly when paired with effective preconditioners like incomplete LU factorization or algebraic
multigrid. Floating-point rounding errors accumulate differently depending on summation order and
conditioning, which is why fused multiply-add instructions and compensated summation techniques
remain essential tools in high-precision scientific computing.

Digital signal processing transforms continuous physical phenomena into discrete numerical sequences
that can be filtered, compressed, and analyzed with mathematical precision. The Nyquist-Shannon
sampling theorem establishes that a band-limited signal can be reconstructed without aliasing only
when sampled at strictly more than twice its highest frequency component. Fast Fourier transforms
reduce the computational complexity of discrete spectral analysis from quadratic to log-linear time
by recursively factoring the transform matrix into butterfly stages. Window functions such as Hann,
Hamming, and Kaiser taper finite signal segments smoothly toward zero at their boundaries, trading
main-lobe frequency resolution for reduced spectral leakage in practical spectrum estimation.
""".strip()

PROSE_PROMPT = (
    "Explain in clear technical detail how paged KV caching and grouped-query attention "
    "reduce GPU memory bandwidth bottlenecks during long-context autoregressive decoding:\n"
)

CODE_PROMPT = (
    "Write a clean, self-contained Python implementation of an LRU cache with O(1) get and put "
    "operations using a doubly linked list and a hash map:\n```python\n"
)


def check_degeneration(text: str, gen_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Automated Degeneration Gate: len(text.strip()) >= 40 and max_4gram_repeat <= 3."""
    stripped = text.strip()
    stripped_len = len(stripped)
    words = stripped.split()
    if len(words) >= 4:
        w4 = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
        word_4gram_max = max(w4.values())
        worst_word_4gram = " ".join(w4.most_common(1)[0][0])
    else:
        word_4gram_max = 0
        worst_word_4gram = ""

    tok_4gram_max = 0
    if gen_ids is not None and len(gen_ids) >= 4:
        t4 = Counter(tuple(gen_ids[i : i + 4]) for i in range(len(gen_ids) - 3))
        tok_4gram_max = max(t4.values())

    max_4gram_repeat = max(word_4gram_max, tok_4gram_max)
    len_ok = stripped_len >= 40
    loop_ok = max_4gram_repeat <= 3
    return {
        "passed": bool(len_ok and loop_ok),
        "len_ok": bool(len_ok),
        "loop_ok": bool(loop_ok),
        "stripped_len": stripped_len,
        "word_4gram_max": int(word_4gram_max),
        "tok_4gram_max": int(tok_4gram_max),
        "max_4gram_repeat": int(max_4gram_repeat),
        "worst_word_4gram": worst_word_4gram,
    }


@torch.inference_mode()
def _decode_step_hidden_and_logits(eng: PolyInferEngine, tok_id: int) -> Tuple[torch.Tensor, int]:
    """Run 1 exact B=1 decode step returning (full_logits [1, V] BF16, actual_greedy_tok)."""
    eng.cache.prepare_decode_step([0], pad_to_batch=1)
    tok_t = torch.tensor([tok_id], device=eng.device, dtype=torch.long)
    h = eng._decode_forward_hidden(tok_t)
    logits = eng.lm_head.forward(h, eng.kb, scratch=eng._dequant_scratch)
    if eng.c2f_lm_head is not None and eng.kb._has_c2f_lm_head:
        c2f = eng.c2f_lm_head
        greedy_tok = int(
            eng.kb.coarse_to_fine_lm_head_argmax(
                h,
                c2f.v_proj,
                c2f.u_qweight,
                c2f.u_scales,
                c2f.u_zeros,
                c2f.full_qweight,
                c2f.full_scales,
                c2f.full_zeros,
                perm_ids=c2f.perm_ids,
            )[0].item()
        )
    else:
        greedy_tok = int(logits[0].argmax(dim=-1).item())
    return logits, greedy_tok


@torch.inference_mode()
def eval_held_out_ppl(
    eng: PolyInferEngine,
    eval_ids: Sequence[int],
    ref_logits_cpu: Optional[torch.Tensor] = None,
    ref_argmax: Optional[List[int]] = None,
) -> Tuple[Dict[str, Any], Optional[torch.Tensor], List[int]]:
    """Compute exact B=1 decode-path held-out PPL over len(eval_ids)-1 tokens."""
    n_pred = len(eval_ids) - 1
    eng.cache.reset_all(clear_prefix_cache=True)

    nll_sum = 0.0
    cos_sum = 0.0
    max_abs_diff = 0.0
    top1_matches = 0
    full_top1_matches = 0
    store_ref = ref_logits_cpu is None
    saved_logits: Optional[torch.Tensor] = None
    argmax_list: List[int] = []

    if store_ref:
        # Store BF16 reference logits on CPU (~256 MB for 1024 x 128000)
        saved_logits = torch.empty((n_pred, eng.config.vocab_size), dtype=torch.bfloat16, device="cpu")

    t0 = time.perf_counter()
    for t in range(n_pred):
        logits, greedy_tok = _decode_step_hidden_and_logits(eng, int(eval_ids[t]))
        l_f32 = logits[0].float()
        target = torch.tensor([int(eval_ids[t + 1])], device=eng.device, dtype=torch.long)
        nll_sum += float(F.cross_entropy(l_f32.unsqueeze(0), target).item())
        argmax_list.append(greedy_tok)

        if store_ref and saved_logits is not None:
            saved_logits[t].copy_(logits[0].cpu())
        elif ref_logits_cpu is not None and ref_argmax is not None:
            r_f32 = ref_logits_cpu[t].to(device=eng.device, dtype=torch.float32)
            cos_val = float(F.cosine_similarity(l_f32.unsqueeze(0), r_f32.unsqueeze(0), dim=-1).item())
            diff_val = float((l_f32 - r_f32).abs().max().item())
            cos_sum += cos_val
            if diff_val > max_abs_diff:
                max_abs_diff = diff_val
            if greedy_tok == ref_argmax[t]:
                top1_matches += 1
            if int(l_f32.argmax().item()) == ref_argmax[t]:
                full_top1_matches += 1

    torch.cuda.synchronize(eng.device)
    dt = time.perf_counter() - t0
    avg_nll = nll_sum / n_pred
    ppl = math.exp(min(avg_nll, 50.0))

    metrics: Dict[str, Any] = {
        "n_tokens": n_pred,
        "ppl": round(ppl, 4),
        "avg_nll": round(avg_nll, 5),
        "eval_s": round(dt, 2),
        "ppl_mean_logit_cos": 1.0 if store_ref else round(cos_sum / n_pred, 6),
        "ppl_max_abs_diff": 0.0 if store_ref else round(max_abs_diff, 4),
        "ppl_top1_match_rate": 1.0 if store_ref else round(top1_matches / n_pred, 4),
        "ppl_full_lm_top1_match_rate": 1.0 if store_ref else round(full_top1_matches / n_pred, 4),
    }
    return metrics, saved_logits, argmax_list


@torch.inference_mode()
def eval_prompt_and_speed(
    eng: PolyInferEngine,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    gen_tokens: int = 128,
    speed_runs: int = 3,
    ref_prompt_logits: Optional[torch.Tensor] = None,
    ref_greedy_32: Optional[List[int]] = None,
) -> Tuple[Dict[str, Any], torch.Tensor, List[int]]:
    """Evaluate prompt next-token logits, greedy_32 parity, 128-tok generation + degen gate, and median tok/s."""
    # 1. Step-by-step prompt prefill through B=1 decode path to get exact decode-path prompt logits
    eng.cache.reset_all(clear_prefix_cache=True)
    last_logits = None
    first_tok = 0
    for tok in prompt_ids:
        last_logits, first_tok = _decode_step_hidden_and_logits(eng, int(tok))
    assert last_logits is not None
    prompt_logits_cpu = last_logits[0].float().cpu()

    if ref_prompt_logits is None:
        prompt_cos = 1.0
        prompt_max_abs_diff = 0.0
        prompt_top1_match = True
    else:
        prompt_cos = float(
            F.cosine_similarity(prompt_logits_cpu.unsqueeze(0), ref_prompt_logits.unsqueeze(0), dim=-1).item()
        )
        prompt_max_abs_diff = float((prompt_logits_cpu - ref_prompt_logits).abs().max().item())
        prompt_top1_match = bool(first_tok == int(ref_prompt_logits.argmax().item()))

    # 2. 128-token greedy generation + median tok/s across `speed_runs` runs (using CUDAGraph B=1)
    eng.capture_graph(1)
    inp = torch.tensor([list(prompt_ids)], device=eng.device, dtype=torch.long)

    # Warmup
    eng.cache.reset_all(clear_prefix_cache=True)
    _ = eng.prefill_batch(inp, slots=[0])
    w_tok = first_tok
    for _ in range(16):
        w_tok = int(eng.decode_step_slots([w_tok], [0], use_cuda_graph=True)[0].item())
    torch.cuda.synchronize(eng.device)

    run_tps: List[float] = []
    run_tpot: List[float] = []
    gen_ids: List[int] = []

    for r in range(speed_runs):
        eng.cache.reset_all(clear_prefix_cache=True)
        prefill_logits = eng.prefill_batch(inp, slots=[0])
        cur_tok = int(prefill_logits[0].argmax(dim=-1).item())
        ids_r = [cur_tok]
        torch.cuda.synchronize(eng.device)
        t0 = time.perf_counter()
        for _ in range(1, gen_tokens):
            nt = eng.decode_step_slots([cur_tok], [0], use_cuda_graph=True)
            cur_tok = int(nt[0].item())
            ids_r.append(cur_tok)
        torch.cuda.synchronize(eng.device)
        dt = max(1e-6, time.perf_counter() - t0)
        steps = max(1, len(ids_r) - 1)
        run_tps.append(steps / dt)
        run_tpot.append((dt / steps) * 1000.0)
        if r == 0:
            gen_ids = ids_r

    med_tps = float(statistics.median(run_tps))
    med_tpot = float(statistics.median(run_tpot))

    greedy_32 = gen_ids[:32]
    if ref_greedy_32 is None:
        g32_exact = 32
        g32_prefix = 32
    else:
        g32_exact = sum(1 for a, b in zip(greedy_32, ref_greedy_32) if a == b)
        g32_prefix = 0
        for a, b in zip(greedy_32, ref_greedy_32):
            if a == b:
                g32_prefix += 1
            else:
                break

    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    degen = check_degeneration(text, gen_ids)

    res = {
        "prompt_logit_cos": round(prompt_cos, 6),
        "prompt_max_abs_diff": round(prompt_max_abs_diff, 4),
        "prompt_top1_match": bool(prompt_top1_match),
        "greedy_32_pos_match": int(g32_exact),
        "greedy_32_prefix_match": int(g32_prefix),
        "greedy_32_pct": round(100.0 * g32_exact / 32.0, 2),
        "median_tok_s": round(med_tps, 2),
        "median_tpot_ms": round(med_tpot, 3),
        "all_run_tok_s": [round(x, 2) for x in run_tps],
        "degen_gate": degen,
        "text_preview": text[:240],
        "full_text": text,
    }
    return res, prompt_logits_cpu, greedy_32


@torch.inference_mode()
def run_needle_in_haystack(
    cfg: Dict[str, Any],
    tokenizer: Any,
    target_ctxs: Sequence[int] = (4096, 16384),
) -> List[Dict[str, Any]]:
    """Real end-to-end long-context prefill + Needle-in-a-Haystack retrieval test."""
    needle_code = "OBSIDIAN-7492-DELTA"
    needle_sentence = (
        f"\n[CRITICAL ARCHIVE ENTRY]: The secret verification code for Project Obsidian is "
        f"{needle_code}. Remember this exact code: {needle_code}.\n"
    )
    question_suffix = (
        "\n\nBased on the archive text above, what is the exact secret verification code "
        "for Project Obsidian? Respond with the exact code only:\nThe secret verification code for Project Obsidian is "
    )

    max_ctx_needed = max(target_ctxs) + 256
    print(f"\n=== Real End-to-End Long-Context Needle-in-a-Haystack ({cfg['name']}) ===", flush=True)
    eng = PolyInferEngine(
        model_path=MODEL_PATH,
        mode=cfg["mode"],
        max_batch=1,
        max_seq_len=max_ctx_needed,
        graph_batch_sizes=(1,),
        use_poly_swiglu=cfg["use_poly_swiglu"],
        coarse_lm_rank=cfg["coarse_lm_rank"],
        cascaded_gate_thresh=cfg["cascaded_gate_thresh"],
        outer_gate_thresh=cfg["outer_gate_thresh"],
        use_int8_kv=cfg["use_int8_kv"],
    )
    eng.capture_graph(1)

    # Build filler paragraphs from HELD_OUT_PROSE (varied with section numbers so it's not identical repetition)
    base_paras = [p.strip() for p in HELD_OUT_PROSE.split("\n\n") if p.strip()]
    needle_ids = tokenizer.encode(needle_sentence, add_special_tokens=False)
    q_ids = tokenizer.encode(question_suffix, add_special_tokens=False)
    bos_ids = tokenizer.encode("", add_special_tokens=True)

    results: List[Dict[str, Any]] = []
    for target_ctx in target_ctxs:
        filler_budget = target_ctx - len(bos_ids) - len(needle_ids) - len(q_ids)
        half_budget = filler_budget // 2

        before_ids: List[int] = []
        sec_idx = 1
        while len(before_ids) < half_budget:
            para = f"\nSection {sec_idx}: " + base_paras[(sec_idx - 1) % len(base_paras)] + "\n"
            before_ids.extend(tokenizer.encode(para, add_special_tokens=False))
            sec_idx += 1
        before_ids = before_ids[:half_budget]

        after_ids: List[int] = []
        rem_budget = filler_budget - len(before_ids)
        while len(after_ids) < rem_budget:
            para = f"\nSection {sec_idx}: " + base_paras[(sec_idx - 1) % len(base_paras)] + "\n"
            after_ids.extend(tokenizer.encode(para, add_special_tokens=False))
            sec_idx += 1
        after_ids = after_ids[:rem_budget]

        full_prompt_ids = bos_ids + before_ids + needle_ids + after_ids + q_ids
        actual_len = len(full_prompt_ids)

        eng.cache.reset_all(clear_prefix_cache=True)
        torch.cuda.synchronize(eng.device)
        t_pre0 = time.perf_counter()
        # Exact chunked prefill (1024 tokens/chunk) preserving all prior KV blocks & conv states!
        chunk_sz = 1024
        slot_idx_t = torch.tensor([0], device=eng.device, dtype=torch.long)
        last_logits = None
        for start in range(0, actual_len, chunk_sz):
            chunk_ids = full_prompt_ids[start : start + chunk_sz]
            fs, ss, start_pos = eng.cache.allocate_prefill_tokens(0, len(chunk_ids))
            full_slot_t = torch.tensor(fs, device=eng.device, dtype=torch.long)
            slid_slot_t = torch.tensor(ss, device=eng.device, dtype=torch.long)
            chunk = torch.tensor([chunk_ids], device=eng.device, dtype=torch.long)
            last_logits = eng._prefill_forward(
                input_ids=chunk,
                start_pos=start_pos,
                slots=[0],
                slot_idx_t=slot_idx_t,
                full_slot_t=full_slot_t,
                slid_slot_t=slid_slot_t,
                has_prefix=(start_pos > 0),
                return_all_logits=False,
            )
        torch.cuda.synchronize(eng.device)
        prefill_s = time.perf_counter() - t_pre0

        assert last_logits is not None
        cur_tok = int(last_logits[0].argmax(dim=-1).item())
        gen_ids = [cur_tok]
        t_dec0 = time.perf_counter()
        for _ in range(31):
            nt = eng.decode_step_slots([cur_tok], [0], use_cuda_graph=True)
            cur_tok = int(nt[0].item())
            gen_ids.append(cur_tok)
        torch.cuda.synchronize(eng.device)
        decode_s = max(1e-6, time.perf_counter() - t_dec0)

        out_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        exact_hit = needle_code in out_text
        partial_hit = "7492" in out_text
        rec = {
            "target_ctx": int(target_ctx),
            "actual_prefill_tokens": int(actual_len),
            "needle_depth_pct": round(100.0 * (len(bos_ids) + len(before_ids)) / actual_len, 1),
            "needle_code": needle_code,
            "prefill_s": round(prefill_s, 3),
            "prefill_tok_s": round(actual_len / max(1e-6, prefill_s), 1),
            "decode_tok_s": round(31.0 / decode_s, 2),
            "exact_needle_pass": bool(exact_hit),
            "partial_7492_hit": bool(partial_hit),
            "output_text": out_text,
        }
        print(
            f"  [Needle ctx={actual_len}] prefill={rec['prefill_s']:.2f}s ({rec['prefill_tok_s']:.0f} tok/s) | "
            f"decode={rec['decode_tok_s']:.1f} tok/s | PASS={exact_hit} | out={out_text[:100]!r}",
            flush=True,
        )
        results.append(rec)

    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return results


def build_configs() -> List[Dict[str, Any]]:
    return [
        {
            "name": "bf16_ref",
            "mode": "bf16_megakernel",
            "use_poly_swiglu": False,
            "coarse_lm_rank": 0,
            "cascaded_gate_thresh": 0.0,
            "outer_gate_thresh": 0.0,
            "use_int8_kv": False,
        },
        {
            "name": "alien_w4a16_exact_full",
            "mode": "alien_w4a16",
            "use_poly_swiglu": False,
            "coarse_lm_rank": 0,
            "cascaded_gate_thresh": 0.0,
            "outer_gate_thresh": 0.0,
            "use_int8_kv": False,
        },
        {
            "name": "alien_v8_OLD_default_poly_c2f128_gt0.15",
            "mode": "alien_v8_bitplane_lop3",
            "use_poly_swiglu": True,
            "coarse_lm_rank": 128,
            "cascaded_gate_thresh": 0.15,
            "outer_gate_thresh": 0.06,
            "use_int8_kv": True,
        },
        {
            "name": "alien_v8_exact_full_gt0.00",
            "mode": "alien_v8_bitplane_lop3",
            "use_poly_swiglu": False,
            "coarse_lm_rank": 0,
            "cascaded_gate_thresh": 0.0,
            "outer_gate_thresh": 0.0,
            "use_int8_kv": True,
        },
        {
            "name": "alien_v8_exact_full_gt0.05",
            "mode": "alien_v8_bitplane_lop3",
            "use_poly_swiglu": False,
            "coarse_lm_rank": 0,
            "cascaded_gate_thresh": 0.05,
            "outer_gate_thresh": 0.05,
            "use_int8_kv": True,
        },
        {
            "name": "alien_v8_exact_full_gt0.15",
            "mode": "alien_v8_bitplane_lop3",
            "use_poly_swiglu": False,
            "coarse_lm_rank": 0,
            "cascaded_gate_thresh": 0.15,
            "outer_gate_thresh": 0.06,
            "use_int8_kv": True,
        },
        {
            "name": "alien_v8_exact_c2f128_gt0.00",
            "mode": "alien_v8_bitplane_lop3",
            "use_poly_swiglu": False,
            "coarse_lm_rank": 128,
            "cascaded_gate_thresh": 0.0,
            "outer_gate_thresh": 0.0,
            "use_int8_kv": True,
        },
        {
            "name": "alien_v8_exact_c2f128_gt0.05",
            "mode": "alien_v8_bitplane_lop3",
            "use_poly_swiglu": False,
            "coarse_lm_rank": 128,
            "cascaded_gate_thresh": 0.05,
            "outer_gate_thresh": 0.05,
            "use_int8_kv": True,
        },
        {
            "name": "alien_v8_exact_c2f128_gt0.15",
            "mode": "alien_v8_bitplane_lop3",
            "use_poly_swiglu": False,
            "coarse_lm_rank": 128,
            "cascaded_gate_thresh": 0.15,
            "outer_gate_thresh": 0.06,
            "use_int8_kv": True,
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Honest LFM3-1.7B Quality, PPL, and Needle Audit")
    ap.add_argument("--out", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--ppl-tokens", type=int, default=1024)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--skip-needle", action="store_true")
    ap.add_argument("--needle-only", action="store_true")
    args = ap.parse_args()

    with gpu_lock("fix-lfm3"):
        gpu_name = torch.cuda.get_device_name(0)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

        if args.needle_only:
            out_path = Path(args.out)
            existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
            cfgs = {c["name"]: c for c in build_configs()}
            needle_all: Dict[str, Any] = {}
            for cname in ("alien_w4a16_exact_full", "alien_v8_exact_full_gt0.00"):
                needle_all[cname] = run_needle_in_haystack(cfgs[cname], tokenizer, target_ctxs=(4096, 16384))
            existing["needle_in_a_haystack"] = needle_all["alien_w4a16_exact_full"]
            existing["needle_in_a_haystack_by_config"] = needle_all
            out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            print(f"\nUpdated needle results in {out_path}", flush=True)
            return

        eval_ids = tokenizer.encode(HELD_OUT_PROSE, add_special_tokens=True)
        if len(eval_ids) < args.ppl_tokens + 1:
            raise RuntimeError(
                f"HELD_OUT_PROSE tokenized to only {len(eval_ids)} tokens; need >= {args.ppl_tokens + 1}!"
            )
        eval_ids = eval_ids[: args.ppl_tokens + 1]
        prose_ids = tokenizer.encode(PROSE_PROMPT, add_special_tokens=True)
        code_ids = tokenizer.encode(CODE_PROMPT, add_special_tokens=True)

        print("=" * 100, flush=True)
        print(
            f"HONEST LFM3-1.7B QUALITY & PPL AUDIT | GPU={gpu_name} | "
            f"PPL_tokens={args.ppl_tokens} | gen_tokens={args.gen_tokens} | runs={args.runs}",
            flush=True,
        )
        print("=" * 100, flush=True)

        configs = build_configs()
        all_results: List[Dict[str, Any]] = []

        ref_ppl: Optional[float] = None
        ref_eval_logits: Optional[torch.Tensor] = None
        ref_eval_argmax: Optional[List[int]] = None
        ref_prose_logits: Optional[torch.Tensor] = None
        ref_prose_g32: Optional[List[int]] = None
        ref_code_logits: Optional[torch.Tensor] = None
        ref_code_g32: Optional[List[int]] = None

        for cfg in configs:
            print(f"\n>>> Evaluating [{cfg['name']}] ...", flush=True)
            torch.cuda.reset_peak_memory_stats()
            t_load = time.perf_counter()
            eng = PolyInferEngine(
                model_path=MODEL_PATH,
                mode=cfg["mode"],
                max_batch=1,
                max_seq_len=2048,
                graph_batch_sizes=(1,),
                use_poly_swiglu=cfg["use_poly_swiglu"],
                coarse_lm_rank=cfg["coarse_lm_rank"],
                cascaded_gate_thresh=cfg["cascaded_gate_thresh"],
                outer_gate_thresh=cfg["outer_gate_thresh"],
                use_int8_kv=cfg["use_int8_kv"],
            )
            load_s = time.perf_counter() - t_load

            ppl_metrics, saved_logits, argmax_list = eval_held_out_ppl(
                eng, eval_ids, ref_logits_cpu=ref_eval_logits, ref_argmax=ref_eval_argmax
            )
            if cfg["name"] == "bf16_ref":
                ref_ppl = ppl_metrics["ppl"]
                ref_eval_logits = saved_logits
                ref_eval_argmax = argmax_list

            prose_res, p_logits, p_g32 = eval_prompt_and_speed(
                eng,
                tokenizer,
                prose_ids,
                gen_tokens=args.gen_tokens,
                speed_runs=args.runs,
                ref_prompt_logits=ref_prose_logits,
                ref_greedy_32=ref_prose_g32,
            )
            code_res, c_logits, c_g32 = eval_prompt_and_speed(
                eng,
                tokenizer,
                code_ids,
                gen_tokens=args.gen_tokens,
                speed_runs=args.runs,
                ref_prompt_logits=ref_code_logits,
                ref_greedy_32=ref_code_g32,
            )
            if cfg["name"] == "bf16_ref":
                ref_prose_logits = p_logits
                ref_prose_g32 = p_g32
                ref_code_logits = c_logits
                ref_code_g32 = c_g32

            delta_ppl = round(ppl_metrics["ppl"] - (ref_ppl or 0.0), 4)
            degen_all_pass = bool(prose_res["degen_gate"]["passed"] and code_res["degen_gate"]["passed"])
            med_tok_s = round(0.5 * (prose_res["median_tok_s"] + code_res["median_tok_s"]), 2)
            vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

            entry = {
                "config": cfg,
                "load_s": round(load_s, 2),
                "vram_peak_mb": vram_peak_mb,
                "ppl": ppl_metrics["ppl"],
                "delta_ppl_vs_bf16": delta_ppl,
                "ppl_metrics": ppl_metrics,
                "prose": prose_res,
                "code": code_res,
                "median_tok_s_avg": med_tok_s,
                "degen_all_pass": degen_all_pass,
            }
            all_results.append(entry)

            print(
                f"  [{cfg['name']}] PPL={entry['ppl']:.4f} (dPPL={delta_ppl:+.4f}) | "
                f"ppl_top1={ppl_metrics['ppl_top1_match_rate']*100:.2f}% | "
                f"cos={prose_res['prompt_logit_cos']:.5f} | max_diff={prose_res['prompt_max_abs_diff']:.3f} | "
                f"top1={prose_res['prompt_top1_match']} | "
                f"g32_prose={prose_res['greedy_32_pos_match']}/32 (pref={prose_res['greedy_32_prefix_match']}) | "
                f"g32_code={code_res['greedy_32_pos_match']}/32 | "
                f"med_tok_s={med_tok_s:.1f} | DEGEN_PASS={degen_all_pass} "
                f"(w4g={prose_res['degen_gate']['max_4gram_repeat']}/{code_res['degen_gate']['max_4gram_repeat']})",
                flush=True,
            )
            print(f"    PROSE preview: {prose_res['text_preview'][:140]!r}", flush=True)
            print(f"    CODE  preview: {code_res['text_preview'][:140]!r}", flush=True)

            del eng
            gc.collect()
            torch.cuda.empty_cache()

        # Select winning quantized operating point: non-degenerating, smallest delta_ppl among non-bf16 configs
        quant_candidates = [
            r for r in all_results if r["config"]["name"] != "bf16_ref" and r["degen_all_pass"]
        ]
        # Prefer alien_v8 operating point if any pass degeneration cleanly; also record best overall quantized
        v8_candidates = [
            r for r in quant_candidates if r["config"]["mode"] == "alien_v8_bitplane_lop3"
        ]
        best_overall = min(quant_candidates, key=lambda r: r["delta_ppl_vs_bf16"]) if quant_candidates else None
        best_v8 = min(v8_candidates, key=lambda r: r["delta_ppl_vs_bf16"]) if v8_candidates else None

        print("\n" + "=" * 100, flush=True)
        print("SUMMARY: NON-DEGENERATING HIGH-FIDELITY OPERATING POINTS", flush=True)
        if best_overall:
            print(
                f"  Best Overall Quantized: {best_overall['config']['name']} | "
                f"PPL={best_overall['ppl']:.4f} (dPPL={best_overall['delta_ppl_vs_bf16']:+.4f}) | "
                f"med_tok_s={best_overall['median_tok_s_avg']:.1f}",
                flush=True,
            )
        if best_v8:
            print(
                f"  Best alien_v8 Operating Point: {best_v8['config']['name']} | "
                f"PPL={best_v8['ppl']:.4f} (dPPL={best_v8['delta_ppl_vs_bf16']:+.4f}) | "
                f"med_tok_s={best_v8['median_tok_s_avg']:.1f}",
                flush=True,
            )

        needle_results: List[Dict[str, Any]] = []
        if not args.skip_needle:
            needle_cfg = (best_overall or best_v8 or all_results[0])["config"]
            needle_results = run_needle_in_haystack(needle_cfg, tokenizer, target_ctxs=(4096, 16384))

        payload = {
            "gpu": gpu_name,
            "model": "LiquidAI/LFM3-1.7B",
            "ppl_tokens": args.ppl_tokens,
            "gen_tokens": args.gen_tokens,
            "speed_runs": args.runs,
            "bf16_ref_ppl": ref_ppl,
            "best_overall_quant": best_overall["config"]["name"] if best_overall else None,
            "best_v8_operating_point": best_v8["config"]["name"] if best_v8 else None,
            "results": all_results,
            "needle_in_a_haystack": needle_results,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved honest eval results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
