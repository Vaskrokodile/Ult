"""Honest LFM3-1.7B Zero-VRAM Suffix-Trie Speculative Decoder (`M=5`) Benchmark.

Uses `PolyInferEngine` with the non-degenerating high-fidelity config (`use_poly_swiglu=False`,
exact SiLU, zero FFN pruning) under `gpu_lock("fix-lfm3")`.

Benchmarks across 3 distinct prompt categories:
  1. `open_prose` : non-copying open-ended technical prose
  2. `code_gen`   : non-copying from-scratch Python code generation
  3. `code_edit`  : realistic Python code refactoring / editing

Reports MEDIAN tok/s across 3 measured runs (NEVER max!), per-category median tok/s,
EXACT=True parity vs B=1, tau, alpha, and automated Degeneration Gate
(`len(text.strip()) >= 40` and `max_4gram_repeat <= 3` on both words and token IDs).
"""

from __future__ import annotations

import argparse
import json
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
from transformers import AutoTokenizer

from engine import PolyInferEngine

MODEL_PATH = r"E:\models\LFM3-1.7B"
DEFAULT_OUT_JSON = _THIS_DIR / "lfm3_suffix_spec_results.json"

# (category, name, prompt_text)
PROMPTS: List[Tuple[str, str, str]] = [
    (
        "open_prose",
        "Prose_MemoryHierarchy",
        (
            "Explain in clear technical detail how paged KV caching and grouped-query attention "
            "reduce GPU memory bandwidth bottlenecks during long-context autoregressive decoding:\n"
        ),
    ),
    (
        "open_prose",
        "Prose_DistributedConsensus",
        (
            "Describe how the Raft consensus algorithm separates leader election from log replication "
            "and how it guarantees safety across network partitions:\n"
        ),
    ),
    (
        "code_gen",
        "CodeGen_LRUCache",
        (
            "Write a clean, self-contained Python implementation of an LRU cache with O(1) get and put "
            "operations using a doubly linked list and a hash map:\n```python\n"
        ),
    ),
    (
        "code_gen",
        "CodeGen_MinHeap",
        (
            "Write a clean, self-contained Python binary min-heap class from scratch supporting "
            "push, pop, peek, and heapify with type annotations:\n```python\n"
        ),
    ),
    (
        "code_edit",
        "CodeEdit_Fib",
        (
            "Refactor the following Python Fibonacci module to add type annotations, docstrings, "
            "and an iterative helper while preserving all existing function names and logic:\n\n"
            "```python\n"
            "def fib_recursive(n):\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fib_recursive(n - 1) + fib_recursive(n - 2)\n\n"
            "def fib_memo(n, cache=None):\n"
            "    if cache is None:\n"
            "        cache = {0: 0, 1: 1}\n"
            "    if n not in cache:\n"
            "        cache[n] = fib_memo(n - 1, cache) + fib_memo(n - 2, cache)\n"
            "    return cache[n]\n"
            "```\n\n"
            "Refactored Python module:\n```python\n"
        ),
    ),
    (
        "code_edit",
        "CodeEdit_HashTable",
        (
            "Add full Python type annotations and docstrings to the following open-addressing "
            "HashTable class without changing its behavior:\n\n"
            "```python\n"
            "class HashTable:\n"
            "    def __init__(self, capacity=16):\n"
            "        self.capacity = capacity\n"
            "        self.size = 0\n"
            "        self.keys = [None] * capacity\n"
            "        self.values = [None] * capacity\n\n"
            "    def _index(self, key):\n"
            "        idx = hash(key) % self.capacity\n"
            "        while self.keys[idx] is not None and self.keys[idx] != key:\n"
            "            idx = (idx + 1) % self.capacity\n"
            "        return idx\n\n"
            "    def put(self, key, value):\n"
            "        idx = self._index(key)\n"
            "        if self.keys[idx] is None:\n"
            "            self.size += 1\n"
            "        self.keys[idx] = key\n"
            "        self.values[idx] = value\n\n"
            "    def get(self, key, default=None):\n"
            "        idx = self._index(key)\n"
            "        if self.keys[idx] == key:\n"
            "            return self.values[idx]\n"
            "        return default\n"
            "```\n\n"
            "Annotated version:\n```python\n"
        ),
    ),
]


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


class SuffixTrieMatcher:
    """< 5 us O(1) Longest-Suffix (n = max_n..min_n) Prompt+Output N-Gram Draft Matcher."""

    def __init__(self, min_n: int = 2, max_n: int = 8) -> None:
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self._tables: Dict[int, Dict[Tuple[int, ...], int]] = {
            n: {} for n in range(self.min_n, self.max_n + 1)
        }

    def clear(self) -> None:
        for tbl in self._tables.values():
            tbl.clear()

    def index_prefix(self, seq: Sequence[int]) -> None:
        cur_len = len(seq)
        for end_idx in range(self.min_n, cur_len + 1):
            self.index_at(seq, end_idx)

    def index_at(self, seq: Sequence[int], end_idx: int) -> None:
        for n in range(self.min_n, self.max_n + 1):
            if end_idx >= n:
                self._tables[n][tuple(seq[end_idx - n : end_idx])] = end_idx

    def match_draft(self, seq: Sequence[int], draft_k: int = 4) -> Optional[List[int]]:
        cur_len = len(seq)
        for n in range(self.max_n, self.min_n - 1, -1):
            if cur_len < n:
                continue
            key = tuple(seq[cur_len - n : cur_len])
            hit_end = self._tables[n].get(key)
            if hit_end is None or hit_end >= cur_len:
                continue
            avail = cur_len - hit_end
            if avail >= draft_k:
                return list(seq[hit_end : hit_end + draft_k])
            if avail >= 2:
                period = seq[hit_end:cur_len]
                return [period[i % avail] for i in range(draft_k)]
        return None


def _exact_prefix_len(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@torch.inference_mode()
def generate_b1_exact_baseline(
    eng: PolyInferEngine,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 128,
) -> Tuple[List[int], Dict[str, Any]]:
    eng.capture_graph(1)
    eng.cache.reset_all(clear_prefix_cache=True)

    inp = torch.tensor([list(prompt_ids)], device=eng.device, dtype=torch.long)
    torch.cuda.synchronize(eng.device)
    t0 = time.perf_counter()
    logits = eng.prefill_batch(inp, slots=[0])
    cur_tok = int(logits[0].argmax(dim=-1).item())
    torch.cuda.synchronize(eng.device)
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids: List[int] = [cur_tok]
    t_dec0 = time.perf_counter()
    for _ in range(1, max_new_tokens):
        nt = eng.decode_step_slots([cur_tok], [0], use_cuda_graph=True)
        cur_tok = int(nt[0].item())
        gen_ids.append(cur_tok)
    torch.cuda.synchronize(eng.device)
    decode_s = max(1e-6, time.perf_counter() - t_dec0)

    steps = max(1, len(gen_ids) - 1)
    return gen_ids, {
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round((decode_s / steps) * 1000.0, 3),
        "decode_tok_s": round(steps / decode_s, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(eng.device) / (1024 * 1024), 1),
    }


@torch.inference_mode()
def generate_suffix_spec_m5(
    eng: PolyInferEngine,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 128,
    draft_k: int = 4,
    min_n: int = 2,
    max_n: int = 8,
) -> Tuple[List[int], Dict[str, Any]]:
    m_verify = 1 + draft_k
    eng.capture_graph(1)
    v_bkt = eng.capture_verify_graph(m_verify)
    eng.cache.reset_all(clear_prefix_cache=True)

    p_list = list(prompt_ids)
    prompt_len = len(p_list)
    inp = torch.tensor([p_list], device=eng.device, dtype=torch.long)

    torch.cuda.synchronize(eng.device)
    t0 = time.perf_counter()
    logits = eng.prefill_batch(inp, slots=[0])
    first_tok = int(logits[0].argmax(dim=-1).item())
    torch.cuda.synchronize(eng.device)
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    seq: List[int] = list(p_list) + [first_tok]
    matcher = SuffixTrieMatcher(min_n=min_n, max_n=max_n)
    matcher.index_prefix(seq[:-1])

    pos_arange = torch.arange(m_verify, device=eng.device, dtype=torch.int32)
    len_arange = torch.arange(1, m_verify + 1, device=eng.device, dtype=torch.int32)

    verify_calls = 0
    b1_fallback_steps = 0
    total_proposed = 0
    total_accepted = 0
    total_emitted_verify = 0
    match_us_sum = 0.0

    t_dec0 = time.perf_counter()
    while len(seq) < prompt_len + max_new_tokens:
        remaining = prompt_len + max_new_tokens - len(seq)
        draft: Optional[List[int]] = None
        if remaining >= m_verify:
            tm0 = time.perf_counter()
            draft = matcher.match_draft(seq, draft_k=draft_k)
            match_us_sum += (time.perf_counter() - tm0) * 1e6

        if draft is None:
            nt = eng.decode_step_slots([seq[-1]], [0], use_cuda_graph=True)
            matcher.index_at(seq, len(seq))
            seq.append(int(nt[0].item()))
            b1_fallback_steps += 1
            continue

        base_len = eng.cache.slot_seq_lens[0]
        fs, ss, start_pos = eng.cache.allocate_prefill_tokens(0, m_verify)
        verify_in = [seq[-1]] + draft

        v_bkt.token_ids.copy_(torch.tensor(verify_in, device=eng.device, dtype=torch.long), non_blocking=True)
        v_bkt.positions.copy_(pos_arange + start_pos, non_blocking=True)
        v_bkt.seq_lens.copy_(len_arange + start_pos, non_blocking=True)
        v_bkt.full_slots.copy_(torch.tensor(fs, device=eng.device, dtype=torch.int32), non_blocking=True)
        v_bkt.slid_slots.copy_(torch.tensor(ss, device=eng.device, dtype=torch.int32), non_blocking=True)
        v_bkt.full_bt.copy_(eng.cache.full_block_tables[0:1].expand(m_verify, -1), non_blocking=True)
        v_bkt.slid_bt.copy_(eng.cache.sliding_block_tables[0:1].expand(m_verify, -1), non_blocking=True)

        v_bkt.graph.replay()
        preds = v_bkt.next_tokens.tolist()

        n_accept = 0
        for j in range(draft_k):
            if preds[j] == draft[j]:
                n_accept += 1
            else:
                break

        bonus_tok = preds[n_accept]
        accepted_tokens = draft[:n_accept] + [bonus_tok]

        verify_calls += 1
        total_proposed += draft_k
        total_accepted += n_accept
        total_emitted_verify += len(accepted_tokens)

        if n_accept < draft_k:
            eng.cache.rollback_slot(0, base_len + n_accept + 1)
            for c_idx, cs in enumerate(eng.cache.conv_states):
                cs[0].copy_(v_bkt.conv_history[c_idx][n_accept], non_blocking=True)

        for tok in accepted_tokens:
            if len(seq) < prompt_len + max_new_tokens:
                matcher.index_at(seq, len(seq))
                seq.append(tok)

    torch.cuda.synchronize(eng.device)
    decode_s = max(1e-6, time.perf_counter() - t_dec0)

    gen_ids = seq[prompt_len : prompt_len + max_new_tokens]
    decode_steps = max(1, len(gen_ids) - 1)
    total_gpu_calls = max(1, verify_calls + b1_fallback_steps)
    tau_overall = decode_steps / total_gpu_calls
    tau_verify = total_emitted_verify / max(1, verify_calls)
    alpha = total_accepted / max(1, total_proposed)

    stats: Dict[str, Any] = {
        "prompt_len": prompt_len,
        "new_tokens": len(gen_ids),
        "draft_k": draft_k,
        "m_verify": m_verify,
        "verify_calls": verify_calls,
        "b1_fallback_steps": b1_fallback_steps,
        "proposed": total_proposed,
        "accepted": total_accepted,
        "alpha": round(alpha, 4),
        "tau_overall": round(tau_overall, 3),
        "tau_verify": round(tau_verify, 3),
        "avg_match_us": round(match_us_sum / max(1, verify_calls + b1_fallback_steps), 2),
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round((decode_s / decode_steps) * 1000.0, 3),
        "decode_tok_s": round(decode_steps / decode_s, 2),
        "e2e_tok_s": round(len(gen_ids) / (ttft_ms / 1000.0 + decode_s), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(eng.device) / (1024 * 1024), 1),
    }
    return gen_ids, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Honest LFM3-1.7B Suffix-Trie M=5 Speculative Benchmark")
    ap.add_argument("--model-path", type=str, default=MODEL_PATH)
    ap.add_argument("--mode", type=str, default="alien_w4a16")
    ap.add_argument("--coarse-lm-rank", type=int, default=0)
    ap.add_argument("--use-int8-kv", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    args = ap.parse_args()

    with gpu_lock("fix-lfm3"):
        print("=" * 96, flush=True)
        print(
            f"HONEST LFM3-1.7B SUFFIX-TRIE M={args.draft_k + 1} BENCH | "
            f"mode={args.mode} | exact_SiLU=True | coarse_lm_rank={args.coarse_lm_rank} | runs={args.runs} (MEDIAN)",
            flush=True,
        )
        print("=" * 96, flush=True)

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        eng = PolyInferEngine(
            model_path=args.model_path,
            mode=args.mode,
            max_batch=1,
            max_seq_len=args.max_seq_len,
            graph_batch_sizes=(1,),
            use_poly_swiglu=False,
            coarse_lm_rank=args.coarse_lm_rank,
            use_int8_kv=args.use_int8_kv,
        )
        eng.capture_graph(1)
        eng.capture_verify_graph(args.draft_k + 1)

        warm_ids = tokenizer.encode("def add(a, b):\n    return a + b\n", add_special_tokens=True)
        _ = generate_b1_exact_baseline(eng, warm_ids, max_new_tokens=16)
        _ = generate_suffix_spec_m5(eng, warm_ids, max_new_tokens=16, draft_k=args.draft_k)
        torch.cuda.reset_peak_memory_stats(eng.device)

        results: Dict[str, Any] = {
            "model_path": args.model_path,
            "mode": args.mode,
            "use_poly_swiglu": False,
            "coarse_lm_rank": args.coarse_lm_rank,
            "use_int8_kv": bool(args.use_int8_kv),
            "draft_k": args.draft_k,
            "m_verify": args.draft_k + 1,
            "max_new_tokens": args.max_new_tokens,
            "runs": args.runs,
            "category_medians": {},
            "all_degen_pass": True,
            "tasks": {},
        }

        cat_b1_tps: Dict[str, List[float]] = {}
        cat_spec_tps: Dict[str, List[float]] = {}

        for category, name, prompt_text in PROMPTS:
            p_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
            print(f"\n--- [{category} / {name}] prompt_len={len(p_ids)}, max_new_tokens={args.max_new_tokens} ---", flush=True)

            # 3 measured runs for B=1 baseline (MEDIAN)
            b1_runs_tps: List[float] = []
            ref_ids: List[int] = []
            ref_stats: Dict[str, Any] = {}
            for r in range(args.runs):
                g_b1, st_b1 = generate_b1_exact_baseline(eng, p_ids, max_new_tokens=args.max_new_tokens)
                b1_runs_tps.append(st_b1["decode_tok_s"])
                if r == 0:
                    ref_ids, ref_stats = g_b1, st_b1
            b1_med_tps = round(float(statistics.median(b1_runs_tps)), 2)

            # 3 measured runs for Suffix-M5 (MEDIAN)
            spec_runs_tps: List[float] = []
            spec_ids: List[int] = []
            spec_stats: Dict[str, Any] = {}
            for r in range(args.runs):
                g_sp, st_sp = generate_suffix_spec_m5(
                    eng, p_ids, max_new_tokens=args.max_new_tokens, draft_k=args.draft_k
                )
                spec_runs_tps.append(st_sp["decode_tok_s"])
                if r == 0:
                    spec_ids, spec_stats = g_sp, st_sp
            spec_med_tps = round(float(statistics.median(spec_runs_tps)), 2)

            exact_match = spec_ids == ref_ids
            match_prefix = _exact_prefix_len(spec_ids, ref_ids)
            speedup = round(spec_med_tps / max(1e-6, b1_med_tps), 2)
            decoded_text = tokenizer.decode(spec_ids, skip_special_tokens=True)
            degen = check_degeneration(decoded_text, spec_ids)
            if not degen["passed"]:
                results["all_degen_pass"] = False

            cat_b1_tps.setdefault(category, []).append(b1_med_tps)
            cat_spec_tps.setdefault(category, []).append(spec_med_tps)

            print(
                f"  [{category}/{name}] B1_MED={b1_med_tps:6.1f} tok/s | "
                f"SUFFIX_M{args.draft_k + 1}_MED={spec_med_tps:6.1f} tok/s | "
                f"speedup={speedup:.2f}x | EXACT={exact_match} ({match_prefix}/{len(ref_ids)}) | "
                f"tau={spec_stats['tau_overall']:.3f} | alpha={spec_stats['alpha']*100:.1f}% | "
                f"DEGEN_PASS={degen['passed']} (len={degen['stripped_len']}, max_4g={degen['max_4gram_repeat']})",
                flush=True,
            )
            print(f"  preview: {decoded_text[:180]!r}", flush=True)

            results["tasks"][name] = {
                "category": category,
                "prompt_len": len(p_ids),
                "exact_match": exact_match,
                "exact_prefix_tokens": match_prefix,
                "b1_median_tok_s": b1_med_tps,
                "b1_all_runs_tok_s": b1_runs_tps,
                "suffix_m5_median_tok_s": spec_med_tps,
                "suffix_m5_all_runs_tok_s": spec_runs_tps,
                "speedup_vs_b1": speedup,
                "degen_gate": degen,
                "b1_baseline": ref_stats,
                "suffix_spec_m5": spec_stats,
                "text": decoded_text,
            }

        print("\n=== PER-CATEGORY MEDIAN SUMMARY ===", flush=True)
        for cat in sorted(cat_spec_tps.keys()):
            b1_c = round(float(statistics.median(cat_b1_tps[cat])), 2)
            sp_c = round(float(statistics.median(cat_spec_tps[cat])), 2)
            su_c = round(sp_c / max(1e-6, b1_c), 2)
            results["category_medians"][cat] = {
                "b1_median_tok_s": b1_c,
                "suffix_m5_median_tok_s": sp_c,
                "speedup_vs_b1": su_c,
            }
            print(f"  {cat:<12s}: B1_MED={b1_c:6.1f} tok/s | SUFFIX_M5_MED={sp_c:6.1f} tok/s | speedup={su_c:.2f}x", flush=True)

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
