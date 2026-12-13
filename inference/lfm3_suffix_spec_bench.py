"""Round 12: LFM3-1.7B 100% EXACT=True, 0 MB Extra VRAM Suffix-Trie Speculative Decoder (`M=5`).

Uses `PolyInferEngine(mode="alien_v6_w4a8_spec")` (`~1.74 GB` VRAM, 0 MB extra draft weights!):
  - 1-Read `M=5` Bit-Exact `CUDAGraph` Verification (`capture_verify_graph(5)`):
    LOP3 `W4A16` on `K=2048` + `W4A8 __dp4a` on `W2 (K=7680)` + Native `INT8` Paged KV +
    O(1) `conv_history` rollback + `C2F-128` LM head (0-ULP `EXACT=True` vs `B=1`!).
  - `< 5 us` Prompt+Output Suffix-Trie Matcher (`n = 8..2`, longest-match-first, O(1) dict
    lookup) emitting `K = 4` draft tokens with `0 ms` neural drafter cost!
  - Benchmarks Code (`Direct_Fib`, `HashTable`, `QuickSort`) and `Structured_JSON_Prose`
    (`128` tokens each), printing FULL VERBATIM outputs, `EXACT=True` parity vs non-speculative
    `B=1`, `tau`, `alpha`, `tok/s`, and peak VRAM.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\inference\\lfm3_suffix_spec_bench.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import torch
from transformers import AutoTokenizer

from engine import PolyInferEngine

DEFAULT_OUT_JSON = _THIS_DIR / "lfm3_suffix_spec_results.json"

PROMPTS: List[Tuple[str, str]] = [
    (
        "Direct_Fib",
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
        "HashTable",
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
    (
        "QuickSort",
        (
            "Rewrite the following Python QuickSort implementation with type hints, docstrings, "
            "and a partition helper while keeping the exact same algorithm:\n\n"
            "```python\n"
            "def quicksort(arr, low=0, high=None):\n"
            "    if high is None:\n"
            "        high = len(arr) - 1\n"
            "    if low < high:\n"
            "        pivot = arr[high]\n"
            "        i = low - 1\n"
            "        for j in range(low, high):\n"
            "            if arr[j] <= pivot:\n"
            "                i += 1\n"
            "                arr[i], arr[j] = arr[j], arr[i]\n"
            "        arr[i + 1], arr[high] = arr[high], arr[i + 1]\n"
            "        p = i + 1\n"
            "        quicksort(arr, low, p - 1)\n"
            "        quicksort(arr, p + 1, high)\n"
            "    return arr\n"
            "```\n\n"
            "Rewritten version:\n```python\n"
        ),
    ),
    (
        "Structured_JSON_Prose",
        (
            "Convert the following service configuration into a clean JSON document and briefly "
            "explain each top-level section in bullet points, preserving every service name, "
            "region, port, and retry parameter verbatim:\n\n"
            "Services:\n"
            "- service_name: auth-gateway, region: us-east-1, port: 8443, max_retries: 3, timeout_ms: 1500\n"
            "- service_name: billing-worker, region: eu-west-1, port: 9090, max_retries: 5, timeout_ms: 3000\n"
            "- service_name: telemetry-ingest, region: ap-south-1, port: 8080, max_retries: 4, timeout_ms: 2000\n\n"
            "JSON document:\n```json\n"
        ),
    ),
]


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
        """Index all n-grams (n = min_n..max_n) up to the current end of `seq`."""
        cur_len = len(seq)
        for end_idx in range(self.min_n, cur_len + 1):
            self.index_at(seq, end_idx)

    def index_at(self, seq: Sequence[int], end_idx: int) -> None:
        """Record latest end index for all suffix lengths `min_n..max_n` ending at `end_idx`."""
        for n in range(self.min_n, self.max_n + 1):
            if end_idx >= n:
                self._tables[n][tuple(seq[end_idx - n : end_idx])] = end_idx

    def match_draft(self, seq: Sequence[int], draft_k: int = 4) -> Optional[List[int]]:
        """Return `draft_k` draft tokens from the longest matching suffix (`max_n` down to `min_n`)."""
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
                # Periodic continuation if suffix matches very recently (e.g. indentation / JSON pattern)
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
    """Non-speculative B=1 CUDAGraph baseline on the SAME `PolyInferEngine` instance (`EXACT=True` reference)."""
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
        "decode_tok_s": round(steps / decode_s, 1),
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
    """100% EXACT=True Suffix-Trie (`n=8..2`) + `M=5` 1-Read Bit-Exact `CUDAGraph` Speculative Decode."""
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
    matcher.index_prefix(seq[:-1])  # index up to len(seq)-1 so current suffix doesn't self-match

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
            # Zero-penalty B=1 CUDAGraph fallback when no suffix match exists
            nt = eng.decode_step_slots([seq[-1]], [0], use_cuda_graph=True)
            matcher.index_at(seq, len(seq))
            seq.append(int(nt[0].item()))
            b1_fallback_steps += 1
            continue

        # 1-Read M=5 Bit-Exact CUDAGraph Verify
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

        # O(1) Zero-Replay Rollback on partial acceptance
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
        "decode_tok_s": round(decode_steps / decode_s, 1),
        "e2e_tok_s": round(len(gen_ids) / (ttft_ms / 1000.0 + decode_s), 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(eng.device) / (1024 * 1024), 1),
    }
    return gen_ids, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="LFM3-1.7B 100% EXACT=True Suffix-Trie M=5 Speculative Benchmark")
    ap.add_argument("--model-path", type=str, default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--mode", type=str, default="alien_v6_w4a8_spec")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    args = ap.parse_args()

    print("=" * 88, flush=True)
    print(f"LFM3-1.7B ROUND 12: SUFFIX-TRIE (n=8..2) + 1-READ M={args.draft_k + 1} BIT-EXACT SPEC BENCH", flush=True)
    print("=" * 88, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    eng = PolyInferEngine(
        model_path=args.model_path,
        mode=args.mode,
        max_batch=1,
        max_seq_len=args.max_seq_len,
        graph_batch_sizes=(1,),
    )
    eng.capture_graph(1)
    eng.capture_verify_graph(args.draft_k + 1)

    # Warmup
    warm_ids = tokenizer.encode("def add(a, b):\n    return a + b\n", add_special_tokens=True)
    _ = generate_b1_exact_baseline(eng, warm_ids, max_new_tokens=16)
    _ = generate_suffix_spec_m5(eng, warm_ids, max_new_tokens=16, draft_k=args.draft_k)
    torch.cuda.reset_peak_memory_stats(eng.device)

    results: Dict[str, Any] = {
        "model_path": args.model_path,
        "mode": args.mode,
        "draft_k": args.draft_k,
        "m_verify": args.draft_k + 1,
        "max_new_tokens": args.max_new_tokens,
        "tasks": {},
    }

    for name, prompt_text in PROMPTS:
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        print(f"\n--- [{name}] prompt_len={len(p_ids)}, max_new_tokens={args.max_new_tokens} ---", flush=True)

        ref_ids, ref_stats = generate_b1_exact_baseline(eng, p_ids, max_new_tokens=args.max_new_tokens)
        spec_ids, spec_stats = generate_suffix_spec_m5(
            eng, p_ids, max_new_tokens=args.max_new_tokens, draft_k=args.draft_k
        )

        exact_match = (spec_ids == ref_ids)
        match_prefix = _exact_prefix_len(spec_ids, ref_ids)
        speedup = round(spec_stats["decode_tok_s"] / max(1e-6, ref_stats["decode_tok_s"]), 2)
        decoded_text = tokenizer.decode(spec_ids, skip_special_tokens=False)

        print(
            f"[{name}] B1_BASE: {ref_stats['decode_tok_s']:6.1f} tok/s ({ref_stats['tpot_ms']:.3f} ms/tok) | "
            f"SUFFIX_M{args.draft_k + 1}: {spec_stats['decode_tok_s']:6.1f} tok/s ({spec_stats['tpot_ms']:.3f} ms/tok) | "
            f"speedup={speedup:.2f}x | EXACT={exact_match} ({match_prefix}/{len(ref_ids)}) | "
            f"tau={spec_stats['tau_overall']:.3f} (verify_tau={spec_stats['tau_verify']:.3f}) | "
            f"alpha={spec_stats['alpha']*100:.1f}% | verify={spec_stats['verify_calls']} | "
            f"b1_fb={spec_stats['b1_fallback_steps']} | match={spec_stats['avg_match_us']:.2f}us | "
            f"VRAM={spec_stats['peak_vram_mb']:.1f} MB",
            flush=True,
        )
        print(f"\n[{name} FULL VERBATIM OUTPUT ({len(spec_ids)} tokens)]:\n{decoded_text}\n", flush=True)

        results["tasks"][name] = {
            "prompt_len": len(p_ids),
            "exact_match": exact_match,
            "exact_prefix_tokens": match_prefix,
            "speedup_vs_b1": speedup,
            "b1_baseline": ref_stats,
            "suffix_spec_m5": spec_stats,
            "text": decoded_text,
        }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
