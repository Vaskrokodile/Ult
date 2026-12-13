"""Wave 7 Benchmark for `LiquidAI/LFM3-1.7B` (`450–550+ tok/s` Moonshot on RTX 3060 12 GB!).

Benchmarks:
  - Moonshot 7A (Pure Non-Speculative `B=1`):
      * `alien_v8_bitplane_lop3` (`U=16` baseline vs `U=64` autonomous CUDAGraph)
      * `alien_v9_lfm3_conv_sparse` (`U=64` autonomous CUDAGraph, `conv_keep_frac=0.50`)
      * `alien_v9_lfm3_ultra` (`U=32` & `U=64` autonomous CUDAGraph, `1-Bit Sign Scout` + `W3A16` sparse Conv)
  - Moonshot 7B (`EXACT=True` `M=5` Self-Speculative Verification on `v8` & `v9_ultra`):
      * Prose + Code prompts, verifying `EXACT=True` token-for-token parity against non-speculative `U=64`!

Saves clean JSON to `E:\\polynomial-for-AI\\inference\\lfm3_wave7_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\inference\\bench_lfm3_wave7.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

from lfm3_wave7_engine import Lfm3Wave7Engine  # noqa: E402

REF_PATH = Path(r"E:\hf_cache\lfm3_ref_outputs.pt")
OUT_JSON = Path(_THIS_DIR) / "lfm3_wave7_results.json"

PROSE_PROMPT = "Explain how gradient descent optimizes neural network weights step by step:"
CODE_EDIT_PROMPT = (
    "Refactor the following Python class to add type annotations and docstrings while preserving all logic:\n\n"
    "class RingBuffer:\n"
    "    def __init__(self, capacity):\n"
    "        self.capacity = capacity\n"
    "        self.buf = [None] * capacity\n"
    "        self.head = 0\n"
    "        self.size = 0\n"
    "    def push(self, item):\n"
    "        idx = (self.head + self.size) % self.capacity\n"
    "        self.buf[idx] = item\n"
    "        if self.size < self.capacity:\n"
    "            self.size += 1\n"
    "        else:\n"
    "            self.head = (self.head + 1) % self.capacity\n"
    "    def pop(self):\n"
    "        if self.size == 0:\n"
    "            return None\n"
    "        item = self.buf[self.head]\n"
    "        self.head = (self.head + 1) % self.capacity\n"
    "        self.size -= 1\n"
    "        return item\n\n"
    "Refactored version:\n```python\n"
)


@torch.inference_mode()
def _eval_fidelity(w7: Lfm3Wave7Engine, ref: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if ref is None or "prompt_ids" not in ref or "prefill_logits" not in ref:
        return None
    eng = w7.engine
    p_ids = [int(x) for x in ref["prompt_ids"].tolist()]
    eng.cache.reset_all(clear_prefix_cache=True)
    # Run prefill and inspect last-token logits against HF BF16 reference
    x_ids = torch.tensor(p_ids, device=eng.device, dtype=torch.long)
    full_slots, slid_slots, _ = eng.cache.allocate_prefill_tokens(0, len(p_ids))
    h_last = eng._prefill_forward(
        0, x_ids, full_slots, slid_slots, start_pos=0, is_first_prefill=True
    )
    h_last = eng.kb.rmsnorm(h_last[-1:], eng.embedding_norm, eng.config.norm_eps)
    logits = eng.lm_head.forward(h_last, eng.kb, scratch=eng._dequant_scratch)[0].float()
    ref_logits = ref["prefill_logits"].to(eng.device).float()
    cos = float(F.cosine_similarity(logits.unsqueeze(0), ref_logits.unsqueeze(0)).item())
    top1_match = int(logits.argmax().item()) == int(ref_logits.argmax().item())
    return {
        "cosine_similarity": round(cos, 6),
        "top1_match": top1_match,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LFM3-1.7B Wave 7 (U=32/64 + v8/v9 M=5 Speculative)")
    parser.add_argument("--model-path", type=str, default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--conv-keep-frac", type=float, default=0.50)
    parser.add_argument("--cascaded-gate-thresh", type=float, default=0.15)
    parser.add_argument("--scout-1bit-thresh", type=float, default=0.10)
    parser.add_argument("--out", type=str, default=str(OUT_JSON))
    args = parser.parse_args()

    ref: Optional[Dict[str, Any]] = None
    if REF_PATH.is_file():
        ref = torch.load(REF_PATH, map_location="cpu", weights_only=False)
        print(f"[Ref] Loaded {REF_PATH}", flush=True)

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "model_id": args.model_path,
        "decode_tokens": args.decode_tokens,
        "conv_keep_frac": args.conv_keep_frac,
        "cascaded_gate_thresh": args.cascaded_gate_thresh,
        "scout_1bit_thresh": args.scout_1bit_thresh,
        "runs": {},
    }

    configs = [
        ("alien_v8_bitplane_lop3", [16, 64], True),
        ("alien_v9_lfm3_conv_sparse", [64], False),
        ("alien_v9_lfm3_ultra", [32, 64], True),
    ]

    for mode, unrolls, run_spec in configs:
        print(f"\n======================================================================", flush=True)
        print(f"=== LFM3-1.7B Wave 7: {mode} ===", flush=True)
        print(f"======================================================================", flush=True)
        torch.cuda.reset_peak_memory_stats()
        w7 = Lfm3Wave7Engine(
            model_path=args.model_path,
            mode=mode,
            cascaded_gate_thresh=args.cascaded_gate_thresh,
            conv_keep_frac=args.conv_keep_frac,
            scout_1bit_thresh=args.scout_1bit_thresh,
        )

        prose_ids = (
            [int(x) for x in ref["prompt_ids"].tolist()]
            if (ref is not None and "prompt_ids" in ref)
            else w7.tokenizer.encode(PROSE_PROMPT)
        )
        code_ids = w7.tokenizer.encode(CODE_EDIT_PROMPT)

        # Warmup prefill (triggers auto-calibration on v9 modes)
        _ = w7.generate_unrolled(prose_ids, max_new_tokens=32, unroll=16)
        fid = _eval_fidelity(w7, ref)
        if fid is not None:
            print(f"  [Fidelity] cos_vs_BF16 = {fid['cosine_similarity']:.6f} | top1_match = {fid['top1_match']}", flush=True)

        mode_entry: Dict[str, Any] = {"fidelity": fid, "unrolled": {}, "speculative": {}}
        base_prose_ids: List[int] = []
        base_code_ids: List[int] = []

        for u in unrolls:
            r_prose = w7.generate_unrolled(prose_ids, max_new_tokens=args.decode_tokens, unroll=u)
            base_prose_ids = r_prose["token_ids"]
            print(
                f"  [7A U={u:2d} Prose] {r_prose['decode_tok_s']:6.1f} tok/s ({r_prose['tpot_ms']:5.3f} ms/tok) | "
                f"VRAM={r_prose['peak_vram_mb']:.1f} MB | sample={r_prose['sample_20tok']!r}",
                flush=True,
            )
            mode_entry["unrolled"][f"U{u}_prose"] = {k: v for k, v in r_prose.items() if k != "token_ids"}

        if run_spec:
            r_code_base = w7.generate_unrolled(code_ids, max_new_tokens=args.decode_tokens, unroll=64)
            base_code_ids = r_code_base["token_ids"]
            print(
                f"  [7A U=64 Code ] {r_code_base['decode_tok_s']:6.1f} tok/s ({r_code_base['tpot_ms']:5.3f} ms/tok)",
                flush=True,
            )
            mode_entry["unrolled"]["U64_code"] = {k: v for k, v in r_code_base.items() if k != "token_ids"}

            # Moonshot 7B: EXACT=True M=5 Speculative on Prose & Code
            for tag, p_ids, ref_toks in [("prose", prose_ids, base_prose_ids), ("code", code_ids, base_code_ids)]:
                r_spec = w7.generate_speculative_wave7(p_ids, max_new_tokens=args.decode_tokens, draft_k=4)
                exact = (r_spec["token_ids"] == ref_toks)
                n_eq = sum(a == b for a, b in zip(r_spec["token_ids"], ref_toks))
                print(
                    f"  [7B M=5 {tag:5s}] {r_spec['decode_tok_s']:6.1f} tok/s ({r_spec['tpot_ms']:5.3f} ms/tok) | "
                    f"EXACT={exact} ({n_eq}/{len(ref_toks)}) | accept={100.0 * r_spec['spec_accept_rate']:.1f}% "
                    f"({r_spec['spec_accepted']}/{r_spec['spec_proposed']})",
                    flush=True,
                )
                mode_entry["speculative"][tag] = {
                    **{k: v for k, v in r_spec.items() if k != "token_ids"},
                    "exact_match": exact,
                    "exact_token_matches": n_eq,
                }

        results["runs"][mode] = mode_entry
        del w7
        gc.collect()
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
