"""Wave 0: Official HuggingFace Eager BF16 Baseline + Loop-0 vs Loop-1 Anatomy Eval for Nanbeige/Nanbeige4.3-3B.

Measures:
  1. Real 64-token greedy generation speed (tok/s, ms/tok, VRAM) across Prose, Code, and Math.
  2. Context scaling (512, 4096, 8192, 16384 — catching OOM cleanly on 12 GB RTX 3060!).
  3. Critical Looped-Transformer Diagnostic (`num_loops = 2`):
     - Exact Loop-0 vs Loop-1 top-1 agreement (`argmax(lm_head(h_loop0)) == argmax(lm_head(h_loop1))`)
     - High-confidence Loop-0 agreement at max_prob >= 0.85 / 0.90 / 0.95 / 0.98
     - Cosine similarity `cos(h_loop0, h_loop1)`
  4. Saves exact Gold BF16 reference hidden states & token IDs for Wave 1-3 cosine verification!
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = r"E:\models\Nanbeige4.3-3B"
OUT_JSON = r"E:\polynomial-for-AI\nanbeige_engine\base_eval_nanbeige.json"
REF_TENSORS_PT = r"E:\models\Nanbeige4.3-3B\base_ref_tensors.pt"

PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]


def _format_prompt(tok: Any, prompt: str) -> List[int]:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return tok.encode(text, add_special_tokens=False)
        except Exception:
            pass
    return tok.encode(prompt)


@torch.inference_mode()
def run_loop_anatomy(model: Any, tok: Any) -> Dict[str, Any]:
    """Run exact Loop-0 vs Loop-1 agreement diagnostic across all 3 prompts (prefill + 32 tokens each)."""
    inner = model.model
    lm_head = model.lm_head
    layers = inner.layers
    norm = inner.norm

    total_toks = 0
    top1_agree = 0
    top5_hit = 0
    cos_sum = 0.0
    conf_buckets = {0.80: [0, 0], 0.90: [0, 0], 0.95: [0, 0], 0.98: [0, 0]}

    for label, prompt in PROMPTS:
        ids = _format_prompt(tok, prompt)
        inp = torch.tensor([ids], device=model.device, dtype=torch.long)
        # Run 1 forward pass with manual 2-loop capture on the prompt sequence
        # (Exact match to NanbeigeModel.forward: Loop 0 -> norm -> Loop 1 -> norm)
        emb = inner.embed_tokens(inp)
        seq_len = inp.shape[1]
        pos_ids = torch.arange(seq_len, device=model.device, dtype=torch.long).unsqueeze(0)

        h = emb
        for layer in layers:
            h = layer(h, position_ids=pos_ids, use_cache=False)[0]
        h_loop0 = norm(h)

        h2 = h_loop0
        for layer in layers:
            h2 = layer(h2, position_ids=pos_ids, use_cache=False)[0]
        h_loop1 = norm(h2)

        logits0 = lm_head(h_loop0)[0]  # [seq, V]
        logits1 = lm_head(h_loop1)[0]  # [seq, V]

        p0 = F.softmax(logits0.float(), dim=-1)
        max_p0, pred0 = p0.max(dim=-1)
        pred1 = logits1.argmax(dim=-1)
        top5_0 = logits0.topk(5, dim=-1).indices

        c = F.cosine_similarity(h_loop0[0].float(), h_loop1[0].float(), dim=-1)
        cos_sum += float(c.sum().item())
        total_toks += seq_len
        top1_agree += int((pred0 == pred1).sum().item())
        top5_hit += int((top5_0 == pred1.unsqueeze(-1)).any(dim=-1).sum().item())

        for thr in conf_buckets:
            m = max_p0 >= thr
            conf_buckets[thr][0] += int(m.sum().item())
            conf_buckets[thr][1] += int((m & (pred0 == pred1)).sum().item())

        del emb, h, h_loop0, h2, h_loop1, logits0, logits1, p0
        torch.cuda.empty_cache()

    res = {
        "total_tokens_evaluated": total_toks,
        "loop0_vs_loop1_top1_match_pct": round(100.0 * top1_agree / max(1, total_toks), 2),
        "loop0_top5_contains_loop1_top1_pct": round(100.0 * top5_hit / max(1, total_toks), 2),
        "mean_cos_h_loop0_vs_h_loop1": round(cos_sum / max(1, total_toks), 5),
        "high_conf_buckets": {
            str(thr): {
                "coverage_pct": round(100.0 * cnt / max(1, total_toks), 2),
                "exact_match_pct": round(100.0 * hit / max(1, cnt), 2) if cnt > 0 else 0.0,
            }
            for thr, (cnt, hit) in conf_buckets.items()
        },
    }
    print(f"\n[LOOP-0 vs LOOP-1 ANATOMY]\n{json.dumps(res, indent=2)}", flush=True)
    return res


@torch.inference_mode()
def main() -> None:
    print(f"=== Wave 0: HF Eager BF16 Baseline Eval — {MODEL_DIR} ===", flush=True)
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0
    vram_load_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[Loaded BF16] {load_s:.2f}s | VRAM={vram_load_gb:.3f} GB", flush=True)

    # 1. Loop-0 vs Loop-1 Anatomy
    loop_anatomy = run_loop_anatomy(model, tok)

    # 2. Real 64-token greedy generation across Prose, Code, Math + save probe hidden states
    gens: Dict[str, Any] = {}
    ref_tensors: Dict[str, Any] = {}
    for label, prompt in PROMPTS:
        ids = _format_prompt(tok, prompt)
        inp = torch.tensor([ids], device=model.device, dtype=torch.long)

        # Capture exact probe hidden state on prompt last token
        out_pf = model(inp, use_cache=True, output_hidden_states=True)
        h_last = out_pf.hidden_states[-1][0, -1].detach().float().cpu().clone()
        past = out_pf.past_key_values
        next_tok = int(out_pf.logits[0, -1].argmax().item())
        ref_tensors[f"h_{label}"] = h_last
        ref_tensors[f"prompt_ids_{label}"] = torch.tensor(ids, dtype=torch.long)
        del out_pf

        gen_ids = [next_tok]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        max_new = 64
        for _ in range(max_new - 1):
            if next_tok == tok.eos_token_id:
                break
            cur_in = torch.tensor([[next_tok]], device=model.device, dtype=torch.long)
            out_step = model(cur_in, past_key_values=past, use_cache=True)
            past = out_step.past_key_values
            next_tok = int(out_step.logits[0, -1].argmax().item())
            gen_ids.append(next_tok)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n_dec = max(1, len(gen_ids) - 1)
        tok_s = n_dec / max(dt, 1e-9)
        ms_tok = (dt * 1000.0) / n_dec
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        text = tok.decode(gen_ids, skip_special_tokens=True)

        gens[label] = {
            "prompt": prompt,
            "prompt_tokens": len(ids),
            "generated_tokens": len(gen_ids),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "peak_vram_gb": round(peak_gb, 3),
            "generated_ids": gen_ids,
            "generated_text": text,
        }
        ref_tensors[f"gen_ids_{label}"] = torch.tensor(gen_ids, dtype=torch.long)
        print(f"\n[HF Eager BF16 — {label}] {tok_s:.2f} tok/s ({ms_tok:.2f} ms/tok) | Peak VRAM={peak_gb:.3f} GB\n{text}\n", flush=True)
        del past
        torch.cuda.empty_cache()

    torch.save(ref_tensors, REF_TENSORS_PT)
    print(f"[Saved Reference Tensors] {REF_TENSORS_PT}", flush=True)

    # 3. Context scaling sweep (512, 4096, 8192, 16384 — honest OOM check!)
    ctx_sweep: Dict[str, Any] = {}
    for ctx in (512, 4096, 8192, 16384):
        torch.cuda.empty_cache()
        try:
            # Chunked prefill of `ctx` tokens so prefill itself doesn't OOM unnecessarily
            past = None
            chunk = 512
            dummy_ids = torch.full((1, ctx), 100, device=model.device, dtype=torch.long)
            for start in range(0, ctx, chunk):
                out_c = model(dummy_ids[:, start : start + chunk], past_key_values=past, use_cache=True)
                past = out_c.past_key_values
                del out_c
            # Measure 8 decode steps
            cur_in = torch.tensor([[100]], device=model.device, dtype=torch.long)
            # 2 warmup
            for _ in range(2):
                out_s = model(cur_in, past_key_values=past, use_cache=True)
                past = out_s.past_key_values
                del out_s
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(8):
                out_s = model(cur_in, past_key_values=past, use_cache=True)
                past = out_s.past_key_values
                del out_s
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tok_s = 8.0 / max(dt, 1e-9)
            ms_tok = (dt * 1000.0) / 8.0
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            ctx_sweep[str(ctx)] = {"tok_s": round(tok_s, 2), "ms_tok": round(ms_tok, 2), "vram_gb": round(vram_gb, 3)}
            print(f"  [HF BF16 ctx={ctx:>5d}] {tok_s:6.2f} tok/s ({ms_tok:7.2f} ms/tok) | VRAM={vram_gb:.3f} GB", flush=True)
            del past, dummy_ids
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            ctx_sweep[str(ctx)] = {"status": "OOM"}
            print(f"  [HF BF16 ctx={ctx:>5d}] OOM on 12 GB RTX 3060!", flush=True)
            torch.cuda.empty_cache()
            break

    payload = {
        "model": "Nanbeige/Nanbeige4.3-3B",
        "dtype": "bfloat16",
        "load_s": round(load_s, 2),
        "vram_load_gb": round(vram_load_gb, 3),
        "loop_anatomy": loop_anatomy,
        "generations": gens,
        "ctx_sweep": ctx_sweep,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
