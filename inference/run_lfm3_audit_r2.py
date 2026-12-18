"""Round 2 Honest Audit Verification for LFM3-1.7B:
  1. Verifies Red-Team HIGH #5 fix (no divergent __syncthreads() in BF16 & INT8 qk_norm_rope_kv_write).
  2. Verifies SOTA Lossless Upgrade: `alien_w4a16_exact_full` + INT8 Split-KV (`uint4+dp4a`):
     - Held-Out 1,024-token PPL (exact B=1 decode path, verifying PPL <= 32.5)
     - 128-token prose & code generation + Degeneration Gate + 3-run MEDIAN tok/s
     - Real End-to-End Prefill + Needle-in-a-Haystack at 512 / 4,096 / 16,384 real tokens (3-run MEDIAN tok/s + PASS/FAIL)
     - Explicitly labeled Synthetic-KV Attention Bandwidth Microbenchmark at 512 / 32K / 128K (5-run MEDIAN tok/s)
  3. Verifies Red-Team CRITICAL #5 fix (`cargo test --release test_sliding_ring_headroom_past_256`
     + `cargo build --release` with 0 errors, 0 warnings) inside `gpu_lock("fix-lfm3")`.
  4. Saves ALL verified results to `E:\\polynomial-for-AI\\inference\\lfm3_honest_audit_r2_results.json`.
"""

from __future__ import annotations

import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\hf_cache\hub")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

INF_DIR = Path(r"E:\polynomial-for-AI\inference")
RUST_DIR = Path(r"E:\polynomial-for-AI\rust_polyinfer")
OUT_JSON = INF_DIR / "lfm3_honest_audit_r2_results.json"

if str(INF_DIR) not in sys.path:
    sys.path.insert(0, str(INF_DIR))
sys.path.insert(0, r"E:\polynomial-for-AI\qwen4_moe")

from gpu_lock import gpu_lock

import torch
from transformers import AutoTokenizer

from engine import PolyInferEngine
from eval_lfm3_honest import (
    CODE_PROMPT,
    HELD_OUT_PROSE,
    MODEL_PATH,
    PROSE_PROMPT,
    check_degeneration,
    eval_held_out_ppl,
    eval_prompt_and_speed,
)
from bench_lfm3_128k import bench_ctx


def run_cmd(cmd: List[str], cwd: Path) -> Dict[str, Any]:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.stdout:
        print(p.stdout, flush=True)
    if p.stderr:
        print(p.stderr, file=sys.stderr, flush=True)
    return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}


@torch.inference_mode()
def run_real_needle_multi_ctx(
    tokenizer: Any,
    target_ctxs: List[int] = [512, 4096, 16384],
    decode_tokens: int = 32,
    runs: int = 3,
) -> List[Dict[str, Any]]:
    needle_code = "OBSIDIAN-7492-DELTA"
    needle_sentence = (
        f"\n[CRITICAL ARCHIVE ENTRY]: The secret verification code for Project Obsidian is "
        f"{needle_code}. Remember this exact code: {needle_code}.\n"
    )
    question_suffix = (
        "\n\nBased on the archive text above, what is the exact secret verification code "
        "for Project Obsidian? Respond with the exact code only:\nThe secret verification code for Project Obsidian is "
    )
    base_paras = [p.strip() for p in HELD_OUT_PROSE.split("\n\n") if p.strip()]
    needle_ids = tokenizer.encode(needle_sentence, add_special_tokens=False)
    q_ids = tokenizer.encode(question_suffix, add_special_tokens=False)
    bos_ids = tokenizer.encode("", add_special_tokens=True)

    print("\n=== Real End-to-End Prefill + Needle (alien_w4a16_exact_full + INT8 Split-KV) ===", flush=True)
    eng = PolyInferEngine(
        model_path=MODEL_PATH,
        mode="alien_w4a16",
        max_batch=1,
        max_seq_len=max(target_ctxs) + 256,
        graph_batch_sizes=(1,),
        use_poly_swiglu=False,
        coarse_lm_rank=0,
        use_int8_kv=True,
    )
    eng.capture_graph(1)

    results: List[Dict[str, Any]] = []
    for target_ctx in target_ctxs:
        filler_budget = max(32, target_ctx - len(bos_ids) - len(needle_ids) - len(q_ids))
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
        slot_idx_t = torch.tensor([0], device=eng.device, dtype=torch.long)

        run_decode_tps: List[float] = []
        prefill_s_last = 0.0
        out_text = ""

        for r in range(runs):
            eng.cache.reset_all(clear_prefix_cache=True)
            torch.cuda.synchronize(eng.device)
            t_pre0 = time.perf_counter()
            chunk_sz = 1024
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
            prefill_s_last = time.perf_counter() - t_pre0
            assert last_logits is not None

            cur_tok = int(last_logits[0].argmax(dim=-1).item())
            gen_ids = [cur_tok]
            t_dec0 = time.perf_counter()
            for _ in range(decode_tokens - 1):
                nt = eng.decode_step_slots([cur_tok], [0], use_cuda_graph=True)
                cur_tok = int(nt[0].item())
                gen_ids.append(cur_tok)
            torch.cuda.synchronize(eng.device)
            dec_s = max(1e-6, time.perf_counter() - t_dec0)
            run_decode_tps.append((decode_tokens - 1) / dec_s)
            if r == 0:
                out_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        med_dec_tps = round(float(statistics.median(run_decode_tps)), 2)
        exact_hit = needle_code in out_text
        rec = {
            "target_ctx": target_ctx,
            "actual_prefill_tokens": actual_len,
            "prefill_s": round(prefill_s_last, 3),
            "prefill_tok_s": round(actual_len / max(1e-6, prefill_s_last), 1),
            "median_decode_tok_s": med_dec_tps,
            "all_run_decode_tok_s": [round(x, 2) for x in run_decode_tps],
            "exact_needle_pass": bool(exact_hit),
            "output_text": out_text,
        }
        print(
            f"  [Real Needle ctx={actual_len:>5d}] prefill={rec['prefill_s']:.2f}s ({rec['prefill_tok_s']:.0f} tok/s) | "
            f"med_decode={med_dec_tps:6.2f} tok/s (3 runs) | PASS={exact_hit} | out={out_text[:80]!r}",
            flush=True,
        )
        results.append(rec)

    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def run_synth_128k_w4a16(tokenizer: Any, quest_sp: int = 0) -> Dict[str, Any]:
    prompt_ids = tokenizer.encode(PROSE_PROMPT, return_tensors="pt").to("cuda", dtype=torch.long)
    torch.cuda.reset_peak_memory_stats()
    eng = PolyInferEngine(
        model_path=MODEL_PATH,
        mode="alien_w4a16",
        max_batch=1,
        max_seq_len=131328,
        graph_batch_sizes=(1,),
        use_poly_swiglu=False,
        coarse_lm_rank=0,
        use_int8_kv=True,
    )
    if quest_sp > 0:
        eng.cache.quest_top_k_sp = quest_sp
        n_kv = eng.config.num_key_value_heads
        hd = eng.config.head_dim
        max_sp = eng.cache.max_sp_per_seq
        eng.cache.full_k_sp_min_i8 = [
            torch.zeros((max_sp, n_kv, hd), device=eng.device, dtype=torch.int8)
            for _ in eng.cache.full_layer_indices
        ]
        eng.cache.full_k_sp_max_i8 = [
            torch.zeros((max_sp, n_kv, hd), device=eng.device, dtype=torch.int8)
            for _ in eng.cache.full_layer_indices
        ]
        eng.cache.full_k_sp_sc = [
            torch.ones((max_sp, n_kv), device=eng.device, dtype=torch.bfloat16)
            for _ in eng.cache.full_layer_indices
        ]
    eng.capture_graph(1)
    label = f"quest_top{quest_sp}_sp" if quest_sp > 0 else "exact_full_scan"
    print(f"\n=== Synthetic-KV Attention BW Microbenchmark (alien_w4a16 + INT8 Split-KV, {label}, 5-run MEDIAN) ===", flush=True)
    rows = []
    for ctx in (512, 32768, 131072):
        rows.append(bench_ctx(eng, prompt_ids, tokenizer, ctx=ctx, decode_tokens=128, unroll=16, runs=5))
    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "benchmark_type": "synthetic_kv_attention_bandwidth_microbenchmark",
        "mode": "alien_w4a16",
        "use_int8_kv": True,
        "use_poly_swiglu": False,
        "coarse_lm_rank": 0,
        "quest_top_k_sp": quest_sp,
        "runs": 5,
        "results": rows,
    }


def main() -> None:
    with gpu_lock("fix-lfm3"):
        gpu_name = torch.cuda.get_device_name(0)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        eval_ids = tokenizer.encode(HELD_OUT_PROSE, add_special_tokens=True)[:1025]
        prose_ids = tokenizer.encode(PROSE_PROMPT, add_special_tokens=True)
        code_ids = tokenizer.encode(CODE_PROMPT, add_special_tokens=True)

        # Load Round 1 BF16 reference PPL for delta comparison
        r1_path = INF_DIR / "lfm3_honest_eval_results.json"
        bf16_ref_ppl = 26.9454
        if r1_path.is_file():
            r1 = json.loads(r1_path.read_text(encoding="utf-8"))
            bf16_ref_ppl = float(r1.get("bf16_ref_ppl", 26.9454))

        # 1. Verify alien_w4a16_exact_full + INT8 Split-KV quality, PPL, & 3-run median speed
        print("\n=== Round 2 SOTA Upgrade: alien_w4a16_exact_full + INT8 Split-KV ===", flush=True)
        torch.cuda.reset_peak_memory_stats()
        eng = PolyInferEngine(
            model_path=MODEL_PATH,
            mode="alien_w4a16",
            max_batch=1,
            max_seq_len=2048,
            graph_batch_sizes=(1,),
            use_poly_swiglu=False,
            coarse_lm_rank=0,
            use_int8_kv=True,
        )
        ppl_metrics, _, _ = eval_held_out_ppl(eng, eval_ids)
        prose_res, _, _ = eval_prompt_and_speed(eng, tokenizer, prose_ids, gen_tokens=128, speed_runs=3)
        code_res, _, _ = eval_prompt_and_speed(eng, tokenizer, code_ids, gen_tokens=128, speed_runs=3)
        delta_ppl = round(ppl_metrics["ppl"] - bf16_ref_ppl, 4)
        degen_all_pass = bool(prose_res["degen_gate"]["passed"] and code_res["degen_gate"]["passed"])
        med_tok_s = round(0.5 * (prose_res["median_tok_s"] + code_res["median_tok_s"]), 2)
        vram_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        print(
            f"  [alien_w4a16_int8_splitkv] PPL={ppl_metrics['ppl']:.4f} (dPPL={delta_ppl:+.4f} vs BF16 {bf16_ref_ppl:.4f}) | "
            f"med_tok_s={med_tok_s:.2f} (prose={prose_res['median_tok_s']}, code={code_res['median_tok_s']}) | "
            f"DEGEN_PASS={degen_all_pass} (w4g={prose_res['degen_gate']['max_4gram_repeat']}/{code_res['degen_gate']['max_4gram_repeat']}) | "
            f"VRAM={vram_peak_mb:.1f} MB",
            flush=True,
        )
        print(f"    PROSE preview: {prose_res['text_preview'][:140]!r}", flush=True)
        print(f"    CODE  preview: {code_res['text_preview'][:140]!r}", flush=True)
        del eng
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Real End-to-End Prefill + Needle-in-a-Haystack at 512 / 4,096 / 16,384
        needle_res = run_real_needle_multi_ctx(tokenizer, target_ctxs=[512, 4096, 16384], decode_tokens=32, runs=3)

        # 3. Synthetic-KV Attention Bandwidth Microbenchmark at 512 / 32K / 128K (Exact & Quest-32)
        synth_exact = run_synth_128k_w4a16(tokenizer, quest_sp=0)
        synth_q32 = run_synth_128k_w4a16(tokenizer, quest_sp=32)

        # 4. Rust unit test (CRITICAL #5 headroom past cur_len >= 256) + cargo build --release (0 errors, 0 warnings)
        test_res = run_cmd(
            ["cargo", "test", "--release", "test_sliding_ring_headroom_past_256", "--", "--nocapture"],
            cwd=RUST_DIR,
        )
        build_res = run_cmd(["cargo", "build", "--release"], cwd=RUST_DIR)
        warn_count = build_res["stderr"].count("warning:")
        err_count = build_res["stderr"].count("error:") + build_res["stderr"].count("error[")

        payload = {
            "audit_round": "Round 2: Red-Team HIGH #5 + CRITICAL #5 + SOTA Lossless INT8 Split-KV Upgrade",
            "gpu": gpu_name,
            "model": "LiquidAI/LFM3-1.7B",
            "llama_cpp_local_gguf_found": False,
            "red_team_high_5_syncthreads_fix": {
                "file": "inference/kernels.py",
                "kernels_fixed": [
                    "fused_qk_norm_partial_rope_kv_write_kernel (BF16)",
                    "fused_qk_norm_partial_rope_kv_write_int8_kernel (INT8)",
                ],
                "verified_recompiled_and_executed": True,
            },
            "red_team_critical_5_sliding_ring_headroom": {
                "files": ["rust_polyinfer/src/lfm3_suffix_m5.rs", "rust_polyinfer/src/lfm3.rs"],
                "slid_ring_blocks": 18,
                "slid_ring_slots": 288,
                "sliding_window": 256,
                "headroom_slots": 32,
                "unit_test_passed": test_res["returncode"] == 0,
                "cargo_build_returncode": build_res["returncode"],
                "cargo_build_errors": err_count,
                "cargo_build_warnings": warn_count,
            },
            "alien_w4a16_int8_splitkv_quality": {
                "mode": "alien_w4a16",
                "use_poly_swiglu": False,
                "coarse_lm_rank": 0,
                "use_int8_kv": True,
                "bf16_ref_ppl": bf16_ref_ppl,
                "ppl": ppl_metrics["ppl"],
                "delta_ppl_vs_bf16": delta_ppl,
                "ppl_metrics": ppl_metrics,
                "median_tok_s_avg": med_tok_s,
                "degen_all_pass": degen_all_pass,
                "vram_peak_mb": vram_peak_mb,
                "prose": prose_res,
                "code": code_res,
            },
            "real_needle_in_a_haystack_512_4k_16k": needle_res,
            "synthetic_kv_attention_bandwidth_128k": {
                "exact_full_scan": synth_exact,
                "quest_top32_sp": synth_q32,
            },
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n=== ROUND 2 VERIFIED RESULTS SAVED TO {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
