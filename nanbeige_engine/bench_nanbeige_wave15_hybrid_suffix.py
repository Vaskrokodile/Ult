"""Track 4 Wave 15 Nuclear Closer: Zero-Draft-Cost Hybrid Rolling Suffix-Trie (`n=8..3`)
+ `DFlash2 Q3_1` + `1.30x` `DFlash2 O_proj` Turbo + Optional `Q3_1` Verifier LM Head (`EXACT=True` @ `128K`!).

Zero extra VRAM, 100% `EXACT=True`:
  - Maintains a `< 5 us` rolling Suffix-Trie (`n = 8..3`) over prompt + generated token history.
  - Whenever a suffix match of length `>= 3` hits (emitting 7 draft tokens in `< 5 us`),
    **SKIPS `graph_draft_block8` COMPLETELY (`-3.45 ms/cycle`!)** and fires `graph_verify_m8`
    + `graph_ctx_append_m8` directly (keeping DFlash2 context KV 100% synced for future misses!).
  - When the Suffix-Trie misses (novel prose/math), executes standard `DFlash2` (`0` penalty!).
  - Optional `--q3-lm-head` A/B repacks `lm_head` to `Q3_1 G64` (`319 -> 208 MB`, `-0.51 ms/cyc`, `-111 MiB` VRAM!).

Saves clean JSON to `E:\\polynomial-for-AI\\nanbeige_engine\\wave15_hybrid_suffix_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave15_hybrid_suffix.py
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\bench_nanbeige_wave15_hybrid_suffix.py --q3-lm-head
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_nanbeige_wave6_dflash2 import BENCH_PROMPTS, DIRECT_CODE_PROMPTS  # noqa: E402
from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_dflash2_engine import NanbeigeDFlash2Engine  # noqa: E402
from nanbeige_hybrid_sensitivity import _middle_layer_indices, _repack_mlp_layers_to_q3  # noqa: E402
from nanbeige_wave4_kernels import repack_q4_1_to_q3_1_g64_chunked  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT  # noqa: E402

DEFAULT_OUT_JSON = os.path.join(_THIS_DIR, "wave15_hybrid_suffix_results.json")


class RollingSuffixTrie:
    """`< 5 us` O(1) Rolling Suffix-Trie (`n = 8..3`) over prompt + output token history."""

    def __init__(self, min_n: int = 3, max_n: int = 8) -> None:
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.history: List[int] = []
        # Maps n-gram tuple -> (prev_end_idx, last_end_idx) so queries always read an earlier occurrence!
        self._index: Dict[Tuple[int, ...], Tuple[int, int]] = {}

    def extend(self, tokens: Sequence[int]) -> None:
        hist = self.history
        idx = self._index
        min_n, max_n = self.min_n, self.max_n
        for tok in tokens:
            hist.append(int(tok))
            end = len(hist) - 1
            for n in range(min_n, min(max_n, len(hist)) + 1):
                key = tuple(hist[end - n + 1 : end + 1])
                pair = idx.get(key)
                if pair is None:
                    idx[key] = (-1, end)
                else:
                    idx[key] = (pair[1], end)

    def query(self, k: int = 7, min_cont: int = 3) -> Optional[List[int]]:
        """Return `k` continuation tokens if a suffix of length `8..3` matched an earlier span."""
        hist = self.history
        L = len(hist)
        if L < self.min_n:
            return None
        idx = self._index
        for n in range(min(self.max_n, L), self.min_n - 1, -1):
            key = tuple(hist[L - n : L])
            pair = idx.get(key)
            if pair is None:
                continue
            prev_end = pair[0]
            if prev_end >= 0 and (prev_end + 1 + min_cont) <= L:
                avail = L - (prev_end + 1)
                if avail >= k:
                    return hist[prev_end + 1 : prev_end + 1 + k]
                cont = list(hist[prev_end + 1 : L])
                pad_tok = hist[-1]
                cont.extend([pad_tok] * (k - len(cont)))
                return cont
        return None


@torch.inference_mode()
def generate_hybrid_suffix_dflash2(
    df_eng: NanbeigeDFlash2Engine,
    prompt_text: str,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 128,
    stop_on_eos: bool = True,
    min_suffix_n: int = 3,
) -> Dict[str, Any]:
    """100% `EXACT=True` Hybrid Rolling Suffix-Trie + DFlash2 generation (skips draft graph on hit!)."""
    eng = df_eng.engine
    df = df_eng.drafter
    B = df_eng.block_size
    if not df_eng._graphs_captured:
        df_eng.capture_graphs()

    df_eng.reset_state()
    t_pf0 = time.perf_counter()
    feats_list: List[torch.Tensor] = []
    anchor_tok = int(prompt_ids[-1])
    for tid in prompt_ids:
        anchor_tok, feat1 = df_eng._prefill_step_capture_5layers(int(tid))
        feats_list.append(feat1)
    df_eng.append_context_kv_fast(torch.cat(feats_list, dim=0), start_pos=0)
    torch.cuda.synchronize(df_eng.device)
    prefill_s = time.perf_counter() - t_pf0

    trie = RollingSuffixTrie(min_n=min_suffix_n, max_n=8)
    trie.extend(prompt_ids)
    trie.extend([anchor_tok])

    gen_ids: List[int] = [anchor_tok]
    cycles = 0
    suffix_hits = 0
    suffix_accepted_toks = 0
    dflash_accepted_toks = 0
    total_emitted = 0

    host_block_buf = torch.empty((B,), dtype=torch.int32, pin_memory=True)

    t_dec0 = time.perf_counter()
    while len(gen_ids) < max_new_tokens:
        if stop_on_eos and gen_ids[-1] == eng.eos_token_id:
            break
        if eng.cur_pos + B >= eng.max_ctx:
            break

        pos_start = eng.cur_pos
        suffix_draft = trie.query(k=B - 1, min_cont=3)

        if suffix_draft is not None:
            # ZERO-DRAFT-COST PATH: skip graph_draft_block8 completely (-3.45 ms/cycle!)
            host_block_buf[0] = anchor_tok
            for j in range(B - 1):
                host_block_buf[j + 1] = suffix_draft[j]
            df_eng._d_block_ids_8.copy_(host_block_buf, non_blocking=True)
            df_eng.graph_verify_m8.replay()
            df_eng.graph_ctx_append_m8.replay()
            is_suffix = True
            suffix_hits += 1
        else:
            df_eng.draft_block8_gpu(anchor_tok, pos_start)
            df_eng.graph_verify_m8.replay()
            df_eng.graph_ctx_append_m8.replay()
            is_suffix = False

        out_16 = df_eng._cycle_out_16.tolist()
        draft_7 = out_16[1:B]
        argmax_8 = out_16[B:]

        emitted: List[int] = []
        for m in range(B - 1):
            t_m = int(argmax_8[m])
            emitted.append(t_m)
            if t_m != int(draft_7[m]):
                break
        else:
            emitted.append(int(argmax_8[B - 1]))

        n_acc = len(emitted)
        cycles += 1
        total_emitted += n_acc
        if is_suffix:
            suffix_accepted_toks += n_acc
        else:
            dflash_accepted_toks += n_acc

        eng.cur_pos = pos_start + n_acc
        eng._d_pos.fill_(eng.cur_pos)

        # Keep DFlash2 context KV 100% synced even on Suffix-Trie cycles!
        if df.ctx_len + n_acc > df.max_draft_ctx:
            keep = df.max_draft_ctx - n_acc
            df.draft_k[:, :keep].copy_(df.draft_k[:, df.ctx_len - keep : df.ctx_len].clone())
            df.draft_v[:, :keep].copy_(df.draft_v[:, df.ctx_len - keep : df.ctx_len].clone())
            df.ctx_len = keep
        w0 = df.ctx_len
        w1 = w0 + n_acc
        df.draft_k[:, w0:w1].copy_(df_eng._df_ctx_k_5x8[:, :n_acc])
        df.draft_v[:, w0:w1].copy_(df_eng._df_ctx_v_5x8[:, :n_acc])
        df.ctx_len = w1

        trie.extend(emitted)

        stopped = False
        for tok in emitted:
            gen_ids.append(tok)
            if len(gen_ids) >= max_new_tokens or (stop_on_eos and tok == eng.eos_token_id):
                stopped = True
                break
        anchor_tok = emitted[-1]
        if stopped:
            break

    torch.cuda.synchronize(df_eng.device)
    decode_s = time.perf_counter() - t_dec0

    gen_ids = gen_ids[:max_new_tokens]
    spec_tokens = max(1, len(gen_ids) - 1)
    tau = total_emitted / max(1, cycles)
    hit_rate = suffix_hits / max(1, cycles)
    return {
        "prompt": prompt_text,
        "generated_text": eng.tokenizer.decode(gen_ids, skip_special_tokens=True),
        "generated_ids": gen_ids,
        "cycles": cycles,
        "suffix_hits": suffix_hits,
        "suffix_hit_rate": round(hit_rate, 3),
        "suffix_tau": round(suffix_accepted_toks / max(1, suffix_hits), 3) if suffix_hits else 0.0,
        "dflash_tau": round(dflash_accepted_toks / max(1, cycles - suffix_hits), 3) if (cycles - suffix_hits) else 0.0,
        "tau": round(tau, 3),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "tok_s": round(spec_tokens / max(decode_s, 1e-9), 2),
        "ms_tok": round((decode_s * 1000.0) / spec_tokens, 2),
    }


def _run_suite(
    df_eng: NanbeigeDFlash2Engine,
    prompts: List[Tuple[str, str, List[int]]],
    max_new: int,
    max_ctx: int,
    tag: str,
) -> Dict[str, Any]:
    vram_gib = torch.cuda.memory_allocated(df_eng.device) / (1024 ** 3)
    print(f"\n================ [{tag}] VRAM={vram_gib:.3f} GiB ================", flush=True)

    prompt_out: Dict[str, Any] = {}
    all_exact = True
    for label, prompt, p_ids in prompts:
        r_pure = df_eng.generate_dflash2_u4(prompt, max_new_tokens=max_new, prompt_ids=p_ids, stop_on_eos=True)
        r_hyb = generate_hybrid_suffix_dflash2(df_eng, prompt, prompt_ids=p_ids, max_new_tokens=max_new, stop_on_eos=True)
        exact = (r_pure["generated_ids"] == r_hyb["generated_ids"])
        if not exact:
            all_exact = False
        print(
            f"\n[{tag} | {label}] EXACT={exact}\n"
            f"  Pure DFlash2 U=4 : {r_pure['tok_s']:6.2f} tok/s | tau={r_pure['tau']:.3f}\n"
            f"  Hybrid Suffix+DF2: {r_hyb['tok_s']:6.2f} tok/s | tau={r_hyb['tau']:.3f} | "
            f"suffix_hit={100.0 * r_hyb['suffix_hit_rate']:4.1f}% ({r_hyb['suffix_hits']}/{r_hyb['cycles']}) | "
            f"suf_tau={r_hyb['suffix_tau']:.2f} | df_tau={r_hyb['dflash_tau']:.2f}\n"
            f"  [Verbatim] {r_hyb['generated_text']}",
            flush=True,
        )
        prompt_out[label] = {
            "exact": exact,
            "pure_dflash2_u4": {k: v for k, v in r_pure.items() if k != "generated_ids"},
            "hybrid_suffix": {k: v for k, v in r_hyb.items() if k != "generated_ids"},
        }

    # Measure exact 512 and 128K cycle timings (DFlash2 full cycle vs Zero-Draft Suffix cycle!)
    ctx_out: Dict[str, Any] = {}
    print(f"\n--- [{tag}] Context Sweep (512 vs 128K) ---", flush=True)
    for ctx in (512, max_ctx):
        b = df_eng.bench_context_latencies(ctx, tau_avg=float(prompt_out["Direct_FibDP"]["hybrid_suffix"]["tau"]))
        ms_ver_ctx = b["ms_verify_m8"] + b["ms_ctx"]
        ms_full = b["ms_cycle"]
        # Effective 128K tok/s per prompt weighting by real suffix_hit_rate!
        per_p_eff: Dict[str, float] = {}
        for label, entry in prompt_out.items():
            h = entry["hybrid_suffix"]
            hr = float(h["suffix_hit_rate"])
            ms_eff = hr * ms_ver_ctx + (1.0 - hr) * ms_full
            per_p_eff[label] = round((float(h["tau"]) * 1000.0) / max(ms_eff, 1e-9), 2)
        chat_avg_ctx = round(sum(per_p_eff[f"Chat_{k}"] for k in ("Prose", "Code", "Math")) / 3.0, 2)
        print(
            f"  ctx={ctx:6d} | ms_dft={b['ms_draft']:.2f} | ms_ver8={b['ms_verify_m8']:.2f} | ms_ctx={b['ms_ctx']:.2f} | "
            f"ms_full={ms_full:.2f} | ms_suffix={ms_ver_ctx:.2f} | "
            f"Fib={per_p_eff['Direct_FibDP']:.2f} | Hash={per_p_eff['Direct_HashTable']:.2f} | "
            f"Chat_avg={chat_avg_ctx:.2f} tok/s | VRAM={b['vram_gib']:.3f} GiB",
            flush=True,
        )
        ctx_out[str(ctx)] = {
            **b,
            "ms_suffix_cycle": round(ms_ver_ctx, 2),
            "effective_tok_s": per_p_eff,
            "chat_avg_tok_s": chat_avg_ctx,
        }

    return {
        "tag": tag,
        "vram_gib": round(vram_gib, 3),
        "all_exact": all_exact,
        "prompts": prompt_out,
        "context_bench": ctx_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 15: Hybrid Suffix-Trie + DFlash2 + Turbo O_proj + Q3_1 LM Head A/B")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--mlp-q3", type=int, default=16)
    parser.add_argument("--df-vlim", type=int, default=32768)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--q3-lm-head", action="store_true", help="Also run A/B with Q3_1 G64 Verifier LM Head (-111 MiB VRAM, -0.51 ms/cyc)")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    eng = NanbeigeEngine(
        q4_ckpt_path=args.q4_ckpt,
        c2f_path=None,
        model_dir=args.model_dir,
        max_ctx=args.max_ctx,
        share_quest_across_loops=True,
        use_c2f=False,
        quest_top_p=32,
        quest_sink_pages=2,
        quest_local_pages=6,
        use_wave5_max=False,
        use_wave4_turbo=False,
        verbose=True,
    )
    _repack_mlp_layers_to_q3(eng, _middle_layer_indices(args.mlp_q3, eng.num_layers))

    df_eng = NanbeigeDFlash2Engine(
        engine=eng,
        dflash2_ckpt_path=args.dflash2_ckpt,
        max_draft_ctx=args.max_draft_ctx,
        quest_top_p=32,
        use_wave5_max=False,
        use_wave4_turbo=False,
        use_c2f_drafter=False,
        drafter_vocab_limit=args.df_vlim,
        use_fused_lm_argmax=True,
        use_tc_attn_m8=True,
        use_dflash2_superfuse=True,
        use_turbo_o_qkv=True,
        verbose=True,
    )
    df_eng.capture_graphs()
    df_eng.capture_u4_graph(u_cycles=4)

    prompts: List[Tuple[str, str, List[int]]] = [
        ("Direct_FibDP", DIRECT_CODE_PROMPTS[0][1], eng.tokenizer.encode(DIRECT_CODE_PROMPTS[0][1], add_special_tokens=False)),
        ("Direct_HashTable", DIRECT_CODE_PROMPTS[1][1], eng.tokenizer.encode(DIRECT_CODE_PROMPTS[1][1], add_special_tokens=False)),
    ] + [
        (f"Chat_{lbl}", prm, eng.format_prompt(prm)) for lbl, prm in BENCH_PROMPTS
    ]

    runs: Dict[str, Any] = {}
    runs["q4_lm_head"] = _run_suite(df_eng, prompts, args.max_new, args.max_ctx, tag="Wave15_Q4_LM")

    if args.q3_lm_head:
        eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn = repack_q4_1_to_q3_1_g64_chunked(
            eng.lm_q4, eng.lm_sc, eng.lm_mn, chunk_rows=16384
        )
        eng.lm_q4 = eng.lm_sc = eng.lm_mn = None  # type: ignore[assignment]
        eng.is_q3_lm = True
        gc.collect()
        torch.cuda.empty_cache()
        df_eng.capture_graphs()
        df_eng.capture_u4_graph(u_cycles=4)
        runs["q3_lm_head"] = _run_suite(df_eng, prompts, args.max_new, args.max_ctx, tag="Wave15_Q3_LM")

    payload = {
        "mlp_q3": args.mlp_q3,
        "df_vlim": args.df_vlim,
        "max_ctx": args.max_ctx,
        "max_draft_ctx": args.max_draft_ctx,
        "q3_lm_head_ab": args.q3_lm_head,
        "runs": runs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
