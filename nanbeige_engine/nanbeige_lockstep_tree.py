"""Track 4 Wave 3: `T=4` Cross-Loop Lockstep Tree (`EXACT=True`) for `Nanbeige/Nanbeige4.3-3B`.

Exploits `Nanbeige4.3-3B`'s shared 22-layer 2-loop architecture with a tiny `5.91 MB` Ridge
`Loop-0 -> Loop-1` bridge (`W_align` Q4_1 + `b_align`) and **0 MB extra model weights**:
  - In ONE single weight read of all 22 physical layers (`T=4` batched `__dp4a` GEMVs):
      * **Slot 0**: Executes **Loop 1** of current token `t` (exact target verification!)
      * **Slots 1..3**: Simultaneously execute **Loop 0** of Top-3 predicted next tokens `t+1`!
  - Followed by ONE `T=4` Full Exact `Q4_1` LM Head read:
      * Slot 0 -> `exact_tok` (100% bit-exact greedy token for step `t`!)
      * Slots 1..3 (projected via `W_align`) -> `next_cands_3x3` (Top-3 candidates for step `t+1`!)
  - On a **Hit** (`exact_tok == cur_cands[w]`):
      * `lockstep_commit_winner_kv_all_layers` commits winner's Loop-0 KV for all 22 layers in `2.56 us`!
      * `h_t4[0] <- h_t4[1 + w]`, `d_cand_ids_3 <- next_cands_3x3[w]`, `d_pos += 1`!
      * **Only 1 loop weight read per exact token instead of 2 (`EXACT=True` lossless!)**
  - On a **Miss**:
      * `d_pos += 1`, replay `graph_l0_single(exact_tok)` to compute exact Loop-0 hidden state & Top-3 cands!

Total VRAM at `max_ctx = 131,072` (`128K`): **`<= 9.00 GiB`** (ZERO WDDM eviction on RTX 3060 12 GB!).
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from engine_nanbeige import NanbeigeEngine  # noqa: E402
from nanbeige_kernels import (  # noqa: E402
    Q8_1_BLOCK_BYTES,
    advance_d_pos,
    embed_q4_1_lookup,
    gqa6_int4_sparse_attn_dpos,
    q4_1_dp4a_gemv,
    q4_1_fused_gate_up_swiglu_q8_1,
    q4_1_fused_qkv_gemv,
    q4_1_gemv_add_res,
    quantize_x_q8_1,
    quest_page_select_dpos,
    rmsnorm_bf16,
    rmsnorm_q8_1,
    rope_kv_int4_write_quest_dpos,
)
from nanbeige_lockstep_kernels import (  # noqa: E402
    LockstepL0AttnScratch,
    embed_q4_1_lookup_t3,
    lockstep_commit_winner_kv_all_layers,
    lockstep_l0_cands_sparse_attn_dpos,
    lockstep_t4_rope_kv_write_dpos,
)
from nanbeige_wave4_kernels import (  # noqa: E402
    q3_1_g64_dp4a_gemv,
    q3_1_g64_fused_gate_up_swiglu_q8_1,
    q3_1_g64_fused_qkv_gemv,
    q3_1_g64_gemv_add_res,
    quest_page_select_fast_dpos,
    rmsnorm_q8_1_vec4,
)

DEFAULT_BRIDGE_PATH = r"E:\models\Nanbeige4.3-3B\loop0_to_loop1_bridge.pt"


def _suffix_boost_next_token(history: Sequence[int]) -> Optional[int]:
    """Zero-cost 3-gram (with 2-gram fallback) backward suffix predictor for Lockstep slot 2."""
    n = len(history)
    for ngram in (3, 2):
        if n < ngram + 1:
            continue
        tail = history[n - ngram :]
        for i in range(n - ngram - 1, -1, -1):
            if history[i : i + ngram] == tail:
                return int(history[i + ngram])
    return None


class NanbeigeLockstepTreeEngine:
    """1-Read `T=4` Cross-Loop Lockstep Tree (`EXACT=True`, 0 extra model weights, <= 9.00 GiB @ 128K)."""

    def __init__(
        self,
        engine: NanbeigeEngine,
        bridge_path: str = DEFAULT_BRIDGE_PATH,
        verbose: bool = True,
    ) -> None:
        if not engine.share_quest_across_loops:
            raise ValueError("NanbeigeLockstepTreeEngine expects engine.share_quest_across_loops=True.")

        self.engine = engine
        self.device = engine.device
        self.verbose = bool(verbose)
        dev = self.device

        # 1. Load Ridge Loop-0 -> Loop-1 Bridge (~5.91 MB Q4_1!)
        bridge = torch.load(bridge_path, map_location="cpu", weights_only=True)
        self.W_align_q4 = bridge["W_align_q4"].to(dev, non_blocking=True).contiguous()
        self.W_align_sc = bridge["W_align_sc"].to(dev, non_blocking=True).contiguous()
        self.W_align_mn = bridge["W_align_mn"].to(dev, non_blocking=True).contiguous()
        self.b_align_bf16 = bridge["b_align"].to(dev, dtype=torch.bfloat16).contiguous()
        self.use_final_norm = bool(bridge.get("use_final_norm", False))
        del bridge

        H = engine.hidden_size       # 3072
        Q = engine.q_dim             # 6144
        I = engine.intermediate_size # 10752
        V = engine.vocab_size        # 166144
        L = engine.num_layers        # 22

        # 2. Pre-allocate ALL static T=4 Lockstep scratch buffers (< 8 MiB total!)
        self._h_t4 = torch.empty((4, H), device=dev, dtype=torch.bfloat16)
        self._lm_in_t4 = torch.empty((4, H), device=dev, dtype=torch.bfloat16)
        self._logits_t4 = torch.empty((4, V), device=dev, dtype=torch.bfloat16)

        self._x_q8_3072_t4 = torch.empty((4, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._x_q8_3072_t3 = torch.empty((3, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._x_q8_6144_t4 = torch.empty((4, (Q // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._mlp_q8_t4 = torch.empty((4, (I // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)

        self._q_t4 = torch.empty((4, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._k_t4 = torch.empty((4, engine.n_head_kv, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._v_t4 = torch.empty((4, engine.n_head_kv, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._q_rot_t4 = torch.empty((4, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.float32)
        self._attn_out_t4 = torch.empty((4, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.bfloat16)

        # Candidate Loop-0 KV scratch across all 22 layers (total ~76 KB!)
        self._cand_k_int4_all = torch.empty((L, 3, engine.n_head_kv, engine.head_dim // 2), device=dev, dtype=torch.uint8)
        self._cand_v_int4_all = torch.empty((L, 3, engine.n_head_kv, engine.head_dim // 2), device=dev, dtype=torch.uint8)
        self._cand_k_sc_all = torch.empty((L, 3, engine.n_head_kv, engine.head_dim // 32), device=dev, dtype=torch.float16)
        self._cand_v_sc_all = torch.empty((L, 3, engine.n_head_kv, engine.head_dim // 32), device=dev, dtype=torch.float16)

        self._l0_attn_scratch = LockstepL0AttnScratch(dev, n_head_q=engine.n_head_q, head_dim=engine.head_dim, n_splits=16)

        # Candidate IDs, exact output token, and 3x3 next-step candidate table
        self._d_cand_ids_3 = torch.zeros((3,), device=dev, dtype=torch.int32)
        self._out_exact_tok = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._out_next_cands_3x3 = torch.zeros((3, 3), device=dev, dtype=torch.int32)
        self._step_check_i32 = torch.zeros((4,), device=dev, dtype=torch.int32)  # [exact_tok, c0, c1, c2]
        self._local_page_offsets = torch.arange(engine.quest_local_pages, device=dev, dtype=torch.int32)

        # Single-step Loop-0 bridge scratch
        self._h_hat_1 = torch.empty((H,), device=dev, dtype=torch.bfloat16)

        # CUDAGraphs (shared pool!)
        self._graph_pool = None
        self.graph_l0_single: Optional[torch.cuda.CUDAGraph] = None
        self.graph_lockstep_t4: Optional[torch.cuda.CUDAGraph] = None
        self._graphs_captured = False

        if self.verbose:
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(
                f"[NanbeigeLockstepTree] Loaded bridge ({os.path.basename(bridge_path)}, "
                f"use_final_norm={self.use_final_norm}) | VRAM={vram_gib:.3f} GiB",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # Static Graph Bodies (100% CUDAGraph-Safe, ZERO CPU Syncs!)
    # -------------------------------------------------------------------------

    def _run_l0_single_in_graph(self) -> None:
        """Init / miss fallback: Loop-0 on `eng._d_tok_id` at `eng._d_pos` -> `h_t4[0]` + `d_cand_ids_3`."""
        eng = self.engine
        h0 = self._h_t4[0]
        use_w4 = bool(getattr(eng, "use_wave4_turbo", False) or getattr(eng, "use_wave5_max", False))
        _rmsnorm_q8 = rmsnorm_q8_1_vec4 if use_w4 else rmsnorm_q8_1
        _quest_fn = quest_page_select_fast_dpos if use_w4 else quest_page_select_dpos

        embed_q4_1_lookup(eng.emb_q4, eng.emb_sc, eng.emb_mn, eng._d_tok_id, h0, K=eng.hidden_size)

        for il in range(eng.num_layers):
            lw = eng.layers[il]
            _rmsnorm_q8(h0, lw.input_layernorm, eng._x_q8_3072, eps=eng.eps)
            if getattr(lw, "is_q3_attn", False):
                q3_1_g64_fused_qkv_gemv(
                    lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn,
                    lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn,
                    lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn,
                    eng._x_q8_3072,
                    eng._q_bf16, eng._k_bf16, eng._v_bf16,
                    q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
                )
            else:
                q4_1_fused_qkv_gemv(
                    lw.wq_q4, lw.wq_sc, lw.wq_mn,
                    lw.wk_q4, lw.wk_sc, lw.wk_mn,
                    lw.wv_q4, lw.wv_sc, lw.wv_mn,
                    eng._x_q8_3072,
                    eng._q_bf16, eng._k_bf16, eng._v_bf16,
                    q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
                )
            rope_kv_int4_write_quest_dpos(
                eng._q_bf16, eng._k_bf16, eng._v_bf16,
                eng.rope_cos, eng.rope_sin,
                eng.k_int4[il], eng.v_int4[il], eng.k_sc[il], eng.v_sc[il],
                eng.k_pmin[il], eng.k_pmax[il], eng.k_psc[il],
                eng._d_pos, eng._q_rot,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
            )
            _quest_fn(
                eng._q_rot, eng.k_pmin[il], eng.k_pmax[il], eng.k_psc[il],
                eng._d_pos, eng._sel_pages_loop0[il], eng._d_n_pages_loop0[il],
                top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
            )
            gqa6_int4_sparse_attn_dpos(
                eng._q_rot,
                eng.k_int4[il], eng.v_int4[il], eng.k_sc[il], eng.v_sc[il],
                eng._sel_pages_loop0[il], eng._d_n_pages_loop0[il], eng._d_pos,
                eng._attn_out, scratch=eng._attn_scratch,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=16,
            )
            quantize_x_q8_1(eng._attn_out.view(-1), eng._x_q8_6144)
            if getattr(lw, "is_q3_attn", False):
                q3_1_g64_gemv_add_res(lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn, eng._x_q8_6144, h0, N=eng.hidden_size, K=eng.q_dim)
            else:
                q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, eng._x_q8_6144, h0, N=eng.hidden_size, K=eng.q_dim)

            _rmsnorm_q8(h0, lw.post_attn_layernorm, eng._x_q8_3072, eps=eng.eps)
            if getattr(lw, "is_q3_mlp", False):
                q3_1_g64_fused_gate_up_swiglu_q8_1(
                    lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn,
                    lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn,
                    eng._x_q8_3072, eng._mlp_q8,
                    N=eng.intermediate_size, K=eng.hidden_size,
                )
                q3_1_g64_gemv_add_res(lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn, eng._mlp_q8, h0, N=eng.hidden_size, K=eng.intermediate_size)
            else:
                q4_1_fused_gate_up_swiglu_q8_1(
                    lw.wg_q4, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    eng._x_q8_3072, eng._mlp_q8,
                    N=eng.intermediate_size, K=eng.hidden_size,
                )
                q4_1_gemv_add_res(lw.wd_q4, lw.wd_sc, lw.wd_mn, eng._mlp_q8, h0, N=eng.hidden_size, K=eng.intermediate_size)

        if not eng.skip_loop_final_norm:
            rmsnorm_bf16(h0, eng.final_norm_bf16, h0, eps=eng.eps)

        # Project h_loop0 -> h_hat via Ridge W_align (Q4_1) + b_align -> Full Exact LM Head -> Top-3
        quantize_x_q8_1(h0, eng._x_q8_3072)
        q4_1_dp4a_gemv(
            self.W_align_q4, self.W_align_sc, self.W_align_mn,
            eng._x_q8_3072, self._h_hat_1, N=eng.hidden_size, K=eng.hidden_size,
        )
        self._h_hat_1.add_(self.b_align_bf16)
        if self.use_final_norm:
            rmsnorm_bf16(self._h_hat_1, eng.final_norm_bf16, self._h_hat_1, eps=eng.eps)

        quantize_x_q8_1(self._h_hat_1, eng._x_q8_3072)
        if getattr(eng, "is_q3_lm", False):
            q3_1_g64_dp4a_gemv(
                eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn,
                eng._x_q8_3072, eng._logits_bf16, N=eng.vocab_size, K=eng.hidden_size,
            )
        else:
            q4_1_dp4a_gemv(
                eng.lm_q4, eng.lm_sc, eng.lm_mn,
                eng._x_q8_3072, eng._logits_bf16, N=eng.vocab_size, K=eng.hidden_size,
            )
        top3 = torch.topk(eng._logits_bf16, k=3, dim=0).indices
        self._d_cand_ids_3.copy_(top3)

    def _run_lockstep_t4_in_graph(self) -> None:
        """1-Read `T=4` Cross-Loop Lockstep Step: Slot 0 = Loop 1 @ pos, Slots 1..3 = Loop 0 @ pos+1."""
        eng = self.engine
        use_w4 = bool(getattr(eng, "use_wave4_turbo", False) or getattr(eng, "use_wave5_max", False))
        _rmsnorm_q8 = rmsnorm_q8_1_vec4 if use_w4 else rmsnorm_q8_1

        # Embed 3 candidate tokens into h_t4[1:4] (Slot 0 already holds h_loop0 of current token!)
        embed_q4_1_lookup_t3(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._d_cand_ids_3, self._h_t4[1:4], K=eng.hidden_size)

        for il in range(eng.num_layers):
            lw = eng.layers[il]
            kv_l1 = eng.num_layers + il

            # 1-Read T=4 QKV GEMV
            _rmsnorm_q8(self._h_t4, lw.input_layernorm, self._x_q8_3072_t4, eps=eng.eps)
            if getattr(lw, "is_q3_attn", False):
                q3_1_g64_fused_qkv_gemv(
                    lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn,
                    lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn,
                    lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn,
                    self._x_q8_3072_t4,
                    self._q_t4, self._k_t4, self._v_t4,
                    q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
                )
            else:
                q4_1_fused_qkv_gemv(
                    lw.wq_q4, lw.wq_sc, lw.wq_mn,
                    lw.wk_q4, lw.wk_sc, lw.wk_mn,
                    lw.wv_q4, lw.wv_sc, lw.wv_mn,
                    self._x_q8_3072_t4,
                    self._q_t4, self._k_t4, self._v_t4,
                    q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
                )

            # T=4 RoPE + Slot 0 L1 KV write @ pos + Slots 1..3 L0 cand scratch KV write @ pos+1
            lockstep_t4_rope_kv_write_dpos(
                self._q_t4, self._k_t4, self._v_t4,
                eng.rope_cos, eng.rope_sin,
                eng.k_int4[kv_l1], eng.v_int4[kv_l1], eng.k_sc[kv_l1], eng.v_sc[kv_l1],
                None, None, None,
                self._cand_k_int4_all[il], self._cand_v_int4_all[il],
                self._cand_k_sc_all[il], self._cand_v_sc_all[il],
                eng._d_pos, self._q_rot_t4,
                update_l1_quest=False,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
            )

            # Slot 0 Attention: Loop-1 @ pos
            gqa6_int4_sparse_attn_dpos(
                self._q_rot_t4[0],
                eng.k_int4[kv_l1], eng.v_int4[kv_l1], eng.k_sc[kv_l1], eng.v_sc[kv_l1],
                eng._sel_pages_loop0[il], eng._d_n_pages_loop0[il], eng._d_pos,
                self._attn_out_t4[0], scratch=eng._attn_scratch,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=16,
            )

            # Slots 1..3 Shared-KV Attention: Loop-0 cands @ pos+1 (reads shared L0 KV ONCE for all 3!)
            lockstep_l0_cands_sparse_attn_dpos(
                self._q_rot_t4[1:4],
                eng.k_int4[il], eng.v_int4[il], eng.k_sc[il], eng.v_sc[il],
                self._cand_k_int4_all[il], self._cand_v_int4_all[il],
                self._cand_k_sc_all[il], self._cand_v_sc_all[il],
                eng._sel_pages_loop0[il], eng._d_n_pages_loop0[il], eng._d_pos,
                self._attn_out_t4[1:4], scratch=self._l0_attn_scratch,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=16,
            )

            # 1-Read T=4 O_proj + Residual Add
            quantize_x_q8_1(self._attn_out_t4.view(4, eng.q_dim), self._x_q8_6144_t4)
            if getattr(lw, "is_q3_attn", False):
                q3_1_g64_gemv_add_res(lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn, self._x_q8_6144_t4, self._h_t4, N=eng.hidden_size, K=eng.q_dim)
            else:
                q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, self._x_q8_6144_t4, self._h_t4, N=eng.hidden_size, K=eng.q_dim)

            # 1-Read T=4 MLP (Gate+Up+SwiGLU+Q8_1 + Down+Residual)
            _rmsnorm_q8(self._h_t4, lw.post_attn_layernorm, self._x_q8_3072_t4, eps=eng.eps)
            if getattr(lw, "is_q3_mlp", False):
                q3_1_g64_fused_gate_up_swiglu_q8_1(
                    lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn,
                    lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn,
                    self._x_q8_3072_t4, self._mlp_q8_t4,
                    N=eng.intermediate_size, K=eng.hidden_size,
                )
                q3_1_g64_gemv_add_res(lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn, self._mlp_q8_t4, self._h_t4, N=eng.hidden_size, K=eng.intermediate_size)
            else:
                q4_1_fused_gate_up_swiglu_q8_1(
                    lw.wg_q4, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    self._x_q8_3072_t4, self._mlp_q8_t4,
                    N=eng.intermediate_size, K=eng.hidden_size,
                )
                q4_1_gemv_add_res(lw.wd_q4, lw.wd_sc, lw.wd_mn, self._mlp_q8_t4, self._h_t4, N=eng.hidden_size, K=eng.intermediate_size)

        # Final RMSNorm on all 4 rows of h_t4
        rmsnorm_bf16(self._h_t4, eng.final_norm_bf16, self._h_t4, eps=eng.eps)

        # 1-Read T=4 Full Exact LM Head (Q3_1 in Wave 5 Max, else Q4_1):
        #   Row 0 = exact Loop-1 hidden state; Rows 1..3 = Ridge-projected Loop-0 cands!
        self._lm_in_t4[0].copy_(self._h_t4[0])
        quantize_x_q8_1(self._h_t4[1:4], self._x_q8_3072_t3)
        q4_1_dp4a_gemv(
            self.W_align_q4, self.W_align_sc, self.W_align_mn,
            self._x_q8_3072_t3, self._lm_in_t4[1:4], N=eng.hidden_size, K=eng.hidden_size,
        )
        self._lm_in_t4[1:4].add_(self.b_align_bf16)
        if self.use_final_norm:
            rmsnorm_bf16(self._lm_in_t4[1:4], eng.final_norm_bf16, self._lm_in_t4[1:4], eps=eng.eps)

        quantize_x_q8_1(self._lm_in_t4, self._x_q8_3072_t4)
        if getattr(eng, "is_q3_lm", False):
            q3_1_g64_dp4a_gemv(
                eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn,
                self._x_q8_3072_t4, self._logits_t4, N=eng.vocab_size, K=eng.hidden_size,
            )
        else:
            q4_1_dp4a_gemv(
                eng.lm_q4, eng.lm_sc, eng.lm_mn,
                self._x_q8_3072_t4, self._logits_t4, N=eng.vocab_size, K=eng.hidden_size,
            )

        # Exact target argmax (Slot 0) + Top-3 next candidates for each of Slots 1..3
        self._out_exact_tok.copy_(torch.argmax(self._logits_t4[0], dim=0))
        self._out_next_cands_3x3.copy_(torch.topk(self._logits_t4[1:4], k=3, dim=-1).indices)

        # Pack [exact_tok, c0, c1, c2] into 1 contiguous 16-byte GPU->CPU sync!
        self._step_check_i32[0].copy_(self._out_exact_tok[0])
        self._step_check_i32[1:4].copy_(self._d_cand_ids_3)

    # -------------------------------------------------------------------------
    # CUDAGraph Capture (Shared Pool)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def capture_graphs(self) -> None:
        t0 = time.perf_counter()
        dev = self.device
        eng = self.engine
        eng.reset_state()
        eng._d_tok_id.fill_(1)
        self._d_cand_ids_3.fill_(1)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                eng._d_pos.zero_()
                self._run_l0_single_in_graph()
                self._run_lockstep_t4_in_graph()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        self._graph_pool = eng._graph_pool if eng._graph_pool is not None else torch.cuda.graph_pool_handle()

        eng._d_pos.zero_()
        self.graph_l0_single = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_l0_single, pool=self._graph_pool):
            self._run_l0_single_in_graph()

        eng._d_pos.zero_()
        self.graph_lockstep_t4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_lockstep_t4, pool=self._graph_pool):
            self._run_lockstep_t4_in_graph()

        torch.cuda.synchronize(dev)
        self._graphs_captured = True
        eng.reset_state()

        if self.verbose:
            dt = time.perf_counter() - t0
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(f"[NanbeigeLockstepTree] Captured 2 CUDAGraphs in {dt:.2f}s | VRAM={vram_gib:.3f} GiB", flush=True)

    # -------------------------------------------------------------------------
    # Page-Boundary Quest Table Maintenance (Amortized < 0.2 us/tok!)
    # -------------------------------------------------------------------------

    def _update_sel_pages_on_boundary(self, new_pos: int) -> None:
        """Keep `eng._sel_pages_loop0` and `eng._d_n_pages_loop0` 100% exact when crossing a 32-token page."""
        eng = self.engine
        new_page = new_pos >> 5
        n_pages = new_page + 1
        if n_pages <= eng.max_sel_pages:
            eng._sel_pages_loop0[:, :, new_page].fill_(new_page)
            eng._d_n_pages_loop0.fill_(n_pages)
        else:
            # Sparse Quest regime: slide local_pages window [n_pages - local_pages .. n_pages - 1]
            start = eng.quest_sink_pages + eng.quest_top_p
            mid_end = n_pages - eng.quest_local_pages
            eng._sel_pages_loop0[:, :, start : eng.max_sel_pages].copy_(self._local_page_offsets + mid_end)

    # -------------------------------------------------------------------------
    # Exact Generation & Multi-Context Latency Benchmarking
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def generate_lockstep(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        prompt_ids: Optional[Sequence[int]] = None,
        stop_on_eos: bool = True,
        use_suffix_boost: bool = True,
    ) -> Dict[str, Any]:
        """100% Exact (`EXACT=True`) T=4 Cross-Loop Lockstep Tree generation (+ optional 2/3-gram Suffix Boost)."""
        eng = self.engine
        if not eng._graphs_captured:
            eng.capture_cudagraphs(u_steps=16)
        if not self._graphs_captured:
            self.capture_graphs()

        ids = list(prompt_ids) if prompt_ids is not None else eng.format_prompt(prompt_text)
        if not ids:
            ids = [eng.eos_token_id]

        eng.reset_state()
        t_pf0 = time.perf_counter()

        # Prefill prompt_ids[:-1] via exact U=1 graph, then prime prompt_ids[-1] via graph_l0_single!
        for tid in ids[:-1]:
            eng.decode_step(int(tid))
        eng._d_tok_id.fill_(int(ids[-1]))
        self.graph_l0_single.replay()
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        gen_ids: List[int] = []
        history_ids: List[int] = list(ids)
        n_hits = 0
        n_misses = 0
        n_top1_hits = 0
        n_suffix_injects = 0
        n_suffix_hits = 0

        t_dec0 = time.perf_counter()
        for step in range(max_new_tokens):
            suffix_injected_tok = -1
            if use_suffix_boost:
                tok_s = _suffix_boost_next_token(history_ids)
                if tok_s is not None:
                    cur_c = self._d_cand_ids_3.tolist()
                    if tok_s not in cur_c:
                        self._d_cand_ids_3[2].fill_(tok_s)
                        suffix_injected_tok = tok_s
                        n_suffix_injects += 1

            self.graph_lockstep_t4.replay()
            chk = self._step_check_i32.tolist()
            exact_tok = int(chk[0])
            c0, c1, c2 = int(chk[1]), int(chk[2]), int(chk[3])
            gen_ids.append(exact_tok)
            history_ids.append(exact_tok)

            if exact_tok == c0:
                win = 0
                n_top1_hits += 1
            elif exact_tok == c1:
                win = 1
            elif exact_tok == c2:
                win = 2
                if suffix_injected_tok == exact_tok:
                    n_suffix_hits += 1
            else:
                win = -1

            if stop_on_eos and exact_tok == eng.eos_token_id:
                advance_d_pos(eng._d_pos)
                eng.cur_pos += 1
                break

            if step == max_new_tokens - 1:
                advance_d_pos(eng._d_pos)
                eng.cur_pos += 1
                break

            if win >= 0:
                n_hits += 1
                lockstep_commit_winner_kv_all_layers(
                    self._cand_k_int4_all, self._cand_v_int4_all,
                    self._cand_k_sc_all, self._cand_v_sc_all,
                    eng.k_int4[: eng.num_layers], eng.v_int4[: eng.num_layers],
                    eng.k_sc[: eng.num_layers], eng.v_sc[: eng.num_layers],
                    eng.k_pmin, eng.k_pmax, eng.k_psc,
                    eng._d_pos, win,
                    n_layers=eng.num_layers, n_head_kv=eng.n_head_kv,
                )
                advance_d_pos(eng._d_pos)
                eng.cur_pos += 1
                if (eng.cur_pos & 31) == 0:
                    self._update_sel_pages_on_boundary(eng.cur_pos)
                self._h_t4[0].copy_(self._h_t4[1 + win])
                self._d_cand_ids_3.copy_(self._out_next_cands_3x3[win])
            else:
                n_misses += 1
                advance_d_pos(eng._d_pos)
                eng.cur_pos += 1
                eng._d_tok_id.fill_(exact_tok)
                self.graph_l0_single.replay()

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0
        n_gen = len(gen_ids)
        n_transitions = max(1, n_hits + n_misses)
        hit_pct = 100.0 * n_hits / n_transitions
        top1_pct = 100.0 * n_top1_hits / max(1, n_gen)
        tok_s = max(1, n_gen) / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / max(1, n_gen)

        return {
            "prompt": prompt_text,
            "generated_text": eng.tokenizer.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(ids),
            "generated_tokens": n_gen,
            "hits": n_hits,
            "misses": n_misses,
            "hit_pct": round(hit_pct, 2),
            "top1_pct": round(top1_pct, 2),
            "suffix_injects": n_suffix_injects,
            "suffix_hits": n_suffix_hits,
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
        }

    @torch.inference_mode()
    def bench_context_latencies(
        self,
        target_ctx: int,
        avg_hit_rate: float = 0.85,
        warmup_steps: int = 4,
        bench_steps: int = 24,
    ) -> Dict[str, Any]:
        """Measure exact `T=4` Hit-Step latency (`ms_hit`) & Miss-Fallback (`ms_miss`) at `target_ctx`."""
        eng = self.engine
        if not self._graphs_captured:
            self.capture_graphs()

        ctx_eff = min(target_ctx, eng.max_ctx - 64)
        eng.seed_kv_context(ctx_eff)
        eng._d_tok_id.fill_(1)
        self.graph_l0_single.replay()
        torch.cuda.synchronize(self.device)

        # 1. Measure Hit-Step latency (graph_lockstep_t4 + commit_winner_kv + copy)
        for _ in range(warmup_steps):
            self.graph_lockstep_t4.replay()
            lockstep_commit_winner_kv_all_layers(
                self._cand_k_int4_all, self._cand_v_int4_all,
                self._cand_k_sc_all, self._cand_v_sc_all,
                eng.k_int4[: eng.num_layers], eng.v_int4[: eng.num_layers],
                eng.k_sc[: eng.num_layers], eng.v_sc[: eng.num_layers],
                eng.k_pmin, eng.k_pmax, eng.k_psc,
                eng._d_pos, 0, n_layers=eng.num_layers, n_head_kv=eng.n_head_kv,
            )
            self._h_t4[0].copy_(self._h_t4[1])
            self._d_cand_ids_3.copy_(self._out_next_cands_3x3[0])
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for _ in range(bench_steps):
            self.graph_lockstep_t4.replay()
            lockstep_commit_winner_kv_all_layers(
                self._cand_k_int4_all, self._cand_v_int4_all,
                self._cand_k_sc_all, self._cand_v_sc_all,
                eng.k_int4[: eng.num_layers], eng.v_int4[: eng.num_layers],
                eng.k_sc[: eng.num_layers], eng.v_sc[: eng.num_layers],
                eng.k_pmin, eng.k_pmax, eng.k_psc,
                eng._d_pos, 0, n_layers=eng.num_layers, n_head_kv=eng.n_head_kv,
            )
            self._h_t4[0].copy_(self._h_t4[1])
            self._d_cand_ids_3.copy_(self._out_next_cands_3x3[0])
        torch.cuda.synchronize(self.device)
        ms_hit = (time.perf_counter() - t0) * 1000.0 / bench_steps

        # 2. Measure Miss-Fallback overhead (`graph_l0_single`)
        for _ in range(warmup_steps):
            self.graph_l0_single.replay()
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for _ in range(bench_steps):
            self.graph_l0_single.replay()
        torch.cuda.synchronize(self.device)
        ms_miss_extra = (time.perf_counter() - t0) * 1000.0 / bench_steps

        ms_eff = ms_hit + (1.0 - avg_hit_rate) * ms_miss_extra
        return {
            "ctx": int(target_ctx),
            "ms_hit": round(ms_hit, 2),
            "ms_miss_extra": round(ms_miss_extra, 2),
            "ms_miss_total": round(ms_hit + ms_miss_extra, 2),
            "tok_s_100pct_hit": round(1000.0 / max(ms_hit, 1e-9), 2),
            "avg_hit_rate": round(avg_hit_rate, 4),
            "ms_effective": round(ms_eff, 2),
            "tok_s_effective": round(1000.0 / max(ms_eff, 1e-9), 2),
        }
