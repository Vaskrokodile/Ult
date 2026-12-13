"""Track 4 Wave 11: Adaptive Chained 2x Block-8 DFlash2 -> Full-Occupancy 1-Read M=16 Verify
(`Nanbeige4.3-3B`, `EXACT=True`, `<= 9.45 GiB` VRAM at `128K` context!).

Subclasses `NanbeigeDFlash2Engine` (preserving all Wave 10 defaults: 16L Q3_1 middle MLPs,
2-Slice Zero-VRAM BPE Shortlist `df_vlim=32768`, DFlash2 BF16 TC Superfuse, 40pg Quest @ 128K)
and adds:
  - `graph_verify_m16`: 1-Read M=16 INT8 Tensor Core (`mma.m16n8k32`) Full 44-Layer Verifier +
    16x Shared-KV `gqa6_int4_verify_m16_tc_mma_dpos` + 2x fused `t8` exact 166,144-vocab LM argmax.
  - `graph_ctx_append_m16`: 1-Read M=16 DFlash2 context KV projection (`_df_ctx_k_5x16`, `_df_ctx_v_5x16`).
  - Adaptive Gate (`0 MB` extra weights, `100% EXACT=True`):
      * Pass 1 drafts `d_0..d_6`.
      * If `force_m16` OR Pass-1 top-1 confidence >= `conf_thresh`: chains Pass 2 seeded at `d_6`
        (`d_7..d_13`, plus slot 15) and replays `graph_verify_m16` (1 weight read for 16 tokens!).
      * Otherwise falls back to `graph_verify_m8` (zero wasted Pass-2 draft latency on low-conf Chat!).
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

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
from nanbeige_dflash2_engine import NanbeigeDFlash2Engine  # noqa: E402
from nanbeige_fused_cycle_kernel import (  # noqa: E402
    embed_q4_1_lookup_t8,
    fused_dflash2_knorm_rope_ctx_dpos_t8,
)
from nanbeige_kernels import Q8_1_BLOCK_BYTES, rmsnorm_bf16  # noqa: E402
from nanbeige_lm_argmax_t8 import (  # noqa: E402
    q3_1_g64_lm_head_argmax_t8,
    q4_1_lm_head_argmax_t8,
)
from nanbeige_m16_tc_kernels import (  # noqa: E402
    GQA6Int4VerifyM16TCScratch,
    fused_rmsnorm_q8_1_t16,
    gqa6_int4_verify_m16_tc_mma_dpos,
    q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16,
    q3_1_g64_v6_tc_t16,
    q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16,
    q4_1_v6_tc_t16,
    quant_bf16_to_q8_1_t16,
)
from nanbeige_m8_kernels import rope_kv_int4_write_t8_dpos  # noqa: E402
from nanbeige_wave4_kernels import quest_page_select_fast_dpos  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_OUT  # noqa: E402


class NanbeigeWave11M16Engine(NanbeigeDFlash2Engine):
    """Wave 11: Adaptive Chained 2x Block-8 DFlash2 -> Full-Occupancy 1-Read M=16 Verify (`EXACT=True`)."""

    def __init__(
        self,
        engine: Optional[NanbeigeEngine] = None,
        q4_ckpt_path: str = DEFAULT_Q4_CKPT_PATH,
        dflash2_ckpt_path: str = DEFAULT_DFLASH2_OUT,
        model_dir: str = DEFAULT_MODEL_DIR,
        max_ctx: int = 131072,
        max_draft_ctx: Optional[int] = None,
        quest_top_p: Optional[int] = 32,
        use_wave5_max: bool = True,
        use_wave4_turbo: bool = True,
        drafter_vocab_limit: Optional[int] = 32768,
        use_fused_lm_argmax: bool = True,
        use_tc_attn_m8: bool = True,
        use_dflash2_superfuse: bool = True,
        device: str = "cuda:0",
        verbose: bool = True,
    ) -> None:
        super().__init__(
            engine=engine,
            q4_ckpt_path=q4_ckpt_path,
            dflash2_ckpt_path=dflash2_ckpt_path,
            model_dir=model_dir,
            max_ctx=max_ctx,
            max_draft_ctx=max_draft_ctx,
            quest_top_p=quest_top_p,
            use_wave5_max=use_wave5_max,
            use_wave4_turbo=use_wave4_turbo,
            use_c2f_drafter=False,
            drafter_vocab_limit=drafter_vocab_limit,
            use_fused_lm_argmax=use_fused_lm_argmax,
            use_tc_attn_m8=use_tc_attn_m8,
            use_dflash2_superfuse=use_dflash2_superfuse,
            device=device,
            verbose=verbose,
        )

        dev = self.device
        eng = self.engine
        H = eng.hidden_size       # 3072
        Q = eng.q_dim             # 6144
        I = eng.intermediate_size # 10752
        M = 16
        self.m16_block_size: int = M

        # Pre-allocate static M=16 Verification & Context-KV scratch (~22 MiB total!)
        self._d_pos_plus8 = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._d_block_ids_16 = torch.zeros((M,), device=dev, dtype=torch.int32)
        self._h_m16 = torch.empty((M, H), device=dev, dtype=torch.bfloat16)
        self._x_q8_3072_m16 = torch.empty((M, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._x_q8_6144_m16 = torch.empty((M, (Q // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._mlp_q8_m16 = torch.empty((M, (I // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._q_m16 = torch.empty((M, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._k_m16 = torch.empty((M, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._v_m16 = torch.empty((M, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._q_rot_m16 = torch.empty((M, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.float32)
        self._verify_attn_scratch_m16 = GQA6Int4VerifyM16TCScratch(
            dev, n_head_q=eng.n_head_q, head_dim=eng.head_dim, n_splits=8
        )
        self._argmax_m16 = torch.zeros((M,), device=dev, dtype=torch.int32)
        self._cycle_out_32 = torch.zeros((2 * M,), device=dev, dtype=torch.int32)
        self._target_feat_m16 = torch.empty((M, self.n_target_feats * H), device=dev, dtype=torch.bfloat16)

        # M=16 DFlash2 Context-KV scratch
        self._df_x_q8_15360_16 = torch.empty(
            (M, ((self.n_target_feats * H) // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8
        )
        self._df_x_q8_3072_16 = torch.empty((M, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_ctx_h_16 = torch.empty((M, H), device=dev, dtype=torch.bfloat16)
        self._df_ctx_k_16 = torch.empty((M, eng.kv_dim), device=dev, dtype=torch.bfloat16)
        self._df_ctx_v_16 = torch.empty((M, eng.kv_dim), device=dev, dtype=torch.bfloat16)
        self._df_ctx_k_5x16 = torch.empty(
            (self.drafter.num_layers, M, self.drafter.n_head_kv, self.drafter.head_dim),
            device=dev,
            dtype=torch.bfloat16,
        )
        self._df_ctx_v_5x16 = torch.empty(
            (self.drafter.num_layers, M, self.drafter.n_head_kv, self.drafter.head_dim),
            device=dev,
            dtype=torch.bfloat16,
        )

        self.graph_verify_m16: Optional[torch.cuda.CUDAGraph] = None
        self.graph_ctx_append_m16: Optional[torch.cuda.CUDAGraph] = None
        self._m16_graphs_captured = False

    # -------------------------------------------------------------------------
    # 1. `graph_verify_m16`: 1-Read Full-Occupancy M=16 Exact 44L Verifier
    # -------------------------------------------------------------------------

    def _run_verify_m16_in_graph(self) -> None:
        eng = self.engine
        H = eng.hidden_size
        M = self.m16_block_size  # 16

        # 0. Compute d_pos_plus8 = d_pos + 8 on GPU (100% CUDAGraph-safe!)
        self._d_pos_plus8.copy_(eng._d_pos).add_(8)

        # 1. Embed all 16 tokens via 2x embed_q4_1_lookup_t8
        embed_q4_1_lookup_t8(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._d_block_ids_16[:8], self._h_m16[:8], K=H)
        embed_q4_1_lookup_t8(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._d_block_ids_16[8:], self._h_m16[8:], K=H)

        # 2. Loop 0 (kv_l = 0..21) and Loop 1 (kv_l = 22..43)
        for loop_idx in range(eng.num_loops):
            kv_base = loop_idx * eng.num_layers
            for il in range(eng.num_layers):
                lw = eng.layers[il]
                kv_l = kv_base + il

                # Pre-Attention RMSNorm + BlockQ8_1 [16, 3072]
                fused_rmsnorm_q8_1_t16(self._h_m16, lw.input_layernorm, self._x_q8_3072_m16, eps=eng.eps)

                # 1-Read T=16 Q, K, V projections
                q_flat = self._q_m16.view(M, eng.q_dim)
                k_flat = self._k_m16.view(M, eng.kv_dim)
                v_flat = self._v_m16.view(M, eng.kv_dim)
                if getattr(lw, "is_q3_attn", False):
                    q3_1_g64_v6_tc_t16(lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn, self._x_q8_3072_m16, q_flat, N=eng.q_dim, K=H)
                    q3_1_g64_v6_tc_t16(lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn, self._x_q8_3072_m16, k_flat, N=eng.kv_dim, K=H)
                    q3_1_g64_v6_tc_t16(lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn, self._x_q8_3072_m16, v_flat, N=eng.kv_dim, K=H)
                else:
                    q4_1_v6_tc_t16(lw.wq_q4, lw.wq_sc, lw.wq_mn, self._x_q8_3072_m16, q_flat, N=eng.q_dim, K=H)
                    q4_1_v6_tc_t16(lw.wk_q4, lw.wk_sc, lw.wk_mn, self._x_q8_3072_m16, k_flat, N=eng.kv_dim, K=H)
                    q4_1_v6_tc_t16(lw.wv_q4, lw.wv_sc, lw.wv_mn, self._x_q8_3072_m16, v_flat, N=eng.kv_dim, K=H)

                # RoPE + INT4 KV Write + Chronological Quest Update for [0:8] at pos and [8:16] at pos+8
                if eng.share_quest_across_loops and loop_idx > 0:
                    pmin, pmax, psc = eng._dummy_pmin, eng._dummy_pmax, eng._dummy_psc
                    upd_quest = False
                else:
                    q_idx = il if eng.share_quest_across_loops else kv_l
                    pmin, pmax, psc = eng.k_pmin[q_idx], eng.k_pmax[q_idx], eng.k_psc[q_idx]
                    upd_quest = True

                rope_kv_int4_write_t8_dpos(
                    self._q_m16[:8], self._k_m16[:8], self._v_m16[:8],
                    eng.rope_cos, eng.rope_sin,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    pmin, pmax, psc, eng._d_pos, self._q_rot_m16[:8],
                    update_quest=upd_quest, n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                )
                rope_kv_int4_write_t8_dpos(
                    self._q_m16[8:], self._k_m16[8:], self._v_m16[8:],
                    eng.rope_cos, eng.rope_sin,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    pmin, pmax, psc, self._d_pos_plus8, self._q_rot_m16[8:],
                    update_quest=upd_quest, n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                )

                # Quest Page Selection (Loop 0 only when share_quest_across_loops=True)
                if eng.share_quest_across_loops:
                    sel_pages = eng._sel_pages_loop0[il]
                    d_n_pages = eng._d_n_pages_loop0[il]
                    if loop_idx == 0:
                        quest_page_select_fast_dpos(
                            self._q_rot_m16[0], pmin, pmax, psc, eng._d_pos,
                            sel_pages, d_n_pages,
                            top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                            local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                        )
                else:
                    sel_pages = eng._sel_pages_tmp
                    d_n_pages = eng._d_n_pages_tmp
                    quest_page_select_fast_dpos(
                        self._q_rot_m16[0], pmin, pmax, psc, eng._d_pos,
                        sel_pages, d_n_pages,
                        top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                        local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                    )

                # 16x Shared-KV Exact Causal INT8 Tensor Core Attention -> BlockQ8_1 [16, 192*36]
                gqa6_int4_verify_m16_tc_mma_dpos(
                    self._q_rot_m16,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    sel_pages, d_n_pages, eng._d_pos,
                    self._x_q8_6144_m16, scratch_m16=self._verify_attn_scratch_m16,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=8,
                )

                # 1-Read T=16 O_proj + Residual Add
                if getattr(lw, "is_q3_attn", False):
                    q3_1_g64_v6_tc_t16(
                        lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn,
                        self._x_q8_6144_m16, self._h_m16, N=H, K=eng.q_dim, add_res=True,
                    )
                else:
                    q4_1_v6_tc_t16(
                        lw.wo_q4, lw.wo_sc, lw.wo_mn,
                        self._x_q8_6144_m16, self._h_m16, N=H, K=eng.q_dim, add_res=True,
                    )

                # Post-Attention RMSNorm + 1-Read T=16 Fused Gate+Up+SwiGLU + 1-Read T=16 Down+Res
                fused_rmsnorm_q8_1_t16(self._h_m16, lw.post_attn_layernorm, self._x_q8_3072_m16, eps=eng.eps)
                if getattr(lw, "is_q3_mlp", False):
                    q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16(
                        lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn,
                        lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn,
                        self._x_q8_3072_m16, self._mlp_q8_m16, N=eng.intermediate_size, K=H,
                    )
                    q3_1_g64_v6_tc_t16(
                        lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn,
                        self._mlp_q8_m16, self._h_m16, N=H, K=eng.intermediate_size, add_res=True,
                    )
                else:
                    q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16(
                        lw.wg_q4, lw.wg_sc, lw.wg_mn,
                        lw.wu_q4, lw.wu_sc, lw.wu_mn,
                        self._x_q8_3072_m16, self._mlp_q8_m16, N=eng.intermediate_size, K=H,
                    )
                    q4_1_v6_tc_t16(
                        lw.wd_q4, lw.wd_sc, lw.wd_mn,
                        self._mlp_q8_m16, self._h_m16, N=H, K=eng.intermediate_size, add_res=True,
                    )

                # Capture 5 target layer hidden states for DFlash2 context KV
                slot = self._target_layer_slot.get(kv_l, -1)
                if slot >= 0:
                    self._target_feat_m16[:, slot * H : (slot + 1) * H].copy_(self._h_m16)

            if (not eng.skip_loop_final_norm) or (loop_idx == eng.num_loops - 1):
                rmsnorm_bf16(self._h_m16, eng.final_norm_bf16, self._h_m16, eps=eng.eps)

        # 3. Exact 166,144-Vocab LM Head Argmax for all 16 tokens (2x fused online argmax t8 -> 0 MB logit buf!)
        quant_bf16_to_q8_1_t16(self._h_m16, self._x_q8_3072_m16)
        if getattr(eng, "is_q3_lm", False):
            q3_1_g64_lm_head_argmax_t8(
                eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn,
                self._x_q8_3072_m16[:8], self._argmax_m16[:8], N=eng.vocab_size, K=H,
            )
            q3_1_g64_lm_head_argmax_t8(
                eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn,
                self._x_q8_3072_m16[8:], self._argmax_m16[8:], N=eng.vocab_size, K=H,
            )
        else:
            q4_1_lm_head_argmax_t8(
                eng.lm_q4, eng.lm_sc, eng.lm_mn,
                self._x_q8_3072_m16[:8], self._argmax_m16[:8], N=eng.vocab_size, K=H,
            )
            q4_1_lm_head_argmax_t8(
                eng.lm_q4, eng.lm_sc, eng.lm_mn,
                self._x_q8_3072_m16[8:], self._argmax_m16[8:], N=eng.vocab_size, K=H,
            )
        self._cycle_out_32[:M].copy_(self._d_block_ids_16)
        self._cycle_out_32[M:].copy_(self._argmax_m16)

    def _run_ctx_append_m16_in_graph(self) -> None:
        eng = self.engine
        df = self.drafter
        M = self.m16_block_size
        H = df.hidden_size
        D = df.head_dim
        n_kv = df.n_head_kv
        kv_dim = n_kv * D
        feat_dim = self.n_target_feats * H

        self._d_pos_plus8.copy_(eng._d_pos).add_(8)
        quant_bf16_to_q8_1_t16(self._target_feat_m16, self._df_x_q8_15360_16)
        q4_1_v6_tc_t16(df.fc_q4, df.fc_sc, df.fc_mn, self._df_x_q8_15360_16, self._df_ctx_h_16, N=H, K=feat_dim)
        rmsnorm_bf16(self._df_ctx_h_16, df.hidden_norm, self._df_ctx_h_16, eps=df.eps)
        quant_bf16_to_q8_1_t16(self._df_ctx_h_16, self._df_x_q8_3072_16)

        for l, lw in enumerate(df.layers):
            if df.is_q3_layers:
                q3_1_g64_v6_tc_t16(lw.wk_lo2, lw.wk_hi1, lw.wk_sc, lw.wk_mn, self._df_x_q8_3072_16, self._df_ctx_k_16, N=kv_dim, K=H)
            else:
                q4_1_v6_tc_t16(lw.wk_q4, lw.wk_sc, lw.wk_mn, self._df_x_q8_3072_16, self._df_ctx_k_16, N=kv_dim, K=H)
            k_view = self._df_ctx_k_16.view(M, n_kv, D)
            fused_dflash2_knorm_rope_ctx_dpos_t8(
                k_view[:8], lw.k_norm, eng.rope_cos, eng.rope_sin, eng._d_pos, self._df_ctx_k_5x16[l, :8], eps=df.eps
            )
            fused_dflash2_knorm_rope_ctx_dpos_t8(
                k_view[8:], lw.k_norm, eng.rope_cos, eng.rope_sin, self._d_pos_plus8, self._df_ctx_k_5x16[l, 8:], eps=df.eps
            )

            if df.is_q3_layers:
                q3_1_g64_v6_tc_t16(lw.wv_lo2, lw.wv_hi1, lw.wv_sc, lw.wv_mn, self._df_x_q8_3072_16, self._df_ctx_v_16, N=kv_dim, K=H)
            else:
                q4_1_v6_tc_t16(lw.wv_q4, lw.wv_sc, lw.wv_mn, self._df_x_q8_3072_16, self._df_ctx_v_16, N=kv_dim, K=H)
            self._df_ctx_v_5x16[l].copy_(self._df_ctx_v_16.view(M, n_kv, D))

    @torch.inference_mode()
    def capture_m16_graphs(self) -> None:
        if not self._graphs_captured:
            self.capture_graphs()
        if self._m16_graphs_captured:
            return
        t0 = time.perf_counter()
        dev = self.device
        eng = self.engine
        self.reset_state()
        self._d_block_ids_16.fill_(1)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                eng._d_pos.zero_()
                self._run_verify_m16_in_graph()
                self._run_ctx_append_m16_in_graph()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        eng._d_pos.zero_()
        self.graph_verify_m16 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_verify_m16, pool=self._graph_pool):
            self._run_verify_m16_in_graph()

        self.graph_ctx_append_m16 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_ctx_append_m16, pool=self._graph_pool):
            self._run_ctx_append_m16_in_graph()

        torch.cuda.synchronize(dev)
        self._m16_graphs_captured = True
        if self.verbose:
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(
                f"[NanbeigeWave11M16Engine] Captured M=16 graphs in {time.perf_counter() - t0:.2f}s | VRAM={vram_gib:.3f} GiB",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # 2. Lossless Adaptive M=8 / M=16 Generation (`generate_wave11_m16`)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def generate_wave11_m16(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        prompt_ids: Optional[Sequence[int]] = None,
        stop_on_eos: bool = True,
        force_m16: bool = False,
        conf_thresh: float = 0.65,
    ) -> Dict[str, Any]:
        """100% Exact (`EXACT=True`) Adaptive Chained 2x Block-8 DFlash2 -> 1-Read M=16/M=8 Verify."""
        eng = self.engine
        df = self.drafter
        if not self._m16_graphs_captured:
            self.capture_m16_graphs()

        ids = list(prompt_ids) if prompt_ids is not None else eng.format_prompt(prompt_text)
        if not ids:
            ids = [eng.eos_token_id]

        self.reset_state()
        t_pf0 = time.perf_counter()

        feats_list: List[torch.Tensor] = []
        anchor_tok = int(ids[-1])
        for tid in ids:
            anchor_tok, feat1 = self._prefill_step_capture_5layers(int(tid))
            feats_list.append(feat1)
        prompt_feats = torch.cat(feats_list, dim=0)
        self.append_context_kv_fast(prompt_feats, start_pos=0)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        gen_ids: List[int] = [anchor_tok]
        cycles = 0
        m16_cycles = 0
        m8_cycles = 0
        total_emitted_spec = 0

        t_dec0 = time.perf_counter()
        while len(gen_ids) < max_new_tokens:
            if stop_on_eos and gen_ids[-1] == eng.eos_token_id:
                break
            if eng.cur_pos + self.block_size >= eng.max_ctx:
                break

            pos_start = eng.cur_pos
            remaining = max_new_tokens - len(gen_ids)

            # Pass 1: Block-8 DFlash2 Draft -> writes [anchor, d0..d6] into _d_block_ids_8
            self.draft_block8_gpu(anchor_tok, pos_start)

            use_m16 = False
            if (remaining >= 8) and (pos_start + 16 < eng.max_ctx):
                if force_m16:
                    use_m16 = True
                else:
                    # Adaptive confidence gate on Pass-1 top-16 candidate logits (0 MB extra weights!)
                    conf = float(F.softmax(self._df_cand_vals_7, dim=-1)[:, 0].mean().item())
                    use_m16 = conf >= conf_thresh

            if use_m16:
                # Copy Pass 1 [anchor, d0..d6] -> _d_block_ids_16[0:8]
                self._d_block_ids_16[:8].copy_(self._d_block_ids_8)
                d6_tok = int(self._d_block_ids_8[7].item())

                # Pass 2: Chain Block-8 DFlash2 seeded at d6 (pos_start + 7) -> [d6, d7..d13]
                self.draft_block8_gpu(d6_tok, pos_start + 7)
                # Populate slots 8..14 with d7..d13, slot 15 with d13 (14 chained drafts + 1 extra)
                self._d_block_ids_16[8:15].copy_(self._d_block_ids_8[1:8])
                self._d_block_ids_16[15].copy_(self._d_block_ids_8[7])

                # Restore d_pos to pos_start before M=16 verify + ctx append!
                eng._d_pos.fill_(pos_start)
                self.graph_verify_m16.replay()
                self.graph_ctx_append_m16.replay()

                out_32 = self._cycle_out_32.tolist()
                draft_15 = out_32[1:16]
                argmax_16 = out_32[16:32]

                emitted: List[int] = []
                for m in range(15):
                    t_m = int(argmax_16[m])
                    emitted.append(t_m)
                    if t_m != int(draft_15[m]):
                        break
                else:
                    emitted.append(int(argmax_16[15]))

                n_acc = len(emitted)  # 1..16
                m16_cycles += 1
                ctx_k_src = self._df_ctx_k_5x16[:, :n_acc]
                ctx_v_src = self._df_ctx_v_5x16[:, :n_acc]
            else:
                self.graph_verify_m8.replay()
                self.graph_ctx_append_m8.replay()

                out_16 = self._cycle_out_16.tolist()
                draft_7 = out_16[1 : self.block_size]
                argmax_8 = out_16[self.block_size :]

                emitted = []
                for m in range(self.block_size - 1):
                    t_m = int(argmax_8[m])
                    emitted.append(t_m)
                    if t_m != int(draft_7[m]):
                        break
                else:
                    emitted.append(int(argmax_8[self.block_size - 1]))

                n_acc = len(emitted)  # 1..8
                m8_cycles += 1
                ctx_k_src = self._df_ctx_k_5x8[:, :n_acc]
                ctx_v_src = self._df_ctx_v_5x8[:, :n_acc]

            cycles += 1
            total_emitted_spec += n_acc

            eng.cur_pos = pos_start + n_acc
            eng._d_pos.fill_(eng.cur_pos)

            if df.ctx_len + n_acc > df.max_draft_ctx:
                keep = df.max_draft_ctx - n_acc
                df.draft_k[:, :keep].copy_(df.draft_k[:, df.ctx_len - keep : df.ctx_len].clone())
                df.draft_v[:, :keep].copy_(df.draft_v[:, df.ctx_len - keep : df.ctx_len].clone())
                df.ctx_len = keep
            w0 = df.ctx_len
            w1 = w0 + n_acc
            df.draft_k[:, w0:w1].copy_(ctx_k_src)
            df.draft_v[:, w0:w1].copy_(ctx_v_src)
            df.ctx_len = w1

            stopped = False
            for tok in emitted:
                gen_ids.append(tok)
                if len(gen_ids) >= max_new_tokens or (stop_on_eos and tok == eng.eos_token_id):
                    stopped = True
                    break
            anchor_tok = emitted[-1]
            if stopped:
                break

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0

        gen_ids = gen_ids[:max_new_tokens]
        spec_tokens = max(1, len(gen_ids) - 1)
        tau = total_emitted_spec / max(1, cycles)
        tok_s = spec_tokens / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / spec_tokens
        ms_cyc = (decode_s * 1000.0) / max(1, cycles)

        return {
            "prompt": prompt_text,
            "generated_text": eng.tokenizer.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(ids),
            "generated_tokens": len(gen_ids),
            "cycles": cycles,
            "m16_cycles": m16_cycles,
            "m8_cycles": m8_cycles,
            "tau": round(tau, 3),
            "ms_cycle": round(ms_cyc, 2),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "vram_gib": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
        }

    @torch.inference_mode()
    def bench_context_latencies_m16(
        self,
        target_ctx: int,
        tau_avg: float = 9.0,
        warmup_iters: int = 3,
        bench_iters: int = 12,
    ) -> Dict[str, Any]:
        """Measure exact `2x ms_draft + ms_verify_m16 + ms_ctx_m16` at `target_ctx` (up to `128K`!)."""
        eng = self.engine
        df = self.drafter
        if not self._m16_graphs_captured:
            self.capture_m16_graphs()

        ctx_eff = min(target_ctx, eng.max_ctx - 64)
        eng.seed_kv_context(ctx_eff)
        df.ctx_len = min(ctx_eff, df.max_draft_ctx - 24)
        df.draft_k[:, : df.ctx_len].normal_(0.0, 0.05)
        df.draft_v[:, : df.ctx_len].normal_(0.0, 0.05)
        self._d_block_ids_16.fill_(1)
        self._target_feat_m16.normal_(0.0, 0.05)
        torch.cuda.synchronize(self.device)

        # 1. 2x Block-8 Draft latency
        for _ in range(warmup_iters):
            self.draft_block8_gpu(1, ctx_eff)
            self.draft_block8_gpu(1, ctx_eff + 7)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            self.draft_block8_gpu(1, ctx_eff)
            self.draft_block8_gpu(1, ctx_eff + 7)
        torch.cuda.synchronize(self.device)
        ms_draft_2x = (time.perf_counter() - t0) * 1000.0 / bench_iters

        # 2. 1-Read M=16 Verify latency
        eng._d_pos.fill_(ctx_eff)
        for _ in range(warmup_iters):
            self.graph_verify_m16.replay()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            self.graph_verify_m16.replay()
        torch.cuda.synchronize(self.device)
        ms_verify_m16 = (time.perf_counter() - t0) * 1000.0 / bench_iters

        # 3. M=16 Context KV append latency
        n_acc_bench = max(1, min(16, int(round(tau_avg))))
        w0 = min(ctx_eff, df.max_draft_ctx - 20)
        w1 = w0 + n_acc_bench
        for _ in range(warmup_iters):
            self.graph_ctx_append_m16.replay()
            df.draft_k[:, w0:w1].copy_(self._df_ctx_k_5x16[:, :n_acc_bench])
            df.draft_v[:, w0:w1].copy_(self._df_ctx_v_5x16[:, :n_acc_bench])
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            self.graph_ctx_append_m16.replay()
            df.draft_k[:, w0:w1].copy_(self._df_ctx_k_5x16[:, :n_acc_bench])
            df.draft_v[:, w0:w1].copy_(self._df_ctx_v_5x16[:, :n_acc_bench])
        torch.cuda.synchronize(self.device)
        ms_ctx_m16 = (time.perf_counter() - t0) * 1000.0 / bench_iters

        ms_cycle = ms_draft_2x + ms_verify_m16 + ms_ctx_m16
        tok_s_eff = (tau_avg * 1000.0) / max(ms_cycle, 1e-9)
        vram_gib = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        return {
            "ctx": int(target_ctx),
            "ms_draft_2x": round(ms_draft_2x, 2),
            "ms_verify_m16": round(ms_verify_m16, 2),
            "ms_ctx_m16": round(ms_ctx_m16, 2),
            "ms_cycle": round(ms_cycle, 2),
            "tau_avg": round(tau_avg, 3),
            "tok_s_effective": round(tok_s_eff, 2),
            "vram_gib": round(vram_gib, 3),
        }
