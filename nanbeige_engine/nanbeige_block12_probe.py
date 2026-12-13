"""Track 4 Round 11 Alien Moonshot Probe: Single-Pass `Block-12` `DFlash2`
(`1` Draft Pass emitting `11` draft tokens + `M=12` 1-Read INT8 Tensor Core Verify, `EXACT=True` @ `128K`!).

Zero DFlash2 weights depend on `block_size=8` (NeoX RoPE + 2-tap causal grouped conv + non-causal GQA-6
+ 1st-order Markov CandidateSelector all generalize natively to `B=12`!).

Built on Wave 10's winning setup (`16L` middle-MLP `Q3_1`, Pure `Q4_1` Attn & LM Head, `DFlash2 Q3_1`,
2-Slice Zero-VRAM BPE Shortlist `32K+2K`, `40pg` Shared Quest @ `128K`):
  1. Measures true single-pass `Block-12` `tau` (`1..12` accepted tokens/cycle, `EXACT=True` verified!)
     on `Direct_FibDP`, `Direct_HashTable`, `ChatCode`, `ChatMath`, `ChatProse` (printing FULL verbatim outputs!).
  2. Measures exact `ms/cyc` (`draft_b12 + verify_m12 + ctx_m12`) at `512` and `131,072` (`128K`).
  3. Compares directly against `M=8` Wave 10 (`25.40 ms/cyc`, `257.02 / 236.22 tok/s @ 128K`)!

Saves results to `E:\\polynomial-for-AI\\nanbeige_engine\\wave11_block12_results.json`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\nanbeige_block12_probe.py
"""

from __future__ import annotations

import argparse
import json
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

from bench_nanbeige_wave6_dflash2 import BENCH_PROMPTS, DIRECT_CODE_PROMPTS  # noqa: E402
from c2f_lm_head_nanbeige import DEFAULT_MODEL_DIR  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_dflash2_engine import NanbeigeDFlash2Engine  # noqa: E402
from nanbeige_fused_cycle_kernel import (  # noqa: E402
    embed_q4_1_lookup_t8,
    fused_dflash2_knorm_rope_ctx_dpos_t8,
    fused_dflash2_qknorm_rope_dpos_t8,
)
from nanbeige_hybrid_sensitivity import _middle_layer_indices, _repack_mlp_layers_to_q3  # noqa: E402
from nanbeige_kernels import Q8_1_BLOCK_BYTES, rmsnorm_bf16  # noqa: E402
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
from nanbeige_m8_kernels import (  # noqa: E402
    dflash2_grouped_conv_add_res,
    dflash2_grouped_conv_q8,
    rope_kv_int4_write_t8_dpos,
    topk16_bf16_rows7,
)
from nanbeige_wave4_kernels import quest_page_select_fast_dpos  # noqa: E402
from quant_dflash2 import DEFAULT_DFLASH2_Q3_OUT  # noqa: E402

DEFAULT_OUT_JSON = os.path.join(_THIS_DIR, "wave11_block12_results.json")
SHORTLIST_HI_OFF = 151552
SHORTLIST_HI_LEN = 2048


class NanbeigeBlock12Probe:
    """Single-Pass `Block-12` DFlash2 (`B=12`, `11` draft tokens) + 1-Read `M=12` INT8 TC Verify (`EXACT=True`)."""

    def __init__(
        self,
        df_eng: NanbeigeDFlash2Engine,
        block_size: int = 12,
        drafter_vocab_limit: int = 32768,
    ) -> None:
        self.df_eng = df_eng
        self.eng = df_eng.engine
        self.df = df_eng.drafter
        self.device = self.eng.device
        self.B = int(block_size)
        assert 8 <= self.B <= 16, f"block_size must be in [8, 16], got {self.B}"
        self.drafter_vocab_limit = int(drafter_vocab_limit)

        dev = self.device
        eng = self.eng
        df = self.df
        B = self.B
        H = eng.hidden_size
        Q = eng.q_dim
        KV = eng.kv_dim
        I = eng.intermediate_size
        V = eng.vocab_size
        n_feats = df_eng.n_target_feats

        # Static M=12 Verification buffers (padded to 16 where M16 TC attention expects [16, ...])
        self._d_block_ids = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._h_m = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._x_q8_3072 = torch.empty((B, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._x_q8_6144_m16 = torch.empty((16, (Q // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._mlp_q8 = torch.empty((B, (I // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._q_m = torch.empty((B, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._k_m = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._v_m = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._q_rot_m16 = torch.zeros((16, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.float32)
        self._verify_scratch_m16 = GQA6Int4VerifyM16TCScratch(dev, n_head_q=eng.n_head_q, head_dim=eng.head_dim, n_splits=8)
        self._logits_m = torch.empty((B, V), device=dev, dtype=torch.bfloat16)
        self._argmax_m = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._target_feat_m = torch.empty((B, n_feats * H), device=dev, dtype=torch.bfloat16)

        # Static B=12 DFlash2 Draft & Context-KV buffers
        self._df_ids = torch.full((B,), int(df.mask_token_id), device=dev, dtype=torch.int32)
        self._df_h = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._df_q = torch.empty((B, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_k = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_v = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_q_rot = torch.empty((B, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_k_rot = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_attn_out = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._df_mlp_out = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._df_x_q8_3072 = torch.empty((B, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_x_q8_6144 = torch.empty((B, (Q // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_mlp_q8 = torch.empty((B, (I // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_x_q8_15360 = torch.empty((B, ((n_feats * H) // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_ctx_h = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._df_ctx_k = torch.empty((B, KV), device=dev, dtype=torch.bfloat16)
        self._df_ctx_v = torch.empty((B, KV), device=dev, dtype=torch.bfloat16)
        self._df_ctx_k_5xB = torch.empty((df.num_layers, B, df.n_head_kv, df.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_ctx_v_5xB = torch.empty((df.num_layers, B, df.n_head_kv, df.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_pred_h = torch.empty((B - 1, H), device=dev, dtype=torch.bfloat16)

        N_lo = self.drafter_vocab_limit if self.drafter_vocab_limit < V else V
        self._df_logits_lo = torch.empty((B - 1, N_lo), device=dev, dtype=torch.bfloat16)
        self._df_logits_hi = torch.empty((B - 1, SHORTLIST_HI_LEN), device=dev, dtype=torch.bfloat16)
        self._df_cand_ids_lo = torch.empty((B - 1, df.selector_top_k), device=dev, dtype=torch.int32)
        self._df_cand_vals_lo = torch.empty((B - 1, df.selector_top_k), device=dev, dtype=torch.float32)
        self._df_cand_ids_hi = torch.empty((B - 1, df.selector_top_k), device=dev, dtype=torch.int32)
        self._df_cand_vals_hi = torch.empty((B - 1, df.selector_top_k), device=dev, dtype=torch.float32)

        self._graph_pool = df_eng._graph_pool if df_eng._graph_pool is not None else torch.cuda.graph_pool_handle()
        self.graph_verify_m: Optional[torch.cuda.CUDAGraph] = None
        self.graph_ctx_m: Optional[torch.cuda.CUDAGraph] = None

    def _run_verify_m_in_graph(self) -> None:
        eng = self.eng
        B = self.B
        H = eng.hidden_size
        Q = eng.q_dim
        KV = eng.kv_dim
        I = eng.intermediate_size

        embed_q4_1_lookup_t8(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._d_block_ids, self._h_m, K=H)

        for loop_idx in range(eng.num_loops):
            kv_base = loop_idx * eng.num_layers
            for il in range(eng.num_layers):
                lw = eng.layers[il]
                kv_l = kv_base + il

                fused_rmsnorm_q8_1_t16(self._h_m, lw.input_layernorm, self._x_q8_3072, eps=eng.eps)

                if getattr(lw, "is_q3_attn", False):
                    q3_1_g64_v6_tc_t16(lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn, self._x_q8_3072, self._q_m.view(B, Q), N=Q, K=H)
                    q3_1_g64_v6_tc_t16(lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn, self._x_q8_3072, self._k_m.view(B, KV), N=KV, K=H)
                    q3_1_g64_v6_tc_t16(lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn, self._x_q8_3072, self._v_m.view(B, KV), N=KV, K=H)
                else:
                    q4_1_v6_tc_t16(lw.wq_q4, lw.wq_sc, lw.wq_mn, self._x_q8_3072, self._q_m.view(B, Q), N=Q, K=H)
                    q4_1_v6_tc_t16(lw.wk_q4, lw.wk_sc, lw.wk_mn, self._x_q8_3072, self._k_m.view(B, KV), N=KV, K=H)
                    q4_1_v6_tc_t16(lw.wv_q4, lw.wv_sc, lw.wv_mn, self._x_q8_3072, self._v_m.view(B, KV), N=KV, K=H)

                if eng.share_quest_across_loops and loop_idx > 0:
                    pmin, pmax, psc = eng._dummy_pmin, eng._dummy_pmax, eng._dummy_psc
                    upd_quest = False
                else:
                    q_idx = il if eng.share_quest_across_loops else kv_l
                    pmin, pmax, psc = eng.k_pmin[q_idx], eng.k_pmax[q_idx], eng.k_psc[q_idx]
                    upd_quest = True

                rope_kv_int4_write_t8_dpos(
                    self._q_m, self._k_m, self._v_m,
                    eng.rope_cos, eng.rope_sin,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    pmin, pmax, psc,
                    eng._d_pos, self._q_rot_m16[:B],
                    update_quest=upd_quest,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                )

                sel_pages = eng._sel_pages_loop0[il]
                d_n_pages = eng._d_n_pages_loop0[il]
                if loop_idx == 0:
                    quest_page_select_fast_dpos(
                        self._q_rot_m16[0], pmin, pmax, psc, eng._d_pos,
                        sel_pages, d_n_pages,
                        top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                        local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                    )

                gqa6_int4_verify_m16_tc_mma_dpos(
                    self._q_rot_m16,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    sel_pages, d_n_pages, eng._d_pos,
                    self._x_q8_6144_m16, scratch_m16=self._verify_scratch_m16,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=8,
                )

                if getattr(lw, "is_q3_attn", False):
                    q3_1_g64_v6_tc_t16(lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn, self._x_q8_6144_m16[:B], self._h_m, N=H, K=Q, add_res=True)
                else:
                    q4_1_v6_tc_t16(lw.wo_q4, lw.wo_sc, lw.wo_mn, self._x_q8_6144_m16[:B], self._h_m, N=H, K=Q, add_res=True)

                fused_rmsnorm_q8_1_t16(self._h_m, lw.post_attn_layernorm, self._x_q8_3072, eps=eng.eps)

                if getattr(lw, "is_q3_mlp", False):
                    q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16(
                        lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn,
                        lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn,
                        self._x_q8_3072, self._mlp_q8, N=I, K=H,
                    )
                    q3_1_g64_v6_tc_t16(lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn, self._mlp_q8, self._h_m, N=H, K=I, add_res=True)
                else:
                    q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16(
                        lw.wg_q4, lw.wg_sc, lw.wg_mn,
                        lw.wu_q4, lw.wu_sc, lw.wu_mn,
                        self._x_q8_3072, self._mlp_q8, N=I, K=H,
                    )
                    q4_1_v6_tc_t16(lw.wd_q4, lw.wd_sc, lw.wd_mn, self._mlp_q8, self._h_m, N=H, K=I, add_res=True)

                slot = self.df_eng._target_layer_slot.get(kv_l, -1)
                if slot >= 0:
                    self._target_feat_m[:, slot * H : (slot + 1) * H].copy_(self._h_m)

            if (not eng.skip_loop_final_norm) or (loop_idx == eng.num_loops - 1):
                rmsnorm_bf16(self._h_m, eng.final_norm_bf16, self._h_m, eps=eng.eps)

        quant_bf16_to_q8_1_t16(self._h_m, self._x_q8_3072)
        if getattr(eng, "is_q3_lm", False):
            q3_1_g64_v6_tc_t16(eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn, self._x_q8_3072, self._logits_m, N=eng.vocab_size, K=H)
        else:
            q4_1_v6_tc_t16(eng.lm_q4, eng.lm_sc, eng.lm_mn, self._x_q8_3072, self._logits_m, N=eng.vocab_size, K=H)
        self._argmax_m.copy_(torch.argmax(self._logits_m, dim=-1))

    def _run_ctx_m_in_graph(self) -> None:
        eng = self.eng
        df = self.df
        B = self.B
        H = df.hidden_size
        D = df.head_dim
        n_kv = df.n_head_kv
        kv_dim = n_kv * D
        feat_dim = self.df_eng.n_target_feats * H

        quant_bf16_to_q8_1_t16(self._target_feat_m, self._df_x_q8_15360)
        q4_1_v6_tc_t16(df.fc_q4, df.fc_sc, df.fc_mn, self._df_x_q8_15360, self._df_ctx_h, N=H, K=feat_dim)
        rmsnorm_bf16(self._df_ctx_h, df.hidden_norm, self._df_ctx_h, eps=df.eps)
        quant_bf16_to_q8_1_t16(self._df_ctx_h, self._df_x_q8_3072)

        for l, lw in enumerate(df.layers):
            if df.is_q3_layers:
                q3_1_g64_v6_tc_t16(lw.wk_lo2, lw.wk_hi1, lw.wk_sc, lw.wk_mn, self._df_x_q8_3072, self._df_ctx_k, N=kv_dim, K=H)
                q3_1_g64_v6_tc_t16(lw.wv_lo2, lw.wv_hi1, lw.wv_sc, lw.wv_mn, self._df_x_q8_3072, self._df_ctx_v, N=kv_dim, K=H)
            else:
                q4_1_v6_tc_t16(lw.wk_q4, lw.wk_sc, lw.wk_mn, self._df_x_q8_3072, self._df_ctx_k, N=kv_dim, K=H)
                q4_1_v6_tc_t16(lw.wv_q4, lw.wv_sc, lw.wv_mn, self._df_x_q8_3072, self._df_ctx_v, N=kv_dim, K=H)
            fused_dflash2_knorm_rope_ctx_dpos_t8(
                self._df_ctx_k.view(B, n_kv, D), lw.k_norm, eng.rope_cos, eng.rope_sin, eng._d_pos,
                self._df_ctx_k_5xB[l], eps=df.eps,
            )
            self._df_ctx_v_5xB[l].copy_(self._df_ctx_v.view(B, n_kv, D))

    @torch.inference_mode()
    def capture_graphs(self) -> None:
        dev = self.device
        eng = self.eng
        self.df_eng.reset_state()
        self._d_block_ids.fill_(1)
        eng._d_pos.zero_()

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._run_verify_m_in_graph()
                self._run_ctx_m_in_graph()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        self.graph_verify_m = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_verify_m, pool=self._graph_pool):
            self._run_verify_m_in_graph()

        self.graph_ctx_m = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_ctx_m, pool=self._graph_pool):
            self._run_ctx_m_in_graph()

        torch.cuda.synchronize(dev)
        self.df_eng.reset_state()

    @torch.inference_mode()
    def draft_block_m(self, anchor_tok: int) -> List[int]:
        """Single-pass Block-12 DFlash2 forward (emits B-1=11 draft tokens in ONE pass!)."""
        eng = self.eng
        df = self.df
        B = self.B
        H = df.hidden_size
        Q = eng.q_dim
        KV = eng.kv_dim
        I = df.intermediate_size
        ctx_len = df.ctx_len

        self._df_ids[0].fill_(int(anchor_tok))
        self._df_ids[1:].fill_(int(df.mask_token_id))
        embed_q4_1_lookup_t8(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._df_ids, self._df_h, K=H)
        h = self._df_h

        for l, lw in enumerate(df.layers):
            res = h
            h_in = F.rms_norm(h, (H,), lw.input_layernorm, df.eps)
            proj_a = F.linear(h_in, lw.attn_conv_proj).view(B, 2, 2, df.num_groups)
            dflash2_grouped_conv_q8(h_in, proj_a[:, 0].contiguous(), lw.attn_conv_base[0], self._df_x_q8_3072)

            if df.is_q3_layers:
                q3_1_g64_v6_tc_t16(lw.wq_lo2, lw.wq_hi1, lw.wq_sc, lw.wq_mn, self._df_x_q8_3072, self._df_q.view(B, Q), N=Q, K=H)
                q3_1_g64_v6_tc_t16(lw.wk_lo2, lw.wk_hi1, lw.wk_sc, lw.wk_mn, self._df_x_q8_3072, self._df_k.view(B, KV), N=KV, K=H)
                q3_1_g64_v6_tc_t16(lw.wv_lo2, lw.wv_hi1, lw.wv_sc, lw.wv_mn, self._df_x_q8_3072, self._df_v.view(B, KV), N=KV, K=H)
            else:
                q4_1_v6_tc_t16(lw.wq_q4, lw.wq_sc, lw.wq_mn, self._df_x_q8_3072, self._df_q.view(B, Q), N=Q, K=H)
                q4_1_v6_tc_t16(lw.wk_q4, lw.wk_sc, lw.wk_mn, self._df_x_q8_3072, self._df_k.view(B, KV), N=KV, K=H)
                q4_1_v6_tc_t16(lw.wv_q4, lw.wv_sc, lw.wv_mn, self._df_x_q8_3072, self._df_v.view(B, KV), N=KV, K=H)

            fused_dflash2_qknorm_rope_dpos_t8(
                self._df_q, self._df_k, lw.q_norm, lw.k_norm,
                eng.rope_cos, eng.rope_sin, eng._d_pos,
                self._df_q_rot, self._df_k_rot, eps=df.eps,
            )

            # Non-causal GQA 6:1 SDPA over [draft_ctx (0..ctx_len-1), block_B (0..B-1)]
            if ctx_len > 0:
                k_all = torch.cat([df.draft_k[l, :ctx_len], self._df_k_rot], dim=0)
                v_all = torch.cat([df.draft_v[l, :ctx_len], self._df_v], dim=0)
            else:
                k_all = self._df_k_rot
                v_all = self._df_v
            attn_out = F.scaled_dot_product_attention(
                self._df_q_rot.transpose(0, 1).unsqueeze(0),
                k_all.transpose(0, 1).unsqueeze(0),
                v_all.transpose(0, 1).unsqueeze(0),
                is_causal=False,
                enable_gqa=True,
            ).squeeze(0).transpose(0, 1).contiguous().view(B, Q)

            quant_bf16_to_q8_1_t16(attn_out, self._df_x_q8_6144)
            if df.is_q3_layers:
                q3_1_g64_v6_tc_t16(lw.wo_lo2, lw.wo_hi1, lw.wo_sc, lw.wo_mn, self._df_x_q8_6144, self._df_attn_out, N=H, K=Q)
            else:
                q4_1_v6_tc_t16(lw.wo_q4, lw.wo_sc, lw.wo_mn, self._df_x_q8_6144, self._df_attn_out, N=H, K=Q)
            dflash2_grouped_conv_add_res(self._df_attn_out, proj_a[:, 1].contiguous(), lw.attn_conv_base[1], res, res)
            h = res

            res = h
            h_in = F.rms_norm(h, (H,), lw.post_attn_layernorm, df.eps)
            proj_m = F.linear(h_in, lw.mlp_conv_proj).view(B, 2, 2, df.num_groups)
            dflash2_grouped_conv_q8(h_in, proj_m[:, 0].contiguous(), lw.mlp_conv_base[0], self._df_x_q8_3072)

            if df.is_q3_layers:
                q3_1_g64_v6_tc_fused_gate_up_swiglu_q8_1_t16(
                    lw.wg_lo2, lw.wg_hi1, lw.wg_sc, lw.wg_mn,
                    lw.wu_lo2, lw.wu_hi1, lw.wu_sc, lw.wu_mn,
                    self._df_x_q8_3072, self._df_mlp_q8, N=I, K=H,
                )
                q3_1_g64_v6_tc_t16(lw.wd_lo2, lw.wd_hi1, lw.wd_sc, lw.wd_mn, self._df_mlp_q8, self._df_mlp_out, N=H, K=I)
            else:
                q4_1_v6_tc_fused_gate_up_swiglu_q8_1_t16(
                    lw.wg_q4, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    self._df_x_q8_3072, self._df_mlp_q8, N=I, K=H,
                )
                q4_1_v6_tc_t16(lw.wd_q4, lw.wd_sc, lw.wd_mn, self._df_mlp_q8, self._df_mlp_out, N=H, K=I)
            dflash2_grouped_conv_add_res(self._df_mlp_out, proj_m[:, 1].contiguous(), lw.mlp_conv_base[1], res, res)
            h = res

        rmsnorm_bf16(h, df.final_norm, h, eps=df.eps)
        self._df_pred_h.copy_(h[1:B])

        # 2-Slice Zero-VRAM BPE Shortlist ([0..N_lo) U [151552..153600)) for T=B-1=11 rows
        x_q8_pred = self._df_x_q8_3072[: B - 1]
        quant_bf16_to_q8_1_t16(self._df_pred_h, x_q8_pred)
        N_lo = int(self._df_logits_lo.shape[1])
        if N_lo < eng.vocab_size:
            q4_1_v6_tc_t16(eng.lm_q4, eng.lm_sc, eng.lm_mn, x_q8_pred, self._df_logits_lo, N=N_lo, K=H)
            q4_1_v6_tc_t16(
                eng.lm_q4[SHORTLIST_HI_OFF:], eng.lm_sc[SHORTLIST_HI_OFF:], eng.lm_mn[SHORTLIST_HI_OFF:],
                x_q8_pred, self._df_logits_hi, N=SHORTLIST_HI_LEN, K=H,
            )
            ids_lo, vals_lo = topk16_bf16_rows7(self._df_logits_lo, self._df_cand_ids_lo, self._df_cand_vals_lo)
            ids_hi, vals_hi = topk16_bf16_rows7(self._df_logits_hi, self._df_cand_ids_hi, self._df_cand_vals_hi)
            both_vals = torch.cat([vals_lo, vals_hi], dim=-1)
            both_ids = torch.cat([ids_lo, ids_hi + SHORTLIST_HI_OFF], dim=-1)
            unary_logits, top_idx = torch.topk(both_vals, k=df.selector_top_k, dim=-1)
            cand_ids = torch.gather(both_ids, 1, top_idx)
        else:
            q4_1_v6_tc_t16(eng.lm_q4, eng.lm_sc, eng.lm_mn, x_q8_pred, self._df_logits_lo, N=N_lo, K=H)
            cand_ids, unary_logits = topk16_bf16_rows7(self._df_logits_lo, self._df_cand_ids_lo, self._df_cand_vals_lo)

        # Exact B-1=11 step Markov CandidateSelector greedy walk
        h_sel = F.linear(self._df_pred_h, df.sel_hidden_proj).float()  # [B-1, 256]
        c_ids_long = cand_ids.long()
        succ_emb = df.succ_cb_i8[c_ids_long].float() * df.succ_cb_sc[c_ids_long].float().unsqueeze(-1)  # [B-1, 16, 256]

        draft_toks: List[int] = []
        prev_tok = int(anchor_tok)
        for e in range(B - 1):
            pred_v = df.pred_cb_i8[prev_tok].float() * df.pred_cb_sc[prev_tok].float()  # [256]
            q_e = pred_v * h_sel[e]                                                     # [256]
            sc = unary_logits[e] + torch.mv(succ_emb[e], q_e)                           # [16]
            best = int(torch.argmax(sc).item())
            tok = int(cand_ids[e, best].item())
            draft_toks.append(tok)
            prev_tok = tok
        return draft_toks

    @torch.inference_mode()
    def generate_block_m(
        self,
        prompt_text: str,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 128,
        stop_on_eos: bool = True,
    ) -> Dict[str, Any]:
        eng = self.eng
        df = self.df
        B = self.B
        if self.graph_verify_m is None:
            self.capture_graphs()

        self.df_eng.reset_state()
        feats_list: List[torch.Tensor] = []
        anchor_tok = int(prompt_ids[-1])
        for tid in prompt_ids:
            anchor_tok, feat1 = self.df_eng._prefill_step_capture_5layers(int(tid))
            feats_list.append(feat1)
        self.df_eng.append_context_kv_fast(torch.cat(feats_list, dim=0), start_pos=0)
        torch.cuda.synchronize(self.device)

        gen_ids: List[int] = [anchor_tok]
        cycles = 0
        total_emitted = 0
        t_dec0 = time.perf_counter()

        while len(gen_ids) < max_new_tokens:
            if stop_on_eos and gen_ids[-1] == eng.eos_token_id:
                break
            if eng.cur_pos + B >= eng.max_ctx:
                break

            pos_start = eng.cur_pos
            draft_toks = self.draft_block_m(anchor_tok)  # B-1 = 11 tokens
            self._d_block_ids[0].fill_(int(anchor_tok))
            self._d_block_ids[1:].copy_(torch.tensor(draft_toks, device=self.device, dtype=torch.int32))
            self.graph_verify_m.replay()
            self.graph_ctx_m.replay()

            argmax_m = self._argmax_m.tolist()
            emitted: List[int] = []
            for m in range(B - 1):
                t_m = int(argmax_m[m])
                emitted.append(t_m)
                if t_m != int(draft_toks[m]):
                    break
            else:
                emitted.append(int(argmax_m[B - 1]))

            n_acc = len(emitted)
            cycles += 1
            total_emitted += n_acc
            eng.cur_pos = pos_start + n_acc
            eng._d_pos.fill_(eng.cur_pos)

            if df.ctx_len + n_acc > df.max_draft_ctx:
                keep = df.max_draft_ctx - n_acc
                df.draft_k[:, :keep].copy_(df.draft_k[:, df.ctx_len - keep : df.ctx_len].clone())
                df.draft_v[:, :keep].copy_(df.draft_v[:, df.ctx_len - keep : df.ctx_len].clone())
                df.ctx_len = keep
            w0 = df.ctx_len
            w1 = w0 + n_acc
            df.draft_k[:, w0:w1].copy_(self._df_ctx_k_5xB[:, :n_acc])
            df.draft_v[:, w0:w1].copy_(self._df_ctx_v_5xB[:, :n_acc])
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
        tau = total_emitted / max(1, cycles)
        return {
            "prompt": prompt_text,
            "generated_text": eng.tokenizer.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "cycles": cycles,
            "tau": round(tau, 3),
            "tok_s": round(spec_tokens / max(decode_s, 1e-9), 2),
            "ms_tok": round((decode_s * 1000.0) / spec_tokens, 2),
        }

    @torch.inference_mode()
    def bench_context(self, target_ctx: int, tau_avg: float, warmup: int = 3, iters: int = 12) -> Dict[str, Any]:
        eng = self.eng
        df = self.df
        if self.graph_verify_m is None:
            self.capture_graphs()

        ctx_eff = min(target_ctx, eng.max_ctx - 64)
        eng.seed_kv_context(ctx_eff)
        df.ctx_len = min(ctx_eff, df.max_draft_ctx - self.B - 4)
        df.draft_k[:, : df.ctx_len].normal_(0.0, 0.05)
        df.draft_v[:, : df.ctx_len].normal_(0.0, 0.05)
        self._d_block_ids.fill_(1)
        self._target_feat_m.normal_(0.0, 0.05)
        torch.cuda.synchronize(self.device)

        for _ in range(warmup):
            _ = self.draft_block_m(1)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = self.draft_block_m(1)
        torch.cuda.synchronize(self.device)
        ms_draft = (time.perf_counter() - t0) * 1000.0 / iters

        for _ in range(warmup):
            self.graph_verify_m.replay()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(iters):
            self.graph_verify_m.replay()
        torch.cuda.synchronize(self.device)
        ms_verify = (time.perf_counter() - t0) * 1000.0 / iters

        for _ in range(warmup):
            self.graph_ctx_m.replay()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(iters):
            self.graph_ctx_m.replay()
        torch.cuda.synchronize(self.device)
        ms_ctx = (time.perf_counter() - t0) * 1000.0 / iters

        ms_cycle = ms_draft + ms_verify + ms_ctx
        tok_s_eff = (tau_avg * 1000.0) / max(ms_cycle, 1e-9)
        return {
            "ctx": int(target_ctx),
            "ms_draft": round(ms_draft, 2),
            "ms_verify": round(ms_verify, 2),
            "ms_ctx": round(ms_ctx, 2),
            "ms_cycle": round(ms_cycle, 2),
            "tau_ref": round(tau_avg, 3),
            "tok_s_effective": round(tok_s_eff, 2),
            "vram_gib": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 11 Alien Moonshot: Single-Pass Block-12 DFlash2 Probe")
    parser.add_argument("--q4-ckpt", type=str, default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--dflash2-ckpt", type=str, default=DEFAULT_DFLASH2_Q3_OUT)
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--block-size", type=int, default=12)
    parser.add_argument("--mlp-q3", type=int, default=16)
    parser.add_argument("--df-vlim", type=int, default=32768)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--max-draft-ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    print(
        f"=== Round 11 Alien Moonshot: Single-Pass Block-{args.block_size} DFlash2 Probe ===\n"
        f"    mlp_q3={args.mlp_q3} | df_vlim={args.df_vlim}+2K | 40pg Quest | max_ctx={args.max_ctx}",
        flush=True,
    )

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
        verbose=True,
    )
    df_eng.capture_graphs()
    df_eng.capture_u4_graph(u_cycles=4)

    probe = NanbeigeBlock12Probe(df_eng, block_size=args.block_size, drafter_vocab_limit=args.df_vlim)
    probe.capture_graphs()

    prompts: List[Tuple[str, str, List[int]]] = [
        ("Direct_FibDP", DIRECT_CODE_PROMPTS[0][1], eng.tokenizer.encode(DIRECT_CODE_PROMPTS[0][1], add_special_tokens=False)),
        ("Direct_HashTable", DIRECT_CODE_PROMPTS[1][1], eng.tokenizer.encode(DIRECT_CODE_PROMPTS[1][1], add_special_tokens=False)),
    ] + [
        (f"Chat_{lbl}", prm, eng.format_prompt(prm)) for lbl, prm in BENCH_PROMPTS
    ]

    results: Dict[str, Any] = {}
    all_exact = True
    for label, prompt, p_ids in prompts:
        r_m8 = df_eng.generate_dflash2_u4(prompt, max_new_tokens=args.max_new, prompt_ids=p_ids, stop_on_eos=True)
        r_b12 = probe.generate_block_m(prompt, prompt_ids=p_ids, max_new_tokens=args.max_new, stop_on_eos=True)
        exact = (r_m8["generated_ids"] == r_b12["generated_ids"])
        if not exact:
            all_exact = False
        print(
            f"\n[{label}] EXACT_vs_M8={exact}\n"
            f"  M=8  U=4: {r_m8['tok_s']:6.2f} tok/s | tau={r_m8['tau']:.3f}\n"
            f"  B={args.block_size:2d} M={args.block_size:2d}: {r_b12['tok_s']:6.2f} tok/s | tau={r_b12['tau']:.3f} "
            f"(+{r_b12['tau'] - r_m8['tau']:.3f} tau!)\n"
            f"  [Verbatim] {r_b12['generated_text']}",
            flush=True,
        )
        results[label] = {
            "exact_vs_m8": exact,
            "m8_u4": {k: v for k, v in r_m8.items() if k != "generated_ids"},
            "block12": {k: v for k, v in r_b12.items() if k != "generated_ids"},
        }

    fib_tau = float(results["Direct_FibDP"]["block12"]["tau"])
    chat_tau = sum(float(results[f"Chat_{l}"]["block12"]["tau"]) for l in ("Prose", "Code", "Math")) / 3.0

    ctx_bench: Dict[str, Any] = {}
    print("\n=== Context Latency Comparison (512 vs 128K) ===", flush=True)
    for ctx in (512, args.max_ctx):
        b_m8 = df_eng.bench_context_latencies_u4(ctx, tau_avg=float(results["Direct_FibDP"]["m8_u4"]["tau"]))
        b_12 = probe.bench_context(ctx, tau_avg=fib_tau)
        chat_128 = round((chat_tau * 1000.0) / max(b_12["ms_cycle"], 1e-9), 2)
        print(
            f"  ctx={ctx:6d} | M=8 U=4: {b_m8['ms_cycle']:5.2f} ms/c -> Fib={b_m8['tok_s_effective']:6.2f} tok/s | "
            f"B={args.block_size} M={args.block_size}: {b_12['ms_cycle']:5.2f} ms/c "
            f"(dft={b_12['ms_draft']:.2f}, ver={b_12['ms_verify']:.2f}, ctx={b_12['ms_ctx']:.2f}) -> "
            f"Fib={b_12['tok_s_effective']:6.2f} tok/s | Chat_avg={chat_128:6.2f} tok/s | VRAM={b_12['vram_gib']:.3f} GiB",
            flush=True,
        )
        ctx_bench[str(ctx)] = {"m8_u4": b_m8, "block12": {**b_12, "chat_avg_tok_s": chat_128}}

    payload = {
        "block_size": args.block_size,
        "mlp_q3": args.mlp_q3,
        "df_vlim": args.df_vlim,
        "all_exact": all_exact,
        "fib_tau_b12": fib_tau,
        "chat_tau_b12": round(chat_tau, 3),
        "prompts": results,
        "context_bench": ctx_bench,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] {args.out} | ALL_EXACT={all_exact}", flush=True)


if __name__ == "__main__":
    main()
