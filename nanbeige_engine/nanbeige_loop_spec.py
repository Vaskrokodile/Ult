"""Track 4 Wave 2 Moonshot: Native Free Loop-0 Self-Speculative Drafting +
1-Read `M = K + 1` Batched Loop-1 Verification (`EXACT=True`) for `Nanbeige/Nanbeige4.3-3B`.

Exploits `Nanbeige4.3-3B`'s native 2-loop recurrence (`num_loops = 2`, `skip_loop_final_norm = False`)
with **0 MB extra draft weights**:
  1. `graph_loop0_draft` (`T=1`): Embed -> Loop 0 (`il = 0..21`, KV `0..21`) -> `final_norm` -> `C2F-128` LM head.
  2. `graph_loop1_verify_m` (`M = K + 1`, `K in {1, 2, 3}`): 1-Read `M`-token batched Loop 1 (`il = 0..21`,
     KV `22..43`, using 1-read `q4_1_fused_qkv_gemv`, `q4_1_fused_gate_up_swiglu_q8_1`, `q4_1_gemv_add_res`)
     -> `final_norm` -> `C2F-128` batched `M`-token argmax.
  3. `graph_spec_cycle`: Fuses the entire `M`-step Loop-0 draft chain + `M`-token 1-Read Loop-1 verify into
     **ONE single `CUDAGraph`** (1 `cuGraphLaunch` per speculative cycle, `EXACT=True` lossless!).
  4. `generate_early_exit`: Adaptive Loop-0 Early-Exit using Stage-2 softmax confidence `conf_thresh`.

Total VRAM overhead over `NanbeigeEngine`: **< 4 MiB** (stays `<= 9.40 GB` at `max_ctx = 131,072`!).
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from engine_nanbeige import NanbeigeEngine  # noqa: E402
from nanbeige_cascaded_kernels import (  # noqa: E402
    bitplane_q4_1_mlp_stage1_scout_refine,
    q4_1_down_t_sparse_add_res,
)
from nanbeige_kernels import (  # noqa: E402
    Q8_1_BLOCK_BYTES,
    advance_d_pos,
    embed_q4_1_lookup,
    gqa6_int4_sparse_attn_dpos,
    q4_1_fused_gate_up_swiglu_q8_1,
    q4_1_fused_qkv_gemv,
    q4_1_gemv_add_res,
    quantize_x_q8_1,
    quest_page_select_dpos,
    rmsnorm_bf16,
    rmsnorm_q8_1,
    rope_kv_int4_write_quest_dpos,
)


class NanbeigeLoopSpecEngine:
    """Zero-extra-weight Loop-0 Self-Speculative + 1-Read M-Batched Loop-1 Verifier (`EXACT=True`)."""

    def __init__(
        self,
        engine: NanbeigeEngine,
        K: int = 3,
        verbose: bool = True,
    ) -> None:
        if K not in (1, 2, 3):
            raise ValueError(f"K must be in {{1, 2, 3}} (so M=K+1 in {{2,3,4}}), got {K}")
        if engine.c2f_head is None:
            raise ValueError("NanbeigeLoopSpecEngine requires engine.c2f_head to be loaded.")

        self.engine = engine
        self.device = engine.device
        self.K = int(K)
        self.M = self.K + 1  # 2, 3, or 4
        self.verbose = bool(verbose)

        dev = self.device
        H = engine.hidden_size
        Q = engine.q_dim
        I = engine.intermediate_size

        # Static inputs/outputs for fused M-token spec cycle (ZERO runtime allocations!)
        self._d_tok_start = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._d_pos_m = torch.zeros((self.M, 1), device=dev, dtype=torch.int32)
        self._pos_offsets = torch.arange(self.M, device=dev, dtype=torch.int32).unsqueeze(1)

        # Static M-token Loop-0 -> Loop-1 handoff & batched Loop-1 scratch (< 3 MiB total!)
        self._h_loop0_buf = torch.empty((self.M, H), device=dev, dtype=torch.bfloat16)
        self._h_m = torch.empty((self.M, H), device=dev, dtype=torch.bfloat16)
        self._h_norm_m = torch.empty((self.M, H), device=dev, dtype=torch.bfloat16)

        self._x_q8_3072_m = torch.empty((self.M, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._x_q8_6144_m = torch.empty((self.M, (Q // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._mlp_q8_m = torch.empty((self.M, (I // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)

        self._q_m = torch.empty((self.M, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._k_m = torch.empty((self.M, engine.n_head_kv, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._v_m = torch.empty((self.M, engine.n_head_kv, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._q_rot_m = torch.empty((self.M, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.float32)
        self._attn_out_m = torch.empty((self.M, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.bfloat16)

        # Per-token saved Loop-0 Quest selected pages (M * 22 * 8 * 74 * 4B <= 208 KB!)
        self._sel_pages_m = torch.empty(
            (self.M, engine.num_layers, engine.n_head_kv, engine.max_sel_pages),
            device=dev,
            dtype=torch.int32,
        )
        self._d_n_pages_m = torch.empty((self.M, engine.num_layers, 1), device=dev, dtype=torch.int32)

        # Draft & target token IDs on GPU (packed into 1 tiny [2K+1] int32 transfer per cycle!)
        self._draft_ids = torch.empty((self.K,), device=dev, dtype=torch.int32)
        self._target_ids_m = torch.empty((self.M,), device=dev, dtype=torch.int64)
        self._cycle_result_i32 = torch.empty((self.K + self.M,), device=dev, dtype=torch.int32)

        # Static single-step buffers for Adaptive Loop-0 Early-Exit
        self._ee_tok_in = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._ee_d_pos = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._ee_h_loop0 = torch.empty((H,), device=dev, dtype=torch.bfloat16)
        self._ee_h_loop1 = torch.empty((H,), device=dev, dtype=torch.bfloat16)
        self._ee_l0_tok_out = torch.empty((1,), device=dev, dtype=torch.int32)
        self._ee_l0_val_out = torch.empty((1,), device=dev, dtype=torch.float32)
        self._ee_l1_tok_out = torch.empty((1,), device=dev, dtype=torch.int32)

        # CUDAGraph handles (shared pool!)
        self._graph_pool = None
        self.graph_loop0_draft: Optional[torch.cuda.CUDAGraph] = None
        self.graph_loop1_single: Optional[torch.cuda.CUDAGraph] = None
        self.graph_loop1_verify_m: Optional[torch.cuda.CUDAGraph] = None
        self.graph_spec_cycle: Optional[torch.cuda.CUDAGraph] = None
        self._graphs_captured = False

    # -------------------------------------------------------------------------
    # Core Static Graph Building Blocks (100% CUDAGraph-Safe!)
    # -------------------------------------------------------------------------

    def _run_loop0_single(
        self,
        d_tok_in: torch.Tensor,
        d_pos: torch.Tensor,
        h_out: torch.Tensor,
        sel_pages_buf: torch.Tensor,
        d_n_pages_buf: torch.Tensor,
        run_lm_head: bool,
        draft_tok_out: Optional[torch.Tensor] = None,
        draft_val_out: Optional[torch.Tensor] = None,
    ) -> None:
        """Execute Loop 0 (`il = 0..21`, KV `0..21`) + `final_norm` -> `h_out` (+ optional C2F draft)."""
        eng = self.engine
        h = eng._h
        embed_q4_1_lookup(eng.emb_q4, eng.emb_sc, eng.emb_mn, d_tok_in, h, K=eng.hidden_size)

        for il in range(eng.num_layers):
            lw = eng.layers[il]
            rmsnorm_q8_1(h, lw.input_layernorm, eng._x_q8_3072, eps=eng.eps)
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
                d_pos, eng._q_rot,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
            )
            quest_page_select_dpos(
                eng._q_rot, eng.k_pmin[il], eng.k_pmax[il], eng.k_psc[il],
                d_pos, sel_pages_buf[il], d_n_pages_buf[il],
                top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
            )
            gqa6_int4_sparse_attn_dpos(
                eng._q_rot,
                eng.k_int4[il], eng.v_int4[il], eng.k_sc[il], eng.v_sc[il],
                sel_pages_buf[il], d_n_pages_buf[il], d_pos,
                eng._attn_out, scratch=eng._attn_scratch,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=16,
            )
            quantize_x_q8_1(eng._attn_out.view(-1), eng._x_q8_6144)
            q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, eng._x_q8_6144, h, N=eng.hidden_size, K=eng.q_dim)

            rmsnorm_q8_1(h, lw.post_attn_layernorm, eng._x_q8_3072, eps=eng.eps)
            if eng.use_cascaded_mlp and lw.wg_hi_2b is not None and lw.wd_t_q4 is not None:
                bitplane_q4_1_mlp_stage1_scout_refine(
                    lw.wg_hi_2b, lw.wg_lo_2b, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    eng._x_q8_3072, eng.tau_loop0,
                    eng._casc_active_idx, eng._casc_active_act, eng._casc_d_n_active,
                    I=eng.intermediate_size, K=eng.hidden_size, reset_count=True,
                )
                q4_1_down_t_sparse_add_res(
                    lw.wd_t_q4, lw.wd_t_sc, lw.wd_t_mn,
                    eng._casc_active_idx, eng._casc_active_act, eng._casc_d_n_active,
                    h, H=eng.hidden_size,
                )
            else:
                q4_1_fused_gate_up_swiglu_q8_1(
                    lw.wg_q4, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    eng._x_q8_3072, eng._mlp_q8,
                    N=eng.intermediate_size, K=eng.hidden_size,
                )
                q4_1_gemv_add_res(lw.wd_q4, lw.wd_sc, lw.wd_mn, eng._mlp_q8, h, N=eng.hidden_size, K=eng.intermediate_size)

        if not eng.skip_loop_final_norm:
            rmsnorm_bf16(h, eng.final_norm_bf16, h_out, eps=eng.eps)
        else:
            h_out.copy_(h)

        if run_lm_head:
            top1_id, top1_val, _ = eng.c2f_head.forward(h_out, eng.lm_q4, eng.lm_sc, eng.lm_mn)
            if draft_tok_out is not None:
                draft_tok_out.copy_(top1_id)
            if draft_val_out is not None:
                draft_val_out.copy_(top1_val)

    def _run_loop1_single(self) -> None:
        """Execute single-token Loop 1 (`il = 0..21`, KV `22..43`) on `_ee_h_loop0` (Early-Exit fallback)."""
        eng = self.engine
        h = self._ee_h_loop1
        h.copy_(self._ee_h_loop0)
        d_pos = self._ee_d_pos

        for il in range(eng.num_layers):
            lw = eng.layers[il]
            kv_l = eng.num_layers + il
            rmsnorm_q8_1(h, lw.input_layernorm, eng._x_q8_3072, eps=eng.eps)
            q4_1_fused_qkv_gemv(
                lw.wq_q4, lw.wq_sc, lw.wq_mn,
                lw.wk_q4, lw.wk_sc, lw.wk_mn,
                lw.wv_q4, lw.wv_sc, lw.wv_mn,
                eng._x_q8_3072,
                eng._q_bf16, eng._k_bf16, eng._v_bf16,
                q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
            )
            if eng.share_quest_across_loops:
                pmin, pmax, psc = eng._dummy_pmin, eng._dummy_pmax, eng._dummy_psc
            else:
                pmin, pmax, psc = eng.k_pmin[kv_l], eng.k_pmax[kv_l], eng.k_psc[kv_l]

            rope_kv_int4_write_quest_dpos(
                eng._q_bf16, eng._k_bf16, eng._v_bf16,
                eng.rope_cos, eng.rope_sin,
                eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                pmin, pmax, psc,
                d_pos, eng._q_rot,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
            )
            if eng.share_quest_across_loops:
                sel_pages = eng._sel_pages_loop0[il]
                d_n_pages = eng._d_n_pages_loop0[il]
            else:
                quest_page_select_dpos(
                    eng._q_rot, pmin, pmax, psc,
                    d_pos, eng._sel_pages_tmp, eng._d_n_pages_tmp,
                    top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                    local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                )
                sel_pages = eng._sel_pages_tmp
                d_n_pages = eng._d_n_pages_tmp

            gqa6_int4_sparse_attn_dpos(
                eng._q_rot,
                eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                sel_pages, d_n_pages, d_pos,
                eng._attn_out, scratch=eng._attn_scratch,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=16,
            )
            quantize_x_q8_1(eng._attn_out.view(-1), eng._x_q8_6144)
            q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, eng._x_q8_6144, h, N=eng.hidden_size, K=eng.q_dim)

            rmsnorm_q8_1(h, lw.post_attn_layernorm, eng._x_q8_3072, eps=eng.eps)
            if eng.use_cascaded_mlp and lw.wg_hi_2b is not None and lw.wd_t_q4 is not None:
                bitplane_q4_1_mlp_stage1_scout_refine(
                    lw.wg_hi_2b, lw.wg_lo_2b, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    eng._x_q8_3072, eng.tau_loop1,
                    eng._casc_active_idx, eng._casc_active_act, eng._casc_d_n_active,
                    I=eng.intermediate_size, K=eng.hidden_size, reset_count=True,
                )
                q4_1_down_t_sparse_add_res(
                    lw.wd_t_q4, lw.wd_t_sc, lw.wd_t_mn,
                    eng._casc_active_idx, eng._casc_active_act, eng._casc_d_n_active,
                    h, H=eng.hidden_size,
                )
            else:
                q4_1_fused_gate_up_swiglu_q8_1(
                    lw.wg_q4, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    eng._x_q8_3072, eng._mlp_q8,
                    N=eng.intermediate_size, K=eng.hidden_size,
                )
                q4_1_gemv_add_res(lw.wd_q4, lw.wd_sc, lw.wd_mn, eng._mlp_q8, h, N=eng.hidden_size, K=eng.intermediate_size)

        rmsnorm_bf16(h, eng.final_norm_bf16, eng._h, eps=eng.eps)
        top1_id, _, _ = eng.c2f_head.forward(eng._h, eng.lm_q4, eng.lm_sc, eng.lm_mn)
        self._ee_l1_tok_out.copy_(top1_id)
        advance_d_pos(d_pos)

    def _run_loop1_verify_m(self) -> None:
        """1-Read `M`-token Batched Loop-1 Verify (`il = 0..21`, KV `22..43`) -> `_target_ids_m`."""
        eng = self.engine
        M = self.M
        self._h_m.copy_(self._h_loop0_buf)

        for il in range(eng.num_layers):
            lw = eng.layers[il]
            kv_l = eng.num_layers + il

            # 1-Read Batched QKV for all M tokens simultaneously!
            rmsnorm_q8_1(self._h_m, lw.input_layernorm, self._x_q8_3072_m, eps=eng.eps)
            q4_1_fused_qkv_gemv(
                lw.wq_q4, lw.wq_sc, lw.wq_mn,
                lw.wk_q4, lw.wk_sc, lw.wk_mn,
                lw.wv_q4, lw.wv_sc, lw.wv_mn,
                self._x_q8_3072_m,
                self._q_m, self._k_m, self._v_m,
                q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
            )

            if eng.share_quest_across_loops:
                pmin, pmax, psc = eng._dummy_pmin, eng._dummy_pmax, eng._dummy_psc
            else:
                pmin, pmax, psc = eng.k_pmin[kv_l], eng.k_pmax[kv_l], eng.k_psc[kv_l]

            # Causal per-token KV write + Quest + GQA-6 sparse attention (m = 0..M-1)
            for m in range(M):
                d_pos_i = self._d_pos_m[m]
                rope_kv_int4_write_quest_dpos(
                    self._q_m[m], self._k_m[m], self._v_m[m],
                    eng.rope_cos, eng.rope_sin,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    pmin, pmax, psc,
                    d_pos_i, self._q_rot_m[m],
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                )
                if eng.share_quest_across_loops:
                    sel_pages = self._sel_pages_m[m, il]
                    d_n_pages = self._d_n_pages_m[m, il]
                else:
                    quest_page_select_dpos(
                        self._q_rot_m[m], pmin, pmax, psc,
                        d_pos_i, eng._sel_pages_tmp, eng._d_n_pages_tmp,
                        top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                        local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                    )
                    sel_pages = eng._sel_pages_tmp
                    d_n_pages = eng._d_n_pages_tmp

                gqa6_int4_sparse_attn_dpos(
                    self._q_rot_m[m],
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    sel_pages, d_n_pages, d_pos_i,
                    self._attn_out_m[m], scratch=eng._attn_scratch,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=16,
                )

            # 1-Read Batched O_proj + Residual Add for all M tokens!
            quantize_x_q8_1(self._attn_out_m.view(M, eng.q_dim), self._x_q8_6144_m)
            q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, self._x_q8_6144_m, self._h_m, N=eng.hidden_size, K=eng.q_dim)

            # 1-Read Batched MLP (Gate+Up+SwiGLU+Q8_1 + Down+Residual) for all M tokens!
            rmsnorm_q8_1(self._h_m, lw.post_attn_layernorm, self._x_q8_3072_m, eps=eng.eps)
            q4_1_fused_gate_up_swiglu_q8_1(
                lw.wg_q4, lw.wg_sc, lw.wg_mn,
                lw.wu_q4, lw.wu_sc, lw.wu_mn,
                self._x_q8_3072_m, self._mlp_q8_m,
                N=eng.intermediate_size, K=eng.hidden_size,
            )
            q4_1_gemv_add_res(lw.wd_q4, lw.wd_sc, lw.wd_mn, self._mlp_q8_m, self._h_m, N=eng.hidden_size, K=eng.intermediate_size)

        # Final norm + M-token batched C2F-128 LM head
        rmsnorm_bf16(self._h_m, eng.final_norm_bf16, self._h_norm_m, eps=eng.eps)
        eng.c2f_head.forward_batched_m(self._h_norm_m, eng.lm_q4, eng.lm_sc, eng.lm_mn, self._target_ids_m)

    def _run_fused_spec_cycle(self) -> None:
        """Fused M-step Loop-0 Draft Chain + M-token 1-Read Loop-1 Verify (1 single CUDAGraph!)."""
        for m in range(self.M):
            tok_in = self._d_tok_start if m == 0 else self._draft_ids[m - 1 : m]
            need_draft = m < self.K
            draft_out = self._draft_ids[m : m + 1] if need_draft else None
            self._run_loop0_single(
                d_tok_in=tok_in,
                d_pos=self._d_pos_m[m],
                h_out=self._h_loop0_buf[m],
                sel_pages_buf=self._sel_pages_m[m],
                d_n_pages_buf=self._d_n_pages_m[m],
                run_lm_head=need_draft,
                draft_tok_out=draft_out,
            )
        self._run_loop1_verify_m()
        # Pack [draft_ids (K), target_ids (M)] into 1 contiguous int32 vector for a single PCIe read!
        self._cycle_result_i32[: self.K].copy_(self._draft_ids)
        self._cycle_result_i32[self.K :].copy_(self._target_ids_m)

    # -------------------------------------------------------------------------
    # CUDAGraph Capture (Shared Pool, Zero Dynamic Allocations)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def capture_graphs(self) -> None:
        t0 = time.perf_counter()
        dev = self.device
        eng = self.engine
        eng.reset_state()

        self._d_tok_start.fill_(1)
        self._d_pos_m.copy_(self._pos_offsets)
        self._ee_tok_in.fill_(1)
        self._ee_d_pos.zero_()

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._ee_d_pos.zero_()
                self._run_loop0_single(
                    self._ee_tok_in, self._ee_d_pos, self._ee_h_loop0,
                    eng._sel_pages_loop0, eng._d_n_pages_loop0,
                    run_lm_head=True,
                    draft_tok_out=self._ee_l0_tok_out,
                    draft_val_out=self._ee_l0_val_out,
                )
                self._run_loop1_single()
                self._d_pos_m.copy_(self._pos_offsets)
                self._run_fused_spec_cycle()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        self._graph_pool = eng._graph_pool if eng._graph_pool is not None else torch.cuda.graph_pool_handle()

        # 1. Single-step Loop-0 Draft graph (for Early-Exit)
        self._ee_d_pos.zero_()
        self.graph_loop0_draft = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_loop0_draft, pool=self._graph_pool):
            self._run_loop0_single(
                self._ee_tok_in, self._ee_d_pos, self._ee_h_loop0,
                eng._sel_pages_loop0, eng._d_n_pages_loop0,
                run_lm_head=True,
                draft_tok_out=self._ee_l0_tok_out,
                draft_val_out=self._ee_l0_val_out,
            )

        # 2. Single-step Loop-1 graph (for Early-Exit fallback)
        self.graph_loop1_single = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_loop1_single, pool=self._graph_pool):
            self._run_loop1_single()

        # 3. Standalone M-token 1-Read Loop-1 Verify graph
        self.graph_loop1_verify_m = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_loop1_verify_m, pool=self._graph_pool):
            self._run_loop1_verify_m()

        # 4. Fused 1-Launch Speculative Cycle graph (M Loop-0 + 1-Read M Loop-1)
        self._d_pos_m.copy_(self._pos_offsets)
        self.graph_spec_cycle = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_spec_cycle, pool=self._graph_pool):
            self._run_fused_spec_cycle()

        torch.cuda.synchronize(dev)
        self._graphs_captured = True
        eng.reset_state()

        if self.verbose:
            dt = time.perf_counter() - t0
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(
                f"[NanbeigeLoopSpec] Captured 4 CUDAGraphs (K={self.K}, M={self.M}) in {dt:.2f}s | "
                f"VRAM={vram_gib:.3f} GiB",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # Lossless Speculative Cycle & Generation (`EXACT=True`!)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def spec_step(self, last_tok: int, pos: int) -> Tuple[List[int], int]:
        """Run 1 lossless speculative cycle at `pos` -> `(emitted_exact_tokens, n_accepted_drafts)`."""
        if not self._graphs_captured:
            self.capture_graphs()

        self._d_tok_start.fill_(int(last_tok))
        torch.add(self._pos_offsets, int(pos), out=self._d_pos_m)
        self.graph_spec_cycle.replay()

        res = self._cycle_result_i32.tolist()
        drafts = res[: self.K]
        targets = res[self.K :]

        emitted: List[int] = []
        n_acc = 0
        for k in range(self.K):
            t_k = int(targets[k])
            emitted.append(t_k)
            if t_k == int(drafts[k]):
                n_acc += 1
            else:
                break
        else:
            # All K drafts accepted -> emit the free bonus token targets[K]!
            emitted.append(int(targets[self.K]))

        new_pos = pos + len(emitted)
        self.engine.cur_pos = new_pos
        self.engine._d_pos.fill_(new_pos)
        return emitted, n_acc

    @torch.inference_mode()
    def generate_spec(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        stop_on_eos: bool = False,
        prompt_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Exact (`EXACT=True`) Loop-0 Self-Speculative + M-Batched Loop-1 generation."""
        eng = self.engine
        if not eng._graphs_captured:
            eng.capture_cudagraphs(u_steps=16)
        if not self._graphs_captured:
            self.capture_graphs()

        ids: List[int] = list(prompt_ids) if prompt_ids is not None else eng.format_prompt(prompt_text)
        eng.reset_state()

        # Prefill prompt via exact U=1 graph
        next_tok = int(ids[-1])
        for tid in ids:
            next_tok = eng.decode_step(tid)
        torch.cuda.synchronize(self.device)

        generated: List[int] = [next_tok]
        cycles = 0
        total_acc_drafts = 0
        total_emitted_spec = 0

        t0 = time.perf_counter()
        while len(generated) < max_new_tokens:
            if stop_on_eos and generated[-1] == eng.eos_token_id:
                break
            emitted, n_acc = self.spec_step(generated[-1], eng.cur_pos)
            cycles += 1
            total_acc_drafts += n_acc
            total_emitted_spec += len(emitted)
            for tok in emitted:
                generated.append(tok)
                if len(generated) >= max_new_tokens or (stop_on_eos and tok == eng.eos_token_id):
                    break

        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0

        generated = generated[:max_new_tokens]
        spec_tokens = max(1, len(generated) - 1)
        alpha = total_acc_drafts / max(1, cycles * self.K)
        tau = total_emitted_spec / max(1, cycles)
        tok_per_s = spec_tokens / max(elapsed, 1e-9)
        ms_per_tok = (elapsed * 1000.0) / spec_tokens

        return {
            "prompt": prompt_text,
            "prompt_len": len(ids),
            "K": self.K,
            "M": self.M,
            "tokens_generated": len(generated),
            "token_ids": generated,
            "text": eng.tokenizer.decode(generated, skip_special_tokens=True),
            "cycles": cycles,
            "accept_rate_alpha": float(alpha),
            "mean_tokens_per_cycle_tau": float(tau),
            "elapsed_s": float(elapsed),
            "tok_per_s": float(tok_per_s),
            "ms_per_tok": float(ms_per_tok),
        }

    @torch.inference_mode()
    def bench_context_spec(
        self,
        target_ctx: int,
        seed_tokens: Sequence[int],
        warmup_cycles: int = 2,
        bench_cycles: int = 12,
    ) -> Dict[str, Any]:
        """Benchmark lossless Loop-Spec decode throughput at `target_ctx`."""
        eng = self.engine
        if not self._graphs_captured:
            self.capture_graphs()

        eng.seed_kv_context(target_ctx)
        # Warmup cycles
        cur_tok = int(seed_tokens[0]) if len(seed_tokens) > 0 else 1
        for i in range(warmup_cycles):
            emitted, _ = self.spec_step(cur_tok, eng.cur_pos)
            cur_tok = emitted[-1]
        torch.cuda.synchronize(self.device)

        total_tokens = 0
        total_acc = 0
        t0 = time.perf_counter()
        for i in range(bench_cycles):
            emitted, n_acc = self.spec_step(cur_tok, eng.cur_pos)
            total_tokens += len(emitted)
            total_acc += n_acc
            cur_tok = emitted[-1]
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0

        alpha = total_acc / max(1, bench_cycles * self.K)
        tau = total_tokens / max(1, bench_cycles)
        tok_per_s = total_tokens / max(elapsed, 1e-9)
        ms_per_tok = (elapsed * 1000.0) / max(1, total_tokens)
        ms_per_cycle = (elapsed * 1000.0) / max(1, bench_cycles)
        return {
            "ctx": int(target_ctx),
            "K": self.K,
            "M": self.M,
            "cycles": int(bench_cycles),
            "tokens_emitted": int(total_tokens),
            "accept_rate_alpha": float(alpha),
            "mean_tokens_per_cycle_tau": float(tau),
            "tok_per_s": float(tok_per_s),
            "ms_per_tok": float(ms_per_tok),
            "ms_per_cycle": float(ms_per_cycle),
        }

    # -------------------------------------------------------------------------
    # Adaptive Loop-0 Early-Exit Mode
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def _stage2_top1_prob(self) -> float:
        """Compute Stage-2 softmax top-1 probability from `c2f_head` buffers (deduplicating hot/cand overlap)."""
        c2f = self.engine.c2f_head
        logits = c2f._stage2_logits
        tok_ids = c2f._stage2_tok_ids
        top1_id = int(self._ee_l0_tok_out.item())
        top1_val = float(self._ee_l0_val_out.item())
        # Subtract max for numerical stability; avoid double-counting if top1_id appears in both cand & hot
        shifted = torch.exp(logits - top1_val)
        n_top1 = int((tok_ids == top1_id).sum().item())
        denom = float(shifted.sum().item()) - max(0, n_top1 - 1) * 1.0
        return 1.0 / max(denom, 1.0)

    @torch.inference_mode()
    def generate_early_exit(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        conf_thresh: float = 0.95,
        stop_on_eos: bool = False,
        prompt_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Adaptive Loop-0 Early-Exit generation using Stage-2 softmax confidence `conf_thresh`."""
        eng = self.engine
        if not eng._graphs_captured:
            eng.capture_cudagraphs(u_steps=16)
        if not self._graphs_captured:
            self.capture_graphs()

        ids: List[int] = list(prompt_ids) if prompt_ids is not None else eng.format_prompt(prompt_text)
        eng.reset_state()

        next_tok = int(ids[-1])
        for tid in ids:
            next_tok = eng.decode_step(tid)
        torch.cuda.synchronize(self.device)

        generated: List[int] = [next_tok]
        self._ee_d_pos.fill_(eng.cur_pos)
        n_early = 0
        n_steps = 0

        t0 = time.perf_counter()
        while len(generated) < max_new_tokens:
            if stop_on_eos and generated[-1] == eng.eos_token_id:
                break
            pos = eng.cur_pos
            self._ee_tok_in.fill_(int(generated[-1]))
            self._ee_d_pos.fill_(pos)
            self.graph_loop0_draft.replay()

            p1 = self._stage2_top1_prob()
            n_steps += 1
            if p1 >= conf_thresh:
                # Early-Exit: copy Loop-0 KV slice at `pos` -> Loop-1 KV (`22` layers * 1 token = 11 KB)
                n_l = eng.num_layers
                eng.k_int4[n_l:, pos].copy_(eng.k_int4[:n_l, pos])
                eng.v_int4[n_l:, pos].copy_(eng.v_int4[:n_l, pos])
                eng.k_sc[n_l:, pos].copy_(eng.k_sc[:n_l, pos])
                eng.v_sc[n_l:, pos].copy_(eng.v_sc[:n_l, pos])
                tok = int(self._ee_l0_tok_out.item())
                eng.cur_pos = pos + 1
                eng._d_pos.fill_(eng.cur_pos)
                n_early += 1
            else:
                self.graph_loop1_single.replay()
                tok = int(self._ee_l1_tok_out.item())
                eng.cur_pos = pos + 1
                eng._d_pos.fill_(eng.cur_pos)

            generated.append(tok)

        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0

        decode_tokens = max(1, len(generated) - 1)
        return {
            "prompt": prompt_text,
            "prompt_len": len(ids),
            "conf_thresh": float(conf_thresh),
            "tokens_generated": len(generated),
            "token_ids": generated,
            "text": eng.tokenizer.decode(generated, skip_special_tokens=True),
            "early_exit_count": int(n_early),
            "early_exit_rate": float(n_early / max(1, n_steps)),
            "elapsed_s": float(elapsed),
            "tok_per_s": float(decode_tokens / max(elapsed, 1e-9)),
            "ms_per_tok": float((elapsed * 1000.0) / decode_tokens),
        }
