"""Track 4 Wave 6 Crown Jewel: `Nanbeige4.3-3B-Dflash2` (5-Layer Block-8 Parallel Diffusion
Drafter) + 1-Read `M = 8` Full 44-Layer Wave 5A Verification (`EXACT=True` at `128K`!).

Architecture & Memory Budget on RTX 3060 (12 GB, `<= 9.40 GiB` VRAM at `max_ctx = 131,072`):
  - Target Model: `NanbeigeEngine(max_ctx=131072, share_quest_across_loops=True, use_c2f=False,
    use_wave5_max=True)` (`8.374 GiB` at `128K`: Hybrid-18L `Q3_1` MLPs + Hybrid-16L `Q3_1` Attn
    + `Q3_1` exact `166,144`-vocab LM head + 44L `INT4` KV + `40pg` Fast Quest).
  - Drafter: Official `Nanbeige/Nanbeige4.3-3B-Dflash2` (`583.25 MiB` `Q4_1` + `40 MiB` 5L BF16
    Context KV at `max_draft_ctx=2048`), accelerated with `nanbeige_m8_kernels.py` 1-read `T=8`
    QKV/MLP/GEMV + `T=7` `Q3_1` `lm_head` + exact `CandidateSelector`.
  - Verifier: `graph_verify_m8` (`torch.cuda.CUDAGraph`) running 1-Read `M=8` Full 44-Layer
    Wave 5A verification (`q3_1_g64_*_t8` / `q4_1_*_t8` + `rope_kv_int4_write_t8_dpos` +
    `gqa6_int4_verify_m8_sparse_attn_dpos` + 1-Read `T=8` Exact `Q3_1` LM Head), simultaneously
    capturing the 5 target hidden states at `kv_l in (1, 10, 22, 32, 40)` for `DFlash2` context KV!
  - **TOTAL VRAM @ `128K` = `~9.00 GiB <= 9.40 GiB` (ZERO WDDM EVICTION!)**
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

from c2f_lm_head_nanbeige import DEFAULT_C2F_PATH, DEFAULT_MODEL_DIR  # noqa: E402
from dflash2_c2f_head import DFlash2C2FHead  # noqa: E402
from dflash2_drafter import DFlash2Drafter, TARGET_LAYER_IDS_DEFAULT  # noqa: E402
from engine_nanbeige import DEFAULT_Q4_CKPT_PATH, NanbeigeEngine  # noqa: E402
from nanbeige_attn_tc_m8 import gqa6_int4_verify_m8_tc_mma_dpos  # noqa: E402
from nanbeige_dflash2_superfuse import fused_dflash2_rmsnorm_convproj_gconv_q8  # noqa: E402
from nanbeige_dflash2_turbo_t8 import (  # noqa: E402
    q3_1_g64_dflash2_o_proj_turbo_t8,
    q4_1_lm_head_shortlist_turbo_t8,
)
from nanbeige_shortlist_argmax_t7 import q4_1_shortlist_argmax_t7  # noqa: E402
from nanbeige_shortlist_topk16_t7 import q4_1_shortlist_topk16_t7  # noqa: E402
from nanbeige_fused_cycle_kernel import (  # noqa: E402
    dflash2_accept_commit_gpu,
    embed_q4_1_lookup_t8,
    fused_dflash2_knorm_rope_ctx_dpos_t8,
    fused_dflash2_qknorm_rope_dpos_t8,
)
from nanbeige_lm_argmax_t8 import (  # noqa: E402
    q3_1_g64_lm_head_argmax_t8,
    q4_1_lm_head_argmax_t8,
)
from nanbeige_m8_turbo_down_qkv import (  # noqa: E402
    q3_1_g64_down_res_rmsnorm_q8_t8,
    q4_1_down_o_turbo_add_res_t8,
    q4_1_fused_qkv_turbo_t8,
    q4_1_o_proj_res_rmsnorm_q8_t8,
    rmsnorm_q8_1_from_ss_t8,
)
from nanbeige_wave14_down_fusion import q3_1_g64_down_v6_res_ss_t8  # noqa: E402
from nanbeige_kernels import (  # noqa: E402
    Q8_1_BLOCK_BYTES,
    advance_d_pos,
    embed_q4_1_lookup,
    quantize_x_q8_1,
    rmsnorm_bf16,
)
import nanbeige_m8_kernels as _m8_kernels_mod  # noqa: E402
from nanbeige_m8_kernels import (  # noqa: E402
    GQA6Int4VerifyM8Scratch,
    dflash2_candidate_select_greedy,
    dflash2_grouped_conv_add_res,
    dflash2_grouped_conv_q8,
    dflash2_noncausal_gqa6_attn_dctx,
    gqa6_int4_verify_m8_sparse_attn_dpos,
    q3_1_g64_dp4a_gemv_t8,
    q3_1_g64_fused_gate_up_swiglu_q8_1_t8,
    q3_1_g64_fused_qkv_t8,
    q3_1_g64_gemv_add_res_t8,
    q4_1_dp4a_gemv_t8,
    q4_1_fused_gate_up_swiglu_q8_1_t8,
    q4_1_fused_qkv_t8,
    q4_1_gemv_add_res_t8,
    quest_update_accepted_all_layers_dpos,
    rope_kv_int4_write_t8_dpos,
    topk16_bf16_rows7,
)
from nanbeige_wave4_kernels import (  # noqa: E402
    gqa6_int4_sparse_attn_q8_out_dpos,
    q3_1_g64_dp4a_gemv,
    q3_1_g64_fused_gate_up_swiglu_q8_1,
    q3_1_g64_fused_qkv_gemv,
    q3_1_g64_gemv_add_res,
    quest_page_select_fast_dpos,
    rmsnorm_q8_1_vec4,
    rope_kv_int4_write_quest_quant_q_dpos,
)
from quant_dflash2 import DEFAULT_DFLASH2_OUT  # noqa: E402


class NanbeigeDFlash2Engine:
    """Wave 6 `Nanbeige4.3-3B-Dflash2` (Block-8 Parallel Diffusion + `M=8` 1-Read Wave 5A, `EXACT=True`)."""

    def __init__(
        self,
        engine: Optional[NanbeigeEngine] = None,
        q4_ckpt_path: str = DEFAULT_Q4_CKPT_PATH,
        dflash2_ckpt_path: str = DEFAULT_DFLASH2_OUT,
        model_dir: str = DEFAULT_MODEL_DIR,
        max_ctx: int = 131072,
        max_draft_ctx: Optional[int] = None,
        quest_top_p: Optional[int] = None,
        use_wave5_max: bool = True,
        use_wave4_turbo: bool = True,
        use_c2f_drafter: bool = False,
        c2f_path: Optional[str] = None,
        c2f_top_c: int = 256,
        drafter_vocab_limit: Optional[int] = None,
        use_fused_shortlist_argmax: bool = False,
        use_fused_shortlist_topk16: bool = True,
        use_fused_lm_argmax: bool = True,
        use_tc_attn_m8: bool = False,
        use_dflash2_superfuse: bool = False,
        use_turbo_o_qkv: bool = False,
        use_wave14_down_fusion: bool = False,
        loop0_down_skip_thresh: float = 0.0,
        device: str = "cuda:0",
        verbose: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.verbose = bool(verbose)

        if engine is None:
            q_local = 6 if (quest_top_p is not None and quest_top_p <= 40) else None
            self.engine = NanbeigeEngine(
                q4_ckpt_path=q4_ckpt_path,
                c2f_path=None,
                model_dir=model_dir,
                max_ctx=max_ctx,
                share_quest_across_loops=True,
                use_c2f=False,
                quest_top_p=quest_top_p,
                quest_local_pages=q_local,
                use_wave5_max=use_wave5_max,
                use_wave4_turbo=use_wave4_turbo,
                device=device,
                verbose=verbose,
            )
        else:
            self.engine = engine

        self.device = self.engine.device
        dev = self.device
        eng = self.engine

        if max_draft_ctx is None:
            if eng.max_ctx >= 65536 and not getattr(eng, "use_wave5_max", use_wave5_max):
                max_draft_ctx = 1024
            elif eng.max_ctx >= 65536:
                max_draft_ctx = 2048
            else:
                max_draft_ctx = 4096
        self.max_draft_ctx = int(max_draft_ctx)

        # Load official DFlash2 5-layer Q4_1/Q3_1 drafter
        self.drafter = DFlash2Drafter.from_file(
            path=dflash2_ckpt_path,
            device=str(dev),
            max_draft_ctx=self.max_draft_ctx,
        )
        self.use_c2f_drafter = bool(use_c2f_drafter)
        self.c2f_top_c = int(c2f_top_c)
        if drafter_vocab_limit is not None:
            v_lim = int(drafter_vocab_limit)
            assert v_lim % 128 == 0 and 128 <= v_lim <= eng.vocab_size, (
                f"drafter_vocab_limit must be multiple of 128 in [128, {eng.vocab_size}], got {v_lim}"
            )
            self.drafter_vocab_limit: Optional[int] = v_lim if v_lim < eng.vocab_size else None
        else:
            self.drafter_vocab_limit = None
        self.use_fused_shortlist_argmax = bool(use_fused_shortlist_argmax)
        self.use_fused_shortlist_topk16 = bool(use_fused_shortlist_topk16)
        self.use_fused_lm_argmax = bool(use_fused_lm_argmax)
        self.use_tc_attn_m8 = bool(use_tc_attn_m8)
        self.use_dflash2_superfuse = bool(use_dflash2_superfuse)
        self.use_turbo_o_qkv = bool(use_turbo_o_qkv)
        self.use_wave14_down_fusion = bool(use_wave14_down_fusion)
        self.loop0_down_skip_thresh = float(loop0_down_skip_thresh)
        self._d_ss_down_m8 = torch.zeros((8,), device=dev, dtype=torch.float32)
        self.c2f_head: Optional[DFlash2C2FHead] = None
        if self.use_c2f_drafter and self.drafter_vocab_limit is None:
            self.c2f_head = DFlash2C2FHead(
                c2f_path=c2f_path or DEFAULT_C2F_PATH,
                top_c=self.c2f_top_c,
                device=str(dev),
            )
        self.block_size: int = self.drafter.block_size  # 8
        assert self.block_size == 8, f"Expected DFlash2 block_size=8, got {self.block_size}"
        self.target_layer_ids: Tuple[int, ...] = self.drafter.target_layer_ids  # (1, 10, 22, 32, 40)
        self._target_layer_slot: Dict[int, int] = {lid: idx for idx, lid in enumerate(self.target_layer_ids)}
        self.n_target_feats: int = len(self.target_layer_ids)  # 5

        H = eng.hidden_size       # 3072
        Q = eng.q_dim             # 6144
        I = eng.intermediate_size # 10752
        V = eng.vocab_size        # 166144
        B = self.block_size       # 8

        # Pre-allocate static M=8 Verification & Capture scratch buffers (~12 MiB total!)
        self._d_block_ids_8 = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._h_m8 = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._x_q8_3072_m8 = torch.empty((B, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._x_q8_6144_m8 = torch.empty((B, (Q // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._mlp_q8_m8 = torch.empty((B, (I // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._q_m8 = torch.empty((B, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._k_m8 = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._v_m8 = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._q_rot_m8 = torch.empty((B, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.float32)
        self._verify_attn_scratch = GQA6Int4VerifyM8Scratch(dev, n_head_q=eng.n_head_q, head_dim=eng.head_dim, n_splits=8)
        self._logits_m8 = torch.empty((B, V), device=dev, dtype=torch.bfloat16)
        self._argmax_m8 = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._cycle_out_16 = torch.zeros((2 * B,), device=dev, dtype=torch.int32)  # [block_ids_8, argmax_m8]
        self._target_feat_m8 = torch.empty((B, self.n_target_feats * H), device=dev, dtype=torch.bfloat16)

        # Pre-allocate static DFlash2 Block-8 fast drafting & Context-KV scratch (< 4 MiB!)
        self._d_df_ctx_len = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._df_ids_8 = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._df_h_8 = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._df_q_8 = torch.empty((B, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_k_8 = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_q_rot_8 = torch.empty((B, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_k_rot_8 = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_v_8 = torch.empty((B, eng.n_head_kv, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_attn_raw_8 = torch.empty((B, eng.n_head_q, eng.head_dim), device=dev, dtype=torch.bfloat16)
        self._df_attn_out_8 = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._df_mlp_out_8 = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._df_proj_fin_a = torch.empty((B, 2, self.drafter.num_groups), device=dev, dtype=torch.bfloat16)
        self._df_proj_fin_m = torch.empty((B, 2, self.drafter.num_groups), device=dev, dtype=torch.bfloat16)
        self._df_x_q8_3072_8 = torch.empty((B, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_x_q8_6144_8 = torch.empty((B, (Q // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_mlp_q8_8 = torch.empty((B, (I // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_x_q8_15360_8 = torch.empty((B, ((self.n_target_feats * H) // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._df_ctx_h_8 = torch.empty((B, H), device=dev, dtype=torch.bfloat16)
        self._df_ctx_k_8 = torch.empty((B, eng.kv_dim), device=dev, dtype=torch.bfloat16)
        self._df_ctx_v_8 = torch.empty((B, eng.kv_dim), device=dev, dtype=torch.bfloat16)
        self._df_ctx_k_5x8 = torch.empty(
            (self.drafter.num_layers, B, self.drafter.n_head_kv, self.drafter.head_dim),
            device=dev,
            dtype=torch.bfloat16,
        )
        self._df_ctx_v_5x8 = torch.empty(
            (self.drafter.num_layers, B, self.drafter.n_head_kv, self.drafter.head_dim),
            device=dev,
            dtype=torch.bfloat16,
        )
        self._df_logits_7 = torch.empty((B - 1, V), device=dev, dtype=torch.bfloat16)
        self._df_cand_ids_7 = torch.empty((B - 1, self.drafter.selector_top_k), device=dev, dtype=torch.int32)
        self._df_cand_vals_7 = torch.empty((B - 1, self.drafter.selector_top_k), device=dev, dtype=torch.float32)
        self._df_cand_ids_hi_7 = torch.empty((B - 1, self.drafter.selector_top_k), device=dev, dtype=torch.int32)
        self._df_cand_vals_hi_7 = torch.empty((B - 1, self.drafter.selector_top_k), device=dev, dtype=torch.float32)
        self._df_pred_h_7 = torch.empty((B - 1, H), device=dev, dtype=torch.bfloat16)

        # Single-step prefill feature capture buffer
        self._prefill_feat_1 = torch.empty((1, self.n_target_feats * H), device=dev, dtype=torch.bfloat16)

        # Pre-allocated CUDA events for optional profile_breakdown=True (zero per-cycle allocations!)
        self._ev_d0 = torch.cuda.Event(enable_timing=True)
        self._ev_d1 = torch.cuda.Event(enable_timing=True)
        self._ev_v1 = torch.cuda.Event(enable_timing=True)
        self._ev_c1 = torch.cuda.Event(enable_timing=True)

        # Pre-allocated static U=4/U=8 Single-Graph Zero-CPU-Round-Trip buffers (< 1 KB!)
        self.u_cycles: int = 4
        self.quest_cycle_stride: int = 1
        self.quest_stride_min_ctx: int = 1024
        self._d_u4_out_ring = torch.zeros((max(64, self.u_cycles * B),), device=dev, dtype=torch.int32)
        self._d_u4_out_count = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._d_u4_commit_meta = torch.zeros((3,), device=dev, dtype=torch.int32)

        # CUDAGraph handles (shared pool!)
        self._graph_pool = None
        self.graph_verify_m8: Optional[torch.cuda.CUDAGraph] = None
        self.graph_draft_block8: Optional[torch.cuda.CUDAGraph] = None
        self.graph_ctx_append_m8: Optional[torch.cuda.CUDAGraph] = None
        self.graph_spec_u4: Optional[torch.cuda.CUDAGraph] = None
        self.graph_spec_u4_strided: Optional[torch.cuda.CUDAGraph] = None
        self._graphs_captured = False
        self._u4_graph_captured = False

        if self.verbose:
            dt = time.perf_counter() - t0
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            vram_res_gib = torch.cuda.memory_reserved(dev) / (1024 ** 3)
            print(
                f"[NanbeigeDFlash2Engine] Ready in {dt:.2f}s | max_ctx={eng.max_ctx} | "
                f"max_draft_ctx={self.max_draft_ctx} | VRAM={vram_gib:.3f} GiB (res={vram_res_gib:.3f} GiB)",
                flush=True,
            )

    def reset_state(self) -> None:
        self.engine.reset_state()
        self.drafter.reset_state()
        self._d_df_ctx_len.zero_()

    # -------------------------------------------------------------------------
    # 1. `graph_verify_m8`: 1-Read M=8 Full 44-Layer Exact Wave 5A Verifier
    # -------------------------------------------------------------------------

    def _run_verify_m8_in_graph(self, skip_quest_select: bool = False) -> None:
        """1-Read M=8 Full 44-Layer Wave 5A Verification + 5-Layer Target Feature Capture (`CUDAGraph`-safe)."""
        eng = self.engine
        H = eng.hidden_size
        B = self.block_size  # 8

        # 1. Embed all 8 tokens into _h_m8 [8, 3072] (1-launch!)
        embed_q4_1_lookup_t8(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._d_block_ids_8, self._h_m8, K=H)

        # 2. Loop 0 (kv_l = 0..21) and Loop 1 (kv_l = 22..43)
        for loop_idx in range(eng.num_loops):
            kv_base = loop_idx * eng.num_layers
            for il in range(eng.num_layers):
                lw = eng.layers[il]
                kv_l = kv_base + il

                # Pre-Attention RMSNorm + Q8_1 for all 8 rows (1-pass from previous W_down d_ss when enabled!)
                has_prev_down_ss = self.use_wave14_down_fusion and (
                    (il > 0) or (loop_idx > 0 and eng.skip_loop_final_norm)
                )
                if has_prev_down_ss:
                    rmsnorm_q8_1_from_ss_t8(
                        self._h_m8, lw.input_layernorm, self._d_ss_down_m8, self._x_q8_3072_m8, eps=eng.eps
                    )
                else:
                    rmsnorm_q8_1_vec4(self._h_m8, lw.input_layernorm, self._x_q8_3072_m8, eps=eng.eps)

                # 1-Read T=8 Fused QKV GEMV
                if getattr(lw, "is_q3_attn", False):
                    q3_1_g64_fused_qkv_t8(
                        lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn,
                        lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn,
                        lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn,
                        self._x_q8_3072_m8,
                        self._q_m8, self._k_m8, self._v_m8,
                        q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=H,
                    )
                elif self.use_turbo_o_qkv:
                    q4_1_fused_qkv_turbo_t8(
                        lw.wq_q4, lw.wq_sc, lw.wq_mn,
                        lw.wk_q4, lw.wk_sc, lw.wk_mn,
                        lw.wv_q4, lw.wv_sc, lw.wv_mn,
                        self._x_q8_3072_m8,
                        self._q_m8, self._k_m8, self._v_m8,
                        q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=H,
                    )
                else:
                    q4_1_fused_qkv_t8(
                        lw.wq_q4, lw.wq_sc, lw.wq_mn,
                        lw.wk_q4, lw.wk_sc, lw.wk_mn,
                        lw.wv_q4, lw.wv_sc, lw.wv_mn,
                        self._x_q8_3072_m8,
                        self._q_m8, self._k_m8, self._v_m8,
                        q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=H,
                    )

                # 1-Launch T=8 RoPE + INT4 KV Write (update_quest=False: RED-TEAM CRITICAL #6 fix!
                # Quest super-page min/max bounds are updated ONLY post-acceptance for n_acc tokens!)
                if eng.share_quest_across_loops and loop_idx > 0:
                    pmin, pmax, psc = eng._dummy_pmin, eng._dummy_pmax, eng._dummy_psc
                else:
                    q_idx = il if eng.share_quest_across_loops else kv_l
                    pmin, pmax, psc = eng.k_pmin[q_idx], eng.k_pmax[q_idx], eng.k_psc[q_idx]

                rope_kv_int4_write_t8_dpos(
                    self._q_m8, self._k_m8, self._v_m8,
                    eng.rope_cos, eng.rope_sin,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    pmin, pmax, psc,
                    eng._d_pos, self._q_rot_m8,
                    update_quest=False,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                )

                # Quest Page Selection (Loop 0 only when share_quest_across_loops=True, using q_rot_m8[0] @ d_pos!)
                if eng.share_quest_across_loops:
                    sel_pages = eng._sel_pages_loop0[il]
                    d_n_pages = eng._d_n_pages_loop0[il]
                    if loop_idx == 0 and (not skip_quest_select):
                        quest_page_select_fast_dpos(
                            self._q_rot_m8[0], pmin, pmax, psc, eng._d_pos,
                            sel_pages, d_n_pages,
                            top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                            local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                        )
                else:
                    sel_pages = eng._sel_pages_tmp
                    d_n_pages = eng._d_n_pages_tmp
                    if not skip_quest_select:
                        quest_page_select_fast_dpos(
                            self._q_rot_m8[0], pmin, pmax, psc, eng._d_pos,
                            sel_pages, d_n_pages,
                            top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                            local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                        )

                # 8x Shared-KV Exact Causal Verification Attention -> direct BlockQ8_1 [8, 192*36]!
                _verify_attn_fn = (
                    gqa6_int4_verify_m8_tc_mma_dpos if self.use_tc_attn_m8 else gqa6_int4_verify_m8_sparse_attn_dpos
                )
                _verify_attn_fn(
                    self._q_rot_m8,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    sel_pages, d_n_pages, eng._d_pos,
                    self._x_q8_6144_m8, scratch_m8=self._verify_attn_scratch,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=8,
                )

                # 1-Read T=8 O_proj + Residual Add + Post-Attention RMSNorm + Q8_1
                if getattr(lw, "is_q3_attn", False) or getattr(lw, "is_q3_oproj", False):
                    if self.use_turbo_o_qkv:
                        q3_1_g64_down_res_rmsnorm_q8_t8(
                            lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn,
                            self._x_q8_6144_m8, self._h_m8, lw.post_attn_layernorm, self._x_q8_3072_m8,
                            N=H, K=eng.q_dim, eps=eng.eps,
                        )
                    else:
                        q3_1_g64_gemv_add_res_t8(
                            lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn,
                            self._x_q8_6144_m8, self._h_m8, N=H, K=eng.q_dim,
                        )
                        rmsnorm_q8_1_vec4(self._h_m8, lw.post_attn_layernorm, self._x_q8_3072_m8, eps=eng.eps)
                elif self.use_turbo_o_qkv:
                    q4_1_o_proj_res_rmsnorm_q8_t8(
                        lw.wo_q4, lw.wo_sc, lw.wo_mn,
                        self._x_q8_6144_m8, self._h_m8, lw.post_attn_layernorm, self._x_q8_3072_m8,
                        N=H, K=eng.q_dim, eps=eng.eps,
                    )
                else:
                    q4_1_gemv_add_res_t8(
                        lw.wo_q4, lw.wo_sc, lw.wo_mn,
                        self._x_q8_6144_m8, self._h_m8, N=H, K=eng.q_dim,
                    )
                    rmsnorm_q8_1_vec4(self._h_m8, lw.post_attn_layernorm, self._x_q8_3072_m8, eps=eng.eps)

                # 1-Read T=8 Fused Gate+Up+SwiGLU+Q8_1 + Down Proj + Residual Add (+ Wave 14 zero-fence d_ss!)
                need_next_down_ss = self.use_wave14_down_fusion and (
                    (il < eng.num_layers - 1) or (loop_idx < eng.num_loops - 1 and eng.skip_loop_final_norm)
                )
                d_ss_arg = self._d_ss_down_m8 if need_next_down_ss else None
                skip_t = self.loop0_down_skip_thresh if loop_idx == 0 else 0.0

                if getattr(lw, "is_q3_mlp", False):
                    q3_1_g64_fused_gate_up_swiglu_q8_1_t8(
                        lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn,
                        lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn,
                        self._x_q8_3072_m8, out_q8=self._mlp_q8_m8,
                        N=eng.intermediate_size, K=H,
                    )
                    if self.use_wave14_down_fusion:
                        q3_1_g64_down_v6_res_ss_t8(
                            lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn,
                            self._mlp_q8_m8, self._h_m8,
                            N=H, K=eng.intermediate_size, d_ss=d_ss_arg, skip_thresh=skip_t,
                        )
                    else:
                        q3_1_g64_gemv_add_res_t8(
                            lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn,
                            self._mlp_q8_m8, self._h_m8, N=H, K=eng.intermediate_size,
                        )
                else:
                    q4_1_fused_gate_up_swiglu_q8_1_t8(
                        lw.wg_q4, lw.wg_sc, lw.wg_mn,
                        lw.wu_q4, lw.wu_sc, lw.wu_mn,
                        self._x_q8_3072_m8, out_q8=self._mlp_q8_m8,
                        N=eng.intermediate_size, K=H,
                    )
                    if self.use_wave14_down_fusion:
                        q4_1_down_o_turbo_add_res_t8(
                            lw.wd_q4, lw.wd_sc, lw.wd_mn,
                            self._mlp_q8_m8, self._h_m8,
                            N=H, K=eng.intermediate_size, d_ss=d_ss_arg,
                        )
                    else:
                        q4_1_gemv_add_res_t8(
                            lw.wd_q4, lw.wd_sc, lw.wd_mn,
                            self._mlp_q8_m8, self._h_m8, N=H, K=eng.intermediate_size,
                        )

                # Capture 5 target layer hidden states for DFlash2 context KV!
                slot = self._target_layer_slot.get(kv_l, -1)
                if slot >= 0:
                    self._target_feat_m8[:, slot * H : (slot + 1) * H].copy_(self._h_m8)

            if (not eng.skip_loop_final_norm) or (loop_idx == eng.num_loops - 1):
                rmsnorm_bf16(self._h_m8, eng.final_norm_bf16, self._h_m8, eps=eng.eps)

        # 3. 1-Read T=8 Full Exact 166,144-Vocab LM Head -> _argmax_m8 [8]
        quantize_x_q8_1(self._h_m8, self._x_q8_3072_m8)
        if self.use_fused_lm_argmax:
            if getattr(eng, "is_q3_lm", False):
                q3_1_g64_lm_head_argmax_t8(
                    eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn,
                    self._x_q8_3072_m8, self._argmax_m8, N=eng.vocab_size, K=H,
                )
            else:
                q4_1_lm_head_argmax_t8(
                    eng.lm_q4, eng.lm_sc, eng.lm_mn,
                    self._x_q8_3072_m8, self._argmax_m8, N=eng.vocab_size, K=H,
                )
        else:
            if getattr(eng, "is_q3_lm", False):
                q3_1_g64_dp4a_gemv_t8(
                    eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn,
                    self._x_q8_3072_m8, self._logits_m8, N=eng.vocab_size, K=H,
                )
            else:
                q4_1_dp4a_gemv_t8(
                    eng.lm_q4, eng.lm_sc, eng.lm_mn,
                    self._x_q8_3072_m8, self._logits_m8, N=eng.vocab_size, K=H,
                )
            self._argmax_m8.copy_(torch.argmax(self._logits_m8, dim=-1))
        self._cycle_out_16[:B].copy_(self._d_block_ids_8)
        self._cycle_out_16[B:].copy_(self._argmax_m8)

    def _run_ctx_append_m8_in_graph(self) -> None:
        """100% CUDAGraph-safe M=8 DFlash2 context KV projection -> `_df_ctx_k_5x8` & `_df_ctx_v_5x8` (reads GPU `d_pos`!)."""
        eng = self.engine
        df = self.drafter
        B = self.block_size
        H = df.hidden_size
        D = df.head_dim
        n_kv = df.n_head_kv
        kv_dim = n_kv * D
        feat_dim = self.n_target_feats * H

        quantize_x_q8_1(self._target_feat_m8, self._df_x_q8_15360_8)
        q4_1_dp4a_gemv_t8(df.fc_q4, df.fc_sc, df.fc_mn, self._df_x_q8_15360_8, self._df_ctx_h_8, N=H, K=feat_dim)
        rmsnorm_bf16(self._df_ctx_h_8, df.hidden_norm, self._df_ctx_h_8, eps=df.eps)
        quantize_x_q8_1(self._df_ctx_h_8, self._df_x_q8_3072_8)

        for l, lw in enumerate(df.layers):
            if df.is_q3_layers:
                q3_1_g64_dp4a_gemv_t8(lw.wk_lo2, lw.wk_hi1, lw.wk_sc, lw.wk_mn, self._df_x_q8_3072_8, self._df_ctx_k_8, N=kv_dim, K=H)
            else:
                q4_1_dp4a_gemv_t8(lw.wk_q4, lw.wk_sc, lw.wk_mn, self._df_x_q8_3072_8, self._df_ctx_k_8, N=kv_dim, K=H)
            fused_dflash2_knorm_rope_ctx_dpos_t8(
                self._df_ctx_k_8.view(B, n_kv, D),
                lw.k_norm,
                eng.rope_cos,
                eng.rope_sin,
                eng._d_pos,
                self._df_ctx_k_5x8[l],
                eps=df.eps,
            )

            if df.is_q3_layers:
                q3_1_g64_dp4a_gemv_t8(lw.wv_lo2, lw.wv_hi1, lw.wv_sc, lw.wv_mn, self._df_x_q8_3072_8, self._df_ctx_v_8, N=kv_dim, K=H)
            else:
                q4_1_dp4a_gemv_t8(lw.wv_q4, lw.wv_sc, lw.wv_mn, self._df_x_q8_3072_8, self._df_ctx_v_8, N=kv_dim, K=H)
            self._df_ctx_v_5x8[l].copy_(self._df_ctx_v_8.view(B, n_kv, D))

    @torch.inference_mode()
    def capture_graphs(self) -> None:
        """Capture `graph_verify_m8`, `graph_draft_block8`, and `graph_ctx_append_m8` sharing `engine._graph_pool`."""
        t0 = time.perf_counter()
        dev = self.device
        eng = self.engine
        self.reset_state()
        self._d_block_ids_8.fill_(1)
        self._df_ids_8[0].fill_(1)
        self._df_ids_8[1:].fill_(self.drafter.mask_token_id)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                eng._d_pos.zero_()
                self._run_verify_m8_in_graph()
                self._run_draft_block8_in_graph()
                self._run_ctx_append_m8_in_graph()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        self._graph_pool = eng._graph_pool if eng._graph_pool is not None else torch.cuda.graph_pool_handle()

        eng._d_pos.zero_()
        self.graph_verify_m8 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_verify_m8, pool=self._graph_pool):
            self._run_verify_m8_in_graph()

        self.graph_draft_block8 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_draft_block8, pool=self._graph_pool):
            self._run_draft_block8_in_graph()

        self.graph_ctx_append_m8 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_ctx_append_m8, pool=self._graph_pool):
            self._run_ctx_append_m8_in_graph()

        torch.cuda.synchronize(dev)
        self._graphs_captured = True
        self.reset_state()

        if self.verbose:
            dt = time.perf_counter() - t0
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(
                f"[NanbeigeDFlash2Engine] Captured graph_verify_m8 + graph_draft_block8 + graph_ctx_append_m8 "
                f"in {dt:.2f}s | VRAM={vram_gib:.3f} GiB",
                flush=True,
            )

    def _run_spec_u4_in_graph(self, quest_cycle_stride: Optional[int] = None) -> None:
        """Single-Graph U-Cycle Unrolled `Draft -> Verify -> CtxAppend -> GPU Accept/Commit` (ZERO CPU syncs!)."""
        eng = self.engine
        df = self.drafter
        eos_id = int(eng.eos_token_id) if eng.eos_token_id is not None else -1
        q_stride = max(1, int(self.quest_cycle_stride if quest_cycle_stride is None else quest_cycle_stride))
        for u_idx in range(self.u_cycles):
            self._run_draft_block8_in_graph()
            self._run_verify_m8_in_graph(skip_quest_select=(u_idx % q_stride != 0))
            self._run_ctx_append_m8_in_graph()
            dflash2_accept_commit_gpu(
                self._d_block_ids_8,
                self._argmax_m8,
                eng._d_pos,
                self._d_df_ctx_len,
                self._df_ctx_k_5x8,
                self._df_ctx_v_5x8,
                df.draft_k,
                df.draft_v,
                self._df_ids_8,
                self._d_u4_out_ring,
                self._d_u4_out_count,
                self.max_draft_ctx,
                eos_id=eos_id,
                d_commit_meta=self._d_u4_commit_meta,
            )
            quest_update_accepted_all_layers_dpos(
                eng.k_int4, eng.k_sc, eng.k_pmin, eng.k_pmax, eng.k_psc,
                eng._d_pos, d_commit_meta=self._d_u4_commit_meta,
            )

    @torch.inference_mode()
    def capture_u4_graph(self, u_cycles: int = 4, quest_cycle_stride: int = 1) -> None:
        """Capture Single-Graph `U`-cycle zero-CPU-sync speculative graph sharing `self._graph_pool`.

        When `quest_cycle_stride > 1`, captures BOTH:
          - `graph_spec_u4` (`stride=1`, exact for short contexts `< 1024` where new tail pages are actively allocated!)
          - `graph_spec_u4_strided` (`stride=quest_cycle_stride`, for long contexts `>= 1024` up to `128K`!)
        Both share `self._graph_pool` (`0 MB` extra VRAM).
        """
        if not self._graphs_captured:
            self.capture_graphs()
        t0 = time.perf_counter()
        dev = self.device
        eng = self.engine
        self.u_cycles = int(u_cycles)
        self.quest_cycle_stride = max(1, int(quest_cycle_stride))
        req_ring = max(64, self.u_cycles * self.block_size)
        if self._d_u4_out_ring.numel() < req_ring:
            self._d_u4_out_ring = torch.zeros((req_ring,), device=dev, dtype=torch.int32)

        self.reset_state()
        self._df_ids_8[0].fill_(1)
        self._df_ids_8[1:].fill_(self.drafter.mask_token_id)
        self._d_df_ctx_len.zero_()
        self._d_u4_out_count.zero_()
        self._d_u4_commit_meta.zero_()

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                eng._d_pos.zero_()
                self._d_df_ctx_len.zero_()
                self._d_u4_out_count.zero_()
                self._d_u4_commit_meta.zero_()
                self._df_ids_8[0].fill_(1)
                self._run_spec_u4_in_graph(quest_cycle_stride=1)
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        eng._d_pos.zero_()
        self._d_df_ctx_len.zero_()
        self._d_u4_out_count.zero_()
        self._d_u4_commit_meta.zero_()
        self._df_ids_8[0].fill_(1)
        self.graph_spec_u4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_spec_u4, pool=self._graph_pool):
            self._run_spec_u4_in_graph(quest_cycle_stride=1)

        if self.quest_cycle_stride > 1:
            eng._d_pos.zero_()
            self._d_df_ctx_len.zero_()
            self._d_u4_out_count.zero_()
            self._d_u4_commit_meta.zero_()
            self._df_ids_8[0].fill_(1)
            self.graph_spec_u4_strided = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph_spec_u4_strided, pool=self._graph_pool):
                self._run_spec_u4_in_graph(quest_cycle_stride=self.quest_cycle_stride)
        else:
            self.graph_spec_u4_strided = None

        torch.cuda.synchronize(dev)
        self._u4_graph_captured = True
        self.reset_state()

        if self.verbose:
            dt = time.perf_counter() - t0
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(
                f"[NanbeigeDFlash2Engine] Captured graph_spec_u4 (U={self.u_cycles}, "
                f"q_stride={self.quest_cycle_stride} for ctx>={self.quest_stride_min_ctx}) "
                f"in {dt:.2f}s | VRAM={vram_gib:.3f} GiB",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # 2. Fast 1-Read M=8 Accelerated DFlash2 Context KV Append & Block-8 Draft
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def append_context_kv_fast(self, target_feat_bf16: torch.Tensor, start_pos: int) -> None:
        """Fast 1-Read `T=n_acc` (`n_acc <= 8`) DFlash2 context KV projection & append."""
        N = int(target_feat_bf16.shape[0])
        if N <= 0:
            return
        if N > self.block_size:
            # Prefill chunking in slices of 8 using fast 1-read T=8 kernels!
            for off in range(0, N, self.block_size):
                end = min(off + self.block_size, N)
                self.append_context_kv_fast(target_feat_bf16[off:end], start_pos + off)
            return

        df = self.drafter
        H = df.hidden_size
        feat_dim = self.n_target_feats * H  # 15360

        # 1. ctx_h = rms_norm(fc(target_feat_bf16), hidden_norm) via 1-Read T=N Q4_1 GEMV!
        x_q8_fc = self._df_x_q8_15360_8[:N]
        quantize_x_q8_1(target_feat_bf16.contiguous(), x_q8_fc)
        ctx_h = self._df_ctx_h_8[:N]
        q4_1_dp4a_gemv_t8(df.fc_q4, df.fc_sc, df.fc_mn, x_q8_fc, ctx_h, N=H, K=feat_dim)
        rmsnorm_bf16(ctx_h, df.hidden_norm, ctx_h, eps=df.eps)

        # Sliding-window management
        if df.ctx_len + N > df.max_draft_ctx:
            keep = df.max_draft_ctx - N
            df.draft_k[:, :keep].copy_(df.draft_k[:, df.ctx_len - keep : df.ctx_len].clone())
            df.draft_v[:, :keep].copy_(df.draft_v[:, df.ctx_len - keep : df.ctx_len].clone())
            df.ctx_len = keep

        w0 = df.ctx_len
        w1 = w0 + N
        x_q8_h = self._df_x_q8_3072_8[:N]
        quantize_x_q8_1(ctx_h, x_q8_h)
        k_buf = self._df_ctx_k_8[:N]
        v_buf = self._df_ctx_v_8[:N]

        # Zero-allocation NeoX RoPE cos/sin slice directly from engine precomputed tables!
        cos_n = self.engine.rope_cos[start_pos : start_pos + N].to(torch.bfloat16).unsqueeze(1)
        sin_n = self.engine.rope_sin[start_pos : start_pos + N].to(torch.bfloat16).unsqueeze(1)
        d2 = df.head_dim // 2

        for l, lw in enumerate(df.layers):
            if df.is_q3_layers:
                q3_1_g64_dp4a_gemv_t8(lw.wk_lo2, lw.wk_hi1, lw.wk_sc, lw.wk_mn, x_q8_h, k_buf, N=df.n_head_kv * df.head_dim, K=H)
            else:
                q4_1_dp4a_gemv_t8(lw.wk_q4, lw.wk_sc, lw.wk_mn, x_q8_h, k_buf, N=df.n_head_kv * df.head_dim, K=H)
            k = F.rms_norm(k_buf.view(N, df.n_head_kv, df.head_dim), (df.head_dim,), lw.k_norm, df.eps)
            k1, k2 = k[..., :d2], k[..., d2:]
            df.draft_k[l, w0:w1, :, :d2].copy_(k1 * cos_n - k2 * sin_n)
            df.draft_k[l, w0:w1, :, d2:].copy_(k1 * sin_n + k2 * cos_n)

            if df.is_q3_layers:
                q3_1_g64_dp4a_gemv_t8(lw.wv_lo2, lw.wv_hi1, lw.wv_sc, lw.wv_mn, x_q8_h, v_buf, N=df.n_head_kv * df.head_dim, K=H)
            else:
                q4_1_dp4a_gemv_t8(lw.wv_q4, lw.wv_sc, lw.wv_mn, x_q8_h, v_buf, N=df.n_head_kv * df.head_dim, K=H)
            df.draft_v[l, w0:w1].copy_(v_buf.view(N, df.n_head_kv, df.head_dim))

        df.ctx_len = w1

    def _run_draft_block8_in_graph(self) -> None:
        """100% GPU CUDAGraph-safe 5-layer Block-8 Diffusion Draft + T=7 LM Head + GPU CandidateSelector!"""
        eng = self.engine
        df = self.drafter
        B = self.block_size       # 8
        H = df.hidden_size        # 3072
        Q = eng.q_dim             # 6144
        I = df.intermediate_size  # 10752

        embed_q4_1_lookup_t8(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._df_ids_8, self._df_h_8, K=H)
        h = self._df_h_8

        for l, lw in enumerate(df.layers):
            res = h
            if self.use_dflash2_superfuse:
                fused_dflash2_rmsnorm_convproj_gconv_q8(
                    h, lw.input_layernorm, lw.attn_conv_proj, lw.attn_conv_base[0],
                    self._df_proj_fin_a, self._df_x_q8_3072_8, eps=df.eps,
                )
            else:
                h_in = F.rms_norm(h, (H,), lw.input_layernorm, df.eps)
                proj_a = F.linear(h_in, lw.attn_conv_proj).view(B, 2, 2, df.num_groups)
                dflash2_grouped_conv_q8(h_in, proj_a[:, 0].contiguous(), lw.attn_conv_base[0], self._df_x_q8_3072_8)

            if df.is_q3_layers:
                q3_1_g64_fused_qkv_t8(
                    lw.wq_lo2, lw.wq_hi1, lw.wq_sc, lw.wq_mn,
                    lw.wk_lo2, lw.wk_hi1, lw.wk_sc, lw.wk_mn,
                    lw.wv_lo2, lw.wv_hi1, lw.wv_sc, lw.wv_mn,
                    self._df_x_q8_3072_8,
                    self._df_q_8, self._df_k_8, self._df_v_8,
                    q_dim=Q, kv_dim=eng.kv_dim, K=H,
                )
            else:
                q4_1_fused_qkv_t8(
                    lw.wq_q4, lw.wq_sc, lw.wq_mn,
                    lw.wk_q4, lw.wk_sc, lw.wk_mn,
                    lw.wv_q4, lw.wv_sc, lw.wv_mn,
                    self._df_x_q8_3072_8,
                    self._df_q_8, self._df_k_8, self._df_v_8,
                    q_dim=Q, kv_dim=eng.kv_dim, K=H,
                )

            # 1-launch fused QK-RMSNorm + NeoX RoPE reading GPU eng._d_pos!
            fused_dflash2_qknorm_rope_dpos_t8(
                self._df_q_8, self._df_k_8,
                lw.q_norm, lw.k_norm,
                eng.rope_cos, eng.rope_sin, eng._d_pos,
                self._df_q_rot_8, self._df_k_rot_8,
                eps=df.eps,
            )

            # 0.23 ms CUDAGraph-safe non-causal GQA-6 attention reading ONLY 0..d_ctx_len-1 + 8 block tokens!
            dflash2_noncausal_gqa6_attn_dctx(
                self._df_q_rot_8, df.draft_k[l], df.draft_v[l], self._df_k_rot_8, self._df_v_8,
                self._d_df_ctx_len, self._df_attn_raw_8,
                n_head_q=df.n_head_q, n_head_kv=df.n_head_kv,
            )

            quantize_x_q8_1(self._df_attn_raw_8.view(B, Q), self._df_x_q8_6144_8)
            if df.is_q3_layers:
                if self.use_turbo_o_qkv:
                    q3_1_g64_dflash2_o_proj_turbo_t8(lw.wo_lo2, lw.wo_hi1, lw.wo_sc, lw.wo_mn, self._df_x_q8_6144_8, self._df_attn_out_8, N=H, K=Q)
                else:
                    q3_1_g64_dp4a_gemv_t8(lw.wo_lo2, lw.wo_hi1, lw.wo_sc, lw.wo_mn, self._df_x_q8_6144_8, self._df_attn_out_8, N=H, K=Q)
            else:
                q4_1_dp4a_gemv_t8(lw.wo_q4, lw.wo_sc, lw.wo_mn, self._df_x_q8_6144_8, self._df_attn_out_8, N=H, K=Q)

            proj_a_fin = self._df_proj_fin_a if self.use_dflash2_superfuse else proj_a[:, 1].contiguous()
            dflash2_grouped_conv_add_res(self._df_attn_out_8, proj_a_fin, lw.attn_conv_base[1], res, res)
            h = res

            res = h
            if self.use_dflash2_superfuse:
                fused_dflash2_rmsnorm_convproj_gconv_q8(
                    h, lw.post_attn_layernorm, lw.mlp_conv_proj, lw.mlp_conv_base[0],
                    self._df_proj_fin_m, self._df_x_q8_3072_8, eps=df.eps,
                )
            else:
                h_in = F.rms_norm(h, (H,), lw.post_attn_layernorm, df.eps)
                proj_m = F.linear(h_in, lw.mlp_conv_proj).view(B, 2, 2, df.num_groups)
                dflash2_grouped_conv_q8(h_in, proj_m[:, 0].contiguous(), lw.mlp_conv_base[0], self._df_x_q8_3072_8)

            if df.is_q3_layers:
                q3_1_g64_fused_gate_up_swiglu_q8_1_t8(
                    lw.wg_lo2, lw.wg_hi1, lw.wg_sc, lw.wg_mn,
                    lw.wu_lo2, lw.wu_hi1, lw.wu_sc, lw.wu_mn,
                    self._df_x_q8_3072_8, out_q8=self._df_mlp_q8_8,
                    N=I, K=H,
                )
                if self.use_turbo_o_qkv:
                    q3_1_g64_dflash2_o_proj_turbo_t8(lw.wd_lo2, lw.wd_hi1, lw.wd_sc, lw.wd_mn, self._df_mlp_q8_8, self._df_mlp_out_8, N=H, K=I)
                else:
                    q3_1_g64_dp4a_gemv_t8(lw.wd_lo2, lw.wd_hi1, lw.wd_sc, lw.wd_mn, self._df_mlp_q8_8, self._df_mlp_out_8, N=H, K=I)
            else:
                q4_1_fused_gate_up_swiglu_q8_1_t8(
                    lw.wg_q4, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    self._df_x_q8_3072_8, out_q8=self._df_mlp_q8_8,
                    N=I, K=H,
                )
                q4_1_dp4a_gemv_t8(lw.wd_q4, lw.wd_sc, lw.wd_mn, self._df_mlp_q8_8, self._df_mlp_out_8, N=H, K=I)

            proj_m_fin = self._df_proj_fin_m if self.use_dflash2_superfuse else proj_m[:, 1].contiguous()
            dflash2_grouped_conv_add_res(self._df_mlp_out_8, proj_m_fin, lw.mlp_conv_base[1], res, res)
            h = res

        rmsnorm_bf16(h, df.final_norm, h, eps=df.eps)
        self._df_pred_h_7.copy_(h[1:B])

        if (
            self.use_fused_shortlist_argmax
            and self.drafter_vocab_limit is not None
            and self.drafter_vocab_limit <= 151552
            and (not getattr(eng, "is_q3_lm", False))
        ):
            # Round 19 Grand Finale: 2-launch fused 2-Slice Shortlist Q4_1 + online FP32 argmax
            # (ZERO BF16 logit HBM writes, skips topk16 + merge + CandidateSelector -> -0.4-0.6 ms/cycle!)
            x_q8_7 = self._df_x_q8_3072_8[: B - 1]
            quantize_x_q8_1(self._df_pred_h_7, x_q8_7)
            q4_1_shortlist_argmax_t7(
                eng.lm_q4, eng.lm_sc, eng.lm_mn, x_q8_7, self._d_block_ids_8,
                N_lo=int(self.drafter_vocab_limit), hi_off=151552, N_hi=2048, K=H,
                anchor_tok_dev=self._df_ids_8[:1],
            )
            return

        if (
            self.use_fused_shortlist_topk16
            and self.drafter_vocab_limit is not None
            and self.drafter_vocab_limit <= 47104
            and (not getattr(eng, "is_q3_lm", False))
        ):
            # Round 20 Grand Finale: 2-launch fused 2-Slice Shortlist Q4_1 + online Top-16
            # (ZERO BF16 logit HBM writes, preserves 100% of CandidateSelector tau = 6.70!)
            x_q8_7 = self._df_x_q8_3072_8[: B - 1]
            quantize_x_q8_1(self._df_pred_h_7, x_q8_7)
            cand_ids, vals = q4_1_shortlist_topk16_t7(
                eng.lm_q4, eng.lm_sc, eng.lm_mn, x_q8_7,
                self._df_cand_ids_7, self._df_cand_vals_7,
                N_lo=int(self.drafter_vocab_limit), hi_off=151552, N_hi=2048, K=H,
            )
        elif self.drafter_vocab_limit is not None and self.drafter_vocab_limit < eng.vocab_size:
            # 2-Slice Zero-VRAM BPE Shortlist: [0..N_lo) U [151552..153600) (Nanbeige ASCII/punct/digit bank!)
            N_lo = int(self.drafter_vocab_limit)
            HI_OFF = 151552
            N_hi = 2048
            x_q8_7 = self._df_x_q8_3072_8[: B - 1]
            quantize_x_q8_1(self._df_pred_h_7, x_q8_7)
            logits_lo = self._df_logits_7.view(-1)[: (B - 1) * N_lo].view(B - 1, N_lo)
            if N_lo <= HI_OFF and (HI_OFF + N_hi) <= eng.vocab_size:
                logits_hi = self._df_logits_7.view(-1)[(B - 1) * N_lo : (B - 1) * (N_lo + N_hi)].view(B - 1, N_hi)
                if getattr(eng, "is_q3_lm", False):
                    q3_1_g64_dp4a_gemv_t8(eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn, x_q8_7, logits_lo, N=N_lo, K=H)
                    q3_1_g64_dp4a_gemv_t8(
                        eng.lm_lo2[HI_OFF:], eng.lm_hi1[HI_OFF:], eng.lm_q3_sc[HI_OFF:], eng.lm_q3_mn[HI_OFF:],
                        x_q8_7, logits_hi, N=N_hi, K=H,
                    )
                else:
                    _sl_fn = q4_1_lm_head_shortlist_turbo_t8 if self.use_turbo_o_qkv else q4_1_dp4a_gemv_t8
                    _sl_fn(eng.lm_q4, eng.lm_sc, eng.lm_mn, x_q8_7, logits_lo, N=N_lo, K=H)
                    _sl_fn(
                        eng.lm_q4[HI_OFF:], eng.lm_sc[HI_OFF:], eng.lm_mn[HI_OFF:],
                        x_q8_7, logits_hi, N=N_hi, K=H,
                    )
                ids_lo, vals_lo = topk16_bf16_rows7(logits_lo, self._df_cand_ids_7, self._df_cand_vals_7)
                ids_hi, vals_hi = topk16_bf16_rows7(logits_hi, self._df_cand_ids_hi_7, self._df_cand_vals_hi_7)
                both_vals = torch.cat([vals_lo, vals_hi], dim=-1)
                both_ids = torch.cat([ids_lo, ids_hi + HI_OFF], dim=-1)
                vals, top_idx = torch.topk(both_vals, k=df.selector_top_k, dim=-1)
                cand_ids = torch.gather(both_ids, 1, top_idx)
            else:
                if getattr(eng, "is_q3_lm", False):
                    q3_1_g64_dp4a_gemv_t8(eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn, x_q8_7, logits_lo, N=N_lo, K=H)
                else:
                    q4_1_dp4a_gemv_t8(eng.lm_q4, eng.lm_sc, eng.lm_mn, x_q8_7, logits_lo, N=N_lo, K=H)
                cand_ids, vals = topk16_bf16_rows7(logits_lo, self._df_cand_ids_7, self._df_cand_vals_7)
        elif self.c2f_head is not None:
            if getattr(eng, "is_q3_lm", False):
                lm_weights = (eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn)
            else:
                lm_weights = (eng.lm_q4, eng.lm_sc, eng.lm_mn)
            cand_ids, vals = self.c2f_head.c2f_lm_head_topk16_t7(
                self._df_pred_h_7, lm_weights, top_c=self.c2f_top_c
            )
        else:
            x_q8_7 = self._df_x_q8_3072_8[: B - 1]
            quantize_x_q8_1(self._df_pred_h_7, x_q8_7)
            if getattr(eng, "is_q3_lm", False):
                q3_1_g64_dp4a_gemv_t8(
                    eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn,
                    x_q8_7, self._df_logits_7, N=eng.vocab_size, K=H,
                )
            else:
                q4_1_dp4a_gemv_t8(
                    eng.lm_q4, eng.lm_sc, eng.lm_mn,
                    x_q8_7, self._df_logits_7, N=eng.vocab_size, K=H,
                )
            cand_ids, vals = topk16_bf16_rows7(self._df_logits_7, self._df_cand_ids_7, self._df_cand_vals_7)

        # 100% GPU CandidateSelector writing [anchor, d0..d6] straight into _d_block_ids_8!
        pred_h_sel = F.linear(self._df_pred_h_7, df.sel_hidden_proj).float()
        dflash2_candidate_select_greedy(
            self._df_ids_8[:1],
            pred_h_sel,
            cand_ids,
            vals,
            df.pred_cb_i8,
            df.pred_cb_sc,
            df.succ_cb_i8,
            df.succ_cb_sc,
            self._d_block_ids_8,
        )

    @torch.inference_mode()
    def draft_block8_gpu(self, anchor_tok: int, pos: Optional[int] = None) -> None:
        """Zero-CPU-sync CUDAGraph Block-8 Draft: writes `[anchor, d0..d6]` straight into `self._d_block_ids_8`!"""
        eng = self.engine
        self._df_ids_8[0].fill_(int(anchor_tok))
        self._d_df_ctx_len.fill_(int(self.drafter.ctx_len))
        if pos is not None and int(pos) != eng.cur_pos:
            eng._d_pos.fill_(int(pos))
        self.graph_draft_block8.replay()

    @torch.inference_mode()
    def draft_block8_fast(self, anchor_tok: int, pos: int) -> List[int]:
        """Convenience wrapper returning 7 draft IDs on CPU (calls zero-sync `draft_block8_gpu`)."""
        self.draft_block8_gpu(anchor_tok, pos)
        return self._d_block_ids_8[1:].tolist()

    # -------------------------------------------------------------------------
    # 3. Single-Token Target Prefill Step with 5-Layer Feature Capture
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def _prefill_step_capture_5layers(self, tok_id: int) -> Tuple[int, torch.Tensor]:
        """Run 1 exact Wave 5A target prefill step capturing concatenated 5-layer hidden `[1, 15360]`."""
        eng = self.engine
        H = eng.hidden_size
        eng._d_tok_id.fill_(int(tok_id))
        embed_q4_1_lookup(eng.emb_q4, eng.emb_sc, eng.emb_mn, eng._d_tok_id, eng._h, K=H)

        for loop_idx in range(eng.num_loops):
            kv_base = loop_idx * eng.num_layers
            for il in range(eng.num_layers):
                lw = eng.layers[il]
                kv_l = kv_base + il

                rmsnorm_q8_1_vec4(eng._h, lw.input_layernorm, out_q8=eng._x_q8_3072, eps=eng.eps)
                if getattr(lw, "is_q3_attn", False):
                    q3_1_g64_fused_qkv_gemv(
                        lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn,
                        lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn,
                        lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn,
                        eng._x_q8_3072, eng._q_bf16, eng._k_bf16, eng._v_bf16,
                        q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=H,
                    )
                else:
                    from nanbeige_kernels import q4_1_fused_qkv_gemv
                    q4_1_fused_qkv_gemv(
                        lw.wq_q4, lw.wq_sc, lw.wq_mn,
                        lw.wk_q4, lw.wk_sc, lw.wk_mn,
                        lw.wv_q4, lw.wv_sc, lw.wv_mn,
                        eng._x_q8_3072, eng._q_bf16, eng._k_bf16, eng._v_bf16,
                        q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=H,
                    )

                if eng.share_quest_across_loops and loop_idx > 0:
                    pmin, pmax, psc = eng._dummy_pmin, eng._dummy_pmax, eng._dummy_psc
                else:
                    q_idx = il if eng.share_quest_across_loops else kv_l
                    pmin, pmax, psc = eng.k_pmin[q_idx], eng.k_pmax[q_idx], eng.k_psc[q_idx]

                rope_kv_int4_write_quest_quant_q_dpos(
                    eng._q_bf16, eng._k_bf16, eng._v_bf16,
                    eng.rope_cos, eng.rope_sin,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    pmin, pmax, psc, eng._d_pos, eng._q_rot, eng._attn_scratch,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                )
                if eng.share_quest_across_loops:
                    sel_pages, d_n_pages = eng._sel_pages_loop0[il], eng._d_n_pages_loop0[il]
                    if loop_idx == 0:
                        quest_page_select_fast_dpos(
                            eng._q_rot, pmin, pmax, psc, eng._d_pos, sel_pages, d_n_pages,
                            top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                            local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                        )
                else:
                    sel_pages, d_n_pages = eng._sel_pages_tmp, eng._d_n_pages_tmp
                    quest_page_select_fast_dpos(
                        eng._q_rot, pmin, pmax, psc, eng._d_pos, sel_pages, d_n_pages,
                        top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                        local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                    )

                gqa6_int4_sparse_attn_q8_out_dpos(
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    sel_pages, d_n_pages, eng._d_pos, eng._x_q8_6144, scratch=eng._attn_scratch,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=16,
                )
                if getattr(lw, "is_q3_attn", False) or getattr(lw, "is_q3_oproj", False):
                    q3_1_g64_gemv_add_res(lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn, eng._x_q8_6144, eng._h, N=H, K=eng.q_dim)
                else:
                    from nanbeige_kernels import q4_1_gemv_add_res
                    q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, eng._x_q8_6144, eng._h, N=H, K=eng.q_dim)

                rmsnorm_q8_1_vec4(eng._h, lw.post_attn_layernorm, out_q8=eng._x_q8_3072, eps=eng.eps)
                if getattr(lw, "is_q3_mlp", False):
                    q3_1_g64_fused_gate_up_swiglu_q8_1(
                        lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn,
                        lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn,
                        eng._x_q8_3072, out_q8_10752=eng._mlp_q8, N=eng.intermediate_size, K=H,
                    )
                    q3_1_g64_gemv_add_res(lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn, eng._mlp_q8, eng._h, N=H, K=eng.intermediate_size)
                else:
                    from nanbeige_kernels import q4_1_fused_gate_up_swiglu_q8_1, q4_1_gemv_add_res
                    q4_1_fused_gate_up_swiglu_q8_1(
                        lw.wg_q4, lw.wg_sc, lw.wg_mn, lw.wu_q4, lw.wu_sc, lw.wu_mn,
                        eng._x_q8_3072, out_q8_10752=eng._mlp_q8, N=eng.intermediate_size, K=H,
                    )
                    q4_1_gemv_add_res(lw.wd_q4, lw.wd_sc, lw.wd_mn, eng._mlp_q8, eng._h, N=H, K=eng.intermediate_size)

                slot = self._target_layer_slot.get(kv_l, -1)
                if slot >= 0:
                    self._prefill_feat_1[0, slot * H : (slot + 1) * H].copy_(eng._h)

            if (not eng.skip_loop_final_norm) or (loop_idx == eng.num_loops - 1):
                rmsnorm_bf16(eng._h, eng.final_norm_bf16, eng._h, eps=eng.eps)

        quantize_x_q8_1(eng._h, eng._x_q8_3072)
        if getattr(eng, "is_q3_lm", False):
            q3_1_g64_dp4a_gemv(eng.lm_lo2, eng.lm_hi1, eng.lm_q3_sc, eng.lm_q3_mn, eng._x_q8_3072, eng._logits_bf16, N=eng.vocab_size, K=H)
        else:
            from nanbeige_kernels import q4_1_dp4a_gemv
            q4_1_dp4a_gemv(eng.lm_q4, eng.lm_sc, eng.lm_mn, eng._x_q8_3072, eng._logits_bf16, N=eng.vocab_size, K=H)

        next_tok = int(torch.argmax(eng._logits_bf16, dim=0).item())
        advance_d_pos(eng._d_pos)
        eng.cur_pos += 1
        return next_tok, self._prefill_feat_1.clone()

    # -------------------------------------------------------------------------
    # 3B. Exact Non-Speculative Greedy Target Decoding (for Real Exactness Audit)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def generate_greedy_exact(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        prompt_ids: Optional[Sequence[int]] = None,
        stop_on_eos: bool = True,
    ) -> Dict[str, Any]:
        """Non-speculative 1-token-at-a-time greedy decoding using the exact target verifier (m=0).

        Used as the ground-truth target reference for real token-by-token `exact_match` verification
        of `DFlash2` (`generate_dflash2` / `generate_dflash2_u4`).
        """
        eng = self.engine
        ids = list(prompt_ids) if prompt_ids is not None else eng.format_prompt(prompt_text)
        if not ids:
            ids = [eng.eos_token_id]

        self.reset_state()
        t_pf0 = time.perf_counter()
        tok = int(ids[-1])
        for tid in ids:
            tok, _ = self._prefill_step_capture_5layers(int(tid))
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        gen_ids: List[int] = [int(tok)]
        t_dec0 = time.perf_counter()
        while len(gen_ids) < max_new_tokens:
            if stop_on_eos and gen_ids[-1] == eng.eos_token_id:
                break
            if eng.cur_pos + self.block_size >= eng.max_ctx:
                break
            self._d_block_ids_8.fill_(int(gen_ids[-1]))
            self._run_verify_m8_in_graph(skip_quest_select=False)
            nxt = int(self._argmax_m8[0].item())
            eng.cur_pos += 1
            eng._d_pos.fill_(eng.cur_pos)
            quest_update_accepted_all_layers_dpos(
                eng.k_int4, eng.k_sc, eng.k_pmin, eng.k_pmax, eng.k_psc,
                eng._d_pos, d_commit_meta=None, host_n_acc=1,
            )
            gen_ids.append(nxt)
        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0

        gen_ids = gen_ids[:max_new_tokens]
        n_dec = max(1, len(gen_ids) - 1)
        return {
            "prompt": prompt_text,
            "generated_text": eng.tokenizer.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(ids),
            "generated_tokens": len(gen_ids),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(n_dec / max(decode_s, 1e-9), 2),
            "ms_tok": round((decode_s * 1000.0) / n_dec, 2),
        }

    # -------------------------------------------------------------------------
    # 4. Lossless `EXACT=True` Generation Loop (`generate_dflash2`)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def generate_dflash2(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        prompt_ids: Optional[Sequence[int]] = None,
        stop_on_eos: bool = True,
        profile_breakdown: bool = False,
    ) -> Dict[str, Any]:
        """100% Exact (`EXACT=True`) Block-8 DFlash2 + `M=8` 1-Read Wave 5A generation."""
        eng = self.engine
        df = self.drafter
        if not self._graphs_captured:
            self.capture_graphs()

        ids = list(prompt_ids) if prompt_ids is not None else eng.format_prompt(prompt_text)
        if not ids:
            ids = [eng.eos_token_id]

        self.reset_state()
        t_pf0 = time.perf_counter()

        # Prefill prompt capturing 5-layer target hidden states -> append to DFlash2 context KV!
        feats_list: List[torch.Tensor] = []
        anchor_tok = int(ids[-1])
        for tid in ids:
            anchor_tok, feat1 = self._prefill_step_capture_5layers(int(tid))
            feats_list.append(feat1)
        prompt_feats = torch.cat(feats_list, dim=0)  # [prompt_len, 15360]
        self.append_context_kv_fast(prompt_feats, start_pos=0)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        gen_ids: List[int] = [anchor_tok]
        cycles = 0
        total_emitted_spec = 0
        t_draft_total = 0.0
        t_verify_total = 0.0
        t_ctx_total = 0.0

        t_dec0 = time.perf_counter()
        while len(gen_ids) < max_new_tokens:
            if stop_on_eos and gen_ids[-1] == eng.eos_token_id:
                break
            if eng.cur_pos + self.block_size >= eng.max_ctx:
                break

            pos_start = eng.cur_pos

            # (a) 100% GPU Zero-Sync Block-8 Draft -> (b) M=8 Verify -> (c) M=8 Ctx KV Projection!
            if profile_breakdown:
                self._ev_d0.record()
                self.draft_block8_gpu(anchor_tok, pos_start)
                self._ev_d1.record()
                self.graph_verify_m8.replay()
                self._ev_v1.record()
                self.graph_ctx_append_m8.replay()
                self._ev_c1.record()
            else:
                self.draft_block8_gpu(anchor_tok, pos_start)
                self.graph_verify_m8.replay()
                self.graph_ctx_append_m8.replay()

            # ONE single 16-int GPU->CPU read for [block_ids_8, argmax_m8]!
            out_16 = self._cycle_out_16.tolist()
            draft_7 = out_16[1 : self.block_size]
            argmax_8 = out_16[self.block_size :]

            if profile_breakdown:
                self._ev_c1.synchronize()
                t_draft_total += self._ev_d0.elapsed_time(self._ev_d1) / 1000.0
                t_verify_total += self._ev_d1.elapsed_time(self._ev_v1) / 1000.0
                t_ctx_total += self._ev_v1.elapsed_time(self._ev_c1) / 1000.0

            # Exact Rejection Sampling (`EXACT=True`: accept m drafts + 1 bonus token -> n_acc in 1..8)
            emitted: List[int] = []
            for m in range(self.block_size - 1):
                t_m = int(argmax_8[m])
                emitted.append(t_m)
                if t_m != int(draft_7[m]):
                    break
            else:
                emitted.append(int(argmax_8[self.block_size - 1]))

            n_acc = len(emitted)  # 1..8
            cycles += 1
            total_emitted_spec += n_acc

            eng.cur_pos = pos_start + n_acc
            eng._d_pos.fill_(eng.cur_pos)
            quest_update_accepted_all_layers_dpos(
                eng.k_int4, eng.k_sc, eng.k_pmin, eng.k_pmax, eng.k_psc,
                eng._d_pos, d_commit_meta=None, host_n_acc=n_acc,
            )

            # Commit accepted `n_acc` slices from pre-projected `_df_ctx_k_5x8` / `_df_ctx_v_5x8` (2 tiny copies!)
            if df.ctx_len + n_acc > df.max_draft_ctx:
                keep = df.max_draft_ctx - n_acc
                df.draft_k[:, :keep].copy_(df.draft_k[:, df.ctx_len - keep : df.ctx_len].clone())
                df.draft_v[:, :keep].copy_(df.draft_v[:, df.ctx_len - keep : df.ctx_len].clone())
                df.ctx_len = keep
            w0 = df.ctx_len
            w1 = w0 + n_acc
            df.draft_k[:, w0:w1].copy_(self._df_ctx_k_5x8[:, :n_acc])
            df.draft_v[:, w0:w1].copy_(self._df_ctx_v_5x8[:, :n_acc])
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

        return {
            "prompt": prompt_text,
            "generated_text": eng.tokenizer.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(ids),
            "generated_tokens": len(gen_ids),
            "cycles": cycles,
            "tau": round(tau, 3),
            "ms_draft": round((t_draft_total * 1000.0) / max(1, cycles), 2) if profile_breakdown else None,
            "ms_verify_m8": round((t_verify_total * 1000.0) / max(1, cycles), 2) if profile_breakdown else None,
            "ms_ctx": round((t_ctx_total * 1000.0) / max(1, cycles), 2) if profile_breakdown else None,
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
        }

    @torch.inference_mode()
    def bench_context_latencies(
        self,
        target_ctx: int,
        tau_avg: float = 3.5,
        warmup_iters: int = 3,
        bench_iters: int = 16,
    ) -> Dict[str, Any]:
        """Measure exact `ms_draft`, `ms_ctx`, and `ms_verify_m8` at `target_ctx` (up to `128K`!)."""
        eng = self.engine
        if not self._graphs_captured:
            self.capture_graphs()

        ctx_eff = min(target_ctx, eng.max_ctx - 64)
        eng.seed_kv_context(ctx_eff)
        # Seed DFlash2 context KV window up to min(ctx_eff, max_draft_ctx - 8)
        df = self.drafter
        df.ctx_len = min(ctx_eff, df.max_draft_ctx - 8)
        df.draft_k[:, : df.ctx_len].normal_(0.0, 0.05)
        df.draft_v[:, : df.ctx_len].normal_(0.0, 0.05)
        self._d_block_ids_8.fill_(1)
        self._target_feat_m8.normal_(0.0, 0.05)
        torch.cuda.synchronize(self.device)

        # 1. Measure DFlash2 Block-8 Draft latency (100% GPU CUDAGraph!)
        for _ in range(warmup_iters):
            self.draft_block8_gpu(1, ctx_eff)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            self.draft_block8_gpu(1, ctx_eff)
        torch.cuda.synchronize(self.device)
        ms_draft = (time.perf_counter() - t0) * 1000.0 / bench_iters

        # 2. Measure 1-Read M=8 Wave 5A Verification latency
        for _ in range(warmup_iters):
            self.graph_verify_m8.replay()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            self.graph_verify_m8.replay()
        torch.cuda.synchronize(self.device)
        ms_verify = (time.perf_counter() - t0) * 1000.0 / bench_iters

        # 3. Measure CUDAGraph Context KV projection + slice commit latency
        n_acc_bench = max(1, min(self.block_size, int(round(tau_avg))))
        w0 = min(ctx_eff, df.max_draft_ctx - 16)
        w1 = w0 + n_acc_bench
        for _ in range(warmup_iters):
            self.graph_ctx_append_m8.replay()
            df.draft_k[:, w0:w1].copy_(self._df_ctx_k_5x8[:, :n_acc_bench])
            df.draft_v[:, w0:w1].copy_(self._df_ctx_v_5x8[:, :n_acc_bench])
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            self.graph_ctx_append_m8.replay()
            df.draft_k[:, w0:w1].copy_(self._df_ctx_k_5x8[:, :n_acc_bench])
            df.draft_v[:, w0:w1].copy_(self._df_ctx_v_5x8[:, :n_acc_bench])
        torch.cuda.synchronize(self.device)
        ms_ctx = (time.perf_counter() - t0) * 1000.0 / bench_iters

        ms_cycle = ms_draft + ms_verify + ms_ctx
        tok_s_eff = (tau_avg * 1000.0) / max(ms_cycle, 1e-9)
        ms_tok_eff = ms_cycle / max(tau_avg, 1e-9)
        vram_gib = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        return {
            "ctx": int(target_ctx),
            "ms_draft": round(ms_draft, 2),
            "ms_verify_m8": round(ms_verify, 2),
            "ms_ctx": round(ms_ctx, 2),
            "ms_cycle": round(ms_cycle, 2),
            "tau_avg": round(tau_avg, 3),
            "ms_tok_effective": round(ms_tok_eff, 2),
            "tok_s_effective": round(tok_s_eff, 2),
            "vram_gib": round(vram_gib, 3),
        }

    # -------------------------------------------------------------------------
    # 5. Wave 7: Single-Graph `U = 4` Zero-CPU-Round-Trip Generation & Sweep
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def generate_dflash2_u4(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        prompt_ids: Optional[Sequence[int]] = None,
        stop_on_eos: bool = True,
        u_cycles: int = 4,
        quest_cycle_stride: Optional[int] = None,
    ) -> Dict[str, Any]:
        """100% Exact (`EXACT=True`) Single-Graph `U=4/8` Zero-CPU-Round-Trip DFlash2 generation."""
        eng = self.engine
        df = self.drafter
        q_str = self.quest_cycle_stride if quest_cycle_stride is None else max(1, int(quest_cycle_stride))
        if (not self._u4_graph_captured) or (self.u_cycles != int(u_cycles)) or (self.quest_cycle_stride != q_str):
            self.capture_u4_graph(u_cycles=u_cycles, quest_cycle_stride=q_str)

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

        self._df_ids_8[0].fill_(int(anchor_tok))
        self._d_df_ctx_len.fill_(int(df.ctx_len))

        gen_ids: List[int] = [anchor_tok]
        cycles = 0
        total_emitted_spec = 0
        u_max_toks = self.u_cycles * self.block_size  # 32

        t_dec0 = time.perf_counter()
        while len(gen_ids) < max_new_tokens:
            if stop_on_eos and gen_ids[-1] == eng.eos_token_id:
                break
            if eng.cur_pos + self.block_size >= eng.max_ctx:
                break

            remaining = max_new_tokens - len(gen_ids)
            if (
                remaining >= self.u_cycles * 3
                and (eng.cur_pos + u_max_toks < eng.max_ctx)
                and (u_max_toks <= int(self._d_u4_out_ring.numel()))
            ):
                if df.ctx_len + u_max_toks > df.max_draft_ctx:
                    keep = df.max_draft_ctx - u_max_toks
                    df.draft_k[:, :keep].copy_(df.draft_k[:, df.ctx_len - keep : df.ctx_len].clone())
                    df.draft_v[:, :keep].copy_(df.draft_v[:, df.ctx_len - keep : df.ctx_len].clone())
                    df.ctx_len = keep
                    self._d_df_ctx_len.fill_(keep)

                self._d_u4_out_count.zero_()
                self._d_u4_commit_meta.zero_()
                use_strided = (
                    self.quest_cycle_stride > 1
                    and self.graph_spec_u4_strided is not None
                    and eng.cur_pos >= self.quest_stride_min_ctx
                )
                (self.graph_spec_u4_strided if use_strided else self.graph_spec_u4).replay()

                # ONE single GPU->CPU sync for all U=4 cycles (~12-20 exact tokens!)
                n_emitted = int(self._d_u4_out_count.item())
                emitted = self._d_u4_out_ring[:n_emitted].tolist()
                cycles += self.u_cycles
                total_emitted_spec += n_emitted
                eng.cur_pos += n_emitted
                df.ctx_len = min(df.max_draft_ctx, df.ctx_len + n_emitted)
            else:
                # Tail < 12 tokens: single cycle so we never waste 3 extra cycles of overshoot!
                pos_start = eng.cur_pos
                self.draft_block8_gpu(anchor_tok, pos_start)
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

                n_acc = len(emitted)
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
                df.draft_k[:, w0:w1].copy_(self._df_ctx_k_5x8[:, :n_acc])
                df.draft_v[:, w0:w1].copy_(self._df_ctx_v_5x8[:, :n_acc])
                df.ctx_len = w1
                self._d_df_ctx_len.fill_(df.ctx_len)

            stopped = False
            for tok in emitted:
                gen_ids.append(int(tok))
                if len(gen_ids) >= max_new_tokens or (stop_on_eos and int(tok) == eng.eos_token_id):
                    stopped = True
                    break
            anchor_tok = int(emitted[-1])
            if stopped:
                break

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0

        gen_ids = gen_ids[:max_new_tokens]
        spec_tokens = max(1, len(gen_ids) - 1)
        tau = total_emitted_spec / max(1, cycles)
        tok_s = spec_tokens / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / spec_tokens

        return {
            "prompt": prompt_text,
            "generated_text": eng.tokenizer.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(ids),
            "generated_tokens": len(gen_ids),
            "cycles": cycles,
            "u_cycles": self.u_cycles,
            "tau": round(tau, 3),
            "ms_draft": None,
            "ms_verify_m8": None,
            "ms_ctx": None,
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
        }

    @torch.inference_mode()
    def bench_context_latencies_u4(
        self,
        target_ctx: int,
        tau_avg: float = 3.5,
        warmup_iters: int = 2,
        bench_iters: int = 8,
        u_cycles: int = 4,
        quest_cycle_stride: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Measure exact `graph_spec_u4` per-cycle latency & effective tok/s at `target_ctx` (up to `128K`!)."""
        eng = self.engine
        df = self.drafter
        q_str = self.quest_cycle_stride if quest_cycle_stride is None else max(1, int(quest_cycle_stride))
        if (not self._u4_graph_captured) or (self.u_cycles != int(u_cycles)) or (self.quest_cycle_stride != q_str):
            self.capture_u4_graph(u_cycles=u_cycles, quest_cycle_stride=q_str)

        u_max = self.u_cycles * self.block_size
        ctx_eff = min(target_ctx, eng.max_ctx - u_max - 32)
        eng.seed_kv_context(ctx_eff)
        df_ctx = min(ctx_eff, df.max_draft_ctx - u_max - 8)
        df.ctx_len = df_ctx
        df.draft_k[:, :df_ctx].normal_(0.0, 0.05)
        df.draft_v[:, :df_ctx].normal_(0.0, 0.05)
        torch.cuda.synchronize(self.device)

        use_strided = (
            self.quest_cycle_stride > 1
            and self.graph_spec_u4_strided is not None
            and ctx_eff >= self.quest_stride_min_ctx
        )
        active_graph = self.graph_spec_u4_strided if use_strided else self.graph_spec_u4

        def _one_u4_replay() -> None:
            eng._d_pos.fill_(ctx_eff)
            self._d_df_ctx_len.fill_(df_ctx)
            self._d_u4_out_count.zero_()
            self._d_u4_commit_meta.zero_()
            self._df_ids_8[0].fill_(1)
            active_graph.replay()

        for _ in range(warmup_iters):
            _one_u4_replay()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for _ in range(bench_iters):
            _one_u4_replay()
        torch.cuda.synchronize(self.device)
        ms_u4 = (time.perf_counter() - t0) * 1000.0 / bench_iters
        ms_cycle = ms_u4 / self.u_cycles
        tok_s_eff = (tau_avg * 1000.0) / max(ms_cycle, 1e-9)
        ms_tok_eff = ms_cycle / max(tau_avg, 1e-9)
        vram_gib = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        return {
            "ctx": int(target_ctx),
            "u_cycles": self.u_cycles,
            "ms_u4": round(ms_u4, 2),
            "ms_draft": 0.0,
            "ms_verify_m8": 0.0,
            "ms_ctx": 0.0,
            "ms_cycle": round(ms_cycle, 2),
            "tau_avg": round(tau_avg, 3),
            "ms_tok_effective": round(ms_tok_eff, 2),
            "tok_s_effective": round(tok_s_eff, 2),
            "vram_gib": round(vram_gib, 3),
        }


def verify_exact_match(base_ids: Sequence[int], spec_ids: Sequence[int]) -> Dict[str, Any]:
    """Real token-by-token equality check comparing speculative IDs against non-speculative greedy target."""
    b = [int(x) for x in base_ids]
    s = [int(x) for x in spec_ids]
    total = max(len(b), len(s))
    n_min = min(len(b), len(s))
    matched = sum(1 for i in range(n_min) if b[i] == s[i])
    prefix = 0
    for i in range(n_min):
        if b[i] == s[i]:
            prefix += 1
        else:
            break
    exact = (b == s) and (len(b) > 0)
    return {
        "exact_match": bool(exact),
        "matched_tokens": int(matched),
        "prefix_match": int(prefix),
        "total_tokens": int(total),
    }


def degeneration_gate(
    text: str,
    min_stripped_chars: int = 40,
    max_4gram_repeat: int = 3,
) -> Dict[str, Any]:
    """Automated Degeneration Gate rejecting whitespace or 4-gram repetition collapse."""
    stripped = text.strip()
    stripped_len = len(stripped)
    words = stripped.split()
    max_rep = 0
    if len(words) >= 4:
        counts: Dict[Tuple[str, str, str, str], int] = {}
        for i in range(len(words) - 3):
            ng = (words[i], words[i + 1], words[i + 2], words[i + 3])
            c = counts.get(ng, 0) + 1
            counts[ng] = c
            if c > max_rep:
                max_rep = c

    reasons: List[str] = []
    if stripped_len < min_stripped_chars:
        reasons.append(f"whitespace_or_short_collapse(stripped_len={stripped_len}<{min_stripped_chars})")
    if max_rep > max_4gram_repeat:
        reasons.append(f"repetition_collapse(max_4gram_repeat={max_rep}>{max_4gram_repeat})")

    return {
        "degeneration_passed": len(reasons) == 0,
        "stripped_len": int(stripped_len),
        "max_4gram_repeat": int(max_rep),
        "degeneration_reason": "; ".join(reasons) if reasons else None,
    }
