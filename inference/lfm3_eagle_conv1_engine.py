"""Wave 8 Round 4: `LFM3-1.7B` `EAGLE-Conv-1` + `sm_86` INT8 Tensor Core `M=5` Verifier Engine.

Combines:
  1. Trained `LFM3EagleConv1` (~16M params, 1 Causal ShortConv L=7 + 1 SwiGLU MLP) from
     `E:\\models\\lfm3_eagle_conv1\\eagle_conv1.pt` captured in `graph_eagle_draft_k4` (`K=4` drafts
     with `C2F-128` LM head + per-step `eagle_conv_hist` snapshots for O(1) rollback).
  2. 1-Read `sm_86` INT8 Tensor Core `M=5` Verifier (`graph_verify_tc_m5`) using
     `lfm3_tc_m5_kernels.py` (`rmsnorm_q8_1_m8`, `quantize_x_q8_1_m8`, `lfm3_w4_tc_gemv_m8`,
     `lfm3_w4_tc_fused_gate_up_swiglu_q8_m8`) across all 24 `LFM3-1.7B` layers + Native INT8
     Paged KV Cache + O(1) `conv_history` rollback + `C2F-128` LM head.
  3. Exact greedy rejection sampling (`EXACT=True` vs `M=1` Tensor Core target!) with zero replay.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import torch
import torch.nn.functional as F

from engine import PolyInferEngine, _AttnLayerWeights, _ConvLayerWeights
from lfm3_tc_m5_kernels import (
    Q8_1_BLOCK_BYTES,
    lfm3_w4_tc_fused_gate_up_swiglu_q8_m8,
    lfm3_w4_tc_gemv_m8,
    quantize_x_q8_1_m8,
    rmsnorm_q8_1_m8,
)
from train_lfm3_eagle_conv1 import DEFAULT_CKPT_PATH, LFM3EagleConv1


@dataclass
class _TCMLPWeights:
    """Standard W4 group-128 (N, K//8) int32 + (N, K//128) bf16 scales/zeros for Tensor Core M=1..8."""

    w1_qw: torch.Tensor
    w1_sc: torch.Tensor
    w1_zr: torch.Tensor
    w3_qw: torch.Tensor
    w3_sc: torch.Tensor
    w3_zr: torch.Tensor
    w2_qw: torch.Tensor
    w2_sc: torch.Tensor
    w2_zr: torch.Tensor


@dataclass
class _TCVerifyGraphBucket:
    """CUDAGraph bucket for M-token 1-Read INT8 Tensor Core verification on slot 0."""

    num_tokens: int
    graph: torch.cuda.CUDAGraph
    token_ids: torch.Tensor            # (M,) int64
    positions: torch.Tensor            # (M,) int32
    seq_lens: torch.Tensor             # (M,) int32
    full_slots: torch.Tensor           # (M,) int32
    slid_slots: torch.Tensor           # (M,) int32
    full_bt: torch.Tensor              # (M, max_blocks) int32
    slid_bt: torch.Tensor              # (M, max_blocks) int32
    conv_history: List[torch.Tensor]   # 13 x (M, 2048, 7) bf16
    next_tokens: torch.Tensor          # (M,) int64
    h_final: torch.Tensor              # (M, 2048) bf16


@dataclass
class _EagleDraftGraphBucket:
    """CUDAGraph bucket for K-step autoregressive LFM3-EAGLE-Conv-1 drafting."""

    draft_k: int
    graph: torch.cuda.CUDAGraph
    h_in: torch.Tensor                 # (1, 2048) bf16
    tok_in: torch.Tensor               # (1,) int64
    conv_state: torch.Tensor           # (1, 2048, 7) bf16 (updated in-place)
    conv_history: torch.Tensor         # (K, 2048, 7) bf16 (snapshot after each draft step k)
    draft_tokens: torch.Tensor         # (K,) int64


class Lfm3EagleConv1Engine:
    """Wave 8 `LFM3-1.7B` `EAGLE-Conv-1` + `sm_86` INT8 Tensor Core `M=5` Speculative Engine."""

    def __init__(
        self,
        model_path: str = "LiquidAI/LFM3-1.7B",
        mode: str = "alien_v8_bitplane_lop3",
        eagle_ckpt: str | Path = DEFAULT_CKPT_PATH,
        draft_k: int = 4,
        max_seq_len: int = 2048,
        device: str = "cuda:0",
        engine: Optional[PolyInferEngine] = None,
    ) -> None:
        if draft_k < 1 or draft_k > 7:
            raise ValueError(f"draft_k must be in 1..7 (M = draft_k + 1 <= 8), got {draft_k}")

        self.draft_k = int(draft_k)
        self.m_verify = self.draft_k + 1
        self.device = torch.device(device)
        self.eagle_ckpt_path = Path(eagle_ckpt)

        if engine is not None:
            self.engine = engine
        else:
            self.engine = PolyInferEngine(
                model_path=model_path,
                mode=mode,
                max_batch=1,
                max_seq_len=max_seq_len,
                graph_batch_sizes=(1,),
                device=device,
            )

        self.cfg = self.engine.config
        self.hidden_size = int(self.cfg.hidden_size)
        self.inter_size = int(self.cfg.intermediate_size)
        self.conv_L = int(self.cfg.conv_L_cache)
        self.eps = float(self.cfg.norm_eps)

        # Shared CUDA graph memory pool for draft + verify graphs
        self._graph_pool = torch.cuda.graph_pool_handle()

        # 1. Extract/reconstruct standard W4 group-128 MLP weights for 1-Read Tensor Core M=1..8
        self._tc_mlps: List[_TCMLPWeights] = self._prepare_tc_mlp_weights()

        # 2. Load trained LFM3EagleConv1 drafter (BF16 on GPU, ~32 MB)
        self.drafter: LFM3EagleConv1 = self._load_drafter(self.eagle_ckpt_path)

        # 3. Pre-allocate static Tensor Core scratch buffers (sized for max_m = m_verify)
        max_m = self.m_verify
        self._tc_x_q8_2048 = torch.empty(
            (max_m, (self.hidden_size // 32) * Q8_1_BLOCK_BYTES), device=self.device, dtype=torch.uint8
        )
        self._tc_x_q8_7680 = torch.empty(
            (max_m, (self.inter_size // 32) * Q8_1_BLOCK_BYTES), device=self.device, dtype=torch.uint8
        )
        self._tc_bcx_out = torch.empty((max_m, self.hidden_size * 3), device=self.device, dtype=torch.bfloat16)
        self._tc_qkvg_out = torch.empty((max_m, 3088), device=self.device, dtype=torch.bfloat16)
        self._tc_op_out = torch.empty((max_m, self.hidden_size), device=self.device, dtype=torch.bfloat16)
        self._tc_ffn_out = torch.empty((max_m, self.hidden_size), device=self.device, dtype=torch.bfloat16)

        # Static EAGLE state buffers
        self._eagle_h_last = torch.zeros((1, self.hidden_size), device=self.device, dtype=torch.bfloat16)
        self._eagle_conv_state = torch.zeros(
            (1, self.hidden_size, self.conv_L), device=self.device, dtype=torch.bfloat16
        )

        # Graph caches
        self._verify_graphs: Dict[int, _TCVerifyGraphBucket] = {}
        self._draft_graph: Optional[_EagleDraftGraphBucket] = None

    # -----------------------------------------------------------------------
    # Weight Preparation & Drafter Loading
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def _prepare_tc_mlp_weights(self) -> List[_TCMLPWeights]:
        """Ensure every layer has standard W4 group-128 (w1, w3, w2) for `lfm3_tc_m5_kernels`."""
        eng = self.engine
        kb = eng.kb
        tc_mlps: List[_TCMLPWeights] = []
        inter = self.inter_size

        for l_idx, layer in enumerate(eng.layers):
            if layer.w13 is not None and layer.w2 is not None and layer.w13.is_int4 and layer.w2.is_int4:
                w1_qw = layer.w13.qweight[:inter].contiguous()
                w1_sc = layer.w13.scales[:inter].contiguous()
                w1_zr = layer.w13.zeros[:inter].contiguous()
                w3_qw = layer.w13.qweight[inter:].contiguous()
                w3_sc = layer.w13.scales[inter:].contiguous()
                w3_zr = layer.w13.zeros[inter:].contiguous()
                w2_qw = layer.w2.qweight
                w2_sc = layer.w2.scales
                w2_zr = layer.w2.zeros
            elif layer.bitplane_lop3_mlp is not None:
                bp = layer.bitplane_lop3_mlp
                w1_bf16 = kb.dequant_bitplane_w1_lop3(bp.w1_hi, bp.w1_lo, bp.w1_sc, bp.w1_zr)
                w1_qw, w1_sc, w1_zr = kb.pack_int4(w1_bf16)
                del w1_bf16
                w3_qw, w3_sc, w3_zr = bp.w3_qw, bp.w3_sc, bp.w3_zr
                w2_t_bf16 = kb.dequant_int4(bp.w2_t_qw, bp.w2_t_sc, bp.w2_t_zr)
                w2_qw, w2_sc, w2_zr = kb.pack_int4(w2_t_bf16.t().contiguous())
                del w2_t_bf16
            elif layer.cascaded_mlp is not None:
                cm = layer.cascaded_mlp
                w1_qw, w1_sc, w1_zr = cm.w1_qw, cm.w1_sc, cm.w1_zr
                w3_qw, w3_sc, w3_zr = cm.w3_qw, cm.w3_sc, cm.w3_zr
                w2_t_bf16 = kb.dequant_int4(cm.w2_t_qw, cm.w2_t_sc, cm.w2_t_zr)
                w2_qw, w2_sc, w2_zr = kb.pack_int4(w2_t_bf16.t().contiguous())
                del w2_t_bf16
            elif layer.bitplane_1b3b_mlp is not None:
                b1 = layer.bitplane_1b3b_mlp
                w1_bf16 = kb.dequant_bitplane_w1_1bit_3bit(b1.w1_b1, b1.w1_r3_lo, b1.w1_r3_hi, b1.w1_sc, b1.w1_zr)
                w1_qw, w1_sc, w1_zr = kb.pack_int4(w1_bf16)
                del w1_bf16
                w3_qw, w3_sc, w3_zr = b1.w3_qw, b1.w3_sc, b1.w3_zr
                w2_t_bf16 = kb.dequant_int4(b1.w2_t_qw, b1.w2_t_sc, b1.w2_t_zr)
                w2_qw, w2_sc, w2_zr = kb.pack_int4(w2_t_bf16.t().contiguous())
                del w2_t_bf16
            else:
                raise RuntimeError(
                    f"Layer {l_idx} has unsupported MLP weight format for Tensor Core M=5 verification."
                )

            tc_mlps.append(
                _TCMLPWeights(
                    w1_qw=w1_qw,
                    w1_sc=w1_sc,
                    w1_zr=w1_zr,
                    w3_qw=w3_qw,
                    w3_sc=w3_sc,
                    w3_zr=w3_zr,
                    w2_qw=w2_qw,
                    w2_sc=w2_sc,
                    w2_zr=w2_zr,
                )
            )

        torch.cuda.empty_cache()
        return tc_mlps

    def _load_drafter(self, ckpt_path: Path) -> LFM3EagleConv1:
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Trained EAGLE-Conv-1 checkpoint not found at {ckpt_path}. "
                f"Run train_lfm3_eagle_conv1.py first!"
            )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("config", {})
        drafter = LFM3EagleConv1(
            hidden_size=int(cfg.get("hidden_size", self.hidden_size)),
            conv_kernel_size=int(cfg.get("conv_kernel_size", self.conv_L)),
            mlp_hidden=int(cfg.get("mlp_hidden", self.hidden_size * 2)),
            eps=float(cfg.get("eps", self.eps)),
        )
        drafter.load_state_dict(ckpt["state_dict"], strict=True)
        drafter = drafter.to(device=self.device, dtype=torch.bfloat16).eval()
        return drafter

    # -----------------------------------------------------------------------
    # Shared LM Head Helper (C2F-128 Fast Argmax or Exact W4A16 Argmax)
    # -----------------------------------------------------------------------

    def _lm_head_argmax(self, h: torch.Tensor) -> torch.Tensor:
        eng = self.engine
        if eng.c2f_lm_head is not None and eng.kb._has_c2f_lm_head:
            c2f = eng.c2f_lm_head
            return eng.kb.coarse_to_fine_lm_head_argmax(
                h,
                c2f.v_proj,
                c2f.u_qweight,
                c2f.u_scales,
                c2f.u_zeros,
                c2f.full_qweight,
                c2f.full_scales,
                c2f.full_zeros,
                perm_ids=c2f.perm_ids,
            )
        return eng.lm_head.forward_argmax(h, eng.kb, scratch=eng._dequant_scratch)

    # -----------------------------------------------------------------------
    # 1-Read sm_86 INT8 Tensor Core M-Token Verify Forward (CUDAGraph-Safe)
    # -----------------------------------------------------------------------

    def _verify_forward_tc_m(
        self,
        v_token_ids: torch.Tensor,         # (M,) int64
        v_positions: torch.Tensor,         # (M,) int32
        v_seq_lens: torch.Tensor,          # (M,) int32
        v_full_slots: torch.Tensor,        # (M,) int32
        v_slid_slots: torch.Tensor,        # (M,) int32
        v_full_bt: torch.Tensor,           # (M, max_blocks) int32
        v_slid_bt: torch.Tensor,           # (M, max_blocks) int32
        conv_history: List[torch.Tensor],  # 13 x (M, 2048, 7) bf16
        out_h_final: torch.Tensor,         # (M, 2048) bf16
    ) -> torch.Tensor:
        """100% CUDAGraph-capturable 1-Read INT8 Tensor Core forward for M in 1..8."""
        eng = self.engine
        kb = eng.kb
        cache = eng.cache
        eps = self.eps
        m_tok = int(v_token_ids.shape[0])
        H = self.hidden_size
        I = self.inter_size

        x_q8_2048 = self._tc_x_q8_2048[:m_tok]
        x_q8_7680 = self._tc_x_q8_7680[:m_tok]
        bcx_buf = self._tc_bcx_out[:m_tok]
        qkvg_buf = self._tc_qkvg_out[:m_tok]
        op_buf = self._tc_op_out[:m_tok]
        ffn_buf = self._tc_ffn_out[:m_tok]

        h = F.embedding(v_token_ids, eng.embed_tokens)  # (M, 2048) BF16

        pos_long = v_positions.long()
        full_cos_m = eng.full_cos.index_select(0, pos_long)
        full_sin_m = eng.full_sin.index_select(0, pos_long)
        slid_cos_m = eng.sliding_cos.index_select(0, pos_long)
        slid_sin_m = eng.sliding_sin.index_select(0, pos_long)

        for layer_idx, layer in enumerate(eng.layers):
            residual = h
            rmsnorm_q8_1_m8(h, layer.operator_norm, out_q8=x_q8_2048, eps=eps)

            if isinstance(layer, _ConvLayerWeights):
                c_idx = cache.layer_to_conv_idx[layer_idx]
                conv_state_0 = cache.conv_states[c_idx][:1]

                # 1-Read Tensor Core Conv in_proj (6144 x 2048)
                bcx = lfm3_w4_tc_gemv_m8(
                    layer.in_proj.qweight,
                    layer.in_proj.scales,
                    layer.in_proj.zeros,
                    x_q8_2048,
                    bcx_buf,
                    N=H * 3,
                    K=H,
                )
                if layer.in_proj_interleaved:
                    bcx_3 = bcx.view(m_tok, H, 3)
                    bcx = torch.cat([bcx_3[..., 0], bcx_3[..., 1], bcx_3[..., 2]], dim=-1).contiguous()

                # Sequential causal ShortConv L=7 with per-step snapshot for O(1) rollback
                y_steps: List[torch.Tensor] = []
                for t in range(m_tok):
                    y_t = kb.shortconv_decode(bcx[t : t + 1], conv_state_0, layer.conv_weight)
                    conv_history[c_idx][t].copy_(conv_state_0[0])
                    y_steps.append(y_t)
                y = y_steps[0] if m_tok == 1 else torch.cat(y_steps, dim=0)

                # 1-Read Tensor Core Conv out_proj (2048 x 2048)
                quantize_x_q8_1_m8(y, out_q8=x_q8_2048)
                op_out = lfm3_w4_tc_gemv_m8(
                    layer.out_proj.qweight,
                    layer.out_proj.scales,
                    layer.out_proj.zeros,
                    x_q8_2048,
                    op_buf,
                    N=H,
                    K=H,
                )
            else:
                # 1-Read Tensor Core Attention QKVG (3088 x 2048)
                qkvg = lfm3_w4_tc_gemv_m8(
                    layer.qkvg.qweight,
                    layer.qkvg.scales,
                    layer.qkvg.zeros,
                    x_q8_2048,
                    qkvg_buf,
                    N=3088,
                    K=H,
                )
                if layer.layer_type == "sliding_attention":
                    s_idx = cache.layer_to_sliding_idx[layer_idx]
                    if cache.use_int8_kv:
                        k_ci8 = cache.sliding_k_cache_i8[s_idx]
                        v_ci8 = cache.sliding_v_cache_i8[s_idx]
                        k_sc = cache.sliding_k_scales[s_idx]
                        v_sc = cache.sliding_v_scales[s_idx]
                        q_rot, gate = kb.qk_norm_rope_kv_write_int8(
                            qkvg, layer.q_norm, layer.k_norm, slid_cos_m, slid_sin_m,
                            k_ci8, v_ci8, k_sc, v_sc, v_slid_slots, eps,
                        )
                        attn_out = kb.paged_gqa_decode_gated_int8(
                            q_rot, gate, k_ci8, v_ci8, k_sc, v_sc, v_slid_bt, v_seq_lens, self.cfg.sliding_window
                        )
                    else:
                        k_cache = cache.sliding_k_cache[s_idx]
                        v_cache = cache.sliding_v_cache[s_idx]
                        q_rot, gate = kb.qk_norm_rope_kv_write(
                            qkvg, layer.q_norm, layer.k_norm, slid_cos_m, slid_sin_m,
                            k_cache, v_cache, v_slid_slots, eps,
                        )
                        attn_out = kb.paged_gqa_decode_gated(
                            q_rot, gate, k_cache, v_cache, v_slid_bt, v_seq_lens, self.cfg.sliding_window
                        )
                else:
                    f_idx = cache.layer_to_full_idx[layer_idx]
                    if cache.use_int8_kv:
                        k_ci8 = cache.full_k_cache_i8[f_idx]
                        v_ci8 = cache.full_v_cache_i8[f_idx]
                        k_sc = cache.full_k_scales[f_idx]
                        v_sc = cache.full_v_scales[f_idx]
                        q_rot, gate = kb.qk_norm_rope_kv_write_int8(
                            qkvg, layer.q_norm, layer.k_norm, full_cos_m, full_sin_m,
                            k_ci8, v_ci8, k_sc, v_sc, v_full_slots, eps,
                        )
                        attn_out = kb.paged_gqa_decode_gated_int8(
                            q_rot, gate, k_ci8, v_ci8, k_sc, v_sc, v_full_bt, v_seq_lens, 0
                        )
                    else:
                        k_cache = cache.full_k_cache[f_idx]
                        v_cache = cache.full_v_cache[f_idx]
                        q_rot, gate = kb.qk_norm_rope_kv_write(
                            qkvg, layer.q_norm, layer.k_norm, full_cos_m, full_sin_m,
                            k_cache, v_cache, v_full_slots, eps,
                        )
                        attn_out = kb.paged_gqa_decode_gated(
                            q_rot, gate, k_cache, v_cache, v_full_bt, v_seq_lens, 0
                        )

                # 1-Read Tensor Core Attention o_proj (2048 x 2048)
                quantize_x_q8_1_m8(attn_out, out_q8=x_q8_2048)
                op_out = lfm3_w4_tc_gemv_m8(
                    layer.o_proj.qweight,
                    layer.o_proj.scales,
                    layer.o_proj.zeros,
                    x_q8_2048,
                    op_buf,
                    N=H,
                    K=H,
                )

            h = kb.sandwich_norm_residual(op_out, residual, layer.post_operator_norm, eps)

            # 1-Read Tensor Core Fused SwiGLU MLP: RMSNorm -> Q8_1 -> Fused W1+W3+SiLU->Q8_1 -> W2
            rmsnorm_q8_1_m8(h, layer.ffn_norm, out_q8=x_q8_2048, eps=eps)
            mlp = self._tc_mlps[layer_idx]
            lfm3_w4_tc_fused_gate_up_swiglu_q8_m8(
                mlp.w1_qw,
                mlp.w1_sc,
                mlp.w1_zr,
                mlp.w3_qw,
                mlp.w3_sc,
                mlp.w3_zr,
                x_q8_2048,
                x_q8_7680,
                N=I,
                K=H,
            )
            ffn_out = lfm3_w4_tc_gemv_m8(
                mlp.w2_qw,
                mlp.w2_sc,
                mlp.w2_zr,
                x_q8_7680,
                ffn_buf,
                N=H,
                K=I,
            )
            h = kb.sandwich_norm_residual(ffn_out, h, layer.post_ffn_norm, eps)

        h_final = kb.rmsnorm(h, eng.embedding_norm, eps)
        out_h_final.copy_(h_final)
        return self._lm_head_argmax(h_final)

    # -----------------------------------------------------------------------
    # CUDAGraph Capture (graph_verify_tc_m5, graph_verify_tc_m1, graph_eagle_draft_k4)
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def capture_verify_tc_graph(self, num_tokens: int = 5) -> _TCVerifyGraphBucket:
        """Capture `graph_verify_tc_m{num_tokens}` sharing `self._graph_pool`."""
        if num_tokens in self._verify_graphs:
            return self._verify_graphs[num_tokens]

        cache = self.engine.cache
        max_blks = cache.max_blocks_per_seq
        saved_conv = [cs[:1].clone() for cs in cache.conv_states]

        v_token_ids = torch.zeros((num_tokens,), device=self.device, dtype=torch.long)
        v_positions = torch.arange(num_tokens, device=self.device, dtype=torch.int32)
        v_seq_lens = torch.arange(1, num_tokens + 1, device=self.device, dtype=torch.int32)
        v_full_slots = torch.zeros((num_tokens,), device=self.device, dtype=torch.int32)
        v_slid_slots = torch.zeros((num_tokens,), device=self.device, dtype=torch.int32)
        v_full_bt = torch.zeros((num_tokens, max_blks), device=self.device, dtype=torch.int32)
        v_slid_bt = torch.zeros((num_tokens, max_blks), device=self.device, dtype=torch.int32)
        conv_history = [
            torch.zeros((num_tokens, self.hidden_size, self.conv_L), device=self.device, dtype=torch.bfloat16)
            for _ in cache.conv_states
        ]
        out_h_final = torch.zeros((num_tokens, self.hidden_size), device=self.device, dtype=torch.bfloat16)

        # Warmup on side stream before capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._verify_forward_tc_m(
                    v_token_ids, v_positions, v_seq_lens, v_full_slots, v_slid_slots,
                    v_full_bt, v_slid_bt, conv_history, out_h_final,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            v_next_tokens = self._verify_forward_tc_m(
                v_token_ids, v_positions, v_seq_lens, v_full_slots, v_slid_slots,
                v_full_bt, v_slid_bt, conv_history, out_h_final,
            )
        torch.cuda.synchronize(self.device)

        # Restore original conv states
        for cs, sc in zip(cache.conv_states, saved_conv):
            cs[:1].copy_(sc)

        bucket = _TCVerifyGraphBucket(
            num_tokens=num_tokens,
            graph=graph,
            token_ids=v_token_ids,
            positions=v_positions,
            seq_lens=v_seq_lens,
            full_slots=v_full_slots,
            slid_slots=v_slid_slots,
            full_bt=v_full_bt,
            slid_bt=v_slid_bt,
            conv_history=conv_history,
            next_tokens=v_next_tokens,
            h_final=out_h_final,
        )
        self._verify_graphs[num_tokens] = bucket
        return bucket

    @torch.inference_mode()
    def capture_eagle_draft_graph(self) -> _EagleDraftGraphBucket:
        """Capture `graph_eagle_draft_k{K}` executing all K autoregressive EAGLE-Conv-1 steps on GPU."""
        if self._draft_graph is not None:
            return self._draft_graph

        K = self.draft_k
        h_in = torch.zeros((1, self.hidden_size), device=self.device, dtype=torch.bfloat16)
        tok_in = torch.zeros((1,), device=self.device, dtype=torch.long)
        conv_state = self._eagle_conv_state
        conv_hist = torch.zeros((K, self.hidden_size, self.conv_L), device=self.device, dtype=torch.bfloat16)
        draft_tokens = torch.zeros((K,), device=self.device, dtype=torch.long)

        saved_cs = conv_state.clone()

        def _draft_body() -> None:
            cur_h = h_in
            cur_tok = tok_in
            for k in range(K):
                tok_emb = F.embedding(cur_tok, self.engine.embed_tokens)  # (1, 2048) BF16
                cur_h = self.drafter.step_decode(cur_h, tok_emb, conv_state)
                conv_hist[k].copy_(conv_state[0])
                nxt = self._lm_head_argmax(cur_h)  # (1,) int64
                draft_tokens[k : k + 1].copy_(nxt)
                cur_tok = nxt

        # Warmup on side stream
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                conv_state.zero_()
                _draft_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        conv_state.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            _draft_body()
        torch.cuda.synchronize(self.device)

        conv_state.copy_(saved_cs)

        self._draft_graph = _EagleDraftGraphBucket(
            draft_k=K,
            graph=graph,
            h_in=h_in,
            tok_in=tok_in,
            conv_state=conv_state,
            conv_history=conv_hist,
            draft_tokens=draft_tokens,
        )
        return self._draft_graph

    def capture_all_graphs(self) -> None:
        self.capture_verify_tc_graph(1)
        self.capture_verify_tc_graph(self.m_verify)
        self.capture_eagle_draft_graph()

    # -----------------------------------------------------------------------
    # Internal Single-Token TC Step (Used for Priming & Baseline EXACT Parity)
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def _tc_step_m1(self, tok_id: int) -> Tuple[int, torch.Tensor]:
        """Run 1 exact M=1 Tensor Core step on slot 0, returning (next_tok, h_final [1, 2048])."""
        b1 = self.capture_verify_tc_graph(1)
        fs, ss, start_pos = self.engine.cache.allocate_prefill_tokens(0, 1)
        b1.token_ids.fill_(tok_id)
        b1.positions.fill_(start_pos)
        b1.seq_lens.fill_(start_pos + 1)
        b1.full_slots.fill_(fs[0])
        b1.slid_slots.fill_(ss[0])
        b1.full_bt.copy_(self.engine.cache.full_block_tables[0:1], non_blocking=True)
        b1.slid_bt.copy_(self.engine.cache.sliding_block_tables[0:1], non_blocking=True)
        b1.graph.replay()
        return int(b1.next_tokens[0].item()), b1.h_final

    # -----------------------------------------------------------------------
    # Baseline M=1 Exact Tensor Core Generation (for EXACT=True Parity Check!)
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def generate_tc_baseline(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 128,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Non-speculative M=1 Tensor Core greedy generation (bit-exact reference for `EXACT=True`)."""
        self.capture_verify_tc_graph(1)
        self.engine.cache.reset_all(clear_prefix_cache=True)

        p_list = list(prompt_ids)
        prompt_len = len(p_list)
        if prompt_len < 1:
            raise ValueError("prompt_ids must be non-empty")

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        if prompt_len > 1:
            inp_prefix = torch.tensor([p_list[:-1]], device=self.device, dtype=torch.long)
            _ = self.engine.prefill_batch(inp_prefix, slots=[0])
        first_tok, _ = self._tc_step_m1(p_list[-1])
        torch.cuda.synchronize(self.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = [first_tok]
        t_dec0 = time.perf_counter()
        cur_tok = first_tok
        for _ in range(1, max_new_tokens):
            cur_tok, _ = self._tc_step_m1(cur_tok)
            gen_ids.append(cur_tok)
        torch.cuda.synchronize(self.device)
        decode_s = max(1e-6, time.perf_counter() - t_dec0)

        decode_steps = max(1, len(gen_ids) - 1)
        stats: Dict[str, Any] = {
            "prompt_len": prompt_len,
            "new_tokens": len(gen_ids),
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round((decode_s / decode_steps) * 1000.0, 3),
            "decode_tok_s": round(decode_steps / decode_s, 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 1),
        }
        return gen_ids, stats

    # -----------------------------------------------------------------------
    # Flagship Wave 8: EAGLE-Conv-1 (K=4) + Tensor Core M=5 Speculative Decode
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def generate_eagle_tc(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 128,
        prime_eagle_tokens: int = 8,
        profile_breakdown: bool = True,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """EXACT=True speculative decode: `graph_eagle_draft_k4` -> `graph_verify_tc_m5`."""
        self.capture_all_graphs()
        v_bkt = self._verify_graphs[self.m_verify]
        d_bkt = self._draft_graph
        assert d_bkt is not None

        self.engine.cache.reset_all(clear_prefix_cache=True)
        self._eagle_conv_state.zero_()

        p_list = list(prompt_ids)
        prompt_len = len(p_list)
        if prompt_len < 1:
            raise ValueError("prompt_ids must be non-empty")

        K = self.draft_k
        M = self.m_verify

        # Prefill prompt, stepping the last `prime_n` tokens through M=1 TC to warm EAGLE ShortConv L=7!
        prime_n = min(max(1, int(prime_eagle_tokens)), prompt_len)
        prefix_len = prompt_len - prime_n

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        if prefix_len > 0:
            inp_prefix = torch.tensor([p_list[:prefix_len]], device=self.device, dtype=torch.long)
            _ = self.engine.prefill_batch(inp_prefix, slots=[0])

        prev_h: Optional[torch.Tensor] = None
        first_tok = p_list[-1]
        for idx in range(prefix_len, prompt_len):
            tok_i = p_list[idx]
            if prev_h is not None:
                # Feed (h_{idx-1}, tok_i) into EAGLE ShortConv so conv_state holds real prompt context!
                tok_emb = self.engine.embed_tokens[tok_i : tok_i + 1]
                _ = self.drafter.step_decode(prev_h, tok_emb, self._eagle_conv_state)
            nxt, h_out = self._tc_step_m1(tok_i)
            prev_h = h_out.clone()
            first_tok = nxt

        assert prev_h is not None
        self._eagle_h_last.copy_(prev_h)
        torch.cuda.synchronize(self.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids: List[int] = [first_tok]
        cur_tok = first_tok

        # Telemetry
        cycles = 0
        total_proposed = 0
        total_accepted = 0
        total_emitted_in_cycles = 0
        draft_ms_sum = 0.0
        verify_ms_sum = 0.0

        ev_d0 = torch.cuda.Event(enable_timing=True) if profile_breakdown else None
        ev_d1 = torch.cuda.Event(enable_timing=True) if profile_breakdown else None
        ev_v0 = torch.cuda.Event(enable_timing=True) if profile_breakdown else None
        ev_v1 = torch.cuda.Event(enable_timing=True) if profile_breakdown else None

        # Reusable small host->device staging tensors
        pos_arange = torch.arange(M, device=self.device, dtype=torch.int32)
        len_arange = torch.arange(1, M + 1, device=self.device, dtype=torch.int32)

        t_dec0 = time.perf_counter()
        while len(gen_ids) < max_new_tokens:
            remaining = max_new_tokens - len(gen_ids)
            if remaining <= 1:
                cur_tok, _ = self._tc_step_m1(cur_tok)
                gen_ids.append(cur_tok)
                break

            # 1. Draft K=4 tokens via `graph_eagle_draft_k4`
            d_bkt.h_in.copy_(self._eagle_h_last, non_blocking=True)
            d_bkt.tok_in.fill_(cur_tok)
            if ev_d0 is not None:
                ev_d0.record()
            d_bkt.graph.replay()
            if ev_d1 is not None:
                ev_d1.record()

            # 2. Prepare M=5 Tensor Core verify metadata on slot 0
            base_len = self.engine.cache.slot_seq_lens[0]
            fs, ss, start_pos = self.engine.cache.allocate_prefill_tokens(0, M)

            v_bkt.token_ids[0].fill_(cur_tok)
            v_bkt.token_ids[1:].copy_(d_bkt.draft_tokens, non_blocking=True)
            v_bkt.positions.copy_(pos_arange + start_pos, non_blocking=True)
            v_bkt.seq_lens.copy_(len_arange + start_pos, non_blocking=True)
            v_bkt.full_slots.copy_(torch.tensor(fs, device=self.device, dtype=torch.int32), non_blocking=True)
            v_bkt.slid_slots.copy_(torch.tensor(ss, device=self.device, dtype=torch.int32), non_blocking=True)
            v_bkt.full_bt.copy_(
                self.engine.cache.full_block_tables[0:1].expand(M, -1), non_blocking=True
            )
            v_bkt.slid_bt.copy_(
                self.engine.cache.sliding_block_tables[0:1].expand(M, -1), non_blocking=True
            )

            # 3. Replay 1-Read INT8 Tensor Core `graph_verify_tc_m5`
            if ev_v0 is not None:
                ev_v0.record()
            v_bkt.graph.replay()
            if ev_v1 is not None:
                ev_v1.record()

            # Single sync per cycle to read both draft_tokens and target preds
            draft_list = d_bkt.draft_tokens.tolist()
            preds_list = v_bkt.next_tokens.tolist()

            if ev_d0 is not None and ev_d1 is not None and ev_v0 is not None and ev_v1 is not None:
                draft_ms_sum += float(ev_d0.elapsed_time(ev_d1))
                verify_ms_sum += float(ev_v0.elapsed_time(ev_v1))

            # 4. Exact greedy rejection sampling
            n_accept = 0
            for j in range(K):
                if preds_list[j] == draft_list[j]:
                    n_accept += 1
                else:
                    break

            bonus_tok = preds_list[n_accept]
            accepted_tokens = draft_list[:n_accept] + [bonus_tok]

            cycles += 1
            total_proposed += K
            total_accepted += n_accept
            total_emitted_in_cycles += len(accepted_tokens)

            # 5. O(1) Target KV + Conv Rollback (ZERO Replay!)
            if n_accept < K:
                self.engine.cache.rollback_slot(0, base_len + n_accept + 1)
            for c_idx, cs in enumerate(self.engine.cache.conv_states):
                cs[0].copy_(v_bkt.conv_history[c_idx][n_accept], non_blocking=True)

            # 6. O(1) EAGLE Hidden + Conv State Sync
            self._eagle_h_last.copy_(v_bkt.h_final[n_accept : n_accept + 1], non_blocking=True)
            if n_accept < K:
                # conv_history[n_accept] holds state after feeding cur_tok, draft[0..n_accept-1]
                self._eagle_conv_state[0].copy_(d_bkt.conv_history[n_accept], non_blocking=True)
            else:
                # All K drafts accepted: shift last accepted draft[K-1] into eagle_conv_state
                last_d_tok = draft_list[K - 1]
                tok_emb = self.engine.embed_tokens[last_d_tok : last_d_tok + 1]
                _ = self.drafter.step_decode(
                    v_bkt.h_final[K - 1 : K], tok_emb, self._eagle_conv_state
                )

            for tok in accepted_tokens:
                if len(gen_ids) < max_new_tokens:
                    gen_ids.append(tok)
            cur_tok = bonus_tok

        torch.cuda.synchronize(self.device)
        decode_s = max(1e-6, time.perf_counter() - t_dec0)

        decode_steps = max(1, len(gen_ids) - 1)
        tau = total_emitted_in_cycles / max(1, cycles)
        alpha = total_accepted / max(1, total_proposed)

        stats: Dict[str, Any] = {
            "prompt_len": prompt_len,
            "new_tokens": len(gen_ids),
            "draft_k": K,
            "m_verify": M,
            "cycles": cycles,
            "proposed": total_proposed,
            "accepted": total_accepted,
            "alpha": round(alpha, 4),
            "tau": round(tau, 3),
            "ms_draft": round(draft_ms_sum / max(1, cycles), 3) if profile_breakdown else None,
            "ms_verify_m5": round(verify_ms_sum / max(1, cycles), 3) if profile_breakdown else None,
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round((decode_s / decode_steps) * 1000.0, 3),
            "decode_tok_s": round(decode_steps / decode_s, 1),
            "e2e_tok_s": round(len(gen_ids) / (ttft_ms / 1000.0 + decode_s), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 1),
        }
        return gen_ids, stats
