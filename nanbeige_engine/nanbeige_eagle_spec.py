"""Track 4 Wave 5 Crown Jewel: `Nanbeige-EAGLE` (`K=3` Ultra-Fast 1-Layer `Q4_1` Drafter +
`hot16k` Draft LM Head + Zero-Cost N-Gram Suffix Matcher + 1-Read `M=4` Exact Wave 4 Turbo
44-Layer Verifier with `gqa6_int4_verify_m4_sparse_attn_dpos`, `EXACT=True`!).

VRAM budget at `max_ctx = 131,072` (`128K`) on RTX 3060 (12 GB):
  - Wave 4 Turbo `NanbeigeEngine` (Hybrid-18L `Q3_1` + 44L `INT4` KV + `40pg` Quest): `~8.48 GiB`
  - `NanbeigeEagleHead` 1-layer `Q4_1` (~56 MiB) + `hot16k` `Q4_1` LM Head (~30 MiB) +
    1-layer `INT4` EAGLE KV (`4096` window, `~4.8 MiB`) + `M=4` scratch (`~6 MiB`): `~0.10 GiB`
  - **TOTAL VRAM = `~8.58 GiB <= 8.70 GiB` (ZERO WDDM EVICTION AT 128K!)**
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
from nanbeige_kernels import (  # noqa: E402
    Q8_1_BLOCK_BYTES,
    advance_d_pos,
    embed_q4_1_lookup,
    q4_1_dp4a_gemv,
    q4_1_fused_gate_up_swiglu_q8_1,
    q4_1_fused_qkv_gemv,
    q4_1_gemv_add_res,
    quantize_x_q8_1,
    rmsnorm_bf16,
    rope_kv_int4_write_quest_dpos,
)
from nanbeige_wave4_kernels import (  # noqa: E402
    GQA6Int4VerifyM4Scratch,
    gqa6_int4_sparse_attn_q8_out_dpos,
    gqa6_int4_verify_m4_sparse_attn_dpos,
    q3_1_g64_fused_gate_up_swiglu_q8_1,
    q3_1_g64_gemv_add_res,
    quest_page_select_fast_dpos,
    rmsnorm_q8_1_vec4,
    rope_kv_int4_write_quest_quant_q_dpos,
)

DEFAULT_EAGLE_CKPT_PATH = r"E:\models\Nanbeige4.3-3B\nanbeige_eagle_q4_1.pt"


def _suffix_ngram_match(history: Sequence[int], K: int = 3, ngram: int = 3) -> Optional[List[int]]:
    """Zero-cost (`~0.005 ms`) prompt+output n-gram suffix matcher for instant K-token drafting."""
    n = len(history)
    if n < ngram + K:
        return None
    tail = history[n - ngram :]
    # Scan backwards for the most recent occurrence of `tail` with at least K following tokens
    for i in range(n - ngram - K, -1, -1):
        if history[i : i + ngram] == tail:
            return list(history[i + ngram : i + ngram + K])
    return None


class NanbeigeEagleSpecEngine:
    """Wave 5 `Nanbeige-EAGLE` (`K=3` Draft + `M=4` 1-Read Wave 4 Turbo Verify, `EXACT=True`)."""

    def __init__(
        self,
        engine: NanbeigeEngine,
        eagle_ckpt: str = DEFAULT_EAGLE_CKPT_PATH,
        K: int = 3,
        max_eagle_ctx: int = 4096,
        use_suffix: bool = True,
        verbose: bool = True,
    ) -> None:
        if K != 3:
            raise ValueError(f"NanbeigeEagleSpecEngine is specialized for K=3 (M=4), got K={K}")
        if not engine.share_quest_across_loops:
            raise ValueError("NanbeigeEagleSpecEngine expects engine.share_quest_across_loops=True.")

        self.engine = engine
        self.device = engine.device
        self.K = int(K)
        self.M = self.K + 1  # 4
        self.max_eagle_ctx = int(max_eagle_ctx)
        self.use_suffix = bool(use_suffix)
        self.verbose = bool(verbose)
        dev = self.device

        # 1. Load Q4_1 NanbeigeEagleHead + Hot-16K Draft LM Head (~86 MiB total!)
        ckpt = torch.load(eagle_ckpt, map_location="cpu", weights_only=True)
        ecfg = ckpt.get("config", {})
        self.e_hidden = int(ecfg.get("hidden_size", engine.hidden_size))
        self.e_inter = int(ecfg.get("intermediate_size", 4096))
        self.e_n_head_q = int(ecfg.get("num_attention_heads", engine.n_head_q))
        self.e_n_head_kv = int(ecfg.get("num_key_value_heads", engine.n_head_kv))
        self.e_head_dim = int(ecfg.get("head_dim", engine.head_dim))
        self.e_eps = float(ecfg.get("eps", engine.eps))
        self.e_q_dim = self.e_n_head_q * self.e_head_dim
        self.e_kv_dim = self.e_n_head_kv * self.e_head_dim

        self.e_norm_h = ckpt["norm_h"].to(dev, dtype=torch.bfloat16).contiguous()
        self.e_in_ln = ckpt["input_layernorm"].to(dev, dtype=torch.bfloat16).contiguous()
        self.e_post_ln = ckpt["post_attn_layernorm"].to(dev, dtype=torch.bfloat16).contiguous()
        self.e_final_norm = ckpt["final_norm"].to(dev, dtype=torch.bfloat16).contiguous()

        self.fc_q4 = ckpt["fc_fuse.q4"].to(dev, non_blocking=True).contiguous()
        self.fc_sc = ckpt["fc_fuse.sc"].to(dev, non_blocking=True).contiguous()
        self.fc_mn = ckpt["fc_fuse.mn"].to(dev, non_blocking=True).contiguous()

        qkv_q4 = ckpt["qkv_proj.q4"].to(dev, non_blocking=True).contiguous()
        qkv_sc = ckpt["qkv_proj.sc"].to(dev, non_blocking=True).contiguous()
        qkv_mn = ckpt["qkv_proj.mn"].to(dev, non_blocking=True).contiguous()
        q_end = self.e_q_dim
        k_end = q_end + self.e_kv_dim
        self.eq_q4, self.eq_sc, self.eq_mn = qkv_q4[:q_end], qkv_sc[:q_end], qkv_mn[:q_end]
        self.ek_q4, self.ek_sc, self.ek_mn = qkv_q4[q_end:k_end], qkv_sc[q_end:k_end], qkv_mn[q_end:k_end]
        self.ev_q4, self.ev_sc, self.ev_mn = qkv_q4[k_end:], qkv_sc[k_end:], qkv_mn[k_end:]

        self.eo_q4 = ckpt["o_proj.q4"].to(dev, non_blocking=True).contiguous()
        self.eo_sc = ckpt["o_proj.sc"].to(dev, non_blocking=True).contiguous()
        self.eo_mn = ckpt["o_proj.mn"].to(dev, non_blocking=True).contiguous()

        self.eg_q4 = ckpt["gate_proj.q4"].to(dev, non_blocking=True).contiguous()
        self.eg_sc = ckpt["gate_proj.sc"].to(dev, non_blocking=True).contiguous()
        self.eg_mn = ckpt["gate_proj.mn"].to(dev, non_blocking=True).contiguous()

        self.eu_q4 = ckpt["up_proj.q4"].to(dev, non_blocking=True).contiguous()
        self.eu_sc = ckpt["up_proj.sc"].to(dev, non_blocking=True).contiguous()
        self.eu_mn = ckpt["up_proj.mn"].to(dev, non_blocking=True).contiguous()

        self.ed_q4 = ckpt["down_proj.q4"].to(dev, non_blocking=True).contiguous()
        self.ed_sc = ckpt["down_proj.sc"].to(dev, non_blocking=True).contiguous()
        self.ed_mn = ckpt["down_proj.mn"].to(dev, non_blocking=True).contiguous()

        self.hot16k_ids = ckpt["hot16k_ids"].to(dev, dtype=torch.int32).contiguous()
        self.n_hot = int(self.hot16k_ids.numel())
        self.hot_lm_q4 = ckpt["hot16k_lm.q4"].to(dev, non_blocking=True).contiguous()
        self.hot_lm_sc = ckpt["hot16k_lm.sc"].to(dev, non_blocking=True).contiguous()
        self.hot_lm_mn = ckpt["hot16k_lm.mn"].to(dev, non_blocking=True).contiguous()
        del ckpt

        # 2. Tiny 1-layer Native INT4 EAGLE KV Cache (4096-token sliding window = ~4.8 MiB!)
        self.e_max_pages = (self.max_eagle_ctx + 31) // 32
        self._e_k_int4 = torch.zeros((self.max_eagle_ctx, self.e_n_head_kv, self.e_head_dim // 2), device=dev, dtype=torch.uint8)
        self._e_v_int4 = torch.zeros((self.max_eagle_ctx, self.e_n_head_kv, self.e_head_dim // 2), device=dev, dtype=torch.uint8)
        self._e_k_sc = torch.ones((self.max_eagle_ctx, self.e_n_head_kv, self.e_head_dim // 32), device=dev, dtype=torch.float16)
        self._e_v_sc = torch.ones((self.max_eagle_ctx, self.e_n_head_kv, self.e_head_dim // 32), device=dev, dtype=torch.float16)
        self._e_k_pmin = torch.zeros((self.e_max_pages, self.e_n_head_kv, self.e_head_dim), device=dev, dtype=torch.int8)
        self._e_k_pmax = torch.zeros((self.e_max_pages, self.e_n_head_kv, self.e_head_dim), device=dev, dtype=torch.int8)
        self._e_k_psc = torch.ones((self.e_max_pages, self.e_n_head_kv), device=dev, dtype=torch.float16)
        self._e_sel_pages = torch.empty((self.e_n_head_kv, 40), device=dev, dtype=torch.int32)
        self._e_d_n_pages = torch.zeros((1,), device=dev, dtype=torch.int32)

        # 3. Static EAGLE K=3 Draft Scratch Buffers (< 1 MiB!)
        H = self.e_hidden
        self._d_eagle_pos = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._eagle_tok_cur = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._eagle_h_cur = torch.empty((H,), device=dev, dtype=torch.bfloat16)
        self._eagle_cat_bf16 = torch.empty((2 * H,), device=dev, dtype=torch.bfloat16)
        self._eagle_x = torch.empty((H,), device=dev, dtype=torch.bfloat16)
        self._eagle_x_q8_3072 = torch.empty(((H // 32) * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)
        self._eagle_x_q8_6144 = torch.empty(((2 * H // 32) * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)
        self._eagle_mlp_q8 = torch.empty(((self.e_inter // 32) * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)
        self._hot_logits = torch.empty((self.n_hot,), device=dev, dtype=torch.bfloat16)
        self._draft_toks = torch.zeros((self.K,), device=dev, dtype=torch.int32)

        # 4. Static M=4 Full 44-Layer Verification Scratch Buffers (< 6 MiB!)
        Q = engine.q_dim
        I = engine.intermediate_size
        V = engine.vocab_size
        self._verify_in_ids = torch.zeros((self.M,), device=dev, dtype=torch.int32)
        self._d_pos_m4 = torch.zeros((self.M, 1), device=dev, dtype=torch.int32)
        self._pos_offsets_m4 = torch.arange(self.M, device=dev, dtype=torch.int32).unsqueeze(1)

        self._h_m4 = torch.empty((self.M, H), device=dev, dtype=torch.bfloat16)
        self._x_q8_3072_m4 = torch.empty((self.M, (H // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._x_q8_6144_m4 = torch.empty((self.M, (Q // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._mlp_q8_m4 = torch.empty((self.M, (I // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._q_m4 = torch.empty((self.M, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._k_m4 = torch.empty((self.M, engine.n_head_kv, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._v_m4 = torch.empty((self.M, engine.n_head_kv, engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._q_rot_m4 = torch.empty((self.M, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.float32)
        self._verify_attn_scratch = GQA6Int4VerifyM4Scratch(dev, n_head_q=engine.n_head_q, head_dim=engine.head_dim, n_splits=16)
        self._logits_m4 = torch.empty((self.M, V), device=dev, dtype=torch.bfloat16)
        self._target_toks_m4 = torch.zeros((self.M,), device=dev, dtype=torch.int32)

        # CUDAGraphs (shared pool!)
        self._graph_pool = None
        self.graph_eagle_draft_k3: Optional[torch.cuda.CUDAGraph] = None
        self.graph_verify_m4: Optional[torch.cuda.CUDAGraph] = None
        self._graphs_captured = False
        self.eagle_pos = 0

        if self.verbose:
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(
                f"[NanbeigeEagleSpec] Loaded {os.path.basename(eagle_ckpt)} (I_eagle={self.e_inter}, "
                f"hot={self.n_hot}, K={self.K}, M={self.M}) | VRAM={vram_gib:.3f} GiB",
                flush=True,
            )

    def reset_eagle_state(self) -> None:
        self._d_eagle_pos.zero_()
        self.eagle_pos = 0

    # -------------------------------------------------------------------------
    # Static Graph Bodies (100% CUDAGraph-Safe, ZERO CPU Syncs!)
    # -------------------------------------------------------------------------

    def _run_eagle_1step(self, k_slot: int) -> None:
        """Execute 1 ultra-fast autoregressive EAGLE draft step (`~0.33 ms`) into `_draft_toks[k_slot]`."""
        eng = self.engine
        H = self.e_hidden

        # 1. Fuse [RMSNorm(h_cur), embed(tok_cur)] -> [6144] -> fc_fuse -> [3072]
        rmsnorm_bf16(self._eagle_h_cur, self.e_norm_h, self._eagle_cat_bf16[:H], eps=self.e_eps)
        embed_q4_1_lookup(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._eagle_tok_cur, self._eagle_cat_bf16[H:], K=H)
        quantize_x_q8_1(self._eagle_cat_bf16, self._eagle_x_q8_6144)
        q4_1_dp4a_gemv(self.fc_q4, self.fc_sc, self.fc_mn, self._eagle_x_q8_6144, self._eagle_x, N=H, K=2 * H)

        # 2. 1-Layer EAGLE Self-Attention (GQA 48Q/8KV, INT4 KV, Wave 4 zero-glue fusions!)
        rmsnorm_q8_1_vec4(self._eagle_x, self.e_in_ln, self._eagle_x_q8_3072, eps=self.e_eps)
        q4_1_fused_qkv_gemv(
            self.eq_q4, self.eq_sc, self.eq_mn,
            self.ek_q4, self.ek_sc, self.ek_mn,
            self.ev_q4, self.ev_sc, self.ev_mn,
            self._eagle_x_q8_3072,
            eng._q_bf16, eng._k_bf16, eng._v_bf16,
            q_dim=self.e_q_dim, kv_dim=self.e_kv_dim, K=H,
        )
        rope_kv_int4_write_quest_quant_q_dpos(
            eng._q_bf16, eng._k_bf16, eng._v_bf16,
            eng.rope_cos, eng.rope_sin,
            self._e_k_int4, self._e_v_int4, self._e_k_sc, self._e_v_sc,
            self._e_k_pmin, self._e_k_pmax, self._e_k_psc,
            self._d_eagle_pos, eng._q_rot, eng._attn_scratch,
            n_head_q=self.e_n_head_q, n_head_kv=self.e_n_head_kv,
        )
        quest_page_select_fast_dpos(
            eng._q_rot, self._e_k_pmin, self._e_k_pmax, self._e_k_psc,
            self._d_eagle_pos, self._e_sel_pages, self._e_d_n_pages,
            top_p=32, sink_pages=2, local_pages=6, n_head_kv=self.e_n_head_kv,
        )
        gqa6_int4_sparse_attn_q8_out_dpos(
            self._e_k_int4, self._e_v_int4, self._e_k_sc, self._e_v_sc,
            self._e_sel_pages, self._e_d_n_pages, self._d_eagle_pos,
            self._eagle_x_q8_6144, scratch=eng._attn_scratch,
            n_head_q=self.e_n_head_q, n_head_kv=self.e_n_head_kv, n_splits=16,
        )
        q4_1_gemv_add_res(self.eo_q4, self.eo_sc, self.eo_mn, self._eagle_x_q8_6144, self._eagle_x, N=H, K=self.e_q_dim)

        # 3. 1-Layer EAGLE Slim SwiGLU MLP (I_eagle = 4096)
        rmsnorm_q8_1_vec4(self._eagle_x, self.e_post_ln, self._eagle_x_q8_3072, eps=self.e_eps)
        q4_1_fused_gate_up_swiglu_q8_1(
            self.eg_q4, self.eg_sc, self.eg_mn,
            self.eu_q4, self.eu_sc, self.eu_mn,
            self._eagle_x_q8_3072, self._eagle_mlp_q8,
            N=self.e_inter, K=H,
        )
        q4_1_gemv_add_res(self.ed_q4, self.ed_sc, self.ed_mn, self._eagle_mlp_q8, self._eagle_x, N=H, K=self.e_inter)
        rmsnorm_bf16(self._eagle_x, self.e_final_norm, self._eagle_h_cur, eps=self.e_eps)

        # 4. Hot-16K Q4_1 Draft LM Head (`~0.10 ms`!) -> map index via hot16k_ids
        quantize_x_q8_1(self._eagle_h_cur, self._eagle_x_q8_3072)
        q4_1_dp4a_gemv(
            self.hot_lm_q4, self.hot_lm_sc, self.hot_lm_mn,
            self._eagle_x_q8_3072, self._hot_logits, N=self.n_hot, K=H,
        )
        best_hot = torch.argmax(self._hot_logits, dim=0).view(1)
        tok_id = self.hot16k_ids.index_select(0, best_hot)
        self._eagle_tok_cur.copy_(tok_id)
        self._draft_toks[k_slot : k_slot + 1].copy_(tok_id)
        advance_d_pos(self._d_eagle_pos)

    def _run_eagle_draft_k3_in_graph(self) -> None:
        for k in range(self.K):
            self._run_eagle_1step(k)

    def _run_verify_m4_in_graph(self) -> None:
        """1-Read `M=4` Full 44-Layer Exact Wave 4 Turbo Verification -> `_target_toks_m4 [4]` + `_h_m4 [4, 3072]`."""
        eng = self.engine
        M = self.M

        # 1. Embed all 4 input tokens [last_accepted_tok, d0, d1, d2] -> _h_m4 [4, 3072]
        for m in range(M):
            embed_q4_1_lookup(eng.emb_q4, eng.emb_sc, eng.emb_mn, self._verify_in_ids[m : m + 1], self._h_m4[m], K=eng.hidden_size)

        # 2. Loop 0 (kv_l = 0..21) and Loop 1 (kv_l = 22..43) with 1-Read T=4 weight reuse!
        for loop_idx in range(eng.num_loops):
            kv_base = loop_idx * eng.num_layers
            for il in range(eng.num_layers):
                lw = eng.layers[il]
                kv_l = kv_base + il

                rmsnorm_q8_1_vec4(self._h_m4, lw.input_layernorm, self._x_q8_3072_m4, eps=eng.eps)
                q4_1_fused_qkv_gemv(
                    lw.wq_q4, lw.wq_sc, lw.wq_mn,
                    lw.wk_q4, lw.wk_sc, lw.wk_mn,
                    lw.wv_q4, lw.wv_sc, lw.wv_mn,
                    self._x_q8_3072_m4,
                    self._q_m4, self._k_m4, self._v_m4,
                    q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
                )

                if loop_idx == 0:
                    pmin, pmax, psc = eng.k_pmin[il], eng.k_pmax[il], eng.k_psc[il]
                else:
                    pmin, pmax, psc = eng._dummy_pmin, eng._dummy_pmax, eng._dummy_psc

                # Write RoPE'd INT4 KV for all 4 tokens at pos..pos+3
                for m in range(M):
                    rope_kv_int4_write_quest_dpos(
                        self._q_m4[m], self._k_m4[m], self._v_m4[m],
                        eng.rope_cos, eng.rope_sin,
                        eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                        pmin, pmax, psc,
                        self._d_pos_m4[m], self._q_rot_m4[m],
                        n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                    )

                # Select Quest pages ONCE on Loop 0 for token 0 (shared across all 4 tokens & with Loop 1!)
                if loop_idx == 0:
                    quest_page_select_fast_dpos(
                        self._q_rot_m4[0], pmin, pmax, psc,
                        self._d_pos_m4[0], eng._sel_pages_loop0[il], eng._d_n_pages_loop0[il],
                        top_p=eng.quest_top_p, sink_pages=eng.quest_sink_pages,
                        local_pages=eng.quest_local_pages, n_head_kv=eng.n_head_kv,
                    )

                # 4x Shared-KV Causal Verification Attention -> direct BlockQ8_1 [4, 192*36]!
                gqa6_int4_verify_m4_sparse_attn_dpos(
                    self._q_rot_m4,
                    eng.k_int4[kv_l], eng.v_int4[kv_l], eng.k_sc[kv_l], eng.v_sc[kv_l],
                    eng._sel_pages_loop0[il], eng._d_n_pages_loop0[il], self._d_pos_m4[0],
                    self._x_q8_6144_m4, scratch_m4=self._verify_attn_scratch,
                    n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv, n_splits=16,
                )

                # 1-Read T=4 O_proj + Residual Add
                q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, self._x_q8_6144_m4, self._h_m4, N=eng.hidden_size, K=eng.q_dim)

                # 1-Read T=4 MLP (Hybrid-18L Q3_1 G64 or Edge Q4_1!)
                rmsnorm_q8_1_vec4(self._h_m4, lw.post_attn_layernorm, self._x_q8_3072_m4, eps=eng.eps)
                if eng.use_wave4_turbo and lw.is_q3_mlp:
                    q3_1_g64_fused_gate_up_swiglu_q8_1(
                        lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn,
                        lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn,
                        self._x_q8_3072_m4, out_q8_10752=self._mlp_q8_m4,
                        N=eng.intermediate_size, K=eng.hidden_size,
                    )
                    q3_1_g64_gemv_add_res(
                        lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn,
                        self._mlp_q8_m4, self._h_m4, N=eng.hidden_size, K=eng.intermediate_size,
                    )
                else:
                    q4_1_fused_gate_up_swiglu_q8_1(
                        lw.wg_q4, lw.wg_sc, lw.wg_mn,
                        lw.wu_q4, lw.wu_sc, lw.wu_mn,
                        self._x_q8_3072_m4, out_q8_10752=self._mlp_q8_m4,
                        N=eng.intermediate_size, K=eng.hidden_size,
                    )
                    q4_1_gemv_add_res(
                        lw.wd_q4, lw.wd_sc, lw.wd_mn,
                        self._mlp_q8_m4, self._h_m4, N=eng.hidden_size, K=eng.intermediate_size,
                    )

            if (not eng.skip_loop_final_norm) or (loop_idx == eng.num_loops - 1):
                rmsnorm_bf16(self._h_m4, eng.final_norm_bf16, self._h_m4, eps=eng.eps)

        # 3. 1-Read T=4 Full Exact 166,144-Vocab Q4_1 LM Head -> _target_toks_m4 [4]
        quantize_x_q8_1(self._h_m4, self._x_q8_3072_m4)
        q4_1_dp4a_gemv(
            eng.lm_q4, eng.lm_sc, eng.lm_mn,
            self._x_q8_3072_m4, self._logits_m4, N=eng.vocab_size, K=eng.hidden_size,
        )
        self._target_toks_m4.copy_(torch.argmax(self._logits_m4, dim=-1))

    # -------------------------------------------------------------------------
    # CUDAGraph Capture (Shared Pool)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def capture_graphs(self) -> None:
        t0 = time.perf_counter()
        dev = self.device
        eng = self.engine
        eng.reset_state()
        self.reset_eagle_state()

        self._eagle_h_cur.zero_()
        self._eagle_tok_cur.fill_(1)
        self._verify_in_ids.fill_(1)
        self._d_pos_m4.copy_(self._pos_offsets_m4)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._d_eagle_pos.zero_()
                self._run_eagle_draft_k3_in_graph()
                self._d_pos_m4.copy_(self._pos_offsets_m4)
                self._run_verify_m4_in_graph()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        self._graph_pool = eng._graph_pool if eng._graph_pool is not None else torch.cuda.graph_pool_handle()

        self._d_eagle_pos.zero_()
        self.graph_eagle_draft_k3 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_eagle_draft_k3, pool=self._graph_pool):
            self._run_eagle_draft_k3_in_graph()

        self._d_pos_m4.copy_(self._pos_offsets_m4)
        self.graph_verify_m4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_verify_m4, pool=self._graph_pool):
            self._run_verify_m4_in_graph()

        torch.cuda.synchronize(dev)
        self._graphs_captured = True
        eng.reset_state()
        self.reset_eagle_state()

        if self.verbose:
            dt = time.perf_counter() - t0
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(f"[NanbeigeEagleSpec] Captured 2 CUDAGraphs (K={self.K}, M={self.M}) in {dt:.2f}s | VRAM={vram_gib:.3f} GiB", flush=True)

    # -------------------------------------------------------------------------
    # Lossless Speculative Cycle & Generation (`EXACT=True`!)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def spec_cycle(
        self,
        last_tok: int,
        history: Sequence[int],
    ) -> Tuple[List[int], int, bool]:
        """Run 1 lossless EAGLE+Suffix speculative cycle -> `(emitted_exact_tokens, n_acc_drafts, used_suffix)`."""
        eng = self.engine
        pos = eng.cur_pos

        # 1. Draft K=3 tokens (Zero-cost Suffix Matcher first, else ~1.0 ms EAGLE K=3 CUDAGraph!)
        suffix_drafts = _suffix_ngram_match(history, K=self.K, ngram=3) if self.use_suffix else None
        if suffix_drafts is not None:
            drafts = suffix_drafts
            used_suffix = True
            self._verify_in_ids[0].fill_(int(last_tok))
            self._verify_in_ids[1].fill_(int(drafts[0]))
            self._verify_in_ids[2].fill_(int(drafts[1]))
            self._verify_in_ids[3].fill_(int(drafts[2]))
        else:
            used_suffix = False
            # Keep EAGLE position inside its 4096-token sliding KV window
            if self.eagle_pos + self.K >= self.max_eagle_ctx:
                self.eagle_pos = 0
            self._d_eagle_pos.fill_(self.eagle_pos)
            self._eagle_tok_cur.fill_(int(last_tok))
            self.graph_eagle_draft_k3.replay()
            drafts = self._draft_toks.tolist()
            self._verify_in_ids[0].fill_(int(last_tok))
            self._verify_in_ids[1:4].copy_(self._draft_toks)

        # 2. 1-Read M=4 Full 44-Layer Exact Verification!
        torch.add(self._pos_offsets_m4, int(pos), out=self._d_pos_m4)
        self.graph_verify_m4.replay()
        targets = self._target_toks_m4.tolist()

        # 3. Standard Exact Rejection Sampling (`EXACT=True`!)
        emitted: List[int] = []
        n_acc_drafts = 0
        for k in range(self.K):
            t_k = int(targets[k])
            emitted.append(t_k)
            if t_k == int(drafts[k]):
                n_acc_drafts += 1
            else:
                break
        else:
            # All K drafts matched -> free bonus token targets[K]!
            emitted.append(int(targets[self.K]))

        n_emitted = len(emitted)  # 1..4
        eng.cur_pos = pos + n_emitted
        eng._d_pos.fill_(eng.cur_pos)
        self.eagle_pos = min(self.eagle_pos + n_emitted, self.max_eagle_ctx - self.K - 1)
        # Prime next EAGLE cycle with exact target Loop-1 hidden state of the last accepted token!
        self._eagle_h_cur.copy_(self._h_m4[n_emitted - 1])
        return emitted, n_acc_drafts, used_suffix

    @torch.inference_mode()
    def generate_eagle(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        prompt_ids: Optional[Sequence[int]] = None,
        stop_on_eos: bool = True,
    ) -> Dict[str, Any]:
        """100% Exact (`EXACT=True`) Wave 5 Nanbeige-EAGLE (`K=3, M=4`) generation."""
        eng = self.engine
        if not eng._graphs_captured:
            eng.capture_cudagraphs(u_steps=16)
        if not self._graphs_captured:
            self.capture_graphs()

        ids = list(prompt_ids) if prompt_ids is not None else eng.format_prompt(prompt_text)
        if not ids:
            ids = [eng.eos_token_id]

        eng.reset_state()
        self.reset_eagle_state()

        # Prefill prompt via exact U=1 graph (leaves eng._h = exact final Loop-1 hidden state!)
        t_pf0 = time.perf_counter()
        next_tok = int(ids[-1])
        for tid in ids:
            next_tok = eng.decode_step(int(tid))
        self._eagle_h_cur.copy_(eng._h)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        gen_ids: List[int] = [next_tok]
        history: List[int] = list(ids) + [next_tok]
        cycles = 0
        total_acc_drafts = 0
        total_emitted_spec = 0
        suffix_hits = 0

        t_dec0 = time.perf_counter()
        while len(gen_ids) < max_new_tokens:
            if stop_on_eos and gen_ids[-1] == eng.eos_token_id:
                break
            if eng.cur_pos + self.M >= eng.max_ctx:
                break
            emitted, n_acc, used_suf = self.spec_cycle(gen_ids[-1], history)
            cycles += 1
            total_acc_drafts += n_acc
            total_emitted_spec += len(emitted)
            if used_suf:
                suffix_hits += 1
            for tok in emitted:
                gen_ids.append(tok)
                history.append(tok)
                if len(gen_ids) >= max_new_tokens or (stop_on_eos and tok == eng.eos_token_id):
                    break

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0

        gen_ids = gen_ids[:max_new_tokens]
        spec_tokens = max(1, len(gen_ids) - 1)
        alpha = total_acc_drafts / max(1, cycles * self.K)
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
            "suffix_cycles": suffix_hits,
            "alpha": round(alpha, 4),
            "tau": round(tau, 3),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
        }

    @torch.inference_mode()
    def bench_context_latencies(
        self,
        target_ctx: int,
        tau_avg: float = 2.5,
        warmup_iters: int = 4,
        bench_iters: int = 20,
    ) -> Dict[str, Any]:
        """Measure exact `ms_draft_k3` & `ms_verify_m4` at `target_ctx` -> effective `tok/s = tau / (ms_d + ms_v)`."""
        eng = self.engine
        if not self._graphs_captured:
            self.capture_graphs()

        ctx_eff = min(target_ctx, eng.max_ctx - 64)
        eng.seed_kv_context(ctx_eff)
        self.reset_eagle_state()
        self._eagle_h_cur.normal_(0.0, 0.1)
        self._eagle_tok_cur.fill_(1)
        self._verify_in_ids.fill_(1)
        torch.add(self._pos_offsets_m4, int(ctx_eff), out=self._d_pos_m4)

        # 1. Measure EAGLE K=3 Draft Graph latency
        for _ in range(warmup_iters):
            self._d_eagle_pos.fill_(128)
            self.graph_eagle_draft_k3.replay()
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for _ in range(bench_iters):
            self._d_eagle_pos.fill_(128)
            self.graph_eagle_draft_k3.replay()
        torch.cuda.synchronize(self.device)
        ms_draft = (time.perf_counter() - t0) * 1000.0 / bench_iters

        # 2. Measure 1-Read M=4 Full 44-Layer Verification Graph latency
        for _ in range(warmup_iters):
            self.graph_verify_m4.replay()
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for _ in range(bench_iters):
            self.graph_verify_m4.replay()
        torch.cuda.synchronize(self.device)
        ms_verify = (time.perf_counter() - t0) * 1000.0 / bench_iters

        ms_cycle = ms_draft + ms_verify
        tok_s_eff = (tau_avg * 1000.0) / max(ms_cycle, 1e-9)
        ms_tok_eff = ms_cycle / max(tau_avg, 1e-9)
        return {
            "ctx": int(target_ctx),
            "ms_draft_k3": round(ms_draft, 2),
            "ms_verify_m4": round(ms_verify, 2),
            "ms_cycle": round(ms_cycle, 2),
            "tau_avg": round(tau_avg, 3),
            "ms_tok_effective": round(ms_tok_eff, 2),
            "tok_s_effective": round(tok_s_eff, 2),
        }
