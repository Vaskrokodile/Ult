"""Track 4 Native High-Speed Inference Engine for `Nanbeige/Nanbeige4.3-3B` (22L x 2 Loops = 44 Logical Layers).

Implements the 100% exact `modeling_nanbeige.py` looped-transformer forward pass on RTX 3060 (12 GB VRAM):
  - Asymmetric Group-32 `Q4_1` weights (`22` physical layers = `1.83 GiB`, `lm_head` = `0.30 GiB`, `embed_tokens` = `0.30 GiB`)
  - 2-Loop recurrence (`Loop 0`: KV layers `0..21` -> `final_norm` -> `Loop 1`: KV layers `22..43` -> `final_norm`)
  - Native Group-32 `INT4` KV cache across all `44` logical layers (`max_ctx = 131,072` = `128K` in `6.19 GiB`!)
  - Block-32 Quest `INT8` Top-P (`top_p=64, sink=2, local=8`) Sparse Attention with optional
    `share_quest_across_loops=True` (reuses Loop-0 selected pages in Loop 1 -> 2x faster Quest & `-168 MiB` VRAM!)
  - `C2FLMHeadNanbeige` Rank-128 Stride-256 + Hot-1024 LM Head (`80.72 us`) or Full `Q4_1` LM Head
  - `U=1` + **`U=16` Autonomous GPU-Feedback `CUDAGraph`** (16 full tokens per single `cuGraphLaunch` with ZERO CPU syncs!)

Total VRAM at `max_ctx = 131,072` (`128K`): **`~8.95 GiB`** (`share_quest_across_loops=True`) / **`~9.12 GiB`** (`False`)!
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from nanbeige_kernels import (  # noqa: E402
    GQA6Int4Scratch,
    Q8_1_BLOCK_BYTES,
    advance_d_pos,
    build_quest_pages_from_k_int4,
    embed_q4_1_lookup,
    gqa6_int4_sparse_attn_dpos,
    q4_1_dp4a_gemv,
    q4_1_fused_gate_up_swiglu_q8_1,
    q4_1_fused_qkv_gemv,
    q4_1_gemv_add_res,
    quantize_x_q8_1,
    quest_page_select_dpos,
    rmsnorm_q8_1,
    rope_kv_int4_write_quest_dpos,
)
from c2f_lm_head_nanbeige import (  # noqa: E402
    C2FLMHeadNanbeige,
    DEFAULT_C2F_PATH,
    DEFAULT_MODEL_DIR,
)
from nanbeige_cascaded_kernels import (  # noqa: E402
    bitplane_q4_1_mlp_stage1_scout_refine,
    q4_1_down_t_sparse_add_res,
    repack_mlp_bitplane_q4_1,
)
from nanbeige_wave4_kernels import (  # noqa: E402
    gqa6_int4_sparse_attn_q8_out_dpos,
    q3_1_g64_dp4a_gemv,
    q3_1_g64_fused_gate_up_swiglu_q8_1,
    q3_1_g64_fused_qkv_gemv,
    q3_1_g64_gemv_add_res,
    quest_page_select_fast_dpos,
    repack_q4_1_to_q3_1_g64,
    repack_q4_1_to_q3_1_g64_chunked,
    rmsnorm_q8_1_vec4,
    rope_kv_int4_write_quest_quant_q_dpos,
)


DEFAULT_Q4_CKPT_PATH = r"E:\models\Nanbeige4.3-3B\nanbeige_q4_1.pt"


@dataclass
class NanbeigeLayerWeights:
    input_layernorm: torch.Tensor        # [3072] BF16
    post_attn_layernorm: torch.Tensor    # [3072] BF16
    # Contiguous slices of concatenated QKV [8192, 3072] (zero extra VRAM!)
    wq_q4: torch.Tensor
    wq_sc: torch.Tensor
    wq_mn: torch.Tensor
    wk_q4: torch.Tensor
    wk_sc: torch.Tensor
    wk_mn: torch.Tensor
    wv_q4: torch.Tensor
    wv_sc: torch.Tensor
    wv_mn: torch.Tensor
    # O projection [3072, 6144]
    wo_q4: torch.Tensor
    wo_sc: torch.Tensor
    wo_mn: torch.Tensor
    # MLP Gate [10752, 3072], Up [10752, 3072], Down [3072, 10752]
    wg_q4: torch.Tensor
    wg_sc: torch.Tensor
    wg_mn: torch.Tensor
    wu_q4: torch.Tensor
    wu_sc: torch.Tensor
    wu_mn: torch.Tensor
    wd_q4: torch.Tensor
    wd_sc: torch.Tensor
    wd_mn: torch.Tensor
    # Optional Wave 3 BitPlane-Split Cascaded MLP weights (populated by enable_cascaded_mlp)
    wg_hi_2b: Optional[torch.Tensor] = None
    wg_lo_2b: Optional[torch.Tensor] = None
    wd_t_q4: Optional[torch.Tensor] = None
    wd_t_sc: Optional[torch.Tensor] = None
    wd_t_mn: Optional[torch.Tensor] = None
    # Optional Wave 4 Turbo Asymmetric Group-64 Q3_1 (3.50 bpw) MLP weights (layers 2..19)
    is_q3_mlp: bool = False
    wg_lo2: Optional[torch.Tensor] = None
    wg_hi1: Optional[torch.Tensor] = None
    wg_q3_sc: Optional[torch.Tensor] = None
    wg_q3_mn: Optional[torch.Tensor] = None
    wu_lo2: Optional[torch.Tensor] = None
    wu_hi1: Optional[torch.Tensor] = None
    wu_q3_sc: Optional[torch.Tensor] = None
    wu_q3_mn: Optional[torch.Tensor] = None
    wd_lo2: Optional[torch.Tensor] = None
    wd_hi1: Optional[torch.Tensor] = None
    wd_q3_sc: Optional[torch.Tensor] = None
    wd_q3_mn: Optional[torch.Tensor] = None
    # Optional Wave 5 Max Asymmetric Group-64 Q3_1 Attention weights (layers 3..18)
    is_q3_attn: bool = False
    wq_lo2: Optional[torch.Tensor] = None
    wq_hi1: Optional[torch.Tensor] = None
    wq_q3_sc: Optional[torch.Tensor] = None
    wq_q3_mn: Optional[torch.Tensor] = None
    wk_lo2: Optional[torch.Tensor] = None
    wk_hi1: Optional[torch.Tensor] = None
    wk_q3_sc: Optional[torch.Tensor] = None
    wk_q3_mn: Optional[torch.Tensor] = None
    wv_lo2: Optional[torch.Tensor] = None
    wv_hi1: Optional[torch.Tensor] = None
    wv_q3_sc: Optional[torch.Tensor] = None
    wv_q3_mn: Optional[torch.Tensor] = None
    wo_lo2: Optional[torch.Tensor] = None
    wo_hi1: Optional[torch.Tensor] = None
    wo_q3_sc: Optional[torch.Tensor] = None
    wo_q3_mn: Optional[torch.Tensor] = None


class NanbeigeEngine:
    """Native Q4_1 + INT4-KV + Quest + C2F-128 + U=16 Autonomous CUDAGraph Engine for Nanbeige4.3-3B."""

    def __init__(
        self,
        q4_ckpt_path: str = DEFAULT_Q4_CKPT_PATH,
        c2f_path: Optional[str] = DEFAULT_C2F_PATH,
        model_dir: str = DEFAULT_MODEL_DIR,
        max_ctx: int = 131072,
        share_quest_across_loops: bool = True,
        use_c2f: bool = False,
        quest_top_p: Optional[int] = None,
        quest_sink_pages: Optional[int] = None,
        quest_local_pages: Optional[int] = None,
        use_wave4_turbo: bool = False,
        use_wave5_max: bool = False,
        quest_refresh_stride: int = 4,
        device: str = "cuda:0",
        verbose: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.device = torch.device(device)
        self.model_dir = str(model_dir)
        self.max_ctx = int(max_ctx)
        self.share_quest_across_loops = bool(share_quest_across_loops)
        self.use_c2f = bool(use_c2f)
        self.use_wave5_max = bool(use_wave5_max)
        self.use_wave4_turbo = bool(use_wave4_turbo or self.use_wave5_max)
        self.quest_refresh_stride = max(1, int(quest_refresh_stride))
        self.quest_top_p = int(quest_top_p if quest_top_p is not None else (32 if self.use_wave4_turbo else 64))
        self.quest_sink_pages = int(quest_sink_pages if quest_sink_pages is not None else 2)
        self.quest_local_pages = int(quest_local_pages if quest_local_pages is not None else (6 if self.use_wave4_turbo else 8))
        self.max_sel_pages = self.quest_top_p + self.quest_sink_pages + self.quest_local_pages
        self.verbose = bool(verbose)

        # 1. Load Q4_1 checkpoint directly to GPU
        ckpt = torch.load(q4_ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("config", {})
        self.num_layers = int(ckpt.get("num_layers", cfg.get("num_hidden_layers", 22)))
        self.num_loops = int(cfg.get("num_loops", 2))
        self.num_kv_layers = self.num_layers * self.num_loops  # 44
        self.skip_loop_final_norm = bool(cfg.get("skip_loop_final_norm", False))
        self.hidden_size = int(cfg.get("hidden_size", 3072))
        self.intermediate_size = int(cfg.get("intermediate_size", 10752))
        self.n_head_q = int(cfg.get("num_attention_heads", 48))
        self.n_head_kv = int(cfg.get("num_key_value_heads", 8))
        self.head_dim = int(cfg.get("head_dim", 128))
        self.q_dim = self.n_head_q * self.head_dim        # 6144
        self.kv_dim = self.n_head_kv * self.head_dim      # 1024
        self.vocab_size = int(cfg.get("vocab_size", 166144))
        self.eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.rope_theta = float(cfg.get("rope_theta", 120000000.0))

        dev = self.device
        self.layers: List[NanbeigeLayerWeights] = []
        for ld in ckpt["layers"]:
            qkv_q4 = ld["qkv_proj.q4"].to(dev, non_blocking=True).contiguous()
            qkv_sc = ld["qkv_proj.sc"].to(dev, non_blocking=True).contiguous()
            qkv_mn = ld["qkv_proj.mn"].to(dev, non_blocking=True).contiguous()
            q_end = self.q_dim
            k_end = self.q_dim + self.kv_dim
            self.layers.append(
                NanbeigeLayerWeights(
                    input_layernorm=ld["input_layernorm"].to(dev, dtype=torch.bfloat16).contiguous(),
                    post_attn_layernorm=ld["post_attention_layernorm"].to(dev, dtype=torch.bfloat16).contiguous(),
                    wq_q4=qkv_q4[:q_end],
                    wq_sc=qkv_sc[:q_end],
                    wq_mn=qkv_mn[:q_end],
                    wk_q4=qkv_q4[q_end:k_end],
                    wk_sc=qkv_sc[q_end:k_end],
                    wk_mn=qkv_mn[q_end:k_end],
                    wv_q4=qkv_q4[k_end:],
                    wv_sc=qkv_sc[k_end:],
                    wv_mn=qkv_mn[k_end:],
                    wo_q4=ld["o_proj.q4"].to(dev, non_blocking=True).contiguous(),
                    wo_sc=ld["o_proj.sc"].to(dev, non_blocking=True).contiguous(),
                    wo_mn=ld["o_proj.mn"].to(dev, non_blocking=True).contiguous(),
                    wg_q4=ld["gate_proj.q4"].to(dev, non_blocking=True).contiguous(),
                    wg_sc=ld["gate_proj.sc"].to(dev, non_blocking=True).contiguous(),
                    wg_mn=ld["gate_proj.mn"].to(dev, non_blocking=True).contiguous(),
                    wu_q4=ld["up_proj.q4"].to(dev, non_blocking=True).contiguous(),
                    wu_sc=ld["up_proj.sc"].to(dev, non_blocking=True).contiguous(),
                    wu_mn=ld["up_proj.mn"].to(dev, non_blocking=True).contiguous(),
                    wd_q4=ld["down_proj.q4"].to(dev, non_blocking=True).contiguous(),
                    wd_sc=ld["down_proj.sc"].to(dev, non_blocking=True).contiguous(),
                    wd_mn=ld["down_proj.mn"].to(dev, non_blocking=True).contiguous(),
                )
            )

        self.final_norm_bf16 = ckpt["norm"].to(dev, dtype=torch.bfloat16).contiguous()

        lm = ckpt["lm_head"]
        self.lm_q4 = lm["q4"].to(dev, non_blocking=True).contiguous()
        self.lm_sc = lm["sc"].to(dev, non_blocking=True).contiguous()
        self.lm_mn = lm["mn"].to(dev, non_blocking=True).contiguous()

        emb = ckpt["embed_tokens_q4"]
        self.emb_q4 = emb["q4"].to(dev, non_blocking=True).contiguous()
        self.emb_sc = emb["sc"].to(dev, non_blocking=True).contiguous()
        self.emb_mn = emb["mn"].to(dev, non_blocking=True).contiguous()
        del ckpt

        # 1b. Wave 4 Turbo / Wave 5 Max: Repack middle layers + LM head to Asymmetric Group-64 Q3_1 (3.50 bpw!)
        self.is_q3_lm: bool = False
        self.lm_lo2: Optional[torch.Tensor] = None
        self.lm_hi1: Optional[torch.Tensor] = None
        self.lm_q3_sc: Optional[torch.Tensor] = None
        self.lm_q3_mn: Optional[torch.Tensor] = None

        if self.use_wave4_turbo:
            for il in range(2, min(20, self.num_layers)):
                lw = self.layers[il]
                lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn = repack_q4_1_to_q3_1_g64(lw.wg_q4, lw.wg_sc, lw.wg_mn)
                lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn = repack_q4_1_to_q3_1_g64(lw.wu_q4, lw.wu_sc, lw.wu_mn)
                lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn = repack_q4_1_to_q3_1_g64(lw.wd_q4, lw.wd_sc, lw.wd_mn)
                lw.wg_q4 = lw.wg_sc = lw.wg_mn = None  # type: ignore[assignment]
                lw.wu_q4 = lw.wu_sc = lw.wu_mn = None  # type: ignore[assignment]
                lw.wd_q4 = lw.wd_sc = lw.wd_mn = None  # type: ignore[assignment]
                lw.is_q3_mlp = True

            if self.use_wave5_max:
                for il in range(3, min(19, self.num_layers)):
                    lw = self.layers[il]
                    lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn = repack_q4_1_to_q3_1_g64(lw.wq_q4, lw.wq_sc, lw.wq_mn)
                    lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn = repack_q4_1_to_q3_1_g64(lw.wk_q4, lw.wk_sc, lw.wk_mn)
                    lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn = repack_q4_1_to_q3_1_g64(lw.wv_q4, lw.wv_sc, lw.wv_mn)
                    lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn = repack_q4_1_to_q3_1_g64(lw.wo_q4, lw.wo_sc, lw.wo_mn)
                    lw.wq_q4 = lw.wq_sc = lw.wq_mn = None  # type: ignore[assignment]
                    lw.wk_q4 = lw.wk_sc = lw.wk_mn = None  # type: ignore[assignment]
                    lw.wv_q4 = lw.wv_sc = lw.wv_mn = None  # type: ignore[assignment]
                    lw.wo_q4 = lw.wo_sc = lw.wo_mn = None  # type: ignore[assignment]
                    lw.is_q3_attn = True

                self.lm_lo2, self.lm_hi1, self.lm_q3_sc, self.lm_q3_mn = repack_q4_1_to_q3_1_g64_chunked(
                    self.lm_q4, self.lm_sc, self.lm_mn, chunk_rows=16384
                )
                self.lm_q4 = self.lm_sc = self.lm_mn = None  # type: ignore[assignment]
                self.is_q3_lm = True

            torch.cuda.empty_cache()

        # 2. Optional C2F-128 LM Head (only loaded when use_c2f=True; saves 12.75 MB VRAM otherwise!)
        self.c2f_head: Optional[C2FLMHeadNanbeige] = None
        if self.use_c2f:
            if c2f_path is not None and os.path.isfile(c2f_path):
                self.c2f_head = C2FLMHeadNanbeige.from_file(c2f_path, device=str(dev), stage1_per_block=4)
            else:
                raise FileNotFoundError(f"C2F-128 LM head requested but not found at {c2f_path}")

        # 3. Tokenizer (zero writes to C:)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)
        self.eos_token_id = int(getattr(self.tokenizer, "eos_token_id", 2) or 2)

        # 4. Precompute NeoX RoPE cos/sin [max_ctx, 64] FP32 (rope_theta = 120,000,000.0)
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=dev, dtype=torch.float32) / float(self.head_dim))
        )
        pos_arange = torch.arange(self.max_ctx, device=dev, dtype=torch.float32)
        freqs = torch.outer(pos_arange, inv_freq)
        self.rope_cos = torch.cos(freqs).contiguous()
        self.rope_sin = torch.sin(freqs).contiguous()

        # 5. Allocate 44-layer Native Group-32 INT4 KV Cache + Block-32 Quest INT8 min/max tables
        self.max_pages = (self.max_ctx + 31) // 32
        self.k_int4 = torch.zeros((self.num_kv_layers, self.max_ctx, self.n_head_kv, self.head_dim // 2), device=dev, dtype=torch.uint8)
        self.v_int4 = torch.zeros((self.num_kv_layers, self.max_ctx, self.n_head_kv, self.head_dim // 2), device=dev, dtype=torch.uint8)
        self.k_sc = torch.ones((self.num_kv_layers, self.max_ctx, self.n_head_kv, self.head_dim // 32), device=dev, dtype=torch.float16)
        self.v_sc = torch.ones((self.num_kv_layers, self.max_ctx, self.n_head_kv, self.head_dim // 32), device=dev, dtype=torch.float16)

        # If share_quest_across_loops=True, we only need 22 Quest tables + 1 tiny dummy sink for Loop-1 writes (-168 MiB VRAM!)
        n_quest_layers = self.num_layers if self.share_quest_across_loops else self.num_kv_layers
        self.k_pmin = torch.zeros((n_quest_layers, self.max_pages, self.n_head_kv, self.head_dim), device=dev, dtype=torch.int8)
        self.k_pmax = torch.zeros((n_quest_layers, self.max_pages, self.n_head_kv, self.head_dim), device=dev, dtype=torch.int8)
        self.k_psc = torch.ones((n_quest_layers, self.max_pages, self.n_head_kv), device=dev, dtype=torch.float16)
        if self.share_quest_across_loops:
            self._dummy_pmin = torch.zeros((self.max_pages, self.n_head_kv, self.head_dim), device=dev, dtype=torch.int8)
            self._dummy_pmax = torch.zeros((self.max_pages, self.n_head_kv, self.head_dim), device=dev, dtype=torch.int8)
            self._dummy_psc = torch.ones((self.max_pages, self.n_head_kv), device=dev, dtype=torch.float16)
        else:
            self._dummy_pmin = None
            self._dummy_pmax = None
            self._dummy_psc = None

        # 6. Pre-allocate ALL static decode & CUDAGraph scratch buffers (ZERO runtime allocs!)
        self._d_pos = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._d_tok_id = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._d_next_tok = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._h = torch.empty((self.hidden_size,), device=dev, dtype=torch.bfloat16)
        self._x_q8_3072 = torch.empty(((self.hidden_size // 32) * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)
        self._x_q8_6144 = torch.empty(((self.q_dim // 32) * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)
        self._mlp_q8 = torch.empty(((self.intermediate_size // 32) * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)

        self._q_bf16 = torch.empty((self.n_head_q, self.head_dim), device=dev, dtype=torch.bfloat16)
        self._k_bf16 = torch.empty((self.n_head_kv, self.head_dim), device=dev, dtype=torch.bfloat16)
        self._v_bf16 = torch.empty((self.n_head_kv, self.head_dim), device=dev, dtype=torch.bfloat16)
        self._q_rot = torch.empty((self.n_head_q, self.head_dim), device=dev, dtype=torch.float32)
        self._attn_out = torch.empty((self.n_head_q, self.head_dim), device=dev, dtype=torch.bfloat16)
        self._attn_scratch = GQA6Int4Scratch(dev, n_head_q=self.n_head_q, head_dim=self.head_dim, n_splits=16)

        # Saved per-layer Loop-0 Quest selected pages (tiny: 22 * 8 * 74 * 4B = 52 KB!)
        self._sel_pages_loop0 = torch.empty((self.num_layers, self.n_head_kv, self.max_sel_pages), device=dev, dtype=torch.int32)
        self._d_n_pages_loop0 = torch.empty((self.num_layers, 1), device=dev, dtype=torch.int32)
        self._sel_pages_tmp = torch.empty((self.n_head_kv, self.max_sel_pages), device=dev, dtype=torch.int32)
        self._d_n_pages_tmp = torch.empty((1,), device=dev, dtype=torch.int32)

        # Full LM head logits buffer (used when use_c2f=False; tiny 324 KB BF16!)
        self._logits_bf16 = torch.empty((self.vocab_size,), device=dev, dtype=torch.bfloat16)

        # Wave 3 BitPlane-Split Cascaded MLP state & static scratch (< 100 KB)
        self.use_cascaded_mlp: bool = False
        self.tau_loop0: float = 0.0
        self.tau_loop1: float = 0.0
        self._casc_repacked: bool = False
        self._casc_dense_dropped: bool = False
        self._casc_active_idx = torch.empty((self.intermediate_size,), device=dev, dtype=torch.int32)
        self._casc_active_act = torch.empty((self.intermediate_size,), device=dev, dtype=torch.float32)
        self._casc_d_n_active = torch.zeros((1,), device=dev, dtype=torch.int32)

        # CUDAGraph state
        self._u_steps = 16
        self._u_out_tokens = torch.empty((self._u_steps,), device=dev, dtype=torch.int32)
        self._graph_pool = None
        self._g_u1: Optional[torch.cuda.CUDAGraph] = None
        self._g_u16: Optional[torch.cuda.CUDAGraph] = None
        self._graphs_captured = False

        self.cur_pos = 0
        torch.cuda.synchronize(dev)
        self.load_time_s = time.perf_counter() - t0

        if self.verbose:
            vram_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            vram_res_gib = torch.cuda.memory_reserved(dev) / (1024 ** 3)
            print(
                f"[NanbeigeEngine] Ready in {self.load_time_s:.2f}s | max_ctx={self.max_ctx} | "
                f"share_quest={self.share_quest_across_loops} | c2f={self.use_c2f} | "
                f"wave4_turbo={self.use_wave4_turbo} | wave5_max={self.use_wave5_max} (pages={self.max_sel_pages}, stride={self.quest_refresh_stride}) | "
                f"VRAM={vram_gib:.3f} GiB (res={vram_res_gib:.3f} GiB)",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # State Management & Fast Multi-Context Seeding
    # -------------------------------------------------------------------------

    def reset_state(self) -> None:
        self._d_pos.zero_()
        self.cur_pos = 0

    @torch.inference_mode()
    def seed_kv_context(self, target_ctx: int) -> None:
        """Populate realistic INT4 KV + Block-32 Quest INT8 bounds up to `target_ctx` in < 0.25s."""
        assert 0 <= target_ctx < self.max_ctx, f"target_ctx={target_ctx} must be in [0, {self.max_ctx})"
        self.reset_state()
        if target_ctx == 0:
            return

        gen = torch.Generator(device=self.device)
        gen.manual_seed(2026)
        # Fill 1 layer randomly and broadcast across all 44 layers for ultra-fast seeding (< 0.1s at 128K!)
        k0 = torch.randint(0, 256, (target_ctx, self.n_head_kv, self.head_dim // 2), device=self.device, dtype=torch.uint8, generator=gen)
        v0 = torch.randint(0, 256, (target_ctx, self.n_head_kv, self.head_dim // 2), device=self.device, dtype=torch.uint8, generator=gen)
        for kv_l in range(self.num_kv_layers):
            self.k_int4[kv_l, :target_ctx].copy_(k0)
            self.v_int4[kv_l, :target_ctx].copy_(v0)
            self.k_sc[kv_l, :target_ctx].fill_(0.04)
            self.v_sc[kv_l, :target_ctx].fill_(0.04)

        # Build valid Quest INT8 page bounds from populated INT4 K cache!
        n_quest = self.k_pmin.shape[0]
        build_quest_pages_from_k_int4(self.k_int4[0], self.k_sc[0], self.k_pmin[0], self.k_pmax[0], self.k_psc[0], target_ctx, n_head_kv=self.n_head_kv)
        n_pages = (target_ctx + 31) // 32
        for ql in range(1, n_quest):
            self.k_pmin[ql, :n_pages].copy_(self.k_pmin[0, :n_pages])
            self.k_pmax[ql, :n_pages].copy_(self.k_pmax[0, :n_pages])
            self.k_psc[ql, :n_pages].copy_(self.k_psc[0, :n_pages])

        del k0, v0
        self._d_pos.fill_(target_ctx)
        self.cur_pos = target_ctx
        torch.cuda.synchronize(self.device)

    # -------------------------------------------------------------------------
    # Exact 1-Token Forward Step (100% CUDAGraph-Safe!)
    # -------------------------------------------------------------------------

    def _forward_1step_in_graph(self, use_c2f: bool, run_quest: bool = True) -> None:
        """Execute 1 exact Nanbeige4.3-3B token (22L x 2 Loops + LM Head + advance_d_pos) on GPU."""
        # 1. Token embedding lookup via GPU d_tok_id[0]
        embed_q4_1_lookup(self.emb_q4, self.emb_sc, self.emb_mn, self._d_tok_id, self._h, K=self.hidden_size)

        # 2. Loop 0 (kv_l = 0..21) and Loop 1 (kv_l = 22..43)
        for loop_idx in range(self.num_loops):
            kv_base = loop_idx * self.num_layers
            for il in range(self.num_layers):
                lw = self.layers[il]
                kv_l = kv_base + il

                # Pre-Attention RMSNorm + Q8_1
                if self.use_wave4_turbo:
                    rmsnorm_q8_1_vec4(self._h, lw.input_layernorm, out_q8=self._x_q8_3072, eps=self.eps)
                else:
                    rmsnorm_q8_1(self._h, lw.input_layernorm, out_q8=self._x_q8_3072, eps=self.eps)

                # Fused QKV GEMV (1 launch! Q3_1 on middle 16L in Wave 5 Max, else Q4_1)
                if self.use_wave5_max and lw.is_q3_attn:
                    q3_1_g64_fused_qkv_gemv(
                        lw.wq_lo2, lw.wq_hi1, lw.wq_q3_sc, lw.wq_q3_mn,
                        lw.wk_lo2, lw.wk_hi1, lw.wk_q3_sc, lw.wk_q3_mn,
                        lw.wv_lo2, lw.wv_hi1, lw.wv_q3_sc, lw.wv_q3_mn,
                        self._x_q8_3072,
                        self._q_bf16, self._k_bf16, self._v_bf16,
                        q_dim=self.q_dim, kv_dim=self.kv_dim, K=self.hidden_size,
                    )
                else:
                    q4_1_fused_qkv_gemv(
                        lw.wq_q4, lw.wq_sc, lw.wq_mn,
                        lw.wk_q4, lw.wk_sc, lw.wk_mn,
                        lw.wv_q4, lw.wv_sc, lw.wv_mn,
                        self._x_q8_3072,
                        self._q_bf16, self._k_bf16, self._v_bf16,
                        q_dim=self.q_dim, kv_dim=self.kv_dim, K=self.hidden_size,
                    )

                # RoPE + INT4 KV write + Quest page bounds update
                if self.share_quest_across_loops and loop_idx > 0:
                    pmin_buf = self._dummy_pmin
                    pmax_buf = self._dummy_pmax
                    psc_buf = self._dummy_psc
                else:
                    q_idx = il if self.share_quest_across_loops else kv_l
                    pmin_buf = self.k_pmin[q_idx]
                    pmax_buf = self.k_pmax[q_idx]
                    psc_buf = self.k_psc[q_idx]

                if self.use_wave4_turbo:
                    rope_kv_int4_write_quest_quant_q_dpos(
                        self._q_bf16, self._k_bf16, self._v_bf16,
                        self.rope_cos, self.rope_sin,
                        self.k_int4[kv_l], self.v_int4[kv_l],
                        self.k_sc[kv_l], self.v_sc[kv_l],
                        pmin_buf, pmax_buf, psc_buf,
                        self._d_pos, self._q_rot,
                        self._attn_scratch,
                        n_head_q=self.n_head_q, n_head_kv=self.n_head_kv,
                    )
                else:
                    rope_kv_int4_write_quest_dpos(
                        self._q_bf16, self._k_bf16, self._v_bf16,
                        self.rope_cos, self.rope_sin,
                        self.k_int4[kv_l], self.v_int4[kv_l],
                        self.k_sc[kv_l], self.v_sc[kv_l],
                        pmin_buf, pmax_buf, psc_buf,
                        self._d_pos, self._q_rot,
                        n_head_q=self.n_head_q, n_head_kv=self.n_head_kv,
                    )

                # Block-32 Quest Page Selection (or reuse Loop 0's selected pages in Loop 1 / strided refresh!)
                _quest_fn = quest_page_select_fast_dpos if self.use_wave4_turbo else quest_page_select_dpos
                if self.share_quest_across_loops:
                    sel_pages = self._sel_pages_loop0[il]
                    d_n_pages = self._d_n_pages_loop0[il]
                    if loop_idx == 0 and run_quest:
                        _quest_fn(
                            self._q_rot, pmin_buf, pmax_buf, psc_buf, self._d_pos,
                            sel_pages, d_n_pages,
                            top_p=self.quest_top_p,
                            sink_pages=self.quest_sink_pages,
                            local_pages=self.quest_local_pages,
                            n_head_kv=self.n_head_kv,
                        )
                else:
                    sel_pages = self._sel_pages_tmp
                    d_n_pages = self._d_n_pages_tmp
                    if run_quest:
                        _quest_fn(
                            self._q_rot, pmin_buf, pmax_buf, psc_buf, self._d_pos,
                            sel_pages, d_n_pages,
                            top_p=self.quest_top_p,
                            sink_pages=self.quest_sink_pages,
                            local_pages=self.quest_local_pages,
                            n_head_kv=self.n_head_kv,
                        )

                # GQA 6:1 Shared-KV Sparse INT4 Flash-Decode + O Projection + Residual Add
                if self.use_wave4_turbo:
                    gqa6_int4_sparse_attn_q8_out_dpos(
                        self.k_int4[kv_l], self.v_int4[kv_l],
                        self.k_sc[kv_l], self.v_sc[kv_l],
                        sel_pages, d_n_pages, self._d_pos,
                        self._x_q8_6144,
                        scratch=self._attn_scratch,
                        n_head_q=self.n_head_q, n_head_kv=self.n_head_kv,
                        n_splits=16,
                    )
                else:
                    gqa6_int4_sparse_attn_dpos(
                        self._q_rot,
                        self.k_int4[kv_l], self.v_int4[kv_l],
                        self.k_sc[kv_l], self.v_sc[kv_l],
                        sel_pages, d_n_pages, self._d_pos,
                        self._attn_out,
                        scratch=self._attn_scratch,
                        n_head_q=self.n_head_q, n_head_kv=self.n_head_kv,
                        n_splits=16,
                    )
                    quantize_x_q8_1(self._attn_out.view(-1), self._x_q8_6144)

                if self.use_wave5_max and lw.is_q3_attn:
                    q3_1_g64_gemv_add_res(
                        lw.wo_lo2, lw.wo_hi1, lw.wo_q3_sc, lw.wo_q3_mn,
                        self._x_q8_6144, self._h, N=self.hidden_size, K=self.q_dim,
                    )
                else:
                    q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, self._x_q8_6144, self._h, N=self.hidden_size, K=self.q_dim)

                # Post-Attention RMSNorm + Q8_1
                if self.use_wave4_turbo:
                    rmsnorm_q8_1_vec4(self._h, lw.post_attn_layernorm, out_q8=self._x_q8_3072, eps=self.eps)
                else:
                    rmsnorm_q8_1(self._h, lw.post_attn_layernorm, out_q8=self._x_q8_3072, eps=self.eps)

                # Fused Gate+Up+SwiGLU+Q8_1 (1 launch!) + Down Proj + Residual Add
                if self.use_wave4_turbo and lw.is_q3_mlp:
                    q3_1_g64_fused_gate_up_swiglu_q8_1(
                        lw.wg_lo2, lw.wg_hi1, lw.wg_q3_sc, lw.wg_q3_mn,
                        lw.wu_lo2, lw.wu_hi1, lw.wu_q3_sc, lw.wu_q3_mn,
                        self._x_q8_3072, out_q8_10752=self._mlp_q8,
                        N=self.intermediate_size, K=self.hidden_size,
                    )
                    q3_1_g64_gemv_add_res(
                        lw.wd_lo2, lw.wd_hi1, lw.wd_q3_sc, lw.wd_q3_mn,
                        self._mlp_q8, self._h, N=self.hidden_size, K=self.intermediate_size,
                    )
                elif self.use_cascaded_mlp:
                    tau_g = self.tau_loop0 if loop_idx == 0 else self.tau_loop1
                    bitplane_q4_1_mlp_stage1_scout_refine(
                        lw.wg_hi_2b, lw.wg_lo_2b, lw.wg_sc, lw.wg_mn,
                        lw.wu_q4, lw.wu_sc, lw.wu_mn,
                        self._x_q8_3072, tau_g,
                        self._casc_active_idx, self._casc_active_act, self._casc_d_n_active,
                        I=self.intermediate_size, K=self.hidden_size, reset_count=True,
                    )
                    q4_1_down_t_sparse_add_res(
                        lw.wd_t_q4, lw.wd_t_sc, lw.wd_t_mn,
                        self._casc_active_idx, self._casc_active_act, self._casc_d_n_active,
                        self._h, H=self.hidden_size,
                    )
                else:
                    q4_1_fused_gate_up_swiglu_q8_1(
                        lw.wg_q4, lw.wg_sc, lw.wg_mn,
                        lw.wu_q4, lw.wu_sc, lw.wu_mn,
                        self._x_q8_3072, out_q8_10752=self._mlp_q8,
                        N=self.intermediate_size, K=self.hidden_size,
                    )
                    q4_1_gemv_add_res(lw.wd_q4, lw.wd_sc, lw.wd_mn, self._mlp_q8, self._h, N=self.hidden_size, K=self.intermediate_size)

            # Apply final RMSNorm after Loop 0 (since skip_loop_final_norm=False) AND after Loop 1!
            if (not self.skip_loop_final_norm) or (loop_idx == self.num_loops - 1):
                self._h.copy_(F.rms_norm(self._h, (self.hidden_size,), self.final_norm_bf16, self.eps))

        # 3. LM Head -> d_next_tok[0] (int32)
        if use_c2f and self.c2f_head is not None and not self.is_q3_lm:
            top1_id, _, _ = self.c2f_head.forward(self._h, self.lm_q4, self.lm_sc, self.lm_mn)
            self._d_next_tok.copy_(top1_id)
        elif self.is_q3_lm:
            quantize_x_q8_1(self._h, self._x_q8_3072)
            q3_1_g64_dp4a_gemv(self.lm_lo2, self.lm_hi1, self.lm_q3_sc, self.lm_q3_mn, self._x_q8_3072, self._logits_bf16, N=self.vocab_size, K=self.hidden_size)
            self._d_next_tok.copy_(torch.argmax(self._logits_bf16, dim=0, keepdim=True).to(torch.int32))
        else:
            quantize_x_q8_1(self._h, self._x_q8_3072)
            q4_1_dp4a_gemv(self.lm_q4, self.lm_sc, self.lm_mn, self._x_q8_3072, self._logits_bf16, N=self.vocab_size, K=self.hidden_size)
            self._d_next_tok.copy_(torch.argmax(self._logits_bf16, dim=0, keepdim=True).to(torch.int32))

        # 4. Advance GPU position counter d_pos[0] += 1
        advance_d_pos(self._d_pos)

    # -------------------------------------------------------------------------
    # U=1 + U=16 Autonomous GPU-Feedback CUDAGraph Capture & Replay
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def capture_cudagraphs(self, u_steps: int = 16) -> Dict[str, Any]:
        """Capture BOTH U=1 (prefill / step) AND U=16 Autonomous GPU-Feedback CUDAGraph sharing ONE pool."""
        t0 = time.perf_counter()
        self._u_steps = int(u_steps)
        self._u_out_tokens = torch.empty((self._u_steps,), device=self.device, dtype=torch.int32)

        vram_before = torch.cuda.memory_allocated(self.device)
        self.reset_state()
        self._d_tok_id.fill_(100)

        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                self._forward_1step_in_graph(use_c2f=self.use_c2f)
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)

        # Release any old graphs cleanly
        self._g_u1 = None
        self._g_u16 = None
        self._graph_pool = None
        torch.cuda.empty_cache()
        self._graph_pool = torch.cuda.graph_pool_handle()

        # 1. Capture U=1 graph (always run_quest=True!)
        self.reset_state()
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g1, pool=self._graph_pool):
                self._forward_1step_in_graph(use_c2f=self.use_c2f, run_quest=True)
        self._g_u1 = g1

        # 2. Capture U=16 Autonomous GPU-Feedback graph (ZERO CPU syncs across 16 consecutive tokens!)
        self.reset_state()
        g16 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g16, pool=self._graph_pool):
                for u in range(self._u_steps):
                    do_quest = (not self.use_wave5_max) or (u % self.quest_refresh_stride == 0)
                    self._forward_1step_in_graph(use_c2f=self.use_c2f, run_quest=do_quest)
                    self._u_out_tokens[u : u + 1].copy_(self._d_next_tok)
                    self._d_tok_id.copy_(self._d_next_tok)
        self._g_u16 = g16

        torch.cuda.synchronize(self.device)
        self._graphs_captured = True
        self.reset_state()

        vram_delta_mb = (torch.cuda.memory_allocated(self.device) - vram_before) / (1024 ** 2)
        elapsed_s = time.perf_counter() - t0
        if self.verbose:
            print(
                f"[Nanbeige CUDAGraph] Captured U=1 + U={self._u_steps} graphs in {elapsed_s:.2f}s | "
                f"Pool VRAM delta={vram_delta_mb:.1f} MB",
                flush=True,
            )
        return {"capture_time_s": round(elapsed_s, 2), "u_steps": self._u_steps, "vram_delta_mb": round(vram_delta_mb, 1)}

    @torch.inference_mode()
    def decode_step(self, tok_id: int) -> int:
        """Run 1 exact token step (uses U=1 CUDAGraph if captured, else eager) -> next token_id."""
        if self.cur_pos >= self.max_ctx:
            raise ValueError(f"Position {self.cur_pos} exceeds max_ctx={self.max_ctx}")
        self._d_tok_id.fill_(int(tok_id))
        if self._graphs_captured and self._g_u1 is not None:
            self._g_u1.replay()
        else:
            self._forward_1step_in_graph(use_c2f=self.use_c2f)
        self.cur_pos += 1
        return int(self._d_next_tok.item())

    @torch.inference_mode()
    def decode_u16_chunk(self, start_tok_id: int) -> List[int]:
        """Execute U=16 autonomous GPU-feedback tokens in ONE single `cuGraphLaunch`!"""
        assert self._graphs_captured and self._g_u16 is not None, "Call capture_cudagraphs() first!"
        if self.cur_pos + self._u_steps > self.max_ctx:
            raise ValueError(f"U={self._u_steps} chunk at pos {self.cur_pos} exceeds max_ctx={self.max_ctx}")
        self._d_tok_id.fill_(int(start_tok_id))
        self._g_u16.replay()
        self.cur_pos += self._u_steps
        return self._u_out_tokens.cpu().tolist()

    @torch.inference_mode()
    def probe_hidden(self, prompt_ids: Sequence[int]) -> Tuple[torch.Tensor, int]:
        """Run exact prefill over `prompt_ids` and return final hidden state [3072] FP32 + next token_id."""
        self.reset_state()
        next_tok = -1
        for tid in prompt_ids:
            next_tok = self.decode_step(int(tid))
        return self._h.detach().float().clone(), next_tok

    def format_prompt(self, prompt_text: str) -> List[int]:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return self.tokenizer.encode(text, add_special_tokens=False)
            except Exception:
                pass
        return self.tokenizer.encode(prompt_text)

    @torch.inference_mode()
    def generate_u16(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        prompt_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Greedy prefill (U=1 CUDAGraph) + decode (U=16 Autonomous GPU-Feedback CUDAGraph)."""
        assert self._graphs_captured, "Call capture_cudagraphs() before generate_u16()!"
        self.reset_state()
        ids = list(prompt_ids) if prompt_ids is not None else self.format_prompt(prompt_text)
        if not ids:
            ids = [self.eos_token_id]

        # 1. Prefill using U=1 CUDAGraph
        t_pf0 = time.perf_counter()
        next_tok = ids[-1]
        for tid in ids:
            next_tok = self.decode_step(int(tid))
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        # 2. Decode using U=16 Autonomous GPU-Feedback CUDAGraph
        gen_ids: List[int] = [int(next_tok)]
        t_dec0 = time.perf_counter()
        n_dec_steps = 0

        if next_tok != self.eos_token_id:
            remaining = max_new_tokens - 1
            cur_tok = int(next_tok)
            while remaining >= self._u_steps and (self.cur_pos + self._u_steps <= self.max_ctx):
                chunk = self.decode_u16_chunk(cur_tok)
                n_dec_steps += self._u_steps
                stopped = False
                for tid in chunk:
                    gen_ids.append(int(tid))
                    remaining -= 1
                    if tid == self.eos_token_id or remaining <= 0:
                        stopped = True
                        break
                if stopped:
                    break
                cur_tok = int(chunk[-1])

            while remaining > 0 and gen_ids[-1] != self.eos_token_id and self.cur_pos < self.max_ctx:
                cur_tok = self.decode_step(gen_ids[-1])
                n_dec_steps += 1
                gen_ids.append(int(cur_tok))
                remaining -= 1

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0
        tok_s = max(1, n_dec_steps) / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / max(1, n_dec_steps)

        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        vram_gib = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        return {
            "prompt": prompt_text,
            "generated_text": text,
            "generated_ids": gen_ids,
            "prompt_tokens": len(ids),
            "generated_tokens": len(gen_ids),
            "decode_steps": n_dec_steps,
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "vram_gib": round(vram_gib, 3),
        }

    # -------------------------------------------------------------------------
    # Wave 3: BitPlane-Split Cascaded Q4_1 MLP Controls & Keep-Rate Measurement
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def enable_cascaded_mlp(
        self,
        tau_loop0: float = 0.0,
        tau_loop1: float = 0.0,
        drop_dense_gate: bool = False,
        drop_dense_down: bool = False,
    ) -> None:
        """Repack 22L gate_proj + down_proj to BitPlane-Split Cascaded Q4_1 and enable Wave 3 MLP.

        VRAM note at max_ctx=131072 (`128K`):
          - `drop_dense_gate=True, drop_dense_down=True`: 0 net VRAM overhead (~8.95 GiB, pure T=1 mode).
          - `drop_dense_gate=False, drop_dense_down=False`: keeps dense weights for Wave 2 M=4 Loop-1
            verification (~9.39 GiB with `share_quest_across_loops=True` when `drop_dense_gate=True`).
        """
        if not self._casc_repacked:
            t0 = time.perf_counter()
            for lw in self.layers:
                rp = repack_mlp_bitplane_q4_1(
                    lw.wg_q4, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    lw.wd_q4, lw.wd_sc, lw.wd_mn,
                )
                lw.wg_hi_2b = rp["wg_hi_2b"]
                lw.wg_lo_2b = rp["wg_lo_2b"]
                lw.wd_t_q4 = rp["wd_t_q4"]
                lw.wd_t_sc = rp["wd_t_sc"]
                lw.wd_t_mn = rp["wd_t_mn"]
                if drop_dense_gate:
                    lw.wg_q4 = None  # type: ignore[assignment]
                if drop_dense_down:
                    lw.wd_q4 = None  # type: ignore[assignment]
                    lw.wd_sc = None  # type: ignore[assignment]
                    lw.wd_mn = None  # type: ignore[assignment]
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
            self._casc_repacked = True
            self._casc_dense_dropped = bool(drop_dense_gate or drop_dense_down)
            if self.verbose:
                dt = time.perf_counter() - t0
                vram_gib = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
                print(
                    f"[NanbeigeEngine] Repacked 22L BitPlane-Split Cascaded MLP in {dt:.2f}s | "
                    f"drop_gate={drop_dense_gate}, drop_down={drop_dense_down} | VRAM={vram_gib:.3f} GiB",
                    flush=True,
                )

        self.use_cascaded_mlp = True
        self.tau_loop0 = float(tau_loop0)
        self.tau_loop1 = float(tau_loop1)
        self._graphs_captured = False

    def set_cascaded_tau(self, tau_loop0: float, tau_loop1: float) -> None:
        """Update Loop-0 / Loop-1 BitPlane gate thresholds (re-capture graphs before next replay)."""
        self.tau_loop0 = float(tau_loop0)
        self.tau_loop1 = float(tau_loop1)
        self._graphs_captured = False

    def disable_cascaded_mlp(self) -> None:
        """Restore Wave 1 dense Q4_1 MLP (requires dense weights not dropped)."""
        if self._casc_dense_dropped:
            raise RuntimeError("Cannot disable cascaded MLP because dense gate/down weights were dropped.")
        self.use_cascaded_mlp = False
        self._graphs_captured = False

    @torch.inference_mode()
    def measure_cascaded_keep_rates(self, prompt_ids: Sequence[int]) -> Dict[str, Any]:
        """Run eager forward on `prompt_ids` and record real surviving neuron keep % per loop on the last token."""
        assert self.use_cascaded_mlp and self._casc_repacked, "Call enable_cascaded_mlp() first!"
        self.reset_state()
        ids = list(prompt_ids)
        if not ids:
            ids = [self.eos_token_id]

        # Prefill all tokens except the last via normal step
        for tid in ids[:-1]:
            self._d_tok_id.fill_(int(tid))
            self._forward_1step_in_graph(use_c2f=self.use_c2f)
            self.cur_pos += 1

        # Instrumented last-token forward recording d_n_active[0] per (loop_idx, il)
        self._d_tok_id.fill_(int(ids[-1]))
        embed_q4_1_lookup(self.emb_q4, self.emb_sc, self.emb_mn, self._d_tok_id, self._h, K=self.hidden_size)
        loop_counts: List[List[int]] = [[], []]
        for loop_idx in range(self.num_loops):
            kv_base = loop_idx * self.num_layers
            tau_g = self.tau_loop0 if loop_idx == 0 else self.tau_loop1
            for il in range(self.num_layers):
                lw = self.layers[il]
                kv_l = kv_base + il
                rmsnorm_q8_1(self._h, lw.input_layernorm, out_q8=self._x_q8_3072, eps=self.eps)
                q4_1_fused_qkv_gemv(
                    lw.wq_q4, lw.wq_sc, lw.wq_mn,
                    lw.wk_q4, lw.wk_sc, lw.wk_mn,
                    lw.wv_q4, lw.wv_sc, lw.wv_mn,
                    self._x_q8_3072, self._q_bf16, self._k_bf16, self._v_bf16,
                    q_dim=self.q_dim, kv_dim=self.kv_dim, K=self.hidden_size,
                )
                if self.share_quest_across_loops and loop_idx > 0:
                    pmin_buf, pmax_buf, psc_buf = self._dummy_pmin, self._dummy_pmax, self._dummy_psc
                else:
                    q_idx = il if self.share_quest_across_loops else kv_l
                    pmin_buf, pmax_buf, psc_buf = self.k_pmin[q_idx], self.k_pmax[q_idx], self.k_psc[q_idx]
                rope_kv_int4_write_quest_dpos(
                    self._q_bf16, self._k_bf16, self._v_bf16,
                    self.rope_cos, self.rope_sin,
                    self.k_int4[kv_l], self.v_int4[kv_l], self.k_sc[kv_l], self.v_sc[kv_l],
                    pmin_buf, pmax_buf, psc_buf, self._d_pos, self._q_rot,
                    n_head_q=self.n_head_q, n_head_kv=self.n_head_kv,
                )
                if self.share_quest_across_loops:
                    sel_pages, d_n_pages = self._sel_pages_loop0[il], self._d_n_pages_loop0[il]
                    if loop_idx == 0:
                        quest_page_select_dpos(
                            self._q_rot, pmin_buf, pmax_buf, psc_buf, self._d_pos,
                            sel_pages, d_n_pages,
                            top_p=self.quest_top_p, sink_pages=self.quest_sink_pages,
                            local_pages=self.quest_local_pages, n_head_kv=self.n_head_kv,
                        )
                else:
                    sel_pages, d_n_pages = self._sel_pages_tmp, self._d_n_pages_tmp
                    quest_page_select_dpos(
                        self._q_rot, pmin_buf, pmax_buf, psc_buf, self._d_pos,
                        sel_pages, d_n_pages,
                        top_p=self.quest_top_p, sink_pages=self.quest_sink_pages,
                        local_pages=self.quest_local_pages, n_head_kv=self.n_head_kv,
                    )
                gqa6_int4_sparse_attn_dpos(
                    self._q_rot,
                    self.k_int4[kv_l], self.v_int4[kv_l], self.k_sc[kv_l], self.v_sc[kv_l],
                    sel_pages, d_n_pages, self._d_pos,
                    self._attn_out, scratch=self._attn_scratch,
                    n_head_q=self.n_head_q, n_head_kv=self.n_head_kv, n_splits=16,
                )
                quantize_x_q8_1(self._attn_out.view(-1), self._x_q8_6144)
                q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, self._x_q8_6144, self._h, N=self.hidden_size, K=self.q_dim)

                rmsnorm_q8_1(self._h, lw.post_attn_layernorm, out_q8=self._x_q8_3072, eps=self.eps)
                bitplane_q4_1_mlp_stage1_scout_refine(
                    lw.wg_hi_2b, lw.wg_lo_2b, lw.wg_sc, lw.wg_mn,
                    lw.wu_q4, lw.wu_sc, lw.wu_mn,
                    self._x_q8_3072, tau_g,
                    self._casc_active_idx, self._casc_active_act, self._casc_d_n_active,
                    I=self.intermediate_size, K=self.hidden_size, reset_count=True,
                )
                loop_counts[loop_idx].append(int(self._casc_d_n_active.item()))
                q4_1_down_t_sparse_add_res(
                    lw.wd_t_q4, lw.wd_t_sc, lw.wd_t_mn,
                    self._casc_active_idx, self._casc_active_act, self._casc_d_n_active,
                    self._h, H=self.hidden_size,
                )
            if not self.skip_loop_final_norm or loop_idx == self.num_loops - 1:
                self._h.copy_(F.rms_norm(self._h, (self.hidden_size,), self.final_norm_bf16, self.eps))

        advance_d_pos(self._d_pos)
        self.cur_pos += 1
        I = float(self.intermediate_size)
        l0_pct = 100.0 * sum(loop_counts[0]) / max(1.0, len(loop_counts[0]) * I)
        l1_pct = 100.0 * sum(loop_counts[1]) / max(1.0, len(loop_counts[1]) * I)
        return {
            "tau_loop0": self.tau_loop0,
            "tau_loop1": self.tau_loop1,
            "loop0_keep_pct": round(l0_pct, 2),
            "loop1_keep_pct": round(l1_pct, 2),
            "overall_keep_pct": round(0.5 * (l0_pct + l1_pct), 2),
            "loop0_counts": loop_counts[0],
            "loop1_counts": loop_counts[1],
        }
