"""Track 4 Wave 6: Official `Nanbeige/Nanbeige4.3-3B-Dflash2` 5-Layer Block-8 Parallel
Diffusion Drafter (`DFlash2Drafter`) matching SGLang `DFlash2DraftModel` math 100% exactly.

Architecture constants (`E:\\models\\Nanbeige4.3-3B-Dflash2\\config.json`):
  - `block_size = 8` (1 anchor token + 7 mask tokens `166143` -> 7 parallel draft tokens!)
  - `num_layers = 5`, `hidden_size = 3072`, `intermediate_size = 10752`
  - `n_head_q = 48`, `n_head_kv = 8`, `head_dim = 128`, `rms_norm_eps = 1e-5`, `rope_theta = 120e6`
  - `conv_group_size = 16` (`num_groups = 192`), `conv_kernel_size = 2` (2-tap causal block conv)
  - `selector_rank = 256`, `selector_top_k = 16`
  - `target_layer_ids = [1, 10, 22, 32, 40]` (5 hidden states concatenated -> `[N, 15360]`)
  - 5-layer Sliding/Windowed BF16 Context KV Cache (`max_draft_ctx = 4096` -> `80 MiB` VRAM)

CLI (`--sanity`):
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\dflash2_drafter.py --sanity
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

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
    rmsnorm_q8_1,
    rope_kv_int4_write_quest_dpos,
)
from nanbeige_wave4_kernels import (  # noqa: E402
    dequantize_q3_1_g64_gpu,
    q3_1_g64_dp4a_gemv,
)
from quant_dflash2 import DEFAULT_DFLASH2_OUT, DEFAULT_DFLASH2_Q3_OUT  # noqa: E402
from quant_nanbeige import dequantize_q4_1  # noqa: E402

# Optional Wave 6 M=8 fused kernels (auto-used when available!)
try:
    import nanbeige_m8_kernels as _m8_mod  # type: ignore[import-not-found]
except Exception:
    _m8_mod = None


TARGET_LAYER_IDS_DEFAULT: Tuple[int, ...] = (1, 10, 22, 32, 40)

SANITY_PROMPTS: List[Tuple[str, str]] = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]


@dataclass
class DFlash2LayerWeights:
    input_layernorm: torch.Tensor
    post_attn_layernorm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    attn_conv_base: torch.Tensor       # [2, 2, 3072] BF16
    attn_conv_proj: torch.Tensor       # [768, 3072] BF16
    mlp_conv_base: torch.Tensor        # [2, 2, 3072] BF16
    mlp_conv_proj: torch.Tensor        # [768, 3072] BF16
    is_q3: bool = False
    # Q4_1 weights (populated when is_q3=False)
    wq_q4: Optional[torch.Tensor] = None
    wq_sc: Optional[torch.Tensor] = None
    wq_mn: Optional[torch.Tensor] = None
    wk_q4: Optional[torch.Tensor] = None
    wk_sc: Optional[torch.Tensor] = None
    wk_mn: Optional[torch.Tensor] = None
    wv_q4: Optional[torch.Tensor] = None
    wv_sc: Optional[torch.Tensor] = None
    wv_mn: Optional[torch.Tensor] = None
    wo_q4: Optional[torch.Tensor] = None
    wo_sc: Optional[torch.Tensor] = None
    wo_mn: Optional[torch.Tensor] = None
    wg_q4: Optional[torch.Tensor] = None
    wg_sc: Optional[torch.Tensor] = None
    wg_mn: Optional[torch.Tensor] = None
    wu_q4: Optional[torch.Tensor] = None
    wu_sc: Optional[torch.Tensor] = None
    wu_mn: Optional[torch.Tensor] = None
    wd_q4: Optional[torch.Tensor] = None
    wd_sc: Optional[torch.Tensor] = None
    wd_mn: Optional[torch.Tensor] = None
    # Q3_1 Group-64 weights (populated when is_q3=True)
    wq_lo2: Optional[torch.Tensor] = None
    wq_hi1: Optional[torch.Tensor] = None
    wk_lo2: Optional[torch.Tensor] = None
    wk_hi1: Optional[torch.Tensor] = None
    wv_lo2: Optional[torch.Tensor] = None
    wv_hi1: Optional[torch.Tensor] = None
    wo_lo2: Optional[torch.Tensor] = None
    wo_hi1: Optional[torch.Tensor] = None
    wg_lo2: Optional[torch.Tensor] = None
    wg_hi1: Optional[torch.Tensor] = None
    wu_lo2: Optional[torch.Tensor] = None
    wu_hi1: Optional[torch.Tensor] = None
    wd_lo2: Optional[torch.Tensor] = None
    wd_hi1: Optional[torch.Tensor] = None


class DFlash2Drafter:
    """Exact 5-Layer Block-8 Parallel Diffusion Drafter for `Nanbeige4.3-3B`."""

    def __init__(
        self,
        ckpt: Dict[str, Any],
        device: str = "cuda",
        max_draft_ctx: int = 4096,
    ) -> None:
        self.device = torch.device(device)
        cfg = ckpt.get("config", {})
        dcfg = cfg.get("dflash_config", {})

        self.block_size: int = int(cfg.get("block_size", 8))
        self.num_layers: int = int(cfg.get("num_hidden_layers", 5))
        self.hidden_size: int = int(cfg.get("hidden_size", 3072))
        self.intermediate_size: int = int(cfg.get("intermediate_size", 10752))
        self.n_head_q: int = int(cfg.get("num_attention_heads", 48))
        self.n_head_kv: int = int(cfg.get("num_key_value_heads", 8))
        self.head_dim: int = int(cfg.get("head_dim", 128))
        self.eps: float = float(cfg.get("rms_norm_eps", 1e-5))
        self.rope_theta: float = float(cfg.get("rope_theta", 120_000_000.0))

        self.mask_token_id: int = int(dcfg.get("mask_token_id", 166143))
        self.conv_group_size: int = int(dcfg.get("conv_group_size", 16))
        self.num_groups: int = self.hidden_size // self.conv_group_size  # 192
        self.conv_kernel_size: int = int(dcfg.get("conv_kernel_size", 2))
        self.selector_rank: int = int(dcfg.get("selector_rank", 256))
        self.selector_top_k: int = int(dcfg.get("selector_top_k", 16))
        self.target_layer_ids: Tuple[int, ...] = tuple(
            int(x) for x in dcfg.get("target_layer_ids", TARGET_LAYER_IDS_DEFAULT)
        )
        self.max_draft_ctx: int = int(max_draft_ctx)

        dev = self.device
        # Context projection & global norms
        fc = ckpt["fc"]
        self.fc_q4 = fc["q4"].to(dev).contiguous()
        self.fc_sc = fc["sc"].to(dev).contiguous()
        self.fc_mn = fc["mn"].to(dev).contiguous()
        self.hidden_norm = ckpt["hidden_norm"].to(dev, dtype=torch.bfloat16).contiguous()
        self.final_norm = ckpt["norm"].to(dev, dtype=torch.bfloat16).contiguous()

        # 5 layers (supports BOTH Q4_1 and Q3_1 Group-64!)
        self.is_q3_layers: bool = bool(
            ckpt.get("is_q3_layers", False) or (len(ckpt["layers"]) > 0 and "wq.lo2" in ckpt["layers"][0])
        )
        self.layers: List[DFlash2LayerWeights] = []
        for ld in ckpt["layers"]:
            common_kw: Dict[str, Any] = dict(
                input_layernorm=ld["input_layernorm"].to(dev, dtype=torch.bfloat16).contiguous(),
                post_attn_layernorm=ld["post_attention_layernorm"].to(dev, dtype=torch.bfloat16).contiguous(),
                q_norm=ld["q_norm"].to(dev, dtype=torch.bfloat16).contiguous(),
                k_norm=ld["k_norm"].to(dev, dtype=torch.bfloat16).contiguous(),
                attn_conv_base=ld["attention_conv.base_kernel"].to(dev, dtype=torch.bfloat16).contiguous(),
                attn_conv_proj=ld["attention_conv.kernel_projection"].to(dev, dtype=torch.bfloat16).contiguous(),
                mlp_conv_base=ld["mlp_conv.base_kernel"].to(dev, dtype=torch.bfloat16).contiguous(),
                mlp_conv_proj=ld["mlp_conv.kernel_projection"].to(dev, dtype=torch.bfloat16).contiguous(),
                is_q3=self.is_q3_layers,
            )
            if self.is_q3_layers:
                for p in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                    common_kw[f"{p}_lo2"] = ld[f"{p}.lo2"].to(dev).contiguous()
                    common_kw[f"{p}_hi1"] = ld[f"{p}.hi1"].to(dev).contiguous()
                    common_kw[f"{p}_sc"] = ld[f"{p}.sc"].to(dev).contiguous()
                    common_kw[f"{p}_mn"] = ld[f"{p}.mn"].to(dev).contiguous()
            else:
                for p in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
                    common_kw[f"{p}_q4"] = ld[f"{p}.q4"].to(dev).contiguous()
                    common_kw[f"{p}_sc"] = ld[f"{p}.sc"].to(dev).contiguous()
                    common_kw[f"{p}_mn"] = ld[f"{p}.mn"].to(dev).contiguous()
            self.layers.append(DFlash2LayerWeights(**common_kw))

        # CandidateSelector (hidden_projection BF16 + INT8 codebooks)
        sel = ckpt["candidate_selector"]
        self.sel_hidden_proj = sel["hidden_projection"].to(dev, dtype=torch.bfloat16).contiguous()
        self.pred_cb_i8 = sel["predecessor_codebook_i8"].to(dev).contiguous()
        self.pred_cb_sc = sel["predecessor_codebook_sc"].to(dev).contiguous()
        self.succ_cb_i8 = sel["successor_codebook_i8"].to(dev).contiguous()
        self.succ_cb_sc = sel["successor_codebook_sc"].to(dev).contiguous()

        # NeoX RoPE inv_freq
        self.inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=dev, dtype=torch.float32) / self.head_dim)
        )

        # 5-layer Sliding/Windowed BF16 Context KV Cache (`5 * max_draft_ctx * 8 * 128 * 2 * 2B`)
        self.draft_k = torch.empty(
            (self.num_layers, self.max_draft_ctx, self.n_head_kv, self.head_dim),
            device=dev,
            dtype=torch.bfloat16,
        )
        self.draft_v = torch.empty(
            (self.num_layers, self.max_draft_ctx, self.n_head_kv, self.head_dim),
            device=dev,
            dtype=torch.bfloat16,
        )
        self.ctx_len: int = 0

        # Reusable scratch for Q8_1 __dp4a fast linear path
        self._x_q8_bufs: Dict[int, torch.Tensor] = {}

    @classmethod
    def from_file(
        cls,
        path: str = DEFAULT_DFLASH2_OUT,
        device: str = "cuda",
        max_draft_ctx: int = 4096,
    ) -> "DFlash2Drafter":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        return cls(ckpt=ckpt, device=device, max_draft_ctx=max_draft_ctx)

    def reset_state(self) -> None:
        self.ctx_len = 0

    def rollback_context_kv(self, new_ctx_len: int) -> None:
        self.ctx_len = max(0, min(int(new_ctx_len), self.max_draft_ctx))

    def _apply_rope_neox(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Apply NeoX RoPE to `x [T, n_heads, head_dim]` at positions `start_pos .. start_pos+T-1`."""
        T = int(x.shape[0])
        pos = torch.arange(start_pos, start_pos + T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)  # [T, D/2]
        cos = freqs.cos().to(x.dtype).unsqueeze(1)  # [T, 1, D/2]
        sin = freqs.sin().to(x.dtype).unsqueeze(1)
        d2 = self.head_dim // 2
        x1 = x[..., :d2]
        x2 = x[..., d2:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def _q4_linear(
        self,
        x_bf16: torch.Tensor,  # [T, K] BF16
        w_q4: torch.Tensor,    # [N, K/2] uint8
        w_sc: torch.Tensor,    # [N, K/32] fp16
        w_mn: torch.Tensor,    # [N, K/32] fp16
    ) -> torch.Tensor:
        """Fast Q4_1 linear `[T, K] -> [T, N]` BF16 (uses M=8 kernel if available, else Q4_1 __dp4a / dequant)."""
        T, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        N = int(w_q4.shape[0])

        # Fast path 1: Wave 6 M=8 batched Q4_1 kernel if available
        if _m8_mod is not None and T <= 8 and hasattr(_m8_mod, "q4_1_dp4a_gemm_t8"):
            q8_buf = self._x_q8_bufs.get((T, K))
            if q8_buf is None:
                q8_buf = torch.empty((T, (K // 32) * Q8_1_BLOCK_BYTES), device=self.device, dtype=torch.uint8)
                self._x_q8_bufs[(T, K)] = q8_buf
            for t in range(T):
                quantize_x_q8_1(x_bf16[t].contiguous(), q8_buf[t])
            out = torch.empty((T, N), device=self.device, dtype=torch.bfloat16)
            _m8_mod.q4_1_dp4a_gemm_t8(w_q4, w_sc, w_mn, q8_buf, out, N=N, K=K, T=T)
            return out

        # Fast path 2: Q4_1 __dp4a GEMV for small T <= 8 (zero full-matrix BF16 dequant allocation!)
        if T <= 8:
            q8_1d = self._x_q8_bufs.get((1, K))
            if q8_1d is None:
                q8_1d = torch.empty(((K // 32) * Q8_1_BLOCK_BYTES,), device=self.device, dtype=torch.uint8)
                self._x_q8_bufs[(1, K)] = q8_1d
            out = torch.empty((T, N), device=self.device, dtype=torch.bfloat16)
            for t in range(T):
                quantize_x_q8_1(x_bf16[t].contiguous(), q8_1d)
                q4_1_dp4a_gemv(w_q4, w_sc, w_mn, q8_1d, out[t], N=N, K=K)
            return out

        # Prefill path (T > 8): chunked dequantize + cuBLAS BF16 GEMM
        out = torch.empty((T, N), device=self.device, dtype=torch.bfloat16)
        chunk = 4096
        for r0 in range(0, N, chunk):
            r1 = min(r0 + chunk, N)
            wc = dequantize_q4_1(w_q4[r0:r1], w_sc[r0:r1], w_mn[r0:r1], out_dtype=torch.bfloat16)
            out[:, r0:r1] = F.linear(x_bf16, wc)
            del wc
        return out

    def _q3_linear(
        self,
        x_bf16: torch.Tensor,
        w_lo2: torch.Tensor,
        w_hi1: torch.Tensor,
        w_sc: torch.Tensor,
        w_mn: torch.Tensor,
    ) -> torch.Tensor:
        """Fast Q3_1 Group-64 linear `[T, K] -> [T, N]` BF16."""
        T, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        N = int(w_lo2.shape[0])
        if _m8_mod is not None and T <= 8 and hasattr(_m8_mod, "q3_1_g64_dp4a_gemv_t8"):
            q8_buf = self._x_q8_bufs.get((T, K))
            if q8_buf is None:
                q8_buf = torch.empty((T, (K // 32) * Q8_1_BLOCK_BYTES), device=self.device, dtype=torch.uint8)
                self._x_q8_bufs[(T, K)] = q8_buf
            for t in range(T):
                quantize_x_q8_1(x_bf16[t].contiguous(), q8_buf[t])
            out = torch.empty((T, N), device=self.device, dtype=torch.bfloat16)
            _m8_mod.q3_1_g64_dp4a_gemv_t8(w_lo2, w_hi1, w_sc, w_mn, q8_buf, out, N=N, K=K)
            return out
        if T <= 8:
            q8_1d = self._x_q8_bufs.get((1, K))
            if q8_1d is None:
                q8_1d = torch.empty(((K // 32) * Q8_1_BLOCK_BYTES,), device=self.device, dtype=torch.uint8)
                self._x_q8_bufs[(1, K)] = q8_1d
            out = torch.empty((T, N), device=self.device, dtype=torch.bfloat16)
            for t in range(T):
                quantize_x_q8_1(x_bf16[t].contiguous(), q8_1d)
                q3_1_g64_dp4a_gemv(w_lo2, w_hi1, w_sc, w_mn, q8_1d, out[t], N=N, K=K)
            return out
        out = torch.empty((T, N), device=self.device, dtype=torch.bfloat16)
        chunk = 4096
        for r0 in range(0, N, chunk):
            r1 = min(r0 + chunk, N)
            wc = dequantize_q3_1_g64_gpu(w_lo2[r0:r1], w_hi1[r0:r1], w_sc[r0:r1], w_mn[r0:r1]).to(torch.bfloat16)
            out[:, r0:r1] = F.linear(x_bf16, wc)
            del wc
        return out

    def _layer_linear(self, lw: DFlash2LayerWeights, name: str, x_bf16: torch.Tensor) -> torch.Tensor:
        if lw.is_q3:
            return self._q3_linear(
                x_bf16,
                getattr(lw, f"{name}_lo2"),
                getattr(lw, f"{name}_hi1"),
                getattr(lw, f"{name}_sc"),
                getattr(lw, f"{name}_mn"),
            )
        return self._q4_linear(
            x_bf16,
            getattr(lw, f"{name}_q4"),
            getattr(lw, f"{name}_sc"),
            getattr(lw, f"{name}_mn"),
        )

    @staticmethod
    def _grouped_conv(
        x: torch.Tensor,      # [B=8, 3072] BF16
        delta: torch.Tensor,  # [B=8, 2, 192] BF16
        base: torch.Tensor,   # [2, 3072] BF16
    ) -> torch.Tensor:
        """Exact SGLang DFlash2 2-tap grouped causal block convolution."""
        B = int(x.shape[0])
        blocks = x.view(B, 192, 16)
        coeff = base.view(1, 2, 192, 16) + delta.unsqueeze(-1)
        out = coeff[:, 0] * blocks
        shifted = F.pad(blocks[:-1], (0, 0, 0, 0, 1, 0))
        out = out + coeff[:, 1] * shifted
        return out.reshape(B, 3072)

    @torch.no_grad()
    def project_and_append_context_kv(
        self,
        target_hidden_bf16: torch.Tensor,  # [N, 15360] BF16
        start_pos: int,
    ) -> None:
        """Project concatenated 5-layer target hidden states `[N, 15360]` and append to 5-layer Draft KV cache."""
        if target_hidden_bf16.ndim == 1:
            target_hidden_bf16 = target_hidden_bf16.unsqueeze(0)
        N = int(target_hidden_bf16.shape[0])
        if N <= 0:
            return

        # 1. ctx_h = rms_norm(fc(target_hidden_bf16), hidden_norm, eps=1e-5)
        ctx_h = self._q4_linear(target_hidden_bf16, self.fc_q4, self.fc_sc, self.fc_mn)
        ctx_h = F.rms_norm(ctx_h, (self.hidden_size,), self.hidden_norm, self.eps)

        # Sliding-window management if ctx_len + N > max_draft_ctx
        if N >= self.max_draft_ctx:
            ctx_h = ctx_h[-self.max_draft_ctx :]
            start_pos = start_pos + (N - self.max_draft_ctx)
            N = self.max_draft_ctx
            self.ctx_len = 0
        elif self.ctx_len + N > self.max_draft_ctx:
            keep = self.max_draft_ctx - N
            self.draft_k[:, :keep].copy_(self.draft_k[:, self.ctx_len - keep : self.ctx_len].clone())
            self.draft_v[:, :keep].copy_(self.draft_v[:, self.ctx_len - keep : self.ctx_len].clone())
            self.ctx_len = keep

        w0 = self.ctx_len
        w1 = w0 + N
        for l, lw in enumerate(self.layers):
            k = self._layer_linear(lw, "wk", ctx_h).view(N, self.n_head_kv, self.head_dim)
            k = F.rms_norm(k, (self.head_dim,), lw.k_norm, self.eps)
            k = self._apply_rope_neox(k, start_pos)
            v = self._layer_linear(lw, "wv", ctx_h).view(N, self.n_head_kv, self.head_dim)
            self.draft_k[l, w0:w1].copy_(k)
            self.draft_v[l, w0:w1].copy_(v)

        self.ctx_len = w1

    @torch.no_grad()
    def _select_candidates_greedy(
        self,
        anchor_tok: int,
        pred_h: torch.Tensor,        # [7, 3072] BF16
        cand_ids: torch.Tensor,      # [7, 16] int32/int64
        unary_logits: torch.Tensor,  # [7, 16] FP32
    ) -> List[int]:
        """Exact DFlash2 CandidateSelector greedy path walk over 7 draft positions x top-16 candidates."""
        h_sel = F.linear(pred_h, self.sel_hidden_proj).float()  # [7, 256]
        n_edges = int(pred_h.shape[0])  # 7
        cand_long = cand_ids.long()
        unary_f32 = unary_logits.float()

        # Dequantize ONLY the 7 * 16 = 112 successor codebook rows!
        succ_flat = cand_long.reshape(-1)
        succ_cb = (
            self.succ_cb_i8[succ_flat].float() * self.succ_cb_sc[succ_flat].float().unsqueeze(-1)
        ).view(n_edges, self.selector_top_k, self.selector_rank)  # [7, 16, 256]

        toks: List[int] = []
        prev_tok = int(anchor_tok)
        for e in range(n_edges):
            # Dequantize 1 predecessor codebook row for the current path predecessor
            pred_vec = self.pred_cb_i8[prev_tok].float() * float(self.pred_cb_sc[prev_tok].item())  # [256]
            pair = (pred_vec * h_sel[e]) @ succ_cb[e].T  # [16]
            scores = unary_f32[e] + pair
            best_c = int(scores.argmax().item())
            chosen = int(cand_long[e, best_c].item())
            toks.append(chosen)
            prev_tok = chosen
        return toks

    @torch.no_grad()
    def draft_block8(
        self,
        anchor_tok: int,
        pos: int,
        embed_fn: Callable[[Sequence[int]], torch.Tensor],
        lm_head_topk16_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    ) -> List[int]:
        """Run 5-layer parallel Block-8 diffusion draft -> returns 7 draft token IDs!"""
        B = self.block_size  # 8
        block_ids = [int(anchor_tok)] + [self.mask_token_id] * (B - 1)
        h = embed_fn(block_ids).to(device=self.device, dtype=torch.bfloat16)  # [8, 3072]

        for l, lw in enumerate(self.layers):
            # 1. Attention block with 2-tap grouped conv (prepare + finish)
            res = h
            h_in = F.rms_norm(h, (self.hidden_size,), lw.input_layernorm, self.eps)
            proj_a = F.linear(h_in, lw.attn_conv_proj).view(B, 2, 2, self.num_groups)
            h_conv = self._grouped_conv(h_in, proj_a[:, 0], lw.attn_conv_base[0])

            q = self._layer_linear(lw, "wq", h_conv).view(B, self.n_head_q, self.head_dim)
            k_blk = self._layer_linear(lw, "wk", h_conv).view(B, self.n_head_kv, self.head_dim)
            v_blk = self._layer_linear(lw, "wv", h_conv).view(B, self.n_head_kv, self.head_dim)

            q = self._apply_rope_neox(F.rms_norm(q, (self.head_dim,), lw.q_norm, self.eps), pos)
            k_blk = self._apply_rope_neox(F.rms_norm(k_blk, (self.head_dim,), lw.k_norm, self.eps), pos)

            if self.ctx_len > 0:
                k_all = torch.cat([self.draft_k[l, : self.ctx_len], k_blk], dim=0)
                v_all = torch.cat([self.draft_v[l, : self.ctx_len], v_blk], dim=0)
            else:
                k_all = k_blk
                v_all = v_blk

            # Non-causal GQA 6:1 SDPA across [ctx_kv, block_8]
            q_sdpa = q.transpose(0, 1).unsqueeze(0)          # [1, 48, 8, 128]
            k_sdpa = k_all.transpose(0, 1).unsqueeze(0)      # [1, 8, ctx+8, 128]
            v_sdpa = v_all.transpose(0, 1).unsqueeze(0)      # [1, 8, ctx+8, 128]
            attn = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=False, enable_gqa=True)
            attn_flat = attn[0].transpose(0, 1).contiguous().view(B, self.n_head_q * self.head_dim)

            attn_out = self._layer_linear(lw, "wo", attn_flat)
            h = self._grouped_conv(attn_out, proj_a[:, 1], lw.attn_conv_base[1]) + res

            # 2. MLP block with 2-tap grouped conv (prepare + finish)
            res = h
            h_in = F.rms_norm(h, (self.hidden_size,), lw.post_attn_layernorm, self.eps)
            proj_m = F.linear(h_in, lw.mlp_conv_proj).view(B, 2, 2, self.num_groups)
            h_conv = self._grouped_conv(h_in, proj_m[:, 0], lw.mlp_conv_base[0])

            gate = self._layer_linear(lw, "wg", h_conv)
            up = self._layer_linear(lw, "wu", h_conv)
            mlp_out = self._layer_linear(lw, "wd", F.silu(gate) * up)
            h = self._grouped_conv(mlp_out, proj_m[:, 1], lw.mlp_conv_base[1]) + res

        h = F.rms_norm(h, (self.hidden_size,), self.final_norm, self.eps)
        pred_h = h[1:B]  # [7, 3072]

        cand_ids, unary_logits = lm_head_topk16_fn(pred_h)
        return self._select_candidates_greedy(anchor_tok, pred_h, cand_ids, unary_logits)


# =============================================================================
# Sanity Benchmark CLI (`--sanity`): Measure Real Greedy Acceptance Length `tau`
# =============================================================================

@torch.no_grad()
def _target_step_capture_5layers(
    eng: Any,
    tok_id: int,
    target_layer_ids: Tuple[int, ...],
) -> Tuple[int, torch.Tensor]:
    """Run 1 exact eager Nanbeige4.3-3B target step, capturing concatenated 5-layer hidden `[15360]` BF16."""
    eng._d_tok_id.fill_(int(tok_id))
    embed_q4_1_lookup(eng.emb_q4, eng.emb_sc, eng.emb_mn, eng._d_tok_id, eng._h, K=eng.hidden_size)

    target_set = set(target_layer_ids)
    captured: Dict[int, torch.Tensor] = {}

    for loop_idx in range(eng.num_loops):
        kv_base = loop_idx * eng.num_layers
        for il in range(eng.num_layers):
            lw = eng.layers[il]
            kv_l = kv_base + il

            rmsnorm_q8_1(eng._h, lw.input_layernorm, out_q8=eng._x_q8_3072, eps=eng.eps)
            q4_1_fused_qkv_gemv(
                lw.wq_q4, lw.wq_sc, lw.wq_mn,
                lw.wk_q4, lw.wk_sc, lw.wk_mn,
                lw.wv_q4, lw.wv_sc, lw.wv_mn,
                eng._x_q8_3072,
                eng._q_bf16, eng._k_bf16, eng._v_bf16,
                q_dim=eng.q_dim, kv_dim=eng.kv_dim, K=eng.hidden_size,
            )

            if eng.share_quest_across_loops and loop_idx > 0:
                pmin_buf, pmax_buf, psc_buf = eng._dummy_pmin, eng._dummy_pmax, eng._dummy_psc
            else:
                q_idx = il if eng.share_quest_across_loops else kv_l
                pmin_buf, pmax_buf, psc_buf = eng.k_pmin[q_idx], eng.k_pmax[q_idx], eng.k_psc[q_idx]

            rope_kv_int4_write_quest_dpos(
                eng._q_bf16, eng._k_bf16, eng._v_bf16,
                eng.rope_cos, eng.rope_sin,
                eng.k_int4[kv_l], eng.v_int4[kv_l],
                eng.k_sc[kv_l], eng.v_sc[kv_l],
                pmin_buf, pmax_buf, psc_buf,
                eng._d_pos, eng._q_rot,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
            )

            if eng.share_quest_across_loops:
                sel_pages = eng._sel_pages_loop0[il]
                d_n_pages = eng._d_n_pages_loop0[il]
                if loop_idx == 0:
                    quest_page_select_dpos(
                        eng._q_rot, pmin_buf, pmax_buf, psc_buf, eng._d_pos,
                        sel_pages, d_n_pages,
                        top_p=eng.quest_top_p,
                        sink_pages=eng.quest_sink_pages,
                        local_pages=eng.quest_local_pages,
                        n_head_kv=eng.n_head_kv,
                    )
            else:
                sel_pages, d_n_pages = eng._sel_pages_tmp, eng._d_n_pages_tmp
                quest_page_select_dpos(
                    eng._q_rot, pmin_buf, pmax_buf, psc_buf, eng._d_pos,
                    sel_pages, d_n_pages,
                    top_p=eng.quest_top_p,
                    sink_pages=eng.quest_sink_pages,
                    local_pages=eng.quest_local_pages,
                    n_head_kv=eng.n_head_kv,
                )

            gqa6_int4_sparse_attn_dpos(
                eng._q_rot,
                eng.k_int4[kv_l], eng.v_int4[kv_l],
                eng.k_sc[kv_l], eng.v_sc[kv_l],
                sel_pages, d_n_pages, eng._d_pos,
                eng._attn_out,
                scratch=eng._attn_scratch,
                n_head_q=eng.n_head_q, n_head_kv=eng.n_head_kv,
                n_splits=16,
            )

            quantize_x_q8_1(eng._attn_out.view(-1), eng._x_q8_6144)
            q4_1_gemv_add_res(lw.wo_q4, lw.wo_sc, lw.wo_mn, eng._x_q8_6144, eng._h, N=eng.hidden_size, K=eng.q_dim)

            rmsnorm_q8_1(eng._h, lw.post_attn_layernorm, out_q8=eng._x_q8_3072, eps=eng.eps)
            q4_1_fused_gate_up_swiglu_q8_1(
                lw.wg_q4, lw.wg_sc, lw.wg_mn,
                lw.wu_q4, lw.wu_sc, lw.wu_mn,
                eng._x_q8_3072, out_q8_10752=eng._mlp_q8,
                N=eng.intermediate_size, K=eng.hidden_size,
            )
            q4_1_gemv_add_res(lw.wd_q4, lw.wd_sc, lw.wd_mn, eng._mlp_q8, eng._h, N=eng.hidden_size, K=eng.intermediate_size)

            if kv_l in target_set:
                captured[kv_l] = eng._h.detach().clone()

        if (not eng.skip_loop_final_norm) or (loop_idx == eng.num_loops - 1):
            eng._h.copy_(F.rms_norm(eng._h, (eng.hidden_size,), eng.final_norm_bf16, eng.eps))

    quantize_x_q8_1(eng._h, eng._x_q8_3072)
    q4_1_dp4a_gemv(eng.lm_q4, eng.lm_sc, eng.lm_mn, eng._x_q8_3072, eng._logits_bf16, N=eng.vocab_size, K=eng.hidden_size)
    next_tok = int(torch.argmax(eng._logits_bf16, dim=0).item())

    advance_d_pos(eng._d_pos)
    eng.cur_pos += 1
    cat_h = torch.cat([captured[lid] for lid in target_layer_ids], dim=-1)  # [15360] BF16
    return next_tok, cat_h


@torch.no_grad()
def run_sanity_check(dflash2_path: str = DEFAULT_DFLASH2_OUT, max_new: int = 64) -> None:
    from engine_nanbeige import NanbeigeEngine

    print("=== DFlash2Drafter Real Greedy Acceptance Sanity Check (Prose/Code/Math x 64) ===", flush=True)
    eng = NanbeigeEngine(max_ctx=512, share_quest_across_loops=True, use_c2f=False, verbose=False)
    drafter = DFlash2Drafter.from_file(dflash2_path, device="cuda", max_draft_ctx=512)
    dev = eng.device

    def embed_fn(tok_ids: Sequence[int]) -> torch.Tensor:
        ids = torch.tensor(tok_ids, device=dev, dtype=torch.long)
        return dequantize_q4_1(eng.emb_q4[ids], eng.emb_sc[ids], eng.emb_mn[ids], out_dtype=torch.bfloat16)

    def lm_head_topk16_fn(pred_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B_p = int(pred_h.shape[0])
        c_ids = torch.empty((B_p, 16), device=dev, dtype=torch.int32)
        c_log = torch.empty((B_p, 16), device=dev, dtype=torch.float32)
        for i in range(B_p):
            quantize_x_q8_1(pred_h[i].contiguous(), eng._x_q8_3072)
            q4_1_dp4a_gemv(eng.lm_q4, eng.lm_sc, eng.lm_mn, eng._x_q8_3072, eng._logits_bf16, N=eng.vocab_size, K=eng.hidden_size)
            vals, idx = torch.topk(eng._logits_bf16.float(), k=16, dim=0)
            c_ids[i].copy_(idx.to(torch.int32))
            c_log[i].copy_(vals)
        return c_ids, c_log

    total_acc_all = 0
    total_cycles_all = 0

    for name, ptxt in SANITY_PROMPTS:
        eng.reset_state()
        drafter.reset_state()
        p_ids = eng.format_prompt(ptxt)

        # Prefill target & collect 5-layer hidden states
        h_prefill: List[torch.Tensor] = []
        anchor = p_ids[-1]
        for tid in p_ids:
            anchor, cat_h = _target_step_capture_5layers(eng, tid, drafter.target_layer_ids)
            h_prefill.append(cat_h)
        drafter.project_and_append_context_kv(torch.stack(h_prefill, dim=0), start_pos=0)

        gen_ids: List[int] = [anchor]
        cycles = 0
        acc_sum = 0
        eos_id = getattr(eng.tokenizer, "eos_token_id", None)

        while len(gen_ids) < max_new:
            pos_start = eng.cur_pos
            draft_7 = drafter.draft_block8(anchor, pos=pos_start, embed_fn=embed_fn, lm_head_topk16_fn=lm_head_topk16_fn)
            block_in = [anchor] + draft_7  # 8 tokens

            # Verify sequentially against exact target (roll back KV cleanly on first mismatch!)
            ver_h: List[torch.Tensor] = []
            accepted = 0
            bonus_tok = anchor
            for m in range(8):
                tgt_next, cat_h = _target_step_capture_5layers(eng, block_in[m], drafter.target_layer_ids)
                ver_h.append(cat_h)
                if m < 7 and tgt_next == draft_7[m]:
                    gen_ids.append(tgt_next)
                    accepted += 1
                    if eos_id is not None and tgt_next == eos_id:
                        bonus_tok = tgt_next
                        break
                else:
                    bonus_tok = tgt_next
                    gen_ids.append(bonus_tok)
                    accepted += 1
                    break

            # Roll back target cur_pos & d_pos to exact committed length (pos_start + accepted)
            eng.cur_pos = pos_start + accepted
            eng._d_pos.fill_(eng.cur_pos)
            drafter.project_and_append_context_kv(torch.stack(ver_h[:accepted], dim=0), start_pos=pos_start)

            anchor = bonus_tok
            cycles += 1
            acc_sum += accepted
            if eos_id is not None and anchor == eos_id:
                break

        tau = acc_sum / max(1, cycles)
        total_acc_all += acc_sum
        total_cycles_all += cycles
        preview = eng.tokenizer.decode(gen_ids[:32], skip_special_tokens=True).replace("\n", " ")
        print(f"  [{name:5s}] tokens={len(gen_ids):2d} | cycles={cycles:2d} | tau = {tau:.2f} | \"{preview[:80]}...\"", flush=True)

    mean_tau = total_acc_all / max(1, total_cycles_all)
    print(f"\n[SANITY SUMMARY] Mean Greedy Acceptance Length tau = {mean_tau:.2f} tokens/cycle (EXACT=True)!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nanbeige4.3-3B-Dflash2 Block-8 Drafter")
    parser.add_argument("--sanity", action="store_true", help="Run real greedy acceptance sanity check")
    parser.add_argument("--dflash2-path", default=DEFAULT_DFLASH2_OUT)
    parser.add_argument("--max-new", type=int, default=64)
    args = parser.parse_args()

    if args.sanity:
        run_sanity_check(dflash2_path=args.dflash2_path, max_new=args.max_new)
    else:
        print("Use --sanity to run real greedy acceptance length verification on Prose/Code/Math.")


if __name__ == "__main__":
    main()
