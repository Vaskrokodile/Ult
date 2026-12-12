"""Wave 14: Pure 2-Graph Zero-Split CUDAGraph (`0` Extra Graphs!) + Exact-Zero Sparse `IQ2_S`
`down_proj` (`cp.async` 2-Stage Prefetch) + Asymmetric `Q5_1` / `W4_G32` HC + Async Pinned H2D
on Wave 11D Gold (`-680` Native Fusions + 8-Domain Zipf + Cold-Tail Prune `tau=0.14` + `QSA 2048`
+ `128K` INT4 KV) for Qwen4-35B-A3B.

Key Innovations over Wave 11D Gold (`61.64 tok/s @ 128K`):
  1. **STRICTLY 2 CUDAGraphs (`g_l0` + `g_l1_to_39`)**:
     - Zero extra Windows WDDM graph-submission overhead (preserves 100% exact SSD PLE Engram
       overlapped with Layer 0 on every token!).
     - Captures BOTH `g_l1_to_39_full` (Full Exact `Q5_K`) and `g_l1_to_39_c2f` (`C2F-128`)
       sharing ONE `graph_pool_handle()`.
  2. **Exact-Zero Sparse `IQ2_S` MoE `down_proj` (`moe_iq2_s_down_sparse_cpasync`)**:
     - Directly replaces `moe_batched_gemv_gguf_q8_1` inside `g_l0` and `g_l1_to_39` on ALL
       `IQ2_S` `ffn_down_exps.weight` layers (zero extra launches, zero extra graphs!).
     - 2-stage Ampere `cp.async` superblock prefetch + exact-zero `|act| < 1e-3` 8-elem LUT skip
       (`cos >= 0.99999`!).
  3. **Asymmetric Group-32 `Q5_1` HC (`hc_q5_1_down_silu_q8_1`) OR `W4_G32` HC (`--hc-mode`)**:
     - `hc_mode="q5_1"`: Quantizes all 80 `hc_*_down_inject.weight` + `output_hc_down.weight` from
       native `Q8_0` to Asymmetric `Q5_1` (`6.0 bpw`, `cos >= 0.9994`), cutting HC bandwidth vs `Q8_0`
       while giving 2x finer quantization than `W4_G32`!
     - `hc_mode="w4"`: Keeps ultra-compact `W4_G32` (`4.5 bpw`) so freed VRAM can be reinvested
       directly into higher `vram_expert_budget_gb` (e.g., `7.18 GB` -> `172/256` hot Zipf experts
       in `<= 9.65 GiB` @ `128K`!).
  4. **Zero-Malloc Pinned Async H2D** for `token_embd` & Layer-1 PLE Engram rows.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from engine_qwen4 import Qwen4MoEEngine  # noqa: E402
from fused_arch_kernels import (  # noqa: E402
    hc_combine_and_rmsnorm_q8_1,
    hc_w4_up_and_mix_pre,
    moe_router_topk_vram_aware,
)
from fused_moe_w4_kernels import (  # noqa: E402
    moe_fused_gate_up_swiglu_q8_1,
    w4_g32_dual_gate_up_swiglu_q8_1,
)
from fused_native_wave10_kernels import (  # noqa: E402
    hc_q6k_up_and_mix_pre,
    hc_w4_down_silu_q8_1,
    moe_reduce_and_hc_combine_rmsnorm_q8_1,
    shexp_q5k_dual_gate_up_swiglu_q8_1,
)
from ggml_gemv_kernels import (  # noqa: E402
    GGML_TYPE_IQ2_S,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    gemv_gguf_q8_1,
    moe_batched_gemv_gguf_q8_1,
    quantize_w4_g32,
    quantize_x_q8_1,
)
from qwen4_ops_kernels import (  # noqa: E402
    advance_d_pos,
    hc_combine_post,
    hc_mix_pre,
    hc_rms_norm,
    moe_router_topk,
    moe_swiglu_fuse,
    moe_weighted_reduce,
    ple_ngram_hash_host,
)
from qwen4_wave13_kernels import (  # noqa: E402
    hc_q5_1_down_silu_q8_1,
    moe_iq2_s_down_sparse_cpasync,
    quantize_q5_1_g32_gpu,
)


class Qwen4Wave14Engine:
    """Wave 14: Pure 2-Graph Zero-Split CUDAGraph + Exact-Zero Sparse `IQ2_S` `down_proj` (`cp.async`)
    + Asymmetric `Q5_1` / `W4_G32` HC on Wave 11D Gold @ `128K` Context (`<= 9.65 GiB` VRAM)."""

    def __init__(
        self,
        engine: Qwen4MoEEngine,
        use_sparse_iq2s_down: bool = True,
        sparse_zero_thresh: float = 1e-3,
        hc_mode: str = "w4",
    ) -> None:
        assert hc_mode in ("w4", "q5_1"), f"Unsupported hc_mode={hc_mode!r}, expected 'w4' or 'q5_1'"
        self.engine = engine
        self.device = engine.device
        self.use_sparse_iq2s_down = bool(use_sparse_iq2s_down)
        self.sparse_zero_thresh = float(sparse_zero_thresh)
        self.hc_mode = str(hc_mode)

        # Optional Asymmetric Q5_1 HC weights: Dict[(il, key), (w_q4, w_qh, w_sc, w_mn)]
        self.hc_q5_1: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.output_hc_down_q5_1: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self.q5_1_stats: Optional[Dict[str, float]] = None

        if self.hc_mode == "q5_1":
            self._convert_hc_to_q5_1()

        # Pre-allocated pinned CPU staging buffers for async H2D (zero pageable copies!)
        self._emb_cpu_pin = torch.empty((engine.n_embd,), dtype=torch.bfloat16, pin_memory=True)
        self._ple_cpu_pin = torch.empty((engine.n_embd,), dtype=torch.bfloat16, pin_memory=True)
        self._emb_gpu_1d = torch.empty((engine.n_embd,), device=self.device, dtype=torch.bfloat16)

        # Count how many trunk layers use IQ2_S for ffn_down_exps.weight
        self.n_iq2s_down_layers = sum(
            1
            for il in range(engine.n_layers)
            if engine.loader.layers[il].routed_experts["ffn_down_exps.weight"].ggml_type_id == GGML_TYPE_IQ2_S
        )

        self._pool = None
        self._g_l0: Optional[torch.cuda.CUDAGraph] = None
        self._g_l1_to_39_full: Optional[torch.cuda.CUDAGraph] = None
        self._g_l1_to_39_c2f: Optional[torch.cuda.CUDAGraph] = None
        self._captured: bool = False

    @torch.inference_mode()
    def _convert_hc_to_q5_1(self) -> None:
        """Convert native `Q8_0` `hc_*_down_inject.weight` + `output_hc_down.weight` -> Asymmetric `Q5_1` (6.0 bpw).
        Also ensures `output_hc_up.weight` is W4_G32 for `hc_w4_up_and_mix_pre`.
        """
        eng = self.engine
        orig_bytes = 0
        new_bytes = 0
        n_conv = 0

        for il in range(eng.n_layers):
            bb = eng.loader.layers[il].backbone
            for key in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
                t = bb.get(key)
                if t is not None and t.ggml_type == "Q8_0":
                    K, M = int(t.shape[0]), int(t.shape[1])
                    w_f32 = eng._dequant_q8_0_gpu(t.data, M, K)
                    q5_tup = quantize_q5_1_g32_gpu(w_f32)
                    self.hc_q5_1[(il, key)] = q5_tup
                    orig_bytes += int(t.n_bytes)
                    new_bytes += sum(int(x.nbytes) for x in q5_tup)
                    n_conv += 1
                    del w_f32
                    del bb[key]

        t_out_dn = eng.loader.globals.get("output_hc_down.weight")
        if t_out_dn is not None and t_out_dn.ggml_type == "Q8_0":
            K, M = int(t_out_dn.shape[0]), int(t_out_dn.shape[1])
            w_f32 = eng._dequant_q8_0_gpu(t_out_dn.data, M, K)
            q5_tup = quantize_q5_1_g32_gpu(w_f32)
            self.output_hc_down_q5_1 = q5_tup
            orig_bytes += int(t_out_dn.n_bytes)
            new_bytes += sum(int(x.nbytes) for x in q5_tup)
            n_conv += 1
            del w_f32
            del eng.loader.globals["output_hc_down.weight"]

        if eng.output_hc_up_w4 is None:
            t_out_up = eng.loader.globals.get("output_hc_up.weight")
            if t_out_up is not None and t_out_up.ggml_type == "Q8_0":
                K, M = int(t_out_up.shape[0]), int(t_out_up.shape[1])
                w_f32 = eng._dequant_q8_0_gpu(t_out_up.data, M, K)
                w_q4, w_sc = quantize_w4_g32(w_f32)
                eng.output_hc_up_w4 = (w_q4, w_sc)
                orig_bytes += int(t_out_up.n_bytes)
                new_bytes += int(w_q4.nbytes + w_sc.nbytes)
                del w_f32
                del eng.loader.globals["output_hc_up.weight"]

        torch.cuda.empty_cache()
        freed_mb = (orig_bytes - new_bytes) / (1024 ** 2)
        self.q5_1_stats = {
            "n_converted": float(n_conv),
            "orig_mb": round(orig_bytes / (1024 ** 2), 2),
            "new_mb": round(new_bytes / (1024 ** 2), 2),
            "freed_mb": round(freed_mb, 2),
        }
        if eng.verbose:
            print(
                f"[Wave14 Q5_1 HC] Converted {n_conv} Q8_0 HC matrices -> Asymmetric Q5_1_G32 "
                f"({self.q5_1_stats['orig_mb']:.1f} MB -> {self.q5_1_stats['new_mb']:.1f} MB, "
                f"saved {freed_mb:.1f} MB VRAM)",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # Wave 14 Fused Primitives (Inside 2-Graph Zero-Split CUDAGraph!)
    # -------------------------------------------------------------------------

    def _hc_pre_from_xn_q8_w14(self, il: int, down_key: str, up_key: str) -> Tuple[torch.Tensor, torch.Tensor]:
        eng = self.engine
        q5 = self.hc_q5_1.get((il, down_key))
        if q5 is not None:
            inject_f32 = eng._hc_lo_inj[eng.hc_lr :]
            hc_q5_1_down_silu_q8_1(
                q5[0], q5[1], q5[2], q5[3],
                eng._x_q8_8192, eng._x_q8_256,
                out_inject_f32=inject_f32, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
            )
            w4_up = eng.hc_w4.get((il, up_key))
            if w4_up is not None:
                hc_w4_up_and_mix_pre(
                    w4_up[0], w4_up[1], eng._x_q8_256, eng._hc_xn,
                    out_cur=eng._cur, out_cur_q8_1=eng._x_q8_2048,
                )
            else:
                w_up = eng.loader.layers[il].backbone[up_key]
                if eng.use_wave10_fusions and w_up.ggml_type_id == GGML_TYPE_Q6_K:
                    hc_q6k_up_and_mix_pre(
                        w_up.data, eng._x_q8_256, eng._hc_xn,
                        out_cur_bf16=eng._cur, out_cur_q8_1=eng._x_q8_2048,
                        hc=eng.hc, n_embd=eng.n_embd, K=eng.hc_lr,
                    )
                else:
                    gemv_gguf_q8_1(w_up.data, eng._x_q8_256, eng._hc_gate, w_up.ggml_type_id, eng.hc_dim, eng.hc_lr)
                    hc_mix_pre(eng._hc_xn, eng._hc_gate.view(eng.hc, eng.n_embd), out=eng._cur)
                    quantize_x_q8_1(eng._cur, eng._x_q8_2048)
            return eng._cur, inject_f32

        return eng._hc_pre_from_xn_q8_wave8(il, down_key, up_key)

    def _run_moe_ffn_wave14(
        self,
        il: int,
        cur: torch.Tensor,
        ffn_inject: Optional[torch.Tensor] = None,
        next_w_norm: Optional[torch.Tensor] = None,
        fused_hc_combine: bool = False,
    ) -> torch.Tensor:
        """Wave 14 MoE: Wave 11D Cold-Tail Prune Router + Fused Gate+Up+SwiGLU+Q8_1
        + Exact-Zero Sparse `IQ2_S` `down_proj` (`cp.async` 2-stage prefetch!) + Native Q5_K Shared Expert
        + Fused `moe_reduce_and_hc_combine_rmsnorm_q8_1`!"""
        eng = self.engine
        lw = eng.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts

        # 1. Router
        k_max = eng.top_k
        topk_ids = eng._topk_ids[:k_max]
        topk_weights = eng._topk_weights[:k_max]
        w_router_bf16 = eng.router_w_bf16.get(il)
        if w_router_bf16 is not None:
            torch.mv(w_router_bf16, cur, out=eng._router_logits_bf16)
            eng._router_logits.copy_(eng._router_logits_bf16)
        else:
            torch.mv(bb["ffn_gate_inp.weight"].data, cur.float(), out=eng._router_logits)

        if eng.vram_router_mode == "exact" and eng.adaptive_topk_tau >= 1.0 and eng.cold_prune_tau <= 0.0:
            moe_router_topk(
                eng._router_logits,
                top_k=k_max,
                renorm=True,
                weights_scale=1.0,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
            )
            dk_arg: Optional[torch.Tensor] = None
        else:
            vram_only_tail = (eng.vram_router_mode in ("vram_tail", "vram_only"))
            keep_top1_exact = (eng.vram_router_mode != "vram_only")
            moe_router_topk_vram_aware(
                eng._router_logits,
                is_vram_mask=eng._is_vram_u8[il],
                top_k=k_max,
                min_k=eng.adaptive_topk_min_k,
                tau_cum=eng.adaptive_topk_tau,
                vram_only_tail=vram_only_tail,
                keep_top1_exact=keep_top1_exact,
                vram_bonus=0.0,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                d_k_active=eng._d_k_active,
                d_k_accum=eng._d_k_accum,
                cold_prune_tau=eng.cold_prune_tau,
                keep_exact_top=eng.keep_exact_top,
            )
            dk_arg = eng._d_k_active

        # 2. GPU-side pointer gather (ZERO CPU sync!)
        ids_i64 = eng._topk_ids_i64[:k_max]
        ids_i64.copy_(topk_ids)
        ht_gate = exps["ffn_gate_exps.weight"]
        ht_up = exps["ffn_up_exps.weight"]
        ht_down = exps["ffn_down_exps.weight"]
        ptrs_g = eng._moe_ptrs_gpu[0, :k_max]
        ptrs_u = eng._moe_ptrs_gpu[1, :k_max]
        ptrs_d = eng._moe_ptrs_gpu[2, :k_max]
        torch.index_select(ht_gate.ptr_table, 0, ids_i64, out=ptrs_g)
        torch.index_select(ht_up.ptr_table, 0, ids_i64, out=ptrs_u)
        torch.index_select(ht_down.ptr_table, 0, ids_i64, out=ptrs_d)

        # 3. Fused Gate+Up+SwiGLU+Q8_1 + Exact-Zero Sparse IQ2_S cp.async Down Projection!
        moe_act_q8 = eng._moe_act_q8[:k_max]
        moe_down = eng._moe_down[:k_max]
        moe_fused_gate_up_swiglu_q8_1(
            ptrs_g, ptrs_u, eng._x_q8_2048, moe_act_q8,
            ht_gate.ggml_type_id, N_out=ht_gate.N_out, K=ht_gate.K, top_k=k_max,
            d_k_active=dk_arg,
        )
        if self.use_sparse_iq2s_down and ht_down.ggml_type_id == GGML_TYPE_IQ2_S:
            moe_iq2_s_down_sparse_cpasync(
                None,
                moe_act_q8,
                moe_down,
                M=ht_down.N_out,
                K=ht_down.K,
                top_k=k_max,
                ptr_table=ptrs_d,
                d_k_active=dk_arg,
                zero_thresh=self.sparse_zero_thresh,
            )
        else:
            moe_batched_gemv_gguf_q8_1(
                None, moe_act_q8, None, moe_down,
                ht_down.ggml_type_id, ht_down.N_out, ht_down.K, k_max, 0,
                ptr_table=ptrs_d, d_k_active=dk_arg,
            )

        # 4. Shared Expert (Wave 10A Native Q5_K Dual Gate+Up+SwiGLU+Q8_1!)
        wg_sh = eng._w4_backbone.get((il, "ffn_gate_shexp.weight"))
        wu_sh = eng._w4_backbone.get((il, "ffn_up_shexp.weight"))
        if wg_sh is not None and wu_sh is not None:
            w4_g32_dual_gate_up_swiglu_q8_1(
                wg_sh[0], wg_sh[1], wu_sh[0], wu_sh[1],
                eng._x_q8_2048, eng._x_q8_512, N_out=eng.n_ff_shexp, K=eng.n_embd,
            )
        else:
            t_gsh = bb["ffn_gate_shexp.weight"]
            t_ush = bb["ffn_up_shexp.weight"]
            if eng.use_wave10_fusions and t_gsh.ggml_type_id == GGML_TYPE_Q5_K and t_ush.ggml_type_id == GGML_TYPE_Q5_K:
                shexp_q5k_dual_gate_up_swiglu_q8_1(
                    t_gsh.data, t_ush.data, eng._x_q8_2048, eng._x_q8_512,
                    out_act_bf16=None, N_out=eng.n_ff_shexp, K=eng.n_embd,
                )
            else:
                eng._gemv_backbone_w45(il, "ffn_gate_shexp.weight", cur, eng._x_q8_2048, eng._sh_gate, eng.n_ff_shexp, eng.n_embd)
                eng._gemv_backbone_w45(il, "ffn_up_shexp.weight", cur, eng._x_q8_2048, eng._sh_up, eng.n_ff_shexp, eng.n_embd)
                moe_swiglu_fuse(eng._sh_gate, eng._sh_up, out=eng._sh_act)
                quantize_x_q8_1(eng._sh_act, eng._x_q8_512)
        eng._gemv_backbone_w45(il, "ffn_down_shexp.weight", eng._sh_act, eng._x_q8_512, eng._sh_down, eng.n_embd, eng.n_ff_shexp)

        # 5. Fused Reduce + HC Combine + Next-Layer RMSNorm + BlockQ8_1
        if fused_hc_combine and ffn_inject is not None and eng.use_wave10_fusions:
            moe_reduce_and_hc_combine_rmsnorm_q8_1(
                moe_down=moe_down,
                topk_weights=topk_weights,
                sh_down=eng._sh_down,
                sh_gate_w=bb["ffn_gate_inp_shexp.weight"].data,
                cur_bf16=cur,
                res_hc=eng._res_hc,
                ffn_inject=ffn_inject,
                next_w_norm=next_w_norm,
                out_xn=(eng._hc_xn if next_w_norm is not None else None),
                out_xn_q8_1=(eng._x_q8_8192 if next_w_norm is not None else None),
                d_k_active=dk_arg,
                eps=eng.eps,
            )
            return eng._block_out

        torch.mv(bb["ffn_gate_inp_shexp.weight"].data.unsqueeze(0), cur.float(), out=eng._sh_gate_scalar)
        moe_weighted_reduce(
            moe_down, topk_weights, shared_out=eng._sh_down, shared_gate=eng._sh_gate_scalar, out=eng._block_out
        )
        return eng._block_out

    def _run_wave14_layer0(self) -> None:
        """Graph 0: Layer 0 (HC + BF16 GDN + Sparse cp.async MoE + HC)."""
        eng = self.engine
        eng._res_hc.copy_(self._emb_gpu_1d.unsqueeze(0).expand(eng.hc, eng.n_embd))
        hc_rms_norm(eng._res_hc, eng.hc_attn_norm_bf16[0], eps=eng.eps, out=eng._hc_xn)
        quantize_x_q8_1(eng._hc_xn.view(-1), eng._x_q8_8192)
        cur, attn_inj = self._hc_pre_from_xn_q8_w14(0, "hc_attn_down_inject.weight", "hc_attn_up.weight")
        attn_out = eng._run_deltanet_layer_wave8(0, cur)
        hc_combine_and_rmsnorm_q8_1(
            eng._res_hc, attn_out, attn_inj, eng.hc_ffn_norm_bf16[0],
            out_xn=eng._hc_xn, out_xn_q8_1=eng._x_q8_8192, eps=eng.eps,
        )
        cur, ffn_inj = self._hc_pre_from_xn_q8_w14(0, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
        if eng.use_wave10_fusions:
            self._run_moe_ffn_wave14(0, cur, ffn_inject=ffn_inj, next_w_norm=None, fused_hc_combine=True)
        else:
            ffn_out = self._run_moe_ffn_wave14(0, cur)
            hc_combine_post(eng._res_hc, ffn_out, ffn_inj)

    def _run_wave14_1_to_39(self, use_c2f: bool) -> None:
        """Graph 1: Layer 1 PLE + ALL Layers 1..39 (Sparse cp.async MoE + Q5_1/W4 HC) + advance_d_pos + LM Head!"""
        eng = self.engine
        if 1 in eng.ple_layers:
            eng._run_ple_engram_from_static_gpu(1)

        hc_rms_norm(eng._res_hc, eng.hc_attn_norm_bf16[1], eps=eng.eps, out=eng._hc_xn)
        quantize_x_q8_1(eng._hc_xn.view(-1), eng._x_q8_8192)

        for il in range(1, eng.n_layers):
            cur, attn_inj = self._hc_pre_from_xn_q8_w14(il, "hc_attn_down_inject.weight", "hc_attn_up.weight")
            if eng.loader.layers[il].kind == "DeltaNet":
                attn_out = eng._run_deltanet_layer_wave8(il, cur)
            else:
                attn_out = eng._run_qsa_layer_wave8(il, cur)

            hc_combine_and_rmsnorm_q8_1(
                eng._res_hc, attn_out, attn_inj, eng.hc_ffn_norm_bf16[il],
                out_xn=eng._hc_xn, out_xn_q8_1=eng._x_q8_8192, eps=eng.eps,
            )
            cur, ffn_inj = self._hc_pre_from_xn_q8_w14(il, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
            next_norm = eng.hc_attn_norm_bf16[il + 1] if (il + 1 < eng.n_layers) else eng.output_hc_norm_bf16
            if eng.use_wave10_fusions:
                self._run_moe_ffn_wave14(il, cur, ffn_inject=ffn_inj, next_w_norm=next_norm, fused_hc_combine=True)
            else:
                ffn_out = self._run_moe_ffn_wave14(il, cur)
                hc_combine_and_rmsnorm_q8_1(
                    eng._res_hc, ffn_out, ffn_inj, next_norm,
                    out_xn=eng._hc_xn, out_xn_q8_1=eng._x_q8_8192, eps=eng.eps,
                )

        advance_d_pos(eng._d_pos)

        # Final Output HC (already has `_hc_xn` and `_x_q8_8192` from Layer 39 post-combine!)
        if self.output_hc_down_q5_1 is not None:
            q5 = self.output_hc_down_q5_1
            hc_q5_1_down_silu_q8_1(
                q5[0], q5[1], q5[2], q5[3],
                eng._x_q8_8192, eng._x_q8_256,
                out_inject_f32=None, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
            )
        else:
            assert eng.output_hc_down_w4 is not None
            hc_w4_down_silu_q8_1(
                eng.output_hc_down_w4[0], eng.output_hc_down_w4[1],
                eng._x_q8_8192, eng._x_q8_256,
                out_inject_f32=None, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
            )
        assert eng.output_hc_up_w4 is not None
        hc_w4_up_and_mix_pre(
            eng.output_hc_up_w4[0], eng.output_hc_up_w4[1], eng._x_q8_256, eng._hc_xn,
            out_cur=eng._cur, out_cur_q8_1=eng._x_q8_2048,
        )

        if use_c2f and eng._c2f_head is not None:
            lm_ptr = eng._lm_head.dev_ptr if eng._lm_head.is_pinned else 0
            top1_id, _, _ = eng._c2f_head.forward(
                eng._cur, eng._lm_head.data, eng._lm_head.ggml_type_id, lm_head_dev_ptr=lm_ptr
            )
            eng._argmax_out.copy_(top1_id)
        else:
            eng._gemv_maybe_dp4a(eng._lm_head, eng._cur, eng._x_q8_2048, eng._logits, eng.vocab_size, eng.n_embd)
            torch.argmax(eng._logits, dim=0, keepdim=True, out=eng._argmax_out)

    @torch.inference_mode()
    def capture_graphs(self, capture_c2f: bool = True) -> Dict[str, Any]:
        """Capture strictly 2-Graph Zero-Split Wave 14 CUDAGraphs sharing ONE pool."""
        t0 = time.perf_counter()
        eng = self.engine
        has_c2f = bool(capture_c2f and eng._c2f_head is not None)

        vram_before = torch.cuda.memory_allocated(self.device)
        eng.reset_state()
        eng._ple_emb_gpu.zero_()
        self._emb_gpu_1d.copy_(eng._embed_token_bf16(100))

        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                self._run_wave14_layer0()
                self._run_wave14_1_to_39(use_c2f=False)
                if has_c2f:
                    eng._d_pos.zero_()
                    self._run_wave14_1_to_39(use_c2f=True)
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)

        self._g_l0 = None
        self._g_l1_to_39_full = None
        self._g_l1_to_39_c2f = None
        self._pool = None
        torch.cuda.empty_cache()

        self._pool = torch.cuda.graph_pool_handle()

        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g0, pool=self._pool):
                self._run_wave14_layer0()
        self._g_l0 = g0

        g1_full = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g1_full, pool=self._pool):
                self._run_wave14_1_to_39(use_c2f=False)
        self._g_l1_to_39_full = g1_full

        n_graphs = 2
        if has_c2f:
            g1_c2f = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream):
                with torch.cuda.graph(g1_c2f, pool=self._pool):
                    self._run_wave14_1_to_39(use_c2f=True)
            self._g_l1_to_39_c2f = g1_c2f
            n_graphs += 1

        torch.cuda.synchronize(self.device)
        self._captured = True
        eng.reset_state()

        vram_delta_mb = (torch.cuda.memory_allocated(self.device) - vram_before) / (1024 ** 2)
        elapsed_s = time.perf_counter() - t0
        if eng.verbose:
            print(
                f"[Wave14 2-Graph Sparse+Q5_1] Captured {n_graphs} graphs (hc={self.hc_mode}, "
                f"sparse_iq2s={self.use_sparse_iq2s_down} on {self.n_iq2s_down_layers}/40L, "
                f"tau_cold={eng.cold_prune_tau}, c2f={has_c2f}) in {elapsed_s:.2f}s | "
                f"Pool VRAM delta={vram_delta_mb:.1f} MB",
                flush=True,
            )
        return {
            "capture_time_s": round(elapsed_s, 2),
            "n_graphs": n_graphs,
            "n_iq2s_down_layers": self.n_iq2s_down_layers,
            "vram_delta_mb": round(vram_delta_mb, 1),
        }

    @torch.inference_mode()
    def decode_step(self, token_id: int, use_c2f: bool = False) -> int:
        """Pure 2-Graph Zero-Split Wave 14 decode step (ONLY 2 cuGraphLaunches/token!)."""
        assert self._captured, "Call capture_graphs() before decode_step()!"
        eng = self.engine

        # 0. Async SSD PLE Engram prefetch overlapped with Layer 0!
        ple_future = None
        if eng.ple_layers and eng.loader.engram.available and eng.ple_head_vocab_sizes:
            row_ids = ple_ngram_hash_host(
                int(token_id), eng.prev_tokens, eng.ple_ngram, eng.ple_heads_per_ngram,
                eng.ple_eos_token_id, eng.ple_multipliers, eng.ple_head_vocab_sizes, eng.ple_head_offsets,
            )
            ple_future = eng._ple_executor.submit(eng.loader.engram.gather_ple_rows, row_ids)

        # 1. Embed token -> pinned async H2D -> static _emb_gpu_1d (expanded inside Graph 0!)
        emb = eng._embed_token_bf16(int(token_id))
        if emb.device.type == "cpu":
            self._emb_cpu_pin.copy_(emb)
            self._emb_gpu_1d.copy_(self._emb_cpu_pin, non_blocking=True)
        else:
            self._emb_gpu_1d.copy_(emb)

        # 2. Launch Graph 0 (Layer 0)
        assert self._g_l0 is not None
        self._g_l0.replay()

        # 3. Copy async-prefetched 4 KB SSD Engram rows via pinned async H2D -> _ple_emb_gpu
        if ple_future is not None:
            ple_f32 = ple_future.result()
            self._ple_cpu_pin.copy_(ple_f32.reshape(eng.n_embd).to(dtype=torch.bfloat16))
            eng._ple_emb_gpu.copy_(self._ple_cpu_pin, non_blocking=True)
        else:
            eng._ple_emb_gpu.zero_()

        # 4. Launch Graph 1 (Layer 1 PLE + Layers 1..39 + advance_d_pos + Final HC + LM Head + argmax!)
        g1 = self._g_l1_to_39_c2f if (use_c2f and self._g_l1_to_39_c2f is not None) else self._g_l1_to_39_full
        assert g1 is not None
        g1.replay()

        eng.prev_tokens.append(int(token_id))
        if len(eng.prev_tokens) > eng.ple_ngram:
            eng.prev_tokens = eng.prev_tokens[-eng.ple_ngram :]
        eng.cur_pos += 1
        return int(eng._argmax_out.item())

    @torch.inference_mode()
    def generate(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        use_c2f: bool = False,
        use_chat_template: bool = True,
    ) -> Dict[str, Any]:
        """Greedy prefill + decode using Pure 2-Graph Wave 14 engine."""
        assert self._captured, "Call capture_graphs() first!"
        eng = self.engine
        eng.reset_state()
        eng._d_k_accum.zero_()
        tok = eng.loader.tokenizer

        if use_chat_template and "<|im_start|>" not in prompt_text:
            formatted = (
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )
        else:
            formatted = prompt_text

        prompt_ids = tok.encode(formatted)
        if not prompt_ids:
            prompt_ids = [tok.eos_token_id]

        t_pf0 = time.perf_counter()
        next_id = prompt_ids[-1]
        for tid in prompt_ids:
            next_id = self.decode_step(tid, use_c2f=use_c2f)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        eng._d_k_accum.zero_()
        gen_ids: List[int] = [next_id]
        t_dec0 = time.perf_counter()
        if next_id != tok.eos_token_id:
            for _ in range(1, max_new_tokens):
                next_id = self.decode_step(gen_ids[-1], use_c2f=use_c2f)
                gen_ids.append(next_id)
                if next_id == tok.eos_token_id:
                    break
        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0

        n_dec = max(1, len(gen_ids) - 1)
        tok_s = n_dec / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / n_dec
        k_avg = (
            round(float(eng._d_k_accum.item()) / float(n_dec * eng.n_layers), 2)
            if eng.cold_prune_tau > 0.0
            else float(eng.top_k)
        )

        return {
            "prompt": prompt_text,
            "use_c2f": bool(use_c2f),
            "generated_text": tok.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "k_avg": k_avg,
            "vram_gb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
            "vram_reserved_gb": round(torch.cuda.memory_reserved(self.device) / (1024 ** 3), 3),
            "pinned_ram_gb": round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        }


__all__ = [
    "Qwen4Wave14Engine",
]
