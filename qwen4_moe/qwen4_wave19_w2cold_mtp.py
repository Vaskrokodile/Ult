"""Wave 19 (Final Boss): `186-194/256` VRAM `W2_G128` + `top6_mass=0.90` + `K=2, M=3` Native
`blk.40` MTP on Pure 2-Graph Zero-Sync @ `131,072` (`128K`) Context (`<= 9.60 GiB` VRAM, `~2.9 GiB` Pinned RAM!).

Combines ALL our winning breakthroughs:
  1. **Wave 17/18 3-Tier Expert Hierarchy (`99.3-99.5%` VRAM Hit Rate, `~2.9 GiB` Pinned RAM!)**:
     - Tier 1 (`100` hottest experts/layer): 100% exact native `UD-IQ2_S` in VRAM (`4.17 GiB`).
     - Tier 2 (`86` warm experts/layer): `W2_G128` (`2.125 bpw`) in VRAM (`2.68 GiB`) -> **skipped
       from Pinned RAM completely** (-3.6 GiB Pinned RAM!).
     - Tier 3 (`70` coldest experts/layer): Pinned RAM (`~2.91 GiB`) + `cold_prune_tau=0.14`.
     - Confidence-Gated `K_active = 8 -> 6` (`top6_mass=0.90`, `K_avg ~ 7.0`).
  2. **Coalesced `M=3` Native MoE + Fast GDDR6 `W2_G128` Dispatch (100% Zero-Sync CUDAGraph!)**:
     - `moe_split_m3_native_w2_kernel` (1 warp, `< 0.5 us`) packs each token `m in 0..2`'s Native
       experts into contiguous `nat_topk_ids_m3[m, 0..n_nat-1]` and W2 experts into `w2_ptrs[m, 0..n_w2-1]`.
     - `moe_coalesce_m4` deduplicates ALL Native experts across all 3 tokens -> shared Native experts
       are read ONCE via `moe_coalesced_m4_fused_gate_up_swiglu_q8_1` + `moe_coalesced_m4_dp4a_gemv`!
     - Per-token `W2_G128` (`~0.9` hits/token = `~10 us` in GDDR6!) runs `moe_batched_gemv_w2_dp4a`.
     - `moe_merge_native_w2_down_kernel` scatters both into exact original slots of `_moe_down_m3[m]`.
  3. **Native `blk.40` `K=2 (M=3)` MTP Drafter (`64/256` VRAM-Only Experts, `0` Drafter PCIe Stalls!)**:
     - `mtp_vram_experts=64, drop_cold_mtp_experts=True` (`68 MiB` VRAM, 0% trunk loss!) + `output.weight`
       IN VRAM + `C2F-128` + `128K` INT4 KV -> **strictly `<= 9.60 GiB` VRAM alloc @ `128K`!**
"""

from __future__ import annotations

import gc
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402
from engine_qwen4 import Qwen4MoEEngine  # noqa: E402
from fused_arch_kernels import (  # noqa: E402
    hc_combine_and_rmsnorm_q8_1,
    hc_w4_up_and_mix_pre,
    moe_router_topk_vram_aware,
)
from fused_native_wave10_kernels import (  # noqa: E402
    hc_w4_down_silu_q8_1,
    moe_reduce_and_hc_combine_rmsnorm_q8_1,
    shexp_q5k_dual_gate_up_swiglu_q8_1,
)
from ggml_gemv_kernels import (  # noqa: E402
    GGML_TYPE_Q5_K,
    quantize_x_q8_1,
)
from gguf_loader import Qwen4HybridLoader  # noqa: E402
from moe_coalesced_m4_kernels import (  # noqa: E402
    COALESCED_M4_FUSED_TYPES,
    moe_coalesce_m4,
    moe_coalesced_m4_dp4a_gemv,
    moe_coalesced_m4_fused_gate_up_swiglu_q8_1,
)
from quant_cold_experts_w2 import (  # noqa: E402
    DEFAULT_OUT_BIN,
    EXPERT_PROJS,
    load_cold_experts_w2_header,
)
from qwen4_cold_w2_kernels import (  # noqa: E402
    moe_batched_fused_gate_up_swiglu_w2_dp4a,
    moe_batched_gemv_w2_dp4a,
)
from qwen4_ops_kernels import (  # noqa: E402
    hc_rms_norm,
    moe_router_topk,
    moe_swiglu_fuse,
    ple_ngram_hash_host,
)
from qwen4_wave12_mtp_128k import Qwen4Wave12MTPEngine  # noqa: E402
from qwen4_wave17_w2cold_2graph import (  # noqa: E402
    C2F_128_PATH,
    MULTIDOMAIN_FREQS_PT,
    Qwen4Wave17W2ColdEngine,
    _get_w17_module,
)

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"

_W19_M3_SPLIT_CUDA_SRC = r"""
// 1-warp (< 0.5 us) zero-sync partition of M=3 tokens' topk_ids into:
//   - packed Native `nat_topk_ids_m3[M, 8]` (for coalesced M=3 MoE!) + `nat_slot_m3[M, 8]` + `d_n_nat_m3[M]`
//   - packed W2_G128 `w2_ptrs_{g,u,d}_m3[M, 8]` + `w2_slot_m3[M, 8]` + `d_n_w2_m3[M]`
extern "C" __global__ void moe_split_m3_native_w2_kernel(
    const int* __restrict__ topk_ids_m3,        // [M, top_k] int32
    const int* __restrict__ d_k_active_m3,      // [M] int32
    const unsigned char* __restrict__ is_w2,    // [256] uint8
    const long long* __restrict__ w2_tbl_g,
    const long long* __restrict__ w2_tbl_u,
    const long long* __restrict__ w2_tbl_d,
    int* __restrict__ out_nat_ids_m3,           // [M, top_k] int32
    int* __restrict__ out_nat_slot_m3,          // [M, top_k] int32
    int* __restrict__ d_n_nat_m3,               // [M] int32
    long long* __restrict__ out_w2_g_m3,        // [M, top_k] int64
    long long* __restrict__ out_w2_u_m3,        // [M, top_k] int64
    long long* __restrict__ out_w2_d_m3,        // [M, top_k] int64
    int* __restrict__ out_w2_slot_m3,           // [M, top_k] int32
    int* __restrict__ d_n_w2_m3,                // [M] int32
    int* __restrict__ d_w2_hits_accum,          // nullable [1] int32
    int M,
    int top_k,
    int safe_nat_eid
) {
    int m = threadIdx.x;
    if (m >= M) return;

    int k_act = d_k_active_m3[m];
    if (k_act > top_k) k_act = top_k;
    int base = m * top_k;

    int n_nat = 0;
    int n_w2 = 0;
    for (int k = 0; k < k_act; ++k) {
        int eid = topk_ids_m3[base + k];
        if (is_w2[eid] != 0) {
            out_w2_g_m3[base + n_w2] = w2_tbl_g[eid];
            out_w2_u_m3[base + n_w2] = w2_tbl_u[eid];
            out_w2_d_m3[base + n_w2] = w2_tbl_d[eid];
            out_w2_slot_m3[base + n_w2] = k;
            n_w2++;
        } else {
            out_nat_ids_m3[base + n_nat] = eid;
            out_nat_slot_m3[base + n_nat] = k;
            n_nat++;
        }
    }

    int pad_eid = (n_nat > 0) ? out_nat_ids_m3[base] : safe_nat_eid;
    for (int k = n_nat; k < top_k; ++k) {
        out_nat_ids_m3[base + k] = pad_eid;
        out_nat_slot_m3[base + k] = 0;
    }

    d_n_nat_m3[m] = n_nat;
    d_n_w2_m3[m] = n_w2;
    if (d_w2_hits_accum != 0 && n_w2 > 0) {
        atomicAdd(d_w2_hits_accum, n_w2);
    }
}
"""

_W19_MOD: Optional[CudaModule] = None


def _get_w19_module() -> CudaModule:
    global _W19_MOD
    if _W19_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _W19_MOD = compile_and_load(
            _W19_M3_SPLIT_CUDA_SRC,
            name="qwen4_wave19_m3_split_sm86_v1",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _W19_MOD


class Qwen4Wave19W2MTPVerifier(Qwen4Wave12MTPEngine):
    """Subclass of `Qwen4Wave12MTPEngine` overriding ONLY `_run_moe_m4_wave12` for
    Coalesced `M=3` Native + Fast GDDR6 `W2_G128` Mixed-Precision Verification!"""

    def __init__(
        self,
        engine: Qwen4MoEEngine,
        w2_ptr_tables: List[Dict[str, torch.Tensor]],
        is_w2_u8: List[torch.Tensor],
        safe_nat_eids: List[int],
        w2_group_size: int = 128,
        K: int = 2,
        mtp_max_ctx: int = 4096,
    ) -> None:
        super().__init__(engine, K=K, mtp_max_ctx=mtp_max_ctx)
        self._w2_ptr_tables = w2_ptr_tables
        self._is_w2_u8 = is_w2_u8
        self._safe_nat_eids = safe_nat_eids
        self.w2_group_size = int(w2_group_size)

        dev = self.device
        M = self.M
        k_max = engine.top_k

        # Static M=3 Native/W2 split & scratch buffers (ZERO per-cycle mallocs!)
        self._nat_ids_m3 = torch.empty((M, k_max), device=dev, dtype=torch.int32)
        self._nat_slot_m3 = torch.empty((M, k_max), device=dev, dtype=torch.int32)
        self._d_n_nat_m3 = torch.zeros((M,), device=dev, dtype=torch.int32)

        self._w2_ptrs_g_m3 = torch.empty((M, k_max), device=dev, dtype=torch.int64)
        self._w2_ptrs_u_m3 = torch.empty((M, k_max), device=dev, dtype=torch.int64)
        self._w2_ptrs_d_m3 = torch.empty((M, k_max), device=dev, dtype=torch.int64)
        self._w2_slot_m3 = torch.empty((M, k_max), device=dev, dtype=torch.int32)
        self._d_n_w2_m3 = torch.zeros((M,), device=dev, dtype=torch.int32)
        self._d_w2_hits_accum = torch.zeros((1,), device=dev, dtype=torch.int32)

        self._nat_down_m3 = torch.zeros((M, k_max, engine.n_embd), device=dev, dtype=torch.bfloat16)
        self._w2_gate_1 = torch.empty((k_max, engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._w2_up_1 = torch.empty((k_max, engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._w2_act_1 = torch.empty((k_max, engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._w2_act_q8_1 = torch.empty((k_max, (engine.n_ff_exp // 32) * 36), device=dev, dtype=torch.uint8)
        self._w2_down_1 = torch.empty((k_max, engine.n_embd), device=dev, dtype=torch.bfloat16)

    def _run_moe_m4_wave12(
        self,
        il: int,
        cur_m4: torch.Tensor,
        ffn_inj_m4: torch.Tensor,
        next_w_norm: Optional[torch.Tensor],
    ) -> None:
        """Coalesced M=3 Native MoE + Fast GDDR6 W2_G128 Dispatch + Confidence-Gated K=8->6!"""
        eng = self.engine
        lw = eng.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts
        M = self.M
        k_max = eng.top_k

        # 1. Batched Router [M, 256] + Wave 18 Confidence-Gated K=8->6 & Cold-Tail Prune
        w_router_bf16 = eng.router_w_bf16.get(il)
        if w_router_bf16 is not None:
            torch.mm(cur_m4, w_router_bf16.t(), out=self._router_logits_m4_bf16)
            self._router_logits_m4.copy_(self._router_logits_m4_bf16)
        else:
            torch.mm(cur_m4.float(), bb["ffn_gate_inp.weight"].data.t(), out=self._router_logits_m4)

        is_vram_mask = eng._is_vram_u8[il]
        for m in range(M):
            moe_router_topk_vram_aware(
                self._router_logits_m4[m],
                is_vram_mask=is_vram_mask,
                top_k=k_max,
                min_k=eng.adaptive_topk_min_k,
                tau_cum=eng.adaptive_topk_tau,
                vram_only_tail=False,
                keep_top1_exact=True,
                vram_bonus=0.0,
                topk_ids=self._topk_ids_m4[m],
                topk_weights=self._topk_weights_m4[m],
                d_k_active=self._d_k_active_m4[m : m + 1],
                d_k_accum=eng._d_k_accum,
                cold_prune_tau=eng.cold_prune_tau,
                keep_exact_top=eng.keep_exact_top,
            )

        # 2. 1-warp zero-sync split of M=3 tokens into Native vs W2_G128!
        w2_ptrs = self._w2_ptr_tables[il]
        _get_w19_module().get_kernel("moe_split_m3_native_w2_kernel").launch(
            (1,),
            (32,),
            (
                self._topk_ids_m4,
                self._d_k_active_m4,
                self._is_w2_u8[il],
                w2_ptrs["ffn_gate_exps.weight"],
                w2_ptrs["ffn_up_exps.weight"],
                w2_ptrs["ffn_down_exps.weight"],
                self._nat_ids_m3,
                self._nat_slot_m3,
                self._d_n_nat_m3,
                self._w2_ptrs_g_m3,
                self._w2_ptrs_u_m3,
                self._w2_ptrs_d_m3,
                self._w2_slot_m3,
                self._d_n_w2_m3,
                self._d_w2_hits_accum,
                int(M),
                int(k_max),
                int(self._safe_nat_eids[il]),
            ),
        )

        # 3A. Coalesced M=3 Native Experts (deduplicated across all 3 tokens!)
        moe_coalesce_m4(
            self._nat_ids_m3,
            unique_eids=self._u_eids,
            tok_mask=self._tok_mask,
            tok_slot_map=self._tok_slot_map,
            d_n_unique=self._d_n_unique,
        )
        self._d_unique_accum.add_(self._d_n_unique)

        ht_g = exps["ffn_gate_exps.weight"]
        ht_u = exps["ffn_up_exps.weight"]
        ht_d = exps["ffn_down_exps.weight"]

        if ht_g.ggml_type_id in COALESCED_M4_FUSED_TYPES and ht_g.ggml_type_id == ht_u.ggml_type_id:
            moe_coalesced_m4_fused_gate_up_swiglu_q8_1(
                ht_g.ptr_table, ht_u.ptr_table, self._x_q8_m4_2048,
                self._u_eids, self._tok_mask, self._tok_slot_map, self._d_n_unique,
                self._moe_act_q8_m4, ht_g.ggml_type_id, ht_g.N_out, ht_g.K, M=M,
            )
        else:
            moe_coalesced_m4_dp4a_gemv(
                ht_g.ptr_table, self._x_q8_m4_2048, self._u_eids, self._tok_mask, self._tok_slot_map, self._d_n_unique,
                self._moe_gate_m4, ht_g.ggml_type_id, ht_g.N_out, ht_g.K, M=M, x_is_per_slot=False,
            )
            moe_coalesced_m4_dp4a_gemv(
                ht_u.ptr_table, self._x_q8_m4_2048, self._u_eids, self._tok_mask, self._tok_slot_map, self._d_n_unique,
                self._moe_up_m4, ht_u.ggml_type_id, ht_u.N_out, ht_u.K, M=M, x_is_per_slot=False,
            )
            moe_swiglu_fuse(self._moe_gate_m4, self._moe_up_m4, out=self._moe_act_m4)
            quantize_x_q8_1(self._moe_act_m4, self._moe_act_q8_m4)
        moe_coalesced_m4_dp4a_gemv(
            ht_d.ptr_table, self._moe_act_q8_m4, self._u_eids, self._tok_mask, self._tok_slot_map, self._d_n_unique,
            self._nat_down_m3, ht_d.ggml_type_id, ht_d.N_out, ht_d.K, M=M, x_is_per_slot=True,
        )

        # 3B. Fast Per-Token GDDR6 W2_G128 (~0.9 hits/tok = ~10 us!) + Scatter-Merge into _moe_down_m4[m]
        merge_k = _get_w17_module().get_kernel("moe_merge_native_w2_down_kernel")
        n_u4 = (eng.n_embd * 2) // 16
        for m in range(M):
            dn_w2_m = self._d_n_w2_m3[m : m + 1]
            moe_batched_fused_gate_up_swiglu_w2_dp4a(
                self._w2_ptrs_g_m3[m], self._w2_ptrs_u_m3[m], self._x_q8_m4_2048[m], self._w2_act_q8_1,
                N_out=ht_g.N_out, K=ht_g.K, top_k=k_max, group_size=self.w2_group_size,
                d_k_active=dn_w2_m,
            )
            moe_batched_gemv_w2_dp4a(
                self._w2_ptrs_d_m3[m], self._w2_act_q8_1, self._w2_down_1,
                N_out=ht_d.N_out, K=ht_d.K, top_k=k_max, group_size=self.w2_group_size,
                x_is_per_slot=True, d_k_active=dn_w2_m,
            )
            merge_k.launch(
                ((n_u4 + 31) // 32, k_max),
                (32,),
                (
                    self._nat_down_m3[m],
                    self._nat_slot_m3[m],
                    self._d_n_nat_m3[m : m + 1],
                    self._w2_down_1,
                    self._w2_slot_m3[m],
                    dn_w2_m,
                    self._moe_down_m4[m],
                    int(n_u4),
                ),
            )

        # 4. 1-Read T=M Shared Expert (Wave 10A Native Q5_K Dual Gate+Up+SwiGLU+Q8_1!)
        t_gsh = bb.get("ffn_gate_shexp.weight")
        t_ush = bb.get("ffn_up_shexp.weight")
        if (
            t_gsh is not None
            and t_ush is not None
            and t_gsh.ggml_type_id == GGML_TYPE_Q5_K
            and t_ush.ggml_type_id == GGML_TYPE_Q5_K
        ):
            shexp_q5k_dual_gate_up_swiglu_q8_1(
                t_gsh.data, t_ush.data, self._x_q8_m4_2048, self._x_q8_m4_512,
                out_act_bf16=None, N_out=eng.n_ff_shexp, K=eng.n_embd,
            )
            sh_q8 = self._x_q8_m4_512
        else:
            eng._gemv_backbone_w45(il, "ffn_gate_shexp.weight", cur_m4, self._x_q8_m4_2048, self._sh_gate_m4, eng.n_ff_shexp, eng.n_embd)
            eng._gemv_backbone_w45(il, "ffn_up_shexp.weight", cur_m4, self._x_q8_m4_2048, self._sh_up_m4, eng.n_ff_shexp, eng.n_embd)
            moe_swiglu_fuse(self._sh_gate_m4, self._sh_up_m4, out=self._sh_act_m4)
            sh_q8 = quantize_x_q8_1(self._sh_act_m4, self._x_q8_m4_512)
        eng._gemv_backbone_w45(il, "ffn_down_shexp.weight", self._sh_act_m4, sh_q8, self._sh_down_m4, eng.n_embd, eng.n_ff_shexp)

        # 5. Fused Shared-Gate Dot + MoE Weighted Reduce + HC Combine + Next-Layer RMSNorm + BlockQ8_1!
        sh_gate_w = bb["ffn_gate_inp_shexp.weight"].data
        for m in range(M):
            moe_reduce_and_hc_combine_rmsnorm_q8_1(
                moe_down=self._moe_down_m4[m],
                topk_weights=self._topk_weights_m4[m],
                sh_down=self._sh_down_m4[m],
                sh_gate_w=sh_gate_w,
                cur_bf16=cur_m4[m],
                res_hc=self._res_hc_m4[m],
                ffn_inject=ffn_inj_m4[m],
                next_w_norm=next_w_norm,
                out_xn=(self._hc_xn_m4[m] if next_w_norm is not None else None),
                out_xn_q8_1=(self._x_q8_m4_8192[m] if next_w_norm is not None else None),
                d_k_active=self._d_k_active_m4[m : m + 1],
                eps=eng.eps,
            )


class Qwen4Wave19W2ColdMTPEngine:
    """Wave 19 Final Boss: `100` Native + `86` `W2_G128` (`186/256` VRAM!) + `top6_mass=0.90`
    + `K=2 (M=3)` Native `blk.40` MTP (`64` VRAM-only drafter experts) <= `9.60 GiB` @ `128K`!"""

    def __init__(
        self,
        w2_bin_path: str = DEFAULT_OUT_BIN,
        vram_expert_budget_gb: float = 4.18,
        n_w2_per_layer: int = 86,
        mtp_vram_experts: int = 64,
        max_ctx: int = 131072,
        K: int = 2,
        cold_prune_tau: float = 0.14,
        top6_mass: float = 0.90,
        keep_exact_top: int = 1,
        qsa_top_k: int = 2048,
        c2f_lm_head_path: str = C2F_128_PATH,
        device: str = "cuda:0",
        verbose: bool = True,
    ) -> None:
        assert K in (1, 2, 3)
        self.w2_bin_path = w2_bin_path
        self.vram_expert_budget_gb = float(vram_expert_budget_gb)
        self.n_w2_per_layer = int(n_w2_per_layer)
        self.mtp_vram_experts = int(mtp_vram_experts)
        self.max_ctx = int(max_ctx)
        self.K = int(K)
        self.M = self.K + 1
        self.verbose = bool(verbose)
        has_c2f = os.path.exists(c2f_lm_head_path)

        t_load0 = time.perf_counter()

        # 0. Read W2 cache header FIRST (0 VRAM!) so loader skips pinning Tier-2 W2 experts!
        hdr_pre, payload_base = load_cold_experts_w2_header(w2_bin_path)
        n_layers_hdr = int(hdr_pre["n_layers"])
        hot_ids_hdr: List[List[int]] = hdr_pre["hot_ids_by_layer"]
        w2_ids_hdr: List[List[int]] = hdr_pre["cold_ids_by_layer"]
        tier_vram_ids: Dict[int, List[int]] = {il: list(hot_ids_hdr[il]) for il in range(n_layers_hdr)}
        tier_skip_ids: Dict[int, set] = {il: set(w2_ids_hdr[il][: self.n_w2_per_layer]) for il in range(n_layers_hdr)}
        safe_nat_eids = [int(hot_ids_hdr[il][0]) for il in range(n_layers_hdr)]

        loader = Qwen4HybridLoader(
            vram_expert_budget_gb=self.vram_expert_budget_gb,
            load_mtp=True,
            mtp_on_vram=(self.mtp_vram_experts > 0),
            mtp_vram_experts=self.mtp_vram_experts,
            drop_cold_mtp_experts=(self.mtp_vram_experts > 0 and self.mtp_vram_experts < 256),
            token_embd_on_cpu=True,
            output_weight_on_pinned=False,
            tier_vram_ids_by_layer=tier_vram_ids,
            tier_skip_ids_by_layer=tier_skip_ids,
            device=device,
            verbose=verbose,
        )

        self.engine = Qwen4MoEEngine(
            loader=loader,
            vram_expert_budget_gb=self.vram_expert_budget_gb,
            max_ctx=self.max_ctx,
            load_mtp=True,
            mtp_on_vram=(self.mtp_vram_experts > 0),
            mtp_vram_experts=self.mtp_vram_experts,
            drop_cold_mtp_experts=(self.mtp_vram_experts > 0 and self.mtp_vram_experts < 256),
            token_embd_on_cpu=True,
            output_weight_on_pinned=False,
            kv_mode="int4",
            use_dp4a=True,
            compress_hc_w4=True,
            compress_backbone_w4=False,
            use_wave8_ultra=True,
            use_wave10_fusions=True,
            vram_router_mode="exact",
            cold_prune_tau=float(cold_prune_tau),
            keep_exact_top=int(keep_exact_top),
            adaptive_topk_tau=(float(top6_mass) if float(top6_mass) > 0.0 else 1.0),
            adaptive_topk_min_k=6,
            qsa_top_k=int(qsa_top_k),
            use_c2f_lm_head=has_c2f,
            c2f_lm_head_path=c2f_lm_head_path,
            device=device,
            verbose=verbose,
        )
        self.engine._owns_loader = True
        self.engine._refresh_vram_masks()
        self.freqs_file = str(hdr_pre.get("freqs_file", os.path.basename(MULTIDOMAIN_FREQS_PT)))

        # 1. Load Tier-2 W2_G128 experts directly into GPU VRAM
        self._load_w2_tier(w2_bin_path, hdr_pre, payload_base, self.n_w2_per_layer)
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Build M=3 Mixed-Precision Native + W2_G128 Verifier + blk.40 Drafter
        self.mtp = Qwen4Wave19W2MTPVerifier(
            self.engine,
            w2_ptr_tables=self._w2_ptr_tables,
            is_w2_u8=self._is_w2_u8,
            safe_nat_eids=safe_nat_eids,
            w2_group_size=self.w2_group_size,
            K=self.K,
            mtp_max_ctx=4096,
        )
        # Also attach a lightweight Wave 17 1-token engine sharing the SAME loaded tensors for fast prefill!
        self._w17_prefill = Qwen4Wave17W2ColdEngine.__new__(Qwen4Wave17W2ColdEngine)
        self._w17_prefill.engine = self.engine
        self._w17_prefill.w2_group_size = self.w2_group_size
        self._w17_prefill._w2_ptr_tables = self._w2_ptr_tables
        self._w17_prefill._is_w2_u8 = self._is_w2_u8
        self._w17_prefill.verbose = False
        dev = self.device
        k_max = self.engine.top_k
        self._w17_prefill._nat_ptrs_g = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w17_prefill._nat_ptrs_u = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w17_prefill._nat_ptrs_d = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w17_prefill._nat_slot_map = torch.empty((k_max,), device=dev, dtype=torch.int32)
        self._w17_prefill._d_n_nat = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._w17_prefill._w2_ptrs_g = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w17_prefill._w2_ptrs_u = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w17_prefill._w2_ptrs_d = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w17_prefill._w2_slot_map = torch.empty((k_max,), device=dev, dtype=torch.int32)
        self._w17_prefill._d_n_w2 = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._w17_prefill._d_w2_hits_accum = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._w17_prefill._nat_down = self.mtp._nat_down_m3[0]
        self._w17_prefill._w2_gate = self.mtp._w2_gate_1
        self._w17_prefill._w2_up = self.mtp._w2_up_1
        self._w17_prefill._w2_act = self.mtp._w2_act_1
        self._w17_prefill._w2_act_q8 = self.mtp._w2_act_q8_1
        self._w17_prefill._w2_down = self.mtp._w2_down_1
        self._w17_prefill._pool = None
        self._w17_prefill._g_l0 = None
        self._w17_prefill._g_l1_to_39_full = None
        self._w17_prefill._g_l1_to_39_c2f = None
        self._w17_prefill._captured = False

        # Pre-allocated pinned CPU staging for zero-malloc M=3 hot loop
        self._d_pos_m_cpu = torch.empty((self.M, 1), dtype=torch.int32, pin_memory=True)
        self._target_ids_cpu = torch.empty((self.M,), dtype=torch.int64, pin_memory=True)
        self._ple_m_cpu_pin = torch.empty((self.M, self.engine.n_embd), dtype=torch.bfloat16, pin_memory=True)

        self.load_time_s = time.perf_counter() - t_load0

    @property
    def device(self) -> torch.device:
        return self.engine.device

    def _load_w2_tier(self, bin_path: str, hdr: Dict[str, Any], payload_base: int, max_n_w2: int) -> None:
        eng = self.engine
        dev = eng.device
        self.w2_group_size = int(hdr["group_size"])
        cold_ids_by_layer: List[List[int]] = hdr["cold_ids_by_layer"]
        entry_map = {(int(e["layer"]), str(e["proj"])): e for e in hdr["entries"]}

        self._w2_bufs: List[Dict[str, torch.Tensor]] = []
        self._w2_ptr_tables: List[Dict[str, torch.Tensor]] = []
        self._is_w2_u8: List[torch.Tensor] = []

        total_w2_loaded = 0
        total_w2_bytes = 0
        total_vram_experts = 0

        with open(bin_path, "rb") as f:
            for il in range(eng.n_layers):
                ht_nat = eng.loader.layers[il].routed_experts["ffn_gate_exps.weight"]
                nat_is_vram = ht_nat.is_vram_cpu
                keep_pairs: List[Tuple[int, int]] = []
                for f_idx, eid in enumerate(cold_ids_by_layer[il]):
                    if not nat_is_vram[eid]:
                        keep_pairs.append((f_idx, int(eid)))
                        if len(keep_pairs) >= max_n_w2:
                            break
                n_keep = len(keep_pairs)
                layer_bufs: Dict[str, torch.Tensor] = {}
                layer_ptrs: Dict[str, torch.Tensor] = {}

                for proj in EXPERT_PROJS:
                    ent = entry_map[(il, proj)]
                    stride = int(ent["w2_stride_bytes"])
                    off_0 = payload_base + int(ent["offset_bytes"])
                    buf_cpu = torch.empty((n_keep, stride), dtype=torch.uint8)
                    for slot_i, (f_idx, _eid) in enumerate(keep_pairs):
                        f.seek(off_0 + f_idx * stride)
                        raw = f.read(stride)
                        buf_cpu[slot_i].copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                    buf_gpu = buf_cpu.to(dev, non_blocking=False)
                    base_ptr = int(buf_gpu.data_ptr())
                    ptrs_cpu = np.zeros((eng.n_experts,), dtype=np.int64)
                    for slot_i, (_f_idx, eid) in enumerate(keep_pairs):
                        ptrs_cpu[eid] = base_ptr + slot_i * stride
                    layer_bufs[proj] = buf_gpu
                    layer_ptrs[proj] = torch.from_numpy(ptrs_cpu).to(dev)
                    total_w2_bytes += int(buf_gpu.nbytes)

                is_w2_np = np.zeros((eng.n_experts,), dtype=np.uint8)
                for _f_idx, eid in keep_pairs:
                    is_w2_np[eid] = 1
                is_w2_gpu = torch.from_numpy(is_w2_np).to(dev)
                self._is_w2_u8.append(is_w2_gpu)

                combined_vram_u8 = torch.clamp(eng._is_vram_u8[il] + is_w2_gpu, max=1).to(torch.uint8).contiguous()
                eng._is_vram_u8[il] = combined_vram_u8
                self._w2_bufs.append(layer_bufs)
                self._w2_ptr_tables.append(layer_ptrs)
                total_w2_loaded += n_keep
                total_vram_experts += int(combined_vram_u8.sum().item())

        self.w2_tier_stats = {
            "w2_group_size": self.w2_group_size,
            "native_vram_per_layer": eng.loader.n_vram_experts_per_layer,
            "w2_vram_per_layer": round(total_w2_loaded / max(1, eng.n_layers), 2),
            "total_vram_per_layer": round(total_vram_experts / max(1, eng.n_layers), 2),
            "w2_vram_gb": round(total_w2_bytes / (1024 ** 3), 3),
        }

    @torch.inference_mode()
    def capture_all_graphs(self, capture_c2f: bool = True) -> Dict[str, Any]:
        has_c2f = bool(capture_c2f and self.engine._c2f_head is not None)
        pf_cap = self._w17_prefill.capture_graphs(capture_c2f=has_c2f)
        mtp_cap = self.mtp.capture_all_graphs(capture_c2f=has_c2f)
        gc.collect()
        torch.cuda.empty_cache()
        return {"w17_prefill": pf_cap, "w19_mtp_m3": mtp_cap}

    def vram_report(self) -> Dict[str, Any]:
        alloc_gb = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        res_gb = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
        pinned_gb = self.engine.loader.stats["total_pinned_ram_mb"] / 1024.0
        return {
            "vram_allocated_gb": round(alloc_gb, 3),
            "vram_reserved_gb": round(res_gb, 3),
            "vram_within_9_60_gb": bool(alloc_gb <= 9.60),
            "vram_within_9_65_reserved": bool(res_gb <= 9.65),
            "pinned_ram_gb": round(pinned_gb, 3),
        }

    def seed_kv_context(self, target_ctx: int) -> None:
        self.mtp.seed_kv_context(target_ctx)

    @torch.inference_mode()
    def verify_m3_zero_malloc(
        self,
        tokens_m3: Sequence[int],
        start_pos: int,
        use_c2f: bool = True,
    ) -> Tuple[List[int], torch.Tensor]:
        mtp = self.mtp
        eng = self.engine
        M = self.M
        assert mtp._captured and len(tokens_m3) == M

        ple_future = None
        if eng.ple_layers and eng.loader.engram.available and eng.ple_head_vocab_sizes:
            all_rows: List[int] = []
            hist = list(eng.prev_tokens)
            for tid in tokens_m3:
                rows_m = ple_ngram_hash_host(
                    int(tid), hist, eng.ple_ngram, eng.ple_heads_per_ngram,
                    eng.ple_eos_token_id, eng.ple_multipliers, eng.ple_head_vocab_sizes, eng.ple_head_offsets,
                )
                all_rows.extend(rows_m)
                hist.append(int(tid))
                if len(hist) > eng.ple_ngram:
                    hist = hist[-eng.ple_ngram :]
            ple_future = eng._ple_executor.submit(eng.loader.engram.gather_ple_rows, all_rows)

        for m in range(M):
            emb = eng._embed_token_bf16(int(tokens_m3[m]))
            mtp._res_hc_m4[m].copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))
            self._d_pos_m_cpu[m, 0] = start_pos + m
        mtp._d_pos_m.copy_(self._d_pos_m_cpu, non_blocking=True)

        assert mtp._g_m4_layer0 is not None
        mtp._g_m4_layer0.replay()

        if ple_future is not None:
            ple_f32 = ple_future.result()
            self._ple_m_cpu_pin.copy_(ple_f32.reshape(M, eng.n_embd).to(dtype=torch.bfloat16))
            mtp._ple_emb_m4_gpu.copy_(self._ple_m_cpu_pin, non_blocking=True)
        else:
            mtp._ple_emb_m4_gpu.zero_()

        g1 = mtp._g_m4_1_to_39_c2f if (use_c2f and mtp._g_m4_1_to_39_c2f is not None) else mtp._g_m4_1_to_39_full
        assert g1 is not None
        g1.replay()

        self._target_ids_cpu.copy_(mtp._target_ids_m4, non_blocking=False)
        return self._target_ids_cpu.tolist(), mtp._h_trunk_m4

    @torch.inference_mode()
    def generate_wave19(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        use_c2f: bool = True,
        use_chat_template: bool = True,
    ) -> Dict[str, Any]:
        mtp = self.mtp
        eng = self.engine
        assert mtp._captured and self._w17_prefill._captured
        eng.reset_state()
        mtp.drafter.reset_state()
        mtp.stats = type(mtp.stats)()
        mtp._d_unique_accum.zero_()
        mtp._d_w2_hits_accum.zero_()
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

        # 1. Prompt prefill on Wave 17 2-Graph + blk.40 KV prefill
        t_pf0 = time.perf_counter()
        t_0 = prompt_ids[-1]
        for idx, tid in enumerate(prompt_ids):
            t_0 = self._w17_prefill.decode_step(tid, use_c2f=use_c2f)
            if idx < len(prompt_ids) - 1:
                mtp.drafter.prefill_step(prompt_ids[idx + 1], eng._res_hc, pos=idx)
        h_trunk_hc = eng._res_hc.clone()
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        mtp._d_unique_accum.zero_()
        mtp._d_w2_hits_accum.zero_()
        eng._d_k_accum.zero_()

        gen_ids: List[int] = [int(t_0)]
        t_dec0 = time.perf_counter()

        while len(gen_ids) < max_new_tokens:
            if gen_ids[-1] == tok.eos_token_id:
                break
            if eng.cur_pos + self.M >= eng.max_ctx:
                break

            drafts = mtp.drafter.draft_k_tokens(
                start_token_id=gen_ids[-1],
                h_trunk_hc=h_trunk_hc,
                start_pos=eng.cur_pos - 1,
                K=self.K,
                use_c2f=use_c2f,
            )
            mtp.stats.total_drafted += self.K

            verify_tokens = [gen_ids[-1]] + drafts
            start_pos = eng.cur_pos
            target_ids, h_trunk_m3 = self.verify_m3_zero_malloc(verify_tokens, start_pos=start_pos, use_c2f=use_c2f)

            n_acc_drafts = 0
            for k in range(self.K):
                if target_ids[k] == drafts[k]:
                    n_acc_drafts += 1
                else:
                    break

            emitted = [target_ids[k] for k in range(n_acc_drafts + 1)]
            committed = n_acc_drafts + 1

            mtp.rollback_to(accepted=committed, start_pos=start_pos, verified_tokens=verify_tokens)
            mtp.drafter.sync_after_commit(verify_tokens, h_trunk_m3, start_pos=start_pos, n_acc_drafts=n_acc_drafts)
            h_trunk_hc.copy_(h_trunk_m3[n_acc_drafts])

            mtp.stats.total_cycles += 1
            mtp.stats.total_accepted_drafts += n_acc_drafts
            mtp.stats.total_emitted += len(emitted)

            for tid in emitted:
                gen_ids.append(int(tid))
                if tid == tok.eos_token_id or len(gen_ids) >= max_new_tokens:
                    break

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0
        n_dec = max(1, len(gen_ids) - 1)
        tok_s = n_dec / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / n_dec
        n_layer_calls = max(1, mtp.stats.total_cycles * eng.n_layers)
        u_nat_avg = float(mtp._d_unique_accum.item()) / float(n_layer_calls)
        w2_hits_per_cycle_layer = float(mtp._d_w2_hits_accum.item()) / float(n_layer_calls)
        k_avg = float(eng._d_k_accum.item()) / float(n_layer_calls * self.M)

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
            "alpha": round(mtp.stats.acceptance_rate, 4),
            "tau": round(mtp.stats.mean_accepted_per_cycle, 3),
            "cycles": mtp.stats.total_cycles,
            "k_avg": round(k_avg, 2),
            "u_nat_avg": round(u_nat_avg, 2),
            "w2_hits_per_cycle_layer": round(w2_hits_per_cycle_layer, 2),
            "vram_gb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
            "vram_reserved_gb": round(torch.cuda.memory_reserved(self.device) / (1024 ** 3), 3),
            "pinned_ram_gb": round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        }

    def close(self) -> None:
        self.engine.close()


__all__ = [
    "Qwen4Wave19W2MTPVerifier",
    "Qwen4Wave19W2ColdMTPEngine",
]
