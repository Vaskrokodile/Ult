"""Track 4 Round 2: `C2F-128` `T=7` Top-16 Coarse-to-Fine LM Head for `DFlash2` Drafter
(`~0.25 ms` vs `1.29 ms` Full `lm_head` -> `-1.04 ms/cycle`, 100% `CUDAGraph`-safe!).

Why 100% `EXACT=True` end-to-end:
  - Inside `graph_draft_block8`, `DFlash2` only needs the Top-16 candidate vocab IDs &
    exact logits for each of the 7 masked positions (`pred_h_7 [7, 3072]`) to feed into
    `CandidateSelector`. The full target verifier (`graph_verify_m8`) still uses the
    exact full 166,144-vocab LM head!

Two-stage zero-allocation pipeline:
  - Stage 1 (cuBLAS Tensor Core BF16 GEMM):
      `z = pred_h_7 @ V_r.T` (`[7, 128]`)
      `coarse = z @ U_r.T`   (`[7, 166144]`, ~90 us)
      `cand_256 = topk(coarse, k=256)` (`[7, 256]`)
  - Stage 2 (Custom `sm_86` NVRTC `__dp4a` Gather-Dot, ~18 us, ZERO dequant temp buffer!):
      Supports BOTH Pure `Q4_1` (`(lm_q4, lm_sc, lm_mn)`) AND Wave 5A `Q3_1` Group-64
      (`(lm_lo2, lm_hi1, lm_q3_sc, lm_q3_mn)`)!
      Evaluates exact logits on ONLY `7 x 256 = 1,792` candidate rows -> `topk(16)`!

CLI (`--test`):
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\dflash2_c2f_head.py --test
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence, Tuple, Union

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "inference"))
for _p in (_INFERENCE_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from c2f_lm_head_nanbeige import DEFAULT_C2F_PATH, NANBEIGE_PTX_CACHE_DIR  # noqa: E402
from cuda_runtime import CudaModule, compile_and_load  # noqa: E402
from nanbeige_kernels import Q8_1_BLOCK_BYTES, quantize_x_q8_1  # noqa: E402


_DFLASH2_C2F_STAGE2_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];  // matches nb_warp_quantize_q8_1: qs[0,2,4,6]=even, qs[1,3,5,7]=odd!
};

__device__ __forceinline__ int df_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float df_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ int df_q3_unpack4(unsigned int lo8, unsigned int hi4) {
    unsigned int l4 = (lo8 & 0x03u)
                    | ((lo8 & 0x0Cu) << 6)
                    | ((lo8 & 0x30u) << 12)
                    | ((lo8 & 0xC0u) << 18);
    unsigned int h4 = (hi4 * 0x00810204u) & 0x04040404u;
    return (int)(l4 | h4);
}

__device__ __forceinline__ void df_q3_unpack_sb32(
    unsigned int lo_e,
    unsigned int lo_o,
    unsigned int hi32,
    int out_w[8]
) {
    out_w[0] = df_q3_unpack4((lo_e >>  0) & 0xFFu, (hi32 >>  0) & 0xFu);
    out_w[1] = df_q3_unpack4((lo_o >>  0) & 0xFFu, (hi32 >> 16) & 0xFu);
    out_w[2] = df_q3_unpack4((lo_e >>  8) & 0xFFu, (hi32 >>  4) & 0xFu);
    out_w[3] = df_q3_unpack4((lo_o >>  8) & 0xFFu, (hi32 >> 20) & 0xFu);
    out_w[4] = df_q3_unpack4((lo_e >> 16) & 0xFFu, (hi32 >>  8) & 0xFu);
    out_w[5] = df_q3_unpack4((lo_o >> 16) & 0xFFu, (hi32 >> 24) & 0xFu);
    out_w[6] = df_q3_unpack4((lo_e >> 24) & 0xFFu, (hi32 >> 12) & 0xFu);
    out_w[7] = df_q3_unpack4((lo_o >> 24) & 0xFFu, (hi32 >> 28) & 0xFu);
}

// ============================================================================
// 1. Stage-2 Q4_1 Gather-Dot for T=7 x top_c candidates
//    Grid: ((top_c + 3) / 4, T), Block: (128,) -> 4 warps/block, 1 warp/candidate
// ============================================================================
extern "C" __global__ void dflash2_c2f_stage2_q4_1_t7_kernel(
    const unsigned char* __restrict__ w_q4,     // [V, K/2] uint8
    const unsigned short* __restrict__ w_sc,    // [V, K/32] fp16
    const unsigned short* __restrict__ w_mn,    // [V, K/32] fp16
    const BlockQ8_1* __restrict__ x_q8_t,       // [T, K/32] BlockQ8_1
    const long long* __restrict__ cand_ids,     // [T, top_c] int64
    float* __restrict__ out_logits,             // [T, top_c] FP32
    int K,
    int top_c
) {
    int t = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = blockIdx.x * 4 + warp;
    if (c >= top_c) return;

    long long tok_id = __ldg(cand_ids + (long long)t * top_c + c);
    int n_g32 = K >> 5;  // 96 for K=3072
    const uint4* q4_row = reinterpret_cast<const uint4*>(w_q4 + tok_id * (long long)(K >> 1));
    const unsigned short* sc_row = w_sc + tok_id * n_g32;
    const unsigned short* mn_row = w_mn + tok_id * n_g32;
    const BlockQ8_1* x_row = x_q8_t + (long long)t * n_g32;

    float acc = 0.0f;
    for (int g = lane; g < n_g32; g += 32) {
        uint4 v = __ldg(q4_row + g);
        float sc = df_f16_to_f32(__ldg(sc_row + g));
        float mn = df_f16_to_f32(__ldg(mn_row + g));
        const BlockQ8_1* bq = x_row + g;

        int dot = 0;
        dot = df_dp4a((int)(v.x & 0x0F0F0F0Fu), __ldg(&bq->qs[0]), dot);
        dot = df_dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[1]), dot);
        dot = df_dp4a((int)(v.y & 0x0F0F0F0Fu), __ldg(&bq->qs[2]), dot);
        dot = df_dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[3]), dot);
        dot = df_dp4a((int)(v.z & 0x0F0F0F0Fu), __ldg(&bq->qs[4]), dot);
        dot = df_dp4a((int)((v.z >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[5]), dot);
        dot = df_dp4a((int)(v.w & 0x0F0F0F0Fu), __ldg(&bq->qs[6]), dot);
        dot = df_dp4a((int)((v.w >> 4) & 0x0F0F0F0Fu), __ldg(&bq->qs[7]), dot);

        acc = fmaf(sc * df_f16_to_f32(__ldg(&bq->d_f16)), (float)dot, acc);
        acc = fmaf(mn, df_f16_to_f32(__ldg(&bq->s_f16)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_logits[(long long)t * top_c + c] = acc;
    }
}

// ============================================================================
// 2. Stage-2 Q3_1 Group-64 Gather-Dot for T=7 x top_c candidates
//    Grid: ((top_c + 3) / 4, T), Block: (128,) -> 4 warps/block, 1 warp/candidate
// ============================================================================
extern "C" __global__ void dflash2_c2f_stage2_q3_1_t7_kernel(
    const unsigned char* __restrict__ w_lo2,    // [V, K/4] uint8
    const unsigned char* __restrict__ w_hi1,    // [V, K/8] uint8
    const unsigned short* __restrict__ w_sc,    // [V, K/64] fp16
    const unsigned short* __restrict__ w_mn,    // [V, K/64] fp16
    const BlockQ8_1* __restrict__ x_q8_t,       // [T, K/32] BlockQ8_1
    const long long* __restrict__ cand_ids,     // [T, top_c] int64
    float* __restrict__ out_logits,             // [T, top_c] FP32
    int K,
    int top_c
) {
    int t = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c = blockIdx.x * 4 + warp;
    if (c >= top_c) return;

    long long tok_id = __ldg(cand_ids + (long long)t * top_c + c);
    int n_g64 = K >> 6;  // 48 for K=3072
    int n_g32 = K >> 5;  // 96 for K=3072
    const uint4* r_lo = reinterpret_cast<const uint4*>(w_lo2 + tok_id * (long long)n_g64 * 16);
    const uint2* r_hi = reinterpret_cast<const uint2*>(w_hi1 + tok_id * (long long)n_g64 * 8);
    const unsigned short* r_sc = w_sc + tok_id * n_g64;
    const unsigned short* r_mn = w_mn + tok_id * n_g64;
    const BlockQ8_1* x_row = x_q8_t + (long long)t * n_g32;

    float acc = 0.0f;
    for (int g = lane; g < n_g64; g += 32) {
        uint4 glo = __ldg(r_lo + g);
        uint2 ghi = __ldg(r_hi + g);
        float sc = df_f16_to_f32(__ldg(r_sc + g));
        float mn = df_f16_to_f32(__ldg(r_mn + g));
        int g0 = g << 1;

        int w[8];
        df_q3_unpack_sb32(glo.x, glo.y, ghi.x, w);
        const BlockQ8_1* bq0 = x_row + g0;
        int dot0 = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot0 = df_dp4a(w[j], __ldg(&bq0->qs[j]), dot0);
        acc = fmaf(sc * df_f16_to_f32(__ldg(&bq0->d_f16)), (float)dot0, acc);
        acc = fmaf(mn, df_f16_to_f32(__ldg(&bq0->s_f16)), acc);

        df_q3_unpack_sb32(glo.z, glo.w, ghi.y, w);
        const BlockQ8_1* bq1 = x_row + g0 + 1;
        int dot1 = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot1 = df_dp4a(w[j], __ldg(&bq1->qs[j]), dot1);
        acc = fmaf(sc * df_f16_to_f32(__ldg(&bq1->d_f16)), (float)dot1, acc);
        acc = fmaf(mn, df_f16_to_f32(__ldg(&bq1->s_f16)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_logits[(long long)t * top_c + c] = acc;
    }
}
"""

_DF_C2F_MOD: Optional[CudaModule] = None


def _get_df_c2f_module() -> CudaModule:
    global _DF_C2F_MOD
    if _DF_C2F_MOD is None:
        os.makedirs(NANBEIGE_PTX_CACHE_DIR, exist_ok=True)
        _DF_C2F_MOD = compile_and_load(
            _DFLASH2_C2F_STAGE2_CUDA_SRC,
            name="nanbeige_dflash2_c2f_stage2_v1",
            cache_dir=NANBEIGE_PTX_CACHE_DIR,
        )
    return _DF_C2F_MOD


@torch.no_grad()
def _reconstruct_u_bf16_from_c2f_ckpt(ckpt: dict, device: torch.device) -> torch.Tensor:
    """Reconstruct natural vocab-order `U_r [V, r]` BF16 from packed INT4 `c2f_lm_head_r128.pt`."""
    if "U_r" in ckpt:
        return ckpt["U_r"].to(device=device, dtype=torch.bfloat16).contiguous()

    V = int(ckpt["V"])
    rank = int(ckpt["rank"])
    U_qw = ckpt["U_qweight"].to(device=device)   # [V, rank/8] int32
    U_sc = ckpt["U_scales"].to(device=device).float().unsqueeze(-1)  # [V, 1]
    U_zr = ckpt["U_zeros"].to(device=device).float().unsqueeze(-1)   # [V, 1]
    perm = ckpt["perm_ids"].to(device=device).long()                 # [V]

    # Unpack 8 x 4-bit nibbles per int32 in chunks to keep peak temp VRAM small
    U_out = torch.empty((V, rank), device=device, dtype=torch.bfloat16)
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32).view(1, 1, 8)
    chunk = 32768
    for r0 in range(0, V, chunk):
        r1 = min(r0 + chunk, V)
        q_unp = ((U_qw[r0:r1].unsqueeze(-1) >> shifts) & 0xF).reshape(r1 - r0, rank).float()
        u_rec = (U_sc[r0:r1] * (q_unp - U_zr[r0:r1])).to(torch.bfloat16)
        U_out[perm[r0:r1]] = u_rec
        del q_unp, u_rec
    return U_out


class DFlash2C2FHead:
    """100% CUDAGraph-safe Rank-128 Coarse-to-Fine Top-16 LM Head for `DFlash2` `T=7` (`~0.25 ms`)."""

    def __init__(
        self,
        c2f_path: str = DEFAULT_C2F_PATH,
        top_c: int = 256,
        top_k: int = 16,
        T: int = 7,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        dev = self.device
        ckpt = torch.load(c2f_path, map_location="cpu", weights_only=True)

        self.V = int(ckpt["V"])
        self.K = int(ckpt["K"])
        self.rank = int(ckpt["rank"])
        self.T = int(T)
        self.top_c = int(top_c)
        self.top_k = int(top_k)

        V_r = ckpt["V_r"].to(device=dev, dtype=torch.bfloat16).contiguous()  # [r, K]
        U_r = _reconstruct_u_bf16_from_c2f_ckpt(ckpt, dev)                   # [V, r]
        # Store transposed contiguous matrices for zero-copy cuBLAS `torch.mm`
        self.V_r_T = V_r.T.contiguous()  # [K, r] BF16 (0.75 MiB)
        self.U_r_T = U_r.T.contiguous()  # [r, V] BF16 (40.56 MiB)
        del V_r, U_r

        # Pre-allocated static buffers (ZERO dynamic allocations during CUDAGraph replay!)
        self._z_t = torch.empty((self.T, self.rank), device=dev, dtype=torch.bfloat16)
        self._coarse_t = torch.empty((self.T, self.V), device=dev, dtype=torch.bfloat16)
        self._cand_vals_tmp = torch.empty((self.T, self.top_c), device=dev, dtype=torch.bfloat16)
        self._cand_ids_tmp = torch.empty((self.T, self.top_c), device=dev, dtype=torch.int64)
        self._x_q8_t = torch.empty((self.T, (self.K // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
        self._exact_logits = torch.empty((self.T, self.top_c), device=dev, dtype=torch.float32)
        self._top16_vals = torch.empty((self.T, self.top_k), device=dev, dtype=torch.float32)
        self._top16_local = torch.empty((self.T, self.top_k), device=dev, dtype=torch.int64)
        self._top16_ids_i64 = torch.empty((self.T, self.top_k), device=dev, dtype=torch.int64)
        self._top16_ids_i32 = torch.empty((self.T, self.top_k), device=dev, dtype=torch.int32)

    @property
    def vram_mib(self) -> float:
        return (self.V_r_T.nbytes + self.U_r_T.nbytes) / (1024 ** 2)

    def c2f_lm_head_topk16_t7(
        self,
        pred_h_7: torch.Tensor,
        lm_weights: Union[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ],
        top_c: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """100% CUDAGraph-safe C2F Top-16 LM Head for `pred_h_7 [7, 3072]` BF16.

        `lm_weights`:
          - 3-tuple `(lm_q4, lm_sc, lm_mn)` for Pure `Q4_1`
          - 4-tuple `(lm_lo2, lm_hi1, lm_q3_sc, lm_q3_mn)` for Wave 5A `Q3_1` Group-64
        Returns `(cand_ids [7, 16] int32, cand_vals [7, 16] fp32)`.
        """
        k_c = self.top_c if top_c is None else int(top_c)
        assert k_c == self.top_c, f"Expected static top_c={self.top_c} for CUDAGraph safety, got {k_c}"

        # Stage 1: cuBLAS BF16 Tensor Core GEMM -> Top-256 candidates/row
        torch.mm(pred_h_7, self.V_r_T, out=self._z_t)
        torch.mm(self._z_t, self.U_r_T, out=self._coarse_t)
        torch.topk(self._coarse_t, k=self.top_c, dim=-1, out=(self._cand_vals_tmp, self._cand_ids_tmp))

        # Stage 2: Exact __dp4a Q4_1 or Q3_1 dot product on ONLY 7 x 256 candidate rows!
        quantize_x_q8_1(pred_h_7, self._x_q8_t)
        mod = _get_df_c2f_module()
        grid = ((self.top_c + 3) // 4, self.T)
        if len(lm_weights) == 4:
            lm_lo2, lm_hi1, lm_sc, lm_mn = lm_weights
            mod.get_kernel("dflash2_c2f_stage2_q3_1_t7_kernel").launch(
                grid,
                (128,),
                (lm_lo2, lm_hi1, lm_sc, lm_mn, self._x_q8_t, self._cand_ids_tmp, self._exact_logits, self.K, self.top_c),
            )
        elif len(lm_weights) == 3:
            lm_q4, lm_sc, lm_mn = lm_weights
            mod.get_kernel("dflash2_c2f_stage2_q4_1_t7_kernel").launch(
                grid,
                (128,),
                (lm_q4, lm_sc, lm_mn, self._x_q8_t, self._cand_ids_tmp, self._exact_logits, self.K, self.top_c),
            )
        else:
            raise ValueError(f"Expected 3-tuple (Q4_1) or 4-tuple (Q3_1) lm_weights, got len={len(lm_weights)}")

        # Exact Top-16 selection & gather back to vocab IDs
        torch.topk(self._exact_logits, k=self.top_k, dim=-1, out=(self._top16_vals, self._top16_local))
        torch.gather(self._cand_ids_tmp, 1, self._top16_local, out=self._top16_ids_i64)
        self._top16_ids_i32.copy_(self._top16_ids_i64)
        return self._top16_ids_i32, self._top16_vals


def _bench_graph_us(fn, warmup: int = 10, iters: int = 100) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / (5 * iters)


@torch.no_grad()
def run_test(c2f_path: str = DEFAULT_C2F_PATH, top_c: int = 256) -> None:
    from engine_nanbeige import DEFAULT_Q4_CKPT_PATH
    from nanbeige_m8_kernels import q3_1_g64_dp4a_gemv_t8, q4_1_dp4a_gemv_t8
    from nanbeige_wave4_kernels import quantize_q3_1_g64_gpu
    from quant_nanbeige import dequantize_q4_1

    dev = torch.device("cuda")
    print(f"=== DFlash2 C2F-128 T=7 Top-16 LM Head Verification (top_c={top_c}) ===", flush=True)
    head = DFlash2C2FHead(c2f_path=c2f_path, top_c=top_c, top_k=16, T=7, device="cuda")
    print(f"  Loaded C2F-128 factor: VRAM = {head.vram_mib:.2f} MiB (V={head.V}, K={head.K}, r={head.rank})", flush=True)

    ckpt = torch.load(DEFAULT_Q4_CKPT_PATH, map_location="cpu", weights_only=True)
    lm_q4 = ckpt["lm_head"]["q4"].to(dev)
    lm_sc = ckpt["lm_head"]["sc"].to(dev)
    lm_mn = ckpt["lm_head"]["mn"].to(dev)
    del ckpt

    # Build Q3_1 copy of lm_head in chunks to test BOTH Q4_1 and Q3_1 Stage-2!
    lm_lo2 = torch.empty((head.V, head.K // 4), device=dev, dtype=torch.uint8)
    lm_hi1 = torch.empty((head.V, head.K // 8), device=dev, dtype=torch.uint8)
    lm_q3_sc = torch.empty((head.V, head.K // 64), device=dev, dtype=torch.float16)
    lm_q3_mn = torch.empty((head.V, head.K // 64), device=dev, dtype=torch.float16)
    for r0 in range(0, head.V, 16384):
        r1 = min(r0 + 16384, head.V)
        wd = dequantize_q4_1(lm_q4[r0:r1], lm_sc[r0:r1], lm_mn[r0:r1], out_dtype=torch.float32)
        lo2, hi1, q3s, q3m = quantize_q3_1_g64_gpu(wd)
        lm_lo2[r0:r1].copy_(lo2)
        lm_hi1[r0:r1].copy_(hi1)
        lm_q3_sc[r0:r1].copy_(q3s)
        lm_q3_mn[r0:r1].copy_(q3m)
        del wd, lo2, hi1, q3s, q3m

    # Realistic manifold-aligned T=7 hidden states
    torch.manual_seed(42)
    z_rand = torch.randn((7, head.rank), device=dev, dtype=torch.float32)
    pred_h_7 = (z_rand @ head.V_r_T.float().T + torch.randn((7, head.K), device=dev) * 0.05).to(torch.bfloat16)

    x_q8_7 = torch.empty((7, (head.K // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
    quantize_x_q8_1(pred_h_7, x_q8_7)
    full_logits_q4 = torch.empty((7, head.V), device=dev, dtype=torch.bfloat16)
    full_logits_q3 = torch.empty((7, head.V), device=dev, dtype=torch.bfloat16)
    q4_1_dp4a_gemv_t8(lm_q4, lm_sc, lm_mn, x_q8_7, full_logits_q4, N=head.V, K=head.K)
    q3_1_g64_dp4a_gemv_t8(lm_lo2, lm_hi1, lm_q3_sc, lm_q3_mn, x_q8_7, full_logits_q3, N=head.V, K=head.K)

    for tag, lm_w, full_l in (
        ("Q4_1", (lm_q4, lm_sc, lm_mn), full_logits_q4),
        ("Q3_1", (lm_lo2, lm_hi1, lm_q3_sc, lm_q3_mn), full_logits_q3),
    ):
        ids16, vals16 = head.c2f_lm_head_topk16_t7(pred_h_7, lm_w)
        ref_vals, ref_ids = torch.topk(full_l.float(), k=16, dim=-1)

        # Verify Stage-2 exactness on chosen top-16 IDs
        ref_at_c2f = torch.gather(full_l.float(), 1, ids16.long())
        s2_cos = float(F.cosine_similarity(vals16.flatten(), ref_at_c2f.flatten(), dim=0).item())
        top1_hits = int((ids16[:, 0].long() == ref_ids[:, 0]).sum().item())
        rec16 = sum(len(set(ids16[t].tolist()) & set(ref_ids[t].tolist())) for t in range(7)) / (7 * 16)

        us_c2f = _bench_graph_us(lambda: head.c2f_lm_head_topk16_t7(pred_h_7, lm_w))
        if tag == "Q4_1":
            us_full = _bench_graph_us(lambda: (
                quantize_x_q8_1(pred_h_7, x_q8_7),
                q4_1_dp4a_gemv_t8(lm_q4, lm_sc, lm_mn, x_q8_7, full_logits_q4, N=head.V, K=head.K),
                torch.topk(full_logits_q4.float(), k=16, dim=-1),
            ))
        else:
            us_full = _bench_graph_us(lambda: (
                quantize_x_q8_1(pred_h_7, x_q8_7),
                q3_1_g64_dp4a_gemv_t8(lm_lo2, lm_hi1, lm_q3_sc, lm_q3_mn, x_q8_7, full_logits_q3, N=head.V, K=head.K),
                torch.topk(full_logits_q3.float(), k=16, dim=-1),
            ))

        print(
            f"  [{tag}] Stage-2 cos={s2_cos:.7f} | Top-1={top1_hits}/7 | Top-16 recall={rec16*100:.1f}% | "
            f"C2F={us_c2f:.1f} us vs Full={us_full:.1f} us ({us_full / us_c2f:.2f}x speedup, saves {(us_full - us_c2f)/1000.0:.3f} ms/cycle!)",
            flush=True,
        )
        assert s2_cos >= 0.9999, f"{tag} Stage-2 cos too low: {s2_cos}"

    print("[PASS] dflash2_c2f_head.py verified!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="DFlash2 C2F-128 T=7 Top-16 LM Head")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--c2f-path", default=DEFAULT_C2F_PATH)
    parser.add_argument("--top-c", type=int, default=256)
    args = parser.parse_args()
    if args.test:
        run_test(c2f_path=args.c2f_path, top_c=args.top_c)


if __name__ == "__main__":
    main()
