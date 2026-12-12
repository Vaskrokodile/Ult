"""Track 4 (Nanbeige4.3-3B) Wave 3 Moonshot Verification & Benchmark:
BitPlane-Split Cascaded Asymmetric Q4_1 SwiGLU MLP (H=3072, I=10752).

Verifies:
  1. `tau_gate = -100.0` (100% keep) matches exact dense Q4_1 MLP to `cos >= 0.99999`.
  2. Sweeps `tau_gate = -100.0, 0.0, 0.15, 0.30, 0.50` inside CUDAGraph, reporting
     keep_frac, cos vs dense MLP, Stage 1 us, Stage 2 us, Total us, and speedup vs dense!
"""

from __future__ import annotations

import os
import sys
from typing import Callable

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nanbeige_cascaded_kernels import (
    bitplane_q4_1_mlp_stage1_scout_refine,
    q4_1_down_t_sparse_add_res,
    repack_mlp_bitplane_q4_1,
)
from nanbeige_kernels import (
    dequantize_q4_1_gpu,
    q4_1_fused_gate_up_swiglu_q8_1,
    q4_1_gemv_add_res,
    quantize_q4_1_gpu,
    rmsnorm_q8_1,
)


def bench_graph_us(fn: Callable[[], None], reps: int = 12, iters: int = 30) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        g.replay()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) * 1000.0 / (iters * reps)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    torch.manual_seed(2026)

    H = 3072
    I = 10752

    # Realistic MLP weights & RMSNorm'd input (with slight negative bias on gate as in trained SwiGLU LLMs)
    x_bf16 = torch.randn((H,), device=dev, dtype=torch.bfloat16)
    norm_w = torch.ones((H,), device=dev, dtype=torch.bfloat16)
    x_q8 = rmsnorm_q8_1(x_bf16, norm_w, eps=1e-5)

    wg_f32 = torch.randn((I, H), device=dev, dtype=torch.float32) * 0.025
    wu_f32 = torch.randn((I, H), device=dev, dtype=torch.float32) * 0.025
    wd_f32 = torch.randn((H, I), device=dev, dtype=torch.float32) * 0.02

    wg_q4, wg_sc, wg_mn = quantize_q4_1_gpu(wg_f32)
    wu_q4, wu_sc, wu_mn = quantize_q4_1_gpu(wu_f32)
    wd_q4, wd_sc, wd_mn = quantize_q4_1_gpu(wd_f32)
    del wg_f32, wu_f32, wd_f32

    packed = repack_mlp_bitplane_q4_1(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, wd_q4, wd_sc, wd_mn)

    # Dense baseline: q4_1_fused_gate_up_swiglu_q8_1 + q4_1_gemv_add_res
    res_init = torch.randn((H,), device=dev, dtype=torch.bfloat16) * 0.2
    dense_act_q8 = torch.empty(((I // 32) * 36,), device=dev, dtype=torch.uint8)
    res_dense = res_init.clone()
    q4_1_fused_gate_up_swiglu_q8_1(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, dense_act_q8, N=I, K=H)
    q4_1_gemv_add_res(wd_q4, wd_sc, wd_mn, dense_act_q8, res_dense, N=H, K=I)
    torch.cuda.synchronize()

    # Exact FP32 reference using the exact Q4_1 dequantized matrices (to verify bitplane exactness!)
    wg_deq = dequantize_q4_1_gpu(wg_q4, wg_sc, wg_mn)
    wu_deq = dequantize_q4_1_gpu(wu_q4, wu_sc, wu_mn)
    wd_t_deq = dequantize_q4_1_gpu(packed["wd_t_q4"], packed["wd_t_sc"], packed["wd_t_mn"])
    # Dequantize x_q8 for exact Q8_1 dot product reference
    raw_x = x_q8.reshape(H // 32, 36)
    dx = raw_x[:, 0:2].contiguous().view(torch.float16).float()
    qx = raw_x[:, 4:36].contiguous().view(torch.int8).float().view(H // 32, 4, 2, 4).permute(0, 1, 3, 2).reshape(H // 32, 32)
    x_q8_f32 = (dx * qx).reshape(H)
    exact_act = F.silu(wg_deq @ x_q8_f32) * (wu_deq @ x_q8_f32)
    exact_out_mlp = exact_act @ wd_t_deq
    exact_res = res_init.float() + exact_out_mlp
    del wg_deq, wu_deq, wd_t_deq

    t_dense_us = bench_graph_us(
        lambda: (
            q4_1_fused_gate_up_swiglu_q8_1(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x_q8, dense_act_q8, N=I, K=H),
            q4_1_gemv_add_res(wd_q4, wd_sc, wd_mn, dense_act_q8, res_dense, N=H, K=I),
        )
    )
    print(f"\n[BASELINE] Dense Q4_1 MLP (gate+up+SwiGLU+Q8_1 + down+res): {t_dense_us:.2f} us (44L = {t_dense_us * 44 / 1000:.2f} ms)")

    active_idx = torch.empty((I,), device=dev, dtype=torch.int32)
    active_act = torch.empty((I,), device=dev, dtype=torch.float32)
    d_n_active = torch.empty((1,), device=dev, dtype=torch.int32)

    print("\n=== BitPlane-Split Cascaded Asymmetric Q4_1 SwiGLU MLP Sweep (H=3072, I=10752) ===")
    print(
        f"  {'tau_gate':>8s} | {'keep %':>7s} | {'cos(exact)':>10s} | {'cos(mlp)':>9s} | "
        f"{'Stg1 us':>8s} | {'Stg2 us':>8s} | {'Tot us':>8s} | {'Speedup':>8s}"
    )
    print("  " + "-" * 86)

    for tau in [-100.0, 0.0, 0.15, 0.30, 0.50]:
        res_casc = res_init.clone()
        bitplane_q4_1_mlp_stage1_scout_refine(
            packed["wg_hi_2b"], packed["wg_lo_2b"], packed["wg_sc"], packed["wg_mn"],
            packed["wu_q4"], packed["wu_sc"], packed["wu_mn"],
            x_q8, tau, active_idx, active_act, d_n_active, I=I, K=H, reset_count=True,
        )
        q4_1_down_t_sparse_add_res(
            packed["wd_t_q4"], packed["wd_t_sc"], packed["wd_t_mn"],
            active_idx, active_act, d_n_active, res_casc, H=H,
        )
        torch.cuda.synchronize()

        n_act = int(d_n_active.item())
        keep_pct = 100.0 * n_act / I
        cos_res = float(F.cosine_similarity(res_casc.float(), exact_res, dim=0).item())
        cos_mlp = float(F.cosine_similarity(res_casc.float() - res_init.float(), exact_out_mlp, dim=0).item())
        if tau <= -50.0:
            assert n_act == I, f"Expected 100% keep at tau={tau}, got {n_act}/{I}"
            assert cos_res >= 0.99999 and cos_mlp >= 0.99999, (
                f"tau={tau} exactness failed: cos_res={cos_res:.7f}, cos_mlp={cos_mlp:.7f}"
            )

        # CUDAGraph benchmark Stage 1, Stage 2, and Full Cascaded MLP
        t_s1 = bench_graph_us(
            lambda: bitplane_q4_1_mlp_stage1_scout_refine(
                packed["wg_hi_2b"], packed["wg_lo_2b"], packed["wg_sc"], packed["wg_mn"],
                packed["wu_q4"], packed["wu_sc"], packed["wu_mn"],
                x_q8, tau, active_idx, active_act, d_n_active, I=I, K=H, reset_count=True,
            )
        )
        # Re-run Stage 1 once so d_n_active holds exact count for Stage 2 benchmark
        bitplane_q4_1_mlp_stage1_scout_refine(
            packed["wg_hi_2b"], packed["wg_lo_2b"], packed["wg_sc"], packed["wg_mn"],
            packed["wu_q4"], packed["wu_sc"], packed["wu_mn"],
            x_q8, tau, active_idx, active_act, d_n_active, I=I, K=H, reset_count=True,
        )
        t_s2 = bench_graph_us(
            lambda: q4_1_down_t_sparse_add_res(
                packed["wd_t_q4"], packed["wd_t_sc"], packed["wd_t_mn"],
                active_idx, active_act, d_n_active, res_casc, H=H,
            )
        )
        t_tot = bench_graph_us(
            lambda: (
                bitplane_q4_1_mlp_stage1_scout_refine(
                    packed["wg_hi_2b"], packed["wg_lo_2b"], packed["wg_sc"], packed["wg_mn"],
                    packed["wu_q4"], packed["wu_sc"], packed["wu_mn"],
                    x_q8, tau, active_idx, active_act, d_n_active, I=I, K=H, reset_count=True,
                ),
                q4_1_down_t_sparse_add_res(
                    packed["wd_t_q4"], packed["wd_t_sc"], packed["wd_t_mn"],
                    active_idx, active_act, d_n_active, res_casc, H=H,
                ),
            )
        )
        print(
            f"  {tau:>8.2f} | {keep_pct:>6.1f}% | {cos_res:>10.6f} | {cos_mlp:>9.6f} | "
            f"{t_s1:>8.2f} | {t_s2:>8.2f} | {t_tot:>8.2f} | {t_dense_us / t_tot:>7.2f}x"
        )

    print("\nALL NANBEIGE4.3-3B WAVE 3 BITPLANE-SPLIT CASCADED Q4_1 MLP TESTS PASSED!")


if __name__ == "__main__":
    main()
