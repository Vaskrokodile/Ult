"""End-to-End GPU Parity & Speed Verification for `ult_kernels.dll` AOT Ops.

Compares production AOT C++20/CUDA kernels loaded through `python/ult` against
PyTorch BF16 cuBLAS baselines on exact LFM3-1.7B and Qwen4-35B-A3B layer shapes:
  1. LFM3-1.7B MLP block (H=2048 -> I=8192 -> H=2048):
     AOT Fused Marlin W4A16 LOP3 Gate+Up+SwiGLU + W4A16 Down vs PyTorch BF16 cuBLAS.
  2. Qwen4-35B-A3B W2_G128 Prefill projection (M=512, N=2048, K=2048 & M=256, N=4096, K=4096):
     AOT Direct-Quantized INT8 TC Prefill (0 BF16 weight HBM scratch) vs PyTorch BF16 cuBLAS.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from ult import (  # noqa: E402
    ult_device_info,
    ult_moe_prefill_tc_w2_g128,
    ult_moe_quantize_bf16_to_q8_1,
    ult_rmsnorm_bf16,
    ult_version,
    ult_w4a16_lop3_gate_up_swiglu_bf16,
    ult_w4a16_lop3_gemv_bf16,
)


def bench_graph_us(fn, warmup: int = 10, reps: int = 100) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()
    for _ in range(reps):
        g.replay()
    ev_e.record()
    ev_e.synchronize()
    return float(ev_s.elapsed_time(ev_e) * 1000.0 / reps)


def make_w4a16_group128(N: int, K: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n_g128 = K // 128
    q = torch.randint(0, 16, (N, K), generator=g, device="cuda", dtype=torch.int32)
    q_reshaped = q.view(N, K // 8, 8)
    shifts = torch.arange(8, device="cuda", dtype=torch.int32) * 4
    packed = (q_reshaped << shifts).sum(dim=-1).to(torch.int32).contiguous()
    sc = (torch.rand((N, n_g128), generator=g, device="cuda", dtype=torch.float32) * 0.04 + 0.005).to(torch.bfloat16)
    zr = (torch.rand((N, n_g128), generator=g, device="cuda", dtype=torch.float32) * 2.0 + 7.0).to(torch.bfloat16)
    w_bf16 = ((q.float().view(N, n_g128, 128) - zr.float().unsqueeze(-1)) * sc.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)
    return packed, sc.contiguous(), zr.contiguous(), w_bf16.contiguous()


def pack_w2_g128_from_levels(N: int, K: int, seed: int):
    """Build exact BlockW2_G128 wire bytes [N, K/128, 36] + exact dequantized BF16 reference."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    n_g128 = K // 128
    # BlockW2_G128: d_f16 (2B), m_f16 (2B), qs[32] (32B = 128 x 2-bit levels)
    d = (torch.rand((N, n_g128), generator=g, device="cuda", dtype=torch.float32) * 0.05 + 0.01).to(torch.float16)
    m = (torch.rand((N, n_g128), generator=g, device="cuda", dtype=torch.float32) * 0.04 - 0.02).to(torch.float16)
    qs = torch.randint(0, 256, (N, n_g128, 32), generator=g, device="cuda", dtype=torch.uint8)

    # Assemble 36-byte packed BlockW2_G128 buffer
    d_u8 = d.view(torch.uint8).reshape(N, n_g128, 2)
    m_u8 = m.view(torch.uint8).reshape(N, n_g128, 2)
    packed = torch.cat([d_u8, m_u8, qs], dim=-1).contiguous()

    # Exact dequantization matching moe_prefill_tc_w2_g128_kernel:
    #   qs[0..15]: sb0 (bits 0..1 -> K[0..15], bits 2..3 -> K[16..31]),
    #              sb1 (bits 4..5 -> K[32..47], bits 6..7 -> K[48..63])
    #   qs[16..31]: sb2 (bits 0..1 -> K[64..79], bits 2..3 -> K[80..95]),
    #               sb3 (bits 4..5 -> K[96..111], bits 6..7 -> K[112..127])
    q0 = qs[:, :, :16]
    q1 = qs[:, :, 16:]
    k_parts = [
        (q0 & 3), ((q0 >> 2) & 3), ((q0 >> 4) & 3), ((q0 >> 6) & 3),
        (q1 & 3), ((q1 >> 2) & 3), ((q1 >> 4) & 3), ((q1 >> 6) & 3),
    ]
    levels = torch.cat(k_parts, dim=-1).float()  # [N, n_g128, 128] in {0, 1, 2, 3}
    w_f32 = levels * d.float().unsqueeze(-1) + m.float().unsqueeze(-1)
    return packed.view(-1), w_f32.view(N, K).to(torch.bfloat16).contiguous()


def main() -> None:
    info = ult_device_info(0)
    print(f"ULT AOT E2E Verification (v{ult_version()}) on {info.name} ({info.compute_capability}, {info.multiprocessor_count} SMs)")
    results = {}

    # 1. LFM3-1.7B Complete RMSNorm + Fused SwiGLU MLP Block (H=2048 -> I=8192 -> H=2048, B=1)
    H, I = 2048, 8192
    torch.manual_seed(42)
    x = torch.randn((1, H), device="cuda", dtype=torch.bfloat16)
    rms_w = (torch.randn((H,), device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0).to(torch.bfloat16)
    wg_q4, wg_s, wg_z, wg_bf16 = make_w4a16_group128(I, H, 101)
    wu_q4, wu_s, wu_z, wu_bf16 = make_w4a16_group128(I, H, 102)
    wd_q4, wd_s, wd_z, wd_bf16 = make_w4a16_group128(H, I, 103)

    x_norm_buf = torch.empty_like(x)
    mlp_buf = torch.empty((I,), device="cuda", dtype=torch.bfloat16)
    out_buf = torch.empty((H,), device="cuda", dtype=torch.bfloat16)

    def run_aot_lfm3_mlp():
        ult_rmsnorm_bf16(x, rms_w, eps=1e-6, out=x_norm_buf)
        ult_w4a16_lop3_gate_up_swiglu_bf16(
            wg_q4, wg_s, wg_z, wu_q4, wu_s, wu_z, x_norm_buf.view(-1), I, H, out=mlp_buf
        )
        ult_w4a16_lop3_gemv_bf16(wd_q4, wd_s, wd_z, mlp_buf, H, I, apply_silu=False, out=out_buf)

    def run_pytorch_lfm3_mlp():
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * rms_w.float()).to(torch.bfloat16)
        h = F.silu(F.linear(xn, wg_bf16)) * F.linear(xn, wu_bf16)
        return F.linear(h, wd_bf16).view(-1)

    run_aot_lfm3_mlp()
    y_ref = run_pytorch_lfm3_mlp()
    torch.cuda.synchronize()
    cos_lfm3 = F.cosine_similarity(out_buf.float(), y_ref.float(), dim=0).item()
    assert cos_lfm3 >= 0.9999, f"LFM3 AOT MLP cosine parity failed: {cos_lfm3:.8f}"

    us_aot_lfm3 = bench_graph_us(run_aot_lfm3_mlp)
    us_pt_lfm3 = bench_graph_us(run_pytorch_lfm3_mlp)
    speedup_lfm3 = us_pt_lfm3 / us_aot_lfm3
    print(f"[PASS] LFM3-1.7B MLP CUDAGraph (2048->8192->2048): cos={cos_lfm3:.7f} | AOT={us_aot_lfm3:.2f} us vs PyTorch BF16={us_pt_lfm3:.2f} us ({speedup_lfm3:.2f}x)")
    results["lfm3_mlp_e2e_cudagraph"] = {
        "cos": cos_lfm3,
        "aot_us": us_aot_lfm3,
        "pytorch_bf16_us": us_pt_lfm3,
        "speedup": speedup_lfm3,
    }

    # 2. Qwen4-35B-A3B Direct-Quantized INT8 TC W2_G128 Prefill vs PyTorch BF16 cuBLAS
    for M, N, K in [(512, 2048, 2048), (256, 4096, 4096)]:
        x_p = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        w2_bytes, w2_bf16 = pack_w2_g128_from_levels(N, K, 200 + M)
        xq8_buf = torch.empty((M * (K // 32) * 36,), device="cuda", dtype=torch.uint8)
        out_p = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

        def run_aot_prefill():
            ult_moe_quantize_bf16_to_q8_1(x_p, out_q8_1=xq8_buf)
            ult_moe_prefill_tc_w2_g128(xq8_buf, w2_bytes, M, N, K, out=out_p)

        def run_pt_prefill():
            return F.linear(x_p, w2_bf16)

        run_aot_prefill()
        y_p_ref = run_pt_prefill()
        torch.cuda.synchronize()
        cos_p = F.cosine_similarity(out_p.float().reshape(-1), y_p_ref.float().reshape(-1), dim=0).item()
        assert cos_p >= 0.9995, f"Qwen4 W2 TC Prefill parity failed for {M}x{N}x{K}: {cos_p:.8f}"

        us_aot_p = bench_graph_us(run_aot_prefill, warmup=10, reps=80)
        us_pt_p = bench_graph_us(run_pt_prefill, warmup=10, reps=80)
        tflops_aot = (2.0 * M * N * K) / (us_aot_p * 1e-6) / 1e12
        tflops_pt = (2.0 * M * N * K) / (us_pt_p * 1e-6) / 1e12
        sp = us_pt_p / us_aot_p
        print(
            f"[PASS] Qwen4 W2_G128 TC Prefill CUDAGraph ({M}x{N}x{K}): cos={cos_p:.7f} | "
            f"AOT(incl.Q8_1)={us_aot_p:.2f} us ({tflops_aot:.2f} TFLOP/s) vs PyTorch BF16={us_pt_p:.2f} us ({tflops_pt:.2f} TFLOP/s) ({sp:.2f}x)"
        )
        results[f"qwen4_w2_prefill_cudagraph_{M}x{N}x{K}"] = {
            "cos": cos_p,
            "aot_us_incl_q8": us_aot_p,
            "aot_tflops_incl_q8": tflops_aot,
            "pytorch_bf16_us": us_pt_p,
            "pytorch_bf16_tflops": tflops_pt,
            "speedup": sp,
        }

    out_json = _REPO_ROOT / "experiments" / "e2e_aot_verification_2026_12_18.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved E2E AOT verification JSON to {out_json}")


if __name__ == "__main__":
    main()
