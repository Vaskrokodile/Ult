"""Track 4 (Nanbeige4.3-3B) Wave 1 CUDA Megakernels Verification & Benchmarks.

Verifies all 6 Nanbeige4.3-3B megakernel families against exact FP32 PyTorch references,
tests CUDAGraph capture & replay, and reports micro-benchmark latencies (us) and GB/s on RTX 3060.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Callable, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nanbeige_kernels import (
    GQA6Int4Scratch,
    Q8_1_BLOCK_BYTES,
    advance_d_pos,
    build_quest_pages_from_k_int4,
    dequantize_q4_1_gpu,
    embed_q4_1_lookup,
    gqa6_int4_sparse_attn_dpos,
    q4_1_dp4a_gemv,
    q4_1_fused_gate_up_swiglu_q8_1,
    q4_1_fused_qkv_gemv,
    q4_1_gemv_add_res,
    quantize_q4_1_gpu,
    quantize_x_q8_1,
    quest_page_select_dpos,
    rmsnorm_bf16,
    rmsnorm_q8_1,
    rope_kv_int4_write_quest_dpos,
)


def dequant_q8_1_evenodd(q8_bytes: torch.Tensor) -> torch.Tensor:
    """Dequantize even/odd-interleaved BlockQ8_1 back to FP32 for exact verification."""
    orig_prefix = q8_bytes.shape[:-1]
    n_blks = q8_bytes.shape[-1] // Q8_1_BLOCK_BYTES
    raw = q8_bytes.reshape(-1, n_blks, Q8_1_BLOCK_BYTES)
    d = raw[:, :, 0:2].contiguous().view(torch.float16).float()        # (R, n_blks, 1)
    qs = raw[:, :, 4:36].contiguous().view(torch.int8).float()         # (R, n_blks, 32)
    # qs is packed as 4 chunks of [even0,even1,even2,even3, odd0,odd1,odd2,odd3]
    qs_c = qs.view(-1, n_blks, 4, 2, 4).permute(0, 1, 2, 4, 3).reshape(-1, n_blks, 32)
    return (d * qs_c).reshape(*orig_prefix, n_blks * 32)


def dequant_kv_int4(kv_i4: torch.Tensor, kv_sc: torch.Tensor) -> torch.Tensor:
    """Dequantize [S, H, 64] uint8 + [S, H, 4] fp16 -> [S, H, 128] FP32."""
    S, H, _ = kv_i4.shape
    lo = (kv_i4 & 0x0F).to(torch.float32) - 8.0
    hi = ((kv_i4 >> 4) & 0x0F).to(torch.float32) - 8.0
    q = torch.stack([lo, hi], dim=-1).view(S, H, 4, 32)
    sc = kv_sc.view(torch.float16).float().unsqueeze(-1)
    return (q * sc).reshape(S, H, 128)


def check_cos(name: str, got: torch.Tensor, ref: torch.Tensor, min_cos: float) -> Tuple[float, float]:
    gf = got.detach().float().flatten()
    rf = ref.detach().float().flatten()
    max_abs = float((gf - rf).abs().max().item())
    cos = float(F.cosine_similarity(gf, rf, dim=0).item())
    assert cos >= min_cos, f"[FAIL] {name}: cos={cos:.7f} < {min_cos}, max_abs={max_abs:.6f}"
    return cos, max_abs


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
    torch.manual_seed(43)

    H = 3072
    I = 10752
    Q_DIM = 6144
    KV_DIM = 1024
    N_HQ = 48
    N_HKV = 8
    D_HEAD = 128

    # ========================================================================
    # 1. rmsnorm_q8_1 (T=1..4)
    # ========================================================================
    print("\n=== 1. rmsnorm_q8_1 (K=3072, T=1..4) ===")
    norm_w = (torch.randn((H,), device=dev, dtype=torch.float32) * 0.2 + 1.0).to(torch.bfloat16)
    for T in [1, 2, 3, 4]:
        x = torch.randn((H,) if T == 1 else (T, H), device=dev, dtype=torch.bfloat16)
        q8 = rmsnorm_q8_1(x, norm_w, eps=1e-5)
        xf = x.float()
        ref = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-5) * norm_w.float()
        cos, ma = check_cos(f"rmsnorm_q8_1 T={T}", dequant_q8_1_evenodd(q8), ref, min_cos=0.9995)
        if T == 1:
            t_us = bench_graph_us(lambda: rmsnorm_q8_1(x, norm_w, q8, eps=1e-5))
            bf_out = rmsnorm_bf16(x, norm_w, eps=1e-5)
            cos_bf, ma_bf = check_cos("rmsnorm_bf16 T=1", bf_out, ref, min_cos=0.99999)
            print(f"  [PASS] T=1 | q8 cos={cos:.6f} | bf16 cos={cos_bf:.7f} (max_abs={ma_bf:.4f}) | {t_us:.2f} us")
        else:
            print(f"  [PASS] T={T} | cos={cos:.6f} | max_abs={ma:.4f}")

    # ========================================================================
    # 2. Q4_1 __dp4a GEMV Family (T=1..4 + Fused QKV + Fused Gate+Up+SwiGLU+Q8_1 + AddRes)
    # ========================================================================
    print("\n=== 2. Asymmetric Group-32 Q4_1 __dp4a GEMV Megakernels (Nanbeige4.3-3B dims) ===")
    print(f"  {'Kernel':<34s} | {'T=1 cos':>9s} | {'T=4 cos':>9s} | {'T=1 us':>8s} | {'T=4 us':>8s} | {'T=1 GB/s':>9s}")
    print("  " + "-" * 92)

    x1 = torch.randn((H,), device=dev, dtype=torch.bfloat16)
    x4 = torch.randn((4, H), device=dev, dtype=torch.bfloat16)
    x1_q8 = rmsnorm_q8_1(x1, norm_w)
    x4_q8 = rmsnorm_q8_1(x4, norm_w)
    x1_ref = dequant_q8_1_evenodd(x1_q8)
    x4_ref = dequant_q8_1_evenodd(x4_q8)

    # 2A. Generic Q4_1 GEMV: o_proj [3072, 6144] -> test [3072, 3072] & down_proj [3072, 10752]
    w_o = torch.randn((H, Q_DIM), device=dev, dtype=torch.float32) * 0.03
    wo_q4, wo_sc, wo_mn = quantize_q4_1_gpu(w_o)
    wo_deq = dequantize_q4_1_gpu(wo_q4, wo_sc, wo_mn)

    xo1 = torch.randn((Q_DIM,), device=dev, dtype=torch.bfloat16)
    xo4 = torch.randn((4, Q_DIM), device=dev, dtype=torch.bfloat16)
    xo1_q8 = quantize_x_q8_1(xo1)
    xo4_q8 = quantize_x_q8_1(xo4)
    out1 = q4_1_dp4a_gemv(wo_q4, wo_sc, wo_mn, xo1_q8, None, H, Q_DIM)
    out4 = q4_1_dp4a_gemv(wo_q4, wo_sc, wo_mn, xo4_q8, None, H, Q_DIM)
    c1, _ = check_cos("o_proj T=1", out1, wo_deq @ xo1.float(), min_cos=0.999)
    c4, _ = check_cos("o_proj T=4", out4, xo4.float() @ wo_deq.t(), min_cos=0.999)
    t1 = bench_graph_us(lambda: q4_1_dp4a_gemv(wo_q4, wo_sc, wo_mn, xo1_q8, out1, H, Q_DIM))
    t4 = bench_graph_us(lambda: q4_1_dp4a_gemv(wo_q4, wo_sc, wo_mn, xo4_q8, out4, H, Q_DIM))
    nb_o = wo_q4.numel() + (wo_sc.numel() + wo_mn.numel()) * 2 + xo1_q8.numel() + out1.numel() * 2
    print(f"  {'q4_1_dp4a_gemv o_proj [3072,6144]':<34s} | {c1:>9.6f} | {c4:>9.6f} | {t1:>8.2f} | {t4:>8.2f} | {(nb_o/1e9)/(t1/1e6):>9.1f}")

    # 2B. Fused Q+K+V [6144+1024+1024, 3072]
    wq_q4, wq_sc, wq_mn = quantize_q4_1_gpu(torch.randn((Q_DIM, H), device=dev) * 0.03)
    wk_q4, wk_sc, wk_mn = quantize_q4_1_gpu(torch.randn((KV_DIM, H), device=dev) * 0.03)
    wv_q4, wv_sc, wv_mn = quantize_q4_1_gpu(torch.randn((KV_DIM, H), device=dev) * 0.03)
    wq_d, wk_d, wv_d = dequantize_q4_1_gpu(wq_q4, wq_sc, wq_mn), dequantize_q4_1_gpu(wk_q4, wk_sc, wk_mn), dequantize_q4_1_gpu(wv_q4, wv_sc, wv_mn)

    q1_o, k1_o, v1_o = torch.empty((N_HQ, D_HEAD), device=dev, dtype=torch.bfloat16), torch.empty((N_HKV, D_HEAD), device=dev, dtype=torch.bfloat16), torch.empty((N_HKV, D_HEAD), device=dev, dtype=torch.bfloat16)
    q4_o, k4_o, v4_o = torch.empty((4, N_HQ, D_HEAD), device=dev, dtype=torch.bfloat16), torch.empty((4, N_HKV, D_HEAD), device=dev, dtype=torch.bfloat16), torch.empty((4, N_HKV, D_HEAD), device=dev, dtype=torch.bfloat16)
    q4_1_fused_qkv_gemv(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, x1_q8, q1_o, k1_o, v1_o)
    q4_1_fused_qkv_gemv(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, x4_q8, q4_o, k4_o, v4_o)
    c1, _ = check_cos("fused_qkv T=1", torch.cat([q1_o.flatten(), k1_o.flatten(), v1_o.flatten()]), torch.cat([wq_d @ x1_ref, wk_d @ x1_ref, wv_d @ x1_ref]), min_cos=0.999)
    c4, _ = check_cos("fused_qkv T=4", torch.cat([q4_o.flatten(), k4_o.flatten(), v4_o.flatten()]), torch.cat([(x4_ref @ wq_d.t()).flatten(), (x4_ref @ wk_d.t()).flatten(), (x4_ref @ wv_d.t()).flatten()]), min_cos=0.999)
    t1 = bench_graph_us(lambda: q4_1_fused_qkv_gemv(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, x1_q8, q1_o, k1_o, v1_o))
    t4 = bench_graph_us(lambda: q4_1_fused_qkv_gemv(wq_q4, wq_sc, wq_mn, wk_q4, wk_sc, wk_mn, wv_q4, wv_sc, wv_mn, x4_q8, q4_o, k4_o, v4_o))
    nb_qkv = (Q_DIM + 2 * KV_DIM) * (H // 2 + (H // 32) * 4) + x1_q8.numel() + (Q_DIM + 2 * KV_DIM) * 2
    print(f"  {'q4_1_fused_qkv [8192,3072]':<34s} | {c1:>9.6f} | {c4:>9.6f} | {t1:>8.2f} | {t4:>8.2f} | {(nb_qkv/1e9)/(t1/1e6):>9.1f}")
    del wq_d, wk_d, wv_d, wo_deq

    # 2C. Fused Gate+Up+SwiGLU+Q8_1 [10752, 3072] x 2
    wg_q4, wg_sc, wg_mn = quantize_q4_1_gpu(torch.randn((I, H), device=dev) * 0.03)
    wu_q4, wu_sc, wu_mn = quantize_q4_1_gpu(torch.randn((I, H), device=dev) * 0.03)
    wg_d, wu_d = dequantize_q4_1_gpu(wg_q4, wg_sc, wg_mn), dequantize_q4_1_gpu(wu_q4, wu_sc, wu_mn)

    act1_q8 = q4_1_fused_gate_up_swiglu_q8_1(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x1_q8)
    act4_q8 = q4_1_fused_gate_up_swiglu_q8_1(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x4_q8)
    ref_act1 = F.silu(wg_d @ x1_ref) * (wu_d @ x1_ref)
    ref_act4 = F.silu(x4_ref @ wg_d.t()) * (x4_ref @ wu_d.t())
    c1, _ = check_cos("fused_gate_up T=1", dequant_q8_1_evenodd(act1_q8), ref_act1, min_cos=0.999)
    c4, _ = check_cos("fused_gate_up T=4", dequant_q8_1_evenodd(act4_q8), ref_act4, min_cos=0.999)
    t1 = bench_graph_us(lambda: q4_1_fused_gate_up_swiglu_q8_1(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x1_q8, act1_q8))
    t4 = bench_graph_us(lambda: q4_1_fused_gate_up_swiglu_q8_1(wg_q4, wg_sc, wg_mn, wu_q4, wu_sc, wu_mn, x4_q8, act4_q8))
    nb_gu = 2 * I * (H // 2 + (H // 32) * 4) + x1_q8.numel() + act1_q8.numel()
    print(f"  {'q4_1_fused_gate_up [2x10752,3072]':<34s} | {c1:>9.6f} | {c4:>9.6f} | {t1:>8.2f} | {t4:>8.2f} | {(nb_gu/1e9)/(t1/1e6):>9.1f}")
    del wg_d, wu_d

    # 2D. down_proj + residual add [3072, 10752]
    wd_q4, wd_sc, wd_mn = quantize_q4_1_gpu(torch.randn((H, I), device=dev) * 0.02)
    wd_d = dequantize_q4_1_gpu(wd_q4, wd_sc, wd_mn)
    res1 = torch.randn((H,), device=dev, dtype=torch.bfloat16)
    res4 = torch.randn((4, H), device=dev, dtype=torch.bfloat16)
    ref_r1 = res1.float() + wd_d @ dequant_q8_1_evenodd(act1_q8)
    ref_r4 = res4.float() + dequant_q8_1_evenodd(act4_q8) @ wd_d.t()
    r1_out = res1.clone()
    r4_out = res4.clone()
    q4_1_gemv_add_res(wd_q4, wd_sc, wd_mn, act1_q8, r1_out, H, I)
    q4_1_gemv_add_res(wd_q4, wd_sc, wd_mn, act4_q8, r4_out, H, I)
    c1, _ = check_cos("down_proj+res T=1", r1_out, ref_r1, min_cos=0.999)
    c4, _ = check_cos("down_proj+res T=4", r4_out, ref_r4, min_cos=0.999)
    t1 = bench_graph_us(lambda: q4_1_gemv_add_res(wd_q4, wd_sc, wd_mn, act1_q8, r1_out, H, I))
    t4 = bench_graph_us(lambda: q4_1_gemv_add_res(wd_q4, wd_sc, wd_mn, act4_q8, r4_out, H, I))
    nb_dn = H * (I // 2 + (I // 32) * 4) + act1_q8.numel() + H * 4
    print(f"  {'q4_1_gemv_add_res [3072,10752]':<34s} | {c1:>9.6f} | {c4:>9.6f} | {t1:>8.2f} | {t4:>8.2f} | {(nb_dn/1e9)/(t1/1e6):>9.1f}")
    del wd_d

    # ========================================================================
    # 3. 128K Group-32 INT4 Paged KV + Block-32 Quest INT8 + GQA 6:1 Sparse Attn
    # ========================================================================
    print("\n=== 3. 128K Group-32 INT4 KV + Block-32 Quest INT8 + GQA 6:1 Shared-KV dp4a Attn ===")
    max_ctx = 131072
    max_pages = max_ctx // 32  # 4096
    top_p, sink_p, local_p = 64, 2, 8
    max_sel = top_p + sink_p + local_p  # 74 pages = 2368 tokens

    k_int4 = (torch.randint(1, 16, (max_ctx, N_HKV, 64), device=dev, dtype=torch.uint8)
              | (torch.randint(1, 16, (max_ctx, N_HKV, 64), device=dev, dtype=torch.uint8) << 4))
    v_int4 = (torch.randint(1, 16, (max_ctx, N_HKV, 64), device=dev, dtype=torch.uint8)
              | (torch.randint(1, 16, (max_ctx, N_HKV, 64), device=dev, dtype=torch.uint8) << 4))
    k_sc = (torch.rand((max_ctx, N_HKV, 4), device=dev, dtype=torch.float16) * 0.04 + 0.01).view(torch.uint16)
    v_sc = (torch.rand((max_ctx, N_HKV, 4), device=dev, dtype=torch.float16) * 0.04 + 0.01).view(torch.uint16)
    k_pmin = torch.zeros((max_pages, N_HKV, 128), device=dev, dtype=torch.int8)
    k_pmax = torch.zeros((max_pages, N_HKV, 128), device=dev, dtype=torch.int8)
    k_psc = torch.ones((max_pages, N_HKV), device=dev, dtype=torch.float16).view(torch.uint16)

    # Precompute RoPE cos/sin [max_ctx, 64]
    inv_freq = 1.0 / (120000000.0 ** (torch.arange(0, D_HEAD, 2, device=dev, dtype=torch.float32) / D_HEAD))
    pos_arange = torch.arange(max_ctx, device=dev, dtype=torch.float32)
    freqs = torch.outer(pos_arange, inv_freq)
    rope_cos = torch.cos(freqs).contiguous()
    rope_sin = torch.sin(freqs).contiguous()

    q_bf = torch.randn((N_HQ, D_HEAD), device=dev, dtype=torch.bfloat16)
    k_bf = torch.randn((N_HKV, D_HEAD), device=dev, dtype=torch.bfloat16)
    v_bf = torch.randn((N_HKV, D_HEAD), device=dev, dtype=torch.bfloat16)
    q_rot = torch.empty((N_HQ, D_HEAD), device=dev, dtype=torch.float32)
    sel_pages = torch.empty((N_HKV, max_sel), device=dev, dtype=torch.int32)
    d_n_pages = torch.empty((1,), device=dev, dtype=torch.int32)
    attn_out = torch.empty((N_HQ, D_HEAD), device=dev, dtype=torch.bfloat16)
    scratch = GQA6Int4Scratch(dev, n_head_q=N_HQ, head_dim=D_HEAD, n_splits=16)

    # 3A. Exact full attention test at pos = 128 (5 pages <= 74 -> all tokens 0..128!)
    d_pos_128 = torch.tensor([128], device=dev, dtype=torch.int32)
    build_quest_pages_from_k_int4(k_int4, k_sc, k_pmin, k_pmax, k_psc, n_tokens=128)
    rope_kv_int4_write_quest_dpos(q_bf, k_bf, v_bf, rope_cos, rope_sin, k_int4, v_int4, k_sc, v_sc, k_pmin, k_pmax, k_psc, d_pos_128, q_rot)
    quest_page_select_dpos(q_rot, k_pmin, k_pmax, k_psc, d_pos_128, sel_pages, d_n_pages, top_p=top_p, sink_pages=sink_p, local_pages=local_p)
    gqa6_int4_sparse_attn_dpos(q_rot, k_int4, v_int4, k_sc, v_sc, sel_pages, d_n_pages, d_pos_128, attn_out, scratch)
    torch.cuda.synchronize()
    assert int(d_n_pages.item()) == 5, f"Expected 5 pages at pos=128, got {d_n_pages.item()}"

    # Exact FP32 reference over tokens 0..128
    k_ref_129 = dequant_kv_int4(k_int4[:129], k_sc[:129])  # [129, 8, 128]
    v_ref_129 = dequant_kv_int4(v_int4[:129], v_sc[:129])
    # Verify RoPE on q_rot too!
    qf = q_bf.float()
    q_rot_ref = torch.cat([
        qf[:, :64] * rope_cos[128] - qf[:, 64:] * rope_sin[128],
        qf[:, :64] * rope_sin[128] + qf[:, 64:] * rope_cos[128],
    ], dim=-1)
    check_cos("RoPE q_rot", q_rot, q_rot_ref, min_cos=0.999999)

    k_rep = k_ref_129.repeat_interleave(6, dim=1)  # [129, 48, 128]
    v_rep = v_ref_129.repeat_interleave(6, dim=1)
    scores = torch.einsum("hd,shd->hs", q_rot_ref, k_rep) / math.sqrt(D_HEAD)
    probs = F.softmax(scores, dim=-1)
    ref_out_128 = torch.einsum("hs,shd->hd", probs, v_rep)
    cos_128, ma_128 = check_cos("GQA6 INT4 Attn pos=128 (exact)", attn_out, ref_out_128, min_cos=0.998)
    print(f"  [PASS] pos=128 (exact 5 pages)   | cos={cos_128:.6f} | max_abs={ma_128:.5f}")

    # 3B. 128K Sparse Attention test at pos = 131000 (4094 pages -> Quest selects 74 pages!)
    d_pos_128k = torch.tensor([131000], device=dev, dtype=torch.int32)
    build_quest_pages_from_k_int4(k_int4, k_sc, k_pmin, k_pmax, k_psc, n_tokens=131000)
    rope_kv_int4_write_quest_dpos(q_bf, k_bf, v_bf, rope_cos, rope_sin, k_int4, v_int4, k_sc, v_sc, k_pmin, k_pmax, k_psc, d_pos_128k, q_rot)
    quest_page_select_dpos(q_rot, k_pmin, k_pmax, k_psc, d_pos_128k, sel_pages, d_n_pages, top_p=top_p, sink_pages=sink_p, local_pages=local_p)
    gqa6_int4_sparse_attn_dpos(q_rot, k_int4, v_int4, k_sc, v_sc, sel_pages, d_n_pages, d_pos_128k, attn_out, scratch)
    torch.cuda.synchronize()
    assert int(d_n_pages.item()) == max_sel, f"Expected {max_sel} pages at 128K, got {d_n_pages.item()}"

    # Exact FP32 reference over the selected pages per KV head
    ref_out_128k = torch.empty((N_HQ, D_HEAD), device=dev, dtype=torch.float32)
    sel_cpu = sel_pages.cpu().tolist()
    for kh in range(N_HKV):
        toks = []
        for p in sel_cpu[kh]:
            t0 = p * 32
            t1 = min(131001, t0 + 32)
            toks.extend(range(t0, t1))
        idx_t = torch.tensor(toks, device=dev, dtype=torch.long)
        ks = dequant_kv_int4(k_int4[idx_t, kh : kh + 1], k_sc.view(torch.float16)[idx_t, kh : kh + 1]).squeeze(1)
        vs = dequant_kv_int4(v_int4[idx_t, kh : kh + 1], v_sc.view(torch.float16)[idx_t, kh : kh + 1]).squeeze(1)
        qh = q_rot[kh * 6 : (kh + 1) * 6]  # [6, 128]
        sc = (qh @ ks.t()) / math.sqrt(D_HEAD)
        pr = F.softmax(sc, dim=-1)
        ref_out_128k[kh * 6 : (kh + 1) * 6] = pr @ vs

    cos_128k, ma_128k = check_cos("GQA6 INT4 Attn pos=131000 (128K sparse)", attn_out, ref_out_128k, min_cos=0.998)

    t_rope_us = bench_graph_us(lambda: rope_kv_int4_write_quest_dpos(q_bf, k_bf, v_bf, rope_cos, rope_sin, k_int4, v_int4, k_sc, v_sc, k_pmin, k_pmax, k_psc, d_pos_128k, q_rot))
    t_quest_us = bench_graph_us(lambda: quest_page_select_dpos(q_rot, k_pmin, k_pmax, k_psc, d_pos_128k, sel_pages, d_n_pages, top_p=top_p, sink_pages=sink_p, local_pages=local_p))
    t_attn_us = bench_graph_us(lambda: gqa6_int4_sparse_attn_dpos(q_rot, k_int4, v_int4, k_sc, v_sc, sel_pages, d_n_pages, d_pos_128k, attn_out, scratch))
    print(f"  [PASS] pos=131000 (128K, 74 pgs) | cos={cos_128k:.6f} | max_abs={ma_128k:.5f}")
    print(f"  [BENCH 128K] RoPE+KV={t_rope_us:.2f} us | QuestSelect={t_quest_us:.2f} us | GQA6-Attn={t_attn_us:.2f} us (44L Attn={t_attn_us*44/1000:.2f} ms)")

    # ========================================================================
    # 4. advance_d_pos + embed_q4_1_lookup inside CUDAGraph
    # ========================================================================
    print("\n=== 4. advance_d_pos + embed_q4_1_lookup (CUDAGraph Autonomous Decode Helpers) ===")
    vocab_sub = 256
    w_emb_f32 = torch.randn((vocab_sub, H), device=dev) * 0.05
    we_q4, we_sc, we_mn = quantize_q4_1_gpu(w_emb_f32)
    we_deq = dequantize_q4_1_gpu(we_q4, we_sc, we_mn)

    d_pos_g = torch.tensor([100], device=dev, dtype=torch.int32)
    d_tok_g = torch.tensor([73], device=dev, dtype=torch.int32)
    emb_out = torch.empty((H,), device=dev, dtype=torch.bfloat16)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        embed_q4_1_lookup(we_q4, we_sc, we_mn, d_tok_g, emb_out, K=H)
        advance_d_pos(d_pos_g)
    torch.cuda.current_stream().wait_stream(s)
    d_pos_g.fill_(100)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        embed_q4_1_lookup(we_q4, we_sc, we_mn, d_tok_g, emb_out, K=H)
        advance_d_pos(d_pos_g)
    for _ in range(16):
        cg.replay()
    torch.cuda.synchronize()
    assert int(d_pos_g.item()) == 116, f"Expected d_pos=116 after 16 replays, got {d_pos_g.item()}"
    c_emb, _ = check_cos("embed_q4_1_lookup", emb_out, we_deq[73], min_cos=0.9999)
    print(f"  [PASS] embed_q4_1_lookup cos={c_emb:.6f} | advance_d_pos 16x CUDAGraph: 100 -> {int(d_pos_g.item())}")

    print("\nALL NANBEIGE4.3-3B WAVE 1 CUDA MEGAKERNEL + 128K QUEST + CUDAGRAPH TESTS PASSED!")


if __name__ == "__main__":
    main()
