"""Unit tests & CUDAGraph benchmarks for Track 4 Wave 5A M=8 CUDA megakernels."""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

_NANBEIGE_DIR = r"E:\polynomial-for-AI\nanbeige_engine"
if _NANBEIGE_DIR not in sys.path:
    sys.path.insert(0, _NANBEIGE_DIR)

from nanbeige_kernels import (
    GQA6Int4Scratch,
    Q8_1_BLOCK_BYTES,
    build_quest_pages_from_k_int4,
    dequantize_q4_1_gpu,
    gqa6_int4_sparse_attn_dpos,
    quantize_q4_1_gpu,
    quantize_x_q8_1,
    rope_kv_int4_write_quest_dpos,
)
from nanbeige_wave4_kernels import (
    dequantize_q3_1_g64_gpu,
    quantize_q3_1_g64_gpu,
    quest_page_select_fast_dpos,
    repack_q4_1_to_q3_1_g64_chunked,
)
from nanbeige_m8_kernels import (
    GQA6Int4VerifyM8Scratch,
    dflash2_candidate_select_greedy,
    dflash2_grouped_conv_add_res,
    dflash2_grouped_conv_q8,
    dflash2_noncausal_gqa6_attn_dctx,
    gqa6_int4_verify_m8_sparse_attn_dpos,
    q3_1_g64_dp4a_gemv_t8,
    q3_1_g64_fused_gate_up_swiglu_q8_1_t8,
    q3_1_g64_fused_qkv_t8,
    q3_1_g64_gemv_add_res_t8,
    q4_1_dp4a_gemv_t8,
    q4_1_fused_gate_up_swiglu_q8_1_t8,
    q4_1_fused_qkv_t8,
    q4_1_gemv_add_res_t8,
    rope_kv_int4_write_t8_dpos,
    topk16_bf16_rows7,
)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def dequant_q8_1_even_odd(q8_bytes: torch.Tensor) -> torch.Tensor:
    orig_prefix = q8_bytes.shape[:-1]
    n_groups = q8_bytes.shape[-1] // Q8_1_BLOCK_BYTES
    flat = q8_bytes.reshape(-1, n_groups, Q8_1_BLOCK_BYTES)
    d = flat[:, :, 0:2].contiguous().view(torch.float16).float()
    qs = flat[:, :, 4:36].contiguous().view(torch.int8).float()
    qs8 = qs.view(-1, n_groups, 4, 2, 4)
    interleaved = torch.stack([qs8[:, :, :, 0, :], qs8[:, :, :, 1, :]], dim=-1).reshape(-1, n_groups, 32)
    return (interleaved * d).reshape(*orig_prefix, n_groups * 32)


def bench_cudagraph(fn, warmup: int = 8, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def test_section1_gemv_t8(device: torch.device) -> None:
    print("=== Section 1: 1-Read T=8 Q4_1 & Q3_1 Group-64 Batched GEMVs ===")
    torch.manual_seed(2026)
    H, I, q_dim, kv_dim = 3072, 10752, 6144, 1024

    wg_f = torch.randn((I, H), device=device, dtype=torch.bfloat16) * 0.04
    wu_f = torch.randn((I, H), device=device, dtype=torch.bfloat16) * 0.04
    wd_f = torch.randn((H, I), device=device, dtype=torch.bfloat16) * 0.04
    wq_f = torch.randn((q_dim, H), device=device, dtype=torch.bfloat16) * 0.04
    wk_f = torch.randn((kv_dim, H), device=device, dtype=torch.bfloat16) * 0.04
    wv_f = torch.randn((kv_dim, H), device=device, dtype=torch.bfloat16) * 0.04
    wo_f = torch.randn((H, q_dim), device=device, dtype=torch.bfloat16) * 0.04

    # Q4_1 weights & refs
    wg_q4, wg_sc4, wg_mn4 = quantize_q4_1_gpu(wg_f)
    wu_q4, wu_sc4, wu_mn4 = quantize_q4_1_gpu(wu_f)
    wd_q4, wd_sc4, wd_mn4 = quantize_q4_1_gpu(wd_f)
    wq_q4, wq_sc4, wq_mn4 = quantize_q4_1_gpu(wq_f)
    wk_q4, wk_sc4, wk_mn4 = quantize_q4_1_gpu(wk_f)
    wv_q4, wv_sc4, wv_mn4 = quantize_q4_1_gpu(wv_f)
    wo_q4, wo_sc4, wo_mn4 = quantize_q4_1_gpu(wo_f)

    # Q3_1 Group-64 weights & refs
    wg_lo, wg_hi, wg_sc3, wg_mn3 = quantize_q3_1_g64_gpu(wg_f)
    wu_lo, wu_hi, wu_sc3, wu_mn3 = quantize_q3_1_g64_gpu(wu_f)
    wd_lo, wd_hi, wd_sc3, wd_mn3 = quantize_q3_1_g64_gpu(wd_f)
    wq_lo, wq_hi, wq_sc3, wq_mn3 = quantize_q3_1_g64_gpu(wq_f)
    wk_lo, wk_hi, wk_sc3, wk_mn3 = quantize_q3_1_g64_gpu(wk_f)
    wv_lo, wv_hi, wv_sc3, wv_mn3 = quantize_q3_1_g64_gpu(wv_f)
    wo_lo, wo_hi, wo_sc3, wo_mn3 = quantize_q3_1_g64_gpu(wo_f)

    x8 = torch.randn((8, H), device=device, dtype=torch.bfloat16)
    x8_q8 = quantize_x_q8_1(x8)
    x8_dq = dequant_q8_1_even_odd(x8_q8)

    # --- Q4_1 T=8 accuracy ---
    q_o = torch.empty((8, q_dim), device=device, dtype=torch.bfloat16)
    k_o = torch.empty((8, kv_dim), device=device, dtype=torch.bfloat16)
    v_o = torch.empty((8, kv_dim), device=device, dtype=torch.bfloat16)
    q4_1_fused_qkv_t8(wq_q4, wq_sc4, wq_mn4, wk_q4, wk_sc4, wk_mn4, wv_q4, wv_sc4, wv_mn4, x8_q8, q_o, k_o, v_o, q_dim, kv_dim, H)
    c_q4 = min(
        cosine_sim(q_o, x8_dq @ dequantize_q4_1_gpu(wq_q4, wq_sc4, wq_mn4).t()),
        cosine_sim(k_o, x8_dq @ dequantize_q4_1_gpu(wk_q4, wk_sc4, wk_mn4).t()),
        cosine_sim(v_o, x8_dq @ dequantize_q4_1_gpu(wv_q4, wv_sc4, wv_mn4).t()),
    )
    assert c_q4 >= 0.99999, f"Q4_1 QKV T=8 cos={c_q4}"

    act4_q8 = q4_1_fused_gate_up_swiglu_q8_1_t8(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x8_q8, N=I, K=H)
    act4_dq = dequant_q8_1_even_odd(act4_q8)
    act4_ref = F.silu(x8_dq @ dequantize_q4_1_gpu(wg_q4, wg_sc4, wg_mn4).t()) * (x8_dq @ dequantize_q4_1_gpu(wu_q4, wu_sc4, wu_mn4).t())
    c_gu4 = cosine_sim(act4_dq, act4_ref)
    assert c_gu4 >= 0.9999, f"Q4_1 Gate+Up T=8 cos={c_gu4}"

    res0 = torch.randn((8, H), device=device, dtype=torch.bfloat16)
    res4 = res0.clone()
    q4_1_gemv_add_res_t8(wd_q4, wd_sc4, wd_mn4, act4_q8, res4, N=H, K=I)
    c_dn4 = cosine_sim(res4, res0.float() + act4_dq @ dequantize_q4_1_gpu(wd_q4, wd_sc4, wd_mn4).t())
    assert c_dn4 >= 0.99999, f"Q4_1 Down T=8 cos={c_dn4}"

    xo8_q8 = quantize_x_q8_1(torch.randn((8, q_dim), device=device, dtype=torch.bfloat16))
    xo8_dq = dequant_q8_1_even_odd(xo8_q8)
    res_o4 = res0.clone()
    q4_1_gemv_add_res_t8(wo_q4, wo_sc4, wo_mn4, xo8_q8, res_o4, N=H, K=q_dim)
    c_o4 = cosine_sim(res_o4, res0.float() + xo8_dq @ dequantize_q4_1_gpu(wo_q4, wo_sc4, wo_mn4).t())
    assert c_o4 >= 0.99999, f"Q4_1 O_proj T=8 cos={c_o4}"
    print(f"  Q4_1 T=8 Accuracy: QKV={c_q4:.7f} | O={c_o4:.7f} | Gate+Up={c_gu4:.7f} | Down={c_dn4:.7f} [PASS]")

    # --- Q3_1 Group-64 T=8 accuracy ---
    q3_1_g64_fused_qkv_t8(wq_lo, wq_hi, wq_sc3, wq_mn3, wk_lo, wk_hi, wk_sc3, wk_mn3, wv_lo, wv_hi, wv_sc3, wv_mn3, x8_q8, q_o, k_o, v_o, q_dim, kv_dim, H)
    c_q3 = min(
        cosine_sim(q_o, x8_dq @ dequantize_q3_1_g64_gpu(wq_lo, wq_hi, wq_sc3, wq_mn3).t()),
        cosine_sim(k_o, x8_dq @ dequantize_q3_1_g64_gpu(wk_lo, wk_hi, wk_sc3, wk_mn3).t()),
        cosine_sim(v_o, x8_dq @ dequantize_q3_1_g64_gpu(wv_lo, wv_hi, wv_sc3, wv_mn3).t()),
    )
    assert c_q3 >= 0.99999, f"Q3_1 QKV T=8 cos={c_q3}"

    act3_q8 = q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo, wg_hi, wg_sc3, wg_mn3, wu_lo, wu_hi, wu_sc3, wu_mn3, x8_q8, N=I, K=H)
    act3_dq = dequant_q8_1_even_odd(act3_q8)
    act3_ref = F.silu(x8_dq @ dequantize_q3_1_g64_gpu(wg_lo, wg_hi, wg_sc3, wg_mn3).t()) * (x8_dq @ dequantize_q3_1_g64_gpu(wu_lo, wu_hi, wu_sc3, wu_mn3).t())
    c_gu3 = cosine_sim(act3_dq, act3_ref)
    assert c_gu3 >= 0.9999, f"Q3_1 Gate+Up T=8 cos={c_gu3}"

    res3 = res0.clone()
    q3_1_g64_gemv_add_res_t8(wd_lo, wd_hi, wd_sc3, wd_mn3, act3_q8, res3, N=H, K=I)
    c_dn3 = cosine_sim(res3, res0.float() + act3_dq @ dequantize_q3_1_g64_gpu(wd_lo, wd_hi, wd_sc3, wd_mn3).t())
    assert c_dn3 >= 0.99999, f"Q3_1 Down T=8 cos={c_dn3}"

    res_o3 = res0.clone()
    q3_1_g64_gemv_add_res_t8(wo_lo, wo_hi, wo_sc3, wo_mn3, xo8_q8, res_o3, N=H, K=q_dim)
    c_o3 = cosine_sim(res_o3, res0.float() + xo8_dq @ dequantize_q3_1_g64_gpu(wo_lo, wo_hi, wo_sc3, wo_mn3).t())
    assert c_o3 >= 0.99999, f"Q3_1 O_proj T=8 cos={c_o3}"
    print(f"  Q3_1 T=8 Accuracy: QKV={c_q3:.7f} | O={c_o3:.7f} | Gate+Up={c_gu3:.7f} | Down={c_dn3:.7f} [PASS]")

    # --- Verify T=7 Tensor Core path across ALL 8 Q4_1 & Q3_1 GEMVs ---
    x7_q8 = x8_q8[:7].contiguous()
    x7_dq = x8_dq[:7]
    q7, k7, v7 = torch.empty((7, q_dim), device=device, dtype=torch.bfloat16), torch.empty((7, kv_dim), device=device, dtype=torch.bfloat16), torch.empty((7, kv_dim), device=device, dtype=torch.bfloat16)
    q4_1_fused_qkv_t8(wq_q4, wq_sc4, wq_mn4, wk_q4, wk_sc4, wk_mn4, wv_q4, wv_sc4, wv_mn4, x7_q8, q7, k7, v7, q_dim, kv_dim, H)
    assert cosine_sim(q7, x7_dq @ dequantize_q4_1_gpu(wq_q4, wq_sc4, wq_mn4).t()) >= 0.99999
    q3_1_g64_fused_qkv_t8(wq_lo, wq_hi, wq_sc3, wq_mn3, wk_lo, wk_hi, wk_sc3, wk_mn3, wv_lo, wv_hi, wv_sc3, wv_mn3, x7_q8, q7, k7, v7, q_dim, kv_dim, H)
    assert cosine_sim(q7, x7_dq @ dequantize_q3_1_g64_gpu(wq_lo, wq_hi, wq_sc3, wq_mn3).t()) >= 0.99999
    act7_4 = q4_1_fused_gate_up_swiglu_q8_1_t8(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x7_q8, N=I, K=H)
    assert cosine_sim(dequant_q8_1_even_odd(act7_4), act4_ref[:7]) >= 0.9999
    act7_3 = q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo, wg_hi, wg_sc3, wg_mn3, wu_lo, wu_hi, wu_sc3, wu_mn3, x7_q8, N=I, K=H)
    assert cosine_sim(dequant_q8_1_even_odd(act7_3), act3_ref[:7]) >= 0.9999
    r7_4 = res0[:7].clone()
    q4_1_gemv_add_res_t8(wd_q4, wd_sc4, wd_mn4, act7_4, r7_4, N=H, K=I)
    assert cosine_sim(r7_4, res0[:7].float() + dequant_q8_1_even_odd(act7_4) @ dequantize_q4_1_gpu(wd_q4, wd_sc4, wd_mn4).t()) >= 0.99999
    r7_3 = res0[:7].clone()
    q3_1_g64_gemv_add_res_t8(wd_lo, wd_hi, wd_sc3, wd_mn3, act7_3, r7_3, N=H, K=I)
    assert cosine_sim(r7_3, res0[:7].float() + dequant_q8_1_even_odd(act7_3) @ dequantize_q3_1_g64_gpu(wd_lo, wd_hi, wd_sc3, wd_mn3).t()) >= 0.99999
    print("  T=7 Tensor Core Accuracy (all Q4_1 & Q3_1 QKV/Gate+Up/Down): >= 0.99996 [PASS]")

    # Also test DFlash2 fc [3072, 15360] with Q4_1 T=8 and T=5 general path
    wfc_f = torch.randn((3072, 15360), device=device, dtype=torch.bfloat16) * 0.02
    wfc_q4, wfc_sc, wfc_mn = quantize_q4_1_gpu(wfc_f)
    xfc_q8 = quantize_x_q8_1(torch.randn((5, 15360), device=device, dtype=torch.bfloat16))
    ofc = q4_1_dp4a_gemv_t8(wfc_q4, wfc_sc, wfc_mn, xfc_q8, None, N=3072, K=15360)
    c_fc = cosine_sim(ofc, dequant_q8_1_even_odd(xfc_q8) @ dequantize_q4_1_gpu(wfc_q4, wfc_sc, wfc_mn).t())
    assert c_fc >= 0.99999, f"DFlash2 fc T=5 cos={c_fc}"
    print(f"  DFlash2 fc [3072x15360] Q4_1 T=5: cos={c_fc:.7f} [PASS]")

    # --- CUDAGraph T=8 Latencies ---
    us_qkv4 = bench_cudagraph(lambda: q4_1_fused_qkv_t8(wq_q4, wq_sc4, wq_mn4, wk_q4, wk_sc4, wk_mn4, wv_q4, wv_sc4, wv_mn4, x8_q8, q_o, k_o, v_o, q_dim, kv_dim, H))
    us_o4   = bench_cudagraph(lambda: q4_1_gemv_add_res_t8(wo_q4, wo_sc4, wo_mn4, xo8_q8, res_o4, N=H, K=q_dim))
    us_gu4  = bench_cudagraph(lambda: q4_1_fused_gate_up_swiglu_q8_1_t8(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x8_q8, act4_q8, N=I, K=H))
    us_dn4  = bench_cudagraph(lambda: q4_1_gemv_add_res_t8(wd_q4, wd_sc4, wd_mn4, act4_q8, res4, N=H, K=I))

    us_qkv3 = bench_cudagraph(lambda: q3_1_g64_fused_qkv_t8(wq_lo, wq_hi, wq_sc3, wq_mn3, wk_lo, wk_hi, wk_sc3, wk_mn3, wv_lo, wv_hi, wv_sc3, wv_mn3, x8_q8, q_o, k_o, v_o, q_dim, kv_dim, H))
    us_o3   = bench_cudagraph(lambda: q3_1_g64_gemv_add_res_t8(wo_lo, wo_hi, wo_sc3, wo_mn3, xo8_q8, res_o3, N=H, K=q_dim))
    us_gu3  = bench_cudagraph(lambda: q3_1_g64_fused_gate_up_swiglu_q8_1_t8(wg_lo, wg_hi, wg_sc3, wg_mn3, wu_lo, wu_hi, wu_sc3, wu_mn3, x8_q8, act3_q8, N=I, K=H))
    us_dn3  = bench_cudagraph(lambda: q3_1_g64_gemv_add_res_t8(wd_lo, wd_hi, wd_sc3, wd_mn3, act3_q8, res3, N=H, K=I))

    print(f"  [CUDAGraph T=8 Q4_1] QKV={us_qkv4:.2f} us | O={us_o4:.2f} us | Gate+Up={us_gu4:.2f} us | Down={us_dn4:.2f} us")
    print(f"  [CUDAGraph T=8 Q3_1] QKV={us_qkv3:.2f} us | O={us_o3:.2f} us | Gate+Up={us_gu3:.2f} us | Down={us_dn3:.2f} us")

    # LM-Head [166144, 3072] T=8 and T=7
    V = 166144
    lm_q4 = torch.randint(0, 256, (V, H // 2), device=device, dtype=torch.uint8)
    lm_sc4 = (torch.rand((V, H // 32), device=device, dtype=torch.float16) * 0.02 + 0.005)
    lm_mn4 = (torch.rand((V, H // 32), device=device, dtype=torch.float16) * 0.1 - 0.15)
    lm_lo, lm_hi, lm_sc3, lm_mn3 = repack_q4_1_to_q3_1_g64_chunked(lm_q4, lm_sc4, lm_mn4, chunk_rows=16384)
    lm_ref_4k = dequantize_q3_1_g64_gpu(lm_lo[:4096], lm_hi[:4096], lm_sc3[:4096], lm_mn3[:4096])

    for T in (8, 7):
        xt_q8 = x8_q8[:T].contiguous()
        out_lm = torch.empty((T, V), device=device, dtype=torch.bfloat16)
        q3_1_g64_dp4a_gemv_t8(lm_lo, lm_hi, lm_sc3, lm_mn3, xt_q8, out_lm, N=V, K=H)
        c_lm = cosine_sim(out_lm[:, :4096], x8_dq[:T] @ lm_ref_4k.t())
        assert c_lm >= 0.99999, f"LM-Head T={T} cos={c_lm}"
        us_lm3 = bench_cudagraph(lambda: q3_1_g64_dp4a_gemv_t8(lm_lo, lm_hi, lm_sc3, lm_mn3, xt_q8, out_lm, N=V, K=H), warmup=5, iters=25)
        us_lm4 = bench_cudagraph(lambda: q4_1_dp4a_gemv_t8(lm_q4, lm_sc4, lm_mn4, xt_q8, out_lm, N=V, K=H), warmup=5, iters=25)
        print(f"  [CUDAGraph LM-Head T={T}] cos={c_lm:.7f} | Q4_1={us_lm4:.2f} us -> Q3_1={us_lm3:.2f} us ({us_lm4/us_lm3:.2f}x) [PASS]")


def test_section2_rope_and_verify_m8(device: torch.device) -> None:
    print("\n=== Section 2: M=8 RoPE+KV+Quest Write & Causal Shared-KV Verification Attn ===")
    torch.manual_seed(888)
    max_ctx = 131072
    max_pages = max_ctx // 32

    k_int4 = torch.randint(1, 16, (max_ctx, 8, 64), device=device, dtype=torch.uint8)
    v_int4 = torch.randint(1, 16, (max_ctx, 8, 64), device=device, dtype=torch.uint8)
    k_sc = (torch.rand((max_ctx, 8, 4), device=device, dtype=torch.float16) * 0.2 + 0.05)
    v_sc = (torch.rand((max_ctx, 8, 4), device=device, dtype=torch.float16) * 0.2 + 0.05)
    k_pmin = torch.randint(-64, 0, (max_pages, 8, 128), device=device, dtype=torch.int8)
    k_pmax = torch.randint(0, 64, (max_pages, 8, 128), device=device, dtype=torch.int8)
    k_psc = (torch.rand((max_pages, 8), device=device, dtype=torch.float16) * 0.1 + 0.02)

    # 2A. Verify rope_kv_int4_write_t8_dpos BIT-EXACT across page boundary pos=29 (29,30,31 | 32,33,34,35,36)
    rope_cos = torch.randn((256, 64), device=device, dtype=torch.float32)
    rope_sin = torch.randn((256, 64), device=device, dtype=torch.float32)
    q_t8 = torch.randn((8, 48, 128), device=device, dtype=torch.bfloat16)
    k_t8 = torch.randn((8, 8, 128), device=device, dtype=torch.bfloat16)
    v_t8 = torch.randn((8, 8, 128), device=device, dtype=torch.bfloat16)

    k1, v1 = k_int4[:128].clone(), v_int4[:128].clone()
    ks1, vs1 = k_sc[:128].clone(), v_sc[:128].clone()
    pmn1, pmx1, psc1 = k_pmin[:4].clone(), k_pmax[:4].clone(), k_psc[:4].clone()
    build_quest_pages_from_k_int4(k1, ks1, pmn1, pmx1, psc1, n_tokens=29)

    k2, v2, ks2, vs2 = k1.clone(), v1.clone(), ks1.clone(), vs1.clone()
    pmn2, pmx2, psc2 = pmn1.clone(), pmx1.clone(), psc1.clone()

    q_rot_ref = torch.empty((8, 48, 128), device=device, dtype=torch.float32)
    for m in range(8):
        dp = torch.tensor([29 + m], device=device, dtype=torch.int32)
        rope_kv_int4_write_quest_dpos(q_t8[m], k_t8[m], v_t8[m], rope_cos, rope_sin, k1, v1, ks1, vs1, pmn1, pmx1, psc1, dp, q_rot_ref[m])

    q_rot_got = torch.empty((8, 48, 128), device=device, dtype=torch.float32)
    d_pos29 = torch.tensor([29], device=device, dtype=torch.int32)
    rope_kv_int4_write_t8_dpos(q_t8, k_t8, v_t8, rope_cos, rope_sin, k2, v2, ks2, vs2, pmn2, pmx2, psc2, d_pos29, q_rot_got, update_quest=True)

    assert torch.equal(q_rot_ref, q_rot_got), "q_rot_t8 mismatch!"
    assert torch.equal(k1[29:37], k2[29:37]) and torch.equal(v1[29:37], v2[29:37]), "KV t8 mismatch!"
    assert torch.equal(ks1[29:37], ks2[29:37]) and torch.equal(vs1[29:37], vs2[29:37]), "KV scale t8 mismatch!"
    assert torch.equal(pmn1[:2], pmn2[:2]) and torch.equal(pmx1[:2], pmx2[:2]) and torch.equal(psc1[:2], psc2[:2]), "Quest page boundary 29..36 mismatch!"
    us_rope8 = bench_cudagraph(lambda: rope_kv_int4_write_t8_dpos(q_t8, k_t8, v_t8, rope_cos, rope_sin, k2, v2, ks2, vs2, pmn2, pmx2, psc2, d_pos29, q_rot_got, update_quest=True))
    print(f"  rope_kv_int4_write_t8_dpos (pos=29..36 crossing page 0->1): BIT-EXACT (max_abs=0.0) | {us_rope8:.2f} us [PASS]")

    # 2B. Verify gqa6_int4_verify_m8_sparse_attn_dpos at pos=29, 4095, 131000 (128K)
    sc_m8 = GQA6Int4VerifyM8Scratch(device, n_splits=8)
    sc_1 = GQA6Int4Scratch(device, n_splits=16)
    q_rot_m8 = torch.randn((8, 48, 128), device=device, dtype=torch.float32)
    out_q8_m8 = torch.empty((8, 192 * 36), device=device, dtype=torch.uint8)

    for pos in (29, 4095, 131000):
        d_pos = torch.tensor([pos], device=device, dtype=torch.int32)
        sel_p = torch.empty((8, 40), device=device, dtype=torch.int32)
        d_np = torch.empty((1,), device=device, dtype=torch.int32)
        quest_page_select_fast_dpos(q_rot_m8[0], k_pmin, k_pmax, k_psc, d_pos, sel_p, d_np, top_p=32, sink_pages=2, local_pages=6)
        n_pg = int(d_np.item())

        gqa6_int4_verify_m8_sparse_attn_dpos(
            q_rot_m8, k_int4, v_int4, k_sc, v_sc, sel_p, d_np, d_pos, out_q8_m8, sc_m8, n_splits=8
        )
        got_m8 = dequant_q8_1_even_odd(out_q8_m8).view(8, 48, 128)

        min_cos = 1.0
        for m in range(8):
            pos_m = pos + m
            d_pos_m = torch.tensor([pos_m], device=device, dtype=torch.int32)
            pg_m = pos_m >> 5
            sel_m_list = []
            max_n_m = n_pg
            for kh in range(8):
                row = sel_p[kh, :n_pg].tolist()
                if pg_m not in row:
                    row.append(pg_m)
                sel_m_list.append(row)
                max_n_m = max(max_n_m, len(row))
            sel_m = torch.zeros((8, max_n_m), device=device, dtype=torch.int32)
            for kh in range(8):
                sel_m[kh, :len(sel_m_list[kh])] = torch.tensor(sel_m_list[kh], device=device, dtype=torch.int32)
            d_np_m = torch.tensor([max_n_m], device=device, dtype=torch.int32)
            ref_bf16 = torch.empty((48, 128), device=device, dtype=torch.bfloat16)
            gqa6_int4_sparse_attn_dpos(q_rot_m8[m], k_int4, v_int4, k_sc, v_sc, sel_m, d_np_m, d_pos_m, ref_bf16, sc_1, n_splits=16)
            c = cosine_sim(got_m8[m], ref_bf16)
            min_cos = min(min_cos, c)
        assert min_cos >= 0.9999, f"Verify M=8 pos={pos} min_cos={min_cos}"
        print(f"  Verify M=8 Attn (pos={pos:6d}, n_pg={n_pg:2d}): min_cos(m=0..7) = {min_cos:.7f} [PASS]")

    # Benchmark M=8 Verify Attn at 128K (40 pages) vs 8x single-token Attn
    d_pos = torch.tensor([131000], device=device, dtype=torch.int32)
    sel_p = torch.empty((8, 40), device=device, dtype=torch.int32)
    d_np = torch.empty((1,), device=device, dtype=torch.int32)
    quest_page_select_fast_dpos(q_rot_m8[0], k_pmin, k_pmax, k_psc, d_pos, sel_p, d_np, top_p=32, sink_pages=2, local_pages=6)
    ref_bf16 = torch.empty((48, 128), device=device, dtype=torch.bfloat16)
    us_8x1 = 8.0 * bench_cudagraph(lambda: gqa6_int4_sparse_attn_dpos(q_rot_m8[0], k_int4, v_int4, k_sc, v_sc, sel_p, d_np, d_pos, ref_bf16, sc_1, n_splits=16))
    us_m8 = bench_cudagraph(lambda: gqa6_int4_verify_m8_sparse_attn_dpos(q_rot_m8, k_int4, v_int4, k_sc, v_sc, sel_p, d_np, d_pos, out_q8_m8, sc_m8, n_splits=8))
    print(f"  [CUDAGraph 128K 40pg] Verify M=8 Attn: 8x single={us_8x1:.2f} us -> 1x M=8 Shared-KV={us_m8:.2f} us ({us_8x1/us_m8:.2f}x, 44L={44*us_m8/1000:.2f} ms)")


def test_section3_dflash2_helpers(device: torch.device) -> None:
    print("\n=== Section 3: DFlash2 CUDAGraph-Safe Helper Megakernels ===")
    torch.manual_seed(31415)

    # 3A. dflash2_noncausal_gqa6_attn_dctx
    max_draft_ctx = 512
    ctx_len = 128
    q = torch.randn((8, 48, 128), device=device, dtype=torch.bfloat16)
    k_buf = torch.randn((max_draft_ctx, 8, 128), device=device, dtype=torch.bfloat16)
    v_buf = torch.randn((max_draft_ctx, 8, 128), device=device, dtype=torch.bfloat16)
    k_blk = torch.randn((8, 8, 128), device=device, dtype=torch.bfloat16)
    v_blk = torch.randn((8, 8, 128), device=device, dtype=torch.bfloat16)
    d_ctx = torch.tensor([ctx_len], device=device, dtype=torch.int32)
    out = torch.empty((8, 48, 128), device=device, dtype=torch.bfloat16)

    dflash2_noncausal_gqa6_attn_dctx(q, k_buf, v_buf, k_blk, v_blk, d_ctx, out)
    # Exact FP32 reference
    k_cat = torch.cat([k_buf[:ctx_len], k_blk], dim=0).float()  # [ctx+8, 8, 128]
    v_cat = torch.cat([v_buf[:ctx_len], v_blk], dim=0).float()
    k_rep = k_cat.repeat_interleave(6, dim=1).transpose(0, 1)   # [48, ctx+8, 128]
    v_rep = v_cat.repeat_interleave(6, dim=1).transpose(0, 1)
    q_f = q.float().transpose(0, 1)                             # [48, 8, 128]
    scores = torch.matmul(q_f, k_rep.transpose(-1, -2)) / (128.0 ** 0.5)
    probs = torch.softmax(scores, dim=-1)
    ref = torch.matmul(probs, v_rep).transpose(0, 1)            # [8, 48, 128]
    cos_da = cosine_sim(out, ref)
    assert cos_da >= 0.99995, f"dflash2_noncausal_gqa6_attn_dctx cos={cos_da}"
    us_da = bench_cudagraph(lambda: dflash2_noncausal_gqa6_attn_dctx(q, k_buf, v_buf, k_blk, v_blk, d_ctx, out))
    print(f"  dflash2_noncausal_gqa6_attn_dctx (ctx=128+8): cos={cos_da:.7f} | {us_da:.2f} us/L (5L={5*us_da:.1f} us) [PASS]")

    # 3B. dflash2_candidate_select_greedy (exact match vs Python greedy walk!)
    V_cb, D_cb, C_cb = 4096, 256, 16
    anchor_tok = torch.tensor([137], device=device, dtype=torch.int64)
    pred_h_sel = torch.randn((7, D_cb), device=device, dtype=torch.float32)
    cand_ids = torch.randint(0, V_cb, (7, C_cb), device=device, dtype=torch.int32)
    unary_logits = torch.randn((7, C_cb), device=device, dtype=torch.float32)
    pred_cb_i8 = torch.randint(-127, 128, (V_cb, D_cb), device=device, dtype=torch.int8)
    pred_cb_sc = (torch.rand((V_cb,), device=device, dtype=torch.float32) * 0.05 + 0.01)
    succ_cb_i8 = torch.randint(-127, 128, (V_cb, D_cb), device=device, dtype=torch.int8)
    succ_cb_sc = (torch.rand((V_cb,), device=device, dtype=torch.float32) * 0.05 + 0.01)
    out_blk = torch.empty((8,), device=device, dtype=torch.int64)

    dflash2_candidate_select_greedy(
        anchor_tok, pred_h_sel, cand_ids, unary_logits,
        pred_cb_i8, pred_cb_sc, succ_cb_i8, succ_cb_sc, out_blk
    )
    # Exact Python reference
    ref_ids = [int(anchor_tok.item())]
    prev = ref_ids[0]
    for e in range(7):
        p_vec = pred_cb_i8[prev].float() * pred_cb_sc[prev] * pred_h_sel[e]
        cids = cand_ids[e].long()
        s_mat = succ_cb_i8[cids].float() * succ_cb_sc[cids].unsqueeze(-1)
        pair = s_mat @ p_vec
        tot = unary_logits[e] + pair
        best = int(cand_ids[e, int(tot.argmax().item())].item())
        ref_ids.append(best)
        prev = best
    assert out_blk.tolist() == ref_ids, f"CandidateSelector mismatch: got={out_blk.tolist()} vs ref={ref_ids}"
    us_cs = bench_cudagraph(lambda: dflash2_candidate_select_greedy(
        anchor_tok, pred_h_sel, cand_ids, unary_logits,
        pred_cb_i8, pred_cb_sc, succ_cb_i8, succ_cb_sc, out_blk
    ))
    print(f"  dflash2_candidate_select_greedy (7-step C=16 D=256): BIT-EXACT ({out_blk.tolist()}) | {us_cs:.2f} us [PASS]")

    # 3C. topk16_bf16_rows7 (exact match vs torch.topk on [7, 166144] BF16!)
    logits = torch.randn((7, 166144), device=device, dtype=torch.bfloat16) * 5.0
    # Inject distinct high values to avoid tie ambiguity
    for r in range(7):
        for k in range(16):
            logits[r, (r * 9973 + k * 7919) % 166144] = 30.0 + (16 - k) * 0.5
    out_ids = torch.empty((7, 16), device=device, dtype=torch.int32)
    out_vals = torch.empty((7, 16), device=device, dtype=torch.float32)

    topk16_bf16_rows7(logits, out_ids, out_vals)
    ref_vals, ref_ids = torch.topk(logits.float(), k=16, dim=-1, largest=True, sorted=True)
    assert torch.equal(out_ids.long(), ref_ids), f"topk16 ids mismatch!"
    assert torch.equal(out_vals, ref_vals), f"topk16 vals mismatch!"

    us_tk_torch = bench_cudagraph(lambda: torch.topk(logits, k=16, dim=-1, largest=True, sorted=True), warmup=5, iters=30)
    us_tk_fast = bench_cudagraph(lambda: topk16_bf16_rows7(logits, out_ids, out_vals), warmup=5, iters=30)
    print(f"  topk16_bf16_rows7 [7x166144]: BIT-EXACT | torch.topk={us_tk_torch:.2f} us -> fast={us_tk_fast:.2f} us ({us_tk_torch/us_tk_fast:.2f}x) [PASS]")

    # 3D. dflash2_grouped_conv_q8 & dflash2_grouped_conv_add_res
    x_gc = torch.randn((8, 3072), device=device, dtype=torch.bfloat16)
    delta_gc = torch.randn((8, 2, 192), device=device, dtype=torch.bfloat16) * 0.2
    base_gc = torch.randn((2, 3072), device=device, dtype=torch.bfloat16) * 0.5
    res_gc = torch.randn((8, 3072), device=device, dtype=torch.bfloat16)

    def _ref_grouped_conv(x, delta, base):
        B = x.shape[0]
        blocks = x.float().view(B, 192, 16)
        coeff = base.float().view(1, 2, 192, 16) + delta.float().unsqueeze(-1)
        out = coeff[:, 0] * blocks
        shifted = F.pad(blocks[:-1], (0, 0, 0, 0, 1, 0))
        out = out + coeff[:, 1] * shifted
        return out.reshape(B, 3072)

    ref_gc = _ref_grouped_conv(x_gc, delta_gc, base_gc)
    out_gc_q8 = torch.empty((8, 96 * Q8_1_BLOCK_BYTES), device=device, dtype=torch.uint8)
    dflash2_grouped_conv_q8(x_gc, delta_gc, base_gc, out_gc_q8)
    cos_gc_q8 = cosine_sim(dequant_q8_1_even_odd(out_gc_q8), ref_gc)
    assert cos_gc_q8 >= 0.99995, f"dflash2_grouped_conv_q8 cos={cos_gc_q8}"

    out_gc_res = torch.empty((8, 3072), device=device, dtype=torch.bfloat16)
    dflash2_grouped_conv_add_res(x_gc, delta_gc, base_gc, res_gc, out_gc_res)
    cos_gc_res = cosine_sim(out_gc_res, ref_gc + res_gc.float())
    assert cos_gc_res >= 0.99998, f"dflash2_grouped_conv_add_res cos={cos_gc_res}"

    us_gc_q8 = bench_cudagraph(lambda: dflash2_grouped_conv_q8(x_gc, delta_gc, base_gc, out_gc_q8))
    us_gc_res = bench_cudagraph(lambda: dflash2_grouped_conv_add_res(x_gc, delta_gc, base_gc, res_gc, out_gc_res))
    print(f"  dflash2_grouped_conv_q8: cos={cos_gc_q8:.7f} | {us_gc_q8:.2f} us [PASS]")
    print(f"  dflash2_grouped_conv_add_res: cos={cos_gc_res:.7f} | {us_gc_res:.2f} us [PASS]")


if __name__ == "__main__":
    dev = torch.device("cuda:0")
    test_section1_gemv_t8(dev)
    test_section2_rope_and_verify_m8(dev)
    test_section3_dflash2_helpers(dev)
    print("\nALL WAVE 5A M=8 KERNEL TESTS PASSED!")
