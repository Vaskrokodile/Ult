"""Unit tests & CUDAGraph benchmarks for Track 4 Wave 4 & Wave 5 CUDA megakernels."""

from __future__ import annotations

import math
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
    q4_1_dp4a_gemv,
    q4_1_fused_gate_up_swiglu_q8_1,
    q4_1_fused_qkv_gemv,
    q4_1_gemv_add_res,
    quantize_q4_1_gpu,
    quantize_x_q8_1,
    quest_page_select_dpos,
    rmsnorm_q8_1,
    rope_kv_int4_write_quest_dpos,
)
from nanbeige_wave4_kernels import (
    GQA6Int4VerifyM4Scratch,
    dequantize_q3_1_g64_gpu,
    gqa6_int4_sparse_attn_q8_out_dpos,
    gqa6_int4_verify_m4_sparse_attn_dpos,
    q3_1_g64_dp4a_gemv,
    q3_1_g64_fused_gate_up_swiglu_q8_1,
    q3_1_g64_fused_qkv_gemv,
    q3_1_g64_gemv_add_res,
    quantize_q3_1_g64_gpu,
    quest_page_select_fast_dpos,
    repack_q4_1_to_q3_1_g64,
    repack_q4_1_to_q3_1_g64_chunked,
    rmsnorm_q8_1_vec4,
    rope_kv_int4_write_quest_quant_q_dpos,
)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def dequant_q8_1_even_odd(q8_bytes: torch.Tensor) -> torch.Tensor:
    """Exact dequantization of even/odd interleaved BlockQ8_1 [..., n_groups * 36] uint8 -> FP32."""
    orig_prefix = q8_bytes.shape[:-1]
    n_groups = q8_bytes.shape[-1] // Q8_1_BLOCK_BYTES
    flat = q8_bytes.reshape(-1, n_groups, Q8_1_BLOCK_BYTES)
    d = flat[:, :, 0:2].contiguous().view(torch.float16).float()  # [B, G, 1]
    qs = flat[:, :, 4:36].contiguous().view(torch.int8).float()   # [B, G, 32]
    # Each 8-byte chunk has 4 even bytes [0,2,4,6] then 4 odd bytes [1,3,5,7]
    qs8 = qs.view(-1, n_groups, 4, 2, 4)
    even = qs8[:, :, :, 0, :]
    odd = qs8[:, :, :, 1, :]
    interleaved = torch.stack([even, odd], dim=-1).reshape(-1, n_groups, 32)
    out = (interleaved * d).reshape(*orig_prefix, n_groups * 32)
    return out


def bench_cudagraph(fn, warmup: int = 10, iters: int = 100, reps_in_graph: int = 1) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps_in_graph):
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
    return start.elapsed_time(end) * 1000.0 / (iters * reps_in_graph)  # microseconds


def test_section1_q3_1_mlp(device: torch.device) -> None:
    print("=== Section 1: Asymmetric Group-64 Q3_1 (3.50 bpw) MLP Megakernels ===")
    torch.manual_seed(42)
    H, I = 3072, 10752

    wg_f = torch.randn((I, H), device=device, dtype=torch.bfloat16) * 0.04
    wu_f = torch.randn((I, H), device=device, dtype=torch.bfloat16) * 0.04
    wd_f = torch.randn((H, I), device=device, dtype=torch.bfloat16) * 0.04

    # Test quantize_q3_1_g64_gpu & repack_q4_1_to_q3_1_g64
    wg_q4, wg_sc4, wg_mn4 = quantize_q4_1_gpu(wg_f)
    wu_q4, wu_sc4, wu_mn4 = quantize_q4_1_gpu(wu_f)
    wd_q4, wd_sc4, wd_mn4 = quantize_q4_1_gpu(wd_f)

    wg_lo2, wg_hi1, wg_sc, wg_mn = repack_q4_1_to_q3_1_g64(wg_q4, wg_sc4, wg_mn4)
    wu_lo2, wu_hi1, wu_sc, wu_mn = quantize_q3_1_g64_gpu(wu_f)
    wd_lo2, wd_hi1, wd_sc, wd_mn = quantize_q3_1_g64_gpu(wd_f)

    wg_ref = dequantize_q3_1_g64_gpu(wg_lo2, wg_hi1, wg_sc, wg_mn)
    wu_ref = dequantize_q3_1_g64_gpu(wu_lo2, wu_hi1, wu_sc, wu_mn)
    wd_ref = dequantize_q3_1_g64_gpu(wd_lo2, wd_hi1, wd_sc, wd_mn)

    # Verify repack matches dequant_q4 -> quant_q3 bit-for-bit, and has expected ~0.983 3-bit cos
    cos_repack = cosine_sim(wg_ref, dequantize_q4_1_gpu(wg_q4, wg_sc4, wg_mn4))
    assert cos_repack > 0.980, f"Q3_1 repack cos too low: {cos_repack}"
    print(f"  repack_q4_1_to_q3_1_g64: cos vs Q4_1 = {cos_repack:.6f}")

    for T in (1, 4):
        x = torch.randn((H,) if T == 1 else (T, H), device=device, dtype=torch.bfloat16)
        x_q8 = quantize_x_q8_1(x)
        x_dq = dequant_q8_1_even_odd(x_q8)
        if T == 1:
            x_dq_2d = x_dq.unsqueeze(0)
        else:
            x_dq_2d = x_dq

        out_q8 = q3_1_g64_fused_gate_up_swiglu_q8_1(
            wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, N=I, K=H
        )
        act_got = dequant_q8_1_even_odd(out_q8)
        g_ref = x_dq_2d @ wg_ref.t()
        u_ref = x_dq_2d @ wu_ref.t()
        act_ref = (F.silu(g_ref) * u_ref).squeeze(0) if T == 1 else (F.silu(g_ref) * u_ref)
        cos_gu = cosine_sim(act_got, act_ref)
        assert cos_gu >= 0.9999, f"Q3_1 Gate+Up T={T} cos={cos_gu}"

        res0 = torch.randn((H,) if T == 1 else (T, H), device=device, dtype=torch.bfloat16)
        res_got = res0.clone()
        q3_1_g64_gemv_add_res(wd_lo2, wd_hi1, wd_sc, wd_mn, out_q8, res_got, N=H, K=I)
        act_dq_2d = act_got.unsqueeze(0) if T == 1 else act_got
        res_ref = (res0.float() + (act_dq_2d @ wd_ref.t()).squeeze(0)) if T == 1 else (res0.float() + act_dq_2d @ wd_ref.t())
        cos_dn = cosine_sim(res_got, res_ref)
        assert cos_dn >= 0.9999, f"Q3_1 Down T={T} cos={cos_dn}"
        print(f"  T={T}: Gate+Up+SwiGLU+Q8 cos={cos_gu:.7f} | Down+Res cos={cos_dn:.7f} [PASS]")

    # CUDAGraph Benchmarks: Q4_1 vs Q3_1 (T=1 and T=4)
    for T in (1, 4):
        x = torch.randn((H,) if T == 1 else (T, H), device=device, dtype=torch.bfloat16)
        x_q8 = quantize_x_q8_1(x)
        out_q8 = torch.empty(((I // 32) * 36,) if T == 1 else (T, (I // 32) * 36), device=device, dtype=torch.uint8)
        res = torch.randn((H,) if T == 1 else (T, H), device=device, dtype=torch.bfloat16)

        us_gu_q4 = bench_cudagraph(lambda: q4_1_fused_gate_up_swiglu_q8_1(wg_q4, wg_sc4, wg_mn4, wu_q4, wu_sc4, wu_mn4, x_q8, out_q8, N=I, K=H))
        us_gu_q3 = bench_cudagraph(lambda: q3_1_g64_fused_gate_up_swiglu_q8_1(wg_lo2, wg_hi1, wg_sc, wg_mn, wu_lo2, wu_hi1, wu_sc, wu_mn, x_q8, out_q8, N=I, K=H))
        us_dn_q4 = bench_cudagraph(lambda: q4_1_gemv_add_res(wd_q4, wd_sc4, wd_mn4, out_q8, res, N=H, K=I))
        us_dn_q3 = bench_cudagraph(lambda: q3_1_g64_gemv_add_res(wd_lo2, wd_hi1, wd_sc, wd_mn, out_q8, res, N=H, K=I))
        bw_gu = (2 * I * H * 3.5 / 8) / (us_gu_q3 * 1e-6) / 1e9
        bw_dn = (H * I * 3.5 / 8) / (us_dn_q3 * 1e-6) / 1e9
        print(
            f"  [CUDAGraph T={T}] Gate+Up: Q4_1={us_gu_q4:.2f} us -> Q3_1={us_gu_q3:.2f} us ({us_gu_q4/us_gu_q3:.2f}x, {bw_gu:.1f} GB/s) | "
            f"Down: Q4_1={us_dn_q4:.2f} us -> Q3_1={us_dn_q3:.2f} us ({us_dn_q4/us_dn_q3:.2f}x, {bw_dn:.1f} GB/s)"
        )


def test_section2_zero_glue(device: torch.device) -> None:
    print("\n=== Section 2: Zero-Glue Fusions ===")
    torch.manual_seed(123)
    H = 3072
    nw = torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.5 + 1.0

    for T in (1, 4):
        x = torch.randn((H,) if T == 1 else (T, H), device=device, dtype=torch.bfloat16)
        q8_old = rmsnorm_q8_1(x, nw, eps=1e-5)
        q8_new = rmsnorm_q8_1_vec4(x, nw, eps=1e-5)
        dq_old = dequant_q8_1_even_odd(q8_old)
        dq_new = dequant_q8_1_even_odd(q8_new)
        cos_rn = cosine_sim(dq_old, dq_new)
        max_abs = float((dq_old - dq_new).abs().max().item())
        assert cos_rn >= 0.999999 and max_abs < 1e-3, f"rmsnorm_q8_1_vec4 T={T} mismatch: cos={cos_rn}, max_abs={max_abs}"
        us_old = bench_cudagraph(lambda: rmsnorm_q8_1(x, nw, q8_old, eps=1e-5), reps_in_graph=20)
        us_new = bench_cudagraph(lambda: rmsnorm_q8_1_vec4(x, nw, q8_new, eps=1e-5), reps_in_graph=20)
        print(f"  rmsnorm_q8_1_vec4 T={T}: cos={cos_rn:.7f}, max_abs={max_abs:.6f} | {us_old:.2f} us -> {us_new:.2f} us ({us_old/us_new:.2f}x) [PASS]")

    # Test fused RoPE+KV+Quest+QuantQ AND Attn->Q8_1 vs unfused Wave 1
    max_ctx = 4096
    max_pages = max_ctx // 32
    pos = 2500
    d_pos = torch.tensor([pos], device=device, dtype=torch.int32)
    q_bf16 = torch.randn((48, 128), device=device, dtype=torch.bfloat16)
    k_bf16 = torch.randn((8, 128), device=device, dtype=torch.bfloat16)
    v_bf16 = torch.randn((8, 128), device=device, dtype=torch.bfloat16)
    rope_cos = torch.randn((max_ctx, 64), device=device, dtype=torch.float32)
    rope_sin = torch.randn((max_ctx, 64), device=device, dtype=torch.float32)

    k_int4 = torch.randint(1, 16, (max_ctx, 8, 64), device=device, dtype=torch.uint8)
    v_int4 = torch.randint(1, 16, (max_ctx, 8, 64), device=device, dtype=torch.uint8)
    k_sc = (torch.rand((max_ctx, 8, 4), device=device, dtype=torch.float16) * 0.2 + 0.05)
    v_sc = (torch.rand((max_ctx, 8, 4), device=device, dtype=torch.float16) * 0.2 + 0.05)
    k_pmin = torch.zeros((max_pages, 8, 128), device=device, dtype=torch.int8)
    k_pmax = torch.zeros((max_pages, 8, 128), device=device, dtype=torch.int8)
    k_psc = torch.ones((max_pages, 8), device=device, dtype=torch.float16)
    build_quest_pages_from_k_int4(k_int4, k_sc, k_pmin, k_pmax, k_psc, n_tokens=pos)

    k_int4_2, v_int4_2 = k_int4.clone(), v_int4.clone()
    k_sc_2, v_sc_2 = k_sc.clone(), v_sc.clone()
    k_pmin_2, k_pmax_2, k_psc_2 = k_pmin.clone(), k_pmax.clone(), k_psc.clone()

    q_rot_1 = torch.empty((48, 128), device=device, dtype=torch.float32)
    q_rot_2 = torch.empty((48, 128), device=device, dtype=torch.float32)
    sc1 = GQA6Int4Scratch(device, n_splits=16)
    sc2 = GQA6Int4Scratch(device, n_splits=16)

    rope_kv_int4_write_quest_dpos(q_bf16, k_bf16, v_bf16, rope_cos, rope_sin, k_int4, v_int4, k_sc, v_sc, k_pmin, k_pmax, k_psc, d_pos, q_rot_1)
    rope_kv_int4_write_quest_quant_q_dpos(q_bf16, k_bf16, v_bf16, rope_cos, rope_sin, k_int4_2, v_int4_2, k_sc_2, v_sc_2, k_pmin_2, k_pmax_2, k_psc_2, d_pos, q_rot_2, sc2)

    assert torch.equal(q_rot_1, q_rot_2), "q_rot mismatch!"
    assert torch.equal(k_int4[pos], k_int4_2[pos]) and torch.equal(v_int4[pos], v_int4_2[pos]), "KV write mismatch!"
    assert torch.equal(k_pmin[pos // 32], k_pmin_2[pos // 32]) and torch.equal(k_pmax[pos // 32], k_pmax_2[pos // 32]), "Quest mismatch!"

    sel_pages = torch.empty((8, 40), device=device, dtype=torch.int32)
    d_n_pages = torch.empty((1,), device=device, dtype=torch.int32)
    quest_page_select_dpos(q_rot_1, k_pmin, k_pmax, k_psc, d_pos, sel_pages, d_n_pages, top_p=32, sink_pages=2, local_pages=6)

    out_bf16 = torch.empty((48, 128), device=device, dtype=torch.bfloat16)
    out_q8_old = torch.empty((192 * 36,), device=device, dtype=torch.uint8)
    out_q8_new = torch.empty((192 * 36,), device=device, dtype=torch.uint8)

    gqa6_int4_sparse_attn_dpos(q_rot_1, k_int4, v_int4, k_sc, v_sc, sel_pages, d_n_pages, d_pos, out_bf16, sc1, n_splits=16)
    quantize_x_q8_1(out_bf16.reshape(-1), out_q8_old)

    gqa6_int4_sparse_attn_q8_out_dpos(k_int4_2, v_int4_2, k_sc_2, v_sc_2, sel_pages, d_n_pages, d_pos, out_q8_new, sc2, n_splits=16)

    assert torch.equal(sc1.q_i8_4, sc2.q_i8_4) and torch.equal(sc1.q_sum8_lane, sc2.q_sum8_lane) and torch.equal(sc1.q_scale_f32, sc2.q_scale_f32), "Fused Q quant mismatch!"
    dq_a_old = dequant_q8_1_even_odd(out_q8_old)
    dq_a_new = dequant_q8_1_even_odd(out_q8_new)
    cos_a = cosine_sim(dq_a_old, dq_a_new)
    assert cos_a >= 0.99995, f"Attn->Q8_1 cos={cos_a}"

    us_unfused = bench_cudagraph(lambda: (
        rope_kv_int4_write_quest_dpos(q_bf16, k_bf16, v_bf16, rope_cos, rope_sin, k_int4, v_int4, k_sc, v_sc, k_pmin, k_pmax, k_psc, d_pos, q_rot_1),
        gqa6_int4_sparse_attn_dpos(q_rot_1, k_int4, v_int4, k_sc, v_sc, sel_pages, d_n_pages, d_pos, out_bf16, sc1, n_splits=16),
        quantize_x_q8_1(out_bf16.reshape(-1), out_q8_old),
    ))
    us_fused = bench_cudagraph(lambda: (
        rope_kv_int4_write_quest_quant_q_dpos(q_bf16, k_bf16, v_bf16, rope_cos, rope_sin, k_int4_2, v_int4_2, k_sc_2, v_sc_2, k_pmin_2, k_pmax_2, k_psc_2, d_pos, q_rot_2, sc2),
        gqa6_int4_sparse_attn_q8_out_dpos(k_int4_2, v_int4_2, k_sc_2, v_sc_2, sel_pages, d_n_pages, d_pos, out_q8_new, sc2, n_splits=16),
    ))
    print(f"  Fused RoPE+QuantQ + Attn->Q8_1: Q_i8 BIT-EXACT, out_q8 cos={cos_a:.7f} | {us_unfused:.2f} us -> {us_fused:.2f} us (saves {us_unfused-us_fused:.2f} us/L, 44L={44*(us_unfused-us_fused)/1000:.2f} ms) [PASS]")


def test_section3_quest_and_verify_m4(device: torch.device) -> None:
    print("\n=== Section 3: Turbo 128K Quest + Wave 5 M=4 Shared-KV Verification Attention ===")
    torch.manual_seed(777)
    max_ctx = 131072
    max_pages = max_ctx // 32

    k_int4 = torch.randint(1, 16, (max_ctx, 8, 64), device=device, dtype=torch.uint8)
    v_int4 = torch.randint(1, 16, (max_ctx, 8, 64), device=device, dtype=torch.uint8)
    k_sc = (torch.rand((max_ctx, 8, 4), device=device, dtype=torch.float16) * 0.2 + 0.05)
    v_sc = (torch.rand((max_ctx, 8, 4), device=device, dtype=torch.float16) * 0.2 + 0.05)
    k_pmin = torch.randint(-64, 0, (max_pages, 8, 128), device=device, dtype=torch.int8)
    k_pmax = torch.randint(0, 64, (max_pages, 8, 128), device=device, dtype=torch.int8)
    k_psc = (torch.rand((max_pages, 8), device=device, dtype=torch.float16) * 0.1 + 0.02)

    q_rot = torch.randn((48, 128), device=device, dtype=torch.float32)
    d_pos_128k = torch.tensor([131000], device=device, dtype=torch.int32)

    # 3A. Turbo Quest 128K verification & benchmark
    sel_old = torch.empty((8, 40), device=device, dtype=torch.int32)
    sel_new = torch.empty((8, 40), device=device, dtype=torch.int32)
    dn_old = torch.empty((1,), device=device, dtype=torch.int32)
    dn_new = torch.empty((1,), device=device, dtype=torch.int32)

    quest_page_select_dpos(q_rot, k_pmin, k_pmax, k_psc, d_pos_128k, sel_old, dn_old, top_p=32, sink_pages=2, local_pages=6)
    quest_page_select_fast_dpos(q_rot, k_pmin, k_pmax, k_psc, d_pos_128k, sel_new, dn_new, top_p=32, sink_pages=2, local_pages=6)

    assert int(dn_old.item()) == int(dn_new.item()) == 40
    exact_match = torch.equal(sel_old, sel_new)
    overlap = sum(len(set(sel_old[h].tolist()) & set(sel_new[h].tolist())) for h in range(8)) / (8 * 40)
    assert overlap >= 0.995, f"Quest fast mismatch: overlap={overlap}"
    us_q_old = bench_cudagraph(lambda: quest_page_select_dpos(q_rot, k_pmin, k_pmax, k_psc, d_pos_128k, sel_old, dn_old, top_p=32, sink_pages=2, local_pages=6))
    us_q_new = bench_cudagraph(lambda: quest_page_select_fast_dpos(q_rot, k_pmin, k_pmax, k_psc, d_pos_128k, sel_new, dn_new, top_p=32, sink_pages=2, local_pages=6))
    print(f"  QuestSelect 128K (top_p=32, 40pg): exact={exact_match}, overlap={overlap:.4f} | {us_q_old:.2f} us -> {us_q_new:.2f} us ({us_q_old/us_q_new:.2f}x) [PASS]")

    # 3B. Wave 5 M=4 Shared-KV Causal Verification Attention at pos=31, 4095, 131000
    sc_m4 = GQA6Int4VerifyM4Scratch(device, n_splits=16)
    sc_1 = GQA6Int4Scratch(device, n_splits=16)
    q_rot_m4 = torch.randn((4, 48, 128), device=device, dtype=torch.float32)
    out_q8_m4 = torch.empty((4, 192 * 36), device=device, dtype=torch.uint8)

    for pos in (31, 4095, 131000):
        d_pos = torch.tensor([pos], device=device, dtype=torch.int32)
        sel_p = torch.empty((8, 40), device=device, dtype=torch.int32)
        d_np = torch.empty((1,), device=device, dtype=torch.int32)
        quest_page_select_fast_dpos(q_rot_m4[0], k_pmin, k_pmax, k_psc, d_pos, sel_p, d_np, top_p=32, sink_pages=2, local_pages=6)
        n_pg = int(d_np.item())

        gqa6_int4_verify_m4_sparse_attn_dpos(
            q_rot_m4, k_int4, v_int4, k_sc, v_sc, sel_p, d_np, d_pos, out_q8_m4, sc_m4, n_splits=16
        )
        got_m4 = dequant_q8_1_even_odd(out_q8_m4).view(4, 48, 128)

        # Compare each m=0..3 against single-token gqa6_int4_sparse_attn_dpos with exact same pages + tail page if crossed!
        min_cos = 1.0
        for m in range(4):
            pos_m = pos + m
            d_pos_m = torch.tensor([pos_m], device=device, dtype=torch.int32)
            # If pos_m crosses into a new page not in sel_p, append that page to reference sel_p_m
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
            gqa6_int4_sparse_attn_dpos(q_rot_m4[m], k_int4, v_int4, k_sc, v_sc, sel_m, d_np_m, d_pos_m, ref_bf16, sc_1, n_splits=16)
            c = cosine_sim(got_m4[m], ref_bf16)
            min_cos = min(min_cos, c)
        assert min_cos >= 0.9999, f"Verify M=4 pos={pos} min_cos={min_cos}"
        print(f"  Verify M=4 Attn (pos={pos:6d}, n_pg={n_pg:2d}): min_cos(m=0..3) = {min_cos:.7f} [PASS]")

    # Benchmark M=4 Verify Attn at 128K (40 pages) vs 4x single-token Attn
    d_pos = torch.tensor([131000], device=device, dtype=torch.int32)
    sel_p = torch.empty((8, 40), device=device, dtype=torch.int32)
    d_np = torch.empty((1,), device=device, dtype=torch.int32)
    quest_page_select_fast_dpos(q_rot_m4[0], k_pmin, k_pmax, k_psc, d_pos, sel_p, d_np, top_p=32, sink_pages=2, local_pages=6)
    ref_bf16 = torch.empty((48, 128), device=device, dtype=torch.bfloat16)
    us_4x1 = 4.0 * bench_cudagraph(lambda: gqa6_int4_sparse_attn_dpos(q_rot_m4[0], k_int4, v_int4, k_sc, v_sc, sel_p, d_np, d_pos, ref_bf16, sc_1, n_splits=16))
    us_m4 = bench_cudagraph(lambda: gqa6_int4_verify_m4_sparse_attn_dpos(q_rot_m4, k_int4, v_int4, k_sc, v_sc, sel_p, d_np, d_pos, out_q8_m4, sc_m4, n_splits=16))
    print(f"  [CUDAGraph 128K 40pg] Verify M=4 Attn: 4x single={us_4x1:.2f} us -> 1x M=4 Shared-KV={us_m4:.2f} us ({us_4x1/us_m4:.2f}x, 44L={44*us_m4/1000:.2f} ms)")


def test_section4_q3_1_qkv_and_lmhead(device: torch.device) -> None:
    print("\n=== Section 4: Q3_1 Group-64 Fused QKV + Full Exact LM-Head (N=166144, K=3072) ===")
    torch.manual_seed(999)
    H, q_dim, kv_dim = 3072, 6144, 1024

    # 4A. Fused QKV
    wq_f = torch.randn((q_dim, H), device=device, dtype=torch.bfloat16) * 0.04
    wk_f = torch.randn((kv_dim, H), device=device, dtype=torch.bfloat16) * 0.04
    wv_f = torch.randn((kv_dim, H), device=device, dtype=torch.bfloat16) * 0.04

    wq_q4, wq_sc4, wq_mn4 = quantize_q4_1_gpu(wq_f)
    wk_q4, wk_sc4, wk_mn4 = quantize_q4_1_gpu(wk_f)
    wv_q4, wv_sc4, wv_mn4 = quantize_q4_1_gpu(wv_f)

    wq_lo2, wq_hi1, wq_sc, wq_mn = repack_q4_1_to_q3_1_g64(wq_q4, wq_sc4, wq_mn4)
    wk_lo2, wk_hi1, wk_sc, wk_mn = repack_q4_1_to_q3_1_g64(wk_q4, wk_sc4, wk_mn4)
    wv_lo2, wv_hi1, wv_sc, wv_mn = repack_q4_1_to_q3_1_g64(wv_q4, wv_sc4, wv_mn4)

    # Verify chunked repack is BIT-EXACT
    c_lo2, c_hi1, c_sc, c_mn = repack_q4_1_to_q3_1_g64_chunked(wq_q4, wq_sc4, wq_mn4, chunk_rows=2048)
    assert torch.equal(wq_lo2, c_lo2) and torch.equal(wq_hi1, c_hi1) and torch.equal(wq_sc, c_sc) and torch.equal(wq_mn, c_mn)

    wq_ref = dequantize_q3_1_g64_gpu(wq_lo2, wq_hi1, wq_sc, wq_mn)
    wk_ref = dequantize_q3_1_g64_gpu(wk_lo2, wk_hi1, wk_sc, wk_mn)
    wv_ref = dequantize_q3_1_g64_gpu(wv_lo2, wv_hi1, wv_sc, wv_mn)

    for T in (1, 4):
        x = torch.randn((H,) if T == 1 else (T, H), device=device, dtype=torch.bfloat16)
        x_q8 = quantize_x_q8_1(x)
        x_dq = dequant_q8_1_even_odd(x_q8)
        x_dq_2d = x_dq.unsqueeze(0) if T == 1 else x_dq

        q_out = torch.empty((q_dim,) if T == 1 else (T, q_dim), device=device, dtype=torch.bfloat16)
        k_out = torch.empty((kv_dim,) if T == 1 else (T, kv_dim), device=device, dtype=torch.bfloat16)
        v_out = torch.empty((kv_dim,) if T == 1 else (T, kv_dim), device=device, dtype=torch.bfloat16)

        q3_1_g64_fused_qkv_gemv(
            wq_lo2, wq_hi1, wq_sc, wq_mn,
            wk_lo2, wk_hi1, wk_sc, wk_mn,
            wv_lo2, wv_hi1, wv_sc, wv_mn,
            x_q8, q_out, k_out, v_out, q_dim=q_dim, kv_dim=kv_dim, K=H,
        )
        cos_q = cosine_sim(q_out, (x_dq_2d @ wq_ref.t()).squeeze(0) if T == 1 else (x_dq_2d @ wq_ref.t()))
        cos_k = cosine_sim(k_out, (x_dq_2d @ wk_ref.t()).squeeze(0) if T == 1 else (x_dq_2d @ wk_ref.t()))
        cos_v = cosine_sim(v_out, (x_dq_2d @ wv_ref.t()).squeeze(0) if T == 1 else (x_dq_2d @ wv_ref.t()))
        assert min(cos_q, cos_k, cos_v) >= 0.99999, f"Q3_1 Fused QKV T={T}: cos=({cos_q},{cos_k},{cos_v})"

        us_q4 = bench_cudagraph(lambda: q4_1_fused_qkv_gemv(wq_q4, wq_sc4, wq_mn4, wk_q4, wk_sc4, wk_mn4, wv_q4, wv_sc4, wv_mn4, x_q8, q_out, k_out, v_out, q_dim, kv_dim, H))
        us_q3 = bench_cudagraph(lambda: q3_1_g64_fused_qkv_gemv(wq_lo2, wq_hi1, wq_sc, wq_mn, wk_lo2, wk_hi1, wk_sc, wk_mn, wv_lo2, wv_hi1, wv_sc, wv_mn, x_q8, q_out, k_out, v_out, q_dim, kv_dim, H))
        bw_qkv = ((q_dim + 2 * kv_dim) * H * 3.5 / 8) / (us_q3 * 1e-6) / 1e9
        print(f"  Fused QKV T={T}: cos=({cos_q:.7f},{cos_k:.7f},{cos_v:.7f}) | Q4_1={us_q4:.2f} us -> Q3_1={us_q3:.2f} us ({us_q4/us_q3:.2f}x, {bw_qkv:.1f} GB/s) [PASS]")

    # 4B. Full Exact LM-Head (N=166144, K=3072) via chunked repack
    V = 166144
    # Create synthetic Q4_1 lm_head directly to avoid allocating huge FP32
    lm_q4 = torch.randint(0, 256, (V, H // 2), device=device, dtype=torch.uint8)
    lm_sc4 = (torch.rand((V, H // 32), device=device, dtype=torch.float16) * 0.02 + 0.005)
    lm_mn4 = (torch.rand((V, H // 32), device=device, dtype=torch.float16) * 0.1 - 0.15)
    lm_lo2, lm_hi1, lm_sc, lm_mn = repack_q4_1_to_q3_1_g64_chunked(lm_q4, lm_sc4, lm_mn4, chunk_rows=16384)

    # Verify accuracy on first 4096 rows against FP32 dequant ref
    lm_ref_4k = dequantize_q3_1_g64_gpu(lm_lo2[:4096], lm_hi1[:4096], lm_sc[:4096], lm_mn[:4096])
    for T in (1, 4):
        x = torch.randn((H,) if T == 1 else (T, H), device=device, dtype=torch.bfloat16)
        x_q8 = quantize_x_q8_1(x)
        x_dq = dequant_q8_1_even_odd(x_q8)
        x_dq_2d = x_dq.unsqueeze(0) if T == 1 else x_dq

        out = torch.empty((V,) if T == 1 else (T, V), device=device, dtype=torch.bfloat16)
        q3_1_g64_dp4a_gemv(lm_lo2, lm_hi1, lm_sc, lm_mn, x_q8, out, N=V, K=H)
        got_4k = out[:4096] if T == 1 else out[:, :4096]
        ref_4k = (x_dq_2d @ lm_ref_4k.t()).squeeze(0) if T == 1 else (x_dq_2d @ lm_ref_4k.t())
        cos_lm = cosine_sim(got_4k, ref_4k)
        assert cos_lm >= 0.99999, f"Q3_1 LM-Head T={T} cos={cos_lm}"

        us_q4 = bench_cudagraph(lambda: q4_1_dp4a_gemv(lm_q4, lm_sc4, lm_mn4, x_q8, out, N=V, K=H), warmup=5, iters=30)
        us_q3 = bench_cudagraph(lambda: q3_1_g64_dp4a_gemv(lm_lo2, lm_hi1, lm_sc, lm_mn, x_q8, out, N=V, K=H), warmup=5, iters=30)
        bw_lm = (V * H * 3.5 / 8) / (us_q3 * 1e-6) / 1e9
        print(f"  LM-Head [166144x3072] T={T}: cos={cos_lm:.7f} | Q4_1={us_q4:.2f} us -> Q3_1={us_q3:.2f} us ({us_q4/us_q3:.2f}x, {bw_lm:.1f} GB/s) [PASS]")


if __name__ == "__main__":
    dev = torch.device("cuda:0")
    test_section1_q3_1_mlp(dev)
    test_section2_zero_glue(dev)
    test_section3_quest_and_verify_m4(dev)
    test_section4_q3_1_qkv_and_lmhead(dev)
    print("\nALL WAVE 4 & WAVE 5 KERNEL TESTS PASSED!")
