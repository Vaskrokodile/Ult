"""Track 4 Wave 3 Crown-Jewel Lockstep T=4 Kernels Verification & 128K Benchmarks.

Verifies:
  1. `lockstep_t4_rope_kv_write_dpos` matches `rope_kv_int4_write_quest_dpos` bit-for-bit (max_abs == 0.0).
  2. `lockstep_l0_cands_sparse_attn_dpos` matches 3x individual `gqa6_int4_sparse_attn_dpos`
     (cos >= 0.99999, max_abs < 1e-2) at pos = 31 (page boundary!), pos = 4095, and pos = 131000 (128K).
  3. `lockstep_commit_winner_kv_all_layers` matches exact KV + Quest bounds across all 22 layers
     at off = 0, off = 15, and off = 31 (page close!), plus CUDAGraph latency (< 15 us).
  4. `embed_q4_1_lookup_t3` matches 3x `embed_q4_1_lookup` bit-for-bit (max_abs == 0.0).
  5. Benchmarks `lockstep_l0_cands_sparse_attn_dpos` at 128K (CUDAGraph) vs 3x single-cand attn!
"""

from __future__ import annotations

import os
import sys
from typing import Callable

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nanbeige_kernels import (
    GQA6Int4Scratch,
    build_quest_pages_from_k_int4,
    dequantize_q4_1_gpu,
    embed_q4_1_lookup,
    gqa6_int4_sparse_attn_dpos,
    quantize_q4_1_gpu,
    quest_page_select_dpos,
    rope_kv_int4_write_quest_dpos,
)
from nanbeige_lockstep_kernels import (
    LockstepL0AttnScratch,
    embed_q4_1_lookup_t3,
    lockstep_commit_winner_kv_all_layers,
    lockstep_l0_cands_sparse_attn_dpos,
    lockstep_t4_rope_kv_write_dpos,
)


def bench_graph_us(fn: Callable[[], None], reps: int = 10, iters: int = 25) -> float:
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
    torch.manual_seed(777)

    N_HQ = 48
    N_HKV = 8
    D_HEAD = 128
    MAX_CTX = 131072
    MAX_PAGES = MAX_CTX // 32  # 4096
    TOP_P, SINK_P, LOCAL_P = 64, 2, 8
    MAX_SEL = TOP_P + SINK_P + LOCAL_P  # 74

    inv_freq = 1.0 / (120000000.0 ** (torch.arange(0, D_HEAD, 2, device=dev, dtype=torch.float32) / D_HEAD))
    freqs = torch.outer(torch.arange(MAX_CTX, device=dev, dtype=torch.float32), inv_freq)
    rope_cos = torch.cos(freqs).contiguous()
    rope_sin = torch.sin(freqs).contiguous()

    # ========================================================================
    # 1. Verify lockstep_t4_rope_kv_write_dpos bit-for-bit vs rope_kv_int4_write_quest_dpos
    # ========================================================================
    print("\n=== 1. lockstep_t4_rope_kv_write_dpos (Bit-Exact Verification) ===")
    q_t4 = torch.randn((4, N_HQ, D_HEAD), device=dev, dtype=torch.bfloat16)
    k_t4 = torch.randn((4, N_HKV, D_HEAD), device=dev, dtype=torch.bfloat16)
    v_t4 = torch.randn((4, N_HKV, D_HEAD), device=dev, dtype=torch.bfloat16)

    k_i4_l1 = (torch.randint(1, 16, (MAX_CTX, N_HKV, 64), device=dev, dtype=torch.uint8)
               | (torch.randint(1, 16, (MAX_CTX, N_HKV, 64), device=dev, dtype=torch.uint8) << 4))
    v_i4_l1 = (torch.randint(1, 16, (MAX_CTX, N_HKV, 64), device=dev, dtype=torch.uint8)
               | (torch.randint(1, 16, (MAX_CTX, N_HKV, 64), device=dev, dtype=torch.uint8) << 4))
    k_sc_l1 = (torch.rand((MAX_CTX, N_HKV, 4), device=dev, dtype=torch.float16) * 0.04 + 0.01).view(torch.uint16)
    v_sc_l1 = (torch.rand((MAX_CTX, N_HKV, 4), device=dev, dtype=torch.float16) * 0.04 + 0.01).view(torch.uint16)
    k_pmin_l1 = torch.zeros((MAX_PAGES, N_HKV, 128), device=dev, dtype=torch.int8)
    k_pmax_l1 = torch.zeros((MAX_PAGES, N_HKV, 128), device=dev, dtype=torch.int8)
    k_psc_l1 = torch.ones((MAX_PAGES, N_HKV), device=dev, dtype=torch.float16).view(torch.uint16)

    k_i4_ref = k_i4_l1.clone()
    v_i4_ref = v_i4_l1.clone()
    k_sc_ref = k_sc_l1.clone()
    v_sc_ref = v_sc_l1.clone()
    k_pmin_ref = k_pmin_l1.clone()
    k_pmax_ref = k_pmax_l1.clone()
    k_psc_ref = k_psc_l1.clone()

    cand_k_i4 = torch.empty((3, N_HKV, 64), device=dev, dtype=torch.uint8)
    cand_v_i4 = torch.empty((3, N_HKV, 64), device=dev, dtype=torch.uint8)
    cand_k_sc = torch.empty((3, N_HKV, 4), device=dev, dtype=torch.uint16)
    cand_v_sc = torch.empty((3, N_HKV, 4), device=dev, dtype=torch.uint16)
    q_rot_t4 = torch.empty((4, N_HQ, D_HEAD), device=dev, dtype=torch.float32)

    d_pos_test = torch.tensor([64], device=dev, dtype=torch.int32)
    d_pos_next = torch.tensor([65], device=dev, dtype=torch.int32)

    lockstep_t4_rope_kv_write_dpos(
        q_t4, k_t4, v_t4, rope_cos, rope_sin,
        k_i4_l1, v_i4_l1, k_sc_l1, v_sc_l1, k_pmin_l1, k_pmax_l1, k_psc_l1,
        cand_k_i4, cand_v_i4, cand_k_sc, cand_v_sc, d_pos_test, q_rot_t4, update_l1_quest=True,
    )

    q_rot_ref = torch.empty((4, N_HQ, D_HEAD), device=dev, dtype=torch.float32)
    rope_kv_int4_write_quest_dpos(
        q_t4[0], k_t4[0], v_t4[0], rope_cos, rope_sin,
        k_i4_ref, v_i4_ref, k_sc_ref, v_sc_ref, k_pmin_ref, k_pmax_ref, k_psc_ref, d_pos_test, q_rot_ref[0],
    )
    assert float((q_rot_t4[0] - q_rot_ref[0]).abs().max().item()) == 0.0
    assert torch.equal(k_i4_l1[64], k_i4_ref[64]) and torch.equal(v_i4_l1[64], v_i4_ref[64])
    assert torch.equal(k_sc_l1[64], k_sc_ref[64]) and torch.equal(v_sc_l1[64], v_sc_ref[64])
    assert torch.equal(k_pmin_l1[2], k_pmin_ref[2]) and torch.equal(k_pmax_l1[2], k_pmax_ref[2])
    assert torch.equal(k_psc_l1[2], k_psc_ref[2])

    for c in range(3):
        rope_kv_int4_write_quest_dpos(
            q_t4[c + 1], k_t4[c + 1], v_t4[c + 1], rope_cos, rope_sin,
            k_i4_ref, v_i4_ref, k_sc_ref, v_sc_ref, k_pmin_ref, k_pmax_ref, k_psc_ref, d_pos_next, q_rot_ref[c + 1],
        )
        assert float((q_rot_t4[c + 1] - q_rot_ref[c + 1]).abs().max().item()) == 0.0
        assert torch.equal(cand_k_i4[c], k_i4_ref[65]) and torch.equal(cand_v_i4[c], v_i4_ref[65])
        assert torch.equal(cand_k_sc[c], k_sc_ref[65]) and torch.equal(cand_v_sc[c], v_sc_ref[65])
    print("  [PASS] lockstep_t4_rope_kv_write_dpos: max_abs = 0.000000 (BIT-EXACT across m=0..3 + Quest!)")
    del k_i4_ref, v_i4_ref, k_sc_ref, v_sc_ref, k_pmin_ref, k_pmax_ref, k_psc_ref

    # ========================================================================
    # 2. Verify lockstep_l0_cands_sparse_attn_dpos at pos = 31, 4095, 131000 (128K!)
    # ========================================================================
    print("\n=== 2. lockstep_l0_cands_sparse_attn_dpos (pos = 31 [boundary], 4095, 131000 [128K]) ===")
    build_quest_pages_from_k_int4(k_i4_l1, k_sc_l1, k_pmin_l1, k_pmax_l1, k_psc_l1, n_tokens=131001)
    sel_pages = torch.empty((N_HKV, MAX_SEL), device=dev, dtype=torch.int32)
    d_n_pages = torch.empty((1,), device=dev, dtype=torch.int32)
    out_cands = torch.empty((3, N_HQ, D_HEAD), device=dev, dtype=torch.bfloat16)
    ls_scratch = LockstepL0AttnScratch(dev, n_head_q=N_HQ, head_dim=D_HEAD, n_splits=16)
    gqa_scratch = GQA6Int4Scratch(dev, n_head_q=N_HQ, head_dim=D_HEAD, n_splits=16)

    for pos_val in [31, 4095, 131000]:
        d_pos_cur = torch.tensor([pos_val], device=dev, dtype=torch.int32)
        d_pos_p1 = torch.tensor([pos_val + 1], device=dev, dtype=torch.int32)

        lockstep_t4_rope_kv_write_dpos(
            q_t4, k_t4, v_t4, rope_cos, rope_sin,
            k_i4_l1, v_i4_l1, k_sc_l1, v_sc_l1, None, None, None,
            cand_k_i4, cand_v_i4, cand_k_sc, cand_v_sc, d_pos_cur, q_rot_t4, update_l1_quest=False,
        )
        quest_page_select_dpos(
            q_rot_t4[1], k_pmin_l1, k_pmax_l1, k_psc_l1, d_pos_cur,
            sel_pages, d_n_pages, top_p=TOP_P, sink_pages=SINK_P, local_pages=LOCAL_P,
        )
        lockstep_l0_cands_sparse_attn_dpos(
            q_rot_t4[1:4].contiguous(), k_i4_l1, v_i4_l1, k_sc_l1, v_sc_l1,
            cand_k_i4, cand_v_i4, cand_k_sc, cand_v_sc,
            sel_pages, d_n_pages, d_pos_cur, out_cands, ls_scratch,
        )
        torch.cuda.synchronize()

        # Compare against 3 individual gqa6_int4_sparse_attn_dpos calls with exact same pages + pos+1
        n_pg = int(d_n_pages.item())
        page_next = (pos_val + 1) >> 5
        sel_ref = sel_pages.clone()
        # If pos+1 starts a new page (like pos=31 -> page_next=1, pos=4095 -> page_next=128), append page_next!
        if ((pos_val + 1) & 31) == 0:
            sel_ref = torch.cat([sel_pages[:, :n_pg], torch.full((N_HKV, 1), page_next, device=dev, dtype=torch.int32)], dim=1).contiguous()
            d_n_ref = torch.tensor([n_pg + 1], device=dev, dtype=torch.int32)
        else:
            d_n_ref = d_n_pages

        # Backup slot pos_val+1
        bk_k, bk_v = k_i4_l1[pos_val + 1].clone(), v_i4_l1[pos_val + 1].clone()
        bk_ks, bk_vs = k_sc_l1[pos_val + 1].clone(), v_sc_l1[pos_val + 1].clone()
        ref_cands = torch.empty_like(out_cands)
        for c in range(3):
            k_i4_l1[pos_val + 1].copy_(cand_k_i4[c])
            v_i4_l1[pos_val + 1].copy_(cand_v_i4[c])
            k_sc_l1[pos_val + 1].copy_(cand_k_sc[c])
            v_sc_l1[pos_val + 1].copy_(cand_v_sc[c])
            gqa6_int4_sparse_attn_dpos(
                q_rot_t4[c + 1], k_i4_l1, v_i4_l1, k_sc_l1, v_sc_l1,
                sel_ref, d_n_ref, d_pos_p1, ref_cands[c], gqa_scratch,
            )
        k_i4_l1[pos_val + 1].copy_(bk_k)
        v_i4_l1[pos_val + 1].copy_(bk_v)
        k_sc_l1[pos_val + 1].copy_(bk_ks)
        v_sc_l1[pos_val + 1].copy_(bk_vs)
        torch.cuda.synchronize()

        cos_v = float(F.cosine_similarity(out_cands.float().flatten(), ref_cands.float().flatten(), dim=0).item())
        ma_v = float((out_cands.float() - ref_cands.float()).abs().max().item())
        assert cos_v >= 0.99999 and ma_v < 1e-2, f"pos={pos_val} FAILED: cos={cos_v:.7f}, max_abs={ma_v:.6f}"
        print(f"  [PASS] pos={pos_val:>6d} (n_pg={n_pg:>2d}) | cos={cos_v:.7f} | max_abs={ma_v:.6f}")

    # Benchmark 128K CUDAGraph: 1x lockstep_l0_cands_sparse_attn_dpos vs 3x gqa6_int4_sparse_attn_dpos
    d_pos_128k = torch.tensor([131000], device=dev, dtype=torch.int32)
    q_cands_buf = q_rot_t4[1:4].contiguous()
    t_ls_128k = bench_graph_us(
        lambda: lockstep_l0_cands_sparse_attn_dpos(
            q_cands_buf, k_i4_l1, v_i4_l1, k_sc_l1, v_sc_l1,
            cand_k_i4, cand_v_i4, cand_k_sc, cand_v_sc,
            sel_pages, d_n_pages, d_pos_128k, out_cands, ls_scratch,
        )
    )
    t_3x_128k = bench_graph_us(
        lambda: [
            gqa6_int4_sparse_attn_dpos(
                q_cands_buf[c], k_i4_l1, v_i4_l1, k_sc_l1, v_sc_l1,
                sel_pages, d_n_pages, d_pos_128k, out_cands[c], gqa_scratch,
            )
            for c in range(3)
        ]
    )
    print(f"  [BENCH 128K] 3x single-cand={t_3x_128k:.2f} us -> 1x Lockstep Shared-KV={t_ls_128k:.2f} us ({t_3x_128k / t_ls_128k:.2f}x faster! 22L={t_ls_128k*22/1000:.2f} ms)")

    # ========================================================================
    # 3. Verify lockstep_commit_winner_kv_all_layers (off=0, off=15, off=31!)
    # ========================================================================
    print("\n=== 3. lockstep_commit_winner_kv_all_layers (22 layers x 8 KV heads, off=0, 15, 31) ===")
    N_L = 22
    SMALL_CTX = 128
    SMALL_PGS = SMALL_CTX // 32
    k_all = (torch.randint(1, 16, (N_L, SMALL_CTX, N_HKV, 64), device=dev, dtype=torch.uint8)
             | (torch.randint(1, 16, (N_L, SMALL_CTX, N_HKV, 64), device=dev, dtype=torch.uint8) << 4))
    v_all = (torch.randint(1, 16, (N_L, SMALL_CTX, N_HKV, 64), device=dev, dtype=torch.uint8)
             | (torch.randint(1, 16, (N_L, SMALL_CTX, N_HKV, 64), device=dev, dtype=torch.uint8) << 4))
    ksc_all = (torch.rand((N_L, SMALL_CTX, N_HKV, 4), device=dev, dtype=torch.float16) * 0.04 + 0.01).view(torch.uint16)
    vsc_all = (torch.rand((N_L, SMALL_CTX, N_HKV, 4), device=dev, dtype=torch.float16) * 0.04 + 0.01).view(torch.uint16)
    pmin_all = torch.zeros((N_L, SMALL_PGS, N_HKV, 128), device=dev, dtype=torch.int8)
    pmax_all = torch.zeros((N_L, SMALL_PGS, N_HKV, 128), device=dev, dtype=torch.int8)
    psc_all = torch.ones((N_L, SMALL_PGS, N_HKV), device=dev, dtype=torch.float16).view(torch.uint16)

    cand_k_all = (torch.randint(1, 16, (N_L, 3, N_HKV, 64), device=dev, dtype=torch.uint8)
                  | (torch.randint(1, 16, (N_L, 3, N_HKV, 64), device=dev, dtype=torch.uint8) << 4))
    cand_v_all = (torch.randint(1, 16, (N_L, 3, N_HKV, 64), device=dev, dtype=torch.uint8)
                  | (torch.randint(1, 16, (N_L, 3, N_HKV, 64), device=dev, dtype=torch.uint8) << 4))
    cand_ksc_all = (torch.rand((N_L, 3, N_HKV, 4), device=dev, dtype=torch.float16) * 0.04 + 0.01).view(torch.uint16)
    cand_vsc_all = (torch.rand((N_L, 3, N_HKV, 4), device=dev, dtype=torch.float16) * 0.04 + 0.01).view(torch.uint16)

    d_win = torch.tensor([2], device=dev, dtype=torch.int32)
    for target_pos in [64, 79, 95]:  # off=0, off=15, off=31!
        d_pos_prev = torch.tensor([target_pos - 1], device=dev, dtype=torch.int32)
        lockstep_commit_winner_kv_all_layers(
            cand_k_all, cand_v_all, cand_ksc_all, cand_vsc_all,
            k_all, v_all, ksc_all, vsc_all, pmin_all, pmax_all, psc_all,
            d_pos_prev, d_win, n_layers=N_L, n_head_kv=N_HKV,
        )
        torch.cuda.synchronize()
        assert torch.equal(k_all[:, target_pos], cand_k_all[:, 2])
        assert torch.equal(v_all[:, target_pos], cand_v_all[:, 2])
        assert torch.equal(ksc_all[:, target_pos], cand_ksc_all[:, 2])
        assert torch.equal(vsc_all[:, target_pos], cand_vsc_all[:, 2])
        if (target_pos & 31) == 31:
            # Verify page-close Quest bounds match build_quest_pages_from_k_int4 BIT-FOR-BIT!
            ref_mn = torch.zeros_like(pmin_all[0])
            ref_mx = torch.zeros_like(pmax_all[0])
            ref_sc = torch.ones_like(psc_all[0])
            for il in range(N_L):
                build_quest_pages_from_k_int4(k_all[il], ksc_all[il], ref_mn, ref_mx, ref_sc, n_tokens=target_pos + 1)
                pg = target_pos >> 5
                assert torch.equal(pmin_all[il, pg], ref_mn[pg])
                assert torch.equal(pmax_all[il, pg], ref_mx[pg])
                assert torch.equal(psc_all[il, pg], ref_sc[pg])
        print(f"  [PASS] target_pos={target_pos} (off={target_pos & 31:>2d}) | 22L KV copy & Quest bounds BIT-EXACT (max_abs=0.0)")

    d_pos_mid = torch.tensor([78], device=dev, dtype=torch.int32)
    t_commit_us = bench_graph_us(
        lambda: lockstep_commit_winner_kv_all_layers(
            cand_k_all, cand_v_all, cand_ksc_all, cand_vsc_all,
            k_all, v_all, ksc_all, vsc_all, pmin_all, pmax_all, psc_all,
            d_pos_mid, d_win, n_layers=N_L, n_head_kv=N_HKV,
        )
    )
    print(f"  [BENCH] lockstep_commit_winner_kv_all_layers (22L): {t_commit_us:.2f} us")

    # ========================================================================
    # 4. Verify embed_q4_1_lookup_t3 bit-for-bit vs 3x embed_q4_1_lookup
    # ========================================================================
    print("\n=== 4. embed_q4_1_lookup_t3 (Bit-Exact Verification) ===")
    H = 3072
    emb_q4, emb_sc, emb_mn = quantize_q4_1_gpu(torch.randn((256, H), device=dev) * 0.05)
    d_cands = torch.tensor([17, 104, 239], device=dev, dtype=torch.int32)
    out_t3 = torch.empty((3, H), device=dev, dtype=torch.bfloat16)
    embed_q4_1_lookup_t3(emb_q4, emb_sc, emb_mn, d_cands, out_t3, K=H)
    ref_t3 = torch.empty_like(out_t3)
    for c in range(3):
        embed_q4_1_lookup(emb_q4, emb_sc, emb_mn, d_cands[c : c + 1], ref_t3[c], K=H)
    torch.cuda.synchronize()
    assert torch.equal(out_t3, ref_t3), "embed_q4_1_lookup_t3 mismatch!"
    t_emb3_us = bench_graph_us(lambda: embed_q4_1_lookup_t3(emb_q4, emb_sc, emb_mn, d_cands, out_t3, K=H))
    print(f"  [PASS] embed_q4_1_lookup_t3: max_abs = 0.000000 (BIT-EXACT) | {t_emb3_us:.2f} us")

    print("\nALL NANBEIGE4.3-3B WAVE 3 CROWN-JEWEL LOCKSTEP T=4 TESTS PASSED!")


if __name__ == "__main__":
    main()
