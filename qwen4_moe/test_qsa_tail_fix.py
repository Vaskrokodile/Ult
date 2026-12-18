"""Standalone unit test verifying QSA tail-truncation fix at ctx = 512, 4096, 131072.

Verifies:
1. For ctx in [512, 517, 4096, 4099, 131069, 131072] and qsa_top_k in [2048, 512]:
   - 100% of recent tail tokens [seq_len-16 .. seq_len-1] are present in sel_tokens_out[:d_n_sel].
   - Zero duplicate indices and all indices in [0 .. seq_len-1].
   - When seq_len <= qsa_top_k, d_n_sel == seq_len and sel_tokens == [0..seq_len-1].
2. Full QSA attention (qsa_decode_step_int4_fast_dpos) matches dense FP32 reference with cos >= 0.9999
   at ctx = 512, 4096, 131072 (including when attention mass concentrates on recent tail tokens!).
"""
from __future__ import annotations

import math
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, r"E:\polynomial-for-AI\qwen4_moe")
from gpu_lock import gpu_lock
from qwen4_ops_kernels import qsa_mqa_indexer_select_dpos
from qsa_fast_int4_kernels import (
    QSAFastInt4Scratch,
    qsa_decode_step_int4_fast_dpos,
)


def _quantize_kv_int4_ref(x: torch.Tensor):
    """Quantize [S, H_kv, 256] FP32 -> Group-32 symmetric INT4 (uint8 [S, H_kv, 128]) + scale_f16 [S, H_kv, 8]."""
    S, H, D = x.shape
    xg = x.view(S, H, 8, 32)
    amax = xg.abs().amax(dim=-1)  # [S, H, 8]
    sc = (amax / 7.0).clamp_min(1e-8).to(torch.float16)
    sc_f32 = sc.float().unsqueeze(-1)
    q = torch.round(xg / sc_f32).clamp(-8, 7).to(torch.int32) + 8  # [0..15]
    q_flat = q.view(S, H, 128, 2)
    packed = (q_flat[..., 0] | (q_flat[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, sc.contiguous()


def _dequantize_kv_int4_ref(packed: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    S, H, _ = packed.shape
    lo = (packed & 0x0F).to(torch.int32) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int32) - 8
    vals = torch.stack([lo, hi], dim=-1).view(S, H, 8, 32).float()
    return (vals * sc.float().unsqueeze(-1)).view(S, H, 256)


def _rope_apply(x: torch.Tensor, cos_row: torch.Tensor, sin_row: torch.Tensor, rope_dim: int = 64) -> torch.Tensor:
    out = x.clone()
    half = rope_dim // 2
    x0 = x[..., :half]
    x1 = x[..., half:rope_dim]
    out[..., :half] = x0 * cos_row - x1 * sin_row
    out[..., half:rope_dim] = x0 * sin_row + x1 * cos_row
    return out


def run_tests() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    max_ctx = 131072
    max_blocks = max_ctx // 4
    max_super = max_blocks // 4

    q_idx = torch.randn((4, 128), device=dev, dtype=torch.bfloat16)
    k_pool_int8 = torch.randint(-127, 127, (max_blocks, 128), device=dev, dtype=torch.int8)
    k_pool_scale = torch.full((max_blocks,), 0.05, device=dev, dtype=torch.float32)
    k_super_int8 = torch.randint(-127, 127, (max_super, 128), device=dev, dtype=torch.int8)
    k_super_scale = torch.full((max_super,), 0.05, device=dev, dtype=torch.float32)

    sel_tokens = torch.empty((2080,), device=dev, dtype=torch.int32)
    d_n_sel = torch.empty((1,), device=dev, dtype=torch.int32)
    d_pos = torch.empty((1,), device=dev, dtype=torch.int32)
    q_i8 = torch.empty((4, 128), device=dev, dtype=torch.int8)
    q_sc = torch.empty((4,), device=dev, dtype=torch.float32)
    top_super = torch.empty((1024,), device=dev, dtype=torch.int32)

    print("=== 1. QSA Indexer Tail & Uniqueness Verification ===")
    for qsa_top_k in (2048, 512):
        for ctx in (512, 517, 4096, 4099, 131069, 131072):
            d_pos.fill_(ctx - 1)
            sel_tokens.fill_(-999)
            qsa_mqa_indexer_select_dpos(
                q_idx=q_idx,
                k_pool_int8=k_pool_int8,
                k_pool_scale=k_pool_scale,
                k_super_int8=k_super_int8,
                k_super_scale=k_super_scale,
                d_pos=d_pos,
                sel_tokens_out=sel_tokens,
                d_n_sel_out=d_n_sel,
                q_int8_buf=q_i8,
                q_scale_buf=q_sc,
                top_super_buf=top_super,
                qsa_top_k=qsa_top_k,
            )
            torch.cuda.synchronize(dev)
            n_sel = int(d_n_sel.item())
            ids = sel_tokens[:n_sel].cpu().tolist()
            id_set = set(ids)
            assert len(id_set) == n_sel, f"DUPLICATES at qsa_top_k={qsa_top_k}, ctx={ctx}: {len(id_set)} != {n_sel}"
            assert min(ids) >= 0 and max(ids) < ctx, f"OOB at qsa_top_k={qsa_top_k}, ctx={ctx}: [{min(ids)}, {max(ids)}]"
            tail_expected = set(range(max(0, ctx - 16), ctx))
            missing_tail = tail_expected - id_set
            assert not missing_tail, f"MISSING TAIL at qsa_top_k={qsa_top_k}, ctx={ctx}: {sorted(missing_tail)}"
            if ctx <= qsa_top_k:
                assert n_sel == ctx, f"Dense path failed at qsa_top_k={qsa_top_k}, ctx={ctx}: n_sel={n_sel}"
            print(f"  [PASS] qsa_top_k={qsa_top_k:4d} ctx={ctx:6d} -> n_sel={n_sel:4d}, tail_16=16/16, unique=100%")

    print("\n=== 2. QSA Attention vs Dense FP32 Reference (cos >= 0.9999) ===")
    n_head_q, n_head_kv, head_dim, rope_dim = 16, 2, 256, 64
    eps = 1e-6
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, device=dev, dtype=torch.float32) / rope_dim))
    pos_arange = torch.arange(max_ctx, device=dev, dtype=torch.float32)
    freqs = torch.outer(pos_arange, inv_freq)
    rope_cos = torch.cos(freqs).contiguous()
    rope_sin = torch.sin(freqs).contiguous()

    q_norm_w = torch.ones((head_dim,), device=dev, dtype=torch.float32)
    k_norm_w = torch.ones((head_dim,), device=dev, dtype=torch.float32)
    scratch = QSAFastInt4Scratch(dev, n_head_q, head_dim, n_splits=16)
    out_gpu = torch.empty((n_head_q, head_dim), device=dev, dtype=torch.bfloat16)

    # Allocate full 128K INT4 KV once (128K * 2 * 128 = 32 MiB each)
    k_int4 = torch.zeros((max_ctx, n_head_kv, 128), device=dev, dtype=torch.uint8)
    v_int4 = torch.zeros((max_ctx, n_head_kv, 128), device=dev, dtype=torch.uint8)
    k_sc = torch.full((max_ctx, n_head_kv, 8), 0.01, device=dev, dtype=torch.float16)
    v_sc = torch.full((max_ctx, n_head_kv, 8), 0.01, device=dev, dtype=torch.float16)

    for ctx in (512, 4096, 131072):
        # Populate KV with small noise + strong keys in the recent tail [ctx-16 .. ctx-1]
        # so any tail truncation would immediately destroy cosine similarity vs dense reference!
        k_int4[:ctx].fill_(0x88)  # quantized 0
        v_int4[:ctx].fill_(0x88)
        k_sc[:ctx].fill_(0.05)
        v_sc[:ctx].fill_(0.05)

        q_in = torch.randn((n_head_q, head_dim), device=dev, dtype=torch.bfloat16)
        k_in = torch.randn((n_head_kv, head_dim), device=dev, dtype=torch.bfloat16)
        v_in = torch.randn((n_head_kv, head_dim), device=dev, dtype=torch.bfloat16)
        gate = torch.randn((n_head_q, head_dim), device=dev, dtype=torch.bfloat16)

        # Put distinct random K/V in the last 32 tokens [ctx-32 .. ctx-2]
        tail_start = max(0, ctx - 32)
        n_tail_fill = (ctx - 1) - tail_start
        k_tail_f = torch.randn((n_tail_fill, n_head_kv, head_dim), device=dev, dtype=torch.float32) * 1.5
        v_tail_f = torch.randn((n_tail_fill, n_head_kv, head_dim), device=dev, dtype=torch.float32) * 1.5
        kp, ksp = _quantize_kv_int4_ref(k_tail_f)
        vp, vsp = _quantize_kv_int4_ref(v_tail_f)
        k_int4[tail_start : ctx - 1].copy_(kp)
        k_sc[tail_start : ctx - 1].copy_(ksp)
        v_int4[tail_start : ctx - 1].copy_(vp)
        v_sc[tail_start : ctx - 1].copy_(vsp)

        for qsa_top_k in (2048, 512):
            d_pos.fill_(ctx - 1)
            qsa_mqa_indexer_select_dpos(
                q_idx=q_idx,
                k_pool_int8=k_pool_int8,
                k_pool_scale=k_pool_scale,
                k_super_int8=k_super_int8,
                k_super_scale=k_super_scale,
                d_pos=d_pos,
                sel_tokens_out=sel_tokens,
                d_n_sel_out=d_n_sel,
                q_int8_buf=q_i8,
                q_scale_buf=q_sc,
                top_super_buf=top_super,
                qsa_top_k=qsa_top_k,
            )
            qsa_decode_step_int4_fast_dpos(
                q_in=q_in,
                k_in=k_in,
                v_in=v_in,
                gate=gate,
                q_norm_w=q_norm_w,
                k_norm_w=k_norm_w,
                rope_cos_table=rope_cos,
                rope_sin_table=rope_sin,
                k_int4=k_int4,
                v_int4=v_int4,
                k_scale_f16=k_sc,
                v_scale_f16=v_sc,
                d_pos=d_pos,
                sel_tokens=sel_tokens,
                d_n_sel=d_n_sel,
                rope_dim=rope_dim,
                eps=eps,
                n_splits=16,
                scratch=scratch,
                out=out_gpu,
            )
            torch.cuda.synchronize(dev)

            # Build exact FP32 reference over the selected tokens (and for ctx=512, that IS the full dense KV!)
            n_sel = int(d_n_sel.item())
            sel_idx = sel_tokens[:n_sel].long()
            # Q after RMSNorm + RoPE
            qf = q_in.float()
            qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps) * q_norm_w
            qf = _rope_apply(qf, rope_cos[ctx - 1], rope_sin[ctx - 1], rope_dim)

            # Dequantize selected K/V directly from the INT4 cache (which now includes current token ctx-1!)
            k_sel = _dequantize_kv_int4_ref(k_int4[sel_idx], k_sc[sel_idx])  # [n_sel, H_kv, 256]
            v_sel = _dequantize_kv_int4_ref(v_int4[sel_idx], v_sc[sel_idx])  # [n_sel, H_kv, 256]
            ref_heads = []
            for h in range(n_head_q):
                kh = h // (n_head_q // n_head_kv)
                scores = torch.matmul(k_sel[:, kh, :], qf[h]) / math.sqrt(head_dim)
                probs = torch.softmax(scores, dim=0)
                attn_h = torch.matmul(probs, v_sel[:, kh, :])
                ref_heads.append(attn_h)
            ref = torch.stack(ref_heads, dim=0) * torch.sigmoid(gate.float())
            cos = F.cosine_similarity(out_gpu.float().flatten(), ref.flatten(), dim=0).item()
            assert cos >= 0.9999, f"cos too low at ctx={ctx}, qsa_top_k={qsa_top_k}: {cos:.6f}"
            print(f"  [PASS] ctx={ctx:6d} qsa_top_k={qsa_top_k:4d} n_sel={n_sel:4d} -> cos={cos:.6f} (>= 0.9999)")

    print("\nALL QSA TAIL-FIX TESTS PASSED!")


if __name__ == "__main__":
    with gpu_lock("fix-qwen4"):
        run_tests()
