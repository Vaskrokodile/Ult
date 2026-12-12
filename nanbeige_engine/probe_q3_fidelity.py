"""Step 4.1: Fast Fidelity Gate for Asymmetric Q3_1 MLPs (G64 / G32 / Hybrid-18L) + top_p=32 128K Attention."""

from __future__ import annotations

import os
import sys
import torch
import torch.nn.functional as F

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from engine_nanbeige import NanbeigeEngine
from nanbeige_kernels import (
    dequantize_q4_1_gpu,
    quantize_q4_1_gpu,
    gqa6_int4_sparse_attn_dpos,
    quest_page_select_dpos,
)

REF_PT = r"E:\models\Nanbeige4.3-3B\base_ref_tensors.pt"
PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]


@torch.no_grad()
def requantize_q4_to_simulated_q3(w_q4, w_sc, w_mn, group_size: int):
    """Dequant Q4_1 -> simulate Asymmetric Q3_1 (q in 0..7, group_size) -> re-pack into Q4_1 for exact engine eval."""
    w = dequantize_q4_1_gpu(w_q4, w_sc, w_mn)  # [N, K] fp32
    N, K = w.shape
    wg = w.view(N, K // group_size, group_size)
    mn = wg.amin(dim=-1)
    mx = wg.amax(dim=-1)
    sc = ((mx - mn) / 7.0).clamp(min=0.0).to(torch.float16)
    mn_h = mn.to(torch.float16)
    s_f32 = sc.float().unsqueeze(-1)
    m_f32 = mn_h.float().unsqueeze(-1)
    inv_s = torch.where(s_f32 > 0, 1.0 / s_f32, torch.zeros_like(s_f32))
    q = torch.round((wg - m_f32) * inv_s).clamp(0, 7)
    w_q3_hat = (q * s_f32 + m_f32).reshape(N, K)
    # Re-pack into Q4_1 (exact since q in 0..7 maps cleanly into 0..15 with sc_q4 = (mx-mn)/15)
    # Wait: to be 100% EXACT with zero extra rounding, encode directly in Q4_1 with q in 0..7, sc_q4=sc, mn_q4=mn_h!
    # For group_size=64, repeat sc and mn_h 2x along K//32!
    if group_size == 64:
        sc_32 = sc.repeat_interleave(2, dim=-1).contiguous()
        mn_32 = mn_h.repeat_interleave(2, dim=-1).contiguous()
    else:
        sc_32 = sc.contiguous()
        mn_32 = mn_h.contiguous()
    q_u8 = q.to(torch.uint8).reshape(N, K // 32, 32)
    q4_sim = (q_u8[:, :, 0::2] | (q_u8[:, :, 1::2] << 4)).reshape(N, K // 2).contiguous()
    return q4_sim, sc_32, mn_32


@torch.inference_mode()
def eval_config(name: str, eng: NanbeigeEngine, ref: dict, q3_layers: set, group_size: int, orig_mlp: list):
    # Restore or apply simulated Q3_1
    for il in range(eng.num_layers):
        lw = eng.layers[il]
        if il in q3_layers:
            lw.wg_q4, lw.wg_sc, lw.wg_mn = requantize_q4_to_simulated_q3(*orig_mlp[il][0], group_size)
            lw.wu_q4, lw.wu_sc, lw.wu_mn = requantize_q4_to_simulated_q3(*orig_mlp[il][1], group_size)
            lw.wd_q4, lw.wd_sc, lw.wd_mn = requantize_q4_to_simulated_q3(*orig_mlp[il][2], group_size)
        else:
            lw.wg_q4, lw.wg_sc, lw.wg_mn = orig_mlp[il][0]
            lw.wu_q4, lw.wu_sc, lw.wu_mn = orig_mlp[il][1]
            lw.wd_q4, lw.wd_sc, lw.wd_mn = orig_mlp[il][2]

    print(f"\n==================================================================", flush=True)
    print(f"  {name} (n_q3_layers={len(q3_layers)}/22, group_size={group_size})", flush=True)
    print(f"==================================================================", flush=True)
    eng.capture_cudagraphs(u_steps=16)
    for lbl, prompt in PROMPTS:
        pids = ref[f"prompt_ids_{lbl}"].tolist()
        h_p, _ = eng.probe_hidden(pids)
        h_ref = ref[f"h_{lbl}"].to(device=h_p.device, dtype=torch.float32)
        cos_v = float(F.cosine_similarity(h_p.unsqueeze(0), h_ref.unsqueeze(0)).item())
        g = eng.generate_u16(prompt, max_new_tokens=64, prompt_ids=pids)
        print(f"  [{lbl:5s}] cos={cos_v:.6f} | {g['generated_text']}", flush=True)


def main():
    ref = torch.load(REF_PT, map_location="cpu", weights_only=True)
    eng = NanbeigeEngine(max_ctx=512, share_quest_across_loops=True, use_c2f=False, verbose=False)
    orig_mlp = [
        (
            (lw.wg_q4, lw.wg_sc, lw.wg_mn),
            (lw.wu_q4, lw.wu_sc, lw.wu_mn),
            (lw.wd_q4, lw.wd_sc, lw.wd_mn),
        )
        for lw in eng.layers
    ]

    eval_config("Config A: All-22L Q3_1 Group-64 (3.50 bpw)", eng, ref, set(range(22)), 64, orig_mlp)
    eval_config("Config B: All-22L Q3_1 Group-32 (4.00 bpw)", eng, ref, set(range(22)), 32, orig_mlp)
    eval_config("Config C: Hybrid 18L Q3_1 G64 + Edge {0,1,20,21} Q4_1", eng, ref, set(range(2, 20)), 64, orig_mlp)

    # Also check top_p=32, sink=2, local=6 vs top_p=64, sink=2, local=8 attention cos at 128K!
    del eng, orig_mlp
    torch.cuda.empty_cache()
    eng2 = NanbeigeEngine(max_ctx=131072, share_quest_across_loops=True, use_c2f=False, verbose=False)
    eng2.seed_kv_context(131000)
    q_rot = torch.randn((48, 128), device="cuda", dtype=torch.float32)
    sel64 = torch.empty((8, 74), device="cuda", dtype=torch.int32)
    dn64 = torch.empty((1,), device="cuda", dtype=torch.int32)
    out64 = torch.empty((48, 128), device="cuda", dtype=torch.bfloat16)
    quest_page_select_dpos(q_rot, eng2.k_pmin[0], eng2.k_pmax[0], eng2.k_psc[0], eng2._d_pos, sel64, dn64, top_p=64, sink_pages=2, local_pages=8)
    gqa6_int4_sparse_attn_dpos(q_rot, eng2.k_int4[0], eng2.v_int4[0], eng2.k_sc[0], eng2.v_sc[0], sel64, dn64, eng2._d_pos, out64, eng2._attn_scratch)

    sel32 = torch.empty((8, 40), device="cuda", dtype=torch.int32)
    dn32 = torch.empty((1,), device="cuda", dtype=torch.int32)
    out32 = torch.empty((48, 128), device="cuda", dtype=torch.bfloat16)
    quest_page_select_dpos(q_rot, eng2.k_pmin[0], eng2.k_pmax[0], eng2.k_psc[0], eng2._d_pos, sel32, dn32, top_p=32, sink_pages=2, local_pages=6)
    gqa6_int4_sparse_attn_dpos(q_rot, eng2.k_int4[0], eng2.v_int4[0], eng2.k_sc[0], eng2.v_sc[0], sel32, dn32, eng2._d_pos, out32, eng2._attn_scratch)
    cos_attn = float(F.cosine_similarity(out64.float().view(1, -1), out32.float().view(1, -1)).item())
    print(f"\n[128K Attn Gate] top_p=32 (40 pages=1280 tok) vs top_p=64 (74 pages=2368 tok): cos={cos_attn:.6f}", flush=True)


if __name__ == "__main__":
    main()
