"""Export Qwen4-35B-A3B Wave 11D Gold (100% Exact Native Backbone + Multi-Domain Zipfian
Sorted Routed Experts + 128K RoPE + Full Q5_K LM Head) + all 7 compiled PTX modules
for Pure Native Rust (`rust_polyinfer.exe --model qwen4`).

Writes all heavy binary artifacts to `E:\\models\\qwen4_rust_bin\\` (NEVER into git or C:).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

os.environ["TMP"] = r"E:\tmp"
os.environ["TEMP"] = r"E:\tmp"
os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = Path(__file__).resolve().parent
_INF_DIR = _THIS_DIR.parent / "inference"
for p in (str(_THIS_DIR), str(_INF_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

import cuda_runtime
import fused_arch_kernels as q_arch
import fused_moe_w4_kernels as q_moe
import fused_native_wave10_kernels as q_w10
import ggml_gemv_kernels as q_dp4a
import qsa_fast_int4_kernels as q_qsa
import qwen4_ops_kernels as q_ops
from engine_qwen4 import Qwen4MoEEngine

DEFAULT_OUT_DIR = Path(r"E:\models\qwen4_rust_bin")
MULTIDOMAIN_FREQS_PT = _THIS_DIR / "expert_freqs_multidomain.pt"
FALLBACK_FREQS_PT = _THIS_DIR / "expert_freqs_wave1.pt"
ALIGN = 256

_QWEN4_AUX_CUDA_SRC = r"""
// Router MV: W_bf16 [M, K] * x_bf16 [K] -> out_f32 [M] (8 warps/block = 1 warp/row)
extern "C" __global__ void router_mv_bf16_f32_kernel(
    const unsigned short* __restrict__ W,
    const unsigned short* __restrict__ x,
    float* __restrict__ out,
    int M,
    int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    const unsigned short* wr = W + (long long)row * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(bf16_to_f32(__ldg(wr + k)), bf16_to_f32(__ldg(x + k)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// Small FP32-weight * BF16-x GEMV -> FP32 out (for ssm_beta_alpha, ple_key, ple_value)
extern "C" __global__ void gemv_f32_bf16_small_kernel(
    const float* __restrict__ W,
    const unsigned short* __restrict__ x,
    float* __restrict__ out,
    int M,
    int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;
    const float* wr = W + (long long)row * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__ldg(wr + k), bf16_to_f32(__ldg(x + k)), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 1-launch GPU pointer gather for Top-K=8 experts
extern "C" __global__ void gather_moe_ptrs_k8_kernel(
    const unsigned long long* __restrict__ gate_tbl,
    const unsigned long long* __restrict__ up_tbl,
    const unsigned long long* __restrict__ down_tbl,
    const int* __restrict__ topk_ids,
    unsigned long long* __restrict__ out_g,
    unsigned long long* __restrict__ out_u,
    unsigned long long* __restrict__ out_d,
    int top_k
) {
    int i = threadIdx.x;
    if (i < top_k) {
        int eid = topk_ids[i];
        out_g[i] = gate_tbl[eid];
        out_u[i] = up_tbl[eid];
        out_d[i] = down_tbl[eid];
    }
}

// Split qfull [16, 2, 256] BF16 -> q_in [16, 256] & gate [16, 256]
extern "C" __global__ void split_qsa_qfull_kernel(
    const unsigned short* __restrict__ qfull,
    unsigned short* __restrict__ q_in,
    unsigned short* __restrict__ gate
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..255
    q_in[h * 256 + d] = qfull[(h * 2 + 0) * 256 + d];
    gate[h * 256 + d] = qfull[(h * 2 + 1) * 256 + d];
}

extern "C" __global__ void argmax_f32_i32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    int* __restrict__ block_idxs,
    int N
) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = bid * blockDim.x + tid; i < N; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[tid] = best_v; s_idx[tid] = best_i;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_val[tid + off]; int oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov; s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) { block_vals[bid] = s_val[0]; block_idxs[bid] = s_idx[0]; }
}

extern "C" __global__ void argmax_f32_i32_stage2_kernel(
    const float* __restrict__ block_vals,
    const int* __restrict__ block_idxs,
    int* __restrict__ out_idx,
    int n_blocks
) {
    int tid = threadIdx.x;
    __shared__ float s_val[128];
    __shared__ int s_idx[128];
    if (tid < n_blocks) { s_val[tid] = block_vals[tid]; s_idx[tid] = block_idxs[tid]; }
    else { s_val[tid] = -3.402823466e+38f; s_idx[tid] = 0; }
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_val[tid + off]; int oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov; s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = s_idx[0];
}

// Fast GPU 128K QSA INT4 KV + 2-level Indexer seeder
extern "C" __global__ void seed_qsa_128k_kernel(
    unsigned char* __restrict__ k_int4,
    unsigned char* __restrict__ v_int4,
    unsigned short* __restrict__ k_sc,
    unsigned short* __restrict__ v_sc,
    signed char* __restrict__ k_pool_i8,
    float* __restrict__ k_pool_sc,
    signed char* __restrict__ k_super_i8,
    float* __restrict__ k_super_sc,
    int n_ctx,
    int n_blocks,
    int n_super
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n_ctx) {
        unsigned char pat = (unsigned char)((t * 73 + 19) & 0xFF);
        int base_kv = t * 256;
        for (int i = 0; i < 256; i += 4) {
            k_int4[base_kv + i] = pat;
            v_int4[base_kv + i] = (unsigned char)(pat ^ 0x55);
        }
        int base_sc = t * 16;
        for (int i = 0; i < 16; ++i) {
            k_sc[base_sc + i] = 0x291Fu; // ~0.04 FP16
            v_sc[base_sc + i] = 0x291Fu;
        }
    }
    if (t < n_blocks) {
        k_pool_sc[t] = 0.05f;
        k_pool_i8[t * 128] = (signed char)((t * 31) & 127);
    }
    if (t < n_super) {
        k_super_sc[t] = 0.05f;
        k_super_i8[t * 128] = (signed char)((t * 17) & 127);
    }
}
"""


class _BinaryPacker:
    def __init__(self, path: Path) -> None:
        self.fp = open(path, "wb")
        self.offset = 0
        self.entries: List[Tuple[str, int, int, int]] = []

    def add(self, name: str, t: torch.Tensor, tid: int = 0) -> None:
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad
        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        self.fp.write(raw)
        self.entries.append((name, self.offset, len(raw), int(tid)))
        self.offset += len(raw)

    def close(self) -> int:
        self.fp.close()
        return self.offset


def _copy_latest_ptx(prefix: str, dst: Path) -> None:
    cache_dir = _THIS_DIR / ".ptx_cache"
    cands = sorted(cache_dir.glob(f"{prefix}_*.ptx"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No cached PTX matching {prefix}_*.ptx in {cache_dir}")
    shutil.copy2(cands[0], dst)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Export Qwen4-35B-A3B Wave 11D Gold for rust_polyinfer.exe")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--cold-prune-tau", type=float, default=0.14)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[export_rust_qwen4] Loading Qwen4MoEEngine (Wave 11D Gold config, small export KV)...")
    eng = Qwen4MoEEngine(
        vram_expert_budget_gb=2.0,  # small VRAM during export; all experts exported in Zipf order!
        max_ctx=2048,
        load_mtp=False,
        token_embd_on_cpu=True,
        output_weight_on_pinned=False,
        kv_mode="int4",
        use_dp4a=True,
        compress_hc_w4=True,
        compress_backbone_w4=False,
        use_wave8_ultra=True,
        use_wave10_fusions=True,
        vram_router_mode="exact",
        qsa_top_k=2048,
        use_c2f_lm_head=False,
        verbose=True,
    )

    # 1. Trigger & copy all 6 compiled PTX modules + compile qwen4_aux.ptx
    _ = q_dp4a._get_dp4a_module()
    _ = q_ops._get_module()
    _ = q_arch._get_module()
    _ = q_moe._get_fused_moe_module()
    _ = q_w10._get_w10_module()
    _ = q_qsa._get_qsa_fast_module()

    _copy_latest_ptx("qwen4_ggml_dp4a_kernels_v2", out_dir / "qwen4_dp4a.ptx")
    _copy_latest_ptx("qwen4_ops_kernels", out_dir / "qwen4_ops.ptx")
    _copy_latest_ptx("qwen4_fused_arch_sm86_v2", out_dir / "qwen4_fused_arch.ptx")
    _copy_latest_ptx("qwen4_fused_moe_w4_v3", out_dir / "qwen4_fused_moe.ptx")
    _copy_latest_ptx("qwen4_fused_native_wave10_v5", out_dir / "qwen4_wave10.ptx")
    _copy_latest_ptx("qwen4_qsa_fast_int4_v1", out_dir / "qwen4_qsa_fast.ptx")

    aux_ptx = cuda_runtime.get_nvrtc().compile_to_ptx(
        cuda_runtime.BF16_PREAMBLE + "\n" + _QWEN4_AUX_CUDA_SRC, name="qwen4_aux.cu"
    )
    (out_dir / "qwen4_aux.ptx").write_bytes(aux_ptx)
    print(f"[export_rust_qwen4] Exported all 7 PTX modules to {out_dir}")

    # 2. Export backbone.bin + manifest.txt (including 128K RoPE + IQ LUTs + Q5_K LM head)
    iq2s_lut, iq3xxs_lut, iq3s_lut = q_dp4a._get_iq_dp4a_luts(eng.device)
    inv_freq = 1.0 / (eng.rope_theta ** (torch.arange(0, eng.rope_dim, 2, dtype=torch.float32) / float(eng.rope_dim)))
    freqs = torch.outer(torch.arange(args.max_ctx, dtype=torch.float32), inv_freq)
    rope_cos_128k = torch.cos(freqs).contiguous()
    rope_sin_128k = torch.sin(freqs).contiguous()

    bp = _BinaryPacker(out_dir / "backbone.bin")
    bp.add("lut.iq2_s", iq2s_lut)
    bp.add("lut.iq3_xxs", iq3xxs_lut)
    bp.add("lut.iq3_s", iq3s_lut)
    bp.add("rope_cos", rope_cos_128k)
    bp.add("rope_sin", rope_sin_128k)
    bp.add("output_hc_norm", eng.output_hc_norm_bf16)
    bp.add("output_hc_down.q4", eng.output_hc_down_w4[0])
    bp.add("output_hc_down.sc", eng.output_hc_down_w4[1])
    bp.add("output_hc_up.q4", eng.output_hc_up_w4[0])
    bp.add("output_hc_up.sc", eng.output_hc_up_w4[1])
    bp.add("lm_head", eng._lm_head.data, tid=eng._lm_head.ggml_type_id)

    for il in range(eng.n_layers):
        p = f"l{il}"
        lw = eng.loader.layers[il]
        bb = lw.backbone
        bp.add(f"{p}.hc_attn_norm", eng.hc_attn_norm_bf16[il])
        bp.add(f"{p}.hc_attn_down.q4", eng._w4_hc[(il, "hc_attn_down_inject.weight")][0])
        bp.add(f"{p}.hc_attn_down.sc", eng._w4_hc[(il, "hc_attn_down_inject.weight")][1])
        bp.add(f"{p}.hc_attn_up.q4", eng._w4_hc[(il, "hc_attn_up.weight")][0])
        bp.add(f"{p}.hc_attn_up.sc", eng._w4_hc[(il, "hc_attn_up.weight")][1])
        bp.add(f"{p}.hc_ffn_norm", eng.hc_ffn_norm_bf16[il])
        bp.add(f"{p}.hc_ffn_down.q4", eng._w4_hc[(il, "hc_ffn_down_inject.weight")][0])
        bp.add(f"{p}.hc_ffn_down.sc", eng._w4_hc[(il, "hc_ffn_down_inject.weight")][1])
        bp.add(f"{p}.hc_ffn_up.q4", eng._w4_hc[(il, "hc_ffn_up.weight")][0])
        bp.add(f"{p}.hc_ffn_up.sc", eng._w4_hc[(il, "hc_ffn_up.weight")][1])

        if lw.kind == "DeltaNet":
            bp.add(f"{p}.attn_qkv_gate", bb["attn_qkv_gate.weight"].data, tid=bb["attn_qkv_gate.weight"].ggml_type_id)
            bp.add(f"{p}.ssm_beta_alpha", bb["ssm_beta_alpha.weight"].data.float())
            bp.add(f"{p}.ssm_dt_bias", bb["ssm_dt.bias"].data.float())
            bp.add(f"{p}.ssm_a", bb["ssm_a"].data.float())
            bp.add(f"{p}.ssm_conv_w", eng.ssm_conv_w_f32[il])
            bp.add(f"{p}.ssm_norm", bb["ssm_norm.weight"].data.float())
            bp.add(f"{p}.ssm_out", bb["ssm_out.weight"].data, tid=bb["ssm_out.weight"].ggml_type_id)
        else:
            bp.add(f"{p}.idx_k_proj", bb["indexer.k_proj.weight"].data, tid=bb["indexer.k_proj.weight"].ggml_type_id)
            bp.add(f"{p}.idx_q_proj", bb["indexer.q_proj.weight"].data, tid=bb["indexer.q_proj.weight"].ggml_type_id)
            bp.add(f"{p}.idx_k_norm", bb["indexer.k_norm.weight"].data.float())
            bp.add(f"{p}.idx_q_norm", bb["indexer.q_norm.weight"].data.float())
            bp.add(f"{p}.attn_q", bb["attn_q.weight"].data, tid=bb["attn_q.weight"].ggml_type_id)
            bp.add(f"{p}.attn_k", bb["attn_k.weight"].data, tid=bb["attn_k.weight"].ggml_type_id)
            bp.add(f"{p}.attn_v", bb["attn_v.weight"].data, tid=bb["attn_v.weight"].ggml_type_id)
            bp.add(f"{p}.attn_q_norm", bb["attn_q_norm.weight"].data.float())
            bp.add(f"{p}.attn_k_norm", bb["attn_k_norm.weight"].data.float())
            bp.add(f"{p}.attn_output", bb["attn_output.weight"].data, tid=bb["attn_output.weight"].ggml_type_id)

        bp.add(f"{p}.router_w_bf16", eng.router_w_bf16[il])
        bp.add(f"{p}.sh_gate_w", bb["ffn_gate_inp_shexp.weight"].data.float())
        bp.add(f"{p}.sh_gate_exp", bb["ffn_gate_shexp.weight"].data, tid=bb["ffn_gate_shexp.weight"].ggml_type_id)
        bp.add(f"{p}.sh_up_exp", bb["ffn_up_shexp.weight"].data, tid=bb["ffn_up_shexp.weight"].ggml_type_id)
        bp.add(f"{p}.sh_down_exp", bb["ffn_down_shexp.weight"].data, tid=bb["ffn_down_shexp.weight"].ggml_type_id)

        if il == 1 and 1 in eng.ple_layers:
            bp.add("l1.ple_key", bb["ple_key.weight"].data.float())
            bp.add("l1.ple_value", bb["ple_value.weight"].data.float())
            bp.add("l1.ple_norm_key", eng.ple_norm_key_bf16[1])
            bp.add("l1.ple_norm_query", eng.ple_norm_query_bf16[1])
            bp.add("l1.ple_norm_conv", eng.ple_norm_conv_bf16[1])
            bp.add("l1.ple_conv_w", eng.ple_conv_w_f32[1])

    bb_total = bp.close()
    manifest = [
        f"n_layers={eng.n_layers}",
        f"n_embd={eng.n_embd}",
        f"vocab_size={eng.vocab_size}",
        f"max_ctx={args.max_ctx}",
        f"cold_prune_tau={args.cold_prune_tau}",
        f"keep_exact_top=1",
        f"eps={eng.eps}",
    ]
    for name, off, nbytes, tid in bp.entries:
        manifest.append(f"tensor {name} {off} {nbytes} {tid}")
    (out_dir / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"[export_rust_qwen4] Wrote backbone.bin ({bb_total / (1024**3):.3f} GiB, {len(bp.entries)} tensors)")

    # 3. Export Zipfian-sorted routed experts (experts_zipf.bin + experts_manifest.txt)
    freqs_path = MULTIDOMAIN_FREQS_PT if MULTIDOMAIN_FREQS_PT.is_file() else FALLBACK_FREQS_PT
    freqs = torch.load(str(freqs_path), map_location="cpu", weights_only=True)
    exp_lines = []
    triple_bytes_ref = 0
    with open(out_dir / "experts_zipf.bin", "wb") as ef:
        for il in range(eng.n_layers):
            exps = eng.loader.layers[il].routed_experts
            ht_g = exps["ffn_gate_exps.weight"]
            ht_u = exps["ffn_up_exps.weight"]
            ht_d = exps["ffn_down_exps.weight"]
            order = torch.argsort(freqs[il].float(), descending=True).tolist()
            g_stride = int(ht_g.expert_stride_bytes)
            u_stride = int(ht_u.expert_stride_bytes)
            d_stride = int(ht_d.expert_stride_bytes)
            triple_bytes_ref = g_stride + u_stride + d_stride

            exp_lines.append(f"l{il}.gate_tid={ht_g.ggml_type_id}")
            exp_lines.append(f"l{il}.down_tid={ht_d.ggml_type_id}")
            exp_lines.append(f"l{il}.gate_stride={g_stride}")
            exp_lines.append(f"l{il}.up_stride={u_stride}")
            exp_lines.append(f"l{il}.down_stride={d_stride}")
            exp_lines.append(f"l{il}.zipf_order={','.join(str(x) for x in order)}")

            for eid in order:
                ef.write(ht_g.get_expert_cpu_bytes(eid))
                ef.write(ht_u.get_expert_cpu_bytes(eid))
                ef.write(ht_d.get_expert_cpu_bytes(eid))

    exp_lines.insert(0, f"bytes_per_expert_triple={triple_bytes_ref}")
    (out_dir / "experts_manifest.txt").write_text("\n".join(exp_lines) + "\n", encoding="utf-8")
    print(f"[export_rust_qwen4] Wrote experts_zipf.bin + experts_manifest.txt (Zipfian hot-first!)")
    print(f"[export_rust_qwen4] DONE! Ready for rust_polyinfer.exe --model qwen4 --vram-budget-gb 7.50 --max-ctx 131072 --sweep")


if __name__ == "__main__":
    main()
