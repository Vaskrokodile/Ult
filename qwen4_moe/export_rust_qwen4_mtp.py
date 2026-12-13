"""100% CPU-Only GGUF MMAP Exporter for Qwen4-35B-A3B Native `blk.40` MTP (`K=2, M=3`)
+ Coalesced M=4 MoE PTX (`qwen4_moe_m4.ptx`) + MTP Aux PTX (`qwen4_mtp_aux.ptx`).

Writes into `E:\\models\\qwen4_rust_bin\\` WITHOUT touching `backbone.bin` or `experts_zipf.bin`!
0 MB GPU VRAM, 0 MB Pinned Host RAM.
"""

from __future__ import annotations

import argparse
import mmap
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["TMP"] = r"E:\tmp"
os.environ["TEMP"] = r"E:\tmp"
os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = Path(__file__).resolve().parent
_INF_DIR = _THIS_DIR.parent / "inference"
for p in (str(_THIS_DIR), str(_INF_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gguf
import gguf.quants as gq
import numpy as np
import torch

import cuda_runtime
import ggml_gemv_kernels as q_dp4a
from gguf_loader import DEFAULT_MODEL_DIR, SHARD1_NAME

DEFAULT_OUT_DIR = Path(r"E:\models\qwen4_rust_bin")
ALIGN = 256

_QWEN4_MTP_AUX_SRC = r"""
// Fused nextn.enorm (on emb_in [2048] BF16) + nextn.hnorm (on h_in [4, 2048] BF16) -> eh_cat [4, 4096] BF16
// Grid: (4,), Block: (256,)
extern "C" __global__ void mtp_eh_norm_cat_kernel(
    const unsigned short* __restrict__ emb_in,   // [2048] BF16
    const unsigned short* __restrict__ h_in,     // [4, 2048] BF16
    const float* __restrict__ enorm_w,           // [2048] FP32
    const unsigned short* __restrict__ hnorm_w,  // [4, 2048] BF16
    unsigned short* __restrict__ eh_cat,         // [4, 4096] BF16
    int d,
    float eps
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float sm_e[8];
    __shared__ float sm_h[8];

    float se = 0.0f;
    float sh = 0.0f;
    long long h_off = (long long)c * d;
    for (int i = tid; i < d; i += 256) {
        float ev = bf16_to_f32(emb_in[i]);
        float hv = bf16_to_f32(h_in[h_off + i]);
        se = fmaf(ev, ev, se);
        sh = fmaf(hv, hv, sh);
    }
    se = warp_reduce_sum(se);
    sh = warp_reduce_sum(sh);
    if (lane == 0) { sm_e[warp] = se; sm_h[warp] = sh; }
    __syncthreads();
    if (warp == 0) {
        float ve = (lane < 8) ? sm_e[lane] : 0.0f;
        float vh = (lane < 8) ? sm_h[lane] : 0.0f;
        ve = warp_reduce_sum(ve);
        vh = warp_reduce_sum(vh);
        if (lane == 0) {
            sm_e[0] = rsqrtf(ve / (float)d + eps);
            sm_h[0] = rsqrtf(vh / (float)d + eps);
        }
    }
    __syncthreads();
    float inv_e = sm_e[0];
    float inv_h = sm_h[0];
    long long cat_off = (long long)c * (2 * d);
    for (int i = tid; i < d; i += 256) {
        float en = bf16_to_f32(emb_in[i]) * inv_e * enorm_w[i];
        float hn = bf16_to_f32(h_in[h_off + i]) * inv_h * bf16_to_f32(hnorm_w[h_off + i]);
        eh_cat[cat_off + i] = f32_to_bf16(en);
        eh_cat[cat_off + d + i] = f32_to_bf16(hn);
    }
}

// Pad pruned cold-tail slots (k >= k_active) with ids[0] and weight=0.0f so moe_coalesce_m4 collapses them!
// Grid: (1,), Block: (32,)
extern "C" __global__ void pad_pruned_topk_slot_kernel(
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    const int* __restrict__ d_k_active,
    int top_k
) {
    int k = threadIdx.x;
    int ka = d_k_active[0];
    if (k < top_k && k >= ka) {
        topk_ids[k] = topk_ids[0];
        topk_weights[k] = 0.0f;
    }
}
"""


class _BinaryPacker:
    def __init__(self, path: Path) -> None:
        self.fp = open(path, "wb")
        self.offset = 0
        self.entries: List[Tuple[str, int, int, int]] = []

    def _align(self) -> None:
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad

    def add_tensor(self, name: str, t: torch.Tensor, tid: int = 0) -> None:
        self._align()
        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        self.fp.write(raw)
        self.entries.append((name, self.offset, len(raw), int(tid)))
        self.offset += len(raw)

    def add_mmap_slice(self, name: str, mm: mmap.mmap, file_off: int, n_bytes: int, tid: int = 0) -> None:
        self._align()
        chunk = 32 * 1024 * 1024
        pos = 0
        start_off = self.offset
        while pos < n_bytes:
            sz = min(chunk, n_bytes - pos)
            self.fp.write(memoryview(mm)[file_off + pos : file_off + pos + sz])
            pos += sz
        self.entries.append((name, start_off, n_bytes, int(tid)))
        self.offset += n_bytes

    def close(self) -> int:
        self.fp.close()
        return self.offset


def _read_u8(mm: mmap.mmap, t: Any) -> torch.Tensor:
    arr = np.frombuffer(mm, dtype=np.uint8, count=int(t.n_bytes), offset=int(t.data_offset)).copy()
    return torch.from_numpy(arr)


def _read_f32(mm: mmap.mmap, t: Any) -> torch.Tensor:
    ttype = t.tensor_type.name
    pt_shape = tuple(reversed(tuple(int(x) for x in t.shape)))
    u8 = _read_u8(mm, t)
    if ttype == "F32":
        return u8.view(torch.float32).reshape(pt_shape).contiguous()
    if ttype == "F16":
        return u8.view(torch.float16).reshape(pt_shape).float().contiguous()
    if ttype == "BF16":
        return u8.view(torch.bfloat16).reshape(pt_shape).float().contiguous()
    deq = gq.dequantize(u8.numpy(), t.tensor_type).astype(np.float32, copy=False)
    return torch.from_numpy(np.ascontiguousarray(deq)).reshape(pt_shape).contiguous()


def _dequant_q8_0_cpu(raw_u8: torch.Tensor, M: int, K: int) -> torch.Tensor:
    blks = raw_u8.view(M, K // 32, 34)
    d = blks[..., :2].contiguous().view(torch.float16).float()
    qs = blks[..., 2:].view(torch.int8).float()
    return (qs * d).reshape(M, K)


def _quantize_hc_to_w4_cpu(mm: mmap.mmap, t: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    K, M = int(t.shape[0]), int(t.shape[1])
    raw_u8 = _read_u8(mm, t)
    if t.tensor_type.name == "Q8_0":
        w_f32 = _dequant_q8_0_cpu(raw_u8, M, K)
    else:
        deq = gq.dequantize(raw_u8.numpy(), t.tensor_type).astype(np.float32, copy=False)
        w_f32 = torch.from_numpy(np.ascontiguousarray(deq)).reshape(M, K)
    return q_dp4a.quantize_w4_g32(w_f32)


def main() -> None:
    parser = argparse.ArgumentParser(description="100% CPU-only blk.40 MTP + Coalesced M=4 MoE exporter for rust_polyinfer.exe")
    parser.add_argument("--shard1-path", type=Path, default=Path(DEFAULT_MODEL_DIR) / SHARD1_NAME)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy coalesced M=4 MoE PTX + compile qwen4_mtp_aux.ptx on CPU via NVRTC
    cache_dir = _THIS_DIR / ".ptx_cache"
    m4_cands = sorted(cache_dir.glob("qwen4_moe_coalesced_m4_v3_seq_*.ptx"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not m4_cands:
        raise FileNotFoundError(f"No qwen4_moe_coalesced_m4_v3_seq_*.ptx found in {cache_dir}")
    shutil.copy2(m4_cands[0], out_dir / "qwen4_moe_m4.ptx")
    print(f"[export_rust_qwen4_mtp] Copied {m4_cands[0].name} -> qwen4_moe_m4.ptx")

    aux_ptx = cuda_runtime.get_nvrtc().compile_to_ptx(
        cuda_runtime.BF16_PREAMBLE + "\n" + _QWEN4_MTP_AUX_SRC, name="qwen4_mtp_aux.cu"
    )
    (out_dir / "qwen4_mtp_aux.ptx").write_bytes(aux_ptx)
    print(f"[export_rust_qwen4_mtp] Compiled qwen4_mtp_aux.ptx ({len(aux_ptx):,} bytes)")

    # 2. Open Shard 1 GGUF on CPU (0 MB VRAM, 0 MB Pinned RAM)
    reader = gguf.GGUFReader(str(args.shard1_path), "r")
    tensors: Dict[str, Any] = {t.name: t for t in reader.tensors}
    il = 40
    hc, n_embd, n_experts = 4, 2048, 256
    key = lambda suf: tensors[f"blk.{il}.{suf}"]

    with open(args.shard1_path, "rb") as fp:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            bp = _BinaryPacker(out_dir / "mtp_blk40.bin")
            bp.add_tensor("enorm", _read_f32(mm, key("nextn.enorm.weight")))
            bp.add_tensor("hnorm", _read_f32(mm, key("nextn.hnorm.weight")).to(torch.bfloat16).reshape(hc, n_embd).contiguous())
            t_eh = key("nextn.eh_proj.weight")
            bp.add_mmap_slice("eh_proj", mm, int(t_eh.data_offset), int(t_eh.n_bytes), tid=int(t_eh.tensor_type))

            # HC Attn, FFN, Head (all W4_G32!)
            for pfx, n_suf, dn_suf, up_suf in (
                ("hc_attn", "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight"),
                ("hc_ffn", "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight"),
                ("hc_head", "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight"),
            ):
                bp.add_tensor(f"{pfx}_norm", _read_f32(mm, key(n_suf)).to(torch.bfloat16).reshape(hc, n_embd).contiguous())
                q4, sc = _quantize_hc_to_w4_cpu(mm, key(dn_suf))
                bp.add_tensor(f"{pfx}_down.q4", q4)
                bp.add_tensor(f"{pfx}_down.sc", sc)
                q4, sc = _quantize_hc_to_w4_cpu(mm, key(up_suf))
                bp.add_tensor(f"{pfx}_up.q4", q4)
                bp.add_tensor(f"{pfx}_up.sc", sc)

            # QSA + Indexer
            for dst, suf in (
                ("idx_k_proj", "indexer.k_proj.weight"),
                ("idx_q_proj", "indexer.q_proj.weight"),
                ("attn_q", "attn_q.weight"),
                ("attn_k", "attn_k.weight"),
                ("attn_v", "attn_v.weight"),
                ("attn_output", "attn_output.weight"),
            ):
                t = key(suf)
                bp.add_mmap_slice(dst, mm, int(t.data_offset), int(t.n_bytes), tid=int(t.tensor_type))
            for dst, suf in (
                ("idx_k_norm", "indexer.k_norm.weight"),
                ("idx_q_norm", "indexer.q_norm.weight"),
                ("attn_q_norm", "attn_q_norm.weight"),
                ("attn_k_norm", "attn_k_norm.weight"),
            ):
                bp.add_tensor(dst, _read_f32(mm, key(suf)))

            # Router + Shared Expert
            bp.add_tensor("router_w_bf16", _read_f32(mm, key("ffn_gate_inp.weight")).to(torch.bfloat16).contiguous())
            bp.add_tensor("sh_gate_w", _read_f32(mm, key("ffn_gate_inp_shexp.weight")))
            for dst, suf in (
                ("sh_gate_exp", "ffn_gate_shexp.weight"),
                ("sh_up_exp", "ffn_up_shexp.weight"),
                ("sh_down_exp", "ffn_down_shexp.weight"),
            ):
                t = key(suf)
                bp.add_mmap_slice(dst, mm, int(t.data_offset), int(t.n_bytes), tid=int(t.tensor_type))

            bb_total = bp.close()
            lines = [f"n_experts={n_experts}"]
            for name, off, nbytes, tid in bp.entries:
                lines.append(f"tensor {name} {off} {nbytes} {tid}")
            (out_dir / "mtp_manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"[export_rust_qwen4_mtp] Wrote mtp_blk40.bin ({bb_total / (1024**2):.2f} MiB, {len(bp.entries)} tensors)")

            # 3. Stream blk.40 routed experts directly from mmap
            t_g, t_u, t_d = key("ffn_gate_exps.weight"), key("ffn_up_exps.weight"), key("ffn_down_exps.weight")
            g_stride = int(t_g.n_bytes) // n_experts
            u_stride = int(t_u.n_bytes) // n_experts
            d_stride = int(t_d.n_bytes) // n_experts
            g_base, u_base, d_base = int(t_g.data_offset), int(t_u.data_offset), int(t_d.data_offset)
            mv = memoryview(mm)
            with open(out_dir / "mtp_experts.bin", "wb") as ef:
                for eid in range(n_experts):
                    ef.write(mv[g_base + eid * g_stride : g_base + (eid + 1) * g_stride])
                    ef.write(mv[u_base + eid * u_stride : u_base + (eid + 1) * u_stride])
                    ef.write(mv[d_base + eid * d_stride : d_base + (eid + 1) * d_stride])
            mv.release()
            exp_lines = [
                f"gate_tid={int(t_g.tensor_type)}",
                f"down_tid={int(t_d.tensor_type)}",
                f"gate_stride={g_stride}",
                f"up_stride={u_stride}",
                f"down_stride={d_stride}",
            ]
            (out_dir / "mtp_experts_manifest.txt").write_text("\n".join(exp_lines) + "\n", encoding="utf-8")
            exp_mb = (out_dir / "mtp_experts.bin").stat().st_size / (1024 ** 2)
            print(f"[export_rust_qwen4_mtp] Wrote mtp_experts.bin ({exp_mb:.2f} MiB, gate_tid={int(t_g.tensor_type)}, down_tid={int(t_d.tensor_type)})")
        finally:
            mm.close()

    print(f"[export_rust_qwen4_mtp] DONE in {time.perf_counter() - t0:.1f}s (0 MB VRAM, 0 MB Pinned RAM)!")


if __name__ == "__main__":
    main()
