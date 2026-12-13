"""100% CPU-Only Exporter for Qwen4-35B-A3B Wave 17 `W2_G128` Cold Experts
(`qwen4_cold_w2.ptx` + `qwen4_w2_dispatch.ptx` + `w2_cold_manifest.txt`)
into `E:\\models\\qwen4_rust_bin\\` WITHOUT duplicating the 2.988 GiB `cold_experts_w2.bin`!

0 MB VRAM, 0 MB Pinned RAM, runs in < 1 second.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ["TMP"] = r"E:\tmp"
os.environ["TEMP"] = r"E:\tmp"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = Path(__file__).resolve().parent
_INF_DIR = _THIS_DIR.parent / "inference"
for p in (str(_THIS_DIR), str(_INF_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cuda_runtime
from quant_cold_experts_w2 import DEFAULT_OUT_BIN, EXPERT_PROJS, load_cold_experts_w2_header

DEFAULT_OUT_DIR = Path(r"E:\models\qwen4_rust_bin")

_W2_DISPATCH_CUDA_SRC = r"""
// 1-warp (< 0.5 us) zero-sync partition of topk_ids[0..k_active-1] into Native vs W2_G128 lists!
extern "C" __global__ void moe_split_native_w2_kernel(
    const int* __restrict__ topk_ids,           // [top_k] int32
    const int* __restrict__ d_k_active,         // [1] int32 (nullable -> top_k)
    const unsigned char* __restrict__ is_w2,    // [256] uint8 (1=W2_G128 in VRAM, 0=Native)
    const long long* __restrict__ nat_tbl_g,
    const long long* __restrict__ nat_tbl_u,
    const long long* __restrict__ nat_tbl_d,
    const long long* __restrict__ w2_tbl_g,
    const long long* __restrict__ w2_tbl_u,
    const long long* __restrict__ w2_tbl_d,
    long long* __restrict__ out_nat_g,
    long long* __restrict__ out_nat_u,
    long long* __restrict__ out_nat_d,
    int* __restrict__ out_nat_slot,
    int* __restrict__ d_n_nat,
    long long* __restrict__ out_w2_g,
    long long* __restrict__ out_w2_u,
    long long* __restrict__ out_w2_d,
    int* __restrict__ out_w2_slot,
    int* __restrict__ d_n_w2,
    int* __restrict__ d_w2_hits_accum,          // nullable [1] int32
    int top_k
) {
    if (threadIdx.x != 0) return;
    int k_act = (d_k_active != 0) ? d_k_active[0] : top_k;
    if (k_act > top_k) k_act = top_k;
    int n_nat = 0;
    int n_w2 = 0;
    for (int k = 0; k < k_act; ++k) {
        int eid = topk_ids[k];
        if (is_w2[eid] != 0) {
            out_w2_g[n_w2] = w2_tbl_g[eid];
            out_w2_u[n_w2] = w2_tbl_u[eid];
            out_w2_d[n_w2] = w2_tbl_d[eid];
            out_w2_slot[n_w2] = k;
            n_w2++;
        } else {
            out_nat_g[n_nat] = nat_tbl_g[eid];
            out_nat_u[n_nat] = nat_tbl_u[eid];
            out_nat_d[n_nat] = nat_tbl_d[eid];
            out_nat_slot[n_nat] = k;
            n_nat++;
        }
    }
    d_n_nat[0] = n_nat;
    d_n_w2[0] = n_w2;
    if (d_w2_hits_accum != 0 && n_w2 > 0) {
        atomicAdd(d_w2_hits_accum, n_w2);
    }
}

// Scatter-merge nat_down[0..n_nat-1] and w2_down[0..n_w2-1] -> moe_down[slot, n_embd] (BF16, 128-bit uint4!)
// Grid: (n_embd / 256, top_k), Block: (32,) -> 8 BF16 (1 uint4) per thread!
extern "C" __global__ void moe_merge_native_w2_down_kernel(
    const uint4* __restrict__ nat_down,
    const int* __restrict__ nat_slot,
    const int* __restrict__ d_n_nat,
    const uint4* __restrict__ w2_down,
    const int* __restrict__ w2_slot,
    const int* __restrict__ d_n_w2,
    uint4* __restrict__ moe_down,
    int n_u4_per_row
) {
    const int idx = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_u4_per_row) return;

    int n_nat = __ldg(d_n_nat);
    if (idx < n_nat) {
        int dst_slot = __ldg(nat_slot + idx);
        moe_down[(long long)dst_slot * n_u4_per_row + col] = nat_down[(long long)idx * n_u4_per_row + col];
    }
    int n_w2 = __ldg(d_n_w2);
    if (idx < n_w2) {
        int dst_slot = __ldg(w2_slot + idx);
        moe_down[(long long)dst_slot * n_u4_per_row + col] = w2_down[(long long)idx * n_u4_per_row + col];
    }
}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Qwen4 W2_G128 Cold Experts PTX & flat manifest for rust_polyinfer")
    parser.add_argument("--w2-bin", type=Path, default=Path(DEFAULT_OUT_BIN))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy latest qwen4_cold_w2_sm86_v2_*.ptx (fallback v1 or compile on CPU via NVRTC)
    cache_dir = _THIS_DIR / ".ptx_cache"
    cands = sorted(cache_dir.glob("qwen4_cold_w2_sm86_v2_*.ptx"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        cands = sorted(cache_dir.glob("qwen4_cold_w2_sm86_v1_*.ptx"), key=lambda p: p.stat().st_mtime, reverse=True)
    ptx_w2_dst = out_dir / "qwen4_cold_w2.ptx"
    if cands:
        shutil.copy2(cands[0], ptx_w2_dst)
        print(f"[export_rust_qwen4_w2cold] Copied {cands[0].name} -> {ptx_w2_dst} ({ptx_w2_dst.stat().st_size:,} bytes)")
    else:
        from qwen4_cold_w2_kernels import _COLD_W2_CUDA_SRC
        ptx_bytes = cuda_runtime.get_nvrtc().compile_to_ptx(_COLD_W2_CUDA_SRC, "qwen4_cold_w2_sm86_v2.cu")
        ptx_w2_dst.write_bytes(ptx_bytes)
        print(f"[export_rust_qwen4_w2cold] Compiled -> {ptx_w2_dst} ({len(ptx_bytes):,} bytes)")

    # 2. Compile qwen4_w2_dispatch.ptx on CPU via NVRTC (0 MB VRAM!)
    ptx_disp_bytes = cuda_runtime.get_nvrtc().compile_to_ptx(_W2_DISPATCH_CUDA_SRC, "qwen4_w2_dispatch_sm86_v1.cu")
    ptx_disp_dst = out_dir / "qwen4_w2_dispatch.ptx"
    ptx_disp_dst.write_bytes(ptx_disp_bytes)
    print(f"[export_rust_qwen4_w2cold] Compiled -> {ptx_disp_dst} ({len(ptx_disp_bytes):,} bytes)")

    # 3. Parse cold_experts_w2.bin header (CPU-only, ~5 ms) -> flat w2_cold_manifest.txt
    if not args.w2_bin.is_file():
        raise FileNotFoundError(f"Missing W2 cold-expert bin: {args.w2_bin}")
    hdr, payload_base = load_cold_experts_w2_header(str(args.w2_bin))
    group_size = int(hdr["group_size"])
    n_layers = int(hdr["n_layers"])
    n_experts = int(hdr["n_experts"])
    start_rank = int(hdr["start_rank"])
    n_cold = int(hdr["n_cold"])
    cold_ids_by_layer = hdr["cold_ids_by_layer"]
    entry_map = {(int(e["layer"]), str(e["proj"])): e for e in hdr["entries"]}

    lines = [
        f"cfg w2_bin_path {args.w2_bin}",
        f"cfg group_size {group_size}",
        f"cfg n_layers {n_layers}",
        f"cfg n_experts {n_experts}",
        f"cfg start_rank {start_rank}",
        f"cfg n_cold {n_cold}",
        f"cfg payload_base {payload_base}",
    ]
    for il in range(n_layers):
        cids_csv = ",".join(str(int(x)) for x in cold_ids_by_layer[il])
        lines.append(f"cids {il} {cids_csv}")
        for proj in EXPERT_PROJS:
            e = entry_map[(il, proj)]
            off = payload_base + int(e["offset_bytes"])
            stride = int(e["w2_stride_bytes"])
            lines.append(f"entry {il} {proj} {off} {stride}")

    man_path = out_dir / "w2_cold_manifest.txt"
    man_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[export_rust_qwen4_w2cold] Wrote {man_path} "
        f"(group_size={group_size}, start_rank={start_rank}, n_cold={n_cold}, layers={n_layers})"
    )


if __name__ == "__main__":
    main()
