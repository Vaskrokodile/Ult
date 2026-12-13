"""100% CPU-Only (0 VRAM!) Exporter for Pure Rust LFM3-1.7B `--w3-conv-inproj` (W3A16 Split-Plane G64).

Reads the already-exported interleaved `[B0, C0, x0, ...]` `l{i}.in_proj.{qw,sc,zr}` weights from
`E:\\models\\lfm3_rust_bin\\weights.bin` + `manifest.txt` strictly on CPU (0 MB VRAM, zero CUDA init!)
and quantizes the 10 inner/insensitive conv layers (`3, 5, 7, 9, 11, 13, 15, 17, 19, 21`, keeping
outer layers `0, 1, 23` in exact `W4A16`!) to `W3A16` Split-Plane Group-64 (`q_lo`, `q_hi`, `sc`, `zr`):
  1. `E:\\models\\lfm3_rust_bin\\lfm3_w3conv_sparse.ptx`
     (verified PTX containing `fused_conv_inproj_shortconv_l7_sparse_w3a16_kernel` — also already
     present inside `lfm3_megakernels.ptx`!)
  2. `E:\\models\\lfm3_rust_bin\\w3_conv_inproj.bin`
     (256-byte-aligned raw binary blob of the 10 inner `l{i}.in_proj_w3.{q_lo,q_hi,sc,zr}` tensors,
     ~52.50 MiB total!)
  3. `E:\\models\\lfm3_rust_bin\\w3_conv_manifest.txt`
     (line-based manifest matching `manifest.txt` + `v9_manifest.txt`, including exact kernel
     signature & grid/block dims for `rust_polyinfer/src/lfm3.rs`!)

CLI (100% CPU, 0 VRAM):
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\inference\\export_rust_lfm3_w3conv.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn.functional as F

from quant_factor import (
    dequant_int4_group128,
    dequant_w3_splitplane_g64,
    pack_w3_splitplane_g64,
)

DEFAULT_BIN_DIR = Path(r"E:\models\lfm3_rust_bin")
ALIGN = 256
W3_GROUP_SIZE = 64
W3_INNER_CONV_LAYERS = (3, 5, 7, 9, 11, 13, 15, 17, 19, 21)
W4_KEEP_CONV_LAYERS = (0, 1, 23)

REQUIRED_PTX_ENTRIES = (
    "zero_int32_kernel",
    "fused_conv_inproj_shortconv_l7_sparse_w3a16_kernel",
    "fused_conv_inproj_shortconv_l7_sparse_w4a16_kernel",
    "ktransposed_sparse_w2_stage1_kernel",
    "ktransposed_sparse_w2_sandwich_epilogue_kernel",
)


class _BinaryPacker:
    """Streams tensors into a single 256-byte-aligned binary file and records (name, offset, nbytes)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fp = open(path, "wb")
        self.offset = 0
        self.entries: List[Tuple[str, int, int]] = []

    def add(self, name: str, t: torch.Tensor) -> None:
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad
        t_cpu = t.detach().contiguous().cpu()
        raw = t_cpu.view(torch.uint8).numpy().tobytes()
        nbytes = len(raw)
        self.fp.write(raw)
        self.entries.append((name, self.offset, nbytes))
        self.offset += nbytes

    def close(self) -> int:
        self.fp.close()
        return self.offset


def _parse_manifest(manifest_path: Path) -> Tuple[Dict[str, str], Dict[str, Tuple[int, int]]]:
    cfg: Dict[str, str] = {}
    tensors: Dict[str, Tuple[int, int]] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("tensor "):
            _, name, off_s, nb_s = s.split()
            tensors[name] = (int(off_s), int(nb_s))
        elif "=" in s:
            k, v = s.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg, tensors


def _read_tensor_cpu(
    fp,
    offset: int,
    nbytes: int,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    fp.seek(offset)
    buf = fp.read(nbytes)
    assert len(buf) == nbytes, f"Short read at offset={offset}: got {len(buf)} != {nbytes}"
    arr = np.frombuffer(buf, dtype=np.uint8).copy()
    return torch.from_numpy(arr).view(dtype).reshape(shape)


def _verify_and_export_ptx(bin_dir: Path) -> Path:
    src_ptx = bin_dir / "lfm3_megakernels.ptx"
    if not src_ptx.is_file():
        raise FileNotFoundError(f"Expected compiled PTX at {src_ptx}")
    text = src_ptx.read_text(encoding="utf-8", errors="ignore")
    missing = [sym for sym in REQUIRED_PTX_ENTRIES if f".visible .entry {sym}(" not in text]
    if missing:
        raise RuntimeError(f"PTX {src_ptx} is missing required W3 conv-sparse symbols: {missing}")
    dst_ptx = bin_dir / "lfm3_w3conv_sparse.ptx"
    shutil.copy2(src_ptx, dst_ptx)
    return dst_ptx


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU-only (0 VRAM) LFM3 W3A16 inner conv.in_proj exporter for Rust")
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR)
    args = ap.parse_args()

    bin_dir: Path = args.bin_dir
    manifest_path = bin_dir / "manifest.txt"
    weights_path = bin_dir / "weights.bin"

    for p in (manifest_path, weights_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    # 1. Verify & copy PTX (CPU only, 0 VRAM)
    ptx_dst = _verify_and_export_ptx(bin_dir)
    print(f"[export_rust_lfm3_w3conv] Verified & copied PTX -> {ptx_dst} ({ptx_dst.stat().st_size:,} bytes)")

    # 2. Parse manifest
    cfg, tensors = _parse_manifest(manifest_path)
    hidden_size = int(cfg["hidden_size"])
    assert hidden_size == 2048, f"Expected hidden_size=2048, got {hidden_size}"
    in_proj_rows = hidden_size * 3  # 6144 (already interleaved [B0, C0, x0, ...] in weights.bin!)
    layer_types = [t.strip() for t in cfg["layer_types"].split(",")]

    for l_idx in W3_INNER_CONV_LAYERS:
        assert layer_types[l_idx] == "conv", f"Layer {l_idx} is {layer_types[l_idx]}, expected conv"

    # 3. Repack 10 inner conv.in_proj layers to W3A16 Split-Plane G64 strictly on CPU!
    out_bin = bin_dir / "w3_conv_inproj.bin"
    packer = _BinaryPacker(out_bin)
    min_cos = 1.0

    with open(weights_path, "rb") as fp:
        for l_idx in W3_INNER_CONV_LAYERS:
            qw_off, qw_nb = tensors[f"l{l_idx}.in_proj.qw"]
            sc_off, sc_nb = tensors[f"l{l_idx}.in_proj.sc"]
            zr_off, zr_nb = tensors[f"l{l_idx}.in_proj.zr"]

            qw = _read_tensor_cpu(fp, qw_off, qw_nb, (in_proj_rows, hidden_size // 8), torch.int32)
            sc = _read_tensor_cpu(fp, sc_off, sc_nb, (in_proj_rows, hidden_size // 128), torch.bfloat16)
            zr = _read_tensor_cpu(fp, zr_off, zr_nb, (in_proj_rows, hidden_size // 128), torch.bfloat16)

            # weights.bin already stores interleaved [B0, C0, x0, ...]; pack directly with G64 split-plane!
            w_bcx_bf16 = dequant_int4_group128(qw, sc, zr, group_size=128, out_dtype=torch.bfloat16)
            q_lo, q_hi, w3_sc, w3_zr = pack_w3_splitplane_g64(w_bcx_bf16, group_size=W3_GROUP_SIZE)

            # Verify W3A16 quantization fidelity on CPU
            w_check = dequant_w3_splitplane_g64(q_lo, q_hi, w3_sc, w3_zr, group_size=W3_GROUP_SIZE, out_dtype=torch.float32)
            cos = float(
                F.cosine_similarity(
                    w_check.reshape(1, -1), w_bcx_bf16.float().reshape(1, -1)
                ).item()
            )
            min_cos = min(min_cos, cos)

            packer.add(f"l{l_idx}.in_proj_w3.q_lo", q_lo)
            packer.add(f"l{l_idx}.in_proj_w3.q_hi", q_hi)
            packer.add(f"l{l_idx}.in_proj_w3.sc", w3_sc)
            packer.add(f"l{l_idx}.in_proj_w3.zr", w3_zr)

    total_bytes = packer.close()
    print(
        f"[export_rust_lfm3_w3conv] Packed {len(W3_INNER_CONV_LAYERS)} inner conv layers "
        f"({len(packer.entries)} tensors) -> {out_bin} ({total_bytes / (1024**2):.2f} MiB, "
        f"min_w3_cos={min_cos:.6f})"
    )

    # 4. Write w3_conv_manifest.txt with exact Rust kernel signatures & grid/block dims
    manifest_lines = [
        "# LFM3-1.7B W3A16 Split-Plane G64 Inner Conv in_proj Sidecar Manifest (for rust_polyinfer/src/lfm3.rs)",
        "#",
        "# Kernel `fused_conv_inproj_shortconv_l7_sparse_w3a16_kernel` is present in BOTH",
        "# `lfm3_megakernels.ptx` and `lfm3_w3conv_sparse.ptx`!",
        "#",
        "# On inner conv layers (3,5,7,9,11,13,15,17,19,21), replace Step 1 W4A16 call with:",
        "#   Kernel: `fused_conv_inproj_shortconv_l7_sparse_w3a16_kernel`",
        "#   Grid: (84, 1, 1), Block: (256, 1, 1)",
        "#   Args (12): (x_norm: *bf16 [2048],",
        "#               q_lo_bcx: *i32 [6144,128], q_hi_bcx: *i32 [6144,64],",
        "#               scales_bcx: *bf16 [6144,32], zeros_bcx: *bf16 [6144,32],",
        "#               conv_state: *bf16 [2048,7], conv_weight: *bf16 [2048,7],",
        "#               active_ids: *i32 [7680], active_vals: *f32 [7680], active_count: *i32 [1],",
        "#               D: i32 (2048), conv_thresh: f32 (layer_conv_thresh[layer_idx]))",
        "#   Note: Keep outer conv layers (0, 1, 23) on `fused_conv_inproj_shortconv_l7_sparse_w4a16_kernel`!",
        "#   Note: `active_count[0]` MUST be 0 before launch (reset by previous layer's epilogue `self_reset_count=1`).",
        "#",
        f"group_size={W3_GROUP_SIZE}",
        f"hidden_size={hidden_size}",
        f"in_proj_rows={in_proj_rows}",
        f"w3_conv_layers={','.join(str(i) for i in W3_INNER_CONV_LAYERS)}",
        f"w4_conv_layers={','.join(str(i) for i in W4_KEEP_CONV_LAYERS)}",
    ]
    for name, off, nb in packer.entries:
        manifest_lines.append(f"tensor {name} {off} {nb}")

    out_manifest = bin_dir / "w3_conv_manifest.txt"
    out_manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"[export_rust_lfm3_w3conv] Wrote manifest -> {out_manifest}")
    print("EXPORT_RUST_LFM3_W3CONV_OK")


if __name__ == "__main__":
    main()
