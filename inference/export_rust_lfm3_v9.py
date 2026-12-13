"""100% CPU-Only (0 VRAM!) Exporter for Pure Rust LFM3-1.7B `--v9-conv-sparse`.

Reads the already-exported `E:\\models\\lfm3_rust_bin\\weights.bin` + `manifest.txt` + `v9_calib.json`
strictly on CPU (zero CUDA init, 0 MB VRAM!) and writes:
  1. `E:\\models\\lfm3_rust_bin\\lfm3_v9_conv_sparse.ptx`
     (verified PTX containing `fused_conv_inproj_shortconv_l7_sparse_w4a16_kernel`,
     `ktransposed_sparse_w2_stage1_kernel`, `ktransposed_sparse_w2_sandwich_epilogue_kernel`,
     and `zero_int32_kernel` — all 4 are also already inside `lfm3_megakernels.ptx`!)
  2. `E:\\models\\lfm3_rust_bin\\v9_conv_sparse.bin`
     (256-byte-aligned raw binary blob of the 13 K-transposed `l{i}.out_proj_t.{qw,sc,zr}` INT4
     group-128 weights, ~28.9 MB total!)
  3. `E:\\models\\lfm3_rust_bin\\v9_manifest.txt`
     (line-based manifest matching `manifest.txt` format: `conv_keep_frac`, `conv_layers`,
     `layer_conv_thresh`, `tensor l{i}.out_proj_t.{qw,sc,zr} <offset> <nbytes>`, plus exact
     kernel signatures & grid/block dims for `rust_polyinfer/src/lfm3.rs`!)

CLI (100% CPU, 0 VRAM):
  C:\\Python313\\python.exe -B E:\\polynomial-for-AI\\inference\\export_rust_lfm3_v9.py
"""

from __future__ import annotations

import argparse
import json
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

from quant_factor import dequant_int4_group128, pack_w2_transposed_int4

DEFAULT_BIN_DIR = Path(r"E:\models\lfm3_rust_bin")
ALIGN = 256

REQUIRED_PTX_ENTRIES = (
    "zero_int32_kernel",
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


def _load_v9_conv_calib(calib_path: Path) -> Tuple[float, List[float]]:
    data = json.loads(calib_path.read_text(encoding="utf-8"))
    winners = data.get("winners", {})
    if "alien_v9_lfm3_conv_sparse" in winners:
        entry = winners["alien_v9_lfm3_conv_sparse"]
    else:
        entry = data.get("recommended", {})
    keep_frac = float(entry.get("conv_keep_frac", 0.50))
    thresh_list = [float(x) for x in entry["layer_conv_thresh"]]
    assert len(thresh_list) == 24, f"Expected 24 layer_conv_thresh values, got {len(thresh_list)}"
    return keep_frac, thresh_list


def _verify_and_export_ptx(bin_dir: Path) -> Path:
    src_ptx = bin_dir / "lfm3_megakernels.ptx"
    if not src_ptx.is_file():
        raise FileNotFoundError(f"Expected compiled PTX at {src_ptx}")
    text = src_ptx.read_text(encoding="utf-8", errors="ignore")
    missing = [sym for sym in REQUIRED_PTX_ENTRIES if f".visible .entry {sym}(" not in text]
    if missing:
        raise RuntimeError(f"PTX {src_ptx} is missing required v9 symbols: {missing}")
    dst_ptx = bin_dir / "lfm3_v9_conv_sparse.ptx"
    shutil.copy2(src_ptx, dst_ptx)
    return dst_ptx


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU-only (0 VRAM) LFM3 v9 conv-sparse exporter for Rust")
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR)
    args = ap.parse_args()

    bin_dir: Path = args.bin_dir
    manifest_path = bin_dir / "manifest.txt"
    weights_path = bin_dir / "weights.bin"
    calib_path = bin_dir / "v9_calib.json"

    for p in (manifest_path, weights_path, calib_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    # 1. Verify & copy PTX (CPU only, 0 VRAM)
    ptx_dst = _verify_and_export_ptx(bin_dir)
    print(f"[export_rust_lfm3_v9] Verified & copied PTX -> {ptx_dst} ({ptx_dst.stat().st_size:,} bytes)")

    # 2. Parse manifest & v9_calib.json
    cfg, tensors = _parse_manifest(manifest_path)
    hidden_size = int(cfg["hidden_size"])
    assert hidden_size == 2048, f"Expected hidden_size=2048, got {hidden_size}"
    layer_types = [t.strip() for t in cfg["layer_types"].split(",")]
    conv_layers = [i for i, lt in enumerate(layer_types) if lt == "conv"]
    assert len(conv_layers) == 13, f"Expected 13 conv layers, got {len(conv_layers)}"

    conv_keep_frac, layer_conv_thresh = _load_v9_conv_calib(calib_path)

    # 3. Transpose & pack all 13 conv out_proj -> out_proj_t strictly on CPU!
    out_bin = bin_dir / "v9_conv_sparse.bin"
    packer = _BinaryPacker(out_bin)
    min_cos = 1.0

    with open(weights_path, "rb") as fp:
        for l_idx in conv_layers:
            qw_off, qw_nb = tensors[f"l{l_idx}.out_proj.qw"]
            sc_off, sc_nb = tensors[f"l{l_idx}.out_proj.sc"]
            zr_off, zr_nb = tensors[f"l{l_idx}.out_proj.zr"]

            qw = _read_tensor_cpu(fp, qw_off, qw_nb, (hidden_size, hidden_size // 8), torch.int32)
            sc = _read_tensor_cpu(fp, sc_off, sc_nb, (hidden_size, hidden_size // 128), torch.bfloat16)
            zr = _read_tensor_cpu(fp, zr_off, zr_nb, (hidden_size, hidden_size // 128), torch.bfloat16)

            w_bf16 = dequant_int4_group128(qw, sc, zr, group_size=128, out_dtype=torch.bfloat16)
            t_qw, t_sc, t_zr = pack_w2_transposed_int4(w_bf16, group_size=128)

            # Verify transposed repack fidelity on CPU
            w_t_check = dequant_int4_group128(t_qw, t_sc, t_zr, group_size=128, out_dtype=torch.float32)
            cos = float(
                F.cosine_similarity(
                    w_t_check.reshape(1, -1), w_bf16.t().contiguous().float().reshape(1, -1)
                ).item()
            )
            min_cos = min(min_cos, cos)

            packer.add(f"l{l_idx}.out_proj_t.qw", t_qw)
            packer.add(f"l{l_idx}.out_proj_t.sc", t_sc)
            packer.add(f"l{l_idx}.out_proj_t.zr", t_zr)

    total_bytes = packer.close()
    print(
        f"[export_rust_lfm3_v9] Packed {len(conv_layers)} conv layers ({len(packer.entries)} tensors) -> "
        f"{out_bin} ({total_bytes / (1024**2):.2f} MiB, min_repack_cos={min_cos:.6f})"
    )

    # 4. Write v9_manifest.txt with exact Rust launch signatures & tensor offsets
    manifest_lines = [
        "# LFM3-1.7B v9 Calibrated Conv-Sparse Sidecar Manifest (for rust_polyinfer/src/lfm3.rs --v9-conv-sparse)",
        "#",
        "# All 4 kernels are present in BOTH `lfm3_megakernels.ptx` and `lfm3_v9_conv_sparse.ptx`:",
        "#",
        "# Step 1 (Replaces `fused_conv_inproj_shortconv_l7_w4a16_kernel` on all 13 conv layers):",
        "#   Kernel: `fused_conv_inproj_shortconv_l7_sparse_w4a16_kernel`",
        "#   Grid: (84, 1, 1), Block: (256, 1, 1)",
        "#   Args (11): (x_norm: *bf16 [2048], in_proj_qw: *i32 [6144,256], in_proj_sc: *bf16 [6144,16],",
        "#               in_proj_zr: *bf16 [6144,16], conv_state: *bf16 [2048,7], conv_weight: *bf16 [2048,7],",
        "#               active_ids: *i32 [7680], active_vals: *f32 [7680], active_count: *i32 [1],",
        "#               D: i32 (2048), conv_thresh: f32 (layer_conv_thresh[layer_idx]))",
        "#   Note: `active_count[0]` MUST be 0 before launch (either call `zero_int32_kernel` grid=(1,) block=(1,)",
        "#         or rely on previous layer's `ktransposed_sparse_w2_sandwich_epilogue_kernel(..., self_reset_count=1)`!).",
        "#",
        "# Step 2A (Replaces `int4_gemv_bf16` for `conv.out_proj` on all 13 conv layers):",
        "#   Kernel: `ktransposed_sparse_w2_stage1_kernel`",
        "#   Grid: (8, 14, 1), Block: (256, 1, 1)",
        "#   Args (7): (active_ids: *i32, active_vals: *f32, active_count: *i32,",
        "#              out_proj_t_qw: *i32 [2048,256], out_proj_t_sc: *bf16 [2048,16],",
        "#              out_proj_t_zr: *bf16 [2048,16], partial_out: *f32 [14,2048])",
        "#",
        "# Step 2B (Fused post-op Sandwich RMSNorm + Residual + Pre-FFN Norm + self_reset_count=1!):",
        "#   Kernel: `ktransposed_sparse_w2_sandwich_epilogue_kernel`",
        "#   Grid: (1, 1, 1), Block: (256, 1, 1)",
        "#   Args (10): (partial_out: *f32 [14,2048], residual_h: *bf16 [2048], post_op_norm_w: *bf16 [2048],",
        "#               next_norm_w: *bf16 [2048] (ffn_norm or 0), out_h: *bf16 [2048],",
        "#               x_next_norm_out: *bf16 [2048] (or 0), active_count: *i32 [1],",
        "#               n_splits: i32 (14), eps: f32 (1e-5), self_reset_count: i32 (1))",
        "#",
        f"conv_keep_frac={conv_keep_frac}",
        f"hidden_size={hidden_size}",
        f"conv_layers={','.join(str(i) for i in conv_layers)}",
        f"layer_conv_thresh={','.join(f'{v:.6f}' for v in layer_conv_thresh)}",
    ]
    for name, off, nb in packer.entries:
        manifest_lines.append(f"tensor {name} {off} {nb}")

    out_manifest = bin_dir / "v9_manifest.txt"
    out_manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"[export_rust_lfm3_v9] Wrote manifest -> {out_manifest}")
    print("EXPORT_RUST_LFM3_V9_OK")


if __name__ == "__main__":
    main()
