"""100% CPU-Only Exporter for Qwen4-35B-A3B C2F-128 LM Head (`c2f_lm_head_r128.pt` + `qwen4_c2f.ptx`)
into `E:\\models\\qwen4_rust_bin\\` WITHOUT touching `backbone.bin` or `experts_zipf.bin`!

0 MB VRAM, 0 MB Pinned RAM, runs in ~1 second.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import List, Tuple

os.environ["TMP"] = r"E:\tmp"
os.environ["TEMP"] = r"E:\tmp"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import torch

_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_C2F_PT = Path(r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt")
DEFAULT_OUT_DIR = Path(r"E:\models\qwen4_rust_bin")
ALIGN = 256


class _Packer:
    def __init__(self, path: Path) -> None:
        self.fp = open(path, "wb")
        self.offset = 0
        self.entries: List[Tuple[str, int, int]] = []

    def add(self, name: str, t: torch.Tensor) -> None:
        pad = (ALIGN - (self.offset % ALIGN)) % ALIGN
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad
        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        self.fp.write(raw)
        self.entries.append((name, self.offset, len(raw)))
        self.offset += len(raw)

    def close(self) -> int:
        self.fp.close()
        return self.offset


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Qwen4 C2F-128 LM head for rust_polyinfer.exe --model qwen4 --c2f")
    parser.add_argument("--c2f-pt", type=Path, default=DEFAULT_C2F_PT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stage1-per-block", type=int, default=2, choices=[2, 4])
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy latest qwen4_c2f_lm_head_v2_*.ptx
    cache_dir = _THIS_DIR / ".ptx_cache"
    cands = sorted(cache_dir.glob("qwen4_c2f_lm_head_v2_*.ptx"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No qwen4_c2f_lm_head_v2_*.ptx found in {cache_dir}")
    ptx_dst = out_dir / "qwen4_c2f.ptx"
    shutil.copy2(cands[0], ptx_dst)
    print(f"[export_rust_qwen4_c2f] Copied {cands[0].name} -> {ptx_dst} ({ptx_dst.stat().st_size:,} bytes)")

    # 2. Load C2F .pt on CPU and pack into c2f_lm_head.bin + c2f_manifest.txt
    if not args.c2f_pt.is_file():
        raise FileNotFoundError(f"C2F artifact not found: {args.c2f_pt}")
    p = torch.load(str(args.c2f_pt), map_location="cpu", weights_only=True)
    V_64 = p["V_64"].to(torch.float16).contiguous()
    U_qweight = p["U_qweight"].to(torch.int32).contiguous()
    U_scales = p["U_scales"].to(torch.float16).contiguous()
    U_zeros = p["U_zeros"].to(torch.float16).contiguous()
    perm_ids = p["perm_ids"].to(torch.int32).contiguous()
    hot_ids = p["hot_ids"].to(torch.int32).contiguous()

    rank = int(V_64.shape[0])
    K = int(V_64.shape[1])
    V = int(U_qweight.shape[0])
    n_hot = int(hot_ids.numel())

    packer = _Packer(out_dir / "c2f_lm_head.bin")
    packer.add("V_64", V_64)
    packer.add("U_qweight", U_qweight)
    packer.add("U_scales", U_scales)
    packer.add("U_zeros", U_zeros)
    packer.add("perm_ids", perm_ids)
    packer.add("hot_ids", hot_ids)
    total = packer.close()

    lines = [
        f"vocab_size={V}",
        f"rank={rank}",
        f"k_dim={K}",
        f"n_hot={n_hot}",
        f"stage1_per_block={args.stage1_per_block}",
    ]
    for name, off, nbytes in packer.entries:
        lines.append(f"tensor {name} {off} {nbytes}")
    (out_dir / "c2f_manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[export_rust_qwen4_c2f] Wrote c2f_lm_head.bin ({total / (1024**2):.2f} MiB, "
        f"V={V}, rank={rank}, K={K}, n_hot={n_hot}, s1={args.stage1_per_block})"
    )


if __name__ == "__main__":
    main()
