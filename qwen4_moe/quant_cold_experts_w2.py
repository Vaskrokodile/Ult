"""Moonshot #3: 100% CPU-Only (0 VRAM!) Cold-Expert Re-Quantizer (`UD-IQ2_S -> W2_G128 / W2_G64`).

Selects the `84` coldest Zipfian experts per layer (`3,360` experts across all 40 trunk layers)
from `E:\\models\\Qwen4-35B-A3B-UD-IQ2_S\\Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf` using
`expert_freqs_multidomain.pt`, re-quantizes ONLY those cold experts to ultra-compact symmetric
2-bit `W2_G128` (`2.125 bpw`, `0.797 MB/expert`) or `W2_G64` (`2.250 bpw`, `0.844 MB/expert`),
and writes a zero-copy binary cache to:
  `E:\\models\\Qwen4-35B-A3B-UD-IQ2_S\\cold_experts_w2.bin`

Binary format:
  - 8 bytes: magic `b"QW4CW201"`
  - 4 bytes: little-endian uint32 `header_len`
  - `header_len` bytes: UTF-8 JSON metadata (`group_size`, `n_layers`, `n_cold`, `cold_ids_by_layer`,
    `entries`: list of `{layer, proj, N_out, K, stride_bytes, offset_bytes, orig_bytes, w2_bytes}`)
  - Raw contiguous packed `W2` payloads (`[n_cold, stride_bytes]` per `(layer, proj)`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import gguf
import gguf.quants as gq
import numpy as np
import torch
import torch.nn.functional as F

from qwen4_cold_w2_kernels import (  # noqa: E402
    dequantize_w2_sym,
    pack_w2_payload,
    quantize_w2_sym,
    w2_packed_bytes,
)

DEFAULT_MODEL_DIR = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S"
DEFAULT_SHARD1 = os.path.join(DEFAULT_MODEL_DIR, "UD-IQ2_S", "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf")
DEFAULT_OUT_BIN = os.path.join(DEFAULT_MODEL_DIR, "cold_experts_w2.bin")
DEFAULT_OUT_META = os.path.join(DEFAULT_MODEL_DIR, "cold_experts_w2_meta.json")
MULTIDOMAIN_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_multidomain.pt")
FALLBACK_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")

MAGIC = b"QW4CW201"
EXPERT_PROJS: Tuple[str, str, str] = (
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
)


def load_cold_experts_w2_header(bin_path: str = DEFAULT_OUT_BIN) -> Tuple[Dict[str, Any], int]:
    """Read the JSON header and payload byte offset from `cold_experts_w2.bin`."""
    with open(bin_path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"Invalid magic {magic!r} in {bin_path}, expected {MAGIC!r}")
        (hdr_len,) = struct.unpack("<I", f.read(4))
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        payload_offset = 12 + hdr_len
    return hdr, payload_offset


def _select_tier_expert_ids(
    freqs_path: str, n_layers: int, n_experts: int, start_rank: int, n_cold: int
) -> Tuple[List[List[int]], List[List[int]], float, float]:
    """Select `hot` (ranks 0..start_rank-1) and `w2` (ranks start_rank..start_rank+n_cold-1) by descending freq."""
    freqs = torch.load(freqs_path, map_location="cpu", weights_only=True)
    if isinstance(freqs, dict) and "expert_freqs" in freqs:
        freqs = freqs["expert_freqs"]
    freqs_np = np.asarray(freqs, dtype=np.float64)
    hot_by_layer: List[List[int]] = []
    w2_by_layer: List[List[int]] = []
    tot_f = float(freqs_np[:n_layers].sum())
    hot_f = 0.0
    w2_f = 0.0
    for il in range(n_layers):
        desc = np.argsort(-freqs_np[il], kind="stable")
        hot_ids = sorted(int(e) for e in desc[:start_rank])
        w2_ids = sorted(int(e) for e in desc[start_rank : start_rank + n_cold])
        hot_by_layer.append(hot_ids)
        w2_by_layer.append(w2_ids)
        hot_f += float(freqs_np[il, hot_ids].sum())
        w2_f += float(freqs_np[il, w2_ids].sum())
    hot_rate = hot_f / max(tot_f, 1e-12)
    combined_rate = (hot_f + w2_f) / max(tot_f, 1e-12)
    return hot_by_layer, w2_by_layer, hot_rate, combined_rate


@torch.inference_mode()
def convert_cold_experts_w2(
    shard1_path: str = DEFAULT_SHARD1,
    freqs_path: str = MULTIDOMAIN_FREQS_PT,
    out_bin_path: str = DEFAULT_OUT_BIN,
    out_meta_path: str = DEFAULT_OUT_META,
    start_rank: int = 100,
    n_cold: int = 96,
    group_size: int = 128,
    n_iters: int = 2,
    max_layers: int = 40,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """CPU-only (0 VRAM!) conversion of `n_cold` experts/layer (ranks `start_rank..start_rank+n_cold-1`) to `W2`."""
    t0 = time.perf_counter()
    if not os.path.exists(freqs_path):
        freqs_path = FALLBACK_FREQS_PT

    reader = gguf.GGUFReader(shard1_path, mode="r")
    data_base = int(reader.data_offset)

    # Index routed expert tensors for blk.0..blk.(max_layers-1)
    tensors_by_key: Dict[Tuple[int, str], Any] = {}
    for t in reader.tensors:
        name = t.name
        if not name.startswith("blk."):
            continue
        parts = name.split(".")
        lid = int(parts[1])
        if lid >= max_layers:
            continue
        suffix = ".".join(parts[2:])
        if suffix in EXPERT_PROJS:
            tensors_by_key[(lid, suffix)] = t

    n_layers = max_layers
    n_experts = 256
    hot_by_layer, cold_by_layer, hot_hit_rate, combined_hit_rate = _select_tier_expert_ids(
        freqs_path, n_layers=n_layers, n_experts=n_experts, start_rank=start_rank, n_cold=n_cold
    )

    # Compute exact byte layout and savings
    entries: List[Dict[str, Any]] = []
    orig_cold_bytes = 0
    w2_cold_bytes = 0
    total_trunk_routed_bytes = 0
    cur_offset = 0

    for il in range(n_layers):
        for proj in EXPERT_PROJS:
            t = tensors_by_key[(il, proj)]
            # GGUF shape for routed experts is [K, N_out, n_experts]
            K = int(t.shape[0])
            N_out = int(t.shape[1])
            n_exp_t = int(t.shape[2])
            assert n_exp_t == n_experts
            exp_orig_stride = int(t.n_bytes) // n_experts
            exp_w2_stride = w2_packed_bytes(N_out, K, group_size=group_size)

            total_trunk_routed_bytes += int(t.n_bytes)
            orig_cold_bytes += n_cold * exp_orig_stride
            w2_cold_bytes += n_cold * exp_w2_stride

            entries.append({
                "layer": il,
                "proj": proj,
                "ggml_type": str(t.tensor_type.name),
                "ggml_type_id": int(t.tensor_type),
                "K": K,
                "N_out": N_out,
                "orig_stride_bytes": exp_orig_stride,
                "w2_stride_bytes": exp_w2_stride,
                "offset_bytes": cur_offset,
            })
            cur_offset += n_cold * exp_w2_stride

    saved_bytes = orig_cold_bytes - w2_cold_bytes
    summary: Dict[str, Any] = {
        "shard1_path": shard1_path,
        "freqs_file": os.path.basename(freqs_path),
        "group_size": group_size,
        "bpw": 2.125 if group_size == 128 else 2.250,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "start_rank": start_rank,
        "n_cold": n_cold,
        "n_hot": start_rank,
        "n_vram_total": start_rank + n_cold,
        "hot_hit_rate": round(hot_hit_rate, 6),
        "combined_vram_hit_rate": round(combined_hit_rate, 6),
        "total_cold_experts": n_layers * n_cold,
        "total_trunk_routed_gb": round(total_trunk_routed_bytes / (1024 ** 3), 3),
        "orig_cold_gb": round(orig_cold_bytes / (1024 ** 3), 3),
        "w2_cold_gb": round(w2_cold_bytes / (1024 ** 3), 3),
        "vram_saved_gb": round(saved_bytes / (1024 ** 3), 3),
        "all_256_in_vram_gb": round((total_trunk_routed_bytes - saved_bytes) / (1024 ** 3), 3),
        "hot_ids_by_layer": hot_by_layer,
        "cold_ids_by_layer": cold_by_layer,
        "entries": entries,
    }

    print(
        f"[ColdW2] hot={start_rank}/256 ({hot_hit_rate*100:.2f}%) + W2_G{group_size}={n_cold}/256 "
        f"-> {start_rank + n_cold}/256 VRAM ({combined_hit_rate*100:.2f}% hit rate!)\n"
        f"  Orig W2-tier size: {summary['orig_cold_gb']:.3f} GiB -> W2_G{group_size}: {summary['w2_cold_gb']:.3f} GiB "
        f"(saved {summary['vram_saved_gb']:.3f} GiB)",
        flush=True,
    )

    if dry_run:
        del reader
        return summary

    # Stream-write header + quantized payloads directly to E: (0 VRAM, low CPU RAM!)
    os.makedirs(os.path.dirname(out_bin_path), exist_ok=True)
    header_bytes = json.dumps(summary, separators=(",", ":")).encode("utf-8")

    cos_sum = 0.0
    cos_cnt = 0

    with open(shard1_path, "rb") as f_in, open(out_bin_path, "wb") as f_out:
        mm = mmap.mmap(f_in.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            f_out.write(MAGIC)
            f_out.write(struct.pack("<I", len(header_bytes)))
            f_out.write(header_bytes)

            def _quant_one_expert(args_t: Tuple[int, int]) -> Tuple[int, bytes, Optional[float]]:
                idx_c, eid = args_t
                e_off = base_off + eid * orig_stride
                raw_np = np.frombuffer(mm, dtype=np.uint8, count=orig_stride, offset=e_off).reshape(N_out, orig_stride // N_out)
                w_np = gq.dequantize(raw_np, qtype)
                w_t = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
                w_q2, w_sc = quantize_w2_sym(w_t, group_size=group_size, n_iters=n_iters)
                c_val = None
                if idx_c == 0:
                    w_rec = dequantize_w2_sym(w_q2, w_sc, group_size=group_size)
                    c_val = float(F.cosine_similarity(w_rec.reshape(1, -1), w_t.reshape(1, -1)).item())
                payload = pack_w2_payload(w_q2, w_sc)
                return idx_c, payload.numpy().tobytes(), c_val

            with ThreadPoolExecutor(max_workers=8) as pool:
                for entry in entries:
                    il = entry["layer"]
                    proj = entry["proj"]
                    t = tensors_by_key[(il, proj)]
                    K = entry["K"]
                    N_out = entry["N_out"]
                    orig_stride = entry["orig_stride_bytes"]
                    qtype = gguf.GGMLQuantizationType(entry["ggml_type_id"])
                    # NOTE: gguf.ReaderTensor.data_offset is ALREADY the absolute file offset!
                    base_off = int(t.data_offset)
                    cold_ids = cold_by_layer[il]

                    results = list(pool.map(_quant_one_expert, list(enumerate(cold_ids))))
                    for _idx_c, raw_bytes, c_val in results:
                        f_out.write(raw_bytes)
                        if c_val is not None:
                            cos_sum += c_val
                            cos_cnt += 1

                    if proj == EXPERT_PROJS[-1] and ((il + 1) % 5 == 0 or il + 1 == n_layers):
                        elapsed = time.perf_counter() - t0
                        mean_cos = cos_sum / max(1, cos_cnt)
                        print(
                            f"  [Layer {il + 1:2d}/{n_layers}] elapsed={elapsed:.1f}s | mean_weight_cos={mean_cos:.5f}",
                            flush=True,
                        )
        finally:
            mm.close()

    del reader
    summary["mean_weight_cos"] = round(cos_sum / max(1, cos_cnt), 5)
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    summary["out_bin_path"] = out_bin_path
    summary["out_bin_gb"] = round(Path(out_bin_path).stat().st_size / (1024 ** 3), 3)

    with open(out_meta_path, "w", encoding="utf-8") as fm:
        json.dump(summary, fm, indent=2)
    print(
        f"[DONE] Saved {out_bin_path} ({summary['out_bin_gb']:.3f} GiB) + {out_meta_path} "
        f"in {summary['elapsed_s']:.1f}s | mean_weight_cos={summary['mean_weight_cos']:.5f}",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="CPU-only (0 VRAM) Cold-Expert W2_G128/W2_G64 Converter")
    p.add_argument("--shard1", type=str, default=DEFAULT_SHARD1)
    p.add_argument("--freqs", type=str, default=MULTIDOMAIN_FREQS_PT)
    p.add_argument("--out-bin", type=str, default=DEFAULT_OUT_BIN)
    p.add_argument("--out-meta", type=str, default=DEFAULT_OUT_META)
    p.add_argument("--start-rank", type=int, default=100, help="Descending Zipf rank to start W2 tier (default 100 -> ranks 100..195)")
    p.add_argument("--n-cold", type=int, default=96)
    p.add_argument("--group-size", type=int, default=128, choices=(64, 128))
    p.add_argument("--n-iters", type=int, default=2)
    p.add_argument("--max-layers", type=int, default=40)
    p.add_argument("--dry-run", action="store_true", help="Compute exact byte savings without writing .bin")
    args = p.parse_args()

    convert_cold_experts_w2(
        shard1_path=args.shard1,
        freqs_path=args.freqs,
        out_bin_path=args.out_bin,
        out_meta_path=args.out_meta,
        start_rank=args.start_rank,
        n_cold=args.n_cold,
        group_size=args.group_size,
        n_iters=args.n_iters,
        max_layers=args.max_layers,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
