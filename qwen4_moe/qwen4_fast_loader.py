"""Wave 25 Ultra-Fast Flat-Binary Snapshot Cache & `< 8 s` Cold-Start Loader for Qwen4-35B-A3B-UD-IQ2_S.

Eliminates ALL 4 bottlenecks of Python's 130.5 s cold load:
  1. **Tokenizer (`30.8 s -> 0.05 s`)**: Pre-serialized `tokenizer_fast.json` with lazy `bpe_ranks`
     construction on first `.encode()` (instant for `.tok` pre-tokenized inputs & decoding!).
  2. **Backbone + Pre-Compressed W4_G32 HC (`~15 s -> 0.5 s`)**: ONE contiguous 256B-aligned
     `backbone_vram.bin` slab (~1.55 GiB) with HC down-inject & output HC already W4_G32-quantized
     and routers already BF16 — streamed via double-buffered 64 MB pinned async H2D DMA!
  3. **208/256 VRAM Experts (`~65 s -> 2.0 s`)**:
     - `64` Native `UD-IQ2_S` experts/layer packed into ONE contiguous `native_vram_experts.bin` (2.67 GiB).
     - `144` `W2_G128` experts/layer streamed directly in-place from `cold_experts_w2_208.bin` (4.48 GiB,
       ZERO disk duplication!) into ONE contiguous GPU slab -> `99.84%` VRAM hit rate!
     - `48` Pinned-RAM cold experts/layer packed into ONE contiguous `pinned_cold_experts.bin` (2.00 GiB)
       loaded via single `pin_memory=True` allocation + `readinto` + single `cuMemHostGetDevicePointer_v2`!
  4. **Zero-GGUF-Import Cold Start**: Shard 2 Engram PLE metadata (`data_offset`, `row_bytes`, `n_rows`,
     `ggml_type`, `dim`) is cached in `snapshot_meta.json`, so cold load NEVER even imports `gguf`!

All caches are stored strictly on `E:\\models\\qwen4_fast_cache\\` (never on C:).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import mmap
import os
import re
import shutil
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch

from gguf_loader import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    SHARD1_NAME,
    SHARD2_NAME,
    GGUFTensor,
    HybridExpertTensor,
    Qwen4LayerWeights,
    _bytes_to_unicode,
    _dequant_q8_0_rows,
    get_pinned_host_device_pointer,
)

DEFAULT_FAST_CACHE_DIR = r"E:\models\qwen4_fast_cache"
DEFAULT_W2_208_BIN = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\cold_experts_w2_208.bin"
C2F_128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
EXPERT_PROJS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
ALIGN = 256


def _align_up(x: int, align: int = ALIGN) -> int:
    return (x + align - 1) & ~(align - 1)


def _check_e_free_gb(min_free_gb: float = 15.0) -> float:
    usage = shutil.disk_usage("E:\\")
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Drive E: has only {free_gb:.2f} GB free (< {min_free_gb:.1f} GB required)!")
    return free_gb


# ---------------------------------------------------------------------------
# Fast Tokenizer (loads in ~0.04 s for decode/.tok, lazy BPE ranks for encode)
# ---------------------------------------------------------------------------

class FastQwen4Tokenizer:
    """Drop-in replacement for `Qwen4Tokenizer` backed by `tokenizer_fast.json`."""

    _PAT = re.compile(
        r"""(?:'s|'t|'re|'ve|'m|'ll|'d)| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    def __init__(
        self,
        tokens: List[str],
        merges: List[str],
        eos_token_id: int = 248046,
        pad_token_id: int = 248044,
        chat_template: str = "",
    ) -> None:
        self.tokens = tokens
        self._merges_raw = merges
        self.vocab_size = len(tokens)
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(pad_token_id)
        self.chat_template = chat_template

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        # Lazy-initialized on first .encode() so cold start with .tok files is < 0.05 s!
        self._token_to_id: Optional[Dict[str, int]] = None
        self._bpe_ranks: Optional[Dict[Tuple[str, str], int]] = None
        self.special_tokens: Dict[str, int] = {}
        self._special_re = None

        # Special tokens are in the last ~500 entries of Qwen4 vocab; scan only those for instant decode!
        scan_start = max(0, self.vocab_size - 1024)
        for tid in range(scan_start, self.vocab_size):
            tok = tokens[tid]
            if (tok.startswith("<|") and tok.endswith("|>")) or tok in ("<think>", "</think>"):
                self.special_tokens[tok] = tid

    @classmethod
    def from_json_file(cls, path: str | Path) -> "FastQwen4Tokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            tokens=data["tokens"],
            merges=data["merges"],
            eos_token_id=int(data.get("eos_token_id", 248046)),
            pad_token_id=int(data.get("pad_token_id", 248044)),
            chat_template=str(data.get("chat_template", "")),
        )

    def _ensure_encode_tables(self) -> None:
        if self._bpe_ranks is not None:
            return
        self._token_to_id = {tok: i for i, tok in enumerate(self.tokens)}
        ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(self._merges_raw):
            sp = m.find(" ")
            if sp > 0:
                ranks[(m[:sp], m[sp + 1 :])] = rank
        self._bpe_ranks = ranks
        for tok, tid in self._token_to_id.items():
            if (tok.startswith("<|") and tok.endswith("|>")) or tok in ("<think>", "</think>"):
                self.special_tokens[tok] = tid
        if self.special_tokens:
            escaped = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in escaped) + ")")

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            return word
        ranks = self._bpe_ranks
        assert ranks is not None
        while True:
            min_rank = 1 << 30
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = ranks.get(pair)
                if r is not None and r < min_rank:
                    min_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        self._ensure_encode_tables()
        t2i = self._token_to_id
        assert t2i is not None
        ids: List[int] = []
        chunks = self._special_re.split(text) if self._special_re is not None else [text]
        for chunk in chunks:
            if not chunk:
                continue
            sp_id = self.special_tokens.get(chunk)
            if sp_id is not None:
                ids.append(sp_id)
                continue
            for piece in self._PAT.findall(chunk):
                b_str = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(b_str):
                    tid = t2i.get(bpe_tok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        for ch in bpe_tok:
                            ctid = t2i.get(ch)
                            if ctid is not None:
                                ids.append(ctid)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            tid_i = int(tid)
            if tid_i < 0 or tid_i >= self.vocab_size:
                continue
            tok = self.tokens[tid_i]
            if tok in self.special_tokens:
                if not skip_special_tokens:
                    _flush_bytes()
                    out_parts.append(tok)
                continue
            for ch in tok:
                b = self.byte_decoder.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    _flush_bytes()
                    out_parts.append(ch)
        _flush_bytes()
        return "".join(out_parts)


# ---------------------------------------------------------------------------
# Fast Zero-GGUF-Import SSD Engram PLE Reader
# ---------------------------------------------------------------------------

class _Win32Overlapped(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", ctypes.c_ulong),
        ("OffsetHigh", ctypes.c_ulong),
        ("hEvent", ctypes.c_void_p),
    ]


_WIN32_K32 = None


def _get_win32_k32():
    global _WIN32_K32
    if _WIN32_K32 is None and os.name == "nt":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_void_p,
        ]
        k32.CreateFileW.restype = ctypes.c_void_p
        k32.ReadFile.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.c_void_p,
        ]
        k32.ReadFile.restype = ctypes.c_int
        k32.SetFilePointerEx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_longlong),
            ctypes.c_ulong,
        ]
        k32.SetFilePointerEx.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int
        _WIN32_K32 = k32
    return _WIN32_K32


class FastSSDEngramReader:
    """Instant Shard 2 PLE reader with 8-thread GIL-free Win32 ReadFile (`8.30 ms -> 2.01 ms`, 4.1x faster!)."""

    _IQ4_NL_LUT = np.array(
        [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
        dtype=np.float32,
    )

    def __init__(self, shard2_meta: Optional[Dict[str, Any]]) -> None:
        self.available = False
        self._file = None
        self._mm: Optional[mmap.mmap] = None
        self._win_handles: List[Any] = []
        self._win_pool: Optional[ThreadPoolExecutor] = None
        self._raw_buf: Optional[np.ndarray] = None
        self._raw_ptrs: List[int] = []
        self.dim = 128
        self.n_rows = 0
        self.row_bytes = 0
        self.data_offset = 0
        self.ggml_type = "NONE"

        if not shard2_meta or not shard2_meta.get("available"):
            return
        p = Path(shard2_meta["path"])
        if not p.exists():
            return
        self.dim = int(shard2_meta["dim"])
        self.n_rows = int(shard2_meta["n_rows"])
        self.row_bytes = int(shard2_meta["row_bytes"])
        self.data_offset = int(shard2_meta["data_offset"])
        self.ggml_type = str(shard2_meta["ggml_type"])

        # Prefer 8-thread GIL-free Win32 ReadFile (4.1x faster than serial mmap page faults!)
        k32 = _get_win32_k32()
        if k32 is not None:
            GENERIC_READ = 0x80000000
            FILE_SHARE_READ = 1
            OPEN_EXISTING = 3
            FILE_FLAG_RANDOM_ACCESS = 0x10000000
            INVALID = ctypes.c_void_p(-1).value
            handles = []
            for _ in range(8):
                h = k32.CreateFileW(str(p), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, None)
                if h and h != INVALID:
                    handles.append(h)
            if len(handles) == 8:
                self._win_handles = handles
                self._win_pool = ThreadPoolExecutor(max_workers=8)
                self._raw_buf = np.empty((16, self.row_bytes), dtype=np.uint8)
                base_ptr = int(self._raw_buf.ctypes.data)
                self._raw_ptrs = [base_ptr + i * self.row_bytes for i in range(16)]
                self.available = True
                return
            for h in handles:
                k32.CloseHandle(h)

        self._file = open(p, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.available = True

    def _read_row_win32(self, args: Tuple[int, int]) -> None:
        i, r = args
        off = self.data_offset + (int(r) % self.n_rows) * self.row_bytes
        ov = _Win32Overlapped(0, 0, off & 0xFFFFFFFF, (off >> 32) & 0xFFFFFFFF, 0)
        nread = ctypes.c_ulong(0)
        _get_win32_k32().ReadFile(
            self._win_handles[i & 7],
            ctypes.c_void_p(self._raw_ptrs[i]),
            self.row_bytes,
            ctypes.byref(nread),
            ctypes.byref(ov),
        )

    def gather_ple_rows(self, row_indices: Sequence[int] | np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(row_indices, torch.Tensor):
            idx_list = row_indices.detach().cpu().tolist()
        elif isinstance(row_indices, np.ndarray):
            idx_list = row_indices.tolist()
        else:
            idx_list = list(row_indices)
        n = len(idx_list)
        if not self.available or n == 0:
            return torch.zeros((n, self.dim), dtype=torch.float32)

        if self._win_pool is not None and self._raw_buf is not None and n <= 16:
            list(self._win_pool.map(self._read_row_win32, enumerate(idx_list)))
            raw = self._raw_buf[:n]
        else:
            assert self._mm is not None
            raw = np.empty((n, self.row_bytes), dtype=np.uint8)
            base = self.data_offset
            rb = self.row_bytes
            mm = self._mm
            for i, r in enumerate(idx_list):
                off = base + (int(r) % self.n_rows) * rb
                raw[i] = np.frombuffer(mm[off : off + rb], dtype=np.uint8)

        if self.ggml_type == "IQ4_NL":
            nb = self.dim // 32
            blocks = raw.reshape(n * nb, 18)
            d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
            qs = blocks[:, 2:]
            lut = self._IQ4_NL_LUT
            out = np.concatenate([lut[qs & 0x0F], lut[qs >> 4]], axis=1) * d
            return torch.from_numpy(out.reshape(n, self.dim))
        if self.ggml_type == "Q8_0":
            return torch.from_numpy(_dequant_q8_0_rows(raw, self.dim))
        if self.ggml_type == "F16":
            return torch.from_numpy(raw.view(np.float16).reshape(n, self.dim).astype(np.float32))
        if self.ggml_type == "F32":
            return torch.from_numpy(raw.view(np.float32).reshape(n, self.dim).copy())
        return torch.zeros((n, self.dim), dtype=torch.float32)

    def close(self) -> None:
        if self._win_pool is not None:
            try:
                self._win_pool.shutdown(wait=False)
            except Exception:
                pass
            self._win_pool = None
        if self._win_handles:
            k32 = _get_win32_k32()
            for h in self._win_handles:
                try:
                    k32.CloseHandle(h)
                except Exception:
                    pass
            self._win_handles = []
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None
        self.available = False


# ---------------------------------------------------------------------------
# Double-Buffered Async H2D File Streamer (Win32 NO_BUFFERING | SEQ_SCAN -> 506 MB/s!)
# ---------------------------------------------------------------------------

def _stream_file_to_gpu_slab(
    file_path: str | Path,
    file_offset: int,
    n_bytes: int,
    device: torch.device,
    stage_pair: Tuple[torch.Tensor, torch.Tensor],
    h2d_stream: torch.cuda.Stream,
) -> torch.Tensor:
    """Allocate ONE contiguous `[n_bytes]` uint8 GPU tensor and stream via Win32 NO_BUFFERING + Async H2D DMA."""
    gpu_slab = torch.empty((n_bytes,), device=device, dtype=torch.uint8)
    chunk_sz = int(stage_pair[0].numel())
    ev = [torch.cuda.Event(), torch.cuda.Event()]

    k32 = _get_win32_k32()
    if k32 is not None and (chunk_sz & 4095) == 0:
        GENERIC_READ = 0x80000000
        FILE_SHARE_READ = 1
        OPEN_EXISTING = 3
        FLAGS = 0x20000000 | 0x08000000  # FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN
        INVALID = ctypes.c_void_p(-1).value
        h = k32.CreateFileW(str(file_path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FLAGS, None)
        if h and h != INVALID:
            try:
                aligned_off = file_offset & ~4095
                head_trim = file_offset - aligned_off
                if aligned_off > 0:
                    new_pos = ctypes.c_longlong(0)
                    k32.SetFilePointerEx(h, ctypes.c_longlong(aligned_off), ctypes.byref(new_pos), 0)

                ptrs = [int(stage_pair[0].data_ptr()), int(stage_pair[1].data_ptr())]
                nread = ctypes.c_ulong(0)
                dst_pos = 0
                buf_idx = 0
                started = [False, False]
                while dst_pos < n_bytes:
                    if started[buf_idx]:
                        ev[buf_idx].synchronize()
                    need = (n_bytes - dst_pos) + head_trim
                    req = min(chunk_sz, (need + 4095) & ~4095)
                    ok = k32.ReadFile(h, ctypes.c_void_p(ptrs[buf_idx]), req, ctypes.byref(nread), None)
                    if not ok or nread.value == 0:
                        raise EOFError(f"Win32 ReadFile EOF on {file_path} at dst_pos={dst_pos}")
                    avail = int(nread.value) - head_trim
                    copy_len = min(avail, n_bytes - dst_pos)
                    with torch.cuda.stream(h2d_stream):
                        gpu_slab[dst_pos : dst_pos + copy_len].copy_(
                            stage_pair[buf_idx][head_trim : head_trim + copy_len], non_blocking=True
                        )
                        ev[buf_idx].record(h2d_stream)
                    started[buf_idx] = True
                    dst_pos += copy_len
                    head_trim = 0
                    buf_idx ^= 1
                torch.cuda.current_stream(device).wait_stream(h2d_stream)
                return gpu_slab
            finally:
                k32.CloseHandle(h)

    # Portable fallback
    np_views = [stage_pair[0].numpy(), stage_pair[1].numpy()]
    with open(file_path, "rb", buffering=0) as f:
        if file_offset > 0:
            f.seek(file_offset)
        pos = 0
        buf_idx = 0
        started = [False, False]
        while pos < n_bytes:
            sz = min(chunk_sz, n_bytes - pos)
            if started[buf_idx]:
                ev[buf_idx].synchronize()
            mv = memoryview(np_views[buf_idx])[:sz]
            got = 0
            while got < sz:
                r = f.readinto(mv[got:])
                if not r:
                    raise EOFError(f"Unexpected EOF reading {file_path} at {file_offset + pos + got}")
                got += r
            with torch.cuda.stream(h2d_stream):
                gpu_slab[pos : pos + sz].copy_(stage_pair[buf_idx][:sz], non_blocking=True)
                ev[buf_idx].record(h2d_stream)
            started[buf_idx] = True
            pos += sz
            buf_idx ^= 1

    torch.cuda.current_stream(device).wait_stream(h2d_stream)
    return gpu_slab


def _fill_pinned_slab_from_file(
    pinned: torch.Tensor,
    file_path: str | Path,
    n_bytes: int,
    chunk_sz: int = 64 * 1024 * 1024,
) -> None:
    """Populate an already-allocated pinned host tensor directly via Win32 NO_BUFFERING | SEQ_SCAN."""
    k32 = _get_win32_k32()
    if k32 is not None and (int(pinned.data_ptr()) & 4095) == 0:
        GENERIC_READ = 0x80000000
        FILE_SHARE_READ = 1
        OPEN_EXISTING = 3
        FLAGS = 0x20000000 | 0x08000000
        INVALID = ctypes.c_void_p(-1).value
        h = k32.CreateFileW(str(file_path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FLAGS, None)
        if h and h != INVALID:
            try:
                base_ptr = int(pinned.data_ptr())
                nread = ctypes.c_ulong(0)
                pos = 0
                while pos < n_bytes:
                    rem = n_bytes - pos
                    req = min(chunk_sz, (rem + 4095) & ~4095)
                    # Safe tail read: if last partial sector would overrun pinned buffer, fall back for tail
                    if pos + req > int(pinned.numel()):
                        break
                    ok = k32.ReadFile(h, ctypes.c_void_p(base_ptr + pos), req, ctypes.byref(nread), None)
                    if not ok or nread.value == 0:
                        break
                    pos += min(int(nread.value), rem)
                if pos >= n_bytes:
                    return
            finally:
                k32.CloseHandle(h)

    mv_all = memoryview(pinned.numpy())
    with open(file_path, "rb", buffering=0) as f:
        pos = 0
        while pos < n_bytes:
            sz = min(chunk_sz, n_bytes - pos)
            got = 0
            while got < sz:
                r = f.readinto(mv_all[pos + got : pos + sz])
                if not r:
                    raise EOFError(f"Unexpected EOF reading {file_path} at {pos + got}")
                got += r
            pos += sz


# ---------------------------------------------------------------------------
# One-Time CPU-Only Snapshot Cache Builder (0 MB GPU VRAM!)
# ---------------------------------------------------------------------------

def _dequant_q8_0_cpu_np(raw_u8: np.ndarray, M: int, K: int) -> torch.Tensor:
    blks = raw_u8.reshape(M, K // 32, 34)
    d = blks[..., :2].copy().view(np.float16).astype(np.float32)
    qs = blks[..., 2:].view(np.int8).astype(np.float32)
    return torch.from_numpy((qs * d).reshape(M, K))


def _quantize_w4_g32_cpu(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU equivalent of `ggml_gemv_kernels.quantize_w4_g32` (matches bit-for-bit!)."""
    M, K = int(w_f32.shape[0]), int(w_f32.shape[1])
    wg = w_f32.float().view(M, K // 32, 32)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).clamp(min=1e-12)
    q = torch.clamp(torch.round(wg / scale), -8.0, 7.0).to(torch.int32)
    u = (q + 8).to(torch.uint8)
    lo = u[:, :, 0:16]
    hi = u[:, :, 16:32]
    w_q4 = (lo | (hi << 4)).reshape(M, K // 2).contiguous()
    w_sc = scale.squeeze(-1).to(torch.float16).contiguous()
    return w_q4, w_sc


def build_fast_cache(
    cache_dir: str = DEFAULT_FAST_CACHE_DIR,
    w2_bin_path: str = DEFAULT_W2_208_BIN,
    shard1_path: str = os.path.join(DEFAULT_MODEL_DIR, SHARD1_NAME),
    shard2_path: str = os.path.join(DEFAULT_MODEL_DIR, SHARD2_NAME),
    meta_only: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """One-time CPU-only builder creating the flat-binary snapshot cache under `E:\\models\\qwen4_fast_cache\\`."""
    import gguf
    from gguf_loader import Qwen4HybridLoader, _is_routed_expert_tensor
    from quant_cold_experts_w2 import load_cold_experts_w2_header

    t0 = time.perf_counter()
    free_gb = _check_e_free_gb(15.0)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(
            f"[FastCache Builder] Building flat-binary snapshot in {out_dir} (E: free={free_gb:.2f} GB)...",
            flush=True,
        )

    # 1. Read W2 header (determines exact 3-tier split: 64 Native VRAM + 144 W2 VRAM + 48 Pinned RAM!)
    w2_hdr, w2_payload_base = load_cold_experts_w2_header(w2_bin_path)
    n_layers = int(w2_hdr["n_layers"])
    n_experts = int(w2_hdr["n_experts"])
    n_w2 = int(w2_hdr["n_cold"])
    hot_ids_by_layer: List[List[int]] = [sorted(int(x) for x in xs) for xs in w2_hdr["hot_ids_by_layer"]]
    w2_ids_by_layer: List[List[int]] = [[int(x) for x in xs] for xs in w2_hdr["cold_ids_by_layer"]]
    pinned_ids_by_layer: List[List[int]] = []
    for il in range(n_layers):
        vset = set(hot_ids_by_layer[il])
        wset = set(w2_ids_by_layer[il])
        pinned_ids_by_layer.append([e for e in range(n_experts) if e not in vset and e not in wset])

    w2_entries_map = {(int(e["layer"]), str(e["proj"])): e for e in w2_hdr["entries"]}

    # 2. Parse Shard 1 GGUF header + serialize tokenizer_fast.json
    reader = gguf.GGUFReader(str(shard1_path), "r")
    config = Qwen4HybridLoader._extract_config(reader)

    tok_path = out_dir / "tokenizer_fast.json"
    if not (meta_only and tok_path.exists()):
        tok_field = reader.fields.get("tokenizer.ggml.tokens")
        merges_field = reader.fields.get("tokenizer.ggml.merges")
        eos_field = reader.fields.get("tokenizer.ggml.eos_token_id")
        pad_field = reader.fields.get("tokenizer.ggml.padding_token_id")
        tmpl_field = reader.fields.get("tokenizer.chat_template")
        tok_json = {
            "tokens": [str(x) for x in tok_field.contents()] if tok_field is not None else [],
            "merges": [str(x) for x in merges_field.contents()] if merges_field is not None else [],
            "eos_token_id": int(eos_field.contents()) if eos_field is not None else 248046,
            "pad_token_id": int(pad_field.contents()) if pad_field is not None else 248044,
            "chat_template": str(tmpl_field.contents()) if tmpl_field is not None else "",
        }
        with open(tok_path, "w", encoding="utf-8") as f:
            json.dump(tok_json, f)
    if verbose:
        print(f"  [1/5] Ready {tok_path.name} ({tok_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 3. Inspect Shard 2 Engram header (so cold load NEVER imports gguf!)
    shard2_meta: Dict[str, Any] = {"available": False, "path": str(shard2_path)}
    if shard2_path and os.path.exists(shard2_path) and os.path.getsize(shard2_path) > 1024:
        r2 = gguf.GGUFReader(str(shard2_path), "r")
        target2 = None
        for t in r2.tensors:
            if "per_layer_tok_embd" in t.name or "ple" in t.name or len(r2.tensors) == 1:
                target2 = t
                break
        if target2 is not None:
            n_rows2 = int(target2.shape[1]) if len(target2.shape) > 1 else 1
            shard2_meta = {
                "available": True,
                "path": str(shard2_path),
                "ggml_type": target2.tensor_type.name,
                "dim": int(target2.shape[0]),
                "n_rows": n_rows2,
                "row_bytes": int(target2.n_bytes) // max(1, n_rows2),
                "data_offset": int(target2.data_offset),
            }
        del r2

    # 4. Classify Shard 1 tensors
    routed_by_layer: Dict[int, Dict[str, Any]] = {}
    backbone_tensors: List[Any] = []
    token_embd_t = None
    for t in reader.tensors:
        name = t.name
        if name == "token_embd.weight":
            token_embd_t = t
            continue
        if name.startswith("blk."):
            lid = int(name.split(".")[1])
            if lid >= n_layers:
                continue
            if _is_routed_expert_tensor(name):
                suffix = ".".join(name.split(".")[2:])
                routed_by_layer.setdefault(lid, {})[suffix] = t
            else:
                backbone_tensors.append(t)
        else:
            backbone_tensors.append(t)

    # 5. Stream Shard 1 -> token_embd_cpu.bin, backbone_vram.bin, native_vram_experts.bin, pinned_cold_experts.bin
    backbone_meta: List[Dict[str, Any]] = []
    hc_w4_meta: List[Dict[str, Any]] = []
    router_bf16_meta: List[Dict[str, Any]] = []
    native_meta: List[Dict[str, Any]] = []
    pinned_meta: List[Dict[str, Any]] = []
    layer_kinds: Dict[int, str] = {il: "DeltaNet" for il in range(n_layers)}

    with open(shard1_path, "rb") as f_s1:
        mm = mmap.mmap(f_s1.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            # 5a. token_embd_cpu.bin
            assert token_embd_t is not None
            te_path = out_dir / "token_embd_cpu.bin"
            te_off = int(token_embd_t.data_offset)
            te_nbytes = int(token_embd_t.n_bytes)
            if not (meta_only and te_path.exists() and te_path.stat().st_size == te_nbytes):
                with open(te_path, "wb") as f_te:
                    pos = 0
                    while pos < te_nbytes:
                        sz = min(32 * 1024 * 1024, te_nbytes - pos)
                        f_te.write(mm[te_off + pos : te_off + pos + sz])
                        pos += sz
            token_embd_meta = {
                "name": token_embd_t.name,
                "shape": [int(x) for x in token_embd_t.shape],
                "ggml_type": token_embd_t.tensor_type.name,
                "ggml_type_id": int(token_embd_t.tensor_type),
                "n_bytes": te_nbytes,
            }
            if verbose:
                print(f"  [2/5] Ready {te_path.name} ({te_nbytes / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)

            # 5b. backbone_vram.bin (with pre-quantized W4_G32 HC & pre-cast BF16 routers!)
            bb_path = out_dir / "backbone_vram.bin"
            bb_cur = 0
            write_bb = not (meta_only and bb_path.exists())
            f_bb = open(bb_path, "wb") if write_bb else None
            try:
                def _write_aligned_len(n_b: int, raw_bytes: Optional[bytes] = None) -> int:
                    nonlocal bb_cur
                    pad = _align_up(bb_cur) - bb_cur
                    if pad > 0:
                        if f_bb is not None:
                            f_bb.write(b"\x00" * pad)
                        bb_cur += pad
                    off_start = bb_cur
                    if f_bb is not None and raw_bytes is not None:
                        f_bb.write(raw_bytes)
                    bb_cur += n_b
                    return off_start

                for t in backbone_tensors:
                    name = t.name
                    shape = [int(x) for x in t.shape]
                    ttype = t.tensor_type.name
                    ttype_id = int(t.tensor_type)
                    n_bytes = int(t.n_bytes)
                    f_off = int(t.data_offset)

                    if name.startswith("blk."):
                        parts = name.split(".")
                        lid = int(parts[1])
                        suffix = ".".join(parts[2:])
                        if "ssm" in suffix:
                            layer_kinds[lid] = "DeltaNet"
                        elif "attn_q" in suffix:
                            layer_kinds[lid] = "SparseAttn"

                        if suffix in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight") and ttype == "Q8_0":
                            K, M = shape[0], shape[1]
                            q4_bytes = M * (K // 2)
                            sc_bytes = M * (K // 32) * 2
                            if write_bb:
                                raw_np = np.frombuffer(mm, dtype=np.uint8, count=n_bytes, offset=f_off)
                                w_q4, w_sc = _quantize_w4_g32_cpu(_dequant_q8_0_cpu_np(raw_np, M, K))
                                del raw_np
                                q4_off = _write_aligned_len(q4_bytes, w_q4.numpy().tobytes())
                                sc_off = _write_aligned_len(sc_bytes, w_sc.view(torch.uint8).numpy().tobytes())
                            else:
                                q4_off = _write_aligned_len(q4_bytes)
                                sc_off = _write_aligned_len(sc_bytes)
                            hc_w4_meta.append({
                                "layer": lid,
                                "key": suffix,
                                "q4_offset": q4_off,
                                "q4_shape": [M, K // 2],
                                "q4_bytes": q4_bytes,
                                "sc_offset": sc_off,
                                "sc_shape": [M, K // 32],
                                "sc_bytes": sc_bytes,
                            })
                            continue

                        if suffix == "ffn_gate_inp.weight" and ttype == "F32":
                            pt_shape = list(reversed(shape))
                            rb_bytes = int(np.prod(pt_shape)) * 2
                            if write_bb:
                                raw_f32 = np.frombuffer(mm, dtype=np.float32, count=n_bytes // 4, offset=f_off)
                                w_bf16 = torch.from_numpy(raw_f32.copy()).reshape(*pt_shape).to(torch.bfloat16).contiguous()
                                del raw_f32
                                r_off = _write_aligned_len(rb_bytes, w_bf16.view(torch.uint8).numpy().tobytes())
                            else:
                                r_off = _write_aligned_len(rb_bytes)
                            router_bf16_meta.append({
                                "layer": lid,
                                "offset": r_off,
                                "shape": pt_shape,
                                "n_bytes": rb_bytes,
                            })
                            continue
                    else:
                        if name in ("output_hc_down.weight", "output_hc_up.weight") and ttype == "Q8_0":
                            K, M = shape[0], shape[1]
                            q4_bytes = M * (K // 2)
                            sc_bytes = M * (K // 32) * 2
                            if write_bb:
                                raw_np = np.frombuffer(mm, dtype=np.uint8, count=n_bytes, offset=f_off)
                                w_q4, w_sc = _quantize_w4_g32_cpu(_dequant_q8_0_cpu_np(raw_np, M, K))
                                del raw_np
                                q4_off = _write_aligned_len(q4_bytes, w_q4.numpy().tobytes())
                                sc_off = _write_aligned_len(sc_bytes, w_sc.view(torch.uint8).numpy().tobytes())
                            else:
                                q4_off = _write_aligned_len(q4_bytes)
                                sc_off = _write_aligned_len(sc_bytes)
                            hc_w4_meta.append({
                                "layer": -1,
                                "key": name,
                                "q4_offset": q4_off,
                                "q4_shape": [M, K // 2],
                                "q4_bytes": q4_bytes,
                                "sc_offset": sc_off,
                                "sc_shape": [M, K // 32],
                                "sc_bytes": sc_bytes,
                            })
                            continue

                    pad = _align_up(bb_cur) - bb_cur
                    if pad > 0:
                        if f_bb is not None:
                            f_bb.write(b"\x00" * pad)
                        bb_cur += pad
                    off_start = bb_cur
                    if f_bb is not None:
                        pos = 0
                        while pos < n_bytes:
                            sz = min(32 * 1024 * 1024, n_bytes - pos)
                            f_bb.write(mm[f_off + pos : f_off + pos + sz])
                            pos += sz
                    bb_cur += n_bytes
                    backbone_meta.append({
                        "name": name,
                        "offset": off_start,
                        "n_bytes": n_bytes,
                        "shape": shape,
                        "ggml_type": ttype,
                        "ggml_type_id": ttype_id,
                    })
            finally:
                if f_bb is not None:
                    f_bb.close()
            assert bb_path.stat().st_size == bb_cur, f"backbone_vram.bin size mismatch: {bb_path.stat().st_size} != {bb_cur}"

            if verbose:
                print(
                    f"  [3/5] Ready {bb_path.name} ({bb_cur / (1024**3):.3f} GiB, {len(hc_w4_meta)} pre-W4 HC) "
                    f"in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

            # 5c. native_vram_experts.bin (64 experts/layer contiguous!)
            nat_path = out_dir / "native_vram_experts.bin"
            nat_cur = 0
            write_nat = not (meta_only and nat_path.exists())
            f_nat = open(nat_path, "wb") if write_nat else None
            try:
                for il in range(n_layers):
                    v_list = hot_ids_by_layer[il]
                    for proj in EXPERT_PROJS:
                        t = routed_by_layer[il][proj]
                        K, N_out, n_exp = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
                        stride = int(t.n_bytes) // n_exp
                        f_off = int(t.data_offset)
                        off_start = nat_cur
                        if f_nat is not None:
                            for eid in v_list:
                                f_nat.write(mm[f_off + eid * stride : f_off + (eid + 1) * stride])
                        nat_cur += len(v_list) * stride
                        native_meta.append({
                            "layer": il,
                            "proj": proj,
                            "name": t.name,
                            "ggml_type": t.tensor_type.name,
                            "ggml_type_id": int(t.tensor_type),
                            "K": K,
                            "N_out": N_out,
                            "n_experts": n_exp,
                            "stride": stride,
                            "n_vram": len(v_list),
                            "offset": off_start,
                        })
            finally:
                if f_nat is not None:
                    f_nat.close()
            assert nat_path.stat().st_size == nat_cur, f"native_vram_experts.bin size mismatch: {nat_path.stat().st_size} != {nat_cur}"
            if verbose:
                print(
                    f"  [4/5] Ready {nat_path.name} ({nat_cur / (1024**3):.3f} GiB, {len(hot_ids_by_layer[0])}/L) "
                    f"in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

            # 5d. pinned_cold_experts.bin (48 experts/layer contiguous!)
            pin_path = out_dir / "pinned_cold_experts.bin"
            pin_cur = 0
            write_pin = not (meta_only and pin_path.exists())
            f_pin = open(pin_path, "wb") if write_pin else None
            try:
                for il in range(n_layers):
                    p_list = pinned_ids_by_layer[il]
                    for proj in EXPERT_PROJS:
                        t = routed_by_layer[il][proj]
                        K, N_out, n_exp = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
                        stride = int(t.n_bytes) // n_exp
                        f_off = int(t.data_offset)
                        off_start = pin_cur
                        if f_pin is not None:
                            for eid in p_list:
                                f_pin.write(mm[f_off + eid * stride : f_off + (eid + 1) * stride])
                        pin_cur += len(p_list) * stride
                        pinned_meta.append({
                            "layer": il,
                            "proj": proj,
                            "stride": stride,
                            "n_pinned": len(p_list),
                            "offset": off_start,
                        })
            finally:
                if f_pin is not None:
                    f_pin.close()
            assert pin_path.stat().st_size == pin_cur, f"pinned_cold_experts.bin size mismatch: {pin_path.stat().st_size} != {pin_cur}"
            if verbose:
                print(
                    f"  [5/5] Ready {pin_path.name} ({pin_cur / (1024**3):.3f} GiB, {len(pinned_ids_by_layer[0])}/L) "
                    f"in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
        finally:
            gc.collect()
            mm.close()

    del reader
    gc.collect()

    # 6. Write snapshot_meta.json
    w2_entries_compact = []
    for il in range(n_layers):
        for proj in EXPERT_PROJS:
            e = w2_entries_map[(il, proj)]
            w2_entries_compact.append({
                "layer": il,
                "proj": proj,
                "offset": int(e["offset_bytes"]),
                "stride": int(e["w2_stride_bytes"]),
                "n_w2": n_w2,
            })

    w2_total_bytes = os.path.getsize(w2_bin_path) - int(w2_payload_base)
    meta = {
        "version": 1,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "n_hot": len(hot_ids_by_layer[0]),
        "n_w2": n_w2,
        "n_pinned": len(pinned_ids_by_layer[0]),
        "w2_group_size": int(w2_hdr["group_size"]),
        "combined_vram_hit_rate": float(w2_hdr.get("combined_vram_hit_rate", 0.9984)),
        "w2_bin_path": str(w2_bin_path),
        "w2_payload_base": int(w2_payload_base),
        "w2_total_bytes": int(w2_total_bytes),
        "backbone_total_bytes": int(bb_cur),
        "native_total_bytes": int(nat_cur),
        "pinned_total_bytes": int(pin_cur),
        "config": config,
        "layer_kinds": {str(k): v for k, v in layer_kinds.items()},
        "shard2_meta": shard2_meta,
        "token_embd_meta": token_embd_meta,
        "hot_ids_by_layer": hot_ids_by_layer,
        "w2_ids_by_layer": w2_ids_by_layer,
        "pinned_ids_by_layer": pinned_ids_by_layer,
        "backbone_meta": backbone_meta,
        "hc_w4_meta": hc_w4_meta,
        "router_bf16_meta": router_bf16_meta,
        "native_meta": native_meta,
        "pinned_meta": pinned_meta,
        "w2_entries": w2_entries_compact,
    }
    meta_path = out_dir / "snapshot_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    elapsed = time.perf_counter() - t0
    free_after = shutil.disk_usage("E:\\").free / (1024 ** 3)
    if verbose:
        print(
            f"[FastCache Builder] DONE in {elapsed:.1f}s | Cache={(bb_cur + nat_cur + pin_cur + te_nbytes) / (1024**3):.2f} GiB | "
            f"E: free={free_after:.2f} GB",
            flush=True,
        )
    return meta


# ---------------------------------------------------------------------------
# Ultra-Fast Flat-Binary Loader (< 5 s cold load!)
# ---------------------------------------------------------------------------

class FastQwen4Loader:
    """Drop-in replacement for `Qwen4HybridLoader` loading flat-binary slabs in `< 5 s`!"""

    def __init__(
        self,
        cache_dir: str = DEFAULT_FAST_CACHE_DIR,
        device: str = "cuda:0",
        async_pinned: bool = True,
        verbose: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.cache_dir = Path(cache_dir)
        self.device = torch.device(device)
        self.async_pinned = bool(async_pinned)
        self.verbose = bool(verbose)
        self._pinned_thread: Optional[threading.Thread] = None
        self._pinned_ready = threading.Event()
        self._pinned_bg_time_s: float = 0.0

        meta_path = self.cache_dir / "snapshot_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Fast cache not found at {meta_path}. Run `python qwen4_fast_loader.py --build` first!"
            )

        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta: Dict[str, Any] = json.load(f)

        self.config: Dict[str, Any] = self.meta["config"]
        self.num_trunk_layers: int = int(self.meta["n_layers"])
        self.mtp_layer_idx: int = self.num_trunk_layers
        self.n_vram_experts_per_layer: int = int(self.meta["n_hot"])
        self.n_pinned_experts_per_layer: int = int(self.meta["n_pinned"])
        self.token_embd_on_cpu: bool = True
        self.output_weight_on_pinned: bool = False
        self.load_mtp: bool = False

        t_tok0 = time.perf_counter()
        self.tokenizer = FastQwen4Tokenizer.from_json_file(self.cache_dir / "tokenizer_fast.json")
        self.engram = FastSSDEngramReader(self.meta.get("shard2_meta"))
        t_tok_s = time.perf_counter() - t_tok0

        # Reusable double-buffered 64 MB pinned staging pair + async H2D stream
        stage_sz = 64 * 1024 * 1024
        stage_pair = (
            torch.empty((stage_sz,), dtype=torch.uint8, pin_memory=True),
            torch.empty((stage_sz,), dtype=torch.uint8, pin_memory=True),
        )
        h2d_stream = torch.cuda.Stream(device=self.device)

        # 1. token_embd.weight via zero-copy read-only mmap on CPU (< 0.002 s!)
        te_meta = self.meta["token_embd_meta"]
        self._te_file = open(self.cache_dir / "token_embd_cpu.bin", "rb")
        self._te_mm = mmap.mmap(self._te_file.fileno(), 0, access=mmap.ACCESS_READ)
        te_np = np.frombuffer(self._te_mm, dtype=np.uint8, count=int(te_meta["n_bytes"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            te_tensor = torch.from_numpy(te_np)
        self.globals: Dict[str, GGUFTensor] = {
            "token_embd.weight": GGUFTensor(
                name="token_embd.weight",
                data=te_tensor,
                shape=tuple(int(x) for x in te_meta["shape"]),
                ggml_type=str(te_meta["ggml_type"]),
                ggml_type_id=int(te_meta["ggml_type_id"]),
                n_bytes=int(te_meta["n_bytes"]),
            )
        }

        # 2. Stream backbone_vram.bin -> ONE contiguous GPU slab
        t_bb0 = time.perf_counter()
        self._backbone_slab = _stream_file_to_gpu_slab(
            self.cache_dir / "backbone_vram.bin",
            0,
            int(self.meta["backbone_total_bytes"]),
            self.device,
            stage_pair,
            h2d_stream,
        )
        t_bb_s = time.perf_counter() - t_bb0

        # 3. Stream native_vram_experts.bin -> ONE contiguous GPU slab
        t_nat0 = time.perf_counter()
        self._native_slab = _stream_file_to_gpu_slab(
            self.cache_dir / "native_vram_experts.bin",
            0,
            int(self.meta["native_total_bytes"]),
            self.device,
            stage_pair,
            h2d_stream,
        )
        t_nat_s = time.perf_counter() - t_nat0

        # 4. Stream cold_experts_w2_208.bin DIRECTLY IN-PLACE -> ONE contiguous GPU slab!
        t_w20 = time.perf_counter()
        self._w2_slab = _stream_file_to_gpu_slab(
            self.meta["w2_bin_path"],
            int(self.meta["w2_payload_base"]),
            int(self.meta["w2_total_bytes"]),
            self.device,
            stage_pair,
            h2d_stream,
        )
        t_w2_s = time.perf_counter() - t_w20

        # Free staging buffers before allocating 2.00 GiB Pinned RAM slab
        torch.cuda.synchronize(self.device)
        del stage_pair

        # 5. Allocate ONE contiguous Pinned RAM slab + register CUDA dev_ptr immediately;
        #    stream `pinned_cold_experts.bin` asynchronously in background thread when `async_pinned=True`!
        t_pin0 = time.perf_counter()
        pin_bytes = int(self.meta["pinned_total_bytes"])
        pin_alloc_bytes = (pin_bytes + 4095) & ~4095
        self._pinned_slab = torch.empty((pin_alloc_bytes,), dtype=torch.uint8, pin_memory=True)
        pinned_dev_base_all = get_pinned_host_device_pointer(self._pinned_slab)
        pin_file = self.cache_dir / "pinned_cold_experts.bin"

        if self.async_pinned:
            def _bg_fill_pinned() -> None:
                tb0 = time.perf_counter()
                try:
                    _fill_pinned_slab_from_file(self._pinned_slab, pin_file, pin_bytes)
                finally:
                    self._pinned_bg_time_s = time.perf_counter() - tb0
                    self._pinned_ready.set()

            self._pinned_thread = threading.Thread(target=_bg_fill_pinned, name="pinned-cold-loader", daemon=True)
            self._pinned_thread.start()
        else:
            _fill_pinned_slab_from_file(self._pinned_slab, pin_file, pin_bytes)
            self._pinned_ready.set()
        t_pin_s = time.perf_counter() - t_pin0

        # 6. Zero-copy slice all backbone, pre-W4 HC, BF16 router, Native, Pinned, and W2 views!
        t_slice0 = time.perf_counter()
        self.layers: Dict[int, Qwen4LayerWeights] = {}
        layer_kinds = self.meta["layer_kinds"]
        for il in range(self.num_trunk_layers):
            self.layers[il] = Qwen4LayerWeights(layer_idx=il, kind=str(layer_kinds[str(il)]))

        for bm in self.meta["backbone_meta"]:
            off = int(bm["offset"])
            nb = int(bm["n_bytes"])
            shape = tuple(int(x) for x in bm["shape"])
            ttype = str(bm["ggml_type"])
            ttype_id = int(bm["ggml_type_id"])
            raw = self._backbone_slab[off : off + nb]
            if ttype == "F32":
                data = raw.view(torch.float32).reshape(*reversed(shape))
            else:
                data = raw
            gt = GGUFTensor(
                name=str(bm["name"]),
                data=data,
                shape=shape,
                ggml_type=ttype,
                ggml_type_id=ttype_id,
                n_bytes=nb,
            )
            name = gt.name
            if name.startswith("blk."):
                parts = name.split(".")
                self.layers[int(parts[1])].backbone[".".join(parts[2:])] = gt
            else:
                self.globals[name] = gt

        # Pre-compressed W4_G32 HC tensors & pre-cast BF16 routers (zero-copy views into _backbone_slab!)
        self.prepacked_hc_w4: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.prepacked_output_hc_down_w4: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.prepacked_output_hc_up_w4: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        for hm in self.meta["hc_w4_meta"]:
            q4 = self._backbone_slab[hm["q4_offset"] : hm["q4_offset"] + hm["q4_bytes"]].view(*hm["q4_shape"])
            sc = self._backbone_slab[hm["sc_offset"] : hm["sc_offset"] + hm["sc_bytes"]].view(torch.float16).view(*hm["sc_shape"])
            il = int(hm["layer"])
            key = str(hm["key"])
            if il >= 0:
                self.prepacked_hc_w4[(il, key)] = (q4, sc)
            elif key == "output_hc_down.weight":
                self.prepacked_output_hc_down_w4 = (q4, sc)
            elif key == "output_hc_up.weight":
                self.prepacked_output_hc_up_w4 = (q4, sc)

        # Dummy placeholders so Qwen4MoEEngine._prepare_fast_weights() doesn't KeyError or re-quantize
        _empty_u8 = torch.empty((0,), device=self.device, dtype=torch.uint8)
        for gkey in ("output_hc_down.weight", "output_hc_up.weight"):
            if gkey not in self.globals:
                self.globals[gkey] = GGUFTensor(
                    name=gkey, data=_empty_u8, shape=(1,), ggml_type="W4_PREPACKED", ggml_type_id=-1, n_bytes=0
                )

        self.prepacked_router_w_bf16: Dict[int, torch.Tensor] = {}
        for rm in self.meta["router_bf16_meta"]:
            il = int(rm["layer"])
            w_bf16 = (
                self._backbone_slab[rm["offset"] : rm["offset"] + rm["n_bytes"]]
                .view(torch.bfloat16)
                .view(*rm["shape"])
            )
            self.prepacked_router_w_bf16[il] = w_bf16

        # Routed Experts (Native VRAM + Pinned RAM views + ptr_tables)
        nat_base_all = int(self._native_slab.data_ptr())
        hot_ids_by_layer = self.meta["hot_ids_by_layer"]
        pinned_ids_by_layer = self.meta["pinned_ids_by_layer"]
        pin_map = {(int(pm["layer"]), str(pm["proj"])): pm for pm in self.meta["pinned_meta"]}

        for nm in self.meta["native_meta"]:
            il = int(nm["layer"])
            proj = str(nm["proj"])
            stride = int(nm["stride"])
            n_vram = int(nm["n_vram"])
            n_exp = int(nm["n_experts"])
            nat_off = int(nm["offset"])
            vram_buf = self._native_slab[nat_off : nat_off + n_vram * stride].view(n_vram, stride)
            vram_base = nat_base_all + nat_off

            pm = pin_map[(il, proj)]
            n_pin = int(pm["n_pinned"])
            pin_off = int(pm["offset"])
            pinned_buf = self._pinned_slab[pin_off : pin_off + n_pin * stride].view(n_pin, stride) if n_pin > 0 else None
            pin_dev_base = pinned_dev_base_all + pin_off if n_pin > 0 else 0

            ptrs = np.full((n_exp,), vram_base, dtype=np.int64)
            is_vram_cpu = np.zeros((n_exp,), dtype=np.bool_)
            slot_idx_cpu = np.zeros((n_exp,), dtype=np.int32)
            for slot_i, eid in enumerate(hot_ids_by_layer[il]):
                ptrs[eid] = vram_base + slot_i * stride
                is_vram_cpu[eid] = True
                slot_idx_cpu[eid] = slot_i
            for slot_i, eid in enumerate(pinned_ids_by_layer[il]):
                ptrs[eid] = pin_dev_base + slot_i * stride
                is_vram_cpu[eid] = False
                slot_idx_cpu[eid] = slot_i

            het = HybridExpertTensor(
                name=str(nm["name"]),
                ggml_type=str(nm["ggml_type"]),
                ggml_type_id=int(nm["ggml_type_id"]),
                K=int(nm["K"]),
                N_out=int(nm["N_out"]),
                n_experts=n_exp,
                expert_stride_bytes=stride,
                n_vram=n_vram,
                n_pinned=n_pin,
                vram_buf=vram_buf,
                pinned_buf=pinned_buf,
                ptr_table=torch.from_numpy(ptrs).to(device=self.device, dtype=torch.int64),
            )
            het.is_vram_cpu = is_vram_cpu  # type: ignore[attr-defined]
            het.is_vram_gpu = torch.from_numpy(is_vram_cpu).to(self.device)  # type: ignore[attr-defined]
            het.slot_idx_cpu = slot_idx_cpu  # type: ignore[attr-defined]
            het._vram_base_ptr = vram_base  # type: ignore[attr-defined]
            het._pinned_dev_base_ptr = pin_dev_base  # type: ignore[attr-defined]
            self.layers[il].routed_experts[proj] = het

        # W2_G128 ptr_tables & is_w2 masks (zero-copy pointers into _w2_slab!)
        w2_base_all = int(self._w2_slab.data_ptr())
        w2_ids_by_layer = self.meta["w2_ids_by_layer"]
        w2_emap = {(int(e["layer"]), str(e["proj"])): e for e in self.meta["w2_entries"]}
        self.w2_group_size: int = int(self.meta["w2_group_size"])
        self.w2_ptr_tables: List[Dict[str, torch.Tensor]] = []
        self.is_w2_u8: List[torch.Tensor] = []

        n_exp = int(self.meta["n_experts"])
        for il in range(self.num_trunk_layers):
            w2_ids = w2_ids_by_layer[il]
            layer_ptrs: Dict[str, torch.Tensor] = {}
            for proj in EXPERT_PROJS:
                ent = w2_emap[(il, proj)]
                base_p = w2_base_all + int(ent["offset"])
                stride = int(ent["stride"])
                ptrs = np.zeros((n_exp,), dtype=np.int64)
                for slot_i, eid in enumerate(w2_ids):
                    ptrs[eid] = base_p + slot_i * stride
                layer_ptrs[proj] = torch.from_numpy(ptrs).to(device=self.device, dtype=torch.int64)
            self.w2_ptr_tables.append(layer_ptrs)

            is_w2_np = np.zeros((n_exp,), dtype=np.uint8)
            for eid in w2_ids:
                is_w2_np[eid] = 1
            self.is_w2_u8.append(torch.from_numpy(is_w2_np).to(self.device))

        torch.cuda.synchronize(self.device)
        t_slice_s = time.perf_counter() - t_slice0
        self.load_time_s = time.perf_counter() - t0
        self.timing_breakdown = {
            "tokenizer_s": round(t_tok_s, 3),
            "backbone_h2d_s": round(t_bb_s, 3),
            "native_exp_h2d_s": round(t_nat_s, 3),
            "w2_exp_h2d_s": round(t_w2_s, 3),
            "pinned_ram_s": round(t_pin_s, 3),
            "slice_ptrs_s": round(t_slice_s, 3),
            "total_loader_s": round(self.load_time_s, 3),
        }

        self.stats = {
            "load_time_s": round(self.load_time_s, 3),
            "vram_allocated_mb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 2), 1),
            "vram_reserved_mb": round(torch.cuda.memory_reserved(self.device) / (1024 ** 2), 1),
            "backbone_vram_mb": round(int(self.meta["backbone_total_bytes"]) / (1024 ** 2), 1),
            "routed_vram_mb": round(int(self.meta["native_total_bytes"]) / (1024 ** 2), 1),
            "w2_vram_mb": round(int(self.meta["w2_total_bytes"]) / (1024 ** 2), 1),
            "routed_pinned_ram_mb": round(int(self.meta["pinned_total_bytes"]) / (1024 ** 2), 1),
            "total_pinned_ram_mb": round(int(self.meta["pinned_total_bytes"]) / (1024 ** 2), 1),
            "n_vram_experts_per_layer": self.n_vram_experts_per_layer,
            "n_w2_experts_per_layer": int(self.meta["n_w2"]),
            "n_pinned_experts_per_layer": self.n_pinned_experts_per_layer,
            "num_trunk_layers": self.num_trunk_layers,
            "ssd_engram_available": self.engram.available,
            "vocab_size": self.tokenizer.vocab_size,
        }
        if self.verbose:
            print(
                f"[FastQwen4Loader] Loaded 208/256 VRAM + 48/256 Pinned in {self.load_time_s:.2f}s "
                f"(tok={t_tok_s:.2f}s, bb={t_bb_s:.2f}s, nat={t_nat_s:.2f}s, w2={t_w2_s:.2f}s, "
                f"pin={t_pin_s:.2f}s, ptrs={t_slice_s:.2f}s) | "
                f"VRAM={self.stats['vram_allocated_mb']/1024:.3f} GiB | Pin={self.stats['total_pinned_ram_mb']/1024:.3f} GiB",
                flush=True,
            )

    def wait_pinned_ready(self) -> float:
        """Block until the background Tier-3 Pinned-RAM loader thread finishes (returns bg load seconds)."""
        if self._pinned_thread is not None:
            self._pinned_thread.join()
        return self._pinned_bg_time_s

    def close(self) -> None:
        self.wait_pinned_ready()
        self.engram.close()
        if getattr(self, "_te_mm", None) is not None:
            try:
                self._te_mm.close()
            except Exception:
                pass
            self._te_mm = None
        if getattr(self, "_te_file", None) is not None:
            try:
                self._te_file.close()
            except Exception:
                pass
            self._te_file = None


# ---------------------------------------------------------------------------
# Wave 25 Fast-Load + W2_G128 v3 + 208/256 VRAM + 2-Graph CUDAGraph Engine
# ---------------------------------------------------------------------------

class FastQwen4Wave25Engine:
    """Wave 25: `< 8 s` Cold Startup + `208/256` VRAM (`99.84%` hit rate) + `W2_G128 v3` + Wave 23 Fused Split-Reduce!"""

    def __init__(
        self,
        cache_dir: str = DEFAULT_FAST_CACHE_DIR,
        max_ctx: int = 131072,
        cold_prune_tau: float = 0.14,
        keep_exact_top: int = 1,
        top6_mass: float = 0.80,
        min_k: int = 4,
        qsa_top_k: int = 2048,
        use_w2_v3: bool = True,
        async_pinned: bool = True,
        c2f_lm_head_path: str = C2F_128_PATH,
        device: str = "cuda:0",
        verbose: bool = True,
    ) -> None:
        from engine_qwen4 import Qwen4MoEEngine
        from qwen4_wave17_w2cold_2graph import _get_w17_module

        t_all0 = time.perf_counter()
        self.max_ctx = int(max_ctx)
        self.use_w2_v3 = bool(use_w2_v3)
        self.verbose = bool(verbose)

        # 1. Ultra-fast flat-binary slab load (Win32 NO_BUFFERING + Async Background Tier-3 Pinned!)
        loader = FastQwen4Loader(cache_dir=cache_dir, device=device, async_pinned=async_pinned, verbose=verbose)

        # 2. Construct Qwen4MoEEngine (0 re-quantization because W4 HC & BF16 routers are pre-packed!)
        t_eng0 = time.perf_counter()
        has_c2f = os.path.exists(c2f_lm_head_path)
        self.engine = Qwen4MoEEngine(
            loader=loader,
            vram_expert_budget_gb=2.7,
            max_ctx=self.max_ctx,
            load_mtp=False,
            token_embd_on_cpu=True,
            output_weight_on_pinned=False,
            kv_mode="int4",
            use_dp4a=True,
            compress_hc_w4=False,      # Already pre-packed in backbone_vram.bin!
            compress_backbone_w4=False,
            use_wave8_ultra=True,
            use_wave10_fusions=True,
            vram_router_mode="exact",
            cold_prune_tau=float(cold_prune_tau),
            keep_exact_top=int(keep_exact_top),
            adaptive_topk_tau=(float(top6_mass) if float(top6_mass) > 0.0 else 1.0),
            adaptive_topk_min_k=int(min_k),
            qsa_top_k=int(qsa_top_k),
            use_c2f_lm_head=has_c2f,
            c2f_lm_head_path=c2f_lm_head_path,
            device=device,
            verbose=verbose,
        )
        self.engine._owns_loader = True

        # Attach pre-packed W4_G32 HC & BF16 router zero-copy views
        self.engine.hc_w4.update(loader.prepacked_hc_w4)
        self.engine.output_hc_down_w4 = loader.prepacked_output_hc_down_w4
        self.engine.output_hc_up_w4 = loader.prepacked_output_hc_up_w4
        self.engine.router_w_bf16.update(loader.prepacked_router_w_bf16)

        # Refresh VRAM masks = Native (64) + W2_G128 (144) = 208/256 IN VRAM!
        self.engine._refresh_vram_masks()
        self.w2_group_size = loader.w2_group_size
        self._w2_ptr_tables = loader.w2_ptr_tables
        self._is_w2_u8 = loader.is_w2_u8
        for il in range(self.engine.n_layers):
            self.engine._is_vram_u8[il] = torch.clamp(
                self.engine._is_vram_u8[il] + self._is_w2_u8[il], max=1
            ).to(torch.uint8).contiguous()

        # Pre-allocate static dispatch & W2 scratch buffers
        dev = self.device
        k_max = self.engine.top_k
        self._nat_ptrs_g = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._nat_ptrs_u = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._nat_ptrs_d = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._nat_slot_map = torch.empty((k_max,), device=dev, dtype=torch.int32)
        self._d_n_nat = torch.zeros((1,), device=dev, dtype=torch.int32)

        self._w2_ptrs_g = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w2_ptrs_u = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w2_ptrs_d = torch.empty((k_max,), device=dev, dtype=torch.int64)
        self._w2_slot_map = torch.empty((k_max,), device=dev, dtype=torch.int32)
        self._d_n_w2 = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._d_w2_hits_accum = torch.zeros((1,), device=dev, dtype=torch.int32)

        self._nat_down = torch.empty((k_max, self.engine.n_embd), device=dev, dtype=torch.bfloat16)
        self._w2_act_q8 = torch.empty((k_max, (self.engine.n_ff_exp // 32) * 36), device=dev, dtype=torch.uint8)
        self._w2_down = torch.empty((k_max, self.engine.n_embd), device=dev, dtype=torch.bfloat16)

        self._pool = None
        self._g_l0: Optional[torch.cuda.CUDAGraph] = None
        self._g_l1_to_39_full: Optional[torch.cuda.CUDAGraph] = None
        self._g_l1_to_39_c2f: Optional[torch.cuda.CUDAGraph] = None
        self._captured: bool = False
        _ = _get_w17_module()

        t_eng_s = time.perf_counter() - t_eng0
        self.load_time_s = time.perf_counter() - t_all0
        self.loader_timing = dict(loader.timing_breakdown)
        self.loader_timing["engine_init_s"] = round(t_eng_s, 3)
        self.loader_timing["total_init_before_graph_s"] = round(self.load_time_s, 3)

        self.w2_tier_stats = {
            "w2_group_size": self.w2_group_size,
            "native_vram_per_layer": loader.n_vram_experts_per_layer,
            "w2_vram_per_layer": int(loader.meta["n_w2"]),
            "total_vram_per_layer": loader.n_vram_experts_per_layer + int(loader.meta["n_w2"]),
            "pinned_per_layer": loader.n_pinned_experts_per_layer,
            "w2_vram_gb": round(int(loader.meta["w2_total_bytes"]) / (1024 ** 3), 3),
            "combined_vram_hit_rate": float(loader.meta["combined_vram_hit_rate"]),
        }

    @property
    def device(self) -> torch.device:
        return self.engine.device

    def _run_moe_ffn_wave25(
        self,
        il: int,
        cur: torch.Tensor,
        ffn_inject: torch.Tensor,
        next_w_norm: Optional[torch.Tensor],
    ) -> None:
        from fused_arch_kernels import moe_router_topk_vram_aware
        from fused_moe_w4_kernels import moe_fused_gate_up_swiglu_q8_1
        from fused_native_wave10_kernels import shexp_q5k_dual_gate_up_swiglu_q8_1
        from ggml_gemv_kernels import GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, moe_batched_gemv_gguf_q8_1, quantize_x_q8_1
        from qwen4_cold_w2_kernels import moe_batched_fused_gate_up_swiglu_w2_dp4a, moe_batched_gemv_w2_dp4a
        from qwen4_cold_w2_v3_kernels import moe_batched_fused_gate_up_swiglu_w2_v3, moe_batched_gemv_w2_v3
        from qwen4_native_down_turbo import moe_native_down_k512_turbo
        from qwen4_ops_kernels import moe_router_topk, moe_swiglu_fuse
        from qwen4_wave17_w2cold_2graph import _get_w17_module, moe_reduce_split_nat_w2_hc_rmsnorm_q8_1

        eng = self.engine
        lw = eng.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts
        k_max = eng.top_k

        # 1. Router (208/256 experts in fast VRAM!)
        topk_ids = eng._topk_ids[:k_max]
        topk_weights = eng._topk_weights[:k_max]
        w_router_bf16 = eng.router_w_bf16[il]
        torch.mv(w_router_bf16, cur, out=eng._router_logits_bf16)
        eng._router_logits.copy_(eng._router_logits_bf16)

        if eng.cold_prune_tau <= 0.0 and eng.vram_router_mode == "exact" and eng.adaptive_topk_tau >= 1.0:
            moe_router_topk(
                eng._router_logits, top_k=k_max, renorm=True, weights_scale=1.0,
                topk_ids=topk_ids, topk_weights=topk_weights,
            )
            dk_arg: Optional[torch.Tensor] = None
        else:
            moe_router_topk_vram_aware(
                eng._router_logits,
                is_vram_mask=eng._is_vram_u8[il],
                top_k=k_max,
                min_k=eng.adaptive_topk_min_k,
                tau_cum=eng.adaptive_topk_tau,
                vram_only_tail=False,
                keep_top1_exact=True,
                vram_bonus=0.0,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                d_k_active=eng._d_k_active,
                d_k_accum=eng._d_k_accum,
                cold_prune_tau=eng.cold_prune_tau,
                keep_exact_top=eng.keep_exact_top,
            )
            dk_arg = eng._d_k_active

        # 2. 1-warp zero-sync split Native vs W2_G128
        ht_g = exps["ffn_gate_exps.weight"]
        ht_u = exps["ffn_up_exps.weight"]
        ht_d = exps["ffn_down_exps.weight"]
        w2_ptrs = self._w2_ptr_tables[il]

        _get_w17_module().get_kernel("moe_split_native_w2_kernel").launch(
            (1,),
            (32,),
            (
                topk_ids,
                dk_arg if dk_arg is not None else 0,
                self._is_w2_u8[il],
                ht_g.ptr_table,
                ht_u.ptr_table,
                ht_d.ptr_table,
                w2_ptrs["ffn_gate_exps.weight"],
                w2_ptrs["ffn_up_exps.weight"],
                w2_ptrs["ffn_down_exps.weight"],
                self._nat_ptrs_g,
                self._nat_ptrs_u,
                self._nat_ptrs_d,
                self._nat_slot_map,
                self._d_n_nat,
                self._w2_ptrs_g,
                self._w2_ptrs_u,
                self._w2_ptrs_d,
                self._w2_slot_map,
                self._d_n_w2,
                self._d_w2_hits_accum,
                int(k_max),
            ),
        )

        # 3A. Native experts
        moe_fused_gate_up_swiglu_q8_1(
            self._nat_ptrs_g, self._nat_ptrs_u, eng._x_q8_2048, eng._moe_act_q8[:k_max],
            ht_g.ggml_type_id, N_out=ht_g.N_out, K=ht_g.K, top_k=k_max, d_k_active=self._d_n_nat,
        )
        if ht_d.ggml_type_id == GGML_TYPE_Q4_K and ht_d.K == 512:
            moe_native_down_k512_turbo(
                None, eng._moe_act_q8[:k_max], None, self._nat_down,
                ht_d.ggml_type_id, ht_d.N_out, ht_d.K, k_max, 0,
                ptr_table=self._nat_ptrs_d, d_k_active=self._d_n_nat,
            )
        else:
            moe_batched_gemv_gguf_q8_1(
                None, eng._moe_act_q8[:k_max], None, self._nat_down,
                ht_d.ggml_type_id, ht_d.N_out, ht_d.K, k_max, 0,
                ptr_table=self._nat_ptrs_d, d_k_active=self._d_n_nat,
            )

        # 3B. W2_G128 v3 (or v2) experts!
        if self.use_w2_v3:
            moe_batched_fused_gate_up_swiglu_w2_v3(
                self._w2_ptrs_g, self._w2_ptrs_u, eng._x_q8_2048, self._w2_act_q8,
                N_out=ht_g.N_out, K=ht_g.K, top_k=k_max, group_size=self.w2_group_size,
                d_k_active=self._d_n_w2,
            )
            moe_batched_gemv_w2_v3(
                self._w2_ptrs_d, self._w2_act_q8, self._w2_down,
                N_out=ht_d.N_out, K=ht_d.K, top_k=k_max, group_size=self.w2_group_size,
                x_is_per_slot=True, d_k_active=self._d_n_w2,
            )
        else:
            moe_batched_fused_gate_up_swiglu_w2_dp4a(
                self._w2_ptrs_g, self._w2_ptrs_u, eng._x_q8_2048, self._w2_act_q8,
                N_out=ht_g.N_out, K=ht_g.K, top_k=k_max, group_size=self.w2_group_size,
                d_k_active=self._d_n_w2,
            )
            moe_batched_gemv_w2_dp4a(
                self._w2_ptrs_d, self._w2_act_q8, self._w2_down,
                N_out=ht_d.N_out, K=ht_d.K, top_k=k_max, group_size=self.w2_group_size,
                x_is_per_slot=True, d_k_active=self._d_n_w2,
            )

        # 4. Shared Expert
        t_gsh = bb["ffn_gate_shexp.weight"]
        t_ush = bb["ffn_up_shexp.weight"]
        if t_gsh.ggml_type_id == GGML_TYPE_Q5_K and t_ush.ggml_type_id == GGML_TYPE_Q5_K:
            shexp_q5k_dual_gate_up_swiglu_q8_1(
                t_gsh.data, t_ush.data, eng._x_q8_2048, eng._x_q8_512,
                out_act_bf16=None, N_out=eng.n_ff_shexp, K=eng.n_embd,
            )
        else:
            eng._gemv_backbone_w45(il, "ffn_gate_shexp.weight", cur, eng._x_q8_2048, eng._sh_gate, eng.n_ff_shexp, eng.n_embd)
            eng._gemv_backbone_w45(il, "ffn_up_shexp.weight", cur, eng._x_q8_2048, eng._sh_up, eng.n_ff_shexp, eng.n_embd)
            moe_swiglu_fuse(eng._sh_gate, eng._sh_up, out=eng._sh_act)
            quantize_x_q8_1(eng._sh_act, eng._x_q8_512)
        eng._gemv_backbone_w45(il, "ffn_down_shexp.weight", eng._sh_act, eng._x_q8_512, eng._sh_down, eng.n_embd, eng.n_ff_shexp)

        # 5. Wave 23 Zero-Loss Fused Split-Reduce
        moe_reduce_split_nat_w2_hc_rmsnorm_q8_1(
            nat_down=self._nat_down,
            nat_slot_map=self._nat_slot_map,
            d_n_nat=self._d_n_nat,
            w2_down=self._w2_down,
            w2_slot_map=self._w2_slot_map,
            d_n_w2=self._d_n_w2,
            topk_weights=topk_weights,
            sh_down=eng._sh_down,
            sh_gate_w=bb["ffn_gate_inp_shexp.weight"].data,
            cur_bf16=cur,
            res_hc=eng._res_hc,
            ffn_inject=ffn_inject,
            next_w_norm=next_w_norm,
            out_xn=(eng._hc_xn if next_w_norm is not None else None),
            out_xn_q8_1=(eng._x_q8_8192 if next_w_norm is not None else None),
            eps=eng.eps,
        )

    def _run_layer0(self) -> None:
        from fused_arch_kernels import hc_combine_and_rmsnorm_q8_1
        from ggml_gemv_kernels import quantize_x_q8_1
        from qwen4_ops_kernels import hc_rms_norm

        eng = self.engine
        hc_rms_norm(eng._res_hc, eng.hc_attn_norm_bf16[0], eps=eng.eps, out=eng._hc_xn)
        quantize_x_q8_1(eng._hc_xn.view(-1), eng._x_q8_8192)
        cur, attn_inj = eng._hc_pre_from_xn_q8_wave8(0, "hc_attn_down_inject.weight", "hc_attn_up.weight")
        attn_out = eng._run_deltanet_layer_wave8(0, cur)
        hc_combine_and_rmsnorm_q8_1(
            eng._res_hc, attn_out, attn_inj, eng.hc_ffn_norm_bf16[0],
            out_xn=eng._hc_xn, out_xn_q8_1=eng._x_q8_8192, eps=eng.eps,
        )
        cur, ffn_inj = eng._hc_pre_from_xn_q8_wave8(0, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
        self._run_moe_ffn_wave25(0, cur, ffn_inject=ffn_inj, next_w_norm=None)

    def _run_1_to_39(self, use_c2f: bool) -> None:
        from fused_arch_kernels import hc_combine_and_rmsnorm_q8_1, hc_w4_up_and_mix_pre
        from fused_native_wave10_kernels import hc_w4_down_silu_q8_1
        from ggml_gemv_kernels import quantize_x_q8_1
        from qwen4_ops_kernels import advance_d_pos, hc_rms_norm

        eng = self.engine
        if 1 in eng.ple_layers:
            eng._run_ple_engram_from_static_gpu(1)

        hc_rms_norm(eng._res_hc, eng.hc_attn_norm_bf16[1], eps=eng.eps, out=eng._hc_xn)
        quantize_x_q8_1(eng._hc_xn.view(-1), eng._x_q8_8192)

        for il in range(1, eng.n_layers):
            cur, attn_inj = eng._hc_pre_from_xn_q8_wave8(il, "hc_attn_down_inject.weight", "hc_attn_up.weight")
            if eng.loader.layers[il].kind == "DeltaNet":
                attn_out = eng._run_deltanet_layer_wave8(il, cur)
            else:
                attn_out = eng._run_qsa_layer_wave8(il, cur)

            hc_combine_and_rmsnorm_q8_1(
                eng._res_hc, attn_out, attn_inj, eng.hc_ffn_norm_bf16[il],
                out_xn=eng._hc_xn, out_xn_q8_1=eng._x_q8_8192, eps=eng.eps,
            )
            cur, ffn_inj = eng._hc_pre_from_xn_q8_wave8(il, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
            next_norm = eng.hc_attn_norm_bf16[il + 1] if (il + 1 < eng.n_layers) else eng.output_hc_norm_bf16
            self._run_moe_ffn_wave25(il, cur, ffn_inject=ffn_inj, next_w_norm=next_norm)

        advance_d_pos(eng._d_pos)

        assert eng.output_hc_down_w4 is not None and eng.output_hc_up_w4 is not None
        hc_w4_down_silu_q8_1(
            eng.output_hc_down_w4[0], eng.output_hc_down_w4[1],
            eng._x_q8_8192, eng._x_q8_256,
            out_inject_f32=None, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
        )
        hc_w4_up_and_mix_pre(
            eng.output_hc_up_w4[0], eng.output_hc_up_w4[1], eng._x_q8_256, eng._hc_xn,
            out_cur=eng._cur, out_cur_q8_1=eng._x_q8_2048,
        )

        if use_c2f and eng._c2f_head is not None:
            top1_id, _, _ = eng._c2f_head.forward(
                eng._cur, eng._lm_head.data, eng._lm_head.ggml_type_id, lm_head_dev_ptr=0
            )
            eng._argmax_out.copy_(top1_id)
        else:
            eng._gemv_maybe_dp4a(eng._lm_head, eng._cur, eng._x_q8_2048, eng._logits, eng.vocab_size, eng.n_embd)
            torch.argmax(eng._logits, dim=0, keepdim=True, out=eng._argmax_out)

    @torch.inference_mode()
    def capture_graphs(self, capture_c2f: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        eng = self.engine
        has_c2f = bool(capture_c2f and eng._c2f_head is not None)

        vram_before = torch.cuda.memory_allocated(self.device)
        eng.reset_state()
        eng._ple_emb_gpu.zero_()
        emb = eng._embed_token_bf16(100)
        eng._res_hc.copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))

        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                self._run_layer0()
                self._run_1_to_39(use_c2f=False)
                if has_c2f:
                    eng._d_pos.zero_()
                    self._run_1_to_39(use_c2f=True)
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)

        self._g_l0 = None
        self._g_l1_to_39_full = None
        self._g_l1_to_39_c2f = None
        self._pool = None
        torch.cuda.empty_cache()

        self._pool = torch.cuda.graph_pool_handle()

        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g0, pool=self._pool):
                self._run_layer0()
        self._g_l0 = g0

        g1_full = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g1_full, pool=self._pool):
                self._run_1_to_39(use_c2f=False)
        self._g_l1_to_39_full = g1_full

        n_graphs = 2
        if has_c2f:
            g1_c2f = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream):
                with torch.cuda.graph(g1_c2f, pool=self._pool):
                    self._run_1_to_39(use_c2f=True)
            self._g_l1_to_39_c2f = g1_c2f
            n_graphs += 1

        torch.cuda.synchronize(self.device)
        self._captured = True
        eng.reset_state()
        self._d_w2_hits_accum.zero_()
        torch.cuda.empty_cache()

        elapsed_s = time.perf_counter() - t0
        vram_delta_mb = (torch.cuda.memory_allocated(self.device) - vram_before) / (1024 ** 2)
        if self.verbose:
            print(
                f"[Wave25 2-Graph] Captured {n_graphs} graphs in {elapsed_s:.2f}s | Pool delta={vram_delta_mb:.1f} MB",
                flush=True,
            )
        return {"capture_time_s": round(elapsed_s, 3), "n_graphs": n_graphs, "vram_delta_mb": round(vram_delta_mb, 1)}

    def set_routing(self, top_mass: float, min_k: int = 4, qsa_top_k: int = 2048) -> None:
        self.engine.adaptive_topk_min_k = int(min_k)
        self.engine.adaptive_topk_tau = float(top_mass) if float(top_mass) > 0.0 else 1.0
        self.engine.qsa_top_k = int(qsa_top_k)

    def vram_report(self) -> Dict[str, Any]:
        alloc_gb = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        res_gb = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
        pinned_gb = self.engine.loader.stats["total_pinned_ram_mb"] / 1024.0
        return {
            "vram_allocated_gb": round(alloc_gb, 3),
            "vram_reserved_gb": round(res_gb, 3),
            "pinned_ram_gb": round(pinned_gb, 3),
        }

    def seed_kv_context(self, target_ctx: int) -> None:
        self.engine.seed_kv_context(target_ctx)

    @torch.inference_mode()
    def decode_step(self, token_id: int, use_c2f: bool = False) -> int:
        from qwen4_ops_kernels import ple_ngram_hash_host

        assert self._captured
        eng = self.engine

        ple_future = None
        if eng.ple_layers and eng.loader.engram.available and eng.ple_head_vocab_sizes:
            row_ids = ple_ngram_hash_host(
                int(token_id), eng.prev_tokens, eng.ple_ngram, eng.ple_heads_per_ngram,
                eng.ple_eos_token_id, eng.ple_multipliers, eng.ple_head_vocab_sizes, eng.ple_head_offsets,
            )
            ple_future = eng._ple_executor.submit(eng.loader.engram.gather_ple_rows, row_ids)

        emb = eng._embed_token_bf16(int(token_id))
        eng._res_hc.copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))

        assert self._g_l0 is not None
        self._g_l0.replay()

        if ple_future is not None:
            ple_f32 = ple_future.result()
            eng._ple_emb_gpu.copy_(ple_f32.reshape(eng.n_embd).to(dtype=torch.bfloat16), non_blocking=True)
        else:
            eng._ple_emb_gpu.zero_()

        g1 = self._g_l1_to_39_c2f if (use_c2f and self._g_l1_to_39_c2f is not None) else self._g_l1_to_39_full
        assert g1 is not None
        g1.replay()

        eng.prev_tokens.append(int(token_id))
        if len(eng.prev_tokens) > eng.ple_ngram:
            eng.prev_tokens = eng.prev_tokens[-eng.ple_ngram :]
        eng.cur_pos += 1
        return int(eng._argmax_out.item())

    @torch.inference_mode()
    def generate_from_ids(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 128,
        use_c2f: bool = False,
    ) -> Dict[str, Any]:
        assert self._captured
        eng = self.engine
        eng.reset_state()
        eng._d_k_accum.zero_()
        self._d_w2_hits_accum.zero_()
        tok = eng.loader.tokenizer

        t_pf0 = time.perf_counter()
        next_id = prompt_ids[-1]
        for tid in prompt_ids:
            next_id = self.decode_step(tid, use_c2f=use_c2f)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        eng._d_k_accum.zero_()
        self._d_w2_hits_accum.zero_()
        gen_ids: List[int] = [next_id]
        t_dec0 = time.perf_counter()
        if next_id != tok.eos_token_id:
            for _ in range(1, max_new_tokens):
                next_id = self.decode_step(gen_ids[-1], use_c2f=use_c2f)
                gen_ids.append(next_id)
                if next_id == tok.eos_token_id:
                    break
        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0

        n_dec = max(1, len(gen_ids) - 1)
        tok_s = n_dec / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / n_dec
        k_avg = round(float(eng._d_k_accum.item()) / float(n_dec * eng.n_layers), 2)
        w2_hits = round(float(self._d_w2_hits_accum.item()) / float(n_dec * eng.n_layers), 2)

        return {
            "use_c2f": bool(use_c2f),
            "generated_text": tok.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "k_avg": k_avg,
            "w2_hits_per_layer": w2_hits,
            "vram_gb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
            "vram_reserved_gb": round(torch.cuda.memory_reserved(self.device) / (1024 ** 3), 3),
            "pinned_ram_gb": round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        }

    def wait_pinned_ready(self) -> float:
        return self.engine.loader.wait_pinned_ready()

    def close(self) -> None:
        self.engine.close()


def load_tok_file(path: str | Path) -> List[int]:
    """Load comma- or whitespace-separated token IDs from `E:\\strata_bench\\prompts\\*.tok`."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    return [int(x) for x in re.split(r"[,\s]+", raw) if x]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wave 25 Flat-Binary Fast Cache Builder & Cold-Load Tester")
    parser.add_argument("--build", action="store_true", help="Build flat-binary snapshot cache under E:\\models\\qwen4_fast_cache\\")
    parser.add_argument("--meta-only", action="store_true", help="Only write snapshot_meta.json reusing existing .bin slabs")
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_FAST_CACHE_DIR)
    parser.add_argument("--w2-bin", type=str, default=DEFAULT_W2_208_BIN)
    args = parser.parse_args()
    if args.build or args.meta_only:
        build_fast_cache(cache_dir=args.cache_dir, w2_bin_path=args.w2_bin, meta_only=args.meta_only, verbose=True)
    else:
        print("Use --build to create the flat-binary snapshot cache under E:\\models\\qwen4_fast_cache\\.")


__all__ = [
    "DEFAULT_FAST_CACHE_DIR",
    "DEFAULT_W2_208_BIN",
    "FastQwen4Tokenizer",
    "FastSSDEngramReader",
    "FastQwen4Loader",
    "FastQwen4Wave25Engine",
    "build_fast_cache",
    "load_tok_file",
]
