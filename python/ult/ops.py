"""Typed ctypes bindings to the AOT-compiled `ult_kernels` CUDA C ABI.

Zero inline CUDA strings: every GPU operator dispatches directly to the compiled
`ult_kernels.dll` / `libult_kernels.so` shared library on the active PyTorch CUDA stream.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, List, Optional

import torch

from .config import resolve_lib_path


class UltStatus(IntEnum):
    """Status codes matching `ult_status_t` in `include/ult/core/ult_status.h`."""

    OK = 0
    ERR_INVALID_ARG = 1
    ERR_CUDA = 2
    ERR_OOM = 3
    ERR_UNSUPPORTED = 4
    ERR_NOT_IMPLEMENTED = 5


class UltError(RuntimeError):
    """Exception raised when a `ult_kernels` C API call returns a non-zero status."""

    def __init__(self, status: int, message: str) -> None:
        self.status = UltStatus(status) if status in UltStatus._value2member_map_ else status
        super().__init__(message)


class _UltDeviceInfoC(ctypes.Structure):
    """C struct matching `ult_device_info_t` in `include/ult/core/ult_types.h`."""

    _fields_ = [
        ("device_id", ctypes.c_int),
        ("sm_major", ctypes.c_int),
        ("sm_minor", ctypes.c_int),
        ("multiprocessor_count", ctypes.c_int),
        ("warp_size", ctypes.c_int),
        ("total_global_mem", ctypes.c_size_t),
        ("shared_mem_per_block", ctypes.c_size_t),
        ("name", ctypes.c_char * 256),
    ]


@dataclass(frozen=True)
class UltDeviceInfo:
    """CUDA device properties returned by :func:`ult_device_info`."""

    device_id: int
    sm_major: int
    sm_minor: int
    multiprocessor_count: int
    warp_size: int
    total_global_mem: int
    shared_mem_per_block: int
    name: str

    @property
    def compute_capability(self) -> str:
        return f"sm_{self.sm_major}{self.sm_minor}"


_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_PATH_CACHE: Optional[Path] = None
_DLL_DIR_HANDLES: List[Any] = []


def _register_windows_dll_dirs(lib_path: Path) -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    dirs: List[Path] = [lib_path.parent]
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        dirs.append(Path(cuda_path) / "bin")
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.is_dir():
        dirs.append(torch_lib)
    for d in dirs:
        if d.is_dir():
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(d)))
            except OSError:
                pass


def _bind_signatures(lib: ctypes.CDLL) -> None:
    # Phase 1: Core runtime & normalization ABI
    lib.ult_status_str.argtypes = [ctypes.c_int]
    lib.ult_status_str.restype = ctypes.c_char_p

    lib.ult_version.argtypes = []
    lib.ult_version.restype = ctypes.c_char_p

    lib.ult_device_info.argtypes = [ctypes.c_int, ctypes.POINTER(_UltDeviceInfoC)]
    lib.ult_device_info.restype = ctypes.c_int

    lib.ult_rmsnorm_bf16.argtypes = [
        ctypes.c_void_p,  # const uint16_t* x
        ctypes.c_void_p,  # const uint16_t* weight
        ctypes.c_void_p,  # uint16_t* out
        ctypes.c_int,     # int rows
        ctypes.c_int,     # int hidden_dim
        ctypes.c_float,   # float eps
        ctypes.c_void_p,  # void* stream
    ]
    lib.ult_rmsnorm_bf16.restype = ctypes.c_int

    # Phase 2 optional C API bindings (bound dynamically if exported by library)
    optional_sigs = {
        "ult_quant_gemv_w2_g128": (
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p],
            ctypes.c_int,
        ),
        "ult_quant_gemv_q4k": (
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p],
            ctypes.c_int,
        ),
        "ult_attn_decode_bf16": (
            [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_void_p,
            ],
            ctypes.c_int,
        ),
        "ult_moe_topk_route_f32": (
            [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ],
            ctypes.c_int,
        ),
        "ult_megakernel_decode_step": (
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p],
            ctypes.c_int,
        ),
    }
    for name, (argtypes, restype) in optional_sigs.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype


def load_ult_library(lib_path: Optional[str | Path] = None, force_reload: bool = False) -> ctypes.CDLL:
    """Load and cache the `ult_kernels` shared library."""
    global _LIB_CACHE, _LIB_PATH_CACHE
    resolved = resolve_lib_path(lib_path)
    if not force_reload and _LIB_CACHE is not None and _LIB_PATH_CACHE == resolved:
        return _LIB_CACHE

    if not resolved.is_file():
        raise FileNotFoundError(
            f"ULT AOT kernel library not found at '{resolved}'. "
            "Build it with CMake or set ULT_LIB_PATH to the compiled library."
        )

    _register_windows_dll_dirs(resolved)
    lib = ctypes.CDLL(str(resolved))
    _bind_signatures(lib)
    _LIB_CACHE = lib
    _LIB_PATH_CACHE = resolved
    return lib


def _check_status(lib: ctypes.CDLL, status: int, op_name: str) -> None:
    if status != UltStatus.OK:
        raw = lib.ult_status_str(status)
        desc = raw.decode("utf-8", errors="replace") if raw else f"code={status}"
        raise UltError(status, f"{op_name} failed with {desc} ({status})")


def _cuda_stream_ptr(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))


def _require_cuda_tensor(t: torch.Tensor, name: str, dtype: Optional[torch.dtype] = None) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor, got device={t.device}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if dtype is not None and t.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {t.dtype}")


def ult_version() -> str:
    """Return the version string compiled into `ult_kernels`."""
    lib = load_ult_library()
    raw = lib.ult_version()
    return raw.decode("utf-8") if raw else ""


def ult_device_info(device_id: int = 0) -> UltDeviceInfo:
    """Query CUDA device properties through `ult_device_info`."""
    lib = load_ult_library()
    info = _UltDeviceInfoC()
    st = lib.ult_device_info(int(device_id), ctypes.byref(info))
    _check_status(lib, st, "ult_device_info")
    return UltDeviceInfo(
        device_id=int(info.device_id),
        sm_major=int(info.sm_major),
        sm_minor=int(info.sm_minor),
        multiprocessor_count=int(info.multiprocessor_count),
        warp_size=int(info.warp_size),
        total_global_mem=int(info.total_global_mem),
        shared_mem_per_block=int(info.shared_mem_per_block),
        name=info.name.decode("utf-8", errors="replace"),
    )


def ult_rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BF16 RMSNorm dispatched to AOT `ult_rmsnorm_bf16` on the active CUDA stream.

    Supports arbitrary leading batch/sequence dimensions as long as ``x`` is contiguous
    and ``x.shape[-1] == weight.shape[0]``. Fully compatible with ``torch.cuda.CUDAGraph``.
    """
    _require_cuda_tensor(x, "x", torch.bfloat16)
    _require_cuda_tensor(weight, "weight", torch.bfloat16)
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape={tuple(x.shape)}")
    if weight.ndim != 1:
        raise ValueError(f"weight must be 1D, got shape={tuple(weight.shape)}")
    if x.device != weight.device:
        raise ValueError(f"x and weight must be on the same device ({x.device} vs {weight.device})")

    hidden_dim = int(x.shape[-1])
    if int(weight.shape[0]) != hidden_dim:
        raise ValueError(f"weight length ({weight.shape[0]}) must match x.shape[-1] ({hidden_dim})")
    rows = int(x.numel() // hidden_dim)

    if out is None:
        out = torch.empty_like(x)
    else:
        _require_cuda_tensor(out, "out", torch.bfloat16)
        if out.shape != x.shape:
            raise ValueError(f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}")
        if out.device != x.device:
            raise ValueError(f"out device {out.device} must match x device {x.device}")

    lib = load_ult_library()
    st = lib.ult_rmsnorm_bf16(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        rows,
        hidden_dim,
        ctypes.c_float(float(eps)),
        _cuda_stream_ptr(x.device),
    )
    _check_status(lib, st, "ult_rmsnorm_bf16")
    return out


def _get_optional_symbol(lib: ctypes.CDLL, name: str) -> Any:
    fn = getattr(lib, name, None)
    if fn is None:
        raise NotImplementedError(f"Symbol '{name}' is not exported by the loaded ult_kernels library yet.")
    return fn


def ult_quant_gemv_w2_g128(
    weights: torch.Tensor,
    activations: torch.Tensor,
    out_features: int,
    in_features: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Phase 2 C API binding for `ult_quant_gemv_w2_g128`."""
    _require_cuda_tensor(weights, "weights")
    _require_cuda_tensor(activations, "activations")
    if out is None:
        out = torch.empty((out_features,), device=weights.device, dtype=torch.bfloat16)
    else:
        _require_cuda_tensor(out, "out", torch.bfloat16)
    lib = load_ult_library()
    fn = _get_optional_symbol(lib, "ult_quant_gemv_w2_g128")
    st = fn(
        ctypes.c_void_p(weights.data_ptr()),
        ctypes.c_void_p(activations.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(out_features),
        int(in_features),
        _cuda_stream_ptr(weights.device),
    )
    _check_status(lib, st, "ult_quant_gemv_w2_g128")
    return out


def ult_quant_gemv_q4k(
    weights: torch.Tensor,
    activations: torch.Tensor,
    out_features: int,
    in_features: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Phase 2 C API binding for `ult_quant_gemv_q4k`."""
    _require_cuda_tensor(weights, "weights")
    _require_cuda_tensor(activations, "activations")
    if out is None:
        out = torch.empty((out_features,), device=weights.device, dtype=torch.bfloat16)
    else:
        _require_cuda_tensor(out, "out", torch.bfloat16)
    lib = load_ult_library()
    fn = _get_optional_symbol(lib, "ult_quant_gemv_q4k")
    st = fn(
        ctypes.c_void_p(weights.data_ptr()),
        ctypes.c_void_p(activations.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(out_features),
        int(in_features),
        _cuda_stream_ptr(weights.device),
    )
    _check_status(lib, st, "ult_quant_gemv_q4k")
    return out


def ult_attn_decode_bf16(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Phase 2 C API binding for `ult_attn_decode_bf16`."""
    _require_cuda_tensor(q, "q", torch.bfloat16)
    _require_cuda_tensor(k_cache, "k_cache", torch.bfloat16)
    _require_cuda_tensor(v_cache, "v_cache", torch.bfloat16)
    if out is None:
        out = torch.empty_like(q)
    else:
        _require_cuda_tensor(out, "out", torch.bfloat16)
    lib = load_ult_library()
    fn = _get_optional_symbol(lib, "ult_attn_decode_bf16")
    st = fn(
        ctypes.c_void_p(q.data_ptr()),
        ctypes.c_void_p(k_cache.data_ptr()),
        ctypes.c_void_p(v_cache.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(batch_size),
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        int(seq_len),
        ctypes.c_float(float(scale)),
        _cuda_stream_ptr(q.device),
    )
    _check_status(lib, st, "ult_attn_decode_bf16")
    return out


def ult_moe_topk_route_f32(
    router_logits: torch.Tensor,
    top_k: int,
    topk_indices: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase 2 C API binding for `ult_moe_topk_route_f32`."""
    _require_cuda_tensor(router_logits, "router_logits", torch.float32)
    if router_logits.ndim != 2:
        raise ValueError(f"router_logits must be 2D [num_tokens, num_experts], got {tuple(router_logits.shape)}")
    num_tokens, num_experts = int(router_logits.shape[0]), int(router_logits.shape[1])
    if topk_indices is None:
        topk_indices = torch.empty((num_tokens, top_k), device=router_logits.device, dtype=torch.int32)
    else:
        _require_cuda_tensor(topk_indices, "topk_indices", torch.int32)
    if topk_weights is None:
        topk_weights = torch.empty((num_tokens, top_k), device=router_logits.device, dtype=torch.float32)
    else:
        _require_cuda_tensor(topk_weights, "topk_weights", torch.float32)

    lib = load_ult_library()
    fn = _get_optional_symbol(lib, "ult_moe_topk_route_f32")
    st = fn(
        ctypes.c_void_p(router_logits.data_ptr()),
        ctypes.c_void_p(topk_indices.data_ptr()),
        ctypes.c_void_p(topk_weights.data_ptr()),
        num_tokens,
        num_experts,
        int(top_k),
        _cuda_stream_ptr(router_logits.device),
    )
    _check_status(lib, st, "ult_moe_topk_route_f32")
    return topk_indices, topk_weights


def ult_megakernel_decode_step(
    layer_params_ptr: int,
    workspace: torch.Tensor,
    num_layers: int,
    position: int,
) -> None:
    """Phase 2 C API binding for `ult_megakernel_decode_step`."""
    _require_cuda_tensor(workspace, "workspace")
    lib = load_ult_library()
    fn = _get_optional_symbol(lib, "ult_megakernel_decode_step")
    st = fn(
        ctypes.c_void_p(int(layer_params_ptr)),
        ctypes.c_void_p(workspace.data_ptr()),
        int(num_layers),
        int(position),
        _cuda_stream_ptr(workspace.device),
    )
    _check_status(lib, st, "ult_megakernel_decode_step")
