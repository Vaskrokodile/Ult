"""Unit & GPU parity tests for the AOT `python/ult` ctypes bindings."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

# Ensure `python/` is importable when running pytest from repo root
_PYTHON_DIR = Path(__file__).resolve().parents[2]
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from ult import (  # noqa: E402
    UltConfig,
    UltDeviceInfo,
    get_config,
    ult_device_info,
    ult_rmsnorm_bf16,
    ult_version,
)


def _rmsnorm_ref_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    wf = weight.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms * wf).to(torch.bfloat16)


def test_config_env_and_portability(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ULT_MODELS_DIR", raising=False)
    monkeypatch.delenv("ULT_CACHE_DIR", raising=False)
    monkeypatch.delenv("ULT_TMP_DIR", raising=False)
    cfg = get_config()
    assert isinstance(cfg, UltConfig)
    assert "E:\\" not in str(cfg.models_dir)
    assert cfg.lib_path.name in ("ult_kernels.dll", "libult_kernels.so", "libult_kernels.dylib")

    custom_models = tmp_path / "models"
    custom_cache = tmp_path / "cache"
    custom_tmp = tmp_path / "tmp"
    monkeypatch.setenv("ULT_MODELS_DIR", str(custom_models))
    monkeypatch.setenv("ULT_CACHE_DIR", str(custom_cache))
    monkeypatch.setenv("ULT_TMP_DIR", str(custom_tmp))
    cfg2 = get_config()
    assert cfg2.models_dir == custom_models
    assert cfg2.cache_dir == custom_cache
    assert cfg2.tmp_dir == custom_tmp


def test_ult_version() -> None:
    ver = ult_version()
    assert isinstance(ver, str)
    assert len(ver) >= 3
    assert ver.count(".") >= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_ult_device_info() -> None:
    info = ult_device_info(0)
    props = torch.cuda.get_device_properties(0)
    assert isinstance(info, UltDeviceInfo)
    assert info.device_id == 0
    assert info.sm_major == props.major
    assert info.sm_minor == props.minor
    assert info.multiprocessor_count == props.multi_processor_count
    assert info.warp_size == 32
    assert info.total_global_mem == props.total_memory
    assert len(info.name) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize(
    "shape,eps",
    [
        ((1, 128), 1e-6),
        ((4, 2048), 1e-6),
        ((16, 4096), 1e-5),
        ((2, 8, 3584), 1e-6),
    ],
)
def test_rmsnorm_bf16_parity(shape: tuple[int, ...], eps: float) -> None:
    torch.manual_seed(2026)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn((shape[-1],), device="cuda", dtype=torch.bfloat16) * 0.25 + 1.0).to(torch.bfloat16)

    y_aot = ult_rmsnorm_bf16(x, w, eps=eps)
    y_ref = _rmsnorm_ref_fp32(x, w, eps=eps)
    torch.cuda.synchronize()

    assert y_aot.shape == x.shape
    assert y_aot.dtype == torch.bfloat16
    cos = F.cosine_similarity(y_aot.float().reshape(-1), y_ref.float().reshape(-1), dim=0).item()
    assert cos >= 0.999999, f"RMSNorm BF16 cosine parity too low for shape={shape}: {cos:.8f}"

    # Verify pre-allocated `out` path
    out_buf = torch.empty_like(x)
    ret = ult_rmsnorm_bf16(x, w, eps=eps, out=out_buf)
    torch.cuda.synchronize()
    assert ret.data_ptr() == out_buf.data_ptr()
    assert torch.equal(out_buf, y_aot)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_rmsnorm_bf16_cudagraph_capture() -> None:
    torch.manual_seed(99)
    rows, hidden = 8, 2048
    eps = 1e-6

    x_static = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16)
    w_static = (torch.randn((hidden,), device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0).to(torch.bfloat16)
    out_static = torch.empty_like(x_static)

    # Warmup on side stream before CUDAGraph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            ult_rmsnorm_bf16(x_static, w_static, eps=eps, out=out_static)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ult_rmsnorm_bf16(x_static, w_static, eps=eps, out=out_static)

    # Mutate input in-place and replay captured graph
    new_x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16) * 2.5
    x_static.copy_(new_x)
    out_static.zero_()
    graph.replay()
    torch.cuda.synchronize()

    y_ref = _rmsnorm_ref_fp32(new_x, w_static, eps=eps)
    cos = F.cosine_similarity(out_static.float().reshape(-1), y_ref.float().reshape(-1), dim=0).item()
    assert cos >= 0.999999, f"CUDAGraph replay RMSNorm parity too low: {cos:.8f}"
