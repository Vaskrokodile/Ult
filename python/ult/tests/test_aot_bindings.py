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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_w4a16_lop3_and_fused_swiglu_parity() -> None:
    from ult import ult_w4a16_lop3_gate_up_swiglu_bf16, ult_w4a16_lop3_gemv_bf16

    torch.manual_seed(777)
    N, K = 256, 512
    n_g128 = K // 128

    def make_w4(seed: int):
        g = torch.Generator(device="cuda").manual_seed(seed)
        q = torch.randint(0, 16, (N, K), generator=g, device="cuda", dtype=torch.int32)
        q_reshaped = q.view(N, K // 8, 8)
        shifts = torch.arange(8, device="cuda", dtype=torch.int32) * 4
        packed = (q_reshaped << shifts).sum(dim=-1).to(torch.int32).contiguous()
        sc = (torch.rand((N, n_g128), generator=g, device="cuda", dtype=torch.float32) * 0.1 + 0.01).to(torch.bfloat16)
        zr = (torch.rand((N, n_g128), generator=g, device="cuda", dtype=torch.float32) * 4.0 + 6.0).to(torch.bfloat16)
        w_fp32 = (q.float().view(N, n_g128, 128) - zr.float().unsqueeze(-1)) * sc.float().unsqueeze(-1)
        return packed, sc.contiguous(), zr.contiguous(), w_fp32.view(N, K)

    wg_q4, wg_s, wg_z, wg_f = make_w4(11)
    wu_q4, wu_s, wu_z, wu_f = make_w4(22)
    x = torch.randn((K,), device="cuda", dtype=torch.bfloat16)

    y_lin = ult_w4a16_lop3_gemv_bf16(wg_q4, wg_s, wg_z, x, N, K, apply_silu=False)
    y_ref = (wg_f @ x.float()).to(torch.bfloat16)
    torch.cuda.synchronize()
    cos_lin = F.cosine_similarity(y_lin.float(), y_ref.float(), dim=0).item()
    assert cos_lin >= 0.99998, f"W4A16 LOP3 linear parity too low: {cos_lin:.8f}"

    y_sw = ult_w4a16_lop3_gate_up_swiglu_bf16(wg_q4, wg_s, wg_z, wu_q4, wu_s, wu_z, x, N, K)
    g_ref = wg_f @ x.float()
    u_ref = wu_f @ x.float()
    sw_ref = (F.silu(g_ref) * u_ref).to(torch.bfloat16)
    torch.cuda.synchronize()
    cos_sw = F.cosine_similarity(y_sw.float(), sw_ref.float(), dim=0).item()
    assert cos_sw >= 0.99998, f"W4A16 LOP3 fused SwiGLU parity too low: {cos_sw:.8f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_moe_prefill_tc_and_q8_1_bindings() -> None:
    from ult import (
        ult_moe_prefill_tc_q4_1,
        ult_moe_prefill_tc_w2_g128,
        ult_moe_quantize_bf16_to_q8_1,
        ult_quant_gemv_w2_g128_swiglu,
        ult_quantize_bf16_to_q8_1,
    )

    torch.manual_seed(1234)
    M, N, K = 64, 128, 256
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    x_q8 = ult_moe_quantize_bf16_to_q8_1(x)
    x1_q8 = ult_quantize_bf16_to_q8_1(x[:1])

    # Construct valid BlockQ4_1 [N, K/32, 20B] and BlockW2_G128 [N, K/128, 36B] with finite FP16 scales
    d_q4 = torch.full((N, K // 32), 0.05, device="cuda", dtype=torch.float16).view(torch.uint8).reshape(N, K // 32, 2)
    m_q4 = torch.full((N, K // 32), -0.02, device="cuda", dtype=torch.float16).view(torch.uint8).reshape(N, K // 32, 2)
    qs_q4 = torch.randint(0, 256, (N, K // 32, 16), device="cuda", dtype=torch.uint8)
    w_q4_1 = torch.cat([d_q4, m_q4, qs_q4], dim=-1).contiguous().view(-1)

    d_w2 = torch.full((N, K // 128), 0.05, device="cuda", dtype=torch.float16).view(torch.uint8).reshape(N, K // 128, 2)
    m_w2 = torch.full((N, K // 128), -0.02, device="cuda", dtype=torch.float16).view(torch.uint8).reshape(N, K // 128, 2)
    qs_w2 = torch.randint(0, 256, (N, K // 128, 32), device="cuda", dtype=torch.uint8)
    w_w2 = torch.cat([d_w2, m_w2, qs_w2], dim=-1).contiguous().view(-1)

    o_q4 = ult_moe_prefill_tc_q4_1(x_q8, w_q4_1, M, N, K)
    o_w2 = ult_moe_prefill_tc_w2_g128(x_q8, w_w2, M, N, K)
    o_sw = ult_quant_gemv_w2_g128_swiglu(w_w2, w_w2, x1_q8, N, K)
    torch.cuda.synchronize()

    assert o_q4.shape == (M, N) and torch.isfinite(o_q4).all()
    assert o_w2.shape == (M, N) and torch.isfinite(o_w2).all()
    assert o_sw.shape == (N,) and torch.isfinite(o_sw).all()
