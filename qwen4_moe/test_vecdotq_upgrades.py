"""Unit test for SOTA lossless vecdotq.cuh upgrades & Q8_1 isfinite() clamping in ggml_gemv_kernels.py."""
from __future__ import annotations

import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, r"E:\polynomial-for-AI\qwen4_moe")
from gpu_lock import gpu_lock
from ggml_gemv_kernels import (
    quantize_x_q8_1,
    gemv_gguf_q8_1,
    gemv_gguf,
    GGML_TYPE_IQ2_S,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
)

BLOCK_BYTES = {
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
}
NAMES = {
    GGML_TYPE_IQ2_S: "IQ2_S",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_Q6_K: "Q6_K",
}


def run_tests() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(123)

    # 1. Test Q8_1 isfinite() clamping
    x_bad = torch.randn((256,), device=dev, dtype=torch.bfloat16)
    x_bad[5] = float("nan")
    x_bad[40] = float("inf")
    x_bad[100] = float("-inf")
    q8 = quantize_x_q8_1(x_bad)
    # Every block's d_f16 and s_f16 (first 4 bytes of each 36B block) must be finite!
    q8_u8 = q8.view(8, 36)
    ds_f16 = q8_u8[:, :4].contiguous().view(torch.float16)
    assert torch.isfinite(ds_f16).all().item(), f"Non-finite Q8_1 scale/sum: {ds_f16}"
    print("[PASS] Q8_1 isfinite() clamping: NaN/+Inf/-Inf produce 100% finite scales & sums")

    # 2. Test IQ2_S, Q4_K, Q5_K, Q6_K against exact FP32 dequant + matmul
    M, K = 64, 2048
    x = torch.randn((K,), device=dev, dtype=torch.bfloat16) * 0.5
    x_q8 = quantize_x_q8_1(x)
    # Reconstruct exact Q8_1 dequantized x for bit-exact kernel verification
    nb = K // 32
    q8_blk = x_q8.view(nb, 36)
    d_q8 = q8_blk[:, :2].contiguous().view(torch.float16).float()  # [nb, 1]
    qs_q8 = q8_blk[:, 4:].contiguous().view(torch.int8).float()    # [nb, 32]
    x_deq = (d_q8 * qs_q8).reshape(K)

    for tid in (GGML_TYPE_IQ2_S, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K):
        bsize, bbytes = BLOCK_BYTES[tid]
        n_blk = K // bsize
        raw = torch.randint(0, 256, (M, n_blk * bbytes), device=dev, dtype=torch.uint8)
        # Set clean finite FP16 scales in each block header so random bytes don't form NaN FP16s
        raw_b = raw.view(M, n_blk, bbytes)
        one_f16 = torch.tensor([0.05], dtype=torch.float16, device=dev).view(torch.uint8)
        if tid == GGML_TYPE_IQ2_S:
            raw_b[:, :, 0:2] = one_f16
        elif tid in (GGML_TYPE_Q4_K, GGML_TYPE_Q5_K):
            raw_b[:, :, 0:2] = one_f16
            raw_b[:, :, 2:4] = one_f16
        elif tid == GGML_TYPE_Q6_K:
            raw_b[:, :, 208:210] = one_f16

        ref = torch.empty((M,), device=dev, dtype=torch.float32)
        gemv_gguf(raw, x_deq, ref, tid, M, K)
        out = torch.empty((M,), device=dev, dtype=torch.float32)
        gemv_gguf_q8_1(raw, x_q8, out, tid, M, K)
        torch.cuda.synchronize(dev)

        cos = F.cosine_similarity(out, ref, dim=0).item()
        max_rel = ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
        assert cos >= 0.999999, f"{NAMES[tid]} cos too low: {cos:.8f} (max_rel={max_rel:.2e})"
        print(f"[PASS] {NAMES[tid]:5s} vecdotq.cuh upgrade: cos={cos:.8f} (>= 0.999999), max_rel={max_rel:.2e}")

    print("\nALL VECDOTQ & Q8_1 ISFINITE TESTS PASSED!")


if __name__ == "__main__":
    with gpu_lock("fix-qwen4"):
        run_tests()
