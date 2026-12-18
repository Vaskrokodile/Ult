"""Wave 24: All-256-W2 `blk.40` MTP Quantizer/Loader + Coalesced `M=1..4` Native/W2_G128 v2
MoE Verification & Batched-M Fused HC/Reduce Megakernels (NVRTC 12.4, sm_86, 100% CUDAGraph-safe!).

Key Innovations:
  1. **All-256-W2 `blk.40` MTP (`204 MiB` VRAM, 0 Dropped Experts!)**:
     - Quantizes ALL 256/256 `blk.40` routed experts from native Q4_K (`432 MiB`) to `W2_G128`
       (`2.125 bpw`, `204.0 MiB` total VRAM!) on CPU (`0 VRAM`), caching to
       `E:\\models\\Qwen4-35B-A3B-UD-IQ2_S\\mtp_blk40_w2.bin`.
     - Eliminates Wave 19's `192/256` dropped-expert accuracy collapse while running `blk.40` MoE
       ~2x faster in GDDR6!
  2. **1-Warp Zero-Sync `moe_split_coalesce_m4_nat_w2_kernel` (`< 0.5 us`)**:
     - Partitions active slots (`k < d_k_active[m]`) across `M in 1..4` tokens into deduplicated
       Native experts AND deduplicated `W2_G128` experts in ONE warp launch!
     - Preserves exact original slot indices `k in 0..7`, so Native and W2 kernels scatter directly
       into disjoint slots of `_moe_down_m4[M, 8, 2048]` — eliminating `moe_merge_native_w2_down`!
  3. **Coalesced `M=4` `W2_G128 v2` Fused Gate+Up+SwiGLU+Q8_1 + 8-Lane Sub-Warp Down**:
     - Each shared `W2_G128` expert is read ONCE from GDDR6 across all `M=4` verify tokens!
  4. **Coalesced `M=4` 16-Lane Half-Warp Native `K=512` Down Turbo (`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_K`)**:
     - 100% lane utilization (8 rows/CTA, SMEM-cached `x_q8`), reading each shared Native `down_proj`
       expert ONCE across all `M=4` tokens!
  5. **Batched-`M` Fused Reduce + HC Combine + RMSNorm + BlockQ8_1** (`Grid=(hc, M)`):
     - Collapses `4 * 40 * 2 = 320` per-token HC/reduce launches into `80` batched launches/cycle!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import gguf
import gguf.quants as gq
import numpy as np
import torch
import torch.nn.functional as F

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402
from ggml_gemv_kernels import (  # noqa: E402
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_Q4_K,
    _get_iq_dp4a_luts,
    resolve_ggml_type,
)
from quant_cold_experts_w2 import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    DEFAULT_SHARD1,
    EXPERT_PROJS,
)
from qwen4_cold_w2_kernels import (  # noqa: E402
    dequantize_w2_sym,
    pack_w2_payload,
    quantize_w2_sym,
    w2_packed_bytes,
)

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"
DEFAULT_MTP_W2_BIN = os.path.join(DEFAULT_MODEL_DIR, "mtp_blk40_w2.bin")
MTP_W2_MAGIC = b"QW4MW201"

NATIVE_M4_K512_TURBO_TYPES = (
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_Q4_K,
)


# ============================================================================
# Part 1: CPU-Only (0 VRAM!) All-256 `blk.40` MTP `W2_G128` Converter & Loader
# ============================================================================

@torch.inference_mode()
def convert_blk40_mtp_w2(
    shard1_path: str = DEFAULT_SHARD1,
    out_bin_path: str = DEFAULT_MTP_W2_BIN,
    group_size: int = 128,
    n_iters: int = 2,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Quantize ALL 256/256 `blk.40` MTP routed experts to `W2_G128` on CPU (0 VRAM!) and save to E:."""
    t0 = time.perf_counter()
    reader = gguf.GGUFReader(shard1_path, mode="r")

    tensors_by_proj: Dict[str, Any] = {}
    for t in reader.tensors:
        if t.name.startswith("blk.40."):
            suffix = ".".join(t.name.split(".")[2:])
            if suffix in EXPERT_PROJS:
                tensors_by_proj[suffix] = t

    for proj in EXPERT_PROJS:
        if proj not in tensors_by_proj:
            raise KeyError(f"Missing blk.40.{proj} in {shard1_path}")

    n_experts = int(tensors_by_proj[EXPERT_PROJS[0]].shape[2])
    entries: List[Dict[str, Any]] = []
    cur_off = 0
    orig_total = 0
    w2_total = 0

    for proj in EXPERT_PROJS:
        t = tensors_by_proj[proj]
        K = int(t.shape[0])
        N_out = int(t.shape[1])
        assert int(t.shape[2]) == n_experts
        orig_stride = int(t.n_bytes) // n_experts
        w2_stride = w2_packed_bytes(N_out, K, group_size=group_size)
        orig_total += int(t.n_bytes)
        w2_total += n_experts * w2_stride
        entries.append({
            "proj": proj,
            "ggml_type": str(t.tensor_type.name),
            "ggml_type_id": int(t.tensor_type),
            "K": K,
            "N_out": N_out,
            "orig_stride_bytes": orig_stride,
            "w2_stride_bytes": w2_stride,
            "offset_bytes": cur_off,
        })
        cur_off += n_experts * w2_stride

    summary: Dict[str, Any] = {
        "shard1_path": shard1_path,
        "layer": 40,
        "group_size": int(group_size),
        "bpw": 2.125 if group_size == 128 else 2.250,
        "n_experts": n_experts,
        "orig_mib": round(orig_total / (1024 ** 2), 2),
        "w2_mib": round(w2_total / (1024 ** 2), 2),
        "entries": entries,
    }

    os.makedirs(os.path.dirname(out_bin_path), exist_ok=True)
    header_bytes = json.dumps(summary, separators=(",", ":")).encode("utf-8")

    cos_sum = 0.0
    cos_cnt = 0

    with open(shard1_path, "rb") as f_in, open(out_bin_path, "wb") as f_out:
        mm = mmap.mmap(f_in.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            f_out.write(MTP_W2_MAGIC)
            f_out.write(struct.pack("<I", len(header_bytes)))
            f_out.write(header_bytes)

            def _quant_one(eid: int) -> Tuple[int, bytes, Optional[float]]:
                e_off = base_off + eid * orig_stride
                raw_np = np.frombuffer(mm, dtype=np.uint8, count=orig_stride, offset=e_off).reshape(
                    N_out, orig_stride // N_out
                )
                w_np = gq.dequantize(raw_np, qtype)
                w_t = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
                w_q2, w_sc = quantize_w2_sym(w_t, group_size=group_size, n_iters=n_iters)
                c_val = None
                if (eid & 31) == 0:
                    w_rec = dequantize_w2_sym(w_q2, w_sc, group_size=group_size)
                    c_val = float(F.cosine_similarity(w_rec.reshape(1, -1), w_t.reshape(1, -1)).item())
                payload = pack_w2_payload(w_q2, w_sc)
                return eid, payload.numpy().tobytes(), c_val

            with ThreadPoolExecutor(max_workers=8) as pool:
                for ent in entries:
                    proj = ent["proj"]
                    t = tensors_by_proj[proj]
                    N_out = ent["N_out"]
                    orig_stride = ent["orig_stride_bytes"]
                    qtype = gguf.GGMLQuantizationType(ent["ggml_type_id"])
                    base_off = int(t.data_offset)

                    results = list(pool.map(_quant_one, range(n_experts)))
                    for _eid, raw_b, c_val in results:
                        f_out.write(raw_b)
                        if c_val is not None:
                            cos_sum += c_val
                            cos_cnt += 1
        finally:
            mm.close()

    del reader
    elapsed = time.perf_counter() - t0
    summary["mean_weight_cos"] = round(cos_sum / max(1, cos_cnt), 5)
    summary["elapsed_s"] = round(elapsed, 2)
    summary["out_bin_path"] = out_bin_path
    if verbose:
        print(
            f"[MTP-W2] Converted ALL {n_experts}/256 blk.40 experts to W2_G{group_size}: "
            f"{summary['orig_mib']:.1f} MiB -> {summary['w2_mib']:.1f} MiB in {elapsed:.1f}s "
            f"(mean_weight_cos={summary['mean_weight_cos']:.5f}) -> {out_bin_path}",
            flush=True,
        )
    return summary


def load_blk40_mtp_w2_gpu(
    bin_path: str = DEFAULT_MTP_W2_BIN,
    shard1_path: str = DEFAULT_SHARD1,
    group_size: int = 128,
    device: Union[str, torch.device] = "cuda:0",
    verbose: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load ALL 256/256 `blk.40` MTP `W2_G128` experts into GPU VRAM (`204.0 MiB` total!)."""
    if not os.path.exists(bin_path):
        convert_blk40_mtp_w2(
            shard1_path=shard1_path,
            out_bin_path=bin_path,
            group_size=group_size,
            verbose=verbose,
        )

    t0 = time.perf_counter()
    dev = torch.device(device)
    with open(bin_path, "rb") as f:
        magic = f.read(8)
        if magic != MTP_W2_MAGIC:
            raise ValueError(f"Invalid magic {magic!r} in {bin_path}, expected {MTP_W2_MAGIC!r}")
        (hdr_len,) = struct.unpack("<I", f.read(4))
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        payload_base = 12 + hdr_len
        n_experts = int(hdr["n_experts"])

        w2_bufs: Dict[str, torch.Tensor] = {}
        w2_ptrs: Dict[str, torch.Tensor] = {}
        total_bytes = 0

        for ent in hdr["entries"]:
            proj = str(ent["proj"])
            stride = int(ent["w2_stride_bytes"])
            off = payload_base + int(ent["offset_bytes"])
            n_bytes = n_experts * stride
            f.seek(off)
            raw = f.read(n_bytes)
            buf_cpu = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(n_experts, stride)
            buf_gpu = buf_cpu.to(dev, non_blocking=False).contiguous()
            base_ptr = int(buf_gpu.data_ptr())
            ptrs_np = base_ptr + np.arange(n_experts, dtype=np.int64) * stride
            w2_bufs[proj] = buf_gpu
            w2_ptrs[proj] = torch.from_numpy(ptrs_np).to(dev)
            total_bytes += int(buf_gpu.nbytes)

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[MTP-W2] Loaded ALL {n_experts}/256 blk.40 W2_G{hdr['group_size']} experts to {dev} "
            f"({total_bytes / (1024 ** 2):.1f} MiB VRAM) in {elapsed:.2f}s",
            flush=True,
        )
    return w2_bufs, w2_ptrs, hdr


# ============================================================================
# Part 2: Wave 24 Coalesced M=1..4 Native + W2_G128 v2 + Batched-M CUDA Kernels
# ============================================================================

_WAVE24_MTP_W2_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

// Pre-scaled SMEM block (40 bytes = 10 ints, ZERO FP16->FP32 converts in inner loop!)
struct __align__(4) BlockQ8_1_Pre {
    float d2;
    float neg_s3;
    int qs[8];
};

__device__ __forceinline__ int w24_dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float w24_f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ float w24_bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned short w24_f32_to_bf16(float f) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ unsigned short w24_f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float w24_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w24_fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float w24_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float w24_halfwarp_sum_16(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float w24_block_reduce_sum_256(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    v = w24_warp_sum_down(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) {
        tot = w24_warp_sum_down(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void w24_warp_quantize_q8_1_seq(float v, int lane, unsigned char* dst_blk) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int q_sum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
    }

    if (lane == 0) {
        *(unsigned short*)(dst_blk + 0) = w24_f32_to_f16(d);
        *(unsigned short*)(dst_blk + 2) = w24_f32_to_f16(d * (float)q_sum);
    }
    dst_blk[4 + lane] = (unsigned char)((signed char)q);
}

__device__ __forceinline__ void w24_stage_q8_pre(
    const BlockQ8_1& src,
    BlockQ8_1_Pre& dst
) {
    dst.d2 = 2.0f * w24_f16_to_f32(__ldg(&src.d_f16));
    dst.neg_s3 = -3.0f * w24_f16_to_f32(__ldg(&src.s_f16));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst.qs[i] = __ldg(&src.qs[i]);
    }
}

__device__ __forceinline__ float w24_dot_g64_pre(
    uint4 v,
    float sw,
    const BlockQ8_1_Pre& bq0,
    const BlockQ8_1_Pre& bq1
) {
    int dot0 = 0;
    dot0 = w24_dp4a((int)(v.x & 0x03030303u), bq0.qs[0], dot0);
    dot0 = w24_dp4a((int)(v.y & 0x03030303u), bq0.qs[1], dot0);
    dot0 = w24_dp4a((int)(v.z & 0x03030303u), bq0.qs[2], dot0);
    dot0 = w24_dp4a((int)(v.w & 0x03030303u), bq0.qs[3], dot0);
    dot0 = w24_dp4a((int)((v.x >> 2) & 0x03030303u), bq0.qs[4], dot0);
    dot0 = w24_dp4a((int)((v.y >> 2) & 0x03030303u), bq0.qs[5], dot0);
    dot0 = w24_dp4a((int)((v.z >> 2) & 0x03030303u), bq0.qs[6], dot0);
    dot0 = w24_dp4a((int)((v.w >> 2) & 0x03030303u), bq0.qs[7], dot0);

    int dot1 = 0;
    dot1 = w24_dp4a((int)((v.x >> 4) & 0x03030303u), bq1.qs[0], dot1);
    dot1 = w24_dp4a((int)((v.y >> 4) & 0x03030303u), bq1.qs[1], dot1);
    dot1 = w24_dp4a((int)((v.z >> 4) & 0x03030303u), bq1.qs[2], dot1);
    dot1 = w24_dp4a((int)((v.w >> 4) & 0x03030303u), bq1.qs[3], dot1);
    dot1 = w24_dp4a((int)((v.x >> 6) & 0x03030303u), bq1.qs[4], dot1);
    dot1 = w24_dp4a((int)((v.y >> 6) & 0x03030303u), bq1.qs[5], dot1);
    dot1 = w24_dp4a((int)((v.z >> 6) & 0x03030303u), bq1.qs[6], dot1);
    dot1 = w24_dp4a((int)((v.w >> 6) & 0x03030303u), bq1.qs[7], dot1);

    float s = bq0.neg_s3 + bq1.neg_s3;
    return sw * fmaf(bq0.d2, (float)dot0, fmaf(bq1.d2, (float)dot1, s));
}

__device__ __forceinline__ float w24_ld_f16_sm(const unsigned char* p) {
    unsigned short h = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    return w24_f16_to_f32(h);
}

__device__ __forceinline__ unsigned int w24_ld_u32_sm(const unsigned char* p) {
    return (unsigned int)p[0]
         | ((unsigned int)p[1] << 8)
         | ((unsigned int)p[2] << 16)
         | ((unsigned int)p[3] << 24);
}

__device__ __forceinline__ int w24_apply_signs_i8x4(unsigned int g, unsigned int s4) {
    unsigned int u = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    unsigned int mask = (0x80808080u - u) ^ 0x80808080u;
    unsigned int neg_g = (0x80808080u - g) ^ 0x80808080u;
    return (int)((g & ~mask) | (neg_g & mask));
}

__device__ __forceinline__ void w24_stream_row_hw16(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int n_bytes,
    int hlane
) {
    if ((((unsigned long long)src) & 3ULL) == 0ULL) {
        const unsigned int* s32 = (const unsigned int*)src;
        unsigned int* d32 = (unsigned int*)dst;
        int n32 = n_bytes >> 2;
        for (int i = hlane; i < n32; i += 16) d32[i] = __ldg(s32 + i);
    } else {
        for (int i = hlane; i < n_bytes; i += 16) dst[i] = __ldg(src + i);
    }
    __syncwarp();
}

__device__ __forceinline__ void w24_get_scale_min_k4_sm(
    int j, const unsigned char* sc, unsigned char& d_out, unsigned char& m_out
) {
    if (j < 4) {
        d_out = sc[j] & 63;
        m_out = sc[j + 4] & 63;
    } else {
        d_out = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m_out = (sc[j + 4] >>  4) | ((sc[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ void w24_st_out(void* out_ptr, long long idx, float v, int out_is_bf16) {
    if (out_is_bf16) ((unsigned short*)out_ptr)[idx] = w24_f32_to_bf16(v);
    else ((float*)out_ptr)[idx] = v;
}

// ============================================================================
// 1. 1-Warp Zero-Sync Split + Coalesce of M=1..4 Active Slots into Native & W2
//    Grid: (1,), Block: (32,), < 0.5 us!
//    Preserves EXACT original slot k in 0..7 -> ZERO merge kernel needed!
// ============================================================================
extern "C" __global__ void moe_split_coalesce_m4_nat_w2_kernel(
    const int* __restrict__ topk_ids_m4,         // [M, 8] int32
    const int* __restrict__ d_k_active_m4,       // [M] int32 (nullable -> 8)
    const unsigned char* __restrict__ is_w2,     // [256] uint8
    int* __restrict__ u_nat_eids,                // [32] int32
    int* __restrict__ nat_tok_mask,              // [32] int32
    int* __restrict__ nat_tok_slot,              // [32, 4] int32
    int* __restrict__ d_n_u_nat,                 // [1] int32
    int* __restrict__ u_w2_eids,                 // [32] int32
    int* __restrict__ w2_tok_mask,               // [32] int32
    int* __restrict__ w2_tok_slot,               // [32, 4] int32
    int* __restrict__ d_n_u_w2,                  // [1] int32
    int* __restrict__ d_u_nat_accum,             // nullable [1] int32
    int* __restrict__ d_u_w2_accum,              // nullable [1] int32
    int* __restrict__ d_w2_hits_accum,           // nullable [1] int32
    int M
) {
    int tid = threadIdx.x;       // 0..31
    int m = tid >> 3;            // 0..3
    int k = tid & 7;             // 0..7

    int k_act = 8;
    if (m < M && d_k_active_m4 != 0) {
        k_act = d_k_active_m4[m];
        if (k_act > 8) k_act = 8;
    }
    bool active = (m < M) && (k < k_act);
    int eid = active ? topk_ids_m4[tid] : -1;
    bool w2_flag = active && (is_w2[eid] != 0);
    bool nat_flag = active && !w2_flag;

    unsigned int lower_mask = (tid == 0) ? 0u : ((1u << tid) - 1u);

    // A. Deduplicate Native active slots
    int nat_key = nat_flag ? eid : (-1000 - tid);
    unsigned int nat_eq;
    asm("match.any.sync.b32 %0, %1, %2;" : "=r"(nat_eq) : "r"(nat_key), "r"(0xffffffffu));
    int nat_leader_lane = __ffs((int)nat_eq) - 1;
    bool is_nat_leader = nat_flag && (tid == nat_leader_lane);
    unsigned int nat_ballot = __ballot_sync(0xffffffffu, is_nat_leader);
    if (is_nat_leader) {
        int u = __popc(nat_ballot & lower_mask);
        u_nat_eids[u] = eid;
        int t_mask = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            unsigned int byte_t = (nat_eq >> (8 * t)) & 0xFFu;
            if (byte_t != 0u) {
                t_mask |= (1 << t);
                nat_tok_slot[u * 4 + t] = __ffs((int)byte_t) - 1;
            } else {
                nat_tok_slot[u * 4 + t] = 0;
            }
        }
        nat_tok_mask[u] = t_mask;
    }

    // B. Deduplicate W2_G128 active slots
    int w2_key = w2_flag ? eid : (-2000 - tid);
    unsigned int w2_eq;
    asm("match.any.sync.b32 %0, %1, %2;" : "=r"(w2_eq) : "r"(w2_key), "r"(0xffffffffu));
    int w2_leader_lane = __ffs((int)w2_eq) - 1;
    bool is_w2_leader = w2_flag && (tid == w2_leader_lane);
    unsigned int w2_ballot = __ballot_sync(0xffffffffu, is_w2_leader);
    if (is_w2_leader) {
        int u = __popc(w2_ballot & lower_mask);
        u_w2_eids[u] = eid;
        int t_mask = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            unsigned int byte_t = (w2_eq >> (8 * t)) & 0xFFu;
            if (byte_t != 0u) {
                t_mask |= (1 << t);
                w2_tok_slot[u * 4 + t] = __ffs((int)byte_t) - 1;
            } else {
                w2_tok_slot[u * 4 + t] = 0;
            }
        }
        w2_tok_mask[u] = t_mask;
    }

    unsigned int w2_all_ballot = __ballot_sync(0xffffffffu, w2_flag);

    if (tid == 0) {
        int n_u_nat = __popc(nat_ballot);
        int n_u_w2 = __popc(w2_ballot);
        int n_w2_hits = __popc(w2_all_ballot);
        d_n_u_nat[0] = n_u_nat;
        d_n_u_w2[0] = n_u_w2;
        if (d_u_nat_accum != 0 && n_u_nat > 0) atomicAdd(d_u_nat_accum, n_u_nat);
        if (d_u_w2_accum != 0 && n_u_w2 > 0) atomicAdd(d_u_w2_accum, n_u_w2);
        if (d_w2_hits_accum != 0 && n_w2_hits > 0) atomicAdd(d_w2_hits_accum, n_w2_hits);
    }
}

// ============================================================================
// 2. Coalesced M=1..4 W2_G128/G64 v3 Fused Gate + Up + SiLU*Up + BlockQ8_1
//    Pre-scaled SMEM BlockQ8_1_Pre + __launch_bounds__(256, 3) + specialized K==2048!
//    Reads each unique W2 expert ONCE from GDDR6 across all active tokens!
//    Grid:  ((N_out + 31) / 32, max_u_w2), Block: (256,)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 3)
void moe_coalesced_m4_fused_gate_up_swiglu_w2_dp4a_kernel(
    const long long* __restrict__ w2_tbl_g,       // [256] device ptrs to packed W2 gate
    const long long* __restrict__ w2_tbl_u,       // [256] device ptrs to packed W2 up
    const BlockQ8_1* __restrict__ x_q8_m4,        // [M, K/32] BlockQ8_1
    const int* __restrict__ u_w2_eids,            // [32] int32
    const int* __restrict__ w2_tok_mask,          // [32] int32
    const int* __restrict__ w2_tok_slot,          // [32, 4] int32
    const int* __restrict__ d_n_u_w2,             // [1] int32
    unsigned char* __restrict__ out_act_q8_m4,    // [M, 8, (N_out/32) * 36] uint8
    int N_out,
    int K,
    int group_shift                               // 0 for G64, 1 for G128
) {
    const int u = blockIdx.y;
    if (u >= __ldg(d_n_u_w2)) return;

    const int tid = threadIdx.x;   // 0..255 (8 warps)
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31

    const int eid = __ldg(u_w2_eids + u);
    const int mask = __ldg(w2_tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(w2_tok_slot + u * 4 + 0);
    slot_t[1] = __ldg(w2_tok_slot + u * 4 + 1);
    slot_t[2] = __ldg(w2_tok_slot + u * 4 + 2);
    slot_t[3] = __ldg(w2_tok_slot + u * 4 + 3);

    const int n_g64 = K >> 6;      // 32 for K=2048
    const int n_sc = n_g64 >> group_shift;
    const int n_q8 = K >> 5;       // 64 for K=2048

    // Stage pre-scaled BlockQ8_1_Pre ONLY for active tokens in mask (10,240 B SMEM!)
    __shared__ BlockQ8_1_Pre s_x[4][64];
    __shared__ float sm_act[4][32];

    {
        int t_ld = tid >> 6;       // 0..3
        int q_ld = tid & 63;       // 0..63
        if (((mask >> t_ld) & 1) && q_ld < n_q8) {
            w24_stage_q8_pre(x_q8_m4[(long long)t_ld * n_q8 + q_ld], s_x[t_ld][q_ld]);
        }
    }
    __syncthreads();

    const unsigned char* g_base = (const unsigned char*)__ldg(w2_tbl_g + eid);
    const unsigned char* u_base = (const unsigned char*)__ldg(w2_tbl_u + eid);
    const long long q2_bytes = (long long)N_out * (K >> 2);
    const unsigned short* g_sc_base = (const unsigned short*)(g_base + q2_bytes);
    const unsigned short* u_sc_base = (const unsigned short*)(u_base + q2_bytes);

    const int row_base = blockIdx.x * 32;

    if (n_g64 == 32) {
        // Specialized K == 2048 fast path: 1 uint4 LDG.E.128 per lane, zero loop overhead!
        const int sc_idx = lane >> group_shift;
        #pragma unroll
        for (int r_iter = 0; r_iter < 4; ++r_iter) {
            int local_r = r_iter * 8 + warp;
            int row = row_base + local_r;
            if (row < N_out) {
                const uint4* g_row_q2 = ((const uint4*)g_base) + (long long)row * 32;
                const uint4* u_row_q2 = ((const uint4*)u_base) + (long long)row * 32;
                uint4 gv = __ldg(g_row_q2 + lane);
                uint4 uv = __ldg(u_row_q2 + lane);
                float g_sw = w24_f16_to_f32(__ldg(g_sc_base + (long long)row * n_sc + sc_idx));
                float u_sw = w24_f16_to_f32(__ldg(u_sc_base + (long long)row * n_sc + sc_idx));

                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if ((mask >> t) & 1) {
                        const BlockQ8_1_Pre& bq0 = s_x[t][lane << 1];
                        const BlockQ8_1_Pre& bq1 = s_x[t][(lane << 1) + 1];
                        float gs = w24_warp_sum_down(w24_dot_g64_pre(gv, g_sw, bq0, bq1));
                        float us = w24_warp_sum_down(w24_dot_g64_pre(uv, u_sw, bq0, bq1));
                        if (lane == 0) sm_act[t][local_r] = w24_silu(gs) * us;
                    }
                }
            } else if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) sm_act[t][local_r] = 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int r_iter = 0; r_iter < 4; ++r_iter) {
            int local_r = r_iter * 8 + warp;
            int row = row_base + local_r;
            if (row < N_out) {
                const uint4* g_row_q2 = (const uint4*)(g_base + (long long)row * (K >> 2));
                const uint4* u_row_q2 = (const uint4*)(u_base + (long long)row * (K >> 2));
                const unsigned short* g_row_sc = g_sc_base + (long long)row * n_sc;
                const unsigned short* u_row_sc = u_sc_base + (long long)row * n_sc;

                float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (int g = lane; g < n_g64; g += 32) {
                    uint4 gv = __ldg(g_row_q2 + g);
                    uint4 uv = __ldg(u_row_q2 + g);
                    int sc_idx = g >> group_shift;
                    float g_sw = w24_f16_to_f32(__ldg(g_row_sc + sc_idx));
                    float u_sw = w24_f16_to_f32(__ldg(u_row_sc + sc_idx));

                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if ((mask >> t) & 1) {
                            const BlockQ8_1_Pre& bq0 = s_x[t][g << 1];
                            const BlockQ8_1_Pre& bq1 = s_x[t][(g << 1) + 1];
                            g_acc[t] += w24_dot_g64_pre(gv, g_sw, bq0, bq1);
                            u_acc[t] += w24_dot_g64_pre(uv, u_sw, bq0, bq1);
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if ((mask >> t) & 1) {
                        float gs = w24_warp_sum_down(g_acc[t]);
                        float us = w24_warp_sum_down(u_acc[t]);
                        if (lane == 0) sm_act[t][local_r] = w24_silu(gs) * us;
                    }
                }
            } else if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) sm_act[t][local_r] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Parallel 4-warp BlockQ8_1 epilogue directly into out_act_q8_m4[t, slot_t[t], blk_x]
    if (warp < 4 && ((mask >> warp) & 1)) {
        long long n_q8_out = (long long)(N_out >> 5);
        long long dst_blk_idx = ((long long)warp * 8 + slot_t[warp]) * n_q8_out + blockIdx.x;
        unsigned char* dst_blk = out_act_q8_m4 + dst_blk_idx * 36;
        w24_warp_quantize_q8_1_seq(sm_act[warp][lane], lane, dst_blk);
    }
}

// ============================================================================
// 3. Coalesced M=1..4 W2_G128/G64 v3 K=512 8-Lane Sub-Warp Down Projection
//    Pre-scaled SMEM BlockQ8_1_Pre + __launch_bounds__(128, 8) + 16 rows/CTA!
//    Grid: ((N_out + 15) / 16, max_u_w2), Block: (128,)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8)
void moe_coalesced_m4_down_w2_dp4a_kernel(
    const long long* __restrict__ w2_tbl_d,       // [256] device ptrs to packed W2 down
    const BlockQ8_1* __restrict__ act_q8_m4,      // [M, 8, K/32] BlockQ8_1
    const int* __restrict__ u_w2_eids,            // [32] int32
    const int* __restrict__ w2_tok_mask,          // [32] int32
    const int* __restrict__ w2_tok_slot,          // [32, 4] int32
    const int* __restrict__ d_n_u_w2,             // [1] int32
    void* __restrict__ out_moe_down_m4,           // [M, 8, N_out] BF16 or FP32
    int N_out,
    int K,
    int group_shift,                              // 0 for G64, 1 for G128
    int out_is_bf16
) {
    const int u = blockIdx.y;
    if (u >= __ldg(d_n_u_w2)) return;

    const int tid = threadIdx.x;   // 0..127 (4 warps)
    const int warp = tid >> 5;     // 0..3
    const int lane = tid & 31;     // 0..31

    const int eid = __ldg(u_w2_eids + u);
    const int mask = __ldg(w2_tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(w2_tok_slot + u * 4 + 0);
    slot_t[1] = __ldg(w2_tok_slot + u * 4 + 1);
    slot_t[2] = __ldg(w2_tok_slot + u * 4 + 2);
    slot_t[3] = __ldg(w2_tok_slot + u * 4 + 3);

    const int n_g64 = K >> 6;      // 8 for K=512
    const int n_sc = n_g64 >> group_shift;
    const unsigned char* base = (const unsigned char*)__ldg(w2_tbl_d + eid);
    const long long q2_bytes = (long long)N_out * (K >> 2);

    // Fast 8-lane sub-warp path for K == 512 (16 rows/CTA!) with pre-scaled SMEM!
    __shared__ BlockQ8_1_Pre s_x[4][16];
    if (tid < 64) {
        int t_ld = tid >> 4;       // 0..3
        int q_ld = tid & 15;       // 0..15
        if ((mask >> t_ld) & 1) {
            w24_stage_q8_pre(act_q8_m4[((long long)t_ld * 8 + slot_t[t_ld]) * 16 + q_ld], s_x[t_ld][q_ld]);
        }
    }
    __syncthreads();

    const int sub_r = lane >> 3;   // 0..3
    const int g = lane & 7;        // 0..7
    const int row = blockIdx.x * 16 + warp * 4 + sub_r;
    if (row >= N_out) return;

    const uint4* row_q2 = (const uint4*)(base + (long long)row * 128);
    const unsigned short* row_sc = (const unsigned short*)(base + q2_bytes) + (long long)row * n_sc;

    uint4 v = __ldg(row_q2 + g);
    float sw = w24_f16_to_f32(__ldg(row_sc + (g >> group_shift)));

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if ((mask >> t) & 1) {
            float acc = w24_dot_g64_pre(v, sw, s_x[t][g << 1], s_x[t][(g << 1) + 1]);
            acc += __shfl_down_sync(0xffffffffu, acc, 4);
            acc += __shfl_down_sync(0xffffffffu, acc, 2);
            acc += __shfl_down_sync(0xffffffffu, acc, 1);
            if (g == 0) {
                long long idx = ((long long)t * 8 + slot_t[t]) * N_out + row;
                w24_st_out(out_moe_down_m4, idx, acc, out_is_bf16);
            }
        }
    }
}

// ============================================================================
// 4A. Coalesced M=1..4 Native K=512 16-Lane Half-Warp Down Turbo: IQ2_S
//     8 rows/CTA, 100% lane util, 1 row stream across all active tokens!
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_down_k512_iq2_s_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ act_q8_m4,
    const int* __restrict__ u_nat_eids,
    const int* __restrict__ nat_tok_mask,
    const int* __restrict__ nat_tok_slot,
    const int* __restrict__ d_n_u_nat,
    void* __restrict__ out_moe_down_m4,
    const uint2* __restrict__ iq2s_grid,
    int N_out,
    int out_is_bf16
) {
    const int u = blockIdx.y;
    if (u >= __ldg(d_n_u_nat)) return;

    const int tid = threadIdx.x;   // 0..127 (8 half-warps)
    const int hw = tid >> 4;       // 0..7
    const int hlane = tid & 15;    // 0..15

    const int eid = __ldg(u_nat_eids + u);
    const int mask = __ldg(nat_tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(nat_tok_slot + u * 4 + 0);
    slot_t[1] = __ldg(nat_tok_slot + u * 4 + 1);
    slot_t[2] = __ldg(nat_tok_slot + u * 4 + 2);
    slot_t[3] = __ldg(nat_tok_slot + u * 4 + 3);

    __shared__ BlockQ8_1 s_x[4][16];
    __shared__ __align__(16) unsigned char sm_rows[8][176];

    if (tid < 64) {
        int t_ld = tid >> 4;
        int q_ld = tid & 15;
        if ((mask >> t_ld) & 1) {
            s_x[t_ld][q_ld] = act_q8_m4[((long long)t_ld * 8 + slot_t[t_ld]) * 16 + q_ld];
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + hw;
    if (row >= N_out) return;

    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    unsigned char* sm_row = sm_rows[hw];
    w24_stream_row_hw16(W_exp + (long long)row * 164, sm_row, 164, hlane);

    int b = hlane >> 3;
    int ib = hlane & 7;
    const unsigned char* blk = sm_row + b * 82;

    float d_all = w24_ld_f16_sm(blk);
    unsigned int qs32  = w24_ld_u32_sm(blk + 2 + 4 * ib);
    unsigned int sgn32 = w24_ld_u32_sm(blk + 34 + 4 * ib);
    unsigned int qh_b  = blk[66 + ib];
    unsigned int sc_b  = blk[74 + ib];

    float s0 = d_all * (0.25f * (0.5f + (float)(sc_b & 0xFu)));
    float s1 = d_all * (0.25f * (0.5f + (float)(sc_b >> 4)));

    int w[8];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        unsigned int idx = ((qs32 >> (8 * l)) & 0xFFu) | (((qh_b >> (2 * l)) & 3u) << 8);
        uint2 g = __ldg(iq2s_grid + idx);
        unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
        w[2 * l + 0] = w24_apply_signs_i8x4(g.x, sb_l & 0xFu);
        w[2 * l + 1] = w24_apply_signs_i8x4(g.y, sb_l >> 4);
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if ((mask >> t) & 1) {
            const BlockQ8_1& bq = s_x[t][hlane];
            float d8 = w24_f16_to_f32(bq.d_f16);
            int sumi0 = 0, sumi1 = 0;
            sumi0 = w24_dp4a(w[0], bq.qs[0], sumi0);
            sumi0 = w24_dp4a(w[1], bq.qs[1], sumi0);
            sumi0 = w24_dp4a(w[2], bq.qs[2], sumi0);
            sumi0 = w24_dp4a(w[3], bq.qs[3], sumi0);
            sumi1 = w24_dp4a(w[4], bq.qs[4], sumi1);
            sumi1 = w24_dp4a(w[5], bq.qs[5], sumi1);
            sumi1 = w24_dp4a(w[6], bq.qs[6], sumi1);
            sumi1 = w24_dp4a(w[7], bq.qs[7], sumi1);
            float acc = w24_halfwarp_sum_16(d8 * fmaf(s0, (float)sumi0, s1 * (float)sumi1));
            if (hlane == 0) {
                long long idx = ((long long)t * 8 + slot_t[t]) * N_out + row;
                w24_st_out(out_moe_down_m4, idx, acc, out_is_bf16);
            }
        }
    }
}

// ============================================================================
// 4B. Coalesced M=1..4 Native K=512 16-Lane Half-Warp Down Turbo: IQ3_XXS
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_down_k512_iq3_xxs_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ act_q8_m4,
    const int* __restrict__ u_nat_eids,
    const int* __restrict__ nat_tok_mask,
    const int* __restrict__ nat_tok_slot,
    const int* __restrict__ d_n_u_nat,
    void* __restrict__ out_moe_down_m4,
    const unsigned int* __restrict__ iq3xxs_grid,
    int N_out,
    int out_is_bf16
) {
    const int u = blockIdx.y;
    if (u >= __ldg(d_n_u_nat)) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;

    const int eid = __ldg(u_nat_eids + u);
    const int mask = __ldg(nat_tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(nat_tok_slot + u * 4 + 0);
    slot_t[1] = __ldg(nat_tok_slot + u * 4 + 1);
    slot_t[2] = __ldg(nat_tok_slot + u * 4 + 2);
    slot_t[3] = __ldg(nat_tok_slot + u * 4 + 3);

    __shared__ BlockQ8_1 s_x[4][16];
    __shared__ __align__(16) unsigned char sm_rows[8][208];

    if (tid < 64) {
        int t_ld = tid >> 4;
        int q_ld = tid & 15;
        if ((mask >> t_ld) & 1) {
            s_x[t_ld][q_ld] = act_q8_m4[((long long)t_ld * 8 + slot_t[t_ld]) * 16 + q_ld];
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + hw;
    if (row >= N_out) return;

    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    unsigned char* sm_row = sm_rows[hw];
    w24_stream_row_hw16(W_exp + (long long)row * 196, sm_row, 196, hlane);

    int b = hlane >> 3;
    int ib = hlane & 7;
    const unsigned char* blk = sm_row + b * 98;

    float d_all = w24_ld_f16_sm(blk);
    unsigned int qs0   = w24_ld_u32_sm(blk + 2 + 8 * ib);
    unsigned int qs1   = w24_ld_u32_sm(blk + 6 + 8 * ib);
    unsigned int aux32 = w24_ld_u32_sm(blk + 66 + 4 * ib);

    float scale = d_all * (0.5f * (0.5f + (float)(aux32 >> 28)));

    int w[8];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        unsigned int q_word = (l < 2) ? qs0 : qs1;
        int sh = (l & 1) * 16;
        unsigned int g0 = __ldg(iq3xxs_grid + ((q_word >> sh) & 0xFFu));
        unsigned int g1 = __ldg(iq3xxs_grid + ((q_word >> (sh + 8)) & 0xFFu));
        unsigned int s7 = (aux32 >> (7 * l)) & 0x7Fu;
        unsigned int s8 = s7 | ((__popc(s7) & 1u) << 7);
        w[2 * l + 0] = w24_apply_signs_i8x4(g0, s8 & 0xFu);
        w[2 * l + 1] = w24_apply_signs_i8x4(g1, s8 >> 4);
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if ((mask >> t) & 1) {
            const BlockQ8_1& bq = s_x[t][hlane];
            float d8 = w24_f16_to_f32(bq.d_f16);
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sumi = w24_dp4a(w[j], bq.qs[j], sumi);
            float acc = w24_halfwarp_sum_16(scale * d8 * (float)sumi);
            if (hlane == 0) {
                long long idx = ((long long)t * 8 + slot_t[t]) * N_out + row;
                w24_st_out(out_moe_down_m4, idx, acc, out_is_bf16);
            }
        }
    }
}

// ============================================================================
// 4C. Coalesced M=1..4 Native K=512 16-Lane Half-Warp Down Turbo: IQ3_S
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_down_k512_iq3_s_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ act_q8_m4,
    const int* __restrict__ u_nat_eids,
    const int* __restrict__ nat_tok_mask,
    const int* __restrict__ nat_tok_slot,
    const int* __restrict__ d_n_u_nat,
    void* __restrict__ out_moe_down_m4,
    const unsigned int* __restrict__ iq3s_grid,
    int N_out,
    int out_is_bf16
) {
    const int u = blockIdx.y;
    if (u >= __ldg(d_n_u_nat)) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;

    const int eid = __ldg(u_nat_eids + u);
    const int mask = __ldg(nat_tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(nat_tok_slot + u * 4 + 0);
    slot_t[1] = __ldg(nat_tok_slot + u * 4 + 1);
    slot_t[2] = __ldg(nat_tok_slot + u * 4 + 2);
    slot_t[3] = __ldg(nat_tok_slot + u * 4 + 3);

    __shared__ BlockQ8_1 s_x[4][16];
    __shared__ __align__(16) unsigned char sm_rows[8][224];

    if (tid < 64) {
        int t_ld = tid >> 4;
        int q_ld = tid & 15;
        if ((mask >> t_ld) & 1) {
            s_x[t_ld][q_ld] = act_q8_m4[((long long)t_ld * 8 + slot_t[t_ld]) * 16 + q_ld];
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + hw;
    if (row >= N_out) return;

    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    unsigned char* sm_row = sm_rows[hw];
    w24_stream_row_hw16(W_exp + (long long)row * 220, sm_row, 220, hlane);

    int b = hlane >> 3;
    int ib = hlane & 7;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);
    const unsigned char* blk = sm_row + b * 110;

    float d_all = w24_ld_f16_sm(blk);
    unsigned int qs0   = w24_ld_u32_sm(blk + 2 + 8 * ib);
    unsigned int qs1   = w24_ld_u32_sm(blk + 6 + 8 * ib);
    unsigned int qh_b  = blk[66 + ib];
    unsigned int sgn32 = w24_ld_u32_sm(blk + 74 + 4 * ib);
    unsigned int sc_b  = blk[106 + sc_idx];

    float scale = d_all * (float)(1 + 2 * (int)((sc_b >> sc_shift) & 0xFu));

    int w[8];
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        unsigned int q_word = (l < 2) ? qs0 : qs1;
        int sh = (l & 1) * 16;
        unsigned int idx0 = ((q_word >> sh) & 0xFFu) | (((qh_b >> (2 * l)) & 1u) << 8);
        unsigned int idx1 = ((q_word >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8);
        unsigned int g0 = __ldg(iq3s_grid + idx0);
        unsigned int g1 = __ldg(iq3s_grid + idx1);
        unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
        w[2 * l + 0] = w24_apply_signs_i8x4(g0, sb_l & 0xFu);
        w[2 * l + 1] = w24_apply_signs_i8x4(g1, sb_l >> 4);
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if ((mask >> t) & 1) {
            const BlockQ8_1& bq = s_x[t][hlane];
            float d8 = w24_f16_to_f32(bq.d_f16);
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sumi = w24_dp4a(w[j], bq.qs[j], sumi);
            float acc = w24_halfwarp_sum_16(scale * d8 * (float)sumi);
            if (hlane == 0) {
                long long idx = ((long long)t * 8 + slot_t[t]) * N_out + row;
                w24_st_out(out_moe_down_m4, idx, acc, out_is_bf16);
            }
        }
    }
}

// ============================================================================
// 4D. Coalesced M=1..4 Native K=512 16-Lane Half-Warp Down Turbo: Q4_K
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_down_k512_q4_k_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ act_q8_m4,
    const int* __restrict__ u_nat_eids,
    const int* __restrict__ nat_tok_mask,
    const int* __restrict__ nat_tok_slot,
    const int* __restrict__ d_n_u_nat,
    void* __restrict__ out_moe_down_m4,
    int N_out,
    int out_is_bf16
) {
    const int u = blockIdx.y;
    if (u >= __ldg(d_n_u_nat)) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;

    const int eid = __ldg(u_nat_eids + u);
    const int mask = __ldg(nat_tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(nat_tok_slot + u * 4 + 0);
    slot_t[1] = __ldg(nat_tok_slot + u * 4 + 1);
    slot_t[2] = __ldg(nat_tok_slot + u * 4 + 2);
    slot_t[3] = __ldg(nat_tok_slot + u * 4 + 3);

    __shared__ BlockQ8_1 s_x[4][16];
    __shared__ __align__(16) unsigned char sm_rows[8][288];

    if (tid < 64) {
        int t_ld = tid >> 4;
        int q_ld = tid & 15;
        if ((mask >> t_ld) & 1) {
            s_x[t_ld][q_ld] = act_q8_m4[((long long)t_ld * 8 + slot_t[t_ld]) * 16 + q_ld];
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + hw;
    if (row >= N_out) return;

    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    unsigned char* sm_row = sm_rows[hw];
    w24_stream_row_hw16(W_exp + (long long)row * 288, sm_row, 288, hlane);

    int b = hlane >> 3;
    int j = (hlane >> 1) & 3;
    int sub2 = hlane & 1;
    const unsigned char* blk = sm_row + b * 144;

    float d = w24_ld_f16_sm(blk);
    float dmin = w24_ld_f16_sm(blk + 2);
    unsigned char sc0, m0, sc1, m1;
    w24_get_scale_min_k4_sm(2 * j,     blk + 4, sc0, m0);
    w24_get_scale_min_k4_sm(2 * j + 1, blk + 4, sc1, m1);

    const unsigned int* q32 = (const unsigned int*)(blk + 16 + 32 * j + 16 * sub2);
    unsigned int v0 = q32[0], v1 = q32[1], v2 = q32[2], v3 = q32[3];
    int q_off = sub2 * 4;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if ((mask >> t) & 1) {
            const BlockQ8_1& bq0 = s_x[t][(b << 3) + 2 * j];
            const BlockQ8_1& bq1 = s_x[t][(b << 3) + 2 * j + 1];
            int dot0 = 0, dot1 = 0;
            dot0 = w24_dp4a((int)(v0 & 0x0F0F0F0Fu), bq0.qs[q_off + 0], dot0);
            dot0 = w24_dp4a((int)(v1 & 0x0F0F0F0Fu), bq0.qs[q_off + 1], dot0);
            dot0 = w24_dp4a((int)(v2 & 0x0F0F0F0Fu), bq0.qs[q_off + 2], dot0);
            dot0 = w24_dp4a((int)(v3 & 0x0F0F0F0Fu), bq0.qs[q_off + 3], dot0);
            dot1 = w24_dp4a((int)((v0 >> 4) & 0x0F0F0F0Fu), bq1.qs[q_off + 0], dot1);
            dot1 = w24_dp4a((int)((v1 >> 4) & 0x0F0F0F0Fu), bq1.qs[q_off + 1], dot1);
            dot1 = w24_dp4a((int)((v2 >> 4) & 0x0F0F0F0Fu), bq1.qs[q_off + 2], dot1);
            dot1 = w24_dp4a((int)((v3 >> 4) & 0x0F0F0F0Fu), bq1.qs[q_off + 3], dot1);

            float acc = (d * (float)sc0) * w24_f16_to_f32(bq0.d_f16) * (float)dot0
                      + (d * (float)sc1) * w24_f16_to_f32(bq1.d_f16) * (float)dot1;
            if (sub2 == 0) {
                acc -= (dmin * (float)m0) * w24_f16_to_f32(bq0.s_f16)
                     + (dmin * (float)m1) * w24_f16_to_f32(bq1.s_f16);
            }
            acc = w24_halfwarp_sum_16(acc);
            if (hlane == 0) {
                long long idx = ((long long)t * 8 + slot_t[t]) * N_out + row;
                w24_st_out(out_moe_down_m4, idx, acc, out_is_bf16);
            }
        }
    }
}

// ============================================================================
// 5. Batched-M Fused MoE Reduce + Shared Gate + HC Combine + Next RMSNorm + Q8_1
//    Grid: (hc, M), Block: (256,) -> 1 launch instead of M launches!
// ============================================================================
extern "C" __global__ void moe_reduce_m4_hc_combine_rmsnorm_q8_1_kernel(
    const unsigned short* __restrict__ moe_down_m4,  // [M, top_k, n_embd] BF16
    const float* __restrict__ topk_weights_m4,       // [M, top_k] FP32
    const int* __restrict__ d_k_active_m4,           // [M] INT32 (nullable)
    const unsigned short* __restrict__ sh_down_m4,   // [M, n_embd] BF16
    const float* __restrict__ sh_gate_w,             // [n_embd] FP32
    const unsigned short* __restrict__ cur_bf16_m4,  // [M, n_embd] BF16
    unsigned short* __restrict__ res_hc_m4,          // [M, hc, n_embd] BF16 (in-place!)
    const float* __restrict__ ffn_inject_m4,         // [M, hc] FP32
    const unsigned short* __restrict__ next_w_norm,  // [hc, n_embd] BF16 (nullable)
    unsigned short* __restrict__ out_xn_m4,          // [M, hc, n_embd] BF16 (nullable)
    unsigned char* __restrict__ out_xn_q8_m4,        // [M, hc * (n_embd/32) * 36] (nullable)
    int hc,
    int top_k,
    int n_embd,
    float eps
) {
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_groups = n_embd >> 5;

    __shared__ float smem[8];
    __shared__ float sm_w[16];

    const unsigned short* cur_m = cur_bf16_m4 + (long long)m * n_embd;
    const unsigned short* sh_m = sh_down_m4 + (long long)m * n_embd;
    const unsigned short* moe_m = moe_down_m4 + (long long)m * top_k * n_embd;
    const float* w_m = topk_weights_m4 + (long long)m * top_k;

    float gate_dot = 0.0f;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        gate_dot = fmaf(__ldg(sh_gate_w + j), w24_bf16_to_f32(__ldg(cur_m + j)), gate_dot);
    }
    float sh_gate = w24_fast_sigmoid(w24_block_reduce_sum_256(gate_dot, smem));

    int k_act = (d_k_active_m4 != 0) ? __ldg(d_k_active_m4 + m) : top_k;
    if (k_act < 0) k_act = 0;
    if (k_act > top_k) k_act = top_k;

    if (tid < k_act && tid < 16) {
        sm_w[tid] = __ldg(w_m + tid);
    }
    __syncthreads();

    const float w_inj = 2.0f * w24_fast_sigmoid(__ldg(ffn_inject_m4 + (long long)m * hc + s));
    const long long hc_row_off = ((long long)m * hc + s) * n_embd;
    unsigned short* r_row = res_hc_m4 + hc_row_off;

    float r_cache[8];
    float sum_sq = 0.0f;
    int idx_cache = 0;

    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float blk_j = sh_gate * w24_bf16_to_f32(__ldg(sh_m + j));
        for (int i = 0; i < k_act; ++i) {
            blk_j = fmaf(sm_w[i], w24_bf16_to_f32(__ldg(moe_m + (long long)i * n_embd + j)), blk_j);
        }
        blk_j = w24_bf16_to_f32(w24_f32_to_bf16(blk_j));
        float r_old = w24_bf16_to_f32(r_row[j]);
        unsigned short r_bf16 = w24_f32_to_bf16(r_old + blk_j * w_inj);
        r_row[j] = r_bf16;

        if (next_w_norm != 0) {
            float rf = w24_bf16_to_f32(r_bf16);
            if (idx_cache < 8) r_cache[idx_cache] = rf;
            idx_cache++;
            sum_sq = fmaf(rf, rf, sum_sq);
        }
    }

    if (next_w_norm == 0) return;

    float total_sq = w24_block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)n_embd + eps);

    const unsigned short* w_row = next_w_norm + (long long)s * n_embd;
    unsigned short* o_row = (out_xn_m4 != 0) ? (out_xn_m4 + hc_row_off) : 0;
    unsigned char* q_row = (out_xn_q8_m4 != 0) ? (out_xn_q8_m4 + ((long long)m * hc + s) * n_groups * 36) : 0;

    idx_cache = 0;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float rf = (idx_cache < 8) ? r_cache[idx_cache] : w24_bf16_to_f32(r_row[j]);
        idx_cache++;
        float xn_f = rf * inv_rms * w24_bf16_to_f32(__ldg(w_row + j));
        unsigned short xn_bf16 = w24_f32_to_bf16(xn_f);
        if (o_row != 0) o_row[j] = xn_bf16;
        if (q_row != 0) {
            w24_warp_quantize_q8_1_seq(w24_bf16_to_f32(xn_bf16), lane, q_row + (long long)g * 36);
        }
    }
}

// ============================================================================
// 6. Batched-M Post-Attention HC Combine + FFN RMSNorm + BlockQ8_1
//    Grid: (hc, M), Block: (256,) -> 1 launch instead of M launches!
// ============================================================================
extern "C" __global__ void hc_combine_m4_and_rmsnorm_q8_1_kernel(
    unsigned short* __restrict__ res_hc_m4,          // [M, hc, n_embd] BF16 (in-place)
    const unsigned short* __restrict__ attn_out_m4,  // [M, n_embd] BF16
    const float* __restrict__ attn_inj_m4,           // [M, hc] FP32
    const unsigned short* __restrict__ ffn_w_norm,   // [hc, n_embd] BF16
    unsigned short* __restrict__ out_xn_m4,          // [M, hc, n_embd] BF16
    unsigned char* __restrict__ out_xn_q8_m4,        // [M, hc * (n_embd/32) * 36]
    int hc,
    int n_embd,
    float eps
) {
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_groups = n_embd >> 5;

    __shared__ float smem[8];

    const float w_inj = 2.0f * w24_fast_sigmoid(__ldg(attn_inj_m4 + (long long)m * hc + s));
    const long long hc_row_off = ((long long)m * hc + s) * n_embd;
    unsigned short* r_row = res_hc_m4 + hc_row_off;
    const unsigned short* a_row = attn_out_m4 + (long long)m * n_embd;

    float r_cache[8];
    float sum_sq = 0.0f;
    int idx_cache = 0;

    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float r_old = w24_bf16_to_f32(r_row[j]);
        float a_val = w24_bf16_to_f32(__ldg(a_row + j));
        unsigned short r_bf16 = w24_f32_to_bf16(r_old + a_val * w_inj);
        r_row[j] = r_bf16;
        float rf = w24_bf16_to_f32(r_bf16);
        if (idx_cache < 8) r_cache[idx_cache] = rf;
        idx_cache++;
        sum_sq = fmaf(rf, rf, sum_sq);
    }

    float total_sq = w24_block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)n_embd + eps);

    const unsigned short* w_row = ffn_w_norm + (long long)s * n_embd;
    unsigned short* o_row = out_xn_m4 + hc_row_off;
    unsigned char* q_row = out_xn_q8_m4 + ((long long)m * hc + s) * n_groups * 36;

    idx_cache = 0;
    for (int g = warp; g < n_groups; g += 8) {
        int j = (g << 5) + lane;
        float rf = (idx_cache < 8) ? r_cache[idx_cache] : w24_bf16_to_f32(r_row[j]);
        idx_cache++;
        float xn_f = rf * inv_rms * w24_bf16_to_f32(__ldg(w_row + j));
        unsigned short xn_bf16 = w24_f32_to_bf16(xn_f);
        o_row[j] = xn_bf16;
        w24_warp_quantize_q8_1_seq(w24_bf16_to_f32(xn_bf16), lane, q_row + (long long)g * 36);
    }
}
"""

_W24_MOD: Optional[CudaModule] = None


def _get_w24_module() -> CudaModule:
    global _W24_MOD
    if _W24_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _W24_MOD = compile_and_load(
            _WAVE24_MTP_W2_CUDA_SRC,
            name="qwen4_wave24_mtp_w2_sm86_v2",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _W24_MOD


def moe_split_coalesce_m4_nat_w2(
    topk_ids_m4: torch.Tensor,
    d_k_active_m4: Optional[torch.Tensor],
    is_w2_u8: torch.Tensor,
    u_nat_eids: torch.Tensor,
    nat_tok_mask: torch.Tensor,
    nat_tok_slot: torch.Tensor,
    d_n_u_nat: torch.Tensor,
    u_w2_eids: torch.Tensor,
    w2_tok_mask: torch.Tensor,
    w2_tok_slot: torch.Tensor,
    d_n_u_w2: torch.Tensor,
    d_u_nat_accum: Optional[torch.Tensor] = None,
    d_u_w2_accum: Optional[torch.Tensor] = None,
    d_w2_hits_accum: Optional[torch.Tensor] = None,
) -> None:
    """1-warp zero-sync split & deduplication of active M=1..4 slots into Native & W2_G128."""
    M = int(topk_ids_m4.shape[0])
    assert 1 <= M <= 4 and int(topk_ids_m4.shape[1]) == 8
    _get_w24_module().get_kernel("moe_split_coalesce_m4_nat_w2_kernel").launch(
        (1,),
        (32,),
        (
            topk_ids_m4,
            d_k_active_m4 if d_k_active_m4 is not None else ctypes.c_uint64(0),
            is_w2_u8,
            u_nat_eids,
            nat_tok_mask,
            nat_tok_slot,
            d_n_u_nat,
            u_w2_eids,
            w2_tok_mask,
            w2_tok_slot,
            d_n_u_w2,
            d_u_nat_accum if d_u_nat_accum is not None else ctypes.c_uint64(0),
            d_u_w2_accum if d_u_w2_accum is not None else ctypes.c_uint64(0),
            d_w2_hits_accum if d_w2_hits_accum is not None else ctypes.c_uint64(0),
            int(M),
        ),
    )


def moe_coalesced_m4_fused_gate_up_swiglu_w2_dp4a(
    w2_tbl_g: torch.Tensor,
    w2_tbl_u: torch.Tensor,
    x_q8_m4: torch.Tensor,
    u_w2_eids: torch.Tensor,
    w2_tok_mask: torch.Tensor,
    w2_tok_slot: torch.Tensor,
    d_n_u_w2: torch.Tensor,
    out_act_q8_m4: torch.Tensor,
    N_out: int,
    K: int,
    M: int = 4,
    group_size: int = 128,
) -> None:
    """Coalesced M=1..4 W2_G128/G64 Fused Gate+Up+SwiGLU+BlockQ8_1 (1 GDDR6 read per shared W2 expert!)."""
    group_shift = 1 if int(group_size) == 128 else 0
    max_u = int(M) * 8
    _get_w24_module().get_kernel("moe_coalesced_m4_fused_gate_up_swiglu_w2_dp4a_kernel").launch(
        ((int(N_out) + 31) // 32, max_u),
        (256,),
        (
            w2_tbl_g,
            w2_tbl_u,
            x_q8_m4,
            u_w2_eids,
            w2_tok_mask,
            w2_tok_slot,
            d_n_u_w2,
            out_act_q8_m4,
            int(N_out),
            int(K),
            int(group_shift),
        ),
    )


def moe_coalesced_m4_down_w2_dp4a(
    w2_tbl_d: torch.Tensor,
    act_q8_m4: torch.Tensor,
    u_w2_eids: torch.Tensor,
    w2_tok_mask: torch.Tensor,
    w2_tok_slot: torch.Tensor,
    d_n_u_w2: torch.Tensor,
    out_moe_down_m4: torch.Tensor,
    N_out: int,
    K: int,
    M: int = 4,
    group_size: int = 128,
) -> None:
    """Coalesced M=1..4 W2_G128/G64 K=512 8-lane sub-warp Down projection directly into `_moe_down_m4`!"""
    assert int(K) == 512, f"Expected K=512 for W2 Down fast path, got {K}"
    group_shift = 1 if int(group_size) == 128 else 0
    out_is_bf16 = 1 if out_moe_down_m4.dtype == torch.bfloat16 else 0
    max_u = int(M) * 8
    _get_w24_module().get_kernel("moe_coalesced_m4_down_w2_dp4a_kernel").launch(
        ((int(N_out) + 15) // 16, max_u),
        (128,),
        (
            w2_tbl_d,
            act_q8_m4,
            u_w2_eids,
            w2_tok_mask,
            w2_tok_slot,
            d_n_u_w2,
            out_moe_down_m4,
            int(N_out),
            int(K),
            int(group_shift),
            int(out_is_bf16),
        ),
    )


def moe_coalesced_m4_down_k512_native_turbo(
    ptr_table_256: torch.Tensor,
    act_q8_m4: torch.Tensor,
    u_nat_eids: torch.Tensor,
    nat_tok_mask: torch.Tensor,
    nat_tok_slot: torch.Tensor,
    d_n_u_nat: torch.Tensor,
    out_moe_down_m4: torch.Tensor,
    ggml_type: Union[int, str],
    N_out: int,
    K: int = 512,
    M: int = 4,
) -> None:
    """Coalesced M=1..4 16-lane half-warp Native K=512 Down Turbo (IQ2_S, IQ3_XXS, IQ3_S, Q4_K)."""
    assert int(K) == 512, f"Expected K=512, got {K}"
    tid = resolve_ggml_type(ggml_type)
    out_is_bf16 = 1 if out_moe_down_m4.dtype == torch.bfloat16 else 0
    max_u = int(M) * 8
    grid = ((int(N_out) + 7) // 8, max_u)
    block = (128,)
    mod = _get_w24_module()

    if tid in (GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S):
        iq2s_lut, iq3xxs_lut, iq3s_lut = _get_iq_dp4a_luts(out_moe_down_m4.device)
        if tid == GGML_TYPE_IQ2_S:
            kname, lut = "moe_coalesced_m4_down_k512_iq2_s_kernel", iq2s_lut
        elif tid == GGML_TYPE_IQ3_XXS:
            kname, lut = "moe_coalesced_m4_down_k512_iq3_xxs_kernel", iq3xxs_lut
        else:
            kname, lut = "moe_coalesced_m4_down_k512_iq3_s_kernel", iq3s_lut
        mod.get_kernel(kname).launch(
            grid,
            block,
            (
                ptr_table_256, act_q8_m4, u_nat_eids, nat_tok_mask, nat_tok_slot, d_n_u_nat,
                out_moe_down_m4, lut, int(N_out), int(out_is_bf16),
            ),
        )
    elif tid == GGML_TYPE_Q4_K:
        mod.get_kernel("moe_coalesced_m4_down_k512_q4_k_kernel").launch(
            grid,
            block,
            (
                ptr_table_256, act_q8_m4, u_nat_eids, nat_tok_mask, nat_tok_slot, d_n_u_nat,
                out_moe_down_m4, int(N_out), int(out_is_bf16),
            ),
        )
    else:
        raise ValueError(f"Unsupported ggml_type {ggml_type} for coalesced M=4 K=512 Native Down Turbo")


def moe_reduce_m4_hc_combine_rmsnorm_q8_1(
    moe_down_m4: torch.Tensor,
    topk_weights_m4: torch.Tensor,
    d_k_active_m4: Optional[torch.Tensor],
    sh_down_m4: torch.Tensor,
    sh_gate_w: torch.Tensor,
    cur_bf16_m4: torch.Tensor,
    res_hc_m4: torch.Tensor,
    ffn_inject_m4: torch.Tensor,
    next_w_norm: Optional[torch.Tensor],
    out_xn_m4: Optional[torch.Tensor],
    out_xn_q8_m4: Optional[torch.Tensor],
    eps: float = 1e-6,
) -> None:
    """Batched-M Fused MoE Reduce + Shared Gate + HC Combine + Next RMSNorm + BlockQ8_1 (1 launch!)."""
    M, top_k, n_embd = int(moe_down_m4.shape[0]), int(moe_down_m4.shape[1]), int(moe_down_m4.shape[2])
    hc = int(res_hc_m4.shape[1])
    _get_w24_module().get_kernel("moe_reduce_m4_hc_combine_rmsnorm_q8_1_kernel").launch(
        (hc, M),
        (256,),
        (
            moe_down_m4,
            topk_weights_m4,
            d_k_active_m4 if d_k_active_m4 is not None else ctypes.c_uint64(0),
            sh_down_m4,
            sh_gate_w,
            cur_bf16_m4,
            res_hc_m4,
            ffn_inject_m4,
            next_w_norm if next_w_norm is not None else ctypes.c_uint64(0),
            out_xn_m4 if (next_w_norm is not None and out_xn_m4 is not None) else ctypes.c_uint64(0),
            out_xn_q8_m4 if (next_w_norm is not None and out_xn_q8_m4 is not None) else ctypes.c_uint64(0),
            int(hc),
            int(top_k),
            int(n_embd),
            float(eps),
        ),
    )


def hc_combine_m4_and_rmsnorm_q8_1(
    res_hc_m4: torch.Tensor,
    attn_out_m4: torch.Tensor,
    attn_inj_m4: torch.Tensor,
    ffn_w_norm: torch.Tensor,
    out_xn_m4: torch.Tensor,
    out_xn_q8_m4: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """Batched-M Post-Attention HC Combine + FFN RMSNorm + BlockQ8_1 (1 launch!)."""
    M, hc, n_embd = int(res_hc_m4.shape[0]), int(res_hc_m4.shape[1]), int(res_hc_m4.shape[2])
    _get_w24_module().get_kernel("hc_combine_m4_and_rmsnorm_q8_1_kernel").launch(
        (hc, M),
        (256,),
        (
            res_hc_m4,
            attn_out_m4,
            attn_inj_m4,
            ffn_w_norm,
            out_xn_m4,
            out_xn_q8_m4,
            int(hc),
            int(n_embd),
            float(eps),
        ),
    )


# ============================================================================
# Part 3: Standalone Unit Tests (run with gpu_lock!)
# ============================================================================

@torch.inference_mode()
def run_unit_tests() -> Dict[str, Any]:
    from gpu_lock import gpu_lock
    from fused_native_wave10_kernels import moe_reduce_and_hc_combine_rmsnorm_q8_1
    from ggml_gemv_kernels import quantize_x_q8_1
    from qwen4_cold_w2_kernels import (
        moe_batched_fused_gate_up_swiglu_w2_dp4a,
        moe_batched_gemv_w2_dp4a,
    )

    # 1. Convert blk.40 on CPU (0 VRAM!) if not already cached
    if not os.path.exists(DEFAULT_MTP_W2_BIN):
        conv_info = convert_blk40_mtp_w2(verbose=True)
    else:
        conv_info = {"cached": True, "path": DEFAULT_MTP_W2_BIN}

    with gpu_lock("mtp-spec-god-utest", timeout_s=1800.0):
        dev = torch.device("cuda:0")
        torch.manual_seed(42)

        # 2. Test moe_split_coalesce_m4_nat_w2 + Coalesced M=4 W2 Gate+Up+SwiGLU+Q8_1 + Down!
        M, top_k, n_exp, N_ff, K_emb = 4, 8, 256, 512, 2048
        is_w2 = torch.zeros((n_exp,), device=dev, dtype=torch.uint8)
        is_w2[100:200] = 1

        # Craft overlapping Native & W2 experts across M=4 tokens with variable d_k_active
        topk_ids = torch.tensor([
            [5, 102, 12, 105, 20, 102, 30, 40],  # k_act=5 -> [5, 102, 12, 105, 20]
            [5, 105, 18, 110, 20, 115, 0,  0],   # k_act=6 -> [5, 105, 18, 110, 20, 115]
            [102, 12, 105, 33, 0,  0,  0,  0],   # k_act=4 -> [102, 12, 105, 33]
            [110, 102, 5, 120, 12, 0,  0,  0],   # k_act=5 -> [110, 102, 5, 120, 12]
        ], device=dev, dtype=torch.int32)
        d_k_act = torch.tensor([5, 6, 4, 5], device=dev, dtype=torch.int32)

        u_nat_eids = torch.empty((32,), device=dev, dtype=torch.int32)
        nat_mask = torch.empty((32,), device=dev, dtype=torch.int32)
        nat_slot = torch.empty((32, 4), device=dev, dtype=torch.int32)
        d_n_u_nat = torch.zeros((1,), device=dev, dtype=torch.int32)

        u_w2_eids = torch.empty((32,), device=dev, dtype=torch.int32)
        w2_mask = torch.empty((32,), device=dev, dtype=torch.int32)
        w2_slot = torch.empty((32, 4), device=dev, dtype=torch.int32)
        d_n_u_w2 = torch.zeros((1,), device=dev, dtype=torch.int32)

        moe_split_coalesce_m4_nat_w2(
            topk_ids, d_k_act, is_w2,
            u_nat_eids, nat_mask, nat_slot, d_n_u_nat,
            u_w2_eids, w2_mask, w2_slot, d_n_u_w2,
        )
        torch.cuda.synchronize(dev)
        n_un = int(d_n_u_nat.item())
        n_uw = int(d_n_u_w2.item())
        # Expected unique Native: {5, 12, 20, 18, 33} = 5; unique W2: {102, 105, 110, 115, 120} = 5
        assert n_un == 5, f"Expected 5 unique Native, got {n_un}"
        assert n_uw == 5, f"Expected 5 unique W2, got {n_uw}"

        # Load real blk.40 W2_G128 experts to test Coalesced M=4 W2 vs Per-Token W2!
        w2_bufs, w2_ptrs, _hdr = load_blk40_mtp_w2_gpu(device=dev, verbose=True)

        x_bf16 = (torch.randn((M, K_emb), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        x_q8 = torch.empty((M, (K_emb // 32) * 36), device=dev, dtype=torch.uint8)
        quantize_x_q8_1(x_bf16, x_q8)

        act_q8_coal = torch.zeros((M, top_k, (N_ff // 32) * 36), device=dev, dtype=torch.uint8)
        down_coal = torch.zeros((M, top_k, K_emb), device=dev, dtype=torch.bfloat16)

        moe_coalesced_m4_fused_gate_up_swiglu_w2_dp4a(
            w2_ptrs["ffn_gate_exps.weight"], w2_ptrs["ffn_up_exps.weight"],
            x_q8, u_w2_eids, w2_mask, w2_slot, d_n_u_w2,
            act_q8_coal, N_out=N_ff, K=K_emb, M=M, group_size=128,
        )
        moe_coalesced_m4_down_w2_dp4a(
            w2_ptrs["ffn_down_exps.weight"], act_q8_coal,
            u_w2_eids, w2_mask, w2_slot, d_n_u_w2,
            down_coal, N_out=K_emb, K=N_ff, M=M, group_size=128,
        )

        # Reference: per-token W2 kernels on each active W2 slot
        down_ref = torch.zeros((M, top_k, K_emb), device=dev, dtype=torch.bfloat16)
        for m in range(M):
            k_act_m = int(d_k_act[m].item())
            w2_slots_m = [k for k in range(k_act_m) if int(is_w2[topk_ids[m, k]].item()) == 1]
            if not w2_slots_m:
                continue
            eids_m = torch.tensor([int(topk_ids[m, k].item()) for k in w2_slots_m], device=dev, dtype=torch.int64)
            pg = w2_ptrs["ffn_gate_exps.weight"].index_select(0, eids_m)
            pu = w2_ptrs["ffn_up_exps.weight"].index_select(0, eids_m)
            pd = w2_ptrs["ffn_down_exps.weight"].index_select(0, eids_m)
            act_1 = torch.empty((len(w2_slots_m), (N_ff // 32) * 36), device=dev, dtype=torch.uint8)
            dn_1 = torch.empty((len(w2_slots_m), K_emb), device=dev, dtype=torch.bfloat16)
            moe_batched_fused_gate_up_swiglu_w2_dp4a(pg, pu, x_q8[m], act_1, N_out=N_ff, K=K_emb, top_k=len(w2_slots_m), group_size=128)
            moe_batched_gemv_w2_dp4a(pd, act_1, dn_1, N_out=K_emb, K=N_ff, top_k=len(w2_slots_m), group_size=128, x_is_per_slot=True)
            for idx_s, k in enumerate(w2_slots_m):
                down_ref[m, k].copy_(dn_1[idx_s])

        torch.cuda.synchronize(dev)
        cos_w2 = float(F.cosine_similarity(down_coal.float().reshape(1, -1), down_ref.float().reshape(1, -1)).item())
        max_w2 = float((down_coal.float() - down_ref.float()).abs().max().item())
        assert cos_w2 >= 0.999999 and max_w2 == 0.0, f"W2 M=4 mismatch: cos={cos_w2}, max={max_w2}"

        # 3. Test moe_reduce_m4_hc_combine_rmsnorm_q8_1 vs per-token reference
        hc = 4
        moe_dn = (torch.randn((M, top_k, K_emb), device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
        tw = torch.rand((M, top_k), device=dev, dtype=torch.float32)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        sh_dn = (torch.randn((M, K_emb), device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
        sh_gw = (torch.randn((K_emb,), device=dev, dtype=torch.float32) * 0.1).contiguous()
        cur_m = (torch.randn((M, K_emb), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        res_init = (torch.randn((M, hc, K_emb), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
        inj = torch.randn((M, hc), device=dev, dtype=torch.float32).contiguous()
        nw = (torch.randn((hc, K_emb), device=dev, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()

        res_ref = res_init.clone()
        xn_ref = torch.empty_like(res_init)
        q8_ref = torch.empty((M, hc * (K_emb // 32) * 36), device=dev, dtype=torch.uint8)
        for m in range(M):
            moe_reduce_and_hc_combine_rmsnorm_q8_1(
                moe_down=moe_dn[m], topk_weights=tw[m], sh_down=sh_dn[m], sh_gate_w=sh_gw,
                cur_bf16=cur_m[m], res_hc=res_ref[m], ffn_inject=inj[m], next_w_norm=nw,
                out_xn=xn_ref[m], out_xn_q8_1=q8_ref[m], d_k_active=d_k_act[m : m + 1], eps=1e-6,
            )

        res_got = res_init.clone()
        xn_got = torch.empty_like(res_init)
        q8_got = torch.empty_like(q8_ref)
        moe_reduce_m4_hc_combine_rmsnorm_q8_1(
            moe_down_m4=moe_dn, topk_weights_m4=tw, d_k_active_m4=d_k_act,
            sh_down_m4=sh_dn, sh_gate_w=sh_gw, cur_bf16_m4=cur_m,
            res_hc_m4=res_got, ffn_inject_m4=inj, next_w_norm=nw,
            out_xn_m4=xn_got, out_xn_q8_m4=q8_got, eps=1e-6,
        )
        torch.cuda.synchronize(dev)
        cos_red = float(F.cosine_similarity(res_got.float().reshape(1, -1), res_ref.float().reshape(1, -1)).item())
        max_red = float((res_got.float() - res_ref.float()).abs().max().item())
        cos_xn = float(F.cosine_similarity(xn_got.float().reshape(1, -1), xn_ref.float().reshape(1, -1)).item())
        assert cos_red >= 0.999999 and max_red == 0.0 and cos_xn >= 0.999999, (
            f"Reduce M=4 mismatch: cos_res={cos_red}, max_res={max_red}, cos_xn={cos_xn}"
        )

        del w2_bufs, w2_ptrs
        torch.cuda.empty_cache()

    res = {
        "blk40_w2": conv_info,
        "split_coalesce_nat_w2": {"n_u_nat": n_un, "n_u_w2": n_uw, "passed": True},
        "coalesced_m4_w2_dp4a": {"cos": round(cos_w2, 7), "max_abs": round(max_w2, 6), "passed": True},
        "batched_m4_reduce_hc_rmsnorm": {"cos_res": round(cos_red, 7), "max_abs_res": round(max_red, 6), "cos_xn": round(cos_xn, 7), "passed": True},
    }
    print(f"[UNIT TESTS PASSED] {json.dumps(res, indent=2)}", flush=True)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Wave 24 MTP W2 Kernels: Convert blk.40 & Run Unit Tests")
    p.add_argument("--convert-only", action="store_true")
    args = p.parse_args()
    if args.convert_only:
        convert_blk40_mtp_w2(verbose=True)
    else:
        run_unit_tests()
