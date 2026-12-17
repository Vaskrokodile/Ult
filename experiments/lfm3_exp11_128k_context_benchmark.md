# Experiment 11 (`LFM3-1.7B`): Exact `128K` (`131,072`) Context Benchmark & `8.62×` GQA-4 Shared-KV Split-K FlashDecoding (`11.32 → 97.54 tok/s` in `2.60 GiB` VRAM)

**Date:** `2026-12-17`  
**Hardware:** Single **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`, 28 SMs)**  
**Model:** `LiquidAI/LFM3-1.7B` (`24` layers: `13` ShortConv `L=7` + `5` Sliding GQA `w=256` + `6` Full GQA `n_kv_heads=4, head_dim=128`, `max_position_embeddings=262,144`)  
**Engine Mode:** `PolyInferEngine(mode="alien_v8_bitplane_lop3", max_batch=1, max_seq_len=131328, use_int8_kv=True, cascaded_gate_thresh=0.15, coarse_lm_rank=128)` with `U=16` GPU-Feedback CUDAGraph (`100%` non-speculative, `0` KV eviction).

---

## 1. Architecture & Memory Math at `128K` (`131,072` Tokens)

Because only **6 of 24** layers in `LFM3-1.7B` use full attention (`13` are $O(1)$ ShortConv rings and `5` are $O(1)$ sliding-window attention capped at `256` tokens), the entire `128K` INT8 KV cache requires only:

$$6 \text{ layers} \times 131{,}072 \text{ tok} \times 4 \text{ KV heads} \times 128 \text{ dim} \times 2 \text{ (K+V)} \times 1 \text{ byte} = 768 \text{ MiB } (0.75 \text{ GiB})$$

- **Total Allocated VRAM (`weights + 128K INT8 KV + 128K FP32 RoPE`):** **`2.599 GiB`** (`4.073 GiB` peak during prefill/graph capture on RTX 3060 12 GB — leaving `~8 GiB` free).
- **Unlocked in `inference/engine.py`:** `HybridPagedCacheManager.__init__` previously capped default `num_full_blocks` at `4096` (`65,536` tokens). Updated to `min(max_batch * max_blocks_per_seq + 64, max(4096, max_blocks_per_seq + 64))` (`8,272` blocks = `132,352` token capacity for `B=1`).

---

## 2. Bottleneck Diagnosis & Zero-Loss Fix (`inference/kernels.py`)

The baseline INT8 paged GQA kernel (`fused_paged_gqa_decode_gated_int8_d128_kernel`) launched `grid = (16, 1)` (1 CTA per Q head):
1. Only **16 of 28 SMs** were active (`57%` SM utilization).
2. Each of the 4 KV heads was read **4 separate times** by 4 independent Q-head CTAs (`3.07 GiB` HBM KV reads per token instead of `768 MiB`).
3. Per-token integer division (`pos / block_size`), per-token block-table loads, and IEEE `expf()`.

### New Kernel Pair (`inference/kernels.py`):
- **`fused_paged_gqa4_splitk_int8_d128_stage1_kernel`**: `grid = (4, 28, B)` = **112 CTAs** (4 CTAs/SM across all 28 SMs). Each CTA owns **1 KV head and all 4 Q heads sharing it**, loading each INT8 K/V token **ONCE** (`4×` less HBM KV traffic) and hoisting `bt_row[lb]` outside the 16-token block loop.
- **`fused_paged_gqa4_splitk_reduce_gated_kernel`**: `grid = (16, B)`, `block = (32,)` merges all 28 partial `(m, l, o)` accumulators in FP32 and applies the exact LFM3 per-head sigmoid output gate.
- Automatically dispatched inside `fused_paged_gqa_decode_gated_int8` for full-attention tables (`sliding_window == 0 and max_blocks > 128`), leaving short-context and sliding-window paths 100% untouched.

### Standalone Numerical Equivalence Verification
```text
seq_len=   512 | cos=1.0000000 | max_abs=0.000000 | PASS=True
seq_len=  4096 | cos=1.0000000 | max_abs=0.000000 | PASS=True
seq_len=131072 | cos=1.0000000 | max_abs=0.000008 | PASS=True
```

---

## 3. Verified RTX 3060 (`sm_86`) Context Sweep (`512 → 131,072`)

Command:
```powershell
python -u inference/bench_lfm3_128k.py
```
Results saved to [`inference/lfm3_128k_results.json`](../inference/lfm3_128k_results.json) (`128` decode tokens, `5` timed runs after warmup, `U=16` CUDAGraph, non-speculative):

| Context (`seq_len`) | Baseline (`16` CTAs, `4×` KV) | **GQA-4 Split-KV (`112` CTAs, `1×` KV)** | Median (`tok/s`) | TPOT (`ms/tok`) | Speedup | VRAM Alloc / Peak |
|---:|---:|---:|---:|---:|---:|---:|
| **`512`** | `339.21 tok/s` (`2.948 ms`) | **`352.65 tok/s`** | `352.10` | `2.836 ms` | **`1.04×`** | `2.60 / 4.07 GiB` |
| **`4,096` (`4K`)** | `192.71 tok/s` (`5.189 ms`) | **`329.23 tok/s`** | `309.31` | `3.037 ms` | **`1.71×`** | `2.60 / 4.07 GiB` |
| **`32,768` (`32K`)** | `42.16 tok/s` (`23.721 ms`) | **`213.37 tok/s`** | `208.44` | `4.687 ms` | **`5.06×`** | `2.60 / 4.07 GiB` |
| **`65,536` (`64K`)** | `22.39 tok/s` (`44.665 ms`) | **`155.91 tok/s`** | `152.19` | `6.414 ms` | **`6.96×`** | `2.60 / 4.07 GiB` |
| **`131,072` (`128K`)** | `11.32 tok/s` (`88.371 ms`) | **`97.54 tok/s`** | `93.04` | `10.252 ms` | **`8.62×`** | `2.60 / 4.07 GiB` |
