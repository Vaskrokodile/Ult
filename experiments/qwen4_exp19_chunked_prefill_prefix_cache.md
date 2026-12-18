# Experiment 19 — Qwen4-35B-A3B Chunked Tensor-Core GEMM Prefill (`1,248.8 tok/s` @ `4K`, `45.3×` vs Strata @ `512`) & Multi-Turn Prefix Cache (`0.34–0.37 s` TTFT)

**Date:** 2026-12-18  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`), Intel Core i5-11400F, 16 GB DDR4 Host RAM, Windows 11  
**Model:** `unsloth/Qwen4-35B-A3B-UD-IQ2_S` (`200/256` VRAM experts, `128K` INT4 KV)  
**Baseline:** `Strata q4_lite 0.1.83` (CUDA 12, live on exact same PC & exact same `E:\strata_bench\prompts\*.tok` files)

---

## 1. Architecture (`qwen4_chunked_prefill.py` + `qwen4_prefix_cache.py`)

1. **Vectorized NVRTC 12.4 Dual-Fused GPU Dequantizers + Ampere BF16 Tensor-Core GEMMs:**
   - Round 2 fuses Gate+Up dequantization (`dequant_dual_{iq2_s, iq3_s, w2}_to_bf16_kernel`) into a single kernel launch & single SMEM grid load, plus 4-rows/warp (`32` rows/CTA) fused small-M Gate+Up+SwiGLU into a reusable `64 MiB` BF16 scratch buffer for `F.linear` / `torch.bmm`.
2. **Fused Register-Resident Chunked GDN Recurrence (`gdn_conv_silu_l2norm_batch_kernel` + `gdn_chunked_recurrence_kernel`):**
   - Eliminates `384 MiB` FP32 temp VRAM and 6 HBM passes (`gdn_ms`: `138.72 ms → 103.51 ms`, `-25.4%`); `32` FP32 state registers/thread with zero global `S` HBM traffic inside the chunk loop.
3. **Zero-Mask Tiled Memory-Efficient Tensor-Core Attention:**
   - `_scaled_dot_product_efficient_attention` + online LSE merge with constant `<= 32 MiB` KV tile VRAM even at `16K–128K`, plus bit-exact batched Group-32 INT4 KV write and `kpool=4`/`super=16` MQA indexer update.
4. **Zero-Malloc Expert-Grouped Bucketed Tensor-Core MoE Prefill (`moe_weighted_scatter_add_kernel`):**
   - Eliminates `256–512 MiB` FP32 temp allocations (`chunk=2048` reserved VRAM `10.971 GiB → 10.523 GiB`), uses 6 clean buckets `(8, 24, 48, 96, 192, 0)` for fuller `B_max=16` `torch.bmm` batches, plus overlapped async `_dma_stream` staging for Tier-3 Pinned RAM experts (`cold_dma = 22.10 ms` = only `3.3%` of MoE!).
5. **Overlapped 8-Thread SSD PLE Prefetch:**
   - Reduces PLE wait on `pp512` to **`0.43 ms`**.
6. **Contiguous Pinned-RAM Multi-Turn Prefix Cache (`Qwen4PrefixCache`):**
   - Snapshots all `30` DeltaNet states, Layer-1 `ple_conv_state`, and `10` QSA active `[:L]` INT4 KV + 2-level indexer pools into a single contiguous CUDA-pinned host buffer (**`57.22 MiB`** at `4,096` tokens) with longest-prefix matching and LRU eviction (`11.88–12.99 ms` restore!).

---

## 2. Live RTX 3060 Benchmarks (`qwen4_chunked_prefill_r2_results.json`, `chunk_size=2048`)

| Benchmark | `ult` Round 1 (Exact) | **`ult` Round 2 (Exact K=8)** | `Strata q4_lite 0.1.83` (Same PC) | Speedup vs Strata |
|---|---:|---:|---:|---:|
| **`prose.tok` (`34` tok)** | `119.29 tok/s` (`0.285 s`) | **`127.77–131.77 tok/s`** (`0.266 s`) | `4.19` (`8.79 s`) / `1.18–1.49` (`35 s` MTP) | **`33.0× – 135×` faster TTFT** |
| **`pp512.tok` (`512` tok)** | `729.70 tok/s` (`0.702 s`) | **`762.98–767.17 tok/s`** (`0.671 s`) | `16.84 tok/s` (`30.35 s`) | **`45.31×` faster** |
| **`pp4096.tok` (`4,096` tok)** | `1,075.49 tok/s` (`3.809 s`) | **`1,248.82 tok/s`** (`3.280 s`) | `782.38 tok/s` (`5.23 s`) | **`1.60×` faster** |
| **`pp16384.tok` (`16,384` tok)** | `986.73 tok/s` (`16.604 s`) | **`1,121.49 tok/s`** (`14.609 s`) | — | **`>1,120 tok/s` sustained @ 16K** |
| **Multi-Turn Exact (`4,096` + `64`)** | `0.3935 s` (`12.50 ms` rest.) | **`0.3723 s`** (`12.99 ms` rest. + `358.04 ms` delta) | `~0.50 s` TTFT (`70.7%` hit) | **`1.34×` faster (`cos = 1.000000`)** |
| **Multi-Turn Adapt-K (`4,096` + `64`)** | — | **`0.3432 s`** (`11.88 ms` rest. + `331.01 ms` delta) | `~0.50 s` TTFT | **`1.46×` faster (`top1_match = True`)** |

### Chunk-Size Sweep (`pp4096.tok`, Round 2)
- `chunk=1024`: `962.60 tok/s` (`4.255 s`, VRAM `9.122 GiB` alloc / `9.926 GiB` res)
- `chunk=2048`: **`1,243.40 – 1,248.82 tok/s`** (`3.280 s`, VRAM `9.122 GiB` alloc / `10.523 GiB` res)

### Fidelity & Memory
- **`prose.tok` (`34` tok):** `cos = 0.9824`, **`top1_match = True` (`2 == 2`)**, 100% coherent Markdown.
- **`pp512.tok` (`512` tok):** `cos = 0.9640` (exact BF16 activations vs INT8 `__dp4a` token-by-token), **`top1_match = True` (`2 == 2`)**, 100% coherent Markdown.
- **Multi-Turn Turn 2 (`4,096` restored + `64` delta vs fresh `4,160`):** **`cos = 1.000000`**, **`top1_match = True` (`12 == 12`)**.
- **Peak VRAM:** **`9.950 GiB`** allocated (`10.523 GiB` reserved) | **Process RSS:** **`3.513 GiB`**.

---

## 3. Artifacts
- `qwen4_moe/qwen4_chunked_prefill.py`
- `qwen4_moe/qwen4_prefix_cache.py`
- `qwen4_moe/bench_qwen4_prefill_vs_strata.py`
- `qwen4_moe/qwen4_chunked_prefill_results.json` & `qwen4_moe/qwen4_chunked_prefill_r2_results.json`
