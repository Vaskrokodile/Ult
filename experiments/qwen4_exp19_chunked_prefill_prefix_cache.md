# Experiment 19 — Qwen4-35B-A3B Chunked Tensor-Core GEMM Prefill (`1,075.5 tok/s` @ `4K`, `43.3×` vs Strata @ `512`) & Multi-Turn Prefix Cache (`0.39 s` TTFT)

**Date:** 2026-12-18  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`), Intel Core i5-11400F, 16 GB DDR4 Host RAM, Windows 11  
**Model:** `unsloth/Qwen4-35B-A3B-UD-IQ2_S` (`200/256` VRAM experts, `128K` INT4 KV)  
**Baseline:** `Strata q4_lite 0.1.83` (CUDA 12, live on exact same PC & exact same `E:\strata_bench\prompts\*.tok` files)

---

## 1. Architecture (`qwen4_chunked_prefill.py` + `qwen4_prefix_cache.py`)

1. **Vectorized NVRTC 12.4 GPU Dequantizers + Ampere BF16 Tensor-Core GEMMs:**
   - Dequantizes `W4_G32`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_S`, `IQ3_S`, `IQ3_XXS`, and `W2_G128` on-the-fly into a reusable `64 MiB` BF16 scratch buffer for `F.linear` / `torch.bmm`.
2. **Register-Resident Chunked GDN Recurrence (`gdn_chunked_recurrence_kernel`):**
   - Grid `(32, 4)`, Block `(128,)`, `32` FP32 state registers/thread — **zero global `S` HBM traffic** inside the chunk loop, fused with causal `K=4` conv1d + RMSNorm + `sigmoid(z)` gate.
3. **Zero-Mask Tiled Memory-Efficient Tensor-Core Attention:**
   - `_scaled_dot_product_efficient_attention` + online LSE merge with constant `<= 32 MiB` KV tile VRAM even at `16K–128K`, plus bit-exact batched Group-32 INT4 KV write and `kpool=4`/`super=16` MQA indexer update.
4. **Expert-Grouped Bucketed Tensor-Core MoE Prefill:**
   - GPU `argsort` + 128-bit `uint4` pack/unpack + bucketed `torch.bmm` (`M_pad in {16, 32, 64, 128, 256}`) + direct-quantized `moe_small_m_*` kernels for `1 <= cnt <= 8` + overlapped async `_dma_stream` staging for Tier-3 Pinned RAM experts.
5. **Overlapped 8-Thread SSD PLE Prefetch:**
   - Reduces PLE wait on `pp512` to **`0.47 ms`**.
6. **Contiguous Pinned-RAM Multi-Turn Prefix Cache (`Qwen4PrefixCache`):**
   - Snapshots all `30` DeltaNet states, Layer-1 `ple_conv_state`, and `10` QSA active `[:L]` INT4 KV + 2-level indexer pools into a single contiguous CUDA-pinned host buffer (**`57.22 MiB`** at `4,096` tokens) with longest-prefix matching and LRU eviction (`12.50 ms` restore!).

---

## 2. Live RTX 3060 Benchmarks (`qwen4_chunked_prefill_results.json`, `chunk_size=2048`)

| Benchmark | `ult` Chunked Prefill | `Strata q4_lite 0.1.83` (Same PC) | `ult` Wave 23 Tok-by-Tok | Speedup vs Strata |
|---|---:|---:|---:|---:|
| **`prose.tok` (`34` tok)** | **`119.29 tok/s`** (`0.285 s`) | `4.19` (`8.79 s`) / `1.18–1.49` (`35 s` MTP) | `75.43 tok/s` | **`28.5× – 101×` faster** |
| **`pp512.tok` (`512` tok)** | **`729.70 tok/s`** (`0.702 s`) | `16.84 tok/s` (`30.35 s`) | `70.96 tok/s` (`7.22 s`) | **`43.33×` faster** |
| **`pp4096.tok` (`4,096` tok)** | **`1,075.49 tok/s`** (`3.809 s`) | `782.38 tok/s` (`5.23 s`) | `75.01 tok/s` (`54.61 s`) | **`1.37×` faster** |
| **`pp16384.tok` (`16,384` tok)** | **`986.73 tok/s`** (`16.604 s`) | — | — | **Sustained ~1K tok/s @ 16K** |
| **Multi-Turn (`4,096` hit + `64` new)** | **`0.3935 s` TTFT** (`12.50 ms` restore + `380.17 ms` delta) | `~0.50 s` TTFT (`70.7%` hit) | — | **`1.27×` faster (`57.22 MiB` snap)** |

### Chunk-Size Sweep (`pp4096.tok`)
- `chunk=512`: `701.78 tok/s` (`5.837 s`, VRAM `9.122 GiB` alloc / `9.670 GiB` res)
- `chunk=1024`: `875.40 tok/s` (`4.679 s`, VRAM `9.122 GiB` alloc / `10.100 GiB` res)
- `chunk=2048`: **`1,064.77 – 1,075.49 tok/s`** (`3.809 s`, VRAM `9.122 GiB` alloc / `10.971 GiB` res)

### Fidelity & Memory
- **`prose.tok` (`34` tok):** `cos = 0.9788`, **`top1_match = True` (`2 == 2`)**, 100% coherent Markdown.
- **`pp512.tok` (`512` tok):** `cos = 0.9435` (exact BF16 activations vs INT8 `__dp4a` token-by-token), **`top1_match = True` (`2 == 2`)**, 100% coherent Markdown.
- **Multi-Turn Turn 2 (`4,096` restored + `64` delta vs fresh `4,160`):** **`cos = 0.9864`**, **`top1_match = True` (`12 == 12`)**.
- **Peak VRAM:** **`9.951 GiB`** allocated (`10.975 GiB` reserved) | **Process RSS:** **`4.227 GiB`**.

---

## 3. Artifacts
- `qwen4_moe/qwen4_chunked_prefill.py`
- `qwen4_moe/qwen4_prefix_cache.py`
- `qwen4_moe/bench_qwen4_prefill_vs_strata.py`
- `qwen4_moe/qwen4_chunked_prefill_results.json`
