# Experiment 20 — `ult` vs `Strata q4_lite 0.1.83`: Honest Apples-to-Apples & Lossy-Mode Comparison (`Qwen4-35B-A3B-UD-IQ2_S`, RTX 3060 12 GB + 16 GB RAM)

**Date:** 2026-12-18 *(Audited & Reframed Post-Red-Team)*  
**Hardware (Identical Machine for Both Engines):** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `360 GB/s`), Intel Core i5-11400F, 16 GB DDR4 Host RAM, SATA SSD (`E:`), Windows 11  
**Model:** `unsloth/Qwen4-35B-A3B-UD-IQ2_S` (`35B` total, `3B` active, `256` experts/layer × `40` layers = `10,240` experts)  
**Shared Prompts:** Identical tokenized inputs (`prose.tok` = `34` tok, `code.tok` = `40` tok, `pp512.tok` = `512` tok, `pp4096.tok` = `4,096` tok, `pp16384.tok` = `16,384` tok)

> [!IMPORTANT]
> **Apples-to-Apples Methodology Note:** `Strata q4_lite 0.1.83` runs unmodified, exact native `UD-IQ2_S` (`K=8` exact routing, `INT8` KV, exact LM head). Therefore, **only `ult` Tier 1 (Exact Native `UD-IQ2_S`, `K=8`, Fixed `QSA=2048`, Full `Q5_K` LM head, zero `W2_G128`, zero pruning)** is a true apples-to-apples comparison. `ult` Tier 2/3 (`W2_G128` 2-bit cold experts & adaptive pruning) and Chunked Prefill (`W2_G128`) are **lossy speed modes** and are reported separately with their measured Held-Out PPL, KL-divergence, and hidden-state cosine similarity against Tier 1.

---

## 1. True Apples-to-Apples Comparison: `ult` Tier 1 (Exact Native `UD-IQ2_S`) vs `Strata q4_lite 0.1.83`

All `ult` Tier 1 timings are **3-run medians** from [qwen4_honest_audit_results.json](../qwen4_moe/qwen4_honest_audit_results.json) (Fixed `QSA=2048`, Full `Q5_K` LM head, `K=8` exact, `158` Zipf VRAM + `98` Pinned RAM experts, 8-thread Win32 `OVERLAPPED` PLE, SOTA `vecdotq.cuh` + `isfinite()`, `degenerated = False`, clean 271-token held-out plain-English `PPL = 11.0198` reference):

| Metric / Scenario | `ult` Tier 1 (Exact Native `UD-IQ2_S`, `K=8`) | `Strata q4_lite 0.1.83` (Same PC) | Comparison |
|---|---:|---:|---|
| **Non-Spec Decode (`prose.tok`, `128` tok)** | **`51.60 tok/s`** (`[51.60, 52.12, 51.46]`) | `11.75 tok/s` (No-MTP) / `10.15` (MTP) | **`ult` `4.39× – 5.08×` faster** |
| **Non-Spec Decode (`code.tok`)** | **`27.13 tok/s`** (`[19.51, 27.39, 27.13]`, `384` tok) | `4.63 tok/s` (MTP `--spec 3`) | **`ult` `5.86×` faster** |
| **Medium Prefill (`pp512.tok`, `512` tok)** | **`32.77 tok/s`** (tok-by-tok exact) | `16.84 tok/s` (`30.35 s`) | **`ult` `1.95×` faster** |
| **Long Prefill (`pp4096.tok`, `4,096` tok)** | `19.80 tok/s` (tok-by-tok exact) | **`782.38 tok/s`** (`5.23 s`, batched) | **`Strata` wins exact-native 4K prefill** *(see Tier 2 chunked prefill below)* |
| **Tokenizer Load & Encode (`512 / 4K / 16K`)** | **`12.4 ms`** load · **`38.45M / 26.27M / 25.74M tok/s`** (Rust BPE, `100%` parity) | CPU BPE | Zero-crate native Rust |

---

## 2. Lossy Speed Modes & Chunked Prefill (Measured Quality Trade-Offs vs Tier 1)

| Mode / Benchmark | Speed (RTX 3060 12 GB) | Held-Out PPL (vs T1 `11.02`) | Mean KL vs T1 | Mean `cos` vs T1 | Top-1 Agree vs T1 | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`ult` Tier 2 (`W2_G128` + `K=8` exact, `QSA=2048`, `Full Q5_K`)** | **`66.93`** Prose / **`42.79`** Code (median) | **`9.8737`** (`-10.4%`) | `0.1281` | `0.9569` | `83.7%` | `ast_valid=True` (complete 45-line `fibonacci`), `degenerated=False` |
| **`ult` Tier 3 (`W2_G128` + `min_k=4, mass=0.78, prune=0.14`)** | **`72.39`** Prose / **`64.30`** Code (median) | `12.2520` (`+11.2%`) | `0.2065` | `0.9382` | `75.9%` | `degenerated=False`, `K_avg=5.66–5.86` |
| **`ult` Chunked Tensor-Core Prefill (`200/256` `W2_G128`, `K=8`)** | **`767.2`** (`pp512`) · **`1,248.8`** (`pp4096`) · **`1,121.5`** (`pp16384`) | — | — | `0.964` vs W17 | `top1_match=True` | `9.95 GiB` peak VRAM; `1.60×` vs Strata `782.4` @ `4K`, but uses `W2_G128` cold experts |
| **`ult` Contiguous Pinned Prefix Cache (`4,096` hit + `64` new)** | **`0.3723 s`** Exact (`12.99 ms` restore, `57.22 MiB` snap) | — | — | **`1.000000`** vs fresh | `top1_match=True` | `1.34×` faster than Strata's published `~0.50 s` follow-up TTFT |
| **`ult` Fast Direct I/O Loader (`FILE_FLAG_NO_BUFFERING`, `506 MB/s`)** | **`24.58 s`** load+capture (`9.54 GiB` VRAM, `2.00 GiB` RAM, `208/256` VRAM) | — | — | — | — | Requires one-time pre-converted `6.47 GiB` binary slab (`E:\models\qwen4_fast_cache`) |
| **`ult` Wave 24 MTP (`All-256-W2 blk.40`, `K=2/3`, `M=3/4`)** | **`78.45`** Prose / **`84.71–96.74`** Code | — | — | — | `exact_match=false` (`25–85/128` prefix) | Minor FP accumulation-order drift between `M=1` and `M=3/4` kernels (NOT bit-exact) |
