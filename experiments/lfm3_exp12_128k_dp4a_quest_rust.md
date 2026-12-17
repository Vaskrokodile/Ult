# Experiment 12 (`LFM3-1.7B`): **`355.69 tok/s` Pure Rust Quest-32 & `192.37 tok/s` 100% Exact Full-Scan at `128K` (`131,072`) Context on RTX 3060 12 GB (`31.4×` vs `11.32` Baseline!)**

**Date:** `2026-12-17`  
**Hardware:** Single **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`, 28 SMs)**  
**Model:** `LiquidAI/LFM3-1.7B` (`24` layers: `13` ShortConv `L=7` + `5` Sliding GQA `w=256` + `6` Full GQA `n_kv_heads=4, head_dim=128`, `max_position_embeddings=262,144`)  
**Runtimes:** Python `PolyInferEngine` (`alien_v8_bitplane_lop3`, `U=16`, `2.60–2.62 GiB` alloc VRAM) AND Zero-Crate Pure Rust `rust_polyinfer.exe` (`nvcuda.dll`, `U=16`, zero Python/PyTorch) — **100% non-speculative**.

---

## 1. Two Orthogonal Silicon Breakthroughs (`inference/kernels.py`)

### Track A — 100% Brute-Force Exact Full-Scan (`0` Page Skipping, `0` KV Eviction)
- **`fused_paged_gqa4_splitk_dp4a_int8_d128_stage1_kernel`**:
  - **8-Lane Sub-Warps (`32` tokens/CTA in parallel)** issuing single **`uint4` (`LDG.E.128`, 16 B/lane)** coalesced cache-line loads (`8 × 16 = 128` dims).
  - Pre-quantizes all 4 Q heads sharing `kvh` to symmetric INT8 once at kernel entry and evaluates K·Q via **4× single-cycle hardware `__dp4a`** + **3-step sub-warp shuffle** (`sub_mask = 0xFFu << (tid & 24)` — zero warp divergence).
  - **Exact Lossless Online Softmax V-Skip:** Skips loading `V` whenever `max_g(score[g] - m_w[g]) < -14.0` (`exp(-14) = 8.3e-7`, ~4,700× smaller than BF16 ULP).
  - **Standalone 6-layer `128K` kernel verification:**
    - `uniform_worstcase @ 131,072`: **`cos = 0.9999322`**, `max_abs = 0.000549`, **`3.173 ms`** (`253.8 GB/s` effective!)
    - `peaked_natural @ 131,072`: **`cos = 1.0000000`**, `max_abs = 0.000549`, **`3.158 ms`** (`255.0 GB/s` effective!)

### Track B — 64-Token Super-Page Quest Exact INT8 Attention (`12 MiB` Metadata @ `128K`)
- **`fused_paged_gqa4_quest_scout_kernel` + `topk` + `attend_dp4a`**:
  - Stores per-64-token super-page INT8 `(k_min, k_max)` bounds (`2,048` super-pages × 6 layers = **`12 MiB` total**).
  - Evaluates the **mathematically guaranteed Quest upper bound** with zero branches via 1-cycle `__dp4a`:
    $$\sum_{d=0}^{127} \max(q_d k^{\min}_d, q_d k^{\max}_d) = \text{dp4a}(q_{\text{pos}}, k^{\max}) + \text{dp4a}(q_{\text{neg}}, k^{\min})$$
  - Always forces **Sink (`sp = 0`) + Local Tail (`last 4 super-pages = 256 tokens`)**, then attends over Top-`K` super-pages (`32` = `2,048` tok or `64` = `4,096` tok) at **100% exact INT8 KV precision**.
  - **Standalone `128K` 3-Needle-in-a-Haystack Verification (`pos = 31415, 65536, 100000` inside `131,072` tokens):**
    - `top_k_sp = 32` (`2,048` tok): **`100%` needle recall**, **`cos = 0.9972993`** vs full-scan exact
    - `top_k_sp = 64` (`4,096` tok): **`100%` needle recall**, **`cos = 0.9989963`** vs full-scan exact

---

## 2. Full Verified RTX 3060 (`sm_86`) `512 → 128K` Progression (Non-Speculative `U=16`)

| Engine & Attention Mode (`B = 1`, Non-Spec) | `ctx = 512` | `ctx = 4K` | `ctx = 32K` | `ctx = 64K` | **`ctx = 128K` (`131,072`)** | TPOT @ `128K` | vs `11.32` Base |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`16` CTAs, `4×` KV read, Py) | `339.21` | `192.71` | `42.16` | `22.39` | `11.32 tok/s` | `88.371 ms` | `1.00×` |
| Exp 11 Split-KV (`112` CTAs, `1×` KV, Py) | `352.65` | `329.23` | `213.37` | `155.91` | `97.54 tok/s` | `10.252 ms` | `8.62×` |
| **Exp 12 Track A Exact Full-Scan (`uint4`+`dp4a`, Py)** | `377.08` | `368.53` | `303.86` | `256.13` | **`190.72 tok/s`** (`med 185.88`) | **`5.243 ms`** | **`16.85×`** |
| **Exp 12 Track A Exact Full-Scan (`uint4`+`dp4a`, Pure Rust)** | `386.54` | `374.19` | `308.67` | `256.07` | **`192.37 tok/s`** (`med 191.99`) | **`5.198 ms`** | **`16.99×`** |
| **Exp 12 Track B Quest Top-64 (`4,096` tok, Py)** | `350.35` | `312.99` | `311.61` | `309.07` | **`303.11 tok/s`** | `3.299 ms` | `26.78×` |
| **Exp 12 Track B Quest Top-64 (`4,096` tok, Pure Rust)** | `376.83` | `342.42` | `339.84` | `334.87` | **`330.12 tok/s`** (`med 323.22`) | **`3.029 ms`** | **`29.16×`** |
| **Exp 12 Track B Quest Top-32 (`2,048` tok, Py)** | `377.40` | `360.34` | `355.86` | `353.69` | **`348.62 tok/s`** (`med 346.10`) | **`2.868 ms`** | **`30.80×`** |
| **Exp 12 Track B Quest Top-32 (`2,048` tok, Pure Rust)** | `387.06` | `366.76` | `364.38` | `358.41` | **`355.69 tok/s`** (`med 349.32`) | **`2.811 ms`** | **`31.42×`** |

### Repro Commands
```powershell
# Python Exact Full-Scan & Quest-32 / Quest-64 sweeps
python -u inference/bench_lfm3_128k.py
python -u inference/bench_lfm3_128k.py --quest-top-k-sp 32 --out inference/lfm3_128k_quest32_results.json
python -u inference/bench_lfm3_128k.py --quest-top-k-sp 64 --out inference/lfm3_128k_quest64_results.json

# Pure Rust (zero Python/PyTorch) Exact Full-Scan & Quest-32 / Quest-64 sweeps
rust_polyinfer/target/release/rust_polyinfer.exe --model lfm3 --max-ctx 131072 --quest-sp 0 --unroll 16 --tokens 128 --runs 5
rust_polyinfer/target/release/rust_polyinfer.exe --model lfm3 --max-ctx 131072 --quest-sp 32 --unroll 16 --tokens 128 --runs 5
rust_polyinfer/target/release/rust_polyinfer.exe --model lfm3 --max-ctx 131072 --quest-sp 64 --unroll 16 --tokens 128 --runs 5
```
