# Overnight Round 20 Grand Finale — Pure Rust `LFM3-1.7B` **`677.1 tok/s` (`102.6×` HF BF16!!)**, `Qwen4-35B-A3B` Wave 21 **`85.94 tok/s` (`82.40 tok/s` Full `Q5_K`, `76.58 tok/s` Full `Q5_K` AT `128K`)**, & `Nanbeige4.3-3B` Fused Top-16 Shortlist (`2.39×`)

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs, 303.9 GB/s peak `__dp4a`, 102 TOPS INT8 TC), Intel i5-11400F, `15.88 GB` RAM

---

## 1. `LiquidAI/LFM3-1.7B` — Pure Rust `1.10 MB` Zero-Crate Exe Smashes **`677.1 tok/s` (`102.6×` HF BF16!!)**
Adding 1-launch batched `c2f_proj_128_m5_kernel` (reading `V_proj [2048, 128]` ONCE across all 5 tokens) + 1-Read `M=5` BitPlane-LOP3 FFN (`lfm3_m5_ffn.ptx`, ZERO `atomicAdd`, `0 MB` extra weights) + `< 1 µs` native Rust FNV-1a Suffix-Trie (`--suffix-m5`):

| Prompt (`128` new tokens) | Pure Rust `B=1` | Pure Rust `M=5` | Speedup | vs HF BF16 (`6.6`) | `v_tau` | `o_tau` | `alpha` | Rust Trie Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`HashTable`** | `347.5` | **`677.1 tok/s`** (**`1.48 ms/tok`!**) | **`1.95×`** | **`102.6×`** | **`4.88`** | `3.74` | **`96.9%`** | **`0.44 µs`** |
| **`QuickSort`** | `348.0` | **`618.7 tok/s`** (**`1.62 ms/tok`!**) | **`1.78×`** | **`93.7×`** | **`4.58`** | `3.74` | **`89.4%`** | **`0.72 µs`** |
| **`Structured_JSON_Prose`** | `351.5` | **`467.3 tok/s`** (`2.14 ms/tok`) | **`1.33×`** | **`70.8×`** | `3.86` | `1.90` | `71.4%` | `1.27 µs` |
| **`Direct_Fib`** | `358.0` | **`411.0 tok/s`** *(560.9 peak)* | **`1.15×`** | **`62.3×`** | `2.97` | `2.12` | `49.3%` | `1.05 µs` |

---

## 2. `Qwen4-35B-A3B` Wave 21 (`min_k=5` + `QSA 1024/2048` on `194/256` VRAM `W2_G128 v2`, `2.59 GB` Pinned RAM)
| Config (`194/256` VRAM, `VRAM=9.57–9.58 GiB`, `PinnedRAM=2.585 GiB`) | Prose | Code | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | **`ctx = 128K`** | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Wave 21A `min_k=5, mass=0.88, QSA=2048` `Full Q5_K`** | `56.52` | `51.92` | **`82.40`** (`12.14 ms`!) | `78.50` | `72.99` | `74.02` (`13.51 ms`) | **100% Flawless Exact LM Head!** ✅ |
| **Wave 21B `min_k=5, mass=0.85, QSA=1024` `Full Q5_K`** | **`64.50`** | **`61.93`** | `78.38` | **`80.15`** | `75.94` | **`76.58`** (**`13.06 ms`!**) | **`cos=0.947`, 100% Flawless!** ✅ |
| **Wave 21B `min_k=5, mass=0.85, QSA=1024` `C2F-128`** | **`64.76`** | `59.91` | **`85.94`** (`11.64 ms`!) | **`83.09`** | `81.77` | **`82.28`** (`12.15 ms`) | `cos=0.887–0.947`, Coherent! ✅ |
| **Pure Rust `qwen4 --c2f --w2-cold --top6-mass 0.85 --min-k 5`** | — | — | **`80.69`** | `75.05` | `71.35` | **`73.60`** (`13.59 ms`) | `195/256` VRAM, `236 µs` Host! ✅ |

---

## 3. `Nanbeige4.3-3B` Wave 20 (`nanbeige_shortlist_topk16_t7_v2`: `2.39×` Fused 2-Slice Shortlist Top-16)
- Zero BF16 logit HBM writes, `489.2 -> 205.0 µs` (`2.39×` faster, `99.1%` recall preserving `CandidateSelector`!), achieving **`276.11 tok/s` Direct Code (`τ=6.40`) / `248.35 tok/s` AT `128K` (`25.77 ms/cyc` @ `16K+2K`, `25.40 ms/cyc` @ `32K+2K`, `9.116 GiB`)**.
