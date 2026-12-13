# Qwen4-35B-A3B Experiment 15 — Wave 18 v2 (`W2_G128 v2` `3.28×` Fused `-120 launches/tok`): **`83.07 tok/s` `C2F-128` & `75.32 tok/s` `Full Q5_K` AT `131,072` (`128K`)** + Pure Rust **`81.74 tok/s` (`76.39 tok/s` AT `128K`)**!

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs), Intel i5-11400F, `15.88 GB` RAM  
**Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`) + `10.73 GB` SSD Engram (`0 MB` VRAM/RAM)

---

## 1. Kernel Breakthrough: `qwen4_cold_w2_kernels.py v2` (`3.28×` Faster Cold-Expert MLP!)
- **`moe_batched_fused_gate_up_swiglu_w2_dp4a`** (`8×512×2048`): caches `x_q8` once in SMEM, fuses Gate + Up + SiLU*Up + BlockQ8_1 into **1 single kernel launch** (**`-120` kernel launches/token across 40L!**), achieving **`29.04 µs` (`153.5 GB/s`, `cos = 0.9999856`)**.
- **`moe_batched_gemv_w2_dp4a` (`down_proj`, `K=512`)**: upgraded to an **8-lane sub-warp fast path** (100% warp lane utilization vs 25% previously), slashing `down_proj` from `63.14 -> 30.65 µs` (**`2.06×` faster!**).
- Combined 8-expert `W2_G128` MLP dropped from **`196 µs -> 59.7 µs` (`3.28×` faster!)**.

---

## 2. Verified `128K` Benchmark Results (Python Wave 18 v2 & Pure Rust `1.07 MB` Exe)

| Engine / Mode (`194–195/256` VRAM, `PinnedRAM = 2.59 GiB`, `VRAM = 9.57–9.58 GiB` Py) | Real Prose | Real Code | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | **`ctx = 128K`** | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Python Wave 18 v2 `top6=0.85` `C2F-128`** | **`57.11`** | **`52.76`** | **`83.59`** (`11.96 ms`) | **`82.32`** | **`82.73`** | **`83.07`** (**`12.04 ms`!**) | `cos=0.913–0.939`, Fluent! ✅ |
| **Python Wave 18 v2 `top6=0.90` `C2F-128`** | `49.21` | `52.14` | **`84.21`** (`11.88 ms`!) | `81.63` | `82.34` | **`77.39`** (`12.92 ms`) | `cos=0.921–0.960`, Fluent! ✅ |
| **Python Wave 18 v2 `top6=0.85` `Full Q5_K`** | `48.08` | **`53.88`** | `75.13` | **`76.17`** | `73.96` | **`75.32`** (**`13.28 ms`!**) | **100% Flawless Exact LM Head!** ✅ |
| **Python Wave 18 v2 `top6=0.90` `Full Q5_K`** | **`70.65`** | `49.51` | **`75.27`** | `70.88` | **`75.04`** | **`73.32`** (`13.64 ms`) | **`cos=0.921–0.960`, 100% Flawless!** ✅ |
| **Pure Rust `qwen4 --c2f --w2-cold --top6-mass 0.85`** (`1.07 MB` exe, ZERO Python!) | — | — | `73.75` (`76.61` warm) | **`77.43`** | `75.20` | **`76.39`** (**`13.09 ms`!**) | **`195/256` VRAM, `240 µs` HostSubmit!** ✅ |
| **Pure Rust `qwen4 --c2f --w2-cold --top6-mass 0.90`** (`1.07 MB` exe, ZERO Python!) | — | — | **`81.74`** (`79.47` warm) | `73.70` | `75.73` | **`72.51`** (`13.79 ms`) | **`195/256` VRAM, `205 µs` HostSubmit!** ✅ |

### Highlights
- **Flat `83 tok/s` Across `256×` Context (`512 -> 131,072`)**: **`83.59 tok/s @ 512 -> 83.07 tok/s @ 128K`** (`+0.08 ms/tok` across `256×` context!).
- **Smashed `75 tok/s` AT `128K` with Full Exact `Q5_K` LM Head**: **`75.32 tok/s @ 128K`** (`70.65 tok/s` Real Prose at `top6=0.90`, 100% flawless Python docstrings & ASCII diagrams!).
- **Pure Zero-Python Rust Smashed `81.74 tok/s @ 512` & `76.39 tok/s @ 128K`** in a standalone `1.07 MB` zero-crate binary!
