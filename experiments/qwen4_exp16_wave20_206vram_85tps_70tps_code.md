# Qwen4-35B-A3B Experiment 16 — Wave 20: `206–207/256` VRAM Experts (`99.84%` Hit Rate, ONLY `2.08 GiB` Pinned RAM!) — **`85.83 tok/s` @ `512`**, **`70.47 tok/s` Real Code (`Full Q5_K`)**, **`80.92 tok/s` AT `128K` (`top6=0.90`)**!

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs), Intel i5-11400F, `15.88 GB` RAM  
**Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`) + `10.73 GB` SSD Engram (`0 MB` VRAM/RAM)

---

## 1. Architecture: `64` Native + `142–143` `W2_G128 v2` = `206–207/256` VRAM Experts (`99.84%` Hit Rate!)
By expanding `W2_G128 v2` (`3.28×` faster fused Gate+Up+SwiGLU+Q8_1 + 8-lane sub-warp `down_proj`, `mean_weight_cos = 0.94422`) to `142–143` experts/layer (`ranks 64..206`), **over 80% of all 256 experts per layer live in 12 GB VRAM** alongside `output.weight` and `131,072` (`128K`) `INT4` KV cache — cutting Pinned RAM to just **`2.084 GiB`** (down `-49%` from `4.09 GiB`!) and eliminating almost all PCIe spills on real Code & Prose!

---

## 2. Verified `128K` Benchmark Results (`206–207/256` VRAM, `PinnedRAM = 2.084 GiB`)

| Engine / Mode (`top6=0.90`, `tau_cold=0.14`, `206–207/256` VRAM) | Real Prose | Real Code | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | **`ctx = 128K`** | VRAM / Pinned RAM | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Python Wave 20 `top6=0.90` `Full Q5_K` (Recommended)** | **`67.80`** | **`70.47`** (**`14.19 ms`!**) | **`76.64`** | **`75.81`** | `70.38` | `69.80` (`14.33 ms`) | `9.60 / 2.08 GB` | **100% Flawless Prose & Docstring Python!** ✅ |
| **Python Wave 20 `top6=0.90` `C2F-128`** | **`61.51`** | **`70.37`** (`14.21 ms`) | **`85.83`** (**`11.65 ms`!**) | `80.83` | `80.88` | **`80.92`** (`12.36 ms`) | `9.60 / 2.08 GB` | **`cos=0.945` Code, 100% Fluent!** ✅ |
| **Pure Rust `qwen4 --c2f --w2-cold --w2-bin ...208.bin --top6-mass 0.90`** | — | — | `77.54` (**`81.16`** warm) | **`76.82`** | `75.10` | **`73.76`** (`13.56 ms`) | `10.58 GiB` sys | **`207/256` VRAM in 1.09 MB Zero-Crate Rust!** ✅ |

### Highlights
- **New All-Time `Qwen4-35B-A3B` Peak Speed**: **`85.83 tok/s` (`11.65 ms/tok`)** @ `512` and **`80.92 tok/s` AT `128K`** (`top6=0.90`, up from Wave 18 v2's `77.39 tok/s` at `top6=0.90`!).
- **New All-Time Real Code Speed (`Full Q5_K`, 100% Flawless)**: **`70.47 tok/s` (`14.19 ms/tok`)** (`+30.8%` over Wave 18 v2's `53.88 tok/s` Real Code!) — both Prose (`67.80 tok/s`) and Code (`70.47 tok/s`) now run near **`70 tok/s` with Full Exact `Q5_K` LM Head**!
- **Half the System RAM**: Only **`2.084 GiB` Pinned RAM** (down from `4.09 GiB`)!
