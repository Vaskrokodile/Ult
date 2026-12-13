# Qwen4-35B-A3B Experiment 14 — Wave 18: Confidence-Gated `K_active = 8 → 6` on Wave 17 `194/256` VRAM Experts (**`75.08 tok/s` `C2F-128` & `68.94 tok/s` `Full Q5_K` AT `131,072` (`128K`)**, `79.62 tok/s` @ `512`!)

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs), Intel i5-11400F, `15.88 GB` RAM  
**Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`) + `10.73 GB` SSD Engram (`0 MB` VRAM/RAM)

---

## 1. Key Innovation: Zero-Overhead Confidence-Gated `K_active = 8 → 6` on `194/256` VRAM Experts
Building on Wave 17's 3-tier `194/256` VRAM layout (`100` native `UD-IQ2_S` + `94` `W2_G128` in VRAM, only `2.585 GiB` Pinned RAM for the `62` Tier-3 coldest experts), Wave 18 activates `moe_router_topk_vram_aware`'s fused `min_k=6, tau_cum=top6_mass` confidence gate inside the **exact same 1-launch router kernel** (zero extra launches, zero extra graphs):
- When the cumulative normalized routing mass of the top-6 experts reaches `top6_mass` (`0.85` or `0.90`), experts #7 and #8 are dropped and the top-6 weights are renormalized to `1.0`.
- Combined with `cold_prune_tau = 0.14` on the rare `<0.5%` Tier-3 misses, `K_avg` drops cleanly from `7.80 → 6.76–7.08` while preserving fluent English and Python!

---

## 2. Verified `128K` Benchmark Results (`bench_qwen4_wave18_128k.py`)

| Config (`194/256` VRAM, `PinnedRAM=2.585 GiB`, `VRAM=9.57–9.59 GiB`) | Prose (`128 tok`) | Code (`128 tok`) | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | **`ctx = 128K`** | `K_avg` | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Wave 18 `top6=0.90` `Full Q5_K` (Recommended Exact Head)** | **`51.83`** | **`52.75`** | `63.88` | `69.66` | **`71.33`** | **`68.94`** (`14.51 ms`) | `7.08` | **100% Flawless Prose + Docstring Python!** ✅ |
| **Wave 18 `top6=0.90` `C2F-128`** | **`54.38`** | **`62.35`** | `75.67` | **`76.57`** | `74.62` | **`73.23`** (`13.66 ms`) | `7.08` | **Fluent English & Python (`cos=0.935`)** ✅ |
| **Wave 18 `top6=0.85` `C2F-128` (Max Speed)** | `52.41` | `48.24` | **`79.62`** (`12.56 ms`!) | `74.23` | **`77.05`** | **`75.08`** (**`13.32 ms`!**) | `6.76` | **Coherent Prose & Python (`cos=0.888–0.921`)** ✅ |

### Highlights
- **Smashed `75 tok/s` AT `131,072` (`128K`) Context on a 35B MoE Model:** **`75.08 tok/s` (`13.32 ms/tok`)** (`79.62 tok/s` @ `512`, `77.05 tok/s` @ `64K`) in `9.572 GiB` VRAM and `2.585 GiB` Pinned RAM!
- **New All-Time `Full Q5_K` `128K` Record:** **`68.94 tok/s` AT `128K`** (`71.33 tok/s @ 64K`, `51.83` Prose / `52.75` Code) with zero typos, clean ASCII hash-table diagrams, and full Python docstrings!
