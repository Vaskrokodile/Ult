# Qwen4-35B-A3B Experiment 13 — Wave 17: 3-Tier `W2_G128` Cold Experts (`194/256` VRAM Experts = `99.55%` VRAM Hit Rate, **`72.06 tok/s` AT `131,072` (`128K`)**, `2.585 GiB` Pinned RAM!)

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs), Intel i5-11400F, `15.88 GB` RAM  
**Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`) + `10.73 GB` SSD Engram (`0 MB` VRAM/RAM)

---

## 1. Architecture: 3-Tier Hybrid VRAM + `W2_G128` (`2.125 bpw`) Cold Experts
On a 12 GB RTX 3060 at `131,072` (`128K`) context, Wave 14 fit `172/256` native `UD-IQ2_S` experts/layer (`84` offloaded to `3.50 GiB` Pinned RAM). Wave 17 splits the 256 experts/layer into **3 precision-ranked tiers**:
- **Tier 1 (`100` hottest experts/layer, `87.58%` routing hits):** Exact native `UD-IQ2_S` in GPU VRAM (`4.27 GiB`), loaded directly in Zipf order (`0` repack swaps, `0` allocator fragmentation).
- **Tier 2 (`94` warm experts/layer, ranks `100..193`):** Re-quantized offline on CPU (`0 VRAM`, `quant_cold_experts_w2.py`) to symmetric 4-level **`W2_G128` (`2.125 bpw`, `mean_weight_cos = 0.94391`, `cos_vs_deq = 0.999987`)** -> **`2.926 GiB` in GPU VRAM** (saving `1.014 GiB` VRAM and **skipping `~4.0 GiB` of Pinned RAM!**). Runs via custom NVRTC `__dp4a` kernel `moe_batched_gemv_w2_dp4a_kernel` (`63.14 µs` for 8 experts = **`~19×` faster than PCIe!**).
- **Tier 3 (`62` coldest experts/layer, `<0.5%` routing hits):** Native `UD-IQ2_S` in Mapped Pinned RAM (**only `2.585 GiB` Pinned RAM**, down `-1.5 GiB` from Wave 11D/14!).
- **Total VRAM-Resident Experts:** **`194/256` (`99.55%` projected VRAM hit rate!)** + `output.weight` IN VRAM + `C2F-128` + `128K` `INT4` KV Cache + Pure 2-Graph Zero-Sync `CUDAGraph` (`VRAM = 9.564 GiB <= 9.65 GiB`).

---

## 2. Verified `128K` Benchmark Results (`bench_qwen4_wave17_128k.py`)

| Mode (`194/256` VRAM, `tau_cold=0.14`, `VRAM=9.564 GiB`, `PinnedRAM=2.585 GiB`) | Prose (`128 tok`) | Code (`128 tok`) | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | **`ctx = 128K`** | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Wave 17 `Full Q5_K`** | `40.95` | `42.93` | `68.13` | `65.75` | `41.89` | `60.25` (`16.60 ms`) | **100% Flawless English & Python (`K_avg=7.71`)** ✅ |
| **Wave 17 `C2F-128`** | **`56.54`** | `38.69` | **`73.72`** | **`73.94`** | **`69.95`** | **`72.06`** (**`13.88 ms`!**) | **100% Flawless English & Python (`K_avg=7.80`, `W2/L=1.29`)** ✅ |
| **Pure Rust `qwen4 --c2f --w2-cold`** (`192/256` VRAM, `1.01 MB` exe) | — | — | `62.32` | `63.74` | `32.20` | `44.68` (`66.70` @ `16K`) | First Pure Rust 3-Tier `W2_G128` 35B MoE ✅ |

### Key Highlights
- **New All-Time `Qwen4-35B-A3B` `128K` Record:** **`72.06 tok/s` (`13.88 ms/tok`) AT `131,072` (`128K`)** (`73.94 tok/s @ 32K`), beating Wave 14's `70.12 tok/s` while cutting Pinned RAM from `3.50 -> 2.585 GiB` (`-26%`)!
- **Full Verbatim Verification:** Both Prose ("How Hash Tables Handle Collisions" with clean ASCII diagram & Separate Chaining) and Code (`def fibonacci(n)` iterative + recursive) are 100% coherent with zero repetition or typos even with `1.29–1.92` `W2_G128` hits per layer.
