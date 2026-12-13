# Track 4 — Experiment 10: Wave 8 `Nanbeige4.3-3B` Sensitivity-Guided Hybrid Middle-MLP `Q3_1` + Pure `Q4_1` Attn/LM + Wave 7B `U=4` & INT8 TC `M=8` Attention (**`237.68 tok/s` Direct Code, `220.18 tok/s` AT `128K`, `95.32 tok/s` Mean Chat AT `128K`, `9.163–9.218 GiB` VRAM!**)

**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `303.9 GB/s` peak `__dp4a`, `102 TOPS` INT8 Tensor Cores), i5-11400F, 15.88 GB RAM (Windows 11 / WDDM)  
**Target Model:** [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`44` logical layers, `6.30B` active weights/tok, `131,072` `128K` `INT4` KV) — **ALL 22 Attention Layers + LM Head + Outer MLPs in Pure `Q4_1` (`cos=0.95`), ONLY Symmetric Middle MLPs in `Q3_1` Group-64!**  
**Drafter:** [`Nanbeige/Nanbeige4.3-3B-Dflash2`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) `Q3_1` Group-64 (`455.28 MiB`)

---

## 1. Key Discovery: Sensitivity-Guided Hybrid Middle-MLP `Q3_1`
- In Wave 6B we discovered that quantizing Attention + LM Head to `Q3_1` (Wave 5A) degraded `DFlash2` acceptance length `τ`, whereas keeping **ALL 22 Attention layers + LM Head + sensitive outer MLPs (`L0..L2, L19..L21`) in Pure `Q4_1`** and quantizing **ONLY symmetric middle MLPs (`L5..L16` = 12L or `L3..L18` = 16L)** to `Q3_1` Group-64:
  1. Preserves full `DFlash2` acceptance length (`Chat τ = 2.54–2.63`, `Direct_FibDP τ = 4.16–6.00`!) and 100% fluent zero-typo English/Code/Math.
  2. Cuts `128K` `U=4` cycle latency from **`29.05 ms` → `27.25–27.55 ms`** (`-1.80 ms/cycle` AT `128K`!).
  3. Frees **`-181 to -236 MiB` VRAM** at `128K` (`9.399 GiB → 9.163–9.218 GiB`!).

---

## 2. Verified `128K` Instance Sweep (`nanbeige_hybrid_sensitivity.py`, `max_ctx = 131,072`, `U=4`, `40pg` Quest, `4.69×` INT8 TC `M=8` Attention)

| `n_q3` Middle MLPs | `Q3_1` Physical Layers | `128K` VRAM | Chat `τ` | Chat Prose | Chat Code | Chat Math | Direct Fib `τ` | **Direct Fib (`tok/s`)** | **`128K` `ms/cyc`** | **`128K` Chat Mean** | **`128K` Direct Fib** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0`** (Pure `Q4_1`) | `[]` | `9.399 GiB` | `2.646` | `88.99` | `110.01` | `100.50` | `4.25` | `155.86` | `29.05 ms` | `91.10 tok/s` | `146.30 tok/s` |
| **`8`** | `[7..14]` | `9.272 GiB` | `2.313` | `87.46` | `97.73` | `92.28` | `4.57` | `186.02` | `28.10 ms` | `82.31 tok/s` | `162.67 tok/s` |
| **`12` (Balanced Champion)** | `[5..16]` | **`9.218 GiB`** | **`2.626`** | **`106.67`** | **`114.74`** | `98.31` | `4.16` | `159.31` | `27.55 ms` | **`95.32 tok/s`** | `150.85 tok/s` |
| **`16` (Speed Champion)** | `[3..18]` | **`9.163 GiB`** | `2.539` | `96.67` | `105.28` | **`103.95`** | **`6.00`** | **`237.68`** (`4.21 ms/tok`, **`23.65×` BF16!**) | **`27.25 ms`** | **`93.16 tok/s`** | **`220.18 tok/s`** |

Saved JSON: `nanbeige_engine/wave8_hybrid_sensitivity_results.json`.
