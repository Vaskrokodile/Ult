# Round 21–22 Final Sprint: `Qwen4-35B-A3B` Wave 22 (`87.59 @ 512 / 85.70 @ 128K` `C2F-128`, `71.77` Real Code `Full Q5_K`) + `Nanbeige4.3-3B` Wave 21 (`24.25 ms/cyc AT 128K`) + `LFM3 --suffix-m8` Honest Ablation

**Date:** `2026-12-13`  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs) + Intel i5-11400F + `15.88 GB` RAM (Windows 11 / WDDM)  
**Toolchains:** Python 3.13 + PyTorch 2.6+cu124 + NVRTC 12.4 + `rustc 1.95.0` / `cargo 1.95.0`

---

## 1. `Qwen4-35B-A3B` Wave 22 (`min_k=4`, `top_mass=0.80 / 0.84`, `QSA=1024`, `194/256` VRAM via `W2_G128 v2`, `2.585 GiB` Pinned RAM)

- **Script:** [`qwen4_moe/bench_qwen4_wave22_90tps_128k.py`](../qwen4_moe/bench_qwen4_wave22_90tps_128k.py)
- **Results:** [`qwen4_moe/qwen4_wave22_90tps_results.json`](../qwen4_moe/qwen4_wave22_90tps_results.json)
- **Memory:** **`9.572–9.580 GiB` VRAM** (`<= 9.65 GiB` ceiling) + **`2.585 GiB` Pinned RAM** (`100` native + `94` `W2_G128 v2` = `194/256` VRAM experts, `99.55%` VRAM hit rate)
- **Breakthrough:** Lowering the confidence-gated floor to `min_k=4` with `top_mass=0.80` (`K_avg = 6.06/8`) and `QSA=1024` pushes **`C2F-128` to `87.59 tok/s` @ `512` and `85.70 tok/s` (`11.67 ms/tok`) AT `131,072` (`128K`)** — only **`+0.25 ms/tok`** across `256×` context — while **`Full Q5_K` Exact LM Head** sets a **NEW ALL-TIME REAL CODE RECORD of `71.77 tok/s` (`13.93 ms/tok`)** with 100% flawless docstring Python and ASCII diagrams!

| Mode (`194/256` VRAM, `QSA=1024`, `9.58 GiB`) | Real Prose | Real Code | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | `ctx = 128K` (`131,072`) | `K_avg` | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Wave 22B (`min_k=4, mass=0.80`, `C2F-128`)** | `56.50` | `60.09` | **`87.59`** (`11.42 ms`) | **`86.41`** | **`86.25`** | **`85.70`** (**`11.67 ms`!!**) | `6.06` | Fluent Prose & Code (`+0.25 ms` over `256×` ctx!) |
| **Wave 22B (`min_k=4, mass=0.80`, `Full Q5_K`)** | **`66.56`** | **`71.77`** (**`13.93 ms`!!**) | `79.76` | `78.52` | `78.36` | `74.18` (`13.48 ms`) | `6.04` | **100% Flawless Docstring Python + ASCII Diagram!** ✅ |
| **Wave 22A (`min_k=4, mass=0.84`, `C2F-128`)** | `58.76` | `51.50` | `87.26` | `83.83` | `82.51` | `81.58` (`12.26 ms`) | `6.63` | Coherent (`cos=0.928` Code) |
| **Wave 22A (`min_k=4, mass=0.84`, `Full Q5_K`)** | `56.39` | `58.63` | `80.90` | `77.78` | `76.29` | `75.19` (`13.30 ms`) | `6.62` | **100% Flawless Prose & Code!** ✅ |
| **Pure Rust `qwen4 --c2f --w2-cold --top6-mass 0.80 --min-k 4`** (`--vram-budget-gb 7.80`, `10.55 GiB`) | — | — | `76.08` | `75.86` | `73.45` | `69.13` | `5.68` | *Note:* `10.55 GiB` slightly exceeded WDDM headroom; `7.40–7.60 GiB` budget stays at **`81.74 @ 512 / 76.39 @ 128K`**. |

---

## 2. `Nanbeige4.3-3B` Wave 21 (`2.39×` Fused 2-Slice Top-16 Shortlist + `quest_cycle_stride=2`, `EXACT=True`, `9.109 GiB` @ `128K`)

- **Script:** [`nanbeige_engine/bench_nanbeige_wave21_final.py`](../nanbeige_engine/bench_nanbeige_wave21_final.py)
- **Results:** [`nanbeige_engine/wave21_final_results.json`](../nanbeige_engine/wave21_final_results.json)
- **Breakthrough:** Combining the **`2.39×` Fused 2-Slice Top-16 Shortlist** (`nanbeige_shortlist_topk16_t7.py`, `205 µs`, `99.1%` recall) with **`quest_cycle_stride=2`** achieves our **ALL-TIME FASTEST `128K` CYCLE LATENCY IN PYTHON**: **`23.35 ms/cycle` @ `512`** and **`24.25 ms/cycle` AT `131,072` (`128K`)** — only **`+0.90 ms/cycle`** across `256×` context in **`9.109 GiB` VRAM** (`100% EXACT=True`!).

| Config (`mlp_q3=16, U=4, stride=2, Top16`) | `ms/cyc @ 512` | `ms/cyc @ 128K` | `Δ 512→128K` | Chat Mean (`@512 / @128K`) | Chat Math | Direct FibDP (`@512 / @128K`) | Direct HashTable (`@512 / @128K`) | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`16K+2K` BPE Shortlist** | **`23.35 ms`** | **`24.25 ms`** | **`+0.90 ms`** | `98.26 / 91.74 tok/s` | **`107.81 tok/s`** | `213.01 / 203.01 tok/s` | `125.59 / 113.86 tok/s` | **`9.109 GiB`** |
| **`32K+2K` BPE Shortlist** | `23.92 ms` | `24.48 ms` | `+0.56 ms` | `97.62 / 89.87 tok/s` | `97.87 tok/s` | `190.93 / 180.31 tok/s` | `131.35 / 117.12 tok/s` | `9.126 GiB` |
| **Pure Rust `nanbeige-dflash2 --u4 --quest-stride 2` (`1.09 MB` exe, `nanbeige_shortlist_topk16_t7.ptx`)** | **`22.71 ms`** | **`24.75 ms`** | `+2.04 ms` | `88.35 tok/s` (`tau=2.00`) | — | — | — | `10.281 GiB` sys |

*(Pure Rust `Nanbeige` replaces 7 launches + 2× BF16 logit HBM writes with 2 single-pass `nanbeige_shortlist_topk16_t7` launches, setting NEW Pure Rust `Nanbeige` cycle latency records at both `512` (`22.71 ms/cyc`) and `131,072` (`24.75 ms/cyc`)!)*

---

## 3. Pure Rust `LFM3-1.7B --suffix-m8` Honest Ablation (Why `--suffix-m5` Is the Pareto Champion!)

- **Files:** [`rust_polyinfer/src/lfm3_suffix_m8.rs`](../rust_polyinfer/src/lfm3_suffix_m8.rs), [`inference/build_lfm3_m8_ptx.py`](../inference/build_lfm3_m8_ptx.py)
- **Measured Result:** `--suffix-m8` achieved **`380.3 tok/s` (`HashTable`)** and **`407.5 tok/s` (`QuickSort`)** vs `--suffix-m5`'s **`677.1 tok/s` (`HashTable`, `102.6×` BF16!)** and **`618.7 tok/s` (`QuickSort`, `93.7×` BF16!)**.
- **Root Cause:** On `LFM3-1.7B`, expanding the verification batch from `M=5` to `M=8` forced splitting the 1-read `M=5` BitPlane-LOP3 `bp_w1+bp_w3` megakernel into 2 separate passes (register pressure) and dropped mean suffix-trie acceptance `alpha` from **`89–97%`** down to **`57%`** (suffix matches rarely extend 7 exact tokens on cold code). **`--suffix-m5` is confirmed as the undisputed Pareto champion** (`677.1 tok/s`!).
