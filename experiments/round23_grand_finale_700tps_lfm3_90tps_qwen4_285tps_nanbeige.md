# Round 23 Grand Finale: **`710.0 tok/s` Pure Rust `LFM3-1.7B` (`107.6×` BF16!) + `90.50 tok/s` / `80.97 Full Q5_K @ 128K` `Qwen4-35B-A3B` + `126.25 Chat-Code / 178.77 HashTable / 22.68 ms/cyc` `Nanbeige4.3-3B`**

**Date:** `2026-12-13` (`04:00 AM` Local Time)  
**Hardware:** Single **NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs)** + Intel i5-11400F + `15.88 GB` RAM (Windows 11 / WDDM)  
**Toolchains:** Python 3.13 + PyTorch 2.6+cu124 + NVRTC 12.4 + `rustc 1.95.0` / `cargo 1.95.0` (`1.09 MB` zero-crate `rust_polyinfer.exe`)

---

## 1. Pure Rust `LFM3-1.7B --suffix-m5`: **SMASHED `710.0 tok/s` (`1.41 ms/tok`, `107.6×` HF BF16!!)**

- **Files:** [`inference/build_lfm3_m5_ffn_ptx.py`](../inference/build_lfm3_m5_ffn_ptx.py), [`rust_polyinfer/src/lfm3_suffix_m5.rs`](../rust_polyinfer/src/lfm3_suffix_m5.rs)
- **Two 0-ULP Zero-Loss Megakernel Fusions (`lfm3_m5_ffn.ptx`, `401 KB`):**
  1. **`coarse_lm_head_r128_top2_m5_kernel`**: 1-Read `M=5` replacement (`grid=(256, 1, 1)` vs `(256, 5, 1)`), loading `c2f_q_m5` (`1,280 B`) into SMEM once and reading `U_proj` (`[65536, 128]`) **ONCE across all 5 tokens (`5×` fewer HBM reads: `21 MB → 4.2 MB`)**.
  2. **Fused Next-Layer + Final RMSNorm inside `ktransposed_w2_m5_sandwich_epilogue_kernel`**: eliminates **ALL 24 post-Layer-0 `rmsnorm_bf16_vec8` launches + 24 `[5, 2048]` HBM round-trips** inside `enqueue_verify_m5`!

| Prompt (`128` new tokens, `0 MB` extra weights, `1.09 MB` exe) | `B=1` (`tok/s`) | `M=5` (`tok/s`) | Speedup | `v_tau` | `alpha` | Rust Trie Match | vs HF BF16 (`6.6 tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`QuickSort`** | `360.0` | **`710.0`** (**`1.41 ms/tok`!!**) | **`1.97×`** | **`4.88`** | **`97.0%`** | **`0.34 µs`** | **`107.6×`!!** |
| **`HashTable`** | `176.4` | **`572.8`** (`677.1` R20 peak) | **`3.25×`** | `4.26` | `81.5%` | `0.42 µs` | **`86.8×` (`102.6×` peak)** |
| **`Structured_JSON_Prose`** | `346.1` | **`507.1`** (`1.97 ms/tok`) | **`1.47×`** | `4.04` | `76.0%` | `0.51 µs` | **`76.8×`!!** |
| **`Direct_Fib`** | `283.7` | **`348.7`** (`560.9` R17 peak) | `1.23×` | `2.62` | `40.5%` | `0.73 µs` | `52.8×` (`85.0×` peak) |

---

## 2. `Qwen4-35B-A3B` Wave 23 (35B MoE + 10.73 GB SSD Engram on 12 GB RTX 3060!): **SMASHED `90.50 tok/s` (`C2F-128 @ 512`), `80.97 tok/s` (`Full Q5_K` AT `128K`), `75.77 tok/s` (`Full Q5_K` Real Code), & `82.41 / 76.91 @ 128K` Pure Rust!!**

- **Files:** [`qwen4_moe/qwen4_wave17_w2cold_2graph.py`](../qwen4_moe/qwen4_wave17_w2cold_2graph.py), [`qwen4_moe/bench_qwen4_wave23_90tps_128k.py`](../qwen4_moe/bench_qwen4_wave23_90tps_128k.py), [`qwen4_moe/qwen4_wave23_90tps_results.json`](../qwen4_moe/qwen4_wave23_90tps_results.json)
- **Zero-Loss Fusion (`moe_reduce_split_nat_w2_hc_rmsnorm_q8_1_kernel`):**
  - Standalone unit test vs `moe_merge_native_w2_down + moe_reduce_and_hc_combine_rmsnorm_q8_1`: **`res_hc: cos=0.9999999, max_abs=0.000000`** | **`out_xn: cos=0.9999999, max_abs=0.000000`** (**literal 0-ULP bit-exact!!**).
  - Eliminates **40 kernel launches/tok + 40 `[8, 2048]` BF16 HBM round-trips** with **zero quality loss**!

| Config (`194/256` VRAM `W2_G128 v2`, `9.58 GiB` VRAM, `2.585 GiB` Pinned RAM) | Real Prose | Real Code | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | `ctx = 128K` (`131,072`) | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Wave 23B (`min_k=4, mass=0.78, QSA=512`, `C2F-128`)** | **`68.24`** | `53.98` | **`90.50`** (**`11.05 ms`!!**) | **`87.69`** | `82.61` | `81.91` (`85.70` W22B) | Fluent Prose & Code (`K_avg=5.84`) |
| **Wave 23B (`min_k=4, mass=0.78, QSA=512`, `Full Q5_K`)** | **`69.98`** | **`75.77`** (**`13.20 ms`!!**) | `75.92` | `75.94` | `77.83` | **`80.97`** (**`12.35 ms` Full Q5_K!!**) | **100% Flawless Docstring Python + ASCII Diagram!** ✅ |
| **Wave 23A (`min_k=4, mass=0.80, QSA=1024`, `C2F-128` / `Full Q5_K`)** | `56.48 / 56.68` | `55.59 / 57.15` | `82.03 / 79.96` | `72.90 / 76.75` | `73.64 / 75.63` | `82.08 / 73.27` | 100% Flawless (`Full Q5_K`) |
| **Pure Rust `rust_polyinfer.exe` (`--vram-budget-gb 7.45 --min-k 4 --top6-mass 0.80`, `191/256` VRAM)** | — | — | `75.85` (`81.74` R16) | **`82.41`** (**NEW!**) | **`82.34`** (**NEW!**) | **`76.91`** (**NEW `128K` Rust Record!**) | `1.09 MB` Zero-Crate Rust (`241 µs` HostSubmit!) ✅ |

---

## 3. `Nanbeige4.3-3B` Wave 22 (`100% EXACT=True`, `9.109 GiB` @ `128K`): **Fixed `quest_cycle_stride=2` + `22.68 ms/cyc @ 512`, `126.25 tok/s` `Chat_Code`, `178.77 tok/s` `Direct_HashTable` (`151.54 @ 128K`)!**

- **Files:** [`nanbeige_engine/nanbeige_dflash2_engine.py`](../nanbeige_engine/nanbeige_dflash2_engine.py), [`nanbeige_engine/bench_nanbeige_wave22_285tps_128k.py`](../nanbeige_engine/bench_nanbeige_wave22_285tps_128k.py), [`nanbeige_engine/wave22_285tps_results.json`](../nanbeige_engine/wave22_285tps_results.json)
- **Root-Cause Fix (`0 MB` extra VRAM):** `capture_u4_graph` now shares `self._graph_pool` across both `graph_spec_u4` (`stride=1` for `cur_pos < 1024`, eliminating stale-page misses when `page 0 -> page 1` allocates on short prompts!) and `graph_spec_u4_strided` (`stride=2` for `cur_pos >= 1024` up to `131,072`).

| Config (`mlp_q3=16, 16K+2K Shortlist, 40pg Quest, EXACT=True`) | `512 ms/cyc` | `128K ms/cyc` | `Chat_Code` | `Chat_Math` | `Direct_HashTable` (`@512 / @128K`) | `Direct_FibDP` | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Wave 22 `U=4` (`stride=1 <1K`, `stride=2 >=1K`)** | **`22.68 ms`** (**NEW!**) | `25.53 ms` | **`126.25 tok/s`** (**NEW!**) | `90.55` | `139.93 / 127.30` | `122.99` *(fixed!)* | **`9.109 GiB`** |
| **Wave 22 `U=8` (`stride=1 <1K`, `stride=2 >=1K`)** | `24.50 ms` | `26.60 ms` | `96.09` | `101.16` | **`178.77 / 151.54`** (**NEW!**) | `230.80` (`278.65` W16) | `9.117 GiB` |
