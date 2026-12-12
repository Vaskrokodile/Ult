# Overnight Autonomous R&D Log (`2026-12-13`, `00:20` → `04:45`)

**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `303.9 GB/s` peak `__dp4a`, `102 TOPS` INT8 Tensor Cores) + i5-11400F + 15.88 GB RAM + `170 GB` free on `E:`  
**Toolchains:** Python 3.13 + PyTorch 2.6+cu124 + NVRTC 12.4 + `rustc 1.95.0` / `cargo 1.95.0` (`CARGO_TARGET_DIR=E:\tmp\cargo_target`)  
**Army (6 Parallel Subagents):** `moonshot-hunter` (Continuous Moonshot Strategist), `kernel-smith` (Ampere PTX / Tensor Core Megakernels), `poly-quant` (Quantization & Factorization), `vllm-engine` (Speculative & `CUDAGraph` Engines), `moe-wizard` (`Qwen4-35B-A3B` 35B MoE `128K`), `rust-cuda-architect` (Pure Rust + `nvcuda.dll` Zero-Python Runtime).

---

## Starting Champions (`00:20`, `origin/main = 847f67f`)

| Model | Active Champion | Peak Short / Code (`tok/s`) | `128K` (`131,072`) `tok/s` | VRAM (`128K`) | Fidelity |
|---|---|---:|---:|---:|---|
| **`LiquidAI/LFM3-1.7B`** | `alien_v8_bitplane_lop3` + `v9` Conv-Sparse | **`370.1`** idle (`~400+` `v9`) | N/A (`4K`) | `2.00 GiB` | `cos = 0.933–0.941` |
| **`Qwen4-35B-A3B`** (`UD-IQ2_S`) | `Wave 11D Gold` (`Q5_K` / `C2F-128`) | `47.07 – 57.14` | **`50.74`** (`Q5_K`) / **`54.09`** (`C2F`) | `9.52 GiB` | 100% Flawless (`K_avg=7.76/8`) |
| **`Nanbeige4.3-3B`** (44L Looped) | `Wave 5A` (`U=16`) + `Wave 6B` (`DFlash2` `v5_tc`) | **`136.24`** Direct Code / **`98.89`** Chat-Code | **`67.60`** non-spec / **`91.9–120.6`** Code `DFlash2` | `8.40–9.01 GiB` | `Q4_1` `cos=0.95`, 100% Fluent |

---

## Round 1 (`00:21` — Launched)
- **`moonshot-hunter`**: Auditing all 3 tracks -> `experiments/OVERNIGHT_MOONSHOT_QUEUE.md` (15 ranked alien moonshots for Rounds 2–6).
- **`kernel-smith`**: `Nanbeige` Wave 6C `v6_tc` (`cp.async.cg.shared.global` 2-stage double-buffered `mma.sync.m16n8k32` + fused `DFlashGroupedConv + RMSNorm` + faster `128K` `Attn_M8`).
- **`poly-quant`**: `DFlash2` `Q3_1` G64 quantization (`dflash2_q3_1.pt`, `-115 MiB` VRAM, `-1.2 ms/cycle`) + `Pure Q4_1` (`cos=0.95`) `128K` `<= 9.38 GiB` fit!
- **`moe-wizard`**: `Qwen4-35B-A3B` Wave 12 (`blk.40` Native MTP `K=3` + Coalesced `M=4` Expert Deduplication on Wave 11D Ultra-Fidelity @ `128K`, targeting `65–85+ tok/s`!).
- **`vllm-engine`**: `LFM3-1.7B` Wave 7 (`450–550+ tok/s`: `alien_v8/v9` + `U=32` / `M=4/5` `sm_86` INT8 Tensor Core speculative verification!).
- **`rust-cuda-architect`**: Pure Rust + `nvcuda.dll` zero-Python native runtime (`rust_polyinfer/`, starting with `LFM3-1.7B` `U=16`/`U=32` bit-exact parity!).
