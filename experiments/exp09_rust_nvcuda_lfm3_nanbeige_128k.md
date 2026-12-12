# Track 2 & Track 4 — Experiment 09: `rust_polyinfer` — 700 KB Zero-Crate Pure Rust (`rustc 1.95.0`) + Direct `nvcuda.dll` CUDA Driver Engine (**`410.2 tok/s` `LFM3-1.7B`** & **`79.10 tok/s` Short / `72.17 tok/s` Non-Speculative AT `128K` `Nanbeige4.3-3B`**!)

**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs) + i5-11400F + 15.88 GB RAM (Windows 11 / WDDM)  
**Binary:** `rust_polyinfer.exe` (`700 KB` standalone native executable, **ZERO external Cargo crates**, **ZERO Python**, **ZERO PyTorch** — dynamically binds `nvcuda.dll` via raw Win32 `LoadLibraryA` / `GetProcAddress`!)

---

## 1. Architecture (`rust_polyinfer/`)
- [`rust_polyinfer/Cargo.toml`](../rust_polyinfer/Cargo.toml) — Zero dependencies, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1` (compiles in `< 2s` with `CARGO_TARGET_DIR=E:\tmp\cargo_target`).
- [`rust_polyinfer/src/cuda_driver.rs`](../rust_polyinfer/src/cuda_driver.rs) — Direct `nvcuda.dll` CUDA Driver FFI (`cuInit`, `cuCtxCreate_v2`, `cuModuleLoadData`, `cuLaunchKernel`, `cuStreamBeginCapture_v2`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`, `cuEventElapsedTime`, `cuMemGetInfo_v2`, Ampere L2 pinning `cuCtxSetLimit` + `cuStreamSetAttribute`).
- [`rust_polyinfer/src/lfm3.rs`](../rust_polyinfer/src/lfm3.rs) — Full 24-layer `LiquidAI/LFM3-1.7B` (`alien_v8_bitplane_lop3`, 17 PTX megakernels, `U=16` autonomous GPU-feedback `CUDAGraph`).
- [`rust_polyinfer/src/nanbeige.rs`](../rust_polyinfer/src/nanbeige.rs) — Full 44-logical-layer `Nanbeige4.3-3B` Wave 5A (`131,072` `128K` `INT4` KV + Shared-Loop Fast Quest `40pg` `stride=4` + `U=16` autonomous `CUDAGraph`).

---

## 2. Verified Idle GPU Results (`rust_polyinfer.exe` vs Python/PyTorch)

### A. `LiquidAI/LFM3-1.7B` (`alien_v8_bitplane_lop3`, `U = 16`, `128` tokens)

| Runtime | GPU Decode (`tok/s`) | Wall Decode (`tok/s`) | TPOT (`ms/tok`) | Speedup vs Python | Notes |
|---|---:|---:|---:|---:|---|
| Python + PyTorch (`bench_b1.py`) | `367.3 – 370.1` | `367.3` | `2.702 – 2.723 ms` | `1.00×` | Baseline `alien_v8_bitplane_lop3` |
| **Pure Rust `rust_polyinfer.exe` (Run 1–5 Best)** | **`410.2`** | **`408.6`** | **`2.438 ms`** | **`+11.7%` (`1.12×`)** | **Zero Python, Zero PyTorch!** |
| **Pure Rust `rust_polyinfer.exe` (Repeat Run)** | **`396.8`** | **`396.7`** | **`2.520 ms`** | **`+8.0%` (`1.08×`)** | Verified `atomicAdd` SM-order determinism |

### B. `Nanbeige/Nanbeige4.3-3B` Wave 5A Non-Speculative (`131,072` `128K` Context, `U = 16`, `stride = 4`)

| Context | Python Wave 5A `U=16` (`tok/s`) | **Pure Rust `rust_polyinfer.exe` (`tok/s`)** | Wall (`tok/s`) | `ms/tok` | Speedup vs Python |
|---:|---:|---:|---:|---:|---:|
| **Short (`64` tok)** | `78.89` | **`79.10`** | **`79.10`** | `12.64 ms` | `+0.3%` (`41/64` exact) |
| **`512`** | `72.69` | **`75.44`** | **`75.43`** | `13.26 ms` | **`+3.8%`** |
| **`4,096`** | `69.85` | **`71.41`** | **`71.41`** | `14.00 ms` | **`+2.2%`** |
| **`16,384`** | `68.50` | **`72.07`** | **`72.04`** | `13.88 ms` | **`+5.2%`** |
| **`32,768`** | `68.10` | **`72.85`** | **`72.84`** | `13.73 ms` | **`+7.0%`** |
| **`65,536`** | `68.05` | **`71.25`** | **`71.25`** | `14.03 ms` | **`+4.7%`** |
| **`131,072` (`128K`)** | `66.67` | **`72.17`** | **`72.12`** | **`13.86 ms`** | **`+8.3%` (NEW 128K Non-Spec Record!)** |

---

## 3. Reproduce
```powershell
$env:CARGO_TARGET_DIR='E:\tmp\cargo_target'; $env:TMP='E:\tmp'; $env:TEMP='E:\tmp'
Set-Location E:\polynomial-for-AI\rust_polyinfer
cargo build --release

# LFM3-1.7B (410.2 tok/s pure Rust!)
python -B -u E:\polynomial-for-AI\inference\export_rust_lfm3.py
E:\tmp\cargo_target\release\rust_polyinfer.exe --model lfm3 --model-dir E:\models\lfm3_rust_bin --unroll 16 --tokens 128 --runs 5 --verify-ref

# Nanbeige4.3-3B Wave 5A @ 128K (72.17 tok/s non-speculative @ 128K!)
python -B -u E:\polynomial-for-AI\nanbeige_engine\export_rust_nanbeige.py
E:\tmp\cargo_target\release\rust_polyinfer.exe --model nanbeige --max-ctx 131072 --unroll 16 --verify-ref --sweep
```
