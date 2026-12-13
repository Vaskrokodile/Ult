# Overnight Round 11 — Nanbeige4.3-3B Wave 13 (`269.79 tok/s` Direct Code, `112.85 tok/s` Mean Chat, `EXACT=True`) & Pure Rust `Qwen4-35B-A3B` `g_step` `CUDAGraph` (`68.62 tok/s` / `65.35 tok/s` AT `128K`)

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs, 303.9 GB/s peak `__dp4a`, 102 TOPS INT8 TC), Intel i5-11400F, `15.88 GB` RAM

---

## 1. Nanbeige4.3-3B Wave 13: High-Occupancy 32-Row/CTA `Q4_1` QKV + Zero-Fence `O_proj+Res+1-Pass RMSNorm`
### Kernel Microbenchmark (`nanbeige_m8_turbo_down_qkv.py --test`)
Previous `v6_tc` used 64 rows/CTA (`25.1–37.9 KB` SMEM), limiting occupancy to `1 CTA/SM` and creating a `28.6%` wave-2 tail on 28 SMs (`Grid=48`). Switching to **32 rows/CTA (`Block=64`, `Grid=96`, `14.5 KB` SMEM -> `3 CTAs/SM`)** plus Zero-Fence Partial-SS 1-Pass RMSNorm (`rmsnorm_q8_1_from_ss_t8`) delivered **`+4.25 ms/cycle` BIT-EXACT (`cos = 1.0000000`)**:

| Kernel (`M=8` Verify, 44 Logical Layers) | `cos` vs Ref | `v6_tc` (`µs`) | Turbo 32-Row (`µs`) | 44L Cycle Savings |
|---|---:|---:|---:|---:|
| `Q4_1 O_proj + ResAdd + 1-Pass RMSNorm` (`3072×6144`) | **`1.0000000`** | `149.18` | **`76.79`** (**`1.94×`!**) | **`+3.19 ms/cyc`** |
| `Q4_1 Fused QKV` (`8192×3072`) | **`0.9999999`** | `105.43` | **`81.29`** (**`1.30×`!**) | **`+1.06 ms/cyc`** |
| *Total Net Zero-Loss Savings (keeping `Q3_1 Down` on `v6_tc`)* | **`1.0000000`** | — | — | **`+4.25 ms/cyc`** |

### End-to-End `128K` Results (`EXACT=True`, `9.132 GiB` VRAM @ `128K`)
- **Direct Code (`df_vlim=32768+2K`, `turbo_o_qkv=True`)**: **`269.79 tok/s`** (`3.71 ms/tok`, `τ = 6.09`, **`26.84×` HF BF16!!** — up from Wave 10's `257.02 tok/s`), **`228.88 tok/s` AT `128K`**.
- **Chat Suite (`M=8 U=4` + Turbo `O/QKV`)**: **`114.39 tok/s` Chat Prose**, **`125.16 tok/s` Chat Code**, **`98.99 tok/s` Chat Math** = **`112.85 tok/s` Mean Chat**, **`139.20 tok/s` Direct HashTable** (`23.90 ms/cyc` @ `512`, `25.75 ms/cyc` @ `128K`).
- **Pure Rust `Nanbeige4.3-3B` Wave 10 (`rust_polyinfer.exe --model nanbeige-dflash2 --u4 --no-superfuse`)**: **`99.82 tok/s` Chat (`22.72 ms/cyc` @ `512`, `25.21 ms/cyc` @ `128K`)** in a `984 KB` zero-Python exe!

---

## 2. Pure Native Rust `Qwen4-35B-A3B` (`g_step` 1-Token `CUDAGraph` + `16 KB` Pinned Staging @ `128K`)
Eliminated the `7.7 ms/tok` WDDM host submit overhead in `rust_polyinfer/src/qwen4.rs` by capturing a clean 1-token `CUDAGraph` (`g_step`) with a `16 KB` Mapped Pinned staging buffer (`0 MB` extra RAM):
- **`HostSubmit` Latency**: **`7,766 µs/tok -> 188.57 µs/tok` (`41.2×` reduction!)**
- **Warmup / Short (`128` tok)**: **`68.62 tok/s`** (`14.57 ms/tok`, up from `50.98 tok/s` -> **`+34.6%`**!)
- **`128K` Sweep (`167/256` VRAM experts, `--c2f`, `tau=0.14`)**:

| Context | GPU `tok/s` | Wall `tok/s` | `K_avg` | Host Submit (`µs/tok`) |
|---:|---:|---:|---:|---:|
| `512` | `56.87` | `56.87` | `5.84` | `215.78` |
| `4,096` | **`68.30`** | **`68.29`** | `6.22` | `199.58` |
| `16,384` | `64.34` | `64.34` | `6.10` | `192.16` |
| `32,768` | `58.01` | `58.01` | `6.09` | `216.17` |
| `65,536` | `64.16` | `64.16` | `6.18` | `197.49` |
| **`131,072` (`128K`)** | **`65.35`** | **`65.35`** | **`6.41`** | **`188.57`** |

---

## 3. Honest Ablations Recorded This Round
- **Nanbeige Wave 11 (`M=16` 2× Block-8 Chained)**: Broke `M=8` cap (`τ = 8.312` on `Direct_FibDP`, `230.52 tok/s @ 512`, `210.56 @ 128K`), but `36.06–39.48 ms/cyc` (`+14 ms` for 2× draft + `verify_m16`) is slower than Wave 10/13 `M=8 U=4` (`23.90–25.75 ms/cyc`).
- **Nanbeige Single-Pass `Block-12` (`nanbeige_block12_probe.py`)**: Hit `τ = 7.529` on `Direct_FibDP` (`198.99 @ 512 / 181.29 @ 128K`), but `B=12` draft + `M=12` verify took `37.84–41.53 ms/cyc`, slower than `M=8 U=4`.
- **Qwen4 Wave 16 (`K=2, M=3` MTP on `160/256` VRAM experts)**: `Full Q5_K` Prose hit `50.45 tok/s` (`1.35×` vs base, 100% flawless), proving `160/256` experts double PCIe spills under `M=3` (`U_avg = 15.0`) — directly motivating Wave 17 (`W2_G128` `196/256` VRAM experts).
- **LFM3 `cuLaunchCooperativeKernel`**: Deadlocks on Windows WDDM; abandoned in favor of WDDM-safe `v9_conv_sparse` (`401.3 tok/s` Pure Rust).
