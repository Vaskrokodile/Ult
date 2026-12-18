<div align="center">
  <img src="assets/ult-banner.svg" alt="ult — Bare-Metal CUDA Megakernels, Pure Rust Runtime & Local Multi-Agent Harness" width="100%" />

  <br /><br />

  <a href="GPU_PORTABILITY.md"><img src="https://img.shields.io/badge/CUDA-sm__86%2B%20(RTX%2030%2F40%2F50)-0a0f1e?style=flat-square&labelColor=050812&color=2563eb" alt="CUDA sm_86+" /></a>
  <a href="rust_polyinfer/"><img src="https://img.shields.io/badge/Rust-0--Crate%20nvcuda.dll-0a0f1e?style=flat-square&labelColor=050812&color=4f46e5" alt="Pure Rust" /></a>
  <a href="app/README.md"><img src="https://img.shields.io/badge/OpenAI%20Gateway-%2Fv1%20Bearer%20Auth-0a0f1e?style=flat-square&labelColor=050812&color=059669" alt="OpenAI /v1 Gateway" /></a>
  <a href="AGENTS.md"><img src="https://img.shields.io/badge/Context-128K%20on%2012%20GB%20VRAM-0a0f1e?style=flat-square&labelColor=050812&color=7c3aed" alt="128K Context" /></a>
  <a href="docs/EXPERIMENTS_INDEX.md"><img src="https://img.shields.io/badge/Experiments-50%20Verified%20Reports-0a0f1e?style=flat-square&labelColor=050812&color=1d4ed8" alt="50 Experiments" /></a>

  <p>
    <a href="#quick-launch"><strong>Quick Launch</strong></a> ·
    <a href="#headline-benchmarks"><strong>Benchmarks</strong></a> ·
    <a href="#system-overview"><strong>Architecture</strong></a> ·
    <a href="GPU_PORTABILITY.md"><strong>GPU Portability</strong></a> ·
    <a href="AGENTS.md"><strong>Agent Manual</strong></a> ·
    <a href="docs/EXPERIMENTS_INDEX.md"><strong>50 Experiments</strong></a>
  </p>
</div>

---

## Headline Benchmarks

Every number below is **end-to-end verified on a single consumer NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)** and scales forward-compatibly onto **RTX 3080/3090, RTX 4070–4090, and RTX 5070–5090** via `compute_86` virtual PTX JIT (see [`GPU_PORTABILITY.md`](GPU_PORTABILITY.md)).

| Track / Model | Non-Spec (`B = 1`) | Speculative Peak (`B = 1`) | At `128K` Context (`B = 1`) | VRAM / RAM | Fidelity |
|---|---:|---:|---:|---:|---|
| **[`LFM3-1.7B`](inference/) + [Pure Rust](rust_polyinfer/)** | **`410.2 tok/s`** (Rust `U=16`; `370–377` Py) | **`710.0 tok/s`** (`--suffix-m5` code-edit; `374–573` JSON/Hash/Fib) | **`355.69 tok/s`** (`Quest-32` Rust, `330.12` Q64) / **`192.37`** (`Exact Full`) | `1.39 GB` wt / `2.62 GiB` @ 128K | `cos=0.9411` vs BF16 · `1.0000` Full-Scan · `100%` needle (`0.997–0.999`) |
| **[`Qwen4-35B-A3B`](qwen4_moe/) (35B MoE)** | **`92.05 tok/s`** (Rust `@ 512`; `90.50` Py `C2F`; `78.08` Prose; `76.84` Code) | **`96.74 tok/s`** (`blk.40` All-256-W2 MTP `K=3`, `tau=3.37`, `Code`; `87.99` `Q5_K`; `78.45` Prose) | **`86.08 tok/s`** (Rust `PLE_SSD=ON`) / **`80.97`** (`Full Q5_K`) / **`79.57`** (MTP `Q5_K`) | `9.54–9.72 / 2.00–2.33 GB` (`208/256` VRAM) | **100% Flawless** (`cos=1.0000` · **`1,248.8 tok/s` pp4K**) |
| **[`Nanbeige4.3-3B`](nanbeige_engine/) (44L Looped)** | **`79.10 tok/s`** (Rust `U=16`; `63.1` Py) | **`278.65 tok/s`** (`DFlash2` Direct Code W16; `178.77` Hash; `126.25` Chat) | **`250.47 tok/s`** (`DFlash2` Code W16; `151.54` Hash; `72.17` Rust base) | **`9.11 GiB`** | **`100% EXACT=True`** (`DFlash2` lossless exact verify) |
| **[`FlashFactor v3`](training/) (Training)** | **`5.43×` MLP** / `19,651 tok/s` (`1.48×` 122.6M LM) | — | — | **`-73.8%` VRAM** | `1.2669` loss (`>4.4×` TTQ vs Dense `1.5442`) |

> [!NOTE]
> **Benchmark Transparency & Methodology (RTX 3060 12 GB, `sm_86`, `217 GB/s` measured WDDM ceiling):**
> - **Non-Speculative vs. Speculative `B = 1`:** Non-speculative speeds (`410.2 tok/s` LFM3 Rust, `90.50 / 75.77 tok/s` Qwen4, `79.10 tok/s` Nanbeige Rust) hold on **any** open-ended prose/chat prompt. LFM3's `710.0 tok/s` peak (`689.2` live repro, `v_tau=4.88, alpha=97%`) uses zero-VRAM `--suffix-m5` n-gram speculation on code-refactoring prompts (`QuickSort`), hitting `374–573 tok/s` on structured JSON/HashTable/Fib and falling back to `~399–410 tok/s` on zero-overlap creative prose. Nanbeige's `278.65 tok/s` uses lossless `DFlash2` block-8 diffusion (`126.25 tok/s` on `Chat_Code`, `178.77` on `HashTable`, `278.65` on `Direct Code`).
> - **`128K` Exact Full-Scan vs. Sparse Page Attention:** For `LFM3-1.7B @ 128K`, we report **both** 100% brute-force zero-page-skip full-scan (`192.37 tok/s` Rust / `190.72` Py, `cos=1.0000000`) and 64-token Super-Page Quest (`355.69 tok/s` Rust Top-32 / `330.12` Top-64, verified `100%` 3-needle recall at `131,072` tokens, `cos=0.9973–0.9990`).
> - **FP Determinism Note (`LFM3`):** `B = 1` `alien_v8` uses `atomicAdd` compaction (~1-ULP FP order variance across runs), whereas the `M = 5` 1-read BitPlane-LOP3 FFN is 100% deterministic with zero `atomicAdd`.

---

## System Overview

```mermaid
flowchart LR
    subgraph Clients["Clients & Local Dashboard"]
        UI["Liquid-Glass Localhost UI & Tauri App<br/>Workspace · Board · Parameters · API Keys"]
        EXT["External Harnesses<br/>Cursor · Cline · OpenCode · Python SDK"]
    end

    subgraph Control["ult Control Plane (app/server/ult_server.py :8765)"]
        GW["OpenAI /v1 Gateway<br/>SHA-256 Bearer Keys + RPM"]
        ORCH["/orchestrator + Auto /goal<br/>DAG · Semaphores · Shared Board"]
        VLLM["Auto-vLLM Manager<br/>Linux / Windows WSL2 CUDA"]
    end

    subgraph Silicon["Bare-Metal GPU Runtime (sm_86+ Ampere / Ada / Blackwell)"]
        NVRTC["NVRTC 12.4 Megakernels<br/>__dp4a · LOP3 · cp.async · INT8 TC"]
        RUST["Pure Rust rust_polyinfer.exe<br/>Direct nvcuda.dll · 0 Python"]
    end

    UI --> ORCH
    UI --> VLLM
    EXT --> GW
    GW --> NVRTC
    GW --> VLLM
    ORCH --> VLLM
    NVRTC --> RUST
```

---

## Quick Launch

### 1. Localhost Dashboard, `/orchestrator` & OpenAI `/v1` Gateway
```powershell
# Install Python backend deps & build frontend (once)
pip install -r app/server/requirements.txt
cd app; npm install; npm run build; cd ..

# Launch dashboard at http://127.0.0.1:8765 (OpenAI API at http://127.0.0.1:8765/v1)
python -u app/server/ult_server.py
# Or double-click Launch-ULT-Web.cmd (Windows) / ./launch-ult.sh (Linux/macOS)
```

### 2. Native Inference Benchmarks (`inference/`)
```powershell
python -u inference/test_quant.py
python -u inference/test_kernels.py
python -u inference/bench_b1.py --gate-thresh 0.15 --conv-keep-frac 0.50 --coarse-rank 128
```

---

## Repository Map & Agent-First Documentation

| Path | Role |
|---|---|
| **[`AGENTS.md`](AGENTS.md)** | **Canonical Agent Operating Manual** — 6-track map, task→file→test decision tree, hard invariants, and rejected ablations. |
| **[`ARCHITECTURE.md`](ARCHITECTURE.md)** | Deep technical architecture — NVRTC + Rust driver stack, custom quant bit-layouts, 3-tier MoE memory hierarchy, and `app/` gateway. |
| **[`GPU_PORTABILITY.md`](GPU_PORTABILITY.md)** | **RTX 30xx / 40xx / 50xx & A100/H100 compatibility matrix**, projected `tok/s` scaling, and the 4 RTX-3060 defaults to tune on 16–32 GB GPUs. |
| **[`app/`](app/)** | Localhost Web Dashboard & Tauri 2 Desktop App (`Parameters`, `Auto-vLLM`, rebuilt `/orchestrator` + `/goal` + Shared Message Board, `Board`, and `API Keys` `/v1` Gateway). See [`app/README.md`](app/README.md). |
| **[`inference/`](inference/)** | `LiquidAI/LFM3-1.7B` NVRTC `sm_86` megakernels (`U=16` CUDAGraph, BitPlane-LOP3 `W1`, ShortConv sparse, `EAGLE-1`). |
| **[`qwen4_moe/`](qwen4_moe/)** | `Qwen4-35B-A3B` 3-tier VRAM/RAM/SSD hybrid MoE engine (`W2_G128 v3`, `208/256` VRAM, `24.58 s` Direct I/O loader, All-256-W2 `blk.40` MTP `96.74 tok/s`, Chunked Prefill `1,248.8 tok/s @ 4K` + Prefix Cache `0.34–0.37 s`). |
| **[`nanbeige_engine/`](nanbeige_engine/)** | `Nanbeige4.3-3B` Looped Transformer engine (`Q3_1`/`Q4_1` `__dp4a`, `DFlash2` Block-8 + `sm_86` INT8 TC `M=8`, `128K` in `9.11 GiB`). |
| **[`rust_polyinfer/`](rust_polyinfer/)** | Zero-crate Pure Rust (`rustc 1.95`) + direct `nvcuda.dll` native runtime (`700 KB–1.1 MB` exe, zero Python/PyTorch, `38.45M tok/s` BPE, `92.05 / 86.08 @ 128K` Qwen4). |
| **[`training/`](training/)** | `FlashFactor v3` (Monarch tensor-core manifolds, 3D batched Polar Express, Cross-Layer Spectral Bridges). See [`training/README.md`](training/README.md). |
| **[`docs/EXPERIMENTS_INDEX.md`](docs/EXPERIMENTS_INDEX.md)** | Complete indexed catalog of all **50 reproducible experiment reports** in [`experiments/`](experiments/). |

---

## Detailed Benchmarks (RTX 3060 12 GB, `sm_86`)

<details>
<summary><strong>Track 2 — LiquidAI/LFM3-1.7B Full Progression (6.6 → 710.0 tok/s, 107.6× BF16)</strong></summary>

Measured on **NVIDIA GeForce RTX 3060 (12 GB, `217 GB/s` measured WDDM GDDR6 ceiling)**, `PyTorch 2.6.0+cu124`, `128` decode tokens:

| Engine / Mode (`B = 1`) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Accuracy / Fidelity | vs HF Eager | vs Fast Llama W4A16 |
|---|---:|---:|---:|---|---:|---:|
| HF Eager `LiquidAI/LFM3-1.7B` (BF16) | 6.6 | 151.11 | 3,311.4 | `cos=1.0000` (100%) | 1.0× | 0.04× |
| Fast Base Llama-1.7B (W4A16 CUDAGraph) | 164.0 | 6.10 | 1,394.4 | — | 24.8× | 1.00× |
| Wave 5 + Exp 1/5: `alien_w4a16` (`U=16`, Dense W4A16) | 240.7–261.7 | 3.82–4.16 | 1,753.2 | `cos=0.9646` (**96.5%**) | 36.5–39.7× | 1.47–1.60× |
| Wave 6B + Exp 1/5: `alien_v6_w4a8_spec` (Code, `W2 __dp4a` `M=5`) | **289.3–301.3** | 3.32–3.46 | **1,723.8** | **`EXACT=True`** (**96.5%**) | 43.8–45.7× | 1.76–1.84× |
| Exp 4 + 5: `alien_v8_bitplane_lop3` (All 24L BitPlane-Exact `W1`) | **370.1** *(idle)* | **2.70** | 2,003.6 | **`cos=0.9411` (94.1%)** | **56.1×** | **2.26×** |
| **Exp 9: `rust_polyinfer.exe` (Pure Rust + `nvcuda.dll`, `U=16`)** | **`410.2`** | **`2.44`** | **`1,388` wt** | **`cos=0.9411` (`+11.7%` vs Py)** | **`62.2×`** | **`2.50×`** |
| **Exp 10 + Round 23: `rust_polyinfer.exe --suffix-m5` (Code-Edit Spec)** | **`689–710.0`** QSort (`401–677` Hash, `374–507` JSON, `349–561` Fib) | **`1.41–2.67`** | **`1,388` wt** | **`v_tau=2.83–4.88`, `alpha=46–97%`**, deterministic 0-`atomicAdd` FFN | **`56.7–107.6×`** | **`2.28–4.33×`** |
| **Exp 11: `alien_v8` + GQA-4 Split-KV (`128K` Exact, Non-Spec)** | `97.54` @ `128K` (`155.9` @ `64K`, `213.4` @ `32K`) | `10.25` @ `128K` | `2,661` alloc | `cos=1.0000000` (`8.62×` vs `11.32`) | `14.8×` @ `128K` | — |
| **Exp 12A: `uint4`+`__dp4a` Exact Full-Scan (`128K`, Non-Spec)** | **`192.37`** Rust / **`190.72`** Py @ `128K` (`0` page skip) | **`5.20`** @ `128K` | **`2,661` alloc** | **`cos=1.0000000`** (`255 GB/s` eff.) | **`29.1×`** @ `128K` | **`1.17×`** @ `128K` |
| **Exp 12B: 64-Tok Super-Page Quest (`128K`, Non-Spec)** | **`355.69`** Rust / **`348.62`** Py (`Q32`); **`330.12`** Rust (`Q64`) | **`2.81`** @ `128K` | **`2,683` alloc** | **`100%` needle recall**, `cos=0.9973–0.9990` | **`53.9×`** @ `128K` | **`2.17×`** @ `128K` |

*High-concurrency batched throughput (`B = 64`, Wave 1 BF16-Megakernel): **3,202.7 tok/s**.*

</details>

<details>
<summary><strong>Track 3 — Qwen4-35B-A3B MoE Full Progression (0.17 → 96.74 tok/s Decode · 1,248.8 tok/s @ 4K Prefill · 12/12 vs Strata 0.1.83)</strong></summary>

Measured on **RTX 3060 12 GB + i5-11400F + `15.88 GB` RAM** (`UD-IQ2_S` + `10.73 GB` SSD Engram):

| Engine / Wave (`B = 1`) | Real Prose | Real Code | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | `ctx = 128K` | VRAM / RAM | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Wave 1 (Naive Zero-Copy PCIe) | `0.17` | — | `0.43` | `1.14` | *(OOM)* | *(OOM)* | `9.37 / 3.71 GB` | `EXACT=True` |
| Wave 2D Exact (23-Graph `CUDAGraph` + `Q5_K`) | `24.25` | `3.58` | `23.87` | `21.34` | *(OOM)* | *(OOM)* | `9.00 / 4.09 GB` | **`EXACT=True`** |
| Wave 9A (`100%` Exact `K=8`, Exact Native, `Q5_K`) | `34.43` | `35.04` | `39.00` | `41.72` | `42.10` | **`42.59`** | `9.47 / 3.75 GB` | **`cos=1.0000000`** |
| Wave 11D Gold (`-680` Fusions + 8-Dom Zipf, `Q5_K`) | `47.07` | `46.36` | `55.00` | `50.03` | `49.56` | **`50.74`** | `9.52 / 3.63 GB` | **100% Flawless** |
| Wave 14 (`172/256` VRAM, 2-Graph, `Q5_K` / `C2F`) | `64.77` / `70.87` | `48.48` / `55.24` | `67.87` / `74.71` | `68.51` / `69.55` | `65.91` / `69.97` | **`67.29` / `70.12`** | `9.69 / 3.50 GB` | **`cos=1.0000`** |
| Wave 18 v2 (`W2_G128 v2` `3.28×`, `194/256` VRAM) | `70.65` / `57.11` | `53.88` / `52.76` | `75.27` / `84.21` | `76.17` / `82.32` | `75.04` / `82.73` | **`75.32` / `83.07`** | `9.57 / 2.59 GB` | **100% Flawless** |
| Wave 23 (`0-ULP` Split-Reduce, `Q5_K` / `C2F`) | `69.98` / `68.24` | `75.77` / `53.98` | `75.92` / `90.50` | `75.94` / `87.69` | `77.83` / `82.61` | **`80.97` / `81.91`** | `9.58 / 2.59 GB` | **100% Flawless** |
| **Wave 25 (`24.58 s` Direct I/O + `W2 v3` + `208/256` VRAM)** | **`78.08`** (`C2F`) / `69.76` | **`76.84`** (`C2F`) / `71.82` | `79.01` | `76.43` | — | **`75.78`** | **`9.54 / 2.00 GB`** | **`cos=1.0` (`213.8 GB/s`)** |
| **Pure Rust R4 (`qwen4.rs`, 8T `OVERLAPPED` PLE, `PLE_SSD=ON`)** | `30.12` *(w/ BG)* | **`68.60`** | **`92.05`** | **`84.60`** | **`85.08`** | **`86.08`** | `9.90 / 2.58 GB` | **0-Crate Rust + `38.45M tok/s` BPE** |
| **Wave 24 R2 (`All-256-W2 blk.40` MTP, Exact `Q5_K` verify)** | **`78.45`** (`K=2`) | **`96.74`** (`K=3`) / **`87.99`** (`Q5_K`) | **`80.45`** | `78.67` | **`80.82`** | **`79.57`** | **`9.68–9.72 / 2.33 GB`** | **`α=79.0%`, `τ=3.37`, `cos=1.0`** |

**Prefill, Prefix Cache & Same-Machine Head-to-Head vs `Strata q4_lite 0.1.83` ([Full Exp 20 Report](experiments/qwen4_exp20_ult_vs_strata_total_victory.md)):**
- **Chunked Tensor-Core Prefill (`qwen4_chunked_prefill.py`):** **`131.8 tok/s`** (`prose.tok`, `0.266 s` TTFT = **`33–135×` Strata**), **`767.2 tok/s`** (`pp512`, **`45.3×` Strata**), **`1,248.8 tok/s`** (`pp4096`, **`1.60×` Strata** `782.4 tok/s`), **`1,121.5 tok/s`** (`pp16384`) in `9.95 GiB` peak VRAM (`top1_match = True`).
- **Multi-Turn Prefix Cache (`qwen4_prefix_cache.py`):** **`0.372 s` Exact (`cos=1.000000`) / `0.343 s` Adaptive-K** TTFT on `4,096` hit + `64` new (`12–13 ms` restore, `57.22 MiB` snap — **`1.34–1.46×` Strata's `~0.50 s`**).
- **Resources & Startup:** **`24.58 s`** cold load+capture (vs `25–42 s` Strata), **`208/256` (`81.25%`)** experts in **`9.54 GiB` VRAM + `2.00 GiB` RAM** (vs Strata `114–133/256` in `11.0 GiB` VRAM + `6.47 GiB` RAM).

</details>

<details>
<summary><strong>Track 4 — Nanbeige4.3-3B Looped Transformer Full Progression (3.90 @ 8K → 278.65 / 250.47 @ 128K)</strong></summary>

Measured on **RTX 3060 12 GB** (`22L × 2 = 44` Logical Layers, `131,072` context 100% resident in `8.39–9.16 GiB` VRAM):

| Engine / Wave (`B = 1`) | Short (`Prose/Code`) | `ctx = 512` | `ctx = 64K` | `ctx = 128K` | VRAM | Key Tech |
|---|---:|---:|---:|---:|---:|---|
| Wave 0 (Official HF Eager BF16) | `10.05–11.82` | `12.56` | *(OOM @ 16K)* | *(OOM)* | `7.85–9.17 GB` | Gold BF16 |
| Wave 1 (`Q4_1` `__dp4a` + `128K` INT4 KV + `U=16`) | `61.94–63.06` | `61.32` | `53.27` | **`52.45`** | `8.893 GiB` | `cos=0.916–0.956` |
| Wave 5A Pure Rust (`rust_polyinfer.exe`, Non-Spec) | **`79.10`** | **`75.44`** | **`71.25`** | **`72.17`** | `9.415 GiB` | Zero Python/PyTorch |
| Wave 8 (`DFlash2` + `4.69×` INT8 TC `M=8` Attn) | `237.68` *(Code)* | `96.85` | `87.70` | **`220.18`** *(Code)* | `9.163 GiB` | Pure `Q4_1` Attn/LM |
| **Wave 15/16 (`1.30×` O_proj + 2-Slice BPE Shortlist)** | **`278.65`** *(Code)* | **`278.65`** | — | **`250.47`** *(Code)* | **`9.109 GiB`** | **`100% EXACT=True`** |
| **Wave 21–22 (`2.39×` Fused Top-16 Shortlist, Py & Rust)** | **`126.25` Chat / `178.77` Hash** | **`22.68 ms/c`** | `24.69 ms/c` | **`24.25 ms/c`** *(Py)* | **`9.109 GiB`** | **`100% EXACT=True`** |

</details>

<details>
<summary><strong>Track 1 — FlashFactor v3 Training Benchmarks</strong></summary>

- **Microbenchmark (`SwiGLU-MLP-4096`, `4096 → 11008 → 4096`)**: Up to **5.43× faster** and **73.8% less VRAM** than dense BF16.
- **122.6M-Param Llama-Style LM**: `FF-v3-Monarch-Adam` hits **19,651 tok/s** (`1.48×` faster than Dense) and `FF-v3-Monarch-Polar` reaches **1.2669** final loss vs Dense **1.5442** (**4.4×+** faster time-to-quality).

</details>

---

<div align="center">
  <sub>Full archive of all 50 experiment reports in <a href="docs/EXPERIMENTS_INDEX.md"><code>docs/EXPERIMENTS_INDEX.md</code></a> · Overnight 23-round R&amp;D log in <a href="experiments/OVERNIGHT_LOG.md"><code>experiments/OVERNIGHT_LOG.md</code></a></sub>
</div>
