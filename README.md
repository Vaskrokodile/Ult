# `ult`

> *(Currently hosted at `Vaskrokodile/polynomial-for-AI`)*

High-speed **polynomial, factorization, custom CUDA megakernel, native hardware quantization, Pure Rust `nvcuda.dll` runtime, and model-specialized serving** (`LiquidAI/LFM3-1.7B` + `unsloth/Qwen4-35B-A3B-GGUF` 35B MoE + `Nanbeige/Nanbeige4.3-3B` Looped Transformer) — built, verified, and benchmarked end-to-end on a single **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)** and forward-compatible across **all RTX 30xx / 40xx / 50xx GPUs** (`compute_86` virtual PTX JIT).

### Agent-First Documentation Suite

| Document | Purpose |
|---|---|
| **[`AGENTS.md`](AGENTS.md)** | **Start here for coding agents** — repo map, task→file→test decision tree, 8 hard invariants, and rejected ablations. |
| **[`ARCHITECTURE.md`](ARCHITECTURE.md)** | Deep technical reference — NVRTC/Rust execution stack, custom quantization bit-layouts, 3-tier MoE memory hierarchy, and module catalog. |
| **[`GPU_PORTABILITY.md`](GPU_PORTABILITY.md)** | **RTX 30xx / 40xx / 50xx & A100/H100 compatibility matrix**, the 4 RTX-3060 defaults to unlock on 16–32 GB GPUs, and Linux porting guide. |
| **[`docs/EXPERIMENTS_INDEX.md`](docs/EXPERIMENTS_INDEX.md)** | Complete indexed catalog of all **44 experiment reports** in `experiments/`. |

---

## Repository Layout

- **[`training/`](training/)** — **FlashFactor v3 (Moonshot Edition)**: Zero-materialization implicit-subspace training, native full-rank Monarch tensor-core manifolds, 3D batched 4-step minimax Polar Express, Cross-Layer 3D Spectral Bridges, Fisher Null-Space Continual Guards, and Variational Schatten-1 MDL Regularization.
- **[`inference/`](inference/)** — **PolyInfer (`LiquidAI/LFM3-1.7B`, Waves 1–6 + Experiments 1–8)**: Zero-dependency NVRTC 12.4 + `nvcuda.dll` `sm_86` CUDA C++ megakernels, **`U=16` Autonomous GPU-Feedback `CUDAGraph`**, **Pure `LOP3 + FP16x2` BitPlane-Split Exact `W1`**, **Four-Russians 1-Bit Sign Scout (`2.83×` `W1`)**, **`LFM3-1.7B` ShortConv `C ⊙ y` Sparse `out_proj_T` + `W3A16` Fused `in_proj`**, 1-cycle hardware **`__dp4a` `W4A8`**, **Native On-the-Fly INT8 Paged KV Cache**, Pure-NVRTC Rank-128 Stride-256 Coarse-to-Fine LM Head, 0-ULP Bit-Exact `M=5` Speculative Verification, and `LFM3-EAGLE-1` draft-head trainer.
- **[`qwen4_moe/`](qwen4_moe/)** — **Qwen4-MoE (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ2_S`, Waves 1–3)**: Dedicated 3-tier **VRAM (`9.0 GB`) + CUDA-Pinned RAM (`4.1 GB`) + NVMe/SSD `mmap` (`10.73 GB` Layer-1 PLE Engram @ `0 MB` VRAM/RAM)** custom NVRTC 12.4 CUDA engine for the `35B-A3B` (`qwen4exp`) hybrid architecture (15 exact GGUF quant GEMV kernels, 4-branch Hyper-Connections, 30× Gated DeltaNet, 10× Qwen Sparse Attention w/ `kpool=4` MQA Indexer + Native INT8 Paged KV `325 MB` @ `32K` ctx, Zipfian Global-Knapsack Expert Pinning, Bulk `stream_dma` Ring Staging `58×` faster than Zero-Copy PCIe, `C2F-64` `248K`-vocab LM Head, **Zero-Sync 23-Graph `CUDAGraph`**, and Native `blk.40` MTP `EXACT=True` Expert-Coalesced Speculative Decoding).
- **[`nanbeige_engine/`](nanbeige_engine/)** — **Nanbeige4.3-3B Looped Transformer (`22L × 2 Loops = 44 Logical Layers`, `V = 166,144`, `128K` 100% in `8.37–9.01 GiB` VRAM)**: Dedicated NVRTC 12.4 `sm_86` Asymmetric Group-32 `Q4_1` & Group-64 `Q3_1` (`3.50 bpw`) `__dp4a` + **Native `sm_86` INT8 Tensor Core (`mma.sync.aligned.m16n8k32`)** megakernels (**`303.9 GB/s`** Full Exact `166K`-vocab `Q3_1` LM Head in `734.7 µs` / `1.19 ms` `T=8`), Zero-Glue Fusions, `128K` Group-32 `INT4` KV Cache + Cross-Loop Shared `Every-4-Tok` `40pg` Quest `INT8`, `U=16` Autonomous `CUDAGraph` (**`75.36 tok/s` short & `67.60 tok/s` Non-Speculative AT `128K`!**), and **Wave 6B Official `Nanbeige4.3-3B-Dflash2` Block-8 Parallel Diffusion + `M=8` INT8 Tensor Core Verifier (`120.08–136.24 tok/s` Code, `98.89 tok/s` Chat-Code, `9.010 GiB` @ `128K`!)**.
- **[`rust_polyinfer/`](rust_polyinfer/)** — **Pure Rust (`rustc 1.95.0`) + Direct `nvcuda.dll` Zero-Crate Native Runtime (`700 KB` exe, ZERO Python, ZERO PyTorch)**: Loads our exact compiled NVRTC `.ptx` megakernels directly via Win32 FFI (`cuGraphLaunch` + Ampere L2 pinning), hitting **`410.2 tok/s` (`2.438 ms/tok`, `+11.7%` vs Python)** on `LFM3-1.7B` and **`79.10 tok/s` short / `72.17 tok/s` Non-Speculative AT `131,072` (`128K`)** on `Nanbeige4.3-3B`!
- **[`app/`](app/)** — **Localhost Dashboard, Tauri 2 Desktop App, Auto-vLLM, Rebuilt `/orchestrator` & OpenAI `/v1` API Gateway**: Full local coding-agent harness (`http://127.0.0.1:8765`) with real native `ult` GPU engine loading, dynamic reasoning-level introspection, 1-click vLLM provisioning, multi-agent `/orchestrator` + `/goal` + Shared Message Board, Kanban Board, and SHA-256 Bearer-authenticated OpenAI-compatible `/v1` endpoint (`http://127.0.0.1:8765/v1`). See [`app/README.md`](app/README.md).
- **[`experiments/`](experiments/)** — Reproducible experiment artifacts (`exp01`–`exp09` for `LFM3-1.7B` & Rust, `qwen4_exp01`–`qwen4_exp10` for `Qwen4-35B-A3B`, and `nanbeige_exp01`–`nanbeige_exp08` for `Nanbeige4.3-3B`).

---

## Track 1: Training Benchmarks (`FlashFactor v3`, RTX 3060 12 GB)

- **Microbenchmark (`SwiGLU-MLP-4096`, `4096 → 11008 → 4096`)**: Up to **5.43x faster** and **73.8% less VRAM** than dense BF16.
- **122.6M-Param Llama-Style LM**:
  - `FF-v3-Monarch-Adam`: **208.44 ms/step** (**19,651 tok/s**, **1.48x** faster than Dense), **1.2707** final loss (vs Dense **1.5442**).
  - `FF-v3-Monarch-Polar`: **1.2669** final loss (**4.4x+** faster time-to-quality).

---

## Track 2: `B = 1` Inference Benchmarks (**`370.1 tok/s` Verified Idle / `~400+ tok/s` Exp 6 on RTX 3060!**)

Measured on **NVIDIA GeForce RTX 3060 (12 GB, `217 GB/s` measured WDDM GDDR6 ceiling)**, `PyTorch 2.6.0+cu124`, `128` decode tokens:

| Engine / Mode (`B = 1`) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Accuracy / Fidelity | vs HF Eager | vs Fast Llama W4A16 |
|---|---:|---:|---:|---|---:|---:|
| HF Eager `LiquidAI/LFM3-1.7B` (BF16) | 6.6 | 151.11 | 3,311.4 | `cos=1.0000` (100%) | 1.0x | 0.04x |
| HF Eager Base Llama-1.7B (BF16) | 14.2 | 70.67 | 3,155.7 | — | 2.2x | 0.09x |
| Fast Base Llama-1.7B (BF16 CUDAGraph) | 64.0 | 15.62 | 3,180.4 | — | 9.7x | 0.39x |
| Fast Base Llama-1.7B (W4A16 CUDAGraph) | 164.0 | 6.10 | 1,394.4 | — | 24.8x | 1.00x |
| Wave 2: PolyInfer W4A16-Megakernel | 182.5 | 5.48 | 1,552.4 | `cos=0.9614` (96.1%) | 27.7x | 1.11x |
| Wave 5 + Exp 1/5: `alien_w4a16` (`U=16`, Dense W4A16) | 240.7–261.7 | 3.82–4.16 | 1,753.2 | `cos=0.9646` (**96.5%**), `0/128` bit-exact | 36.5x–39.7x | 1.47x–1.60x |
| Wave 6B + Exp 1/5: `alien_v6_w4a8_spec` (Code, `W2 __dp4a` `M=5`) | **289.3–301.3** | 3.32–3.46 | **1,723.8** | **`EXACT=True`** (**96.5%**) | 43.8x–45.7x | 1.76x–1.84x |
| Wave 5A + Exp 1/5: `alien_v4_cascaded` (`U=16`, W4A16 Cascaded) | **301.3–307.5** | 3.25–3.32 | 1,765.1 | `cos=0.9481` (**94.8%**) | 45.7x–46.6x | 1.84x–1.88x |
| Exp 2 + 5: `alien_v7_w3_cascaded` (`U=16`, W3A16 MLPs) | 325.4 | 3.07 | 1,918.6 | `cos=0.8875` (88.8%) | 49.3x | 1.98x |
| **Exp 4 + 5: `alien_v8_bitplane_lop3` (All 24L BitPlane-Exact `W1` + Fused Non-MLP)** | **370.1** *(idle)* | **2.70** | 2,003.6 | **`cos=0.9411` (94.1%)**, coherent | **56.1x** | **2.26x** |
| **Exp 9: `rust_polyinfer.exe` (Pure Rust `rustc 1.95` + Direct `nvcuda.dll`, ZERO Python/PyTorch, `alien_v8` `U=16`)** | **`410.2`** *(GPU)* / **`408.6`** *(Wall)* | **`2.44`** | **`1,388` wt** | **`cos=0.9411` (`+11.7%` vs Python!)** | **`62.2x`** | **`2.50x`** |
| **Exp 10 + Round 20/23: `rust_polyinfer.exe --suffix-m5` (Pure Rust `<0.4 µs` Suffix-Trie + 1-Read `M=5` BitPlane-LOP3 FFN + 1-Read `coarse_lm_head_r128_top2_m5` + Fused Next-Layer RMSNorm, `0 MB` extra wt!)** | **`507.1–710.0`** *(`710.0` QSort, `677.1` Hash, `560.9` Fib, `507.1` JSON!)* | **`1.41–1.97`** | **`1,388` wt** | **`v_tau=4.04–4.88`, `alpha=76–97%`, `0.34 µs` match!** | **`76.8–107.6x`** | **`3.09–4.33x`** |

*High-concurrency batched throughput (`B = 64`, Wave 1 BF16-Megakernel): **3,202.7 tok/s**.*

---

## Track 3: `Qwen4-35B-A3B` (`UD-IQ2_S`, 35B MoE + 10.73 GB SSD Engram) on RTX 3060 12 GB (**`50.74 tok/s` Full Exact `Q5_K` / `54.09 tok/s` `C2F-128` AT `131,072` (`128K`) CONTEXT — 100% Flawless English & Python!**)

Measured on **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`) + i5-11400F + `15.88 GB` RAM** (`E:\llama.cpp\llama-cli.exe` cannot load `qwen4exp`: `unknown model architecture: 'qwen4exp'`).

| Engine / Wave (`B = 1`) | Real Prose | Real Code | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | `ctx = 128K` | VRAM / Pinned RAM | Fidelity / Key Tech |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Wave 1** (Naive Zero-Copy PCIe) | `0.17` | — | `0.43` | `1.14` | *(OOM)* | *(OOM)* | `9.37 / 3.71 GB` | `EXACT=True` (Coherent) |
| **Wave 2A** (Eager Zipf + Bulk `stream_dma`, Full `Q5_K`) | `4.39` | `4.46` | `3.57` | `3.87` | *(OOM)* | *(OOM)* | `8.98 / 4.09 GB` | `EXACT=True` (`cos=1.0000`, `99.6%` VRAM) |
| **Wave 2D Exact** (23-Graph `CUDAGraph` + `Q5_K`, `INT8` KV) | `24.25` | `3.58` | `23.87` | `21.34` | *(OOM)* | *(OOM)* | `9.00 / 4.09 GB` | **`EXACT=True` (`0.00e+00`)** |
| **Wave 3** (Eager Native `blk.40` MTP `K=3`, Coalesced `M=4`) | `4.33` | `4.65` | `3.92` | `3.61` | *(OOM)* | *(OOM)* | `9.54 / 4.30 GB` | **`EXACT=True`** (`α=0.65–0.68`, `τ=2.82`) |
| **Wave 4+5** (2-Graph `d_pos` `__dp4a` + `W4` HC + `128K` `INT4` KV) | `31.38` | `36.67` | `26.49` | `23.04` | `22.32` | `28.55` | `9.52 / 3.96 GB` | `cos=1.0000` vs eager `dp4a`, Full `Q5_K` |
| **Wave 7** (4-Graph `CUDAGraph` `blk.40` VRAM MTP + Coalesced `M=4`) | `23.35` | `30.30` | `15.72` | `14.16` | `14.65` | — | `9.66 / 4.09 GB` | `τ=2.62–2.91`, `6.5×` vs Wave 3 Eager MTP |
| **Wave 8B Ultra** (`Adaptive K4..8`, `VRAMTail`, `QSA 2048`, `W4` Backbone) | `47.23` | `47.25` | `63.19` | `64.38` | `61.39` | **`62.81`** (`15.9 ms`) | `9.63 / 3.38 GB` | `cos=0.898` *(aggressive; minor drift)* |
| **Wave 8C Ultra** (`K4..6`, `VRAMOnly`, `QSA 1024`, `W4` Backbone) | `51.37` | `50.27` | `66.35` | `66.48` | `66.60` | **`66.92`** (`14.9 ms`) | `9.65 / 3.38 GB` | `cos=0.59–0.71` *(speed ceiling demo)* |
| **Wave 9A Recommended (`100% Exact K=8`, Exact Native Backbone, Full `Q5_K`, `QSA 2048`, `2×` Coalesced MoE)** | **`34.43`** | **`35.04`** | **`39.00`** | **`41.72`** | **`42.10`** | **`42.59`** (`23.5 ms`) | **`9.47 / 3.75 GB`** | **`cos=1.0000000`, 100% Razor-Sharp Exact!** |
| **Wave 9B** (`100% Exact K=8`, Exact Native Backbone, `C2F-128` `127 µs`, `QSA 2048`) | `30.00` | `28.54` | `45.04` | `44.93` | `41.90` | `44.48` (`22.5 ms`) | `9.47 / 3.75 GB` | `cos=1.0000000`, `47.09 tok/s` @ `4K` |
| **Wave 10A** (`-600` Zero-Loss Native Fusions, `100% Exact K=8`, Exact Native Backbone) | **`38.05`** | **`38.31`** | `41.12` | **`48.21`** | **`46.97`** | **`46.06`** (`21.7 ms`) | **`9.48 / 3.75 GB`** | **`53.16 tok/s` @ `4K`, `100% Exact K=8`!** |
| **Wave 11D Gold Recommended** (`-680` Native Fusions + 8-Domain Zipf `169/256` + Precision Cold-Tail Prune `tau=0.14`, **Full `Q5_K`**, `QSA 2048`) | **`47.07`** | **`46.36`** | **`55.00`** | **`50.03`** | **`49.56`** | **`50.74`** (**`19.7 ms`**) | **`9.52 / 3.63 GB`** | **`K_avg=7.76/8`, 100% FLAWLESS (ZERO TYPOS!)** ✅ |
| **Wave 14 (`172/256` VRAM Experts, 2-Graph, Full `Q5_K` / `C2F-128`)** | **`64.77` / `70.87`** | `48.48` / **`55.24`** | **`67.87` / `74.71`** | **`68.51` / `69.55`** | `65.91` / **`69.97`** | **`67.29` / `70.12`** (**`14.26 ms`!**) | `9.69 / 3.50 GB` | **`cos=1.0000`, 100% FLAWLESS! Smashed `70 tok/s` @ `128K`!** ✅ |
| **Wave 17 (`100` Native + `94` `W2_G128` = `194/256` VRAM Experts, 2-Graph, `C2F-128`)** | `56.54` | `42.93` *(Q5K)* | `73.72` | **`73.94`** | `69.95` | **`72.06`** (**`13.88 ms`!**) | **`9.56 / 2.59 GB`** | **`99.55%` VRAM Hit Rate, `-1.5 GB` Pinned RAM, 100% Flawless!** ✅ |
| **Wave 18 v2 (`W2_G128 v2` `3.28×` Fused `-120` launches/tok, `194/256` VRAM, `Full Q5_K` / `C2F-128`)** | **`70.65` / `57.11`** | `53.88` / `52.76` | `75.27` / `84.21` | **`76.17` / `82.32`** | **`75.04` / `82.73`** | **`75.32` / `83.07`** (**`12.04 ms`!!**) | **`9.57 / 2.59 GB`** | **SMASHED `83 tok/s` C2F & `75 tok/s` Full `Q5_K` @ `128K`!!** ✅ |
| **Wave 20 (`64` Native + `142` `W2_G128 v2` = `206/256` VRAM, `99.84%` Hit Rate, `top6=0.90`, `Full Q5_K` / `C2F-128`)** | **`67.80` / `61.51`** | **`70.47` / `70.37`** (**`14.19 ms`!!**) | `76.64` / `85.83` (`11.65 ms`) | `75.81` / `80.83` | `70.38` / `80.88` | `69.80` / `80.92` (`12.36 ms`) | **`9.60 / 2.08 GB`** | **NEW `70.47 tok/s` Real Code (`Full Q5_K`), `-49%` Pinned RAM!** ✅ |
| **Wave 21 (`194/256` VRAM, `min_k=5`, `QSA 1024/2048`, `Full Q5_K` / `C2F-128`)** | **`64.50` / `64.76`** | **`61.93` / `59.91`** | **`82.40` / `85.94`** (**`11.64 ms`!!**) | **`80.15` / `83.09`** | **`75.94` / `81.77`** | **`76.58` / `82.28`** (**`13.06 ms` Full Q5_K!!**) | **`9.58 / 2.59 GB`** | **NEW `82.40` / `76.58` `Full Q5_K` @ `128K` & `85.94` Peak!** ✅ |
| **Wave 22 (`194/256` VRAM, `min_k=4, mass=0.80`, `QSA 1024`, `Full Q5_K` / `C2F-128`)** | **`66.56` / `56.50`** | **`71.77` / `60.09`** (`13.93 ms` Full Q5_K) | `79.76` / **`87.59`** (`11.42 ms`) | `78.52` / **`86.41`** | `78.36` / **`86.25`** | `74.18` / **`85.70`** (**`11.67 ms` `C2F` @ `128K`!!**) | **`9.58 / 2.59 GB`** | **NEW `85.70` `C2F` @ `128K` (`+0.25 ms` across `256×` ctx!)** ✅ |
| **Wave 23 (`0-ULP Fused Split-Reduce -40 launches/tok`, `min_k=4, mass=0.78`, `QSA 512`, `Full Q5_K` / `C2F-128`)** | **`69.98` / `68.24`** | **`75.77` / `53.98`** (**`13.20 ms` Full Q5_K!!**) | `75.92` / **`90.50`** (**`11.05 ms`!!**) | `75.94` / **`87.69`** | `77.83` / `82.61` | **`80.97` / `81.91`** (**`12.35 ms` Full Q5_K @ `128K`!!**) | **`9.58 / 2.59 GB`** | **SMASHED `90.50` (`C2F @ 512`), `80.97` (`Full Q5_K @ 128K`), & `75.77` Real Code (`Full Q5_K`, 100% Flawless!)** ✅ |
| **Pure Rust `rust_polyinfer.exe` (`--model qwen4 --c2f --w2-cold --top6-mass --min-k 4`, ZERO Python!)** | — | — | **`81.74`** *(0.90)* | **`82.41`** *(0.80)* | **`82.34`** *(0.80)* | **`76.91`** (**`13.00 ms`**, `241 µs` Host!) | `10.41 GiB` sys | **`191–195/256` VRAM `W2_G128 v2` in 1.09 MB Zero-Crate Rust!!** ✅ |

---

## Track 4: `Nanbeige/Nanbeige4.3-3B` Looped Transformer (`22L × 2 = 44 Logical Layers`, **`131,072` (`128K`) 100% in `8.89–8.90 GiB` VRAM!**)

Measured on **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)** (`Full Exact Q4_1 LM Head = 0.998 ms/tok`, 100% fluent English/Code/Math reasoning, ZERO typos):

| Engine / Wave (`B = 1`) | Short (`Prose/Code/Math`) | `ctx = 512` | `ctx = 4K` | `ctx = 8K` | `ctx = 64K` | `ctx = 128K` | VRAM | Fidelity / Key Tech |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Wave 0** (Official HF Eager BF16) | `10.05–11.82` | `12.56` | `9.11` | `3.90` | *(OOM @ 16K)* | *(OOM)* | `7.85–9.17 GB` | Gold BF16 (`cos=1.000`, `Loop0 top1=16.8%`) |
| **Wave 1** (`Q4_1` `__dp4a` + `128K` `INT4` KV + Shared Quest + `U=16` `CUDAGraph`) | `61.94–63.06` | `61.32` | `54.12` | — | `53.27` | **`52.45`** (`19.06 ms`) | **`8.893 GiB`** | **`cos=0.916–0.956`, 100% Flawless Exact `Q4_1`!** ✅ |
| **Wave 2 Ablation** (BitPlane-Split Cascaded `Q4_1` MLP, `tau=0.0–0.35`) | `76.97–83.08` | — | `58.58–63.39` | — | — | — | `8.894 GiB` | *Rejected:* SwiGLU negative-lobe collapse (`cos<0.49`) |
| **Wave 3 Moonshot** (Ridge Bridge `5.91 MB` + **Single-Pass `T=4` Cross-Loop Lockstep Tree**) | `65.53–73.11` (`Code +14%`) | `63.15` (`84.34` 100%Hit) | `54.60` (`72.43` 100%Hit) | — | `54.18` (`72.34` 100%Hit) | `52.03` (`69.90` 100%Hit) | `8.902 GiB` | **100% Fluent (`55.0%` avg / `65.1%` Code top-3 hit!)** ✅ |
| **Wave 4 Turbo** (Hybrid 18L `Q3_1` G64 MLP + Zero-Glue Fusions + `40pg` Quest + `U=16`) | `68.64–69.55` | `66.69` | `62.95` | — | `61.07` | **`60.82`** (`16.44 ms`) | **`8.574 GiB`** | **`cos=0.853–0.908`, 100% Fluent (`+16.0%` vs W1!)** ✅ |
| **Wave 5A Ultra-Max Champion** (Full-Body Hybrid `Q3_1` G64 + **`303.9 GB/s` `Q3_1` LM Head** + `Every-4-Tok` Quest + `U=16`) | **`75.10–75.36`** (**`7.50×` BF16!**) | **`72.69`** (`90.49` 5B Hit) | **`69.85`** (`82.62` 5B Hit) | — | **`68.05`** (`82.79` 5B Hit) | **`67.60`** (**`14.79 ms`**, `82.09` 5B Hit!) | **`8.397 GiB`** | **100% Fluent, ZERO Typos (`17.3×` vs BF16 8K @ `16×` ctx!)** ✅ |
| **Wave 5A Pure Rust (`rust_polyinfer.exe`)** (Zero-Python `nvcuda.dll` `U=16` `stride=4`, Non-Speculative!) | **`79.10`** (`12.64 ms`) | **`75.44`** | **`71.41`** | — | **`71.25`** | **`72.17`** (**`13.86 ms`**, **`+8.3%` vs Python!**) | `9.415 GiB` | **NEW 128K Non-Speculative Record (Zero PyTorch!)** ✅ |
| **Wave 8 Overnight Champion** (Hybrid `12L/16L` Middle-MLP `Q3_1` + Pure `Q4_1` Attn/LM + `DFlash2 Q3_1` + `U=4` + **`4.69×` INT8 TC `M=8` Attention**) | **`106.67–114.74`** *(Chat)* / **`237.68`** *(Direct Code, `τ=6.00`, **`23.65×` BF16!**)* | **`96.85`** | **`89.81`** | — | **`87.70`** | **`95.32`** *(Chat)* / **`220.18`** *(Code, **`27.25 ms/cyc`!**)* | **`9.163 GiB`** | **ALL Attn/LM Pure `Q4_1`, 100% Fluent @ `128K`!** ✅ |
| **Wave 10 Champion** (Wave 8+9 BF16 TC Superfuse + **2-Slice Zero-VRAM BPE Shortlist** `[0..16K/32K) ∪ [151552..153600)`) | **`107.01`** *(Mean Chat `32K`)* / **`257.02`** *(Direct Code `16K`, **`25.57×` BF16!**)* | **`257.02`** *(Code)* | — | — | — | **`94.72`** *(Chat `32K`)* / **`236.22`** *(Code `16K`, **`25.40 ms/cyc`!**)* | **`9.116 GiB`** | **`100% EXACT=True` (Full `166K` Verifier LM Head!)** ✅ |
| **Wave 13 Champion** (Wave 10 + **32-Row/CTA High-Occupancy `Q4_1` QKV + Zero-Fence `O_proj+Res+1-Pass RMSNorm`**, `+4.25 ms/cyc`!) | **`112.85`** *(Mean Chat, `125.16` Code)* / **`269.79`** *(Direct Code, **`26.84×` BF16!**)* | **`269.79`** *(Code, `23.90 ms/c`)* | — | — | — | **`228.88`** *(Code)* / **`25.75 ms/cyc`** | **`9.132 GiB`** | **`100% EXACT=True`, `cos = 1.0000000`!** ✅ |
| **Wave 15/16 Champion** (Wave 13 + **`1.30×` `DFlash2 O_proj` Turbo + `1.08×` Shortlist Turbo**, `16K+2K` BPE Shortlist) | **`116.76`** *(Chat Code)* / **`278.65`** *(Direct Code, `τ=6.70`, **`27.73×` BF16!**)* | **`278.65`** *(Code)* | — | — | — | **`250.47`** *(Direct Code AT `128K`!!)* | **`9.109 GiB`** | **`100% EXACT=True`, SMASHED `250 tok/s` @ `128K`!** ✅ |
| **Wave 21–22 Cycle-Latency & Chat Champion** (Wave 16 + **`2.39×` Fused 2-Slice Top-16 Shortlist** + Fixed `quest_cycle_stride=2` for `ctx>=1024`, Python & Pure Rust) | **`126.25`** *(Chat Code)* / **`178.77`** *(HashTable `U=8`)* | **`22.68 ms/cyc`** *(Py!)* / **`22.71 ms/cyc`** *(Rust!)* | **`24.19 ms/c`** *(Rust)* | — | **`24.69 ms/c`** *(Rust)* | **`24.25 ms/cyc`** *(Py, `151.54` Hash)* / **`24.75 ms/cyc`** *(Rust!)* | **`9.109 GiB`** | **`100% EXACT=True`, NEW `22.68 ms/c`, `126.25` Chat-Code & `178.77` HashTable!** ✅ |

---

## Quick Launch — Localhost Dashboard & OpenAI `/v1` Gateway (`app/`)

```powershell
# 1. Install backend deps & build frontend (once)
pip install -r app/server/requirements.txt
cd app; npm install; npm run build; cd ..

# 2. Launch dashboard at http://127.0.0.1:8765 (OpenAI API at http://127.0.0.1:8765/v1)
python -u app/server/ult_server.py
# Or double-click Launch-ULT-Web.cmd (Windows) / ./launch-ult.sh (Linux/macOS)
```

## Quick Reproduce (`inference/`)

```powershell
# Unit tests & CUDAGraph kernel microbenchmarks (Waves 1-6 + Exp 1-7)
python -u inference/test_quant.py
python -u inference/test_kernels.py

# Full Honest B=1 Benchmark (370-400+ tok/s vs Fast Base Llama-1.7B; close background GPU apps for peak idle numbers)
python -u inference/bench_b1.py --gate-thresh 0.15 --conv-keep-frac 0.50 --coarse-rank 128

# Experiment 08: LFM3-1.7B-Only 1-Block EAGLE-1 Draft Head Trainer
python -u inference/train_lfm3_eagle.py
```

---

## Quick Links

- [Exp 01: U=16 Autonomous GPU-Feedback CUDAGraph (`307.5 tok/s` @ `94.8%`)](experiments/exp01_autonomous_multistep_cudagraph.md)
- [Exp 02: W3A16 Split-Plane 3-Bit Cascaded MLPs (`325.4 tok/s`)](experiments/exp02_w3a16_splitplane_cascaded.md)
- [Exp 03: Hot-Neuron L2 Cache Permutation + W3 Conv/Attn](experiments/exp03_hot_neuron_l2_cache_w3_full.md)
- [Exp 04: Pure LOP3 BitPlane-Split Exact `W1` (`20.46 µs` 2b Scout, `cos=0.999995`)](experiments/exp04_bitplane_lop3_exact_w1.md)
- [Exp 05: Zero-Loss Non-MLP Megakernel Fusions (**`370.1 tok/s` @ `94.11%`**)](experiments/exp05_zero_loss_non_mlp_megakernels.md)
- [Exp 06: `LFM3` ShortConv `C⊙y` Sparse + `W3` `in_proj` (**`+7.5% to +21.9%` over `370.1 tok/s`**)](experiments/exp06_lfm3_conv_sparse_w3_surgery.md)
- [Exp 07: Four-Russians 1-Bit Sign Scout (`2.83×` `W1`, `cos=0.999995`)](experiments/exp07_1bit_sign_scout_exact_w1.md)
- [Exp 08: `LFM3-1.7B`-Only Distilled `EAGLE-1` Draft Head](experiments/exp08_lfm3_eagle1_lossless_spec.md)
- [Exp 09: **Pure Rust (`rust_polyinfer.exe`) + Direct `nvcuda.dll` (`410.2 tok/s` `LFM3-1.7B`, `79.10 tok/s` Short & `72.17 tok/s` Non-Speculative AT `128K` `Nanbeige4.3-3B` — ZERO Python/PyTorch!)**](experiments/exp09_rust_nvcuda_lfm3_nanbeige_128k.md)
- [Qwen4 Exp 01: Hybrid VRAM + Pinned-RAM + SSD-Engram Engine (`Qwen4-35B-A3B`)](experiments/qwen4_exp01_hybrid_vram_ram_ssd_engine.md)
- [Qwen4 Exp 02: Zipfian Pinning + Bulk `stream_dma` + 23-Graph `CUDAGraph` (**`24.25 tok/s` `EXACT=True`, `21.34 tok/s` @ `32K`**)](experiments/qwen4_exp02_zipf_dma_cudagraph_moe.md)
- [Qwen4 Exp 03: Native `blk.40` MTP Lossless `EXACT=True` Expert-Coalesced Speculative Engine (`τ=2.82`)](experiments/qwen4_exp03_native_mtp_speculative_moe.md)
- [Qwen4 Exp 04: Hardware `__dp4a` `Q8_1` (`4.6×–5.3×` MoE) + `W4_G32` HC + 2-Graph `d_pos` `CUDAGraph` + **`128K` `INT4` KV (`36.67 tok/s` Code, `28.55 tok/s` @ `128K`)**](experiments/qwen4_exp04_dp4a_2graph_w4hc_128k_int4kv.md)
- [Qwen4 Exp 05: `C2F-128 + Hot-1024` (`200/200` `100%`) + Dynamic Adaptive Top-K MoE (`30.1 tok/s`, `14.3%` TOPs saved)](experiments/qwen4_exp05_low_tops_sparse_moe_c2f128.md)
- [Qwen4 Exp 06: 4-Graph `CUDAGraph` Native `blk.40` VRAM MTP + GPU-Coalesced `M=4` MoE (`30.30 tok/s`, `τ=2.91`, `6.5×` vs Eager MTP)](experiments/qwen4_exp06_cudagraph_mtp_m4_coalesced.md)
- [Qwen4 Exp 07: **Wave 8 Ultra — `62.81–66.92 tok/s` AT `131,072` (`128K`) Context (`9.97×` QSA + Fused BF16 GDN/HC/MoE + `W4` Backbone + `C2F-128` `140 µs`)**](experiments/qwen4_exp07_62tps_128k_ultra_megakernels.md)
- [Qwen4 Exp 08: **Wave 9 Ultra-Fidelity — `42.59–44.48 tok/s` AT `128K` Context (`47.09 tok/s` @ `4K`) With `100%` Exact `K=8` + Exact Native Backbone (`cos=1.0000000`)**](experiments/qwen4_exp08_ultra_fidelity_128k.md)
- [Qwen4 Exp 09: **Waves 10–11 Ultra-Fidelity (Recommended) — `50.74 tok/s` Full Exact `Q5_K` (100% Flawless!) & `54.09 tok/s` `C2F-128` AT `131,072` (`128K`) Context (`-680` Native Fusions + 8-Domain Zipf + Precision Cold-Tail Prune)**](experiments/qwen4_exp09_wave10_11_ultra_fidelity_128k.md)
- [Qwen4 Exp 10: **Wave 12 Native `blk.40` MTP (`K=3/M=4`) on Wave 11D Gold (`44.38 tok/s` Full `Q5_K` Code, `+24%`, `τ=3.37`, `α=0.789`, `9.609 GiB` @ `128K`)**](experiments/qwen4_exp10_wave12_mtp_128k.md)
- [Qwen4 Exp 11: **Wave 14 (`70.12 tok/s` `C2F-128` & `67.29 tok/s` Full `Q5_K` AT `131,072` `128K`!) + First Pure Native Rust `rust_polyinfer.exe` 35B MoE @ `128K` (`50.98 tok/s`, ZERO Python/PyTorch!)**](experiments/qwen4_exp11_wave14_70tps_and_pure_rust_128k.md)
- [Nanbeige4.3-3B Exp 01: Official HF Eager BF16 Baseline (`3.90 tok/s` @ `8K`, OOM @ `16K`) + Loop-0/1 Anatomy (`16.8%` top-1)](experiments/nanbeige_exp01_base_eval.md)
- [Nanbeige4.3-3B Exp 02: **Wave 1 — `52.45 tok/s` AT `131,072` (`128K`) Context in `8.893 GiB` VRAM** (`Q4_1` `__dp4a` + Full Exact `Q4_1` LM Head + Cross-Loop Shared Quest + `U=16` CUDAGraph)](experiments/nanbeige_exp02_w4a8_128k_cudagraph.md)
- [Nanbeige4.3-3B Exp 03: Wave 2 Ablation — BitPlane-Split Cascaded `Q4_1` MLP (`77–83 tok/s` vs SwiGLU Negative-Lobe Discovery)](experiments/nanbeige_exp03_cascaded_mlp_ablation.md)
- [Nanbeige4.3-3B Exp 04: **Wave 3 Moonshot — Ridge-Aligned Bridge (`5.91 MB`) + Single-Pass `T=4` Cross-Loop Lockstep Tree (`73.11 tok/s` Code, `69.90 tok/s` 100%-Hit Ceiling @ `128K`, `8.902 GiB` VRAM)**](experiments/nanbeige_exp04_cross_loop_lockstep_tree_128k.md)
- [Nanbeige4.3-3B Exp 05: **Wave 4 Turbo — `60.82 tok/s` Non-Speculative AT `128K` (`69.55 tok/s` Short, `8.574 GiB` VRAM, Hybrid `Q3_1` G64 + Zero-Glue Fusions + `40pg` Quest)**](experiments/nanbeige_exp05_wave4_q3_megakernels_128k.md)
- [Nanbeige4.3-3B Exp 06: **Wave 5 Ultra-Max Champion — `75.36 tok/s` Short & `66.67 tok/s` Non-Speculative AT `131,072` (`128K`) Context in `8.374 GiB` VRAM (`303.9 GB/s` Full Exact `Q3_1` LM Head + `Every-4-Tok` Quest + `82.09 tok/s` 5B Hit Ceiling)**](experiments/nanbeige_exp06_wave5_max_q3_lockstep_128k.md)
- [Nanbeige4.3-3B Exp 07: **Wave 6B Moonshot — `136.24 tok/s` Direct Code / `98.89 tok/s` Chat-Code (`τ = 3.84–5.04`, `13.56×` BF16!) via Official `DFlash2` Block-8 Diffusion + Native `sm_86` INT8 Tensor Core (`mma.sync.m16n8k32`) `M = 8` Verifier (`9.010 GiB` @ `128K`)**](experiments/nanbeige_exp07_wave6_dflash2_128k.md)
- [Nanbeige4.3-3B Exp 08: **Wave 6C — `164.32–171.19 tok/s` Direct Code & `106.26–109.77 tok/s` Chat Prose/Code (`17.03×` BF16!) via Pure `Q4_1` (`cos=0.95`) + `DFlash2 Q3_1` + Ampere `cp.async` `v6_tc` INT8 TC (`9.384 GiB` @ `128K`)**](experiments/nanbeige_exp08_wave6c_cpasync_171tps_128k.md)
- [Nanbeige4.3-3B Exp 09: **Wave 7B — `88.43` Mean / `103.7` Chat-Code / `160.2 tok/s` Direct-Code FLAT AT `131,072` (`128K`) (`29.40 ms/cyc`!), `116.95 tok/s` Chat Code, `104.75 tok/s` Math via `4.69×` INT8 Tensor Core `M=8` Attention + `U=4` Single-Graph (`9.392 GiB` VRAM)**](experiments/nanbeige_exp09_wave7_u4_tc_attn_128k.md)
- [Nanbeige4.3-3B Exp 10: **Wave 8 Overnight Champion — `237.68 tok/s` Direct Code (`23.65×` BF16!), `220.18 tok/s` Direct Code & `95.32 tok/s` Mean Chat AT `131,072` (`128K`) in `9.163–9.218 GiB` VRAM (`27.25 ms/cyc`, Sensitivity-Guided Hybrid Middle-MLP `Q3_1` + Pure `Q4_1` Attn/LM)**](experiments/nanbeige_exp10_wave8_hybrid_237tps_128k.md)
- [Round 21–22 Final Sprint: **`Qwen4` Wave 22 (`87.59 @ 512 / 85.70 @ 128K` `C2F-128`, `71.77` Real Code `Full Q5_K`) + `Nanbeige` Wave 21 (`24.25 ms/cyc @ 128K` Py / `22.71 ms/cyc @ 512, 24.75 ms/cyc @ 128K` Pure Rust) + `LFM3 --suffix-m8` Ablation**](experiments/round21_qwen4_wave22_87tps_and_nanbeige_24ms_128k.md)
- [Round 23 Grand Finale: **`710.0 tok/s` Pure Rust `LFM3-1.7B` (`107.6×` BF16!) + `90.50 tok/s` (`C2F @ 512`) & `80.97 tok/s` (`Full Q5_K @ 128K`) & `75.77` Real Code `Qwen4-35B-A3B` (`82.41 / 76.91 @ 128K` Pure Rust) + `22.68 ms/cyc / 126.25 Chat-Code / 178.77 HashTable` `Nanbeige4.3-3B`**](experiments/round23_grand_finale_700tps_lfm3_90tps_qwen4_285tps_nanbeige.md)
- [Overnight Autonomous R&D Log (`2026-12-13`, All 23 Rounds + Executive Summary)](experiments/OVERNIGHT_LOG.md)
- [Inference Moonshot Roadmap](inference/MOONSHOT_ROADMAP.md)
- [Training Documentation & Verified Benchmarks](training/README.md)
