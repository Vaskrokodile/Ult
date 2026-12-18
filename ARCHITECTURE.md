# `ult` — System & Kernel Architecture (`ARCHITECTURE.md`)

> Deep technical reference for `ult` (GitHub: `Vaskrokodile/Ult`). Covers the zero-dependency NVRTC/Driver runtime, all 5 tracks, exact quantization bit layouts, memory hierarchies, and module catalog.

---

## 1. Execution Stack Overview

```mermaid
flowchart TD
    subgraph PythonHost["Python / PyTorch Host (Optional — Training, Calibration, Export, Prototyping)"]
        PY["Engine Modules (inference/, qwen4_moe/, nanbeige_engine/)"]
        NVRTC["inference/cuda_runtime.py<br/>nvrtc64_120_0.dll (header-free BF16_PREAMBLE)"]
        CACHE[".ptx_cache/ (SHA-256 PTX cache)"]
        EXP["export_rust_*.py -> .ptx + .bin manifest"]
        PY --> NVRTC --> CACHE
        PY --> EXP
    end

    subgraph RustHost["Pure Rust Host (rust_polyinfer/ — ZERO Python, ZERO PyTorch, 0 Crates)"]
        RS["rust_polyinfer.exe (700 KB - 1.1 MB)<br/>src/cuda_driver.rs -> kernel32.dll -> nvcuda.dll"]
        EXP --> RS
    end

    subgraph GPU["NVIDIA GPU (sm_86+ Ampere / Ada / Blackwell via compute_86 PTX JIT)"]
        DRV["CUDA Driver API (cuModuleLoadData, cuLaunchKernel, cuGraphLaunch)"]
        L2["Ampere+ L2 Persisting Window (CU_LIMIT_PERSISTING_L2_CACHE_SIZE)"]
        CG["Autonomous CUDAGraphs (U=16 LFM3/Nanbeige, 2-Graph d_pos Qwen4, U=4/8 DFlash2)"]
        K["Custom Megakernels: __dp4a, LOP3 BitPlane, cp.async, mma.sync.m16n8k32"]
        DRV --> CG --> K
        DRV --> L2
    end

    CACHE --> DRV
    RS --> DRV
```

---

## 2. Core Runtime (`inference/cuda_runtime.py` & `rust_polyinfer/src/cuda_driver.rs`)

- **Header-free NVRTC (`inference/cuda_runtime.py`)**:
  - Compiles raw CUDA C++ strings with `--gpu-architecture=compute_86 --use_fast_math` using `nvrtc64_120_0.dll` bundled inside PyTorch's `lib/` directory.
  - Injects `BF16_PREAMBLE` (bit-level BF16↔FP32 conversion with round-to-nearest-even, warp shuffles, `fast_sigmoid`) so zero CUDA Toolkit headers are required.
  - Launches kernels via `nvcuda.dll` `cuLaunchKernel` directly on `torch.cuda.current_stream().cuda_stream`, making every custom kernel natively capturable inside `torch.cuda.CUDAGraph`.
  - Exposes `pin_l2_window()` via `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)` + `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)` to lock hot state (e.g., ShortConv rings, router tables) in L2.
- **Zero-Crate Pure Rust Driver (`rust_polyinfer/src/cuda_driver.rs`)**:
  - Dynamically resolves `nvcuda.dll` symbols through Win32 `LoadLibraryA` / `GetProcAddress`.
  - Supports `cuModuleLoadData`, `cuGraphCreate`/`cuStreamBeginCapture`/`cuGraphLaunch`, pinned host memory (`CU_MEMHOSTALLOC_DEVICEMAP`), L2 pinning, and event timing — eliminating 100% of Python/PyTorch dispatch overhead (`+8.3%` to `+11.7%` end-to-end speedup).

---

## 3. Custom Quantization Bit-Layouts & Hardware Primitives

| Format | Track(s) | Bit Width / Group | Core Hardware Instruction | Purpose & Key Property |
|---|---|---|---|---|
| **BitPlane-Split `W1` (`2b MSB` + `2b LSB`)** | LFM3 | 4-bit split (`2+2`) | `lop3.b32` + `FP16x2` | 2-bit MSB scout filters dead SwiGLU neurons (`20.46 µs`), then fused 2-bit LSB refines surviving rows to exact 4-bit (`cos=0.999995`). |
| **1-Bit Sign Scout (`W1_b1` + `W1_r3`)** | LFM3 | `1b + 3b` | `lop3.b32` / popcount | Four-Russians 1-bit sign scout (`2.83×` `W1` speedup) with 3-bit exact refine. |
| **`W4A8` / `Q4_1` + `Q8_1`** | LFM3, Qwen4, Nanbeige | 4-bit asym G32 + 8-bit act | `__dp4a` (1-cycle 4×INT8 dot) | Primary bandwidth-bound GEMV primitive; hits `303.9 GB/s` effective on RTX 3060. |
| **`Q3_1` Group-64 (`3.50 bpw`)** | Nanbeige | 3-bit asym G64 | `__dp4a` | Sensitivity-guided middle-MLP & LM head compression (`166K` vocab LM head in `734.7 µs`). |
| **`W3A16` Split-Plane** | LFM3 | 3-bit G64 | `FP16x2` FMA | Used for LFM3 `conv.in_proj` & cascaded MLP experiments. |
| **`W2_G128 v3` (Cold Experts & All-256 MTP)** | Qwen4 | 2-bit G128 | Coalesced `uint4` + `__dp4a` | Packs **`208 / 256` (`81.25%`)** trunk experts (`213.8 GB/s`, `99.84%` hit rate, `2.00 GiB` RAM) AND all **`256 / 256`** `blk.40` MTP experts in `204 MiB` VRAM. |
| **Native GGUF Quants (15 types)** | Qwen4 | `IQ2_S`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, etc. | `__dp4a` + custom LUT dequant | Zero-conversion loading of `unsloth/Qwen4-35B-A3B-GGUF` (`qwen4exp`). |
| **INT8 Tensor Core `M=8`** | Nanbeige | `Q4_1`/`Q3_1` × `INT8` | `mma.sync.aligned.m16n8k32` + `cp.async` | Amortizes 1 weight read across `M=8` DFlash2 draft tokens (verifier FFN/Attn `4.69×` faster @ `128K`). |
| **Native `INT4` / `INT8` Paged KV** | LFM3, Qwen4, Nanbeige | 4-bit G32 / 8-bit | On-the-fly quant/dequant | Fits full `131,072` (`128K`) context in `~0.3–1.8 GB` VRAM across all models. |

---

## 4. Track-by-Track Technical Architecture

### Track 1: `training/` — FlashFactor v3
- **Core Idea:** Zero-materialization low-rank + full-rank Monarch structured factorization (`Linear`, `Monarch`, 3D batched 4-step minimax Polar Express orthogonalization, Cross-Layer 3D Spectral Bridges, Fisher Null-Space Continual Guards, Variational Schatten-1 MDL).
- **Modules:** `flashfactor/{__init__, linear, monarch, moonshots, optimizer, primitives}.py`, `bench_micro.py`, `bench_transformer.py`, `tests/test_flashfactor.py`.

### Track 2: `inference/` — PolyInfer (`LiquidAI/LFM3-1.7B`)
- **Model Anatomy:** 24-layer hybrid (`13×` ShortConv `L=7` + `5×` Sliding GQA `w=256` + `6×` Full GQA `n_kv_heads=4, head_dim=128`, `max_position_embeddings=262,144`), `1.7B` params.
- **Key Breakthroughs:**
  - `U=16` Autonomous GPU-Feedback `CUDAGraph` (16 full tokens decoded per single `cuGraphLaunch` with zero CPU sync).
  - Pure `LOP3 + FP16x2` BitPlane-Split Exact `W1` across all 24 layers (`370.1 tok/s` Python, `410.2 tok/s` Pure Rust).
  - **`128K` `uint4`+`__dp4a` Exact Full-Scan & 64-Tok Super-Page Quest (`192.37` Exact Full / `355.69 tok/s` Quest-32 Pure Rust @ `128K`, `2.62 GiB` alloc VRAM):** 8-lane sub-warp `LDG.E.128` + `4× __dp4a` + lossless softmax V-Skip (`255 GB/s` effective, `cos=1.0000000`) plus `12 MiB` 64-token Super-Page Quest (`dp4a(q_pos, k_max) + dp4a(q_neg, k_min)` guaranteed upper bound, `100%` needle recall at `131,072` tokens, `cos=0.9973–0.9990`).
  - ShortConv `C ⊙ y` sparse K-transposed `out_proj_T` + `W3A16` fused `conv.in_proj`.
  - Rank-128 Stride-256 Coarse-to-Fine LM Head (`coarse_lm_head_r128_top2_m5`).
  - **Pure Rust `--suffix-m5` (`710.0 tok/s`):** `<0.4 µs` CPU Suffix-Trie proposer + 1-read `M=5` BitPlane-LOP3 FFN + fused next-layer RMSNorm (`0 MB` extra weights, `v_tau = 4.04–4.88`, `alpha = 76–97%`).
- **Key Modules:** `cuda_runtime.py`, `engine.py`, `kernels.py`, `quant_factor.py`, `lfm3_bitplane_1pass.py`, `lfm3_superfuse_kernels.py`, `lfm3_tc_m5_kernels.py`, `lfm3_ampere_conv_attn.py`, `lfm3_uberkernel.py`, `lfm3_v10_sign_scout.py`, `lfm3_eagle_conv1_engine.py`, `export_rust_lfm3*.py`.

### Track 3: `qwen4_moe/` — Qwen4-35B-A3B (`UD-IQ2_S`, `qwen4exp`)
- **Model Anatomy:** 40-layer hybrid MoE (`35B` total, `3B` active, `256` experts/layer, `K=8` routed + shared expert), 4-branch Hyper-Connections, 30× Gated DeltaNet (GDN), 10× Qwen Sparse Attention (QSA with `kpool=4` MQA indexer), `248K` vocab, `blk.40` native MTP head, plus `10.73 GB` Layer-1 PLE Engram table.
- **3-Tier Memory Hierarchy (RTX 3060 12 GB + 16 GB RAM):**

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Tier 1: GPU VRAM (~9.58 GiB)                                            │
│  • Full native backbone (GDN, QSA, HC, embeddings, LM head / C2F-128)   │
│  • 128K Native INT4 KV Cache + QSA Indexer                              │
│  • 194–206 / 256 Experts (64–100 Native + 94–142 W2_G128 v2) = 99.8% hit│
├─────────────────────────────────────────────────────────────────────────┤
│ Tier 2: CUDA-Pinned Host RAM (~2.08–2.59 GiB)                           │
│  • Remaining 50–62 coldest experts streamed via bulk async `stream_dma` │
├─────────────────────────────────────────────────────────────────────────┤
│ Tier 3: NVMe/SSD mmap (10.73 GB @ 0 MB VRAM / 0 MB RAM)                 │
│  • Layer-1 PLE Engram lookup table (single random page read per token)  │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Key Breakthroughs (Waves 1–25):**
  - 2-Graph Zero-Split `d_pos` `CUDAGraph` + `-680` zero-loss native fusions + 0-ULP fused split-reduce (`-40` launches/tok).
  - Win32 `FILE_FLAG_NO_BUFFERING` (`506 MB/s`) + Async Tier-3 loader (**`24.58 s`** cold load+capture) + 8-thread lock-free `OVERLAPPED` SSD PLE reader (`4.13×` faster) + `W2_G128 v3` (`213.8 GB/s`, `208/256` VRAM experts in `9.54 GiB` VRAM + `2.00 GiB` RAM).
  - Pure Rust R4 (`qwen4.rs` + zero-crate `qwen4_bpe.rs` `38.45M tok/s`): **`92.05 tok/s` @ `512`**, **`86.08 tok/s` @ `128K`** (`PLE_SSD=ON`), **`68.60 tok/s`** real Code.
  - All-256-W2 `blk.40` MTP (`204 MiB` VRAM, 0 dropped experts) + Coalesced `M=3/4` `BlockQ8_1_Pre v3` + Zero-VRAM Suffix Trie → **`96.74 tok/s`** Code (`alpha=79.0%`, `tau=3.37`, `20.9×` Strata MTP), **`87.99`** 100% `Q5_K`, **`78.45`** Prose, **`79.57`** @ `128K`.
  - Chunked Tensor-Core GEMM Prefill (`qwen4_chunked_prefill.py`) + Contiguous Pinned Prefix Cache (`qwen4_prefix_cache.py`) → **`1,248.8 tok/s` @ `4K`** (`1.60×` Strata), **`767.2 tok/s` @ `512`** (`45.3×` Strata), **`1,121.5 tok/s` @ `16K`**, **`0.34–0.37 s`** multi-turn TTFT (`cos=1.0`, `57.22 MiB` snap).
- **Key Modules:** `gguf_loader.py`, `qwen4_fast_loader.py`, `qwen4_cold_w2_v3_kernels.py`, `qwen4_mtp_w2_kernels.py`, `qwen4_wave24_mtp_w2_turbo.py`, `qwen4_chunked_prefill.py`, `qwen4_prefix_cache.py`, `qwen4_wave17_w2cold_2graph.py`, `fused_native_wave10_kernels.py`, `qsa_fast_int4_kernels.py`, `c2f_lm_head.py`, `export_rust_qwen4_v2.py`, `rust_polyinfer/src/{qwen4,qwen4_bpe}.rs`.

### Track 4: `nanbeige_engine/` — Nanbeige4.3-3B Looped Transformer
- **Model Anatomy:** `22` physical layers looped `×2` = `44` logical layers, `V = 166,144` vocab, paired with official `Nanbeige4.3-3B-Dflash2` block-8 parallel diffusion drafter.
- **Key Breakthroughs (Waves 1–22):**
  - Full `131,072` (`128K`) Group-32 `INT4` KV cache + Cross-Loop Shared `Every-4-Tok` / `quest_cycle_stride=2` Quest `INT8` page index — **100% resident in `8.39–9.11 GiB` VRAM**.
  - Sensitivity-guided Hybrid `Q3_1` Group-64 middle MLPs + Pure `Q4_1` Attn/LM Head (`cos=0.95`).
  - `DFlash2` Block-8 parallel diffusion drafter + Native `sm_86` **INT8 Tensor Core (`mma.sync.aligned.m16n8k32` + `cp.async`) `M=8` Verifier** (`4.69×` faster `128K` shared-KV attention).
  - 2-Slice Zero-VRAM BPE Shortlist (`[0..16K) ∪ [151552..153600)`) + `2.39×` Fused Top-16 Shortlist for the drafter, verified by the **Full Exact `166K` Verifier LM Head (`100% EXACT=True`)**.
  - 32-Row/CTA High-Occupancy `Q4_1` QKV + Zero-Fence `O_proj + Res + 1-Pass RMSNorm` (`-4.25 ms/cyc`) → **`278.65 tok/s`** Direct Code (`250.47 @ 128K`), **`22.68 ms/cyc`** Py / `22.71 ms/cyc` Rust, **`126.25`** Chat-Code, **`178.77`** HashTable.
- **Key Modules:** `engine_nanbeige.py`, `quant_nanbeige.py`, `quant_dflash2.py`, `nanbeige_kernels.py`, `nanbeige_wave4_kernels.py`, `nanbeige_m8_kernels.py`, `nanbeige_m8_turbo_down_qkv.py`, `nanbeige_m8_turbo_gateup.py`, `nanbeige_attn_tc_m8.py`, `nanbeige_dflash2_engine.py`, `nanbeige_dflash2_superfuse.py`, `nanbeige_dflash2_turbo_t8.py`, `nanbeige_shortlist_topk16_t7.py`, `nanbeige_fused_cycle_kernel.py`, `export_rust_nanbeige*.py`.

### Track 5: `rust_polyinfer/` — Zero-Crate Pure Rust CUDA Runtime
- **Source Files (`rust_polyinfer/src/`):**
  - `cuda_driver.rs` — Direct `nvcuda.dll` Driver API FFI (`cuModuleLoadData`, `cuLaunchKernel`, `cuGraphLaunch`, `cuMemHostAlloc`, L2 pinning).
  - `main.rs` — Unified CLI (`--model lfm3|qwen4|nanbeige`, `--suffix-m5`, `--c2f`, `--w2-cold`, `--top6-mass`, `--min-k`, etc.).
  - `lfm3.rs`, `lfm3_suffix_m5.rs`, `lfm3_suffix_m8.rs` — LFM3 `U=16` non-spec (`410.2 tok/s`) & Suffix-Trie `M=5` (`710.0 tok/s`).
  - `qwen4.rs`, `qwen4_mtp.rs` — Qwen4-35B-A3B `g_step` `CUDAGraph` + `W2_G128 v2` (`82.41 / 76.91 @ 128K`).
  - `nanbeige.rs`, `nanbeige_dflash2.rs` — Nanbeige4.3-3B `U=16` non-spec (`79.10 / 72.17 @ 128K`) & `DFlash2` (`22.71 ms/cyc`).

### Track 6: `app/` — Localhost Dashboard, Tauri 2 Desktop App, Auto-vLLM, Rebuilt `/orchestrator` & OpenAI `/v1` Gateway (`ult-desktop` Branch)
- **Backend (`app/server/`, FastAPI + Uvicorn on `127.0.0.1:8765`):**
  - `hardware.py` — Live GPU (`torch.cuda` / `nvidia-smi`), RAM, CPU, WSL2 CUDA detection + physics-grounded `compute_orchestrator_capacity()` & `/orchestrator` banner generator.
  - `model_manager.py` — Built-in catalog (`LFM3-1.7B`, `Qwen4-35B-A3B`, `Nanbeige4.3-3B`) + custom models, dynamic on-disk reasoning introspection (`chat_template.jinja` / `tokenizer_config.json` / GGUF headers), real `eager_init` GPU loading (`PolyInferEngine`, `NanbeigeEngine`, `Qwen4Wave17W2ColdEngine`), and live streaming (`ult_native` + `vLLM`).
  - `vllm_manager.py` — Automated vLLM setup (Linux native `.venv-vllm` + Windows WSL2 CUDA `~/ult-vllm-venv`) with streaming logs over `/ws/events`, plus `Start`/`Stop` and external vLLM endpoint support.
  - `orchestrator.py` — Rebuilt multi-agent orchestrator: `/orchestrator` verifies vLLM, auto-enables `/goal`, plans DAG tasks, enforces per-model concurrency semaphores, runs parallel subagents with sandboxed workspace tools (`list_files`, `read_file`, `search_code`, `write_file`, `edit_file`, `run_command`), and coordinates via a real Shared Message Board (`#all`, `#decisions`, `#reviews`, `#dm`) with `@mention` inbox wakeups & `send_dm`.
  - `api_keys.py` — Cryptographic `sk-ult-...` key generator storing only SHA-256 hashes (`.ult_api_keys.json`), per-key `allowed_models`, and sliding-window RPM rate limiting (`429`).
  - `ult_server.py` — Loopback-secured REST + WebSocket (`/ws/chat`, `/ws/orchestrator`, `/ws/events`) + OpenAI-compatible gateway (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) + static SPA serving of `app/dist/` at `/`.
- **Frontend (`app/src/`, React 18 + Vite + TypeScript) & Desktop Shell (`app/src-tauri/`):**
  - `AsciiBlackHole.tsx` — Animated navy-blue ASCII black hole `<canvas>` backdrop.
  - `T3Sidebar.tsx` + `T3Composer.tsx` + `T3RightPanel.tsx` + `ReasoningOrb.tsx` — Liquid-glass collapsible sidebar with galaxy blue-purple bottom bloom, unified loaded-models + real reasoning picker, animated orbital reasoning breakdown, bottom terminal drawer, and right `Orchestrator` / `Files` inspector.
  - `ParametersView.tsx`, `BoardView.tsx`, `ApiGatewayView.tsx` — Dribbble-inspired compute/model/vLLM studio, 4-column liquid-glass Kanban board, and OpenAI API Keys manager + live gateway tester.
  - `app/src-tauri/src/main.rs` — Lean Tauri 2 native desktop shell auto-spawning `ult_server.py` on port `8765`.
