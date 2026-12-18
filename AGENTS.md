# `ult` — Agent Operating Manual (`AGENTS.md`)

> **Audience:** Autonomous coding agents, kernel engineers, and automated benchmark/verification harnesses working inside `ult` (GitHub: `Vaskrokodile/Ult`).
> **Purpose:** Single source of truth for navigating the codebase, executing safe edits, running verification suites, and avoiding every known hardware/kernel/fidelity footgun.

---

## 1. Repository Map (5 Tracks)

| Track | Directory | Target / Scope | Peak Verified Performance (RTX 3060 12 GB, `B=1`) | Primary Entrypoints |
|---|---|---|---|---|
| **0. AOT Kernel Library** | `include/ult/`, `csrc/`, `python/ult/` | Production AOT C++20 / CUDA 13.3 (`ult_kernels.dll`, zero `--use_fast_math`, `static_assert` ABI) | **`19/19` CTest PASS**, `Q5_K` `299.5 GB/s`, INT8 TC Prefill `20.32 TFLOP/s`, Persistent Megakernel `2.15×` (`cos=1.0`), `python/ult/` + `app/` **`17/17` pytest PASS** | `scripts/build_aot.ps1`, `include/ult/ult_c_api.h`, `python/ult/ops.py` |
| **1. Training** | `training/` | `FlashFactor v3` (Subspace + Monarch + Polar Express, synthetic 256-vocab LM) | Same-param `122.57M` `FlashFactor-v2`: `1.3888 val_loss` (`-37.5%` VRAM, `1.10×` Dense); `FF-v3-Monarch-Polar` (**`22.53M` actual**): `1.2860 val_loss` vs `22.49M` Dense `1.4672` (**`22/22` pass**) | `training/bench_micro.py`, `training/bench_transformer.py`, `training/tests/test_flashfactor.py` |
| **2. LFM3-1.7B** | `inference/` | `LiquidAI/LFM3-1.7B` (`13` ShortConv + `5` Sliding + `6` Full GQA) | **`224.3 tok/s`** median (`alien_w4a16` Exact SiLU + INT8 Split-KV, `PPL 31.43`, `DEGEN_PASS=True`); **`382.4`** exact code-edit (`6/6 EXACT=True`); **`202.3 @ 16K`** real needle PASS | `inference/engine.py`, `inference/run_lfm3_audit_r2.py`, `inference/lfm3_suffix_spec_bench.py` |
| **3. Qwen4-35B-A3B** | `qwen4_moe/` | `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`, 35B MoE + 10.73 GB SSD Engram) | **Tier 1 Exact Native (`K=8`, Fixed `QSA=2048`):** **`51.60`** Prose (`4.39×` Strata) / **`27.13`** Code (`PPL 11.02`); **Lossy `W2_G128`:** `66.93–72.39` Prose (`KL=0.128–0.206`), `1,248.8` pp4K, `0.372 s` Prefix Cache | `qwen4_moe/bench_qwen4_honest_audit.py`, `qwen4_moe/test_qsa_tail_fix.py`, `qwen4_moe/qwen4_chunked_prefill.py` |
| **4. Nanbeige4.3-3B** | `nanbeige_engine/` | `Nanbeige/Nanbeige4.3-3B` Looped Transformer (`22L × 2 = 44L`, `128K` INT4 KV) | **Pure `Q4_1` (`mlp_q3=0`):** **`113.39 tok/s`** median (`143.68` valid FibDP, `125.37` Hash, `113.39` ChatCode), **`PPL 5.0338` (`+0.85%` vs BF16 `4.99`)**, **100% dynamically verified `128/128` exact**, `5/5 DEGEN_PASS` | `nanbeige_engine/bench_nanbeige_honest_audit.py`, `nanbeige_engine/nanbeige_dflash2_engine.py` |
| **5. Pure Rust Runtime** | `rust_polyinfer/` | Windows zero-crate `rustc 1.95.0` `nvcuda.dll` replay runtime over Python-exported `.ptx` + `.bin` | `38.45M tok/s` exact Qwen4 BPE (`qwen4_bpe.rs`), `185.0 / 347.3` LFM3 synthetic-KV `128K` bandwidth, `86.08` Qwen4 lossy synthetic-KV `128K` (`PLE_SSD=ON`) | `rust_polyinfer/src/main.rs`, `rust_polyinfer/src/cuda_driver.rs`, `rust_polyinfer/src/qwen4_bpe.rs` |
| **6. Dashboard, Desktop & API Gateway** | `app/` (`ult-desktop` branch) | Localhost Web UI + Tauri 2 Desktop App, Auto-vLLM, `/orchestrator`, OpenAI `/v1` Gateway (hardened loopback CORS/Origin + WS auth, `shell=False` opt-in terminal) | `http://127.0.0.1:8765` + `http://127.0.0.1:8765/v1` (**9/9 `pytest` PASS**) | `app/server/ult_server.py`, `app/src/App.tsx` |
| **Docs & Audits** | `experiments/`, `docs/` | 51 experiment reports + Hostile Red-Team Audit + SOTA Kernel Comparison | See [experiments/honest_audit_2026_12_18.md](experiments/honest_audit_2026_12_18.md) | [docs/REDTEAM_BUG_AUDIT.md](docs/REDTEAM_BUG_AUDIT.md), [docs/SOTA_KERNEL_COMPARISON.md](docs/SOTA_KERNEL_COMPARISON.md) |

---

## 2. Task → File → Test Decision Tree

Use this table to jump straight to the right files without scanning the whole repo:

| If your task is... | Read / Edit These Files First | Run This Verification Command |
|---|---|---|
| **Build or test AOT C++20/CUDA kernels (`ult_kernels.dll`)** | `CMakeLists.txt`, `include/ult/`, `csrc/`, `python/ult/ops.py`, `rust_polyinfer/src/ult_aot.rs` | `.\scripts\build_aot.ps1` then `python -m pytest -q python/ult/tests/` then `cd rust_polyinfer; cargo test -q` |
| **Fix or extend NVRTC compilation / CUDA Driver API / L2 pinning** | `inference/cuda_runtime.py` | `python -u inference/test_kernels.py` |
| **Modify LFM3-1.7B kernels (W4/W3/BitPlane-LOP3/ShortConv/GQA/LM Head)** | `inference/kernels.py`, `inference/lfm3_bitplane_1pass.py`, `inference/lfm3_superfuse_kernels.py`, `inference/lfm3_tc_m5_kernels.py`, `inference/engine.py` | `python -u inference/test_quant.py` then `python -u inference/test_kernels.py` then `python -u inference/bench_b1.py --gate-thresh 0.15 --conv-keep-frac 0.50 --coarse-rank 128` |
| **Modify Qwen4-35B-A3B GGUF loader, 3-tier VRAM/RAM/SSD offloading, or Zipf pinning** | `qwen4_moe/gguf_loader.py`, `qwen4_moe/expert_cache.py`, `qwen4_moe/build_multidomain_zipf.py` | `python -u qwen4_moe/test_gguf_loader.py` |
| **Modify Qwen4-35B-A3B Wave 17–25 (`W2_G128 v3`, Direct I/O Loader, All-256-W2 MTP, Chunked Prefill, Prefix Cache)** | `qwen4_moe/qwen4_fast_loader.py`, `qwen4_moe/qwen4_cold_w2_v3_kernels.py`, `qwen4_moe/qwen4_mtp_w2_kernels.py`, `qwen4_moe/qwen4_wave24_mtp_w2_turbo.py`, `qwen4_moe/qwen4_chunked_prefill.py`, `qwen4_moe/qwen4_prefix_cache.py` | `python -u qwen4_moe/bench_qwen4_wave25_fastload_decode.py` + `bench_qwen4_wave24_mtp.py` + `bench_qwen4_prefill_vs_strata.py` |
| **Modify Nanbeige4.3-3B (`Q4_1`/`Q3_1` `__dp4a`, INT8 TC `M=8`, DFlash2, BPE Shortlist, `128K` INT4 KV)** | `nanbeige_engine/engine_nanbeige.py`, `nanbeige_engine/nanbeige_dflash2_turbo_t8.py`, `nanbeige_engine/nanbeige_m8_kernels.py`, `nanbeige_engine/nanbeige_attn_tc_m8.py`, `nanbeige_engine/nanbeige_shortlist_topk16_t7.py` | `python -u nanbeige_engine/test_nanbeige_kernels.py` + `python -u nanbeige_engine/bench_nanbeige_dflash2.py` |
| **Export updated PTX + weight `.bin` bundles for Pure Rust** | `inference/export_rust_lfm3*.py`, `qwen4_moe/export_rust_qwen4*.py`, `nanbeige_engine/export_rust_nanbeige*.py` | Re-export `.ptx` + `.bin`, then rebuild & run `rust_polyinfer` |
| **Modify Pure Rust `nvcuda.dll` runtime** | `rust_polyinfer/src/cuda_driver.rs`, `rust_polyinfer/src/main.rs`, and model module (`lfm3*.rs`, `qwen4*.rs`, `nanbeige*.rs`) | `cd rust_polyinfer ; cargo build --release` (or `rustc -O`) |
| **Port to another RTX GPU (3090/4090/5090) or Linux** | `inference/cuda_runtime.py`, `qwen4_moe/gguf_loader.py`, `rust_polyinfer/src/cuda_driver.rs` | Read [GPU_PORTABILITY.md](GPU_PORTABILITY.md) first |
| **Modify FlashFactor v3 training** | `training/flashfactor/*.py` | `python -u training/tests/test_flashfactor.py` |
| **Modify Localhost Dashboard / Desktop App / Auto-vLLM / `/orchestrator` / OpenAI `/v1` Gateway** | `app/server/{ult_server,hardware,model_manager,vllm_manager,orchestrator,api_keys}.py`, `app/src/components/*.tsx`, `app/src/styles/t3-ult.css` | `python -m pytest -v app/server/test_ult_server.py` + `cd app && npm run build` |

---

## 3. Hard Engineering Invariants (DO NOT BREAK)

Every agent modifying kernels or runtime code MUST preserve these 8 invariants:

1. **Header-Free NVRTC Compilation (`BF16_PREAMBLE`):**
   - Never `#include <cuda_bf16.h>`, `<cuda_fp16.h>`, or `<mma.h>` inside NVRTC kernel strings.
   - `inference/cuda_runtime.py` compiles raw CUDA C++ with zero external SDK headers using `BF16_PREAMBLE` (`bf16_to_f32`, `f32_to_bf16`, `warp_reduce_sum`, `warp_reduce_sum_all`, `warp_reduce_max`, `fast_sigmoid`) and inline PTX (`asm volatile(...)`) for `lop3.b32`, `cp.async.cg.shared.global`, and `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
2. **PTX Disk Cache & Cache Invalidation:**
   - `inference/cuda_runtime.py:19` caches compiled PTX under `PTX_CACHE_DIR = r"E:\polynomial-for-AI\inference\.ptx_cache"` keyed by SHA-256 of `(source, options)`.
   - Never edit cached `.ptx` files by hand; always edit the CUDA source string so the hash updates cleanly.
3. **Zero-Sync `CUDAGraph` Discipline (`d_pos` / `d_token`):**
   - Never call `.item()`, `torch.cuda.synchronize()`, host-to-device copies of Python scalars, or dynamic tensor allocations inside any captured graph region (`U=16` LFM3/Nanbeige graphs, 2-Graph Qwen4 `d_pos` graphs, `U=4`/`U=8` Nanbeige DFlash2 graphs).
   - Advance sequence position and token IDs strictly in device memory (`d_pos`, `d_token_in`, `d_token_out`) via GPU-side scalar increment kernels.
4. **Windows DLL Loading & Stream Binding:**
   - Python runtime (`inference/cuda_runtime.py:78-86`) loads `nvrtc64_120_0.dll` from PyTorch's `lib/` directory and `nvcuda.dll` from `System32`, launching on `torch.cuda.current_stream().cuda_stream` so PyTorch `CUDAGraph` captures raw Driver API `cuLaunchKernel` calls seamlessly.
   - Pure Rust (`rust_polyinfer/src/cuda_driver.rs:29-33`) loads `nvcuda.dll` via Win32 `kernel32.dll` (`LoadLibraryA`/`GetProcAddress`) with **zero external crates**.
5. **Fidelity & Correctness Gates (Mandatory Before Claiming Any Win):**
   - **Kernel unit tests:** Verify `cos >= 0.9999` (exact kernels) or exact match against reference before benchmarking end-to-end.
   - **Speculative decoding (LFM3 `M=5`, Qwen4 `blk.40` MTP, Nanbeige `DFlash2` `M=8`):** Must verify **`EXACT=True` (`0` mismatched tokens)** against greedy non-speculative decoding of the exact same target weights.
   - **Full-model quality gate:** Always inspect generated English/Code/Math text AND cosine similarity vs reference. Never ship a throughput gain that causes token collapse, repetition loops, or typo drift.
6. **VRAM / Pinned-RAM Budgets (RTX 3060 12 GB + 16 GB Host RAM):**
   - Keep `Qwen4-35B-A3B` under **`9.65 GiB` VRAM** and **`3.75 GiB` pinned RAM** (`2.08–2.59 GiB` in Wave 17–23 with `W2_G128 v2` cold experts); keep Layer-1 PLE Engram (`10.73 GB`) strictly on SSD `mmap` (`0 MB` VRAM/RAM).
   - Keep `Nanbeige4.3-3B` at `128K` context under **`9.40 GiB` VRAM** (`9.11 GiB` in Wave 10–22).
7. **Rust `.ptx` + `.bin` Binary Contract:**
   - `rust_polyinfer` does NOT invoke NVRTC at runtime. It loads pre-compiled `.ptx` files + flat binary weight/manifest dumps produced by `export_rust_*.py`.
   - Whenever you change a kernel signature or tensor layout in Python, you MUST update the matching `export_rust_*.py` exporter AND the `cuLaunchKernel` parameter array in `rust_polyinfer/src/*.rs`.
8. **Storage & Secret Hygiene:**
   - Never write large model checkpoints, `.bin` dumps, `.ptx` caches, or logs to `C:`. Keep heavy artifacts on `E:`.
   - Never store plaintext API keys on disk or commit `.ult_api_keys.json` — `app/server/api_keys.py` hashes all `sk-ult-...` keys with SHA-256 and `.ult_api_keys.json` is gitignored. Keep all `/api/*` endpoints strictly loopback-only (`127.0.0.1`/`::1`, rejecting `X-Forwarded-For`).

---

## 4. Known Dead-Ends & Rejected Ablations (Do NOT Re-Run Blindly)

Agents should review these documented negative results before proposing similar ideas:

| Idea / Ablation | Track | Outcome | Why It Failed (Verified) | Reference |
|---|---|---|---|---|
| **BitPlane-Split Cascaded `Q4_1` MLP** (`tau = 0.0–0.35`) | Nanbeige4.3-3B | **Rejected** (`cos < 0.49`) | SwiGLU negative-lobe cancellation breaks coarse MSB gating on Nanbeige's looped MLP activations (unlike LFM3). | `experiments/nanbeige_exp03_cascaded_mlp_ablation.md` |
| **Aggressive `VRAMOnly` + `W4` Backbone (`Wave 8C`)** | Qwen4-35B-A3B | **Rejected for production** (`cos = 0.59–0.71`) | Dropping PCIe cold experts entirely + quantizing DeltaNet/attention backbone to W4 degrades coherence; use `W2_G128 v2` cold experts in VRAM instead (`99.55–99.84%` hit rate, 100% flawless). | `experiments/qwen4_exp07_62tps_128k_ultra_megakernels.md`, `experiments/qwen4_exp08_ultra_fidelity_128k.md` |
| **Naive Zero-Copy PCIe Expert Reads (`Wave 1`)** | Qwen4-35B-A3B | **Rejected** (`0.17–1.14 tok/s`) | Fine-grained uncoalesced PCIe reads stall SMs `58×` slower than Zipfian VRAM pinning + bulk `stream_dma` ring staging. | `experiments/qwen4_exp01_hybrid_vram_ram_ssd_engine.md`, `experiments/qwen4_exp02_zipf_dma_cudagraph_moe.md` |
| **LFM3 `--suffix-m8` (Depth-8 Suffix Speculation)** | LFM3-1.7B | **Rejected vs `--suffix-m5`** | Extra compute & lower marginal acceptance at `M=8` loses to 1-read `M=5` BitPlane-LOP3 (`710.0 tok/s`). | `experiments/round21_qwen4_wave22_87tps_and_nanbeige_24ms_128k.md` |
| **Uniform `Q3_1` on All Nanbeige Layers** | Nanbeige4.3-3B | **Suboptimal vs Hybrid** | Quantizing attention & LM head to `Q3_1` loses fidelity vs sensitivity-guided hybrid (middle-MLP `Q3_1` + pure `Q4_1` Attn/LM). | `experiments/nanbeige_exp10_wave8_hybrid_237tps_128k.md` |

---

## 5. Benchmarking Protocol for Agents

1. **Idle GPU Check:** Close background GPU consumers (browsers, video players) before recording peak `tok/s`; Windows WDDM contention can swing `B=1` decode by `5–15%`.
2. **Always Report Both:**
   - **Throughput (`tok/s`) & Latency (`ms/tok` or `ms/cyc`)** across short (`512`) AND long (`128K` / `131,072`) context.
   - **Memory (`VRAM GiB` + `Pinned RAM GiB`)** and **Fidelity (`cos`, `EXACT=True`, and qualitative output check)**.
3. **Log Every Experiment:** Write a concise markdown artifact in `experiments/` following the naming scheme (`<track>_exp<NN>_<slug>.md`) and add it to `docs/EXPERIMENTS_INDEX.md`.

---

## 6. Related Agent Docs

- **[docs/AOT_ARCHITECTURE.md](docs/AOT_ARCHITECTURE.md)** — Production AOT C++20/CUDA 13.3 library (`CMakeLists.txt`, `include/ult/`, `csrc/`, `ult_kernels.dll`), Ampere `sm_86` Persistent Decode Megakernel, Direct-Quantized INT8 TC Prefill, `python/ult/` SDK, and Rust `ult_aot.rs` FFI.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Deep technical reference: all tracks, custom quantization bit layouts (`W4`, `W3`, `BitPlane-LOP3`, `W2_G128 v2`, `Q4_1`, `Q3_1`, `INT4` KV), megakernel dataflows, and complete module catalog.
- **[GPU_PORTABILITY.md](GPU_PORTABILITY.md)** — RTX 30xx/40xx/50xx & datacenter (`A100`/`H100`) compatibility matrix, the exact 4 RTX-3060-specific defaults to unlock on bigger GPUs, and Linux porting checklist.
- **[docs/EXPERIMENTS_INDEX.md](docs/EXPERIMENTS_INDEX.md)** — Indexed catalog of all 51 experiment reports across every track, including the 2026-12-18 Honesty Audit.
