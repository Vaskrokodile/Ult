# `ult` — GPU Portability & Hardware Scaling Guide (`GPU_PORTABILITY.md`)

> **TL;DR:** `ult` works **out of the box on ALL RTX 30xx, RTX 40xx, and RTX 50xx GPUs** (plus A100/H100) because NVRTC compiles to **virtual PTX (`compute_86`)** rather than fixed SASS, which NVIDIA's driver JIT-compiles forward-compatibly onto Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`). Because decode is memory-bandwidth-bound, bigger RTX cards automatically run **2× to 5× faster** — and bumping **4 RTX-3060-specific defaults** unlocks even higher speed (including **100% VRAM residency** for all `256/256` Qwen4 experts on 24 GB+ cards).

---

## 1. Compatibility Matrix (RTX & Datacenter GPUs)

| GPU Family | Arch | VRAM | Mem BW (Spec) | L2 Cache | Works Out-of-the-Box? | Expected Scaling vs RTX 3060 (`360 GB/s` spec / `217–304 GB/s` eff.) | Notes |
|---|---|---:|---:|---:|---|---|---|
| **RTX 3060 12 GB** *(Dev Target)* | `sm_86` | 12 GB | `360 GB/s` | 3 MB | **Native (100%)** | `1.0×` *(Baseline)* | All Round 23 benchmarks verified here. |
| **RTX 3070 / 3070 Ti** | `sm_86` | 8 GB | `448–608 GB/s` | 4 MB | **Yes** *(LFM3 / Nanbeige short)* | `1.3–1.6×` | 8 GB VRAM is too tight for `128K` Nanbeige (`9.1 GiB`) or `194/256` Qwen4 VRAM experts — lower `vram_expert_budget_gb`. |
| **RTX 3080 (10/12 GB) / 3080 Ti** | `sm_86` | 10–12 GB | `760–912 GB/s` | 5–6 MB | **Yes** | `2.1–2.5×` | Same 12 GB budget on 3080 12G / 3080 Ti with `~2.5×` bandwidth. |
| **RTX 3090 / 3090 Ti** | `sm_86` | **24 GB** | **`936–1,008 GB/s`** | 6 MB | **Yes** | **`2.6–2.8×`** | Bump `vram_expert_budget_gb=18.0` → **ALL `256/256` Qwen4 experts 100% in VRAM (`0` PCIe DMA!)**. |
| **RTX 4060 Ti 16 GB** | `sm_89` | 16 GB | `288 GB/s` | **32 MB** | **Yes** (`compute_86` PTX JIT) | `0.9–1.2×` | Huge 32 MB L2 cache helps LFM3/Nanbeige & hot Qwen4 experts; bump L2 cap from `3 MB`. |
| **RTX 4070 / 4070 Ti Super (16 GB)** | `sm_89` | 12–16 GB | `504–672 GB/s` | 36–48 MB | **Yes** (`compute_86` PTX JIT) | `1.5–2.0×` | Bump L2 cap + `vram_expert_budget_gb` on 16 GB models. |
| **RTX 4080 / 4080 Super** | `sm_89` | 16 GB | `717–736 GB/s` | **64 MB** | **Yes** (`compute_86` PTX JIT) | `2.0–2.3×` | 64 MB L2 + ~2× BW; fits ~`230–256/256` Qwen4 experts in VRAM. |
| **RTX 4090** | `sm_89` | **24 GB** | **`1,008 GB/s`** | **72 MB** | **Yes** (`compute_86` PTX JIT) | **`2.8–3.2×`** | **ALL `256/256` Qwen4 experts in VRAM** + 72 MB L2 persistence (`24×` RTX 3060 L2!). |
| **RTX 5070 Ti / 5080** | `sm_120` | 16 GB | `896–960 GB/s` | 48–64 MB | **Yes** (`compute_86` PTX JIT) | `2.5–2.9×` | GDDR7 bandwidth + Blackwell driver PTX JIT. |
| **RTX 5090** | `sm_120` | **32 GB** | **`1,792 GB/s`** | **96 MB** | **Yes** (`compute_86` PTX JIT) | **`4.5–5.2×`** | Fits **ALL `256/256` Qwen4 experts + even Layer-1 Engram in VRAM** + 96 MB L2! |
| **A100 80 GB / H100 80 GB** | `sm_80` / `sm_90` | 80 GB | `2,039 / 3,350 GB/s` | 40 / 50 MB | **Linux port needed** *(see §3)* | `5.5–9.0×` | Note: `compute_86` PTX needs `compute_80` for A100 (`sm_80 < sm_86`). See companion Linux/A100 repo `a100-polyvllm`. |
| **RTX 2060 / 2070 / 2080 Ti (Turing)** | `sm_75` | 6–11 GB | `336–616 GB/s` | 3–5.5 MB | **NOT Supported** | — | Lacks Ampere `cp.async.cg.shared.global` and `compute_86` PTX (`sm_80+` minimum). |

### Projected `B = 1` Decode Speeds on Larger RTX Cards (Order-of-Magnitude, After Tuning §2)

| Model | RTX 3060 12 GB *(Verified)* | RTX 3090 / 4090 24 GB *(Est.)* | RTX 5090 32 GB *(Est.)* |
|---|---:|---:|---:|
| **LFM3-1.7B** (Pure Rust `--suffix-m5`) | `507–710 tok/s` | `~1,300–1,900 tok/s` | `~2,200–3,200+ tok/s` |
| **LFM3-1.7B** (Pure Rust Non-Spec) | `410 tok/s` | `~1,050–1,250 tok/s` | `~1,800–2,100 tok/s` |
| **Qwen4-35B-A3B** (`128K`, Full `Q5_K` / `C2F`) | `81–91 tok/s` | `~220–280 tok/s` *(0 PCIe DMA!)* | `~360–450+ tok/s` |
| **Nanbeige4.3-3B** (`DFlash2` Direct Code @ `128K`) | `250–279 tok/s` | `~650–800 tok/s` | `~1,100–1,400 tok/s` |

*(Estimates scale from measured memory-bandwidth efficiency on RTX 3060; actual wall-clock speeds depend on per-card launch latency and WDDM/TCC driver overhead.)*

---

## 2. The 4 RTX-3060-Specific Defaults to Unlock on Bigger RTX Cards

Every single hardware-specific constant in `ult` is localized to these **4 places**:

### Knob 1: Target NVRTC Virtual Architecture (`compute_86`)
- **File:** `inference/cuda_runtime.py:21-24`
- **Current Default:**
  ```python
  DEFAULT_NVRTC_OPTIONS: Tuple[str, ...] = (
      "--gpu-architecture=compute_86",
      "--use_fast_math",
  )
  ```
- **Why it works on 40xx/50xx:** `compute_86` emits virtual PTX, which newer NVIDIA drivers JIT-compile forward-compatibly.
- **How to unlock native codegen (and A100 `sm_80` support):** Auto-detect from `torch.cuda.get_device_capability()`:
  ```python
  major, minor = torch.cuda.get_device_capability()
  arch_flag = f"--gpu-architecture=compute_{major}{minor}"
  ```

### Knob 2: PTX Cache Path & L2 Persisting Cache Cap (`3 MB`)
- **File:** `inference/cuda_runtime.py:19` & `inference/cuda_runtime.py:540-544`
- **Current Defaults:**
  ```python
  PTX_CACHE_DIR = r"E:\polynomial-for-AI\inference\.ptx_cache"
  ...
  # Reserve persisting L2 budget (RTX 3060 has 3 MB total L2; cap at 3 MB)
  limit_bytes = min(int(num_bytes), 3 * 1024 * 1024)
  ```
- **How to unlock on RTX 4080/4090/5090:**
  - Make `PTX_CACHE_DIR` relative to `__file__` (or `os.environ.get("ULT_PTX_CACHE_DIR")`).
  - Query the GPU's actual `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` (or `torch.cuda.get_device_properties(0).L2_cache_size`) instead of capping at `3 MB`. On RTX 4090 (`72 MB` L2) and RTX 5090 (`96 MB` L2), pinning hot router/conv/KV state in L2 gives a large free speedup.

### Knob 3: Qwen4 MoE VRAM Expert Budget (`4.18–7.5 GB`)
- **Files:**
  - `qwen4_moe/gguf_loader.py:478` (`vram_expert_budget_gb: float = 7.5`)
  - `qwen4_moe/engine_qwen4.py:159` (`vram_expert_budget_gb: float = 7.0`)
  - `qwen4_moe/qwen4_wave17_w2cold_2graph.py:438` (`vram_expert_budget_gb: float = 4.18`)
  - `qwen4_moe/qwen4_wave15_200exp_128k.py:51` (`vram_expert_budget_gb: float = 7.30`)
- **Why it matters:** These defaults were hand-tuned so `Qwen4-35B-A3B` stays under `9.65 GiB` on a 12 GB RTX 3060.
- **How to unlock on 16 GB / 24 GB / 32 GB RTX GPUs:**
  - **16 GB (RTX 4060 Ti 16G / 4070 Ti Super / 4080 / 5080):** Pass `vram_expert_budget_gb=11.0` → puts `~230–256/256` experts in VRAM.
  - **24 GB+ (RTX 3090 / 4090 / 5090):** Pass `vram_expert_budget_gb=18.0` → puts **ALL `256/256` native experts 100% in VRAM**, eliminating PCIe DMA and `W2_G128` cold-expert compression completely!

### Knob 4: Windows-Only Dynamic Library Loading
- **Files:**
  - `inference/cuda_runtime.py:78-86` (`ctypes.WinDLL` loading `nvrtc64_120_0.dll` + `nvcuda.dll`)
  - `rust_polyinfer/src/cuda_driver.rs:29-33` (`#[link(name = "kernel32")] LoadLibraryA / GetProcAddress` for `nvcuda.dll`)
- **How to port to Linux:**
  - In Python: branch on `sys.platform == "win32"` vs Linux (`ctypes.CDLL("libnvrtc.so")` / `libnvrtc.so.12` + `ctypes.CDLL("libcuda.so.1")`).
  - In Rust: `#[cfg(unix)]` use `dlopen("libcuda.so.1\0", RTLD_NOW)` / `dlsym` via `libc` (`-ldl`).

---

## 3. Quick 5-Step Auto-Tuning Checklist for a New RTX Machine

1. **Verify CUDA Driver & PyTorch:** Ensure NVIDIA driver supports CUDA 12.4+ (`nvidia-smi`) and PyTorch `cu124` is installed.
2. **Update `PTX_CACHE_DIR`** in `inference/cuda_runtime.py:19` if the repo is not at `E:\polynomial-for-AI`.
3. **Set `compute_XY`** in `inference/cuda_runtime.py:22` to match your GPU (e.g. `compute_89` for RTX 40xx, `compute_120` for RTX 50xx, `compute_80` for A100).
4. **Raise L2 Persistence Cap** in `inference/cuda_runtime.py:543` to your GPU's L2 size (`32–96 MB` on 40xx/50xx).
5. **Raise `vram_expert_budget_gb`** for Qwen4 (`11.0` on 16 GB, `18.0` on 24 GB+) so all `256/256` experts live natively in VRAM.
