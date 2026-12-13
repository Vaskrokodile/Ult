# Track 3 — Experiment 11: `Qwen4-35B-A3B` Smashes **`70.12 tok/s` AT `131,072` (`128K`)** (`67.29 tok/s` Full Exact `Q5_K`) + First **Pure Native Rust (`rust_polyinfer.exe`) 35B MoE @ `128K` (`50.98 tok/s`, ZERO Python/PyTorch!)**

**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`) + i5-11400F + 15.88 GB RAM + NVMe SSD Engram  
**Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`, 35B MoE, 30L Gated DeltaNet + 10L QSA 2048 + Layer 1 10.73 GB SSD PLE Engram, `max_ctx = 131,072` `128K` `INT4` KV)

---

## 1. Python 2-Graph Zero-Split `172/256` Hot VRAM Experts (`tau_cold = 0.14`, 100% Flawless English & Python)

Clean idle GPU verification (`bench_qwen4_wave14_128k.py`, `qwen4_wave14_128k_results.json`, `projected_vram_hit_rate = 98.39%`):

| Mode (`172/256` VRAM Experts, `tau=0.14`) | Prose (`128t`) | Code (`128t`) | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | **`ctx = 128K` (`131,072`)** | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Full Exact `Q5_K` LM Head** | **`64.77 tok/s`** | `48.48 tok/s` | **`67.87 tok/s`** | **`68.51 tok/s`** | `65.91 tok/s` | **`67.29 tok/s`** (`14.86 ms/tok`) | **`cos=1.0000`, 100% Flawless!** ✅ |
| **`C2F-128` LM Head** | **`70.87 tok/s`** | **`55.24 tok/s`** | **`74.71 tok/s`** | **`69.55 tok/s`** | **`69.97 tok/s`** | **`70.12 tok/s`** (`14.26 ms/tok`) | **`cos=1.0000`, 100% Flawless!** ✅ |

---

## 2. First Pure Native Rust (`rust_polyinfer.exe` — 887 KB, ZERO Python, ZERO PyTorch, ZERO External Crates!) `Qwen4-35B-A3B` @ `128K`

- **0-VRAM / 0-Pinned-RAM CPU Exporter (`qwen4_moe/export_rust_qwen4.py`)**: Reads Shard 1 GGUF directly via `mmap`, orders all `10.672 GiB` of routed experts by `expert_freqs_multidomain.pt` Zipfian frequency, and exports all 7 compiled NVRTC `.ptx` modules + `backbone.bin` (`1.575 GiB`) + `token_embd.bin` (`0.947 GiB` on SSD).
- **Direct `nvcuda.dll` 3-Tier Runtime (`rust_polyinfer/src/qwen4.rs`)**: `cuMemAlloc_v2` (VRAM) + `cuMemHostAlloc(CU_MEMHOSTALLOC_DEVICEMAP)` (zero-copy mapped Pinned RAM) + SSD `token_embd.bin` + 2-Graph `CUDAGraph` (`g_l0` + `g_l1_to_39`, Full Exact `Q5_K` LM Head, `160/256` VRAM experts/layer).

| Context (`Pure Rust Full Q5_K`, `160/256` VRAM Experts) | GPU (`tok/s`) | Wall (`tok/s`) | `K_avg` |
|---:|---:|---:|---:|
| **`512`** | `46.92` | `46.91` | `6.06` |
| **`4,096`** | `47.21` | `47.21` | `6.34` |
| **`16,384`** | `47.40` | `47.39` | `6.03` |
| **`32,768`** | **`51.55`** | **`51.55`** | `5.92` |
| **`65,536`** | `48.44` | `48.43` | `6.22` |
| **`131,072` (`128K`)** | **`50.98`** (`19.61 ms/tok`) | **`50.97`** | `6.19` |

*(Next: Wave 15B adds `C2F-128` + `output.weight` Pinned-RAM offload inside `rust_polyinfer/src/qwen4.rs`, freeing `~315 MiB` VRAM for `~190–200/256` hot VRAM experts -> targeting `72–85+ tok/s` AT `128K` in Pure Rust!)*

---

## 3. Honest Negative Ablations Documented
- **Wave 13 Predictive 1-Layer Lookahead DMA (`qwen4_wave13_lookahead_dma.py`)**: Achieved **`88.5%` Lookahead Cold Hit (`99.97%` GDDR6 Hit Rate)** and **`cos = 1.000000` (`64/64` exact)**, but splitting 2 `CUDAGraph`s into 82 per-layer graphs added `+13.1 ms/tok` WDDM submission overhead (`31–34 tok/s`), proving strictly 2-graph capture is optimal on Windows WDDM.
- **Wave 15 Python Global Knapsack (`qwen4_wave15_200exp_128k.py`)**: Hit `98.87%` projected VRAM hit rate (`176.9/256`), but PyTorch's caching allocator fragmented `1.75 GiB` during the `7,076`-swap in-place repack (`11.275 GiB` reserved -> WDDM paging).
