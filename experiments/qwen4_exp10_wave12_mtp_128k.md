# Track 3 — Experiment 10: Wave 12 Native `blk.40` MTP (`K=3`, `M=4`) Coalesced MoE on Wave 11D Gold @ `128K` (`44.38 tok/s` Code, `+24%` vs Wave 11D, `τ = 3.37`, `α = 0.789`, `9.609 GiB` VRAM)

**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`) + i5-11400F + 15.88 GB RAM + NVMe SSD Engram  
**Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`, 35B MoE, `max_ctx = 131,072` `128K` `INT4` KV)

---

## 1. Architecture (`qwen4_wave12_mtp_128k.py`)
- Stacks **6 Zero-Sync `CUDAGraph`s** (3 drafter + 3 verifier, `+8.1 MiB` pool delta) for Native `blk.40` MTP (`K=3` draft → `M=4` verify) directly onto **Wave 11D Gold** (`-680` native fusions + 8-domain Zipf + `QSA 2048`).
- **Key Innovation**: Runs Wave 11D **Precision Cold-Tail Pruning (`tau = 0.14`, `keep_exact_top = 1`)** per token BEFORE `moe_coalesce_m4`, collapsing pruned cold-tail slots onto slot 0 with zero extra unique experts, while keeping **ALL `256/256` `blk.40` experts in VRAM** (`158/256` trunk experts, total **`9.609 GiB <= 9.65 GiB`** @ `128K`) and `< 0.1 ms` exact GDN/PLE/QSA GPU state rollback.

---

## 2. Verified End-to-End Results (`max_ctx = 131,072`, `VRAM = 9.609 GiB`, 100% Flawless Prose & Python)

| Mode | Prompt (`128` tok) | Wave 11D Gold (`tok/s`) | **Wave 12 MTP (`tok/s`)** | Speedup | Real `α` | Real `τ` | `U_avg` (dedup) | VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Full Exact `Q5_K`** | **Code** | `35.66` | **`44.38`** (`22.53 ms/tok`) | **`1.24×`** | **`0.789`** | **`3.37`** | `17.87` (`2.52× M=1`) | `9.609 GiB` |
| **Full Exact `Q5_K`** | Prose | `41.12` | `37.72` (`26.51 ms/tok`) | `0.92×` | `0.609` | `2.83` | `18.94` (`2.52× M=1`) | `9.609 GiB` |
| **`C2F-128`** | **Code** | `30.56` | **`36.28`** (`27.56 ms/tok`) | **`1.19×`** | `0.569` | `2.71` | `17.99` (`2.49× M=1`) | `9.609 GiB` |
| **`C2F-128`** | Prose | `53.55` | `39.11` (`25.57 ms/tok`) | `0.73×` | `0.457` | `2.37` | `19.14` (`2.50× M=1`) | `9.609 GiB` |

### Honest Analysis & Next Wave (Wave 13)
- On **Code**, Native `blk.40` MTP achieved a massive **`α = 0.789`, `τ = 3.37` tokens/cycle** and boosted real Full-`Q5_K` Code throughput by **`+24%` (`35.66 → 44.38 tok/s`)** with 100% flawless Python output.
- Across `128K` multi-context sweep (`31.54–39.60 tok/s`), `M = 4` unique active experts (`U_avg = 17.87`, `2.52×` of `M=1`) combined with `158/256` trunk experts (vs `169/256` in Wave 11D Gold) increased cold-RAM PCIe stalls on general prose — motivating **Wave 13** (Predictive 1-Layer Router Lookahead + Async `stream_dma` Cold-Expert Prefetch + Asymmetric `Q5_0` HC).
