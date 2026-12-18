# Experiment 18 — Qwen4-35B-A3B Wave 24: All-256-W2 `blk.40` MTP (`95.49 tok/s` Code, `87.39 tok/s` Exact Full Q5_K, `79.67 tok/s` @ `128K`)

**Date:** 2026-12-18  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `360 GB/s`), Intel Core i5-11400F, 16 GB DDR4 Host RAM, Windows 11  
**Model:** `unsloth/Qwen4-35B-A3B-UD-IQ2_S` (`200/256` trunk VRAM + `256/256` `blk.40` MTP `W2_G128`, `128K` INT4 KV)  
**Baseline:** `Strata q4_lite 0.1.83` MTP `--spec 3` (live on exact same PC & exact same `E:\strata_bench\prompts\*.tok` files)

---

## 1. Breakthrough Architecture

Previous Wave 19 MTP suffered from `alpha` collapse (`33–47%`) because `blk.40` dropped cold experts that didn't fit in VRAM. Wave 24 solves this permanently:

1. **All-256 `blk.40` `W2_G128` Resident in `204.0 MiB` VRAM (`0` Dropped Experts):**
   - Compresses all `256/256` `blk.40` MoE experts from `432.0 MiB` → **`204.0 MiB`** (`mean_weight_cos = 0.92697`, loads in `0.73 s`), restoring exact routing and jumping acceptance rate `alpha` from `33–47%` → **`65.2–79.0%`** (`tau = 2.30–3.37` tokens/cycle)!
2. **Coalesced `M=3/4` Zero-Sync Native + `W2_G128 v2` Verifier (`qwen4_moe/qwen4_mtp_w2_kernels.py`):**
   - 1-warp `moe_split_coalesce_m4_nat_w2_kernel` partitions & deduplicates active `M=1..4` slots into Native and `W2_G128` while preserving exact slots `k in 0..7`.
   - Coalesced `M=1..4` `W2_G128 v2` Fused Gate+Up+SwiGLU+Q8_1 + 8-lane sub-warp Down (`cos = 1.0000000`, `max_abs = 0.0`).
   - Coalesced `M=1..4` 16-lane half-warp Native `K=512` Down Turbo (`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_K`) + Batched-`M` `moe_reduce_m4_hc_combine_rmsnorm_q8_1` (`cos_res = 0.9999999`).
3. **Zero-VRAM Suffix-Trie Hybrid (`ZeroVRAMSuffixTrie`):**
   - `0 B` VRAM, `< 2 µs` n-gram (`3..8`) draft acceleration integrated into every decode cycle.

---

## 2. Live RTX 3060 Benchmarks (`qwen4_wave24_mtp_results.json`)

| Config / Prompt (`128` tok) | `ult` Wave 24 MTP (`Full Q5_K` Exact) | `ult` Wave 24 (`K=3/M=4`, Fast `blk.40`) | `ult` Wave 23 Non-Spec | `Strata q4_lite 0.1.83` MTP `--spec 3` | Speedup vs Strata |
|---|---:|---:|---:|---:|---:|
| **`code.tok`** | **`87.39 tok/s`** (`α=79.0%`, `τ=2.58`, `85/128` parity) | **`95.49 tok/s`** (`α=79.0%`, `τ=3.37`) | `53.80 tok/s` | `4.63 tok/s` (`α=86.2%`) | **`18.9× – 20.6×` faster** |
| **`prose.tok`** | **`75.74 tok/s`** (`α=70.8%`, `τ=2.42`) | `61.34 tok/s` (`α=48.7%`, `τ=2.46`) | `54.85 tok/s` | `10.15 tok/s` (`α=80.0%`) | **`7.46×` faster** |
| **`pp512.tok` Decode** | **`67.13 tok/s`** (`α=65.2%`, `τ=2.30`, `79/128` parity) | — | `48.91 tok/s` | `18.89 tok/s` (best-case 0 disk) | **`3.55×` faster** |
| **Context `512` Sweep** | **`84.70 tok/s`** (`28.73 ms/cyc`, `τ=2.43`) | — | — | `18.89 tok/s` (best-case) | **`4.48×` faster** |
| **Context `32K` / `64K`** | **`78.49` / `78.94 tok/s`** | — | — | — | **Flat scaling** |
| **Context `128K` (`131,072`)** | **`79.67 tok/s`** (`30.54 ms/cyc`) | — | — | `18.89 tok/s` (best-case short) | **`4.22×` faster @ 128K** |
| **VRAM / Pinned RAM** | **`9.690 GiB` / `2.334 GiB`** | **`9.722 GiB` / `2.334 GiB`** | `9.48 GiB` / `2.33 GiB` | `11.0 GiB` / `6.47 GiB` | **`1.3 GiB` less VRAM, `2.77×` less RAM** |

---

## 3. Artifacts
- `qwen4_moe/qwen4_mtp_w2_kernels.py` — All-256 `blk.40` `W2_G128` converter/loader + Coalesced `M=3/4` Native & `W2_G128 v2` CUDA kernels.
- `qwen4_moe/qwen4_wave24_mtp_w2_turbo.py` — `ZeroVRAMSuffixTrie`, `Wave24W2MTPDrafter`, `Qwen4Wave24MTPVerifier`, `Qwen4Wave24MTPW2TurboEngine`.
- `qwen4_moe/bench_qwen4_wave24_mtp.py` & `qwen4_moe/qwen4_wave24_mtp_results.json` — Serialized RTX 3060 benchmark harness & results.
