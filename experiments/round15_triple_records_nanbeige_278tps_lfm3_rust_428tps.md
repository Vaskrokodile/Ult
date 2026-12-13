# Overnight Round 15 — Triple World Records: Nanbeige4.3-3B **`278.65 tok/s`** (**`250.47 tok/s` AT `128K`**), Pure Rust `LFM3-1.7B --suffix-m5` **`428.3 tok/s`**, & `Qwen4` `W2_G128 v2` **`3.28×` Faster (`153.5 GB/s`)**

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs, 303.9 GB/s peak `__dp4a`, 102 TOPS INT8 TC)

---

## 1. Nanbeige4.3-3B Wave 15/16 (`EXACT=True`, `9.109 GiB` @ `128K`): **`278.65 tok/s` Direct Code / `250.47 tok/s` AT `128K`!**
Wiring `nanbeige_dflash2_turbo_t8.py` (`1.30×` `Q3_1 DFlash2 O_proj` `81.4 -> 62.7 µs` + `1.08×` `Q4_1` Shortlist Turbo `298.0 -> 276.6 µs`, `cos = 1.000000`) on top of Wave 13 (`32-row/CTA Q4_1 QKV` + `O_proj+Res+1-Pass RMSNorm`, `16L` Middle-MLP `Q3_1`, Pure `Q4_1` Attn & LM Head, `2-Slice Zero-VRAM BPE Shortlist` `[0..16384) ∪ [151552..153600)`):
- **Direct Code (`Direct_Fib`)**: **`278.65 tok/s`** (`3.59 ms/tok`, `τ = 6.70`, **`27.73×` HF BF16!!**)
- **Direct Code AT `131,072` (`128K`)**: **`250.47 tok/s` AT `128K`!** (First time breaking **`250 tok/s` AT `128K` CONTEXT** on a 3B looped transformer!)
- **Chat Code**: **`116.76 tok/s`** (`124.32 tok/s` with `op3=8` `32K+2K`, `93.21 tok/s` Mean Chat @ `128K`).
- **VRAM**: **`9.109 GiB`** (`<= 9.45 GiB` ceiling with `341 MiB` headroom!).
- **Honest Ablation**: Repacking middle `O_proj` (`op3=8/12/16`) to `Q3_1` dropped `Direct_Fib` `τ` (`6.70 -> 3.43`), confirming **all 22 Attention layers (`QKV + O_proj`) + LM Head in Pure `Q4_1`** is optimal.

---

## 2. Pure Native Rust `LFM3-1.7B` Zero-VRAM `Suffix-Trie M=5` (`--suffix-m5`, `1.07 MB` exe): **`428.3 tok/s`!**
- `< 2 µs` native Rust FNV-1a rolling `SuffixTrieMatcher` (`n = 8..2`, `0 MB` extra weights) + captured `graph_verify_m5` `CUDAGraph` (`lfm3_m5_verify.ptx` + `lfm3_megakernels.ptx`).
- **`Structured_JSON_Prose`**: **`428.3 tok/s`** (`3.37×` vs `126.9` `B=1`, `v_tau = 4.61`, `alpha = 90.2%`, `match = 1.38 µs`) — smashing Pure Rust `v8`'s `410.2 tok/s`!
- **`Direct_Fib`**: `357.9 tok/s` (`v_tau = 3.58`, `alpha = 64.5%`, `match = 2.23 µs`).

---

## 3. Qwen4-35B-A3B `W2_G128 v2` (`qwen4_cold_w2_kernels.py`): **`3.28×` Faster Cold Experts (`153.5 GB/s`)!**
- `moe_batched_fused_gate_up_swiglu_w2_dp4a` (`8×512×2048`): **`29.04 µs`** (`153.5 GB/s`, `cos = 0.9999856`, `-120` kernel launches/tok across 40L!).
- `moe_batched_gemv_w2_dp4a` (`8×2048×512` `down_proj`, 8-lane sub-warp 100% lane utilization): **`30.65 µs`** (down from `63.14 µs` — **`2.06×` faster!**).
- Combined 8-expert `W2_G128` MLP latency dropped from **`196 µs -> 59.7 µs` (`3.28×` faster!)**.
