<div align="center">
  <img src="assets/ult-banner.svg" alt="ult — Fused NVRTC CUDA Kernels, Zero-Crate Rust Runtime & Audited Local Inference" width="100%" />

  <br /><br />

  <a href="experiments/v0_2_18_wave17_prefill_v3.json"><img src="https://img.shields.io/badge/Ult%20v0.2.18-267%2F267%200%20Spills%20%7C%20C%2B%2B20%2FCUDA-0a0f1e?style=flat-square&labelColor=050812&color=2563eb" alt="Ult v0.2.18" /></a>
  <a href="formal/"><img src="https://img.shields.io/badge/Lean%204.34.1-236%20Theorems%20%7C%200%20Sorry-0a0f1e?style=flat-square&labelColor=050812&color=059669" alt="Lean 4.34.1" /></a>
  <a href="csrc/tools/ult_bin2h.cpp"><img src="https://img.shields.io/badge/CMake%20Build-Zero--Python%20C%2B%2B20-0a0f1e?style=flat-square&labelColor=050812&color=4f46e5" alt="Zero-Python CMake" /></a>
  <a href="docs/V0_2_1_RELEASE_AUDIT.md"><img src="https://img.shields.io/badge/Audit-2026--12--22%20Red--Team%20Hardened-0a0f1e?style=flat-square&labelColor=050812&color=059669" alt="Audited 2026-12-22" /></a>
  <a href="docs/SOTA_KERNEL_COMPARISON.md"><img src="https://img.shields.io/badge/SOTA%20Review-vs%20llama.cpp%20%2F%20vLLM%20%2F%20Strata-0a0f1e?style=flat-square&labelColor=050812&color=7c3aed" alt="SOTA Comparison" /></a>

  <p>
    <a href="#quick-launch"><strong>Quick Launch</strong></a> ·
    <a href="#audited-headline-benchmarks"><strong>Benchmarks</strong></a> ·
    <a href="docs/V0_2_1_RELEASE_AUDIT.md"><strong>v0.2.1 Release Audit</strong></a> ·
    <a href="docs/AOT_ARCHITECTURE.md"><strong>AOT C++/CUDA</strong></a> ·
    <a href="experiments/honest_audit_2026_12_18.md"><strong>Honesty Audit</strong></a> ·
    <a href="docs/REDTEAM_BUG_AUDIT.md"><strong>Red-Team Audit</strong></a> ·
    <a href="docs/SOTA_KERNEL_COMPARISON.md"><strong>SOTA Comparison</strong></a> ·
    <a href="AGENTS.md"><strong>Agent Manual</strong></a>
  </p>
</div>

---

## Audited Headline Benchmarks

Every number below is **median-timed, non-collapsed (automated Degeneration Gate PASS), and Held-Out Perplexity (PPL) / KL-verified on a single consumer NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)** following our [2026-12-18 Engineering & Honesty Audit](experiments/honest_audit_2026_12_18.md).

> [!IMPORTANT]
> **Full Transparency on Retired Claims:** Earlier versions of this README reported inflated numbers from unverified autonomous sprints (including Nanbeige `278.65 tok/s` pure-whitespace collapse, LFM3 `710.0 tok/s` repetition loops & `PPL=80.0` `alien_v8`, Qwen4 `cos=1.0000` misapplied to lossy modes + a `QSA=512` tail-truncation bug, and FlashFactor stale pre-Monarch `122.6M` param counts). All of those bugs have been fixed, all invalid numbers have been removed, and every metric below separates **Exact / High-Fidelity** from **Lossy Speed Modes** and **Real Prefill** from **Synthetic-KV Bandwidth Microbenchmarks**. See [experiments/honest_audit_2026_12_18.md](experiments/honest_audit_2026_12_18.md) for the complete before/after changelog.

| Track / Model | High-Fidelity Non-Spec (`B=1`, Median) | Verified Speculative (`B=1`, Median) | Real Long Context (`B=1`) | Synthetic-KV `128K` Bandwidth *(microbench only)* | Measured Quality (Held-Out PPL / KL) |
|---|---:|---:|---:|---:|---|
| **[`LFM3-1.7B`](inference/)** (`alien_w4a16` Exact SiLU + INT8 Split-KV) | **`224.3 tok/s`** (`3.92×` BF16 `57.3`, `3.63 GB` VRAM) | **`382.4 tok/s`** code-edit · `226.2` code-gen · `200.3` prose (`6/6 EXACT=True`) | **`202.3 tok/s` @ `16K`** (`3,900` prefill, **`PASS`** needle) · `200.6` @ `4K` | `150.2 tok/s` Exact Full-Scan · `240.4` Quest-32 | **`PPL = 31.43`** (`+4.49` vs BF16 `26.95`, `DEGEN_PASS=True`) |
| **[`Qwen4-35B-A3B`](qwen4_moe/)** (`UD-IQ2_S`, Fixed `QSA=2048`, Full `Q5_K`) | **Tier 1 Exact Native (`K=8`):** **`51.60 tok/s`** Prose (`4.39×` Strata `11.75`) · **`27.13`** Code | *(Lossy W24 MTP `78.5–96.7` has `exact_match=false` due to FP order drift)* | **Lossy `W2_G128` Chunked Prefill:** `767.2` @ `512` · `1,248.8` @ `4K` · `1,121.5` @ `16K` · `0.372 s` Prefix Cache (`cos=1.0`) | `86.08 tok/s` Pure Rust R4 (`PLE_SSD=ON`, lossy W2) | **Tier 1:** `PPL = 11.02` (ref) · **Tier 2 (`W2+K8`):** `PPL = 9.87` (`KL=0.128`, `cos=0.957`, `66.9` Prose / `42.8` Code) · **Tier 3 (Lossy):** `PPL = 12.25` (`KL=0.206`, `72.4` Prose / `64.3` Code) |
| **[`Nanbeige4.3-3B`](nanbeige_engine/)** (Pure `Q4_1`, `mlp_q3=0`) | `79.10 tok/s` (Rust non-spec; `12.71` HF BF16) | **`113.39 tok/s`** median (`143.68` FibDP · `125.37` Hash · `113.39` ChatCode · `101.29` Math · `83.92` Prose) | `9.41 GiB` VRAM (`128K` INT4 KV allocated) | `31.24 ms/cyc` (`40pg` Quest = `1,280` tok) | **`PPL = 5.0338`** (`+0.85%` vs BF16 `4.9914`, `KL=0.328`, **`100%` dynamically verified `exact_match=True` `128/128`**, `5/5 DEGEN_PASS`) |
| **[`FlashFactor v3`](training/)** (Training, synthetic 256-vocab LM, matched LR `1.2e-3`) | **Same-param `122.57M` `FlashFactor-v2`:** `16,612 tok/s` (`1.10×` Dense), `-37.5%` VRAM | **`FF-v3-Monarch-Polar` (`22.53M` actual params):** `23,567 tok/s` *(vs param-matched `22.49M` Dense `53,837 tok/s`)* | — | — | **16-batch held-out `val_loss`:** `FlashFactor-v2` `1.3888` vs Dense `1.5978` · Monarch `1.2860` vs `22.5M` Dense `1.4672` (`21/21` tests pass) |

> [!NOTE]
> **Ult v0.2.18 (Wave 17) — Prefill V3: Zero-Padding `K=128` 2-Stage `cp.async.ca` Pipeline, `32×32` `128t` Warp Tile (`float4 sm_ws`), INT32 Scale-Folded `Q6_K_SoA`, `ldmatrix.x4.trans` FlashAttn TC & 236 Lean 4.34.1 Theorems (2026-12-23):** Raw data in [experiments/v0_2_18_wave17_prefill_v3.json](experiments/v0_2_18_wave17_prefill_v3.json) (**`267/267` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 80/80` incl. `32/32` `wave17_prefill_v3_exact`, `ult_server_tests 13/13`, `pytest 32/32`, `cargo 10/10`, **14 Lean modules / 236 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **DLL Microbenchmark vs Wave 16 (`14/14 cos=1.0000000` / `eq=True`):** `q6k LFM3 M=512` **`1,023.49 → 772.10 µs` (`1.33×`)** · `q6k LFM2 M=512` **`324.10 → 255.49 µs` (`1.27×`)** · `qkvg LFM3 M=512` **`254.98 → 212.99 µs` (`1.20×`)** · `q4k LFM2 M=512` **`220.16 → 187.39 µs` (`1.17×`)** · `q6k LFM3 M=128` **`1.17×`** · `q4k LFM3 M=512` **`1.15×`** · `qkv LFM2 M=512` **`1.14×`** · `swiglu LFM3 M=512/128` **`1.07×/1.06×`** (`eq=True`).
> - **Live Interleaved 3-Pair Prefill A/B vs Wave 16 (`6/6` configs WIN, `6/6 match=EXACT`, `2/2` Pulse parity `EXACT 64/64`, desktop GPU load `96%→100%`):**
>   - **`LFM2-350M-Q4_K_M`** *(same-session `llama-bench`: `pp128=12,856 ± 4,876`, `pp512=21,344 ± 3,470`, `pp2048=23,229 ± 380`)*: `pp128` **`11,637 → 20,068 tok/s` (`+72.45%`, `1.56×` llama-bench, `cos=0.999849`)** · `pp512` **`24,294 → 29,634 tok/s` (`+21.98%`, 3/3 pairs WIN, max `32,489`, `1.39×` llama-bench, `cos=0.999864`)** · `pp2048` **`22,748 → 26,456 tok/s` (`+16.30%`, 3/3 pairs WIN, max `32,113`, `1.14×` llama-bench, `cos=0.999747`)**.
>   - **`LFM3-1.7B-Q4_K_M`:** `pp128` **`4,879 → 5,311 tok/s` (`+8.84%`, `cos=0.999178`)** · `pp512` **`5,707 → 6,341 tok/s` (`+11.12%`, max `6,547`, `cos=0.999810`)** · `pp2048` **`5,332 → 5,997 tok/s` (`+12.48%`, max `6,402`, `cos=0.999723`)**.

> [!NOTE]
> **Ult v0.2.17 (Wave 16) — Hybrid Bit-Exact `M=16` Dispatch (`TC-B v2` INT8 Tensor Cores for `K > 2048` + Hardened Persistent DP4A for `K <= 2048`) & 231 Lean 4.34.1 Theorems (2026-12-23):** Raw data in [experiments/v0_2_17_wave16_tcb_m16_int8_tc.json](experiments/v0_2_17_wave16_tcb_m16_int8_tc.json) (**`263/263` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 79/79` incl. `23/23` `wave16_tcb_m16_int8_tc_bit_exact diff=0`, `ult_server_tests 13/13`, `pytest 32/32`, `cargo 10/10`, **14 Lean modules / 231 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **Split-K Register-Direct INT8 TC (`TC-B v2`, `include/ult/quant/tcb_m16.cuh`):** `b`-outer coalesced `ldg_u4_cs` into XOR-swizzled warp-private SMEM (`16,384 B`, **no 100 KiB carveout**, `REG:76, STACK:0`, 2 barriers total per 8-row tile, exact B=1 warp-first then `c` XOR-butterfly reduction). Routed to `K > 2048` (`ffn_down`), while `K <= 2048` stays on persistent zero-barrier DP4A (hoisted Q4_K nibble masks, `g`-outer `Q6_K_SoA`, and fixed **1× weight-read** `fused_qkv_gate_gemv_m16_kernel`).
> - **Interleaved DLL Microbenchmark vs Wave 15 (`8/8 exact=True`, `min_speedup=0.994×`):** `LFM2 ffn_dn Q4K 1024×4608` **`47.10 → 27.14 µs` (`1.74×`, `56.3 → 97.8 GB/s`)** · `LFM2 ffn_dn Q6K` **`57.86 → 33.79 µs` (`1.71×`, `114.9 GB/s`)** · `LFM3 ffn_dn Q4K 2048×7680` **`116.74 → 69.63 µs` (`1.68×`, `127.1 GB/s`)** · `LFM3 ffn_dn Q6K` **`138.24 → 100.35 µs` (`1.38×`, `128.7 GB/s`)** · `LFM2 conv_in Q4K` **`27.65 → 25.09 µs` (`1.10×`)** · `LFM3 conv_in` `1.00×` · `LFM2 lm_head M16` `0.99×` · `LFM3 lm_head M16` `1.12×` (`177.1 GB/s`).
> - **Live Interleaved 3-Pair A/B vs Wave 15 (`150/150 EXACT`, desktop GPU load ramped `22%→96%`, `llama-bench` LFM2 `tg128=319.50 ± 87.20`):** `Pulse / M4` normalized ratio on `m16>0` runs won **`4/5` configs**: `LFM2 ctx=0` **`+23.08%`** (raw Pulse `1,046.39 → 1,175.39 +12.33%`), `LFM2 ctx=4096` **`+1.88%`**, `LFM3 ctx=4096` **`+6.34%`**, `LFM3 ctx=8192` **`+2.65%`** (raw Pulse `255.78 → 268.69 +5.05%`); `LFM3 ctx=0` dipped `-2.67%` during mid-run GPU contention (`B=1 -3.45%, M=4 -10.22%`).

> [!NOTE]
> **Ult v0.2.16 (Wave 15) — Templated B=1 GQA Split-KV Overhaul (2-Pair Epilogue + `active == 1` Fast Path), Linear-Chain `M=4` Split-KV Suffix Spec, 8K LFM3 Context & 226 Lean 4.34.1 Theorems (2026-12-23):** Raw data in [experiments/v0_2_16_wave15_b1_m4_gqa_splitk.json](experiments/v0_2_16_wave15_b1_m4_gqa_splitk.json) (**`263/263` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 78/78` incl. `36/36` Wave 14 + `133/133` Wave 15 `diff=0`, `ult_server_tests 13/13`, `pytest 32/32`, `cargo 10/10`, **14 Lean modules / 226 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **Templated B=1 GQA Split-KV (`gqa_splitk_f16_stage1_fast_kernel<64,2>/<128,4>`):** **`REG:56, STACK:0, SHM:8960/10368 B`** (4 CTAs/SM default 48 KiB SMEM, 2-pair simultaneous epilogue, branch-free `#pragma unroll 2` `<64,2>` loop, `active == 1` direct-to-Q8_1 fast path + Stage 2 `<true>` early return).
> - **Interleaved 3-Pair A/B vs Wave 14 (`0cbd860`, **`120/120 EXACT`**, desktop GPU contention `26%→98%`, same-session `llama-bench` LFM2 `tg128=329.32 ± 17.57`):**
>   - **B=1 (`4/4` groups WIN):** `LFM2 ctx=0` **`+2.39%`**, `ctx=4096` **`+1.31%`** · `LFM3 --chat ctx=0` **`+1.24%`**, `ctx=4096` **`+0.36%`**.
>   - **`M=4` Suffix Spec at `ctx=4096` (`10/10` cases WIN!):** **`LFM2`** **`+13.60%` mean** (`rag_copy 1,008.67 → 1,255.14 +24.44%`, `json_repeat +17.00%`, `code_edit +14.44%`, `multi_branch_code +10.39%`) · **`LFM3 --chat`** **`+7.11%` mean** (`code_edit 279.30 → 305.74 +9.47%`, `rag_copy +8.58%`, `multi_branch_code +8.32%`). *(Pulse `4/4` groups WIN: `+0.39%` to `+1.80%`.)*
> - **`LFM3-1.7B --chat` at `ctx_fill=8192` (`max_ctx=10240`, `1,311.1 MiB` VRAM, `10/10 EXACT`!):** **B=1 `5/5` WIN** (`175.49–175.65 → 175.80–189.98`) · **`M=4` `5/5` WIN (`+10.03%` to `+18.11%`!)**: `code_edit 269.15 → 317.88 (+18.11%)`, `open_prose 188.16 → 217.75 (+15.73%)`, `rag_copy 297.32 → 338.42 (+13.82%)`, `json_repeat +10.13%`, `multi_branch_code +10.03%`.

> [!NOTE]
> **Ult v0.2.15 (Wave 14) — Bit-Exact 2-Stage GQA-Shared Split-KV Tree Attention (2-Pair Epilogue + `active == 1` Fast Path), TC-Prefilled `--ctx-fill` Pulse Suite & 222 Lean 4.34.1 Theorems (2026-12-23):** Raw data in [experiments/v0_2_15_wave14_gqa_tree_splitk.json](experiments/v0_2_15_wave14_gqa_tree_splitk.json) (**`257/257` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 77/77` incl. `36/36` `wave14_gqa_tree_splitk_bit_exact diff=0`, `ult_server_tests 13/13`, `pytest 32/32`, `cargo 10/10`, **14 Lean modules / 222 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **Interleaved A/B vs Wave 13 (`6da240b`, 3-pair median, real ~2K/~4K RAG prompts, `4/4` WIN):** **`LFM2 ~4K RAG`** **`806.95 → 957.25 tok/s` (`+12.9%`, `1.129×`)** · **`LFM2 ~2K RAG`** **`889.38 → 947.57 tok/s` (`+5.6%`, `1.056×`)** · **`LFM3 ~4K RAG --chat`** **`321.80 → 376.38 tok/s` (`+12.5%`, `1.125×`, `97.6%` `2K→4K` retention vs W13 `-16.3%`!)** · **`LFM3 ~2K RAG --chat`** `384.60 → 385.51 tok/s` (`+0.3%`).
> - **`Ult-Pulse v3` Long-Context Matrix (`30/30` cases `EXACT` across `ctx_fill={0, 2048, 4096}`!):**
>   - **`ctx_fill=0`:** `LFM2` `B=1 915.07 tok/s` (`1.624× llama-bench tg128=563.30 ± 9.37`), `multi_branch_code 2,282.79` (`2.50×`), `rag_copy 2,249.40` (`2.47×`), `code_edit 1,624.47` (`1.77×`), `json_repeat 1,620.67` (`1.76×`) · `LFM3 --chat` `B=1 232.84`, `code_edit 556.80` (`2.39×`), `json_repeat 476.71` (`2.04×`), `multi_branch_code 248.44` (`1.06×`).
>   - **`ctx_fill=2048`:** `LFM2` `multi_branch_code` **`2,059.00` (`3.63×` B=1, `1.75×` M4)**, `rag_copy 1,959.75` (`3.29×`) · `LFM3 --chat` `rag_copy` **`530.13` (`2.79×` B=1, `1.30×` M4)**, `code_edit 294.84` (`1.94×`).
>   - **`ctx_fill=4096` (`SWA=4096` Path 2 Ring!):** `LFM2` `rag_copy` **`2,020.90` (`2.82×` B=1, `1.55×` M4)**, `json_repeat 1,508.58` (`2.29×`), `multi_branch_code 1,486.13` (`2.18×`) · `LFM3 --chat` `rag_copy` **`441.90` (`2.84×` B=1, `1.46×` M4)**, `code_edit 334.07` (`1.85×`, `1.30×` M4), `open_prose 203.79` (`1.19×`). *(Note: desktop GPU contention ramped `1%→97%` mid-run; both `nvidia-smi` endpoints and exact `vs_b1`/`vs_m4` ratios logged in JSON.)*

> [!NOTE]
> **Ult v0.2.14 (Wave 13) — Bit-Exact `M=16` Tree Verify (`Ult-Pulse v3`), 16-Bit Tree Masks, Single-Weight-Read `M=16` GEMVs/`QKV+Gate`/`SwiGLU`/`LM-Head` & 217 Lean 4.34.1 Theorems (2026-12-23):** Raw data in [experiments/v0_2_14_wave13_pulse_v3_m16.json](experiments/v0_2_14_wave13_pulse_v3_m16.json) (**`247/247` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 76/76` incl. 4/4 `wave13`/`pulse_v3` bit-exact, `ult_server_tests 13/13`, `pytest 32/32`, `cargo 10/10`, **14 Lean modules / 217 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **All-Time Record `Ult-Pulse v3` (`M=16`, `10/10 EXACT`, clean `1%` GPU idle, `1,741 MiB` VRAM):**
>   - **`LFM2-350M-Q4_K_M` (`n_gen=96, reps=3`, `5/5 EXACT`):** `multi_branch_code` **`2,297.02 tok/s`** (**`2.56×` B=1, `1.47×` M4, `4.13×` same-session `llama-bench tg128=555.58 ± 8.66`, `m16=7`**) · `rag_copy` **`2,279.21`** (**`2.53×` B=1, `1.39×` M4, `m16=5`**) · `json_repeat` **`1,635.07`** (**`1.81×` B=1, `1.16×` M4, `m16=6`**) · `code_edit` **`1,628.32`** (**`1.80×` B=1, `1.18×` M4, `m16=7`, `la=1`**) · `open_prose` `869.62` (`0.96×` B=1, `m16=0`).
>   - **`LFM3-1.7B-Q4_K_M --chat` (`n_gen=96, reps=3`, `5/5 EXACT`):** `rag_copy` **`573.56 tok/s`** (**`2.49×` B=1, `1.25×` M4, `m16=4`, `64/76` accepted**) · `code_edit` **`556.01`** (**`2.41×` B=1, `1.17×` M4, `m16=4`, `63/82` accepted**) · `json_repeat` **`475.45`** (**`2.06×` B=1, `1.15×` M4, `m16=4`, `56/73` accepted**) · `open_prose` **`265.95`** (**`1.16×` B=1, `1.01×` M4, `m16=1`**) · `multi_branch_code` `246.29` (`1.07×` B=1, `0.97×` M4, `m16=1`).
> - **`B=1` & `pp128` (`2/2 B=1 128/128 EXACT`, `2/2 pp128 EXACT`):** **`LFM2` `B=1` `912.22 tok/s` (`1.642×` `llama-bench`, `286.1 MiB` VRAM)**, **`pp128` `22,628.03 tok/s` (`1.53×` `llama-bench 14,785.59 ± 4,037.63`, `cos_tc=0.999670`)** · **`LFM3` `B=1` `230.78 tok/s` (`1,169.5 MiB` VRAM)**, **`pp128` `6,133.47 tok/s` (`cos_tc=0.999644`)**.

> [!NOTE]
> **Ult v0.2.13 (Wave 12) — Interleaved A/B-Pruned B=1 Roofline Overhaul, 2-Row/Warp `K<=2048 Q4_K`, Tier-192 Default-48K GEMVs, Parallel Warp-0 `SwiGLU` Epilogue, `BM=32` Prefill Wave Balance & 211 Lean 4.34.1 Theorems (2026-12-23):** Raw data in [experiments/v0_2_13_wave12_b1_roofline_prefill.json](experiments/v0_2_13_wave12_b1_roofline_prefill.json) (**`231/231` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 72/72` incl. 3/3 `wave12_*` exact, `ult_server_tests 13/13`, `pytest 32/32`, `cargo 10/10`, **14 Lean modules / 211 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **Same-Session Interleaved A/B vs Wave 11 (`8a64eaa`, Round 2 Shipped):**
>   - **Kernel Microprofile Wins (5-pair interleaved DLL A/B):** `LFM2 ffn_down Q6K 1024x4608` **`+7.26%`** (`18.45 → 17.11 µs`, `227.3 GB/s`; **`+11.12%` in R1**) · `LFM2 ffn_down Q4K 1024x4608` **`+5.61%`** (`12.27 → 11.58 µs`, `229.8 GB/s`) · `LFM3 ffn_down Q4K 2048x7680` **`+3.50%`** (`34.55 → 33.34 µs`, `265.7 GB/s`) · `LFM3 ffn_down Q6K 2048x7680` **`+1.27%` pair** (`281.5 GB/s`) · `LFM3 lm_head` `665.85 µs` (`323.3 GB/s`). *(Pruned regressing `carveout=50` on `<256>` and `q4k_load_header_u4` on `smallk`/general `gemv_q4k_kernel` after R1 A/B caught `-4.2%` to `-15.7%` regressions; reverted dual `sm_wsc[2]` after diff review caught `BM=32` 3→2 CTAs/SM occupancy drop.)*
>   - **Prefill `pp128` (`use_bm32 <= 72`, 3/3 pairs WIN in BOTH rounds!):** **`LFM3 TC-Chunk512`** **`5,411–5,479 → 5,663–5,991 tok/s` (`+4.5%` to `+10.7%`, `match=EXACT`, `cos_tc=0.999644`)** · **`LFM2 TC-Chunk512`** **`21,357.89 tok/s` (`2.10×` same-session `llama-bench pp128 = 10,161.76`, `match=EXACT`, `cos_tc=0.999670`)**.
>   - **End-to-End `B=1` & `Ult-Pulse v2` (`2/2 B=1 128/128 EXACT`, `10/10 Pulse EXACT`):** Round 2 A/B `LFM3 B=1` **`+1.9%` to `+2.2%`** in 2/3 pairs (`218.13` / `217.25 tok/s`); `LFM2 B=1` up to **`917.52 tok/s`** (R2) / **`923.28` (`max=931.72`, R1)**. Final paired gate (`task10423`, desktop GPU load spiked `4%→97%`, `llama-bench tg128=453.11 ± 22.90`): `LFM2 B=1` `769.50 tok/s` (**`1.698×` `llama-bench`**) · `LFM2 Pulse` `rag_copy 2,083.75` (`2.39×`), `multi_branch_code 2,029.21` (`2.51×`), `code_edit 1,191.13` (`la=1`) · `LFM3 --chat Pulse` **`code_edit 553.20` (`2.46×`)**, **`rag_copy 526.48` (`2.31×`)**, **`open_prose 253.81` (`1.12×`)**.

> [!NOTE]
> **Ult v0.2.12 (Wave 11) — Bank-Free B=1 `Q4_K`, Hybrid `256t`/`128t` K-Tiled GEMVs, 2-Row `LFM3` `LM-Head M=8`, Fused Tree Embed+RMSNorm, Scale-Invariant `Ult-Pulse v2` Bandit & 206 Lean 4.34.1 Theorems (2026-12-23):** Raw data in [experiments/v0_2_12_wave11_ktiled256_pulse_bandit.json](experiments/v0_2_12_wave11_ktiled256_pulse_bandit.json) (**`227/227` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 69/69` incl. 4/4 `wave11_*` exact + 2/2 new `pulse_v2_*` tests, `ult_server_tests 13/13`, `pytest 32/32`, `cargo 10/10`, **14 Lean modules / 206 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **All-Time Record `LFM2 B=1` (`128/128 EXACT`, `n_gen=128, reps=5`):** `median = 915.14 tok/s` (`max = 921.09`; `task10193`: `median = 910.71`, **`1.726×` same-session `llama-bench tg128 = 527.53 ± 10.81`**). `LFM3 B=1`: `median = 214.91 tok/s` (`max = 225.70` across runs).
> - **`Ult-Pulse v2` (`10/10 EXACT`, zero `PULSE_DIFF`/`M4_DIFF` — pairwise `i2` fused tree embed+RMSNorm fix + `L==3` ShortConv `tap0` fix!):**
>   - **`LFM2-350M-Q4_K_M` (`n_gen=96, reps=3`, `5/5 EXACT`):** `multi_branch_code` **`2,182.80 tok/s` (`2.75×` B=1, `4.14×` `llama-bench`)** · `rag_copy` **`2,173.98`** (`2.45×` B=1) · `json_repeat` `1,487.25` (`1.69×`) · `code_edit` `1,468.75` (`1.66×`, `la=1`) · `open_prose` **`863.17` (`1.01×` B=1, `1.04×` M4)** in `task10198` (`0.92×` during WDDM ramp in `task10193`).
>   - **`LFM3-1.7B-Q4_K_M --chat` (`n_gen=96, reps=3`, `5/5 EXACT`):** `code_edit` **`575.56 tok/s` (`2.59×` B=1)** · `rag_copy` `532.86` (`2.37×`) · `json_repeat` `433.43` (`2.08×`) · `open_prose` **`252.26` (`1.11×` B=1)** · `multi_branch_code` `234.53` (`1.05×`; bandit now probes `M=8` on LFM3 without false misses).
> - **Microprofile Wins (idle B=1 vs W10):** `LFM2 conv_in Q4K` **`12.09 → 9.48 µs` (`-21.6%`)** · `conv_out Q4K` `9.60 → 8.83 µs` · `ffn_down Q4K` `11.95 → 11.07 µs` · `LFM3 ffn_down Q4K` `33.53 → 32.62 µs` · `LFM3 ffn_down Q6K` `45.51 → 44.13 µs` · `LFM2 lm_head` `177.62 → 174.76 µs`. Hybrid K-tiled `256t` Q4_K (`out>=2048`): `LFM3 ffn_down Q4K` `M4 38.20 µs` (`-3.8%` vs W10 `39.70`), `M8 57.53 µs` (`-2.3%` vs W10 `58.88`). *(Note: `task10198` ended at 58% desktop GPU background load; exact both-run numbers logged in JSON.)*

> [!NOTE]
> **Ult v0.2.11 (Wave 10) — 16-Lane Dual-Row `SmallK` Sub-Warp Kernels, Hoisted-Nibble `Q4_K`, Interleaved Persistent `SwiGLU`, Zero-`M4_DIFF` Fix & 201 Lean 4.34.1 Theorems (2026-12-23):** Raw data in [experiments/v0_2_11_wave10_sub16_hoisted_q4k.json](experiments/v0_2_11_wave10_sub16_hoisted_q4k.json) (**`223/223` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 63/63` incl. 4/4 `wave10_*` exact `diff=0`, `ult_server_tests 13/13`, `pytest 32/32` (`python/` `10/10` + `training/tests` `22/22`), `cargo 10/10`, **14 Lean modules / 201 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **All-Time Record `Ult-Pulse v2` (`10/10` EXACT — `LFM3 open_prose M4_DIFF` eliminated via exact `(0, 32, 64, 96)` QK-Norm FP32 order!):**
>   - **`LFM2-350M-Q4_K_M` (`n_gen=96, reps=3`, `5/5 EXACT`, exit 0):** `multi_branch_code` **`2,236.25 tok/s`** (**`+11.1%` vs W9, `2.46×` B=1, `1.42×` M4, `4.07×` same-session `llama-bench`**) · `rag_copy` **`2,205.06`** (**`+9.5%` vs W9, `2.42×` B=1, `1.43×` M4, `4.01×` `llama-bench`**) · `json_repeat` **`1,637.65`** (`+0.1%`, `1.79×` B=1) · `code_edit` **`1,442.57`** (**`+2.0%` vs W9, `1.58×` B=1**) · `open_prose` `895.56` (`-0.5%`, `1.00×`).
>   - **`LFM3-1.7B-Q4_K_M --chat` (`n_gen=96, reps=3`, `5/5 EXACT`, exit 0):** `code_edit` **`576.17 tok/s`** (**`+1.3%` vs W9, `2.46×` B=1, `1.22×` M4**) · `rag_copy` `537.37` (`-0.9%`, `2.38×` B=1) · `json_repeat` `462.85` (`-2.3%`, `2.04×` B=1) · `open_prose` **`259.19`** (**`EXACT`, zero `M4_DIFF`**, `1.15×` B=1) · `multi_branch_code` `246.42` (`-2.2%`, `1.12×` B=1).
> - **Warm Microprofile Wins vs Wave 9:** `LFM2 lm_head M=8` **`291.24 → 191.70 µs` (`-34.2%`, `290.0 GB/s`, `+51.9%` BW!)** · `LFM2 lm_head M=4` `186.79 → 182.22 µs` (`305.0 GB/s`) · `LFM2 conv_in Q4K M=8` **`17.10 → 12.87 µs` (`-24.7%`)** · `LFM2 ffn_down Q4K M=8` **`29.38 → 26.44 µs` (`-10.0%`)** · `LFM3 conv_in Q4K M=8` **`37.93 → 34.02 µs` (`-10.3%`)** · `LFM3 conv_out Q4K M=4` **`12.09 → 11.02 µs` (`-8.9%`)**. `B=1 ctx=0` (5-rep parity, `EXACT 128/128`): `LFM2` `median=903.13` (`max=919.79`, **`1.644×` same-session `llama-bench tg128=549.21 ± 1.67`**; Pulse B=1 `897–914`), `LFM3` `median=208.73` (`max=222.31`; Pulse B=1 `221–235`).

> [!NOTE]
> **Ult v0.2.10 (Wave 9) — Bit-Exact Transposed Multi-Token Warp Reduction, `256`-Thread Zero-SMEM-Loop Register-Argmax `LM-Head`, Streaming `x0..x3` `Q6_K_SoA`, 2-Rows/Warp `M=4` K-Tiled GEMVs & 196 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_10_wave9_transposed_argmax256.json](experiments/v0_2_10_wave9_transposed_argmax256.json) (**`217/217` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 59/59` incl. 4 `wave9_*` BIT-EXACT `diff=0` suites across `M=1..8` & odd shapes, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 196 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **All-Time Record `Ult-Pulse v2` (`LFM2` breaks `2,000 tok/s`! `LFM3` reaches `568.72 tok/s`! `10/10` Pulse EXACT vs B=1):**
>   - **`LFM2-350M-Q4_K_M` (`n_gen=96, reps=3`, `5/5 EXACT`):** `rag_copy` **`2,014.22 tok/s`** (**`+20.2%` vs W8, `2.22×` B=1, `1.29×` M4, `3.63×` `llama-bench`**) · `multi_branch_code` **`2,012.88`** (**`+20.9%` vs W8, `2.22×` B=1, `1.23×` M4**) · `json_repeat` **`1,635.29`** (**`+19.5%` vs W8, `1.80×` B=1**) · `code_edit` **`1,414.56`** (**`+15.0%` vs W8, `1.56×` B=1**) · `open_prose` `900.35` (`0.99×`, `m8=0`).
>   - **`LFM3-1.7B-Q4_K_M --chat` (`n_gen=96, reps=3`, `4/5` suite EXACT; `open_prose` standalone `EXACT 96/96`):** `code_edit` **`568.72 tok/s`** (**`+11.5%` vs W8, `2.39×` B=1, `1.21×` M4**) · `rag_copy` **`542.13`** (**`+10.4%` vs W8, `2.28×` B=1, `1.17×` M4**) · `json_repeat` **`473.72`** (**`+12.1%` vs W8, `2.03×` B=1, `1.15×` M4**) · `open_prose` **`267.45`** (`+1.4%`, pre-existing `M4_DIFF` / standalone `--verify-pulse-parity EXACT 96/96, 273.48 tok/s`) · `multi_branch_code` **`252.07`** (`+0.7%`, `1.06×` B=1).
> - **20/20 Microprofile Cells Improved vs Wave 8 (zero regressions):** `LFM2 lm_head M=8` **`448.71 → 291.24 µs` (`1.54×`, `REG:53→44`)**, `M=4` **`268.44 → 186.79 µs` (`1.44×`, `297.5 GB/s`)** · `LFM3 lm_head M=8` **`1,030.99 → 729.02 µs` (`1.41×`, `295.0 GB/s`, `REG:63→58` @256t)**, `M=4` **`679.27 → 669.09 µs` (`321.4 GB/s`)** · `LFM2 ffn_down Q6K M=4` **`28.71 → 18.99 µs` (`1.51×`)** · `LFM3 ffn_down Q6K M=4` **`71.65 → 49.14 µs` (`1.46×`)** · `LFM2 conv_in Q4K M=4` **`14.83 → 10.31 µs` (`1.44×`)** · `LFM3 conv_in Q4K M=8` **`52.19 → 37.93 µs` (`1.38×`)**. `B=1 ctx=0` (`n_gen=128, reps=3`): **`LFM2` `937.23 tok/s` (`1.689×` same-session `llama-bench tg128=554.90 ± 8.10`, `EXACT 128/128`)**, **`LFM3` `238.15 tok/s` (`EXACT 128/128`)**.

> [!NOTE]
> **Ult v0.2.9 (Wave 8) — `M=8` Persistent + Register-Tight `LDS.128`/`LDS.64` Overhaul, Compact `SmemQ8Int4Swiz32` (Full 64 KiB L1), 2-Rows/Warp `K`-Tiled `M=8` & 191 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_9_wave8_m8_overhaul.json](experiments/v0_2_9_wave8_m8_overhaul.json) (**`217/217` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 55/55` incl. 4 `wave8_*` BIT-EXACT `diff=0` suites across `M=4,5,6,7,8`, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 191 theorems / `0` sorry / `0` warnings / `0` custom axioms**):
> - **All-Time Record `Ult-Pulse v2` (`LFM3` breaks `500 tok/s`! `10/10` Pulse EXACT vs B=1):**
>   - **`LFM3-1.7B-Q4_K_M --chat` (`n_gen=96, reps=3`):** `code_edit` **`510.05 tok/s`** (**`2.18×` B=1**, `1.12×` M4, **`+8.3%` vs W7**) · `rag_copy` **`490.95`** (**`2.10×` B=1**, `1.12×` M4, **`+8.9%` vs W7**) · `json_repeat` **`422.68`** (**`1.81×` B=1**, `1.06×` M4, **`+7.4%` vs W7**) · `open_prose` **`263.66`** (`1.11×`, pre-existing `M4_DIFF` / Pulse `EXACT 96/96` via `--verify-pulse-parity`) · `multi_branch_code` **`250.21`** (`1.07×`).
>   - **`LFM2-350M-Q4_K_M` (`n_gen=96, reps=3`, `5/5 EXACT`):** `rag_copy` **`1,676.43 tok/s`** (**`1.83×` B=1**, `1.10×` M4, **`+6.1%` vs W7**) · `multi_branch_code` **`1,665.54`** (**`1.82×` B=1**, `1.10×` M4, **`+3.0%` vs W7**) · `json_repeat` **`1,368.08`** (`1.50×`, `+1.2%`) · `code_edit` **`1,230.52`** (`1.35×`, `+1.0%`) · `open_prose` `902.37` (`0.99×`, `-2.2%` B=1 variance, `m8=0`).
> - **`M=8` Kernel Microprofile Speedups (`1.23×–1.85×`!):** `LFM3 ffn_down Q6K` **`130.20 → 70.41 µs` (`1.85×`, faster than M=4!)** · `LFM2 conv_out Q4K` **`16.64 → 10.18 µs` (`1.63×`)** · `LFM3 ffn_down Q4K` **`102.31 → 64.77 µs` (`1.58×`)** · `LFM2 conv_in Q4K` **`30.35 → 19.77 µs` (`1.54×`)** · `LFM2 ffn_down Q6K` **`46.97 → 34.37 µs` (`1.37×`)** · `LFM3 conv_in Q4K` **`68.98 → 52.19 µs` (`1.32×`)** · `LFM3 lm_head` **`1,138.05 → 1,030.99 µs` (`1.10×`, `REG:114→63`)**. `B=1 ctx=0` (`n_gen=128, reps=3`): `LFM2` **`922.19 tok/s` (`1.669×` same-session `llama-bench tg128=552.57 ± 6.82`, `EXACT 128/128`)**, `LFM3` **`233.84 tok/s` (`EXACT 128/128`)**.

> [!NOTE]
> **Ult v0.2.8 (Wave 7) — Bank-Free `SmemQ8Int4Swiz64` + K-Tiled `M=4` GEMVs (`Q4_K`, `Q6_K_SoA`, `QKV+Gate`, `SwiGLU`), 4-CTA/SM `M=8` SwiGLU & 186 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_8_wave7_m4_int4swiz_ktiled.json](experiments/v0_2_8_wave7_m4_int4swiz_ktiled.json) (**`213/213` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 51/51` incl. 3 `wave7_*` `M=4` BIT-EXACT `diff=0` suites across all 4 tokens, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 186 theorems / `0` sorry / `0` warnings / `0` custom axioms**, Red-Team self-audit PASS):
> - **All-Time Record `M=4` & `Ult-Pulse v2` (10/10 Pulse cases & 10/10 `M=4` cases improved vs W6!):**
>   - **`LFM2-350M-Q4_K_M` (`5/5 EXACT`):** `multi_branch_code` **`1,616.87 tok/s`** (`1.77×` B=1, `1.07×` M4, **`+5.1%` vs W6**, `M4: 1,516.85 +6.2%`) · `rag_copy` **`1,579.41`** (`1.73×`, `M4: 1,525.90 +4.1%`) · `json_repeat` **`1,351.43`** (`1.47×`, **`+5.0%` vs W6**) · `code_edit` **`1,218.57`** (`1.35×`, **`+10.1%` vs W6**, `M4: 1,258.72 +5.3%`) · `open_prose` **`922.45`** (`1.01×` M4).
>   - **`LFM3-1.7B-Q4_K_M --chat` (`5/5` Pulse EXACT vs B=1):** `code_edit` **`470.76 tok/s`** (`1.99×` B=1, `1.06×` M4, **`+4.6%` vs W6**, **`M4: 442.52 +14.1%`**) · `rag_copy` **`450.90`** (`1.89×`, **`+4.2%`**, **`M4: 427.56 +13.1%`**) · `json_repeat` **`393.74`** (`1.65×`, **`M4: 393.40 +11.7%`**) · `open_prose` **`265.42`** (`1.13×`, `M4_DIFF` / Pulse EXACT) · `multi_branch_code` **`252.92`** (`1.06×`, **`+4.8%`**).
> - **`M=4` Resource Wins & `B=1` Sanity:** `q4k_m4_smem REG:80→55/54`, `q6k_soa_m4_smem<false> REG:80→56 / SMEM:24,576→10,240 B`, `q4k/q6k_m4_ktiled` replace `SHARED:0` global thrashing w/ 10,240 B bank-free `SmemQ8Int4Swiz64[4]` + default 64 KiB L1; `B=1 ctx=0` `LFM2` **`919.06 tok/s` (`1.649×` same-session `llama-bench tg128=557.50 ± 7.81`, `EXACT 128/128`)**, `LFM3` **`234.33 tok/s` (`EXACT 128/128`)**.

> [!NOTE]
> **Ult v0.2.7 (Wave 6) — Zero-SMEM Register-Pinned `Q8_1` (`K <= 2048`), Full-L1 `SmemQ8Int4Swiz64`, Fused `Embed+RMSNorm` & 181 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_7_wave6_b1_regpin_int4swiz.json](experiments/v0_2_7_wave6_b1_regpin_int4swiz.json) (**`213/213` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 48/48` incl. 4 `wave6_*` BIT-EXACT `diff=0` suites, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 181 theorems / `0` sorry / `0` warnings / `0` custom axioms**, Red-Team self-audit PASS):
> - **Zero-SMEM Register-Pinned `B=1` GEMVs (`K <= 2048`) + `SwiGLU` + `Embed+RMSNorm` + Full 64 KiB L1:** Eliminated 100% of activation SMEM, `__syncthreads()`, and inner-loop `LDS` for `K <= 2048` (`gemv_q4k_smallk REG:61→33`, `gemv_q4k_k2048_reg REG:45`, `gemv_q6k_soa_k1024_reg REG:40`, `lm_head<0> REG:64→45`, `swiglu_k1024/k2048 REG:76→54/64`, `embed+norm0 REG:40` w/ pairwise `i2` accumulation matching batch RMSNorm bit-for-bit). Microprofile wins: `LFM3 conv_out +12.4%` (`11.22→9.82 µs`), `LFM2 conv_out +7.5%` (`8.62→7.97 µs`), `LFM2 qkv +4.0%`, `LFM3 conv_in +2.1%`, `LFM3 ffn_down Q4K/Q6K +0.6%/+0.7%`.
> - **`B=1` Decode (`n_gen=128, reps=3`, `4/4 EXACT 128/128`):** **`LFM3-1.7B-Q4_K_M`** `ctx=0` **`238.86 tok/s`** (`max 238.91`, **`+3.5%` vs W5 `230.82`**), `ctx=2048` **`231.99 tok/s`** (**`+2.2%` vs W5, `97.1%` retention**); **`LFM2-350M-Q4_K_M`** `ctx=0` `914.21 tok/s` (`max 921.11`, **`1.647×` same-session `llama-bench tg128=555.17 ± 3.53`**; Pulse B=1 column `912.90–933.26`, median **`929.60`, `1.674×`**), `ctx=2048` **`847.37 tok/s`** (`+0.1%` vs W5).
> - **`Ult-Pulse v2` (`n_gen=96, reps=3`, **10/10 EXACT vs B=1**):** **`LFM2-350M`** `rag_copy` **`1,571.59`** (`1.69×` B=1, `1.07×` M4) · `multi_branch_code` **`1,538.66`** (`1.69×`, `1.08×` M4) · `json_repeat` **`1,287.67`** (`+1.1%` vs W4) · `code_edit` **`1,106.86`** (`+2.3%` vs W4) · `open_prose` **`913.43`** (`+2.6%` vs W4); **`LFM3-1.7B --chat`** `code_edit` **`449.86`** (`1.89×` B=1, `1.16×` M4) · `rag_copy` **`432.87`** (`1.82×`) · `json_repeat` **`389.83`** (`+0.8%` vs W4) · `open_prose` **`258.78`** (`+0.9%` vs W4, `M4_DIFF` / Pulse EXACT) · `multi_branch_code` **`241.44`**.

> [!NOTE]
> **Ult v0.2.6 (Wave 5) — `TC-Chunk512`, 100 KiB TC Carveout, Bank-Free Parallel Prescale, Ampere FP16 Tensor-Core FlashAttention & 175 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_6_wave5_prefill_tc_flash.json](experiments/v0_2_6_wave5_prefill_tc_flash.json) (**`205/205` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 44/44` incl. 4 new Flash TC tests at `cos=0.999986–0.999988` vs FP32 CPU, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 175 theorems / `0` sorry / `0` warnings / `0` custom axioms**, Red-Team self-audit PASS):
> - **`LFM2-350M-Q4_K_M` Prefill (beats `llama-bench` across `pp128–pp2048`!):** `pp128` prose **`23,550.19 tok/s` (`5.44 ms`, `1.551×` vs `llama-bench 15,186.29`, `+13.1%` vs W1, `cos=0.999794, EXACT`)** · `pp512` **`32,195.39 tok/s` (`15.90 ms`, `1.343×` vs `23,964.98`, `+43.4%` vs W1, `cos=0.999885, EXACT`)** · `pp1024` **`31,278.54 tok/s` (`32.74 ms`, `1.229×` vs `25,441.46`, `+65.1%` vs W1, `cos=0.999326, EXACT`)** · `pp2048` **`30,790.70 tok/s` (`66.51 ms`, `1.163×` vs `26,471.76`, `cos=0.999828, EXACT`)**. Default prompt `pp512`: `32,161.61` (`HIGH_COS_DIFF`, `cos=0.999469`, same near-tie as W1); `pp1024` default: `31,685.52` (`+66.8%` vs W1, `EXACT`).
> - **`LFM3-1.7B-Q4_K_M` Prefill (`8/8 EXACT`, `cos=0.999311–0.999865`, `98.2%` scaling `pp512→pp2048`):** prose `pp128` **`5,981.31` (`+10.3%` vs W1)** · `pp512` **`7,201.04` (`+22.7%` vs W1, `12.72×` vs M=4)** · `pp1024` **`7,185.93` (`+29.9%` vs W1, `12.92×` vs M=4)** · `pp2048` **`7,071.20 tok/s` (`13.11×` vs M=4)**.
> - **`B=1` Decode Sanity (`n_gen=128, reps=3`):** `LFM2 ctx=0` **`922.18 tok/s` (`1.630×` vs same-session `llama-bench tg128=565.62 ± 1.78`)**, `ctx=2048` `846.30 tok/s`; `LFM3 ctx=0` `230.82 tok/s`, `ctx=2048` `226.90 tok/s` (**`98.3%` retention**). *(Note: `ult_run.cpp:205` stdout label still reads `TC-Chunk256=`; compiled `kPrefillChunk=512`.)*

> [!NOTE]
> **Ult v0.2.5 (Wave 4) — Vectorized `SmemQ8Int4Swiz64` (`^5`), 100 KiB SMEM Carveout, Zero-Carry `q6_sub32`, Per-Width Bandit Isolation & 170 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_5_wave4_m8_int4swiz.json](experiments/v0_2_5_wave4_m8_int4swiz.json) (**`201/201` kernels `STACK:0, LOCAL:0`**, `ult_tests 27/27`, `ult_runtime_tests 40/40`, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 170 theorems / `0` sorry / `0` warnings / `0` custom axioms**, post-Red-Team hardened fixing carveout `<Tag>` aliasing & `argmax_stage1 Mode==2` `K=4096`):
> - **SASS & Micro-Profile (`LFM3` shapes on RTX 3060):** `lm_head M=1` **`0.676 ms` (`318.0 GB/s`, `1.42×`)**, `lm_head M=4` **`0.712 ms` (`301.8 GB/s`, `1.55×` vs W3 / `4.83×` vs pre-swiz)**, `lm_head M=8` **`1.255 ms` (`171.4 GB/s`, `2.06×` vs W3 / `6.65×` vs pre-swiz)**, `ffn_down M=8` **`0.133 ms` (`1.25×`)**, `conv_in M=8` **`0.073 ms` (`1.90×`)**; `fused_qkv_gate_gemv_m8` `REG: 106→72`, `LDS.128: 0→224`, `LDS32: 1,272→316` (`4.03×`), `LOP3: 1,314→444` (`2.96×`).
> - **Clean Uncontended `B=1` Decode (`n_gen=128, reps=3`, `1%` start GPU util):** **`LFM2-350M-Q4_K_M`** `ctx=0` **`917.80 tok/s`** (**`1.671×`** same-session `llama-bench tg128=549.21 ± 8.87`), `ctx=2048` **`863.24 tok/s`** (**`1.609×`** `llama-bench 536.61 ± 5.38`); **`LFM3-1.7B-Q4_K_M`** `ctx=0` **`232.56 tok/s`**, `ctx=2048` **`226.74 tok/s`** (**`97.5%` retention**).
> - **`Ult-Pulse v2` Tree Cascade (`n_gen=96, reps=3`, **10/10 Pulse BIT-EXACT**, post-tag-fix run):** **`LFM2-350M`** up to **`1,566.88 tok/s`** `rag_copy` (`1.73×` B=1, `1.10×` M4) · **`1,549.16`** `multi_branch_code` (`1.71×`, `1.08×` M4) · `1,273.95` `json_repeat` (`1.41×`) · `1,082.44` `code_edit` (`1.19×`) · `890.71` `open_prose` (`0.98×`, `1.01×` M4); **`LFM3-1.7B --chat`** up to **`450.54 tok/s`** `code_edit` (**`1.92×` B=1, `1.20×` M4**) · **`438.60`** `rag_copy` (**`1.91×`, `1.20×` M4**) · **`386.83`** `json_repeat` (`1.67×`, `1.10×` M4) · `256.40` `open_prose` (`1.10×`, M4_DIFF / Pulse EXACT) · `243.06` `multi_branch_code` (`1.05×`, `1.05×` M4).

> [!NOTE]
> **Ult v0.2.4 (Wave 3) — `Ult-Pulse v2`, Bit-Exact GQA Alignment, Double-Buffered Single-Sync Pipeline, Zero-Conflict `SmemQ8Swiz` & 165 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_4_wave3_pulse_v2.json](experiments/v0_2_4_wave3_pulse_v2.json) (**`200/200` kernels `STACK:0, LOCAL:0`**, `ult_tests 26/26`, `ult_runtime_tests 39/39`, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 165 theorems / `0` sorry / `0` warnings / `0` custom axioms**, post-Red-Team hardened: `0 CRIT`, `0 HIGH`, `6 MED` + `LOW` fixed):
> - **Zero-Conflict Bijective `SmemQ8Swiz<32/64>` (0 extra bytes, formally proven bank-free for Q4_K & Q6_K):** `LFM3` `lm_head M=4` **`3.44 → 1.10 ms` (`3.12×`, `195.3 GB/s`)**, `lm_head M=8` **`8.35 → 2.58 ms` (`3.23×`)**, `ffn_down M=4/8` **`1.24× / 1.18×`**.
> - **Clean Uncontended `B=1` Decode (`n_gen=128, reps=3`, `4–5%` start GPU util):** **`LFM2-350M-Q4_K_M`** `ctx=0` **`872.99 tok/s`** (**`1.750×`** same-session `llama-bench tg128=498.84 ± 4.63`), `ctx=2048` **`802.64 tok/s`** (**`1.527×`** `llama-bench 525.76 ± 5.15`); **`LFM3-1.7B-Q4_K_M`** `ctx=0` **`220.30 tok/s`**, `ctx=2048` **`215.89 tok/s`** (**`98.0%` retention**).
> - **`Ult-Pulse v2` Tree Cascade (`n_gen=96, reps=3`, **10/10 BIT-EXACT vs B=1**):** **`LFM2-350M`** up to **`1,433.43 tok/s`** `multi_branch_code` (`1.66×` B=1, `1.10×` M4) · **`1,422.02`** `rag_copy` (`1.65×`) · `1,121.97` `json_repeat` (`1.30×`) · `1,015.04` `code_edit` (`1.17×`) · `827.34` `open_prose` (`0.96×`); **`LFM3-1.7B --chat`** up to **`402.25 tok/s`** `code_edit` (**`1.83×` B=1, `1.12×` M4**) · **`382.06`** `rag_copy` (`1.74×`, `1.10×` M4) · **`349.46`** `json_repeat` (`1.59×`, `1.07×` M4) · `237.31` `open_prose` (`1.07×`, M4_DIFF / Pulse EXACT) · `219.72` `multi_branch_code` (`1.00×`). *(Wave 4 targets: `lm_head M=8` split-4×2, LFM2 M=8 bandit break-even, dual-model `--draft-model` & Jacobi lookahead.)*

> [!NOTE]
> **Ult v0.2.3 (Wave 2A) — Head-Major GQA-Shared Split-KV, 3-Tier SoA Decode GEMV, 154 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_3_wave2a_decode.json](experiments/v0_2_3_wave2a_decode.json) (**`186/186` kernels `STACK:0, LOCAL:0`**, `ult_tests 25/25`, `ult_runtime_tests 32/32`, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 154 theorems / `0` sorry / `0` warnings / `0` custom axioms**, post-Red-Team hardened: `0 CRIT`, `2 HIGH`, `4 MED`, `6 LOW` all fixed):
> - **Head-Major KV `[n_kv, max_ctx, hd]` + GQA-Shared Split-KV FP16 (`kAttnSplits=28`, dynamic active splits) + 3-Tier `SmemQ8SoA<32/128/256>` (`K <= 8192` covers all `ffn_down`!) + 28-SM LM-Head (`112` CTAs) + Interleaved `SwiGLU`:**
>   - **`LFM2-350M-Q4_K_M` (`n_gen=128, reps=5`, `3/3 EXACT 128/128`):** `ctx=0` **`703.09 tok/s`** (`max 719.84`, **`+63.0%` vs same-session `llama-bench 431.38`**), `ctx=512` **`675.72 tok/s`**, `ctx=2048` **`647.03 tok/s`** *(measured under ~16% background GPU load)*.
>   - **`LFM3-1.7B-Q4_K_M` (`n_gen=128, reps=5`, `3/3 EXACT 128/128`):** `ctx=0` **`178.08 tok/s`**, `ctx=512` **`177.08 tok/s`** (`+31.9 µs/tok`), `ctx=2048` **`173.23 tok/s`** (**`+157.3 µs/tok` vs `+1,622 µs/tok` in v0.2.1 — `10.3×` KV-cliff reduction, `97.3%` speed retention at `ctx=2048`!**).
>   - **Long-context `Ult-Pulse` parity (`ctx=512, n_gen=64`):** `LFM2` & `LFM3` both **`EXACT BIT-FOR-BIT MATCH (64/64)`**.

> [!NOTE]
> **Ult v0.2.2 (Wave 1) — Ampere INT8 TC Prefill V2, Fused SwiGLU & QKV+Gate, 145 Lean 4.34.1 Theorems (2026-12-22):** Raw data in [experiments/v0_2_2_wave1_prefill.json](experiments/v0_2_2_wave1_prefill.json) (**`184/184` kernels `STACK:0, LOCAL:0`**, `ult_tests 24/24`, `ult_runtime_tests 20/20`, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 145 theorems / `0` sorry / `0` warnings / `0` custom axioms**, post-Red-Team hardened fixing ShortConv V2 `M>64` WAR race & QK-Norm `__ldg` UB):
> - **Prefill V2 (`TC-Chunk256`, bank-free 304B `SmemARow`, pre-scaled `sm_wsc/sm_wmn`, fused `Q4_K SwiGLU->Q8_1` & `QKV+Gate`, XOR-swizzled `Q6_K_SoA`, `L=1..8` ShortConv V2 + race-free state commit, Flash GQA V2):**
>   - **`LFM2-350M-Q4_K_M` prose:** `pp128` **`20,827.91 tok/s`** (**`+43.2%` vs same-session `llama-bench 14,545.63`**, `9.88×` vs `M=4`, `cos=0.999644, EXACT`), `pp512` **`22,454.17 tok/s`** (`11.48×` vs `M=4`, `cos=0.999849, EXACT`; `llama-bench 24,143.19`), `pp1024` **`18,944.58 tok/s`** (`11.75×` vs `M=4`, `cos=0.999134, EXACT`).
>   - **`LFM3-1.7B-Q4_K_M` prose / default (`6/6 EXACT`):** `pp128` **`5,423.71 / 5,576.10`**, `pp512` **`5,870.66 / 6,015.80`**, `pp1024` **`5,532.87 / 5,556.03 tok/s`** (`9.98–11.50×` vs `M=4`, `cos=0.999360–0.999871`).
>   - **Clock-normalized pure algorithmic gain vs v0.2.1 (`TC/M=4`):** `LFM2` **`6.78–8.45× → 9.88–11.75×`** (**`+39–49%`**), `LFM3` **`6.79–7.36× → 9.98–11.50×`** (**`+47–51%`**).
>   - **Decode parity sanity (`ctx=0, n_gen=128, reps=3`):** `LFM2` **`868.43 tok/s`** (**`+64.1%` vs same-session `llama-bench 529.08`**, `EXACT 128/128`), `LFM3` **`200.56 tok/s`** (`EXACT 128/128`).

> [!NOTE]
> **Ult v0.2.1 — INT8 Tensor-Core Prefill (`TC-Chunk256`), `Ult-Pulse` Tree Cascade & 131 Lean 4.34.1 Theorems (2026-12-22):** Full audit in [docs/V0_2_1_RELEASE_AUDIT.md](docs/V0_2_1_RELEASE_AUDIT.md) · raw data in [experiments/v0_2_1_benchmarks.json](experiments/v0_2_1_benchmarks.json) (**`150/150` kernels `STACK:0, LOCAL:0`**, `ult_tests 24/24`, `ult_runtime_tests 20/20`, `ult_server_tests 13/13`, `pytest 19/19`, `cargo 10/10`, **14 Lean modules / 131 theorems / `0` sorry / `0` warnings / `0` custom axioms**, all Red-Team CRIT/HIGH/MED resolved):
> - **Prefill (`TC-Chunk256`, warmed median of 3 across all 3 paths):** **`LFM2-350M-Q4_K_M` `14,375.56 tok/s`** (`pp128` prose, **`21.83×` vs seq, `6.78×` vs `M=4`, `+23.4%` vs live `llama-bench 11,647.37`**, `cos=0.999360, EXACT`), `12,522.16` (`pp512`), `13,405.74` (`pp1024`); **`LFM3-1.7B-Q4_K_M` `3,120.31 / 3,252.04 / 3,135.01 tok/s`** (`pp128/512/1024` prose, **`17.85–18.76×` vs seq, `6.79–7.36×` vs `M=4`, all `EXACT`**).
> - **Zero-Sync CUDA-Graph Decode (`n_gen=128, reps=5`, `6/6 EXACT MATCH`):** **`LFM2-350M` `679.57 tok/s` (`ctx=0`, `+70.0%` vs live `llama-bench 399.79`)**, `703.88` (`ctx=512`), `621.46` (`ctx=2048`); **`LFM3-1.7B` `228.12` (`ctx=0`), `196.46` (`ctx=512`), `166.49` (`ctx=2048`)**.
> - **`Ult-Pulse` (`M=4/8` CUDA-Graph Tree Cascade, `n_gen=96, reps=3`):** Up to **`1,080.04 tok/s`** on `LFM2-350M` (`rag_copy 1.55×`, `multi_branch_code 1,005.93` `1.31×`, `code_edit 718.50` `1.13×`, `json_repeat 697.37` `1.10×`) and **`266.89 tok/s`** on `LFM3-1.7B --chat` (`code_edit 1.57×`, `rag_copy 253.76` `1.52×`, `json_repeat 251.31` `1.48×`, **5/5 Pulse `EXACT`**; honest 1-ULP tie notes in audit doc).

> [!NOTE]
> **Rounds A–E (v0.2) — Pure C++20 Full-Stack, Zero-Python Build & 112 Lean 4.34.1 Theorems (2026-12-19):** See [docs/ROUND6_TO_8_CPP20_LEAN_BREAKTHROUGH_AUDIT.md](docs/ROUND6_TO_8_CPP20_LEAN_BREAKTHROUGH_AUDIT.md) (all live-measured on RTX 3060 under external GPU contention; **`100% STACK:0 & LOCAL:0`** across `ult_kernels.dll` `54/54`, `ult_run.exe` `23/23`, `ult_serve.exe` `23/23`, `ult_hot_sm86.cubin` `4/4`):
> - **Round B CUDA Fusions (`experiments/round6_cuda_fusions.json`):** Planar 16B-aligned `Q6_K_SoA`, fused `QKV+Gate`, fused `Q4_K SwiGLU -> Q8_1`, fused `[PostNorm]+Res+RMSNorm+Q8_1`, Split-KV FP16 GQA w/ SWA, RoPE LUTs -> **`LFM2-350M-Q4_K_M` `320.00 tok/s` (`ctx=0`, `+49.8%` vs live `llama.cpp 213.56`)**, **`310.22 tok/s` (`ctx=512`, `+46.5%`)**, **`271.38 tok/s` (`ctx=2048`)**; **`LFM3-1.7B-Q4_K_M` `77.60 tok/s` (`ctx=0`, `+16.2%` vs live `llama.cpp 66.79`)**, **`76.22 tok/s` (`ctx=512`)**.
> - **Round C C++20 BPE, Prefill & Speculative Decode (`experiments/round7_cpp20_prefill_spec.json`):** Zero-regex `BpeTokenizer` (**`7/7 = 100.0% exact`** vs HF `LFM3-1.7B/tokenizer.json`), `Utf8StreamDecoder`, `xoshiro256++` `Sampler`; batched **`M=4` prefill `2.06×–2.52×`** (`LFM2` **`640.77 / 659.87 tok/s`**, `LFM3` **`184.61 / 182.47 tok/s`**, `4/4 EXACT`); lossless `M=4` suffix-trie spec **`6/6 EXACT`** (up to **`495.50 tok/s`** `LFM2` JSON `1.60×`, **`117.22 tok/s`** `LFM3` JSON chat `1.57×`; honest `0.92×` on `LFM2` low-repeat prose).
> - **Round D Zero-Python `ult_bin2h.exe` & Winsock2 Server `ult_serve.exe` (`experiments/round8_cpp20_server.json`):** Pure C++20 SHA-256 CUBIN embedder (zero Python in `CMakeLists.txt`), `ult_bare_bench.exe` **`285.38 GB/s` (87.5% STREAM)** W4A16 SwiGLU; zero-dep OpenAI HTTP/SSE server passing all auth/400/401/404/413/SSE/prefix-cache tests (`481.85 → 12.67 ms = 38.04×` TTFT on 320-token cold prefill vs 6-token incremental tail, `53.3×` fewer tokens).
> - **Lean 4.34.1 (`formal/`):** **12 modules, 112 theorems, `0 sorry`, `0 admit`, `0 native_decide`, `0 custom axioms`** (Windows `CreateMutexW`, exact theorem-name set equality, cold `--rebuild-all` `34.12s`, warm `2.05s`).

> [!NOTE]
> **Prior Breakthroughs (2026-12-19, Rounds 0–5):** See [docs/OVERNIGHT_BREAKTHROUGH_AUDIT_2026_12_19.md](docs/OVERNIGHT_BREAKTHROUGH_AUDIT_2026_12_19.md) (Megakernel v2 `1.77×`, raw `sm_86` CUBIN, AVX2+FMA persistent-pool CPU experts `8.11×–15.03×`, 3-pass Red-Team `PASS`).

---

## Quick Launch

### 1. Build Production AOT C++20/CUDA Library & Run All Test Suites (`main` & `ult-desktop`)
```powershell
# Build ult_kernels.dll + ult_run.exe + ult_bare_bench.exe + ult_cpu_bench.exe (C++20 + CUDA 13.3, sm_86, /W4, zero --use_fast_math)
.\scripts\build_aot.cmd

# Verify all 112 Lean 4.34.1 theorems (Windows CreateMutexW, exact name-set axiom audit)
python scripts/verify_lean_proofs.py

# Run native C++/CUDA suites (zero Python required!)
.\build\bin\ult_tests.exe
.\build\bin\ult_runtime_tests.exe
.\build\bin\ult_server_tests.exe
.\build\bin\ult_bare_bench.exe
.\build\bin\ult_cpu_bench.exe
.\build\bin\ult_run.exe E:\lfm-bench\LFM2-350M-Q4_K_M.gguf --n-gen 128 --reps 5 --verify-parity
.\build\bin\ult_run.exe E:\lfm-bench\LFM3-1.7B-Q4_K_M.gguf --bench-prefill --ctx-fill 512
.\build\bin\ult_serve.exe E:\lfm-bench\LFM2-350M-Q4_K_M.gguf --host 127.0.0.1 --port 8080

# Python AOT ctypes bindings + Dashboard tests (19/19 PASS) & Rust AOT FFI tests (10/10 PASS)
python -m pytest -q python/ult/tests/ app/server/test_ult_server.py
cd rust_polyinfer; cargo test -q; cd ..

# Track 1: FlashFactor v3 unit tests (22/22 PASS) & honest matched-LR benchmark
python -u training/tests/test_flashfactor.py
python -u training/bench_transformer.py

# Track 2: LFM3-1.7B honest PPL, needle-in-a-haystack, & exact suffix-m5 audit
python -u inference/run_lfm3_audit_r2.py

# Track 3: Qwen4-35B-A3B QSA tail-fix unit test, vecdotq tests, & 3-tier honest audit
python -u qwen4_moe/test_qsa_tail_fix.py
python -u qwen4_moe/test_vecdotq_upgrades.py
python -u qwen4_moe/bench_qwen4_honest_audit.py

# Track 4: Nanbeige4.3-3B honest PPL, dynamic exactness, & Degeneration Gate audit
python -u nanbeige_engine/bench_nanbeige_honest_audit.py
```

### 2. Localhost Dashboard, `/orchestrator` & OpenAI `/v1` Gateway (`ult-desktop` branch)
> Note: The `app/` localhost dashboard and Tauri 2 desktop app live on the **`ult-desktop`** branch (`git checkout ult-desktop`), not `main`.
```powershell
git checkout ult-desktop
pip install -r app/server/requirements.txt
cd app; npm install; npm run build; cd ..

# Launch dashboard at http://127.0.0.1:8765 (OpenAI API at http://127.0.0.1:8765/v1)
python -u app/server/ult_server.py
```

---

## Repository Map & Audit Documentation

| Path | Role |
|---|---|
| **[`docs/ROUND6_TO_8_CPP20_LEAN_BREAKTHROUGH_AUDIT.md`](docs/ROUND6_TO_8_CPP20_LEAN_BREAKTHROUGH_AUDIT.md)** | **Rounds A–E Full-Stack C++20, Zero-Python & Lean 4.34.1 Audit (`2026-12-19`)** — `Q6_K_SoA`, fused `QKV+Gate`/`SwiGLU->Q8_1`/`Norm+Res+RMSNorm`, `LFM2 320.0 tok/s` (`+49.8%` vs `llama.cpp`), `M=4` prefill `2.06×–2.52×`, lossless suffix-trie spec (`6/6 EXACT`), zero-Python `ult_bin2h.exe`, Winsock2 `ult_serve.exe`, `100% STACK:0`, **112 Lean theorems**, Red-Team hardened. |
| **[`docs/OVERNIGHT_BREAKTHROUGH_AUDIT_2026_12_19.md`](docs/OVERNIGHT_BREAKTHROUGH_AUDIT_2026_12_19.md)** | **Overnight Breakthrough & Formal Verification Audit (`2026-12-19`, Rounds 0–5)** — Megakernel v2 (`1.77×`), raw `sm_86` CUBIN (`285.4 GB/s`), AVX2+FMA pool (`15.0×`). |
| **[`formal/`](formal/)** | **Lean 4.34.1 Formal Verification Library** — 12 kernel/runtime/server-invariant modules, 112 theorems, `VerifyAll.lean` axiom checker, `scripts/verify_lean_proofs.py` mutex runner. |
| **[`docs/FULL_KERNEL_AUDIT_2026_12_18.md`](docs/FULL_KERNEL_AUDIT_2026_12_18.md)** | **Full Line-by-Line Kernel Audit & SOTA Benchmark** — empirical RTX 3060 STREAM roofline (`336.08 GB/s`), `llama-bench` & cuBLAS/SDPA head-to-head, BEFORE vs AFTER AOT kernel gains (`306.6 GB/s` W4A16 SwiGLU, `31.66 TFLOP/s` INT8 TC Prefill, `4.12 ms` 24L Persistent Megakernel), and `cuobjdump` SASS audit (`30/30` `LOCAL:0`). |
| **[`docs/AOT_ARCHITECTURE.md`](docs/AOT_ARCHITECTURE.md)** | **Production AOT C++20/CUDA Architecture** — `CMakeLists.txt`, `include/ult/`, `csrc/`, `ult_kernels.dll`, Persistent Megakernel, Direct-Quantized INT8 TC Prefill, `python/ult/`, and Rust `ult_aot.rs`. |
| **[`experiments/honest_audit_2026_12_18.md`](experiments/honest_audit_2026_12_18.md)** | **2026-12-18 Honesty & Audit Changelog** — every retired claim, every code fix, and before/after verified PPL/KL/speed results. |
| **[`docs/REDTEAM_BUG_AUDIT.md`](docs/REDTEAM_BUG_AUDIT.md)** | **Hostile Red-Team Audit** — all 6 CRITICAL, 7 HIGH, 6 MEDIUM, 4 LOW bugs found across all 6 tracks + post-fix verification status. |
| **[`docs/SOTA_KERNEL_COMPARISON.md`](docs/SOTA_KERNEL_COMPARISON.md)** | **Principal GPU Architect Comparison** — line-by-line audit of `ult` vs `llama.cpp`, `vLLM` (Marlin), `SGLang`/`FlashInfer`, and `Strata`. |
| **[`AGENTS.md`](AGENTS.md)** | Canonical Agent Operating Manual — tracks, entrypoints, hard invariants, and rejected ablations. |
| **[`ARCHITECTURE.md`](ARCHITECTURE.md)** | Technical architecture — NVRTC + Rust `nvcuda.dll` driver stack, custom quant bit-layouts, and 3-tier MoE memory hierarchy. |
| **[`GPU_PORTABILITY.md`](GPU_PORTABILITY.md)** | RTX 30xx / 40xx / 50xx compatibility matrix and RTX-3060-specific defaults to tune on larger GPUs. |
| **[`inference/`](inference/)** | `LiquidAI/LFM3-1.7B` NVRTC `sm_86` kernels (`alien_w4a16` Exact SiLU + INT8 `uint4+dp4a` Split-KV, `--suffix-m5`). |
| **[`qwen4_moe/`](qwen4_moe/)** | `Qwen4-35B-A3B` 3-tier VRAM/RAM/SSD hybrid MoE engine (Exact Native Tier 1, `W2_G128 v3`, Fixed `QSA=2048`, Chunked Prefill & Prefix Cache). |
| **[`nanbeige_engine/`](nanbeige_engine/)** | `Nanbeige4.3-3B` Looped Transformer engine (Pure `Q4_1` + `DFlash2` Block-8 with dynamically verified `128/128` exactness). |
| **[`rust_polyinfer/`](rust_polyinfer/)** | Windows zero-crate Pure Rust (`rustc 1.95`) `nvcuda.dll` replay runtime + `38.45M tok/s` exact Qwen4 BPE tokenizer (`qwen4_bpe.rs`). |
| **[`training/`](training/)** | `FlashFactor v3` (subspace & Monarch factorization, 3D batched Polar Express). See [`training/README.md`](training/README.md). |
| **[`docs/EXPERIMENTS_INDEX.md`](docs/EXPERIMENTS_INDEX.md)** | Complete indexed catalog of all **51 experiment reports** in [`experiments/`](experiments/) (including retired & rejected ablations). |

---

<div align="center">
  <sub>Full archive of all 51 reports in <a href="docs/EXPERIMENTS_INDEX.md"><code>docs/EXPERIMENTS_INDEX.md</code></a> · Honest Audit Changelog in <a href="experiments/honest_audit_2026_12_18.md"><code>experiments/honest_audit_2026_12_18.md</code></a></sub>
</div>
