# Ult v0.2.1 Release Audit

**Date:** 2026-12-22 · **Hardware:** NVIDIA GeForce RTX 3060 (12 GiB, `sm_86`, 28 SMs) · **Toolchain:** CUDA 13.3, MSVC 14.44, C++20, `/W4`, **ZERO `--use_fast_math`**, Lean 4.34.1  
**Structured Data:** [experiments/v0_2_1_benchmarks.json](../experiments/v0_2_1_benchmarks.json)

---

## 1. What Shipped in v0.2.1

1. **Direct-Quantized Ampere INT8 Tensor-Core Prefill (`TC-Chunk256`)**
   - `csrc/quant/prefill_tc_kquants.cu`: `ult_prefill_tc_q4k` (`m16n8k32.s8`, 2-stage `cp.async.cg.16.L2::256B` double-buffered `sm_b[2][64]`, `38,400 B` SMEM, pre-decoded scales/mins) and `ult_prefill_tc_q6k_soa` (`m16n8k16.s8`, `32,000 B` SMEM).
   - `csrc/runtime/lfm_ops_prefill.cu`: Fused `BF16 -> SiLU*Mul -> BlockQ8_1`, register-resident chunked ShortConv (`L=1..4` unrolled + generic fallback), tiled Flash-style causal GQA (`Bq=8`, `Bkv=32`, FP16 SMEM, `half2`, fused `Q8_1` epilogue).
   - `kPrefillChunk = 256` with `sm >= 80` capability guard (`ULT_ERR_UNSUPPORTED` on pre-Ampere) and `uintptr_t & 3u` alignment guard on packed BF16 stores.
2. **`Ult-Pulse` Speculative Tree Cascade (`M=4` / `M=8` CUDA Graphs)**
   - `csrc/runtime/lfm_ops_tree.cu` & `csrc/runtime/pulse_cascade.cpp`: Multi-branch `n=10..2` context automaton, self-harvested lookahead pool, online adaptive throughput bandit gate (with bounded strong-match override after 6 consecutive losing probes), zero-sync burst fallback during cooldown, tree-masked ShortConv (zero state mutation), depth-indexed RoPE GQA mirroring `gqa_splitk_f16` `half2` lanes exactly, alias-free ascending KV compaction, and pinned host staging (`cudaHostAlloc`) with synchronized commit telemetry.
3. **Decode & Kernel Improvements**
   - Vectorized `bf16x2` (`uint32_t`) fused norms and `half2` Split-KV GQA decode (`csrc/runtime/lfm_ops.cu`).
   - True single-weight-read `M=8` SMEM GEMVs (`gemv_q4k_m8_smem_kernel`, `gemv_q6k_soa_m8_smem_kernel`), fused `M=8` `QKV+Gate` and `Q4_K SwiGLU -> Q8_1`, zero-logits-write `ult_quant_gemv_q6k_soa_argmax_batch` (also enabled in `step_batch` for `H <= 2048`).

---

## 2. Verification Matrix (All Green)

| Check | Result |
|---|---|
| `cuobjdump --dump-resource-usage` | **`150/150` `STACK:0, LOCAL:0`** (`ult_kernels.dll 66/66`, `ult_run.exe 40/40`, `ult_serve.exe 40/40`, `ult_hot_sm86.cubin 4/4`; `prefill_tc_q4k_kernel<64>` `REG:255 STACK:0 SHARED:38400`) |
| `ult_tests.exe` | **`24/24 PASS`** |
| `ult_runtime_tests.exe` | **`20/20 PASS`** (includes `UltPulseOracle` topology, alias-free compaction, lookahead harvest, bounded strong-match bandit override) |
| `ult_server_tests.exe` | **`13/13 PASS`** |
| `ult_bare_bench.exe` | **`PASS`** (`STREAM 312.08 GB/s`, `cuGraph` W4A16 SwiGLU `276.32 GB/s`, `88.5%`) |
| `ult_cpu_bench.exe` | **`PASS`** (`Q4_K` `2048x2048` `16.57×` AVX2-8t, `9.88 GB/s`) |
| Lean 4.34.1 (`verify_lean_proofs.py`) | **`PASS`** — **14 modules, 131 theorems, `0 sorry/admit/native_decide/bv_decide/axiom/unsafe/extern/partial/opaque`, `0` warnings, `0` custom axioms** |
| `pytest` (`python/ult/tests/` + `app/server/`) | **`19/19 PASS`** |
| `cargo test` (`rust_polyinfer`) | **`10/10 PASS`** |

---

## 3. Sequential Live Paired Benchmarks (Idle RTX 3060)

All runs executed strictly sequentially on the same idle GPU in one sweep (no concurrent GPU jobs).

### A. Live `llama-bench` Baseline (`LFM2-350M-Q4_K_M`, build `34af94cd9`)

| `pp128` | `pp512` | `pp1024` | `tg128` |
|---:|---:|---:|---:|
| `11,647.37 ± 3,134.82 tok/s` | `19,628.97 ± 2,744.37 tok/s` | `19,835.52 ± 310.32 tok/s` | `399.79 ± 17.48 tok/s` |

*(Note: `llama-bench` does not load `lfm3` architecture.)*

### B. Prefill — Warmed & Median of 3 Reps Across ALL 3 Paths

| Model & Prompt | Len | `seq` (tok/s) | `M=4` (tok/s, `cos_m4`) | `TC-Chunk256` (tok/s) | vs `seq` | vs `M=4` | `cos_tc` | Match |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `LFM2-350M` prose | 128 | 658.67 | 2,120.56 (`1.000000`) | **14,375.56** *(+23.4% vs llama.cpp)* | **21.83×** | **6.78×** | `0.999360` | `EXACT` |
| `LFM2-350M` prose | 512 | 649.39 | 1,622.69 (`1.000000`) | **12,522.16** | **19.28×** | **7.72×** | `0.999121` | `EXACT` |
| `LFM2-350M` prose | 1024 | 620.42 | 1,585.91 (`1.000000`) | **13,405.74** | **21.61×** | **8.45×** | `0.999781` | `EXACT` |
| `LFM2-350M` default | 128 | 656.26 | 2,027.28 (`1.000000`) | 11,087.34 | 16.89× | 5.47× | `0.999602` | `HIGH_COS_DIFF` |
| `LFM2-350M` default | 512 | 733.33 | 1,645.15 (`1.000000`) | 12,369.75 | 16.87× | 7.52× | `0.999510` | `HIGH_COS_DIFF` |
| `LFM2-350M` default | 1024 | 664.52 | 1,479.43 (`1.000000`) | 11,251.73 | 16.93× | 7.61× | `0.999753` | `EXACT` |
| `LFM3-1.7B` prose | 128 | 174.83 | 459.52 (`1.000000`) | **3,120.31** | **17.85×** | **6.79×** | `0.999832` | `EXACT` |
| `LFM3-1.7B` prose | 512 | 173.31 | 441.78 (`1.000000`) | **3,252.04** | **18.76×** | **7.36×** | `0.999750` | `EXACT` |
| `LFM3-1.7B` prose | 1024 | 174.17 | 433.24 (`1.000000`) | **3,135.01** | **18.00×** | **7.24×** | `0.999674` | `EXACT` |
| `LFM3-1.7B` default | 128 | 176.70 | 460.35 (`1.000000`) | **3,208.82** | **18.16×** | **6.97×** | `0.999738` | `EXACT` |
| `LFM3-1.7B` default | 512 | 177.08 | 444.54 (`1.000000`) | **3,263.35** | **18.43×** | **7.34×** | `0.999702` | `EXACT` |
| `LFM3-1.7B` default | 1024 | 172.45 | 423.89 (`1.000000`) | **3,092.62** | **17.93×** | **7.30×** | `0.999852` | `EXACT` |

### C. Zero-Sync CUDA-Graph Decode (`n_gen=128, reps=5`, `sync-step == zero-sync chained`)

| Model | `ctx_fill` | Parity | Median (tok/s) | Min–Max (tok/s) |
|---|---:|---|---:|---:|
| `LFM2-350M-Q4_K_M` | 0 | **`EXACT (128/128)`** | **679.57** *(+70.0% vs llama.cpp `399.79`)* | `655.97–732.38` |
| `LFM2-350M-Q4_K_M` | 512 | **`EXACT (128/128)`** | **703.88** | `697.76–714.42` |
| `LFM2-350M-Q4_K_M` | 2048 | **`EXACT (125/125)`** | **621.46** | `610.92–636.88` |
| `LFM3-1.7B-Q4_K_M` | 0 | **`EXACT (128/128)`** | **228.12** | `220.06–233.62` |
| `LFM3-1.7B-Q4_K_M` | 512 | **`EXACT (128/128)`** | **196.46** | `171.57–209.10` |
| `LFM3-1.7B-Q4_K_M` | 2048 | **`EXACT (128/128)`** | **166.49** | `153.98–173.60` |

### D. `Ult-Pulse` Speculative Tree Cascade (`n_gen=96, reps=3`, parity checked across ALL reps)

| Model | Case | `B=1` (tok/s) | `M=4` (tok/s) | `Ult-Pulse` (tok/s) | vs `B=1` | vs `M=4` | Parity / Stats |
|---|---|---:|---:|---:|---:|---:|---|
| `LFM2-350M` | `code_edit` | 637.52 | 737.09 | **718.50** | 1.13× | 0.97× | `EXACT` (`acc=53/105 m4=21 m8=6 fb=16`) |
| `LFM2-350M` | `json_repeat` | 631.23 | 689.99 | **697.37** | 1.10× | 1.01× | `EXACT` (`acc=35/71 m4=19 m8=2 fb=40`) |
| `LFM2-350M` | `multi_branch_code` | 766.08 | 992.93 | **1,005.93** | **1.31×** | 1.01× | `EXACT` (`acc=66/86 m4=3 m8=11 fb=16`) |
| `LFM2-350M` | `rag_copy` | 698.34 | 1,049.74 | **1,080.04** | **1.55×** | 1.03× | `M4 == Pulse != B=1` @ step 79* |
| `LFM2-350M` | `open_prose` | 753.08 | 771.06 | 748.31 | 0.99× | 0.97× | `EXACT` (`acc=5/13 m4=2 m8=1 fb=88`) |
| `LFM3-1.7B --chat` | `code_edit` | 169.93 | 266.86 | **266.89** | **1.57×** | 1.00× | `EXACT` (`acc=62/76 m4=2 m8=10 fb=22`) |
| `LFM3-1.7B --chat` | `json_repeat` | 169.41 | 264.06 | **251.31** | **1.48×** | 0.95× | `M4_DIFF` (**Pulse `EXACT`**, `acc=53/62 m4=2 m8=8 fb=33`) |
| `LFM3-1.7B --chat` | `multi_branch_code` | 170.03 | 164.80 | 166.90 | 0.98× | 1.01× | `EXACT` (`acc=14/44 m4=10 m8=2 fb=70`) |
| `LFM3-1.7B --chat` | `rag_copy` | 166.43 | 252.09 | **253.76** | **1.52×** | 1.01× | `EXACT` (`acc=60/76 m4=2 m8=10 fb=24`) |
| `LFM3-1.7B --chat` | `open_prose` | 170.35 | 182.91 | **175.23** | 1.03× | 0.96× | `EXACT` (`acc=15/20 m4=2 m8=2 fb=77`) |

*\*Honest transparency note on `LFM2 rag_copy`:* Both `M=4` (`--verify-spec-parity`) and `Ult-Pulse` (`--verify-pulse-parity`) agree identically (`79/96` exact prefix, both emit token `730` vs `B=1` `13860` at step 79 on the BF16-intermediate 1-ULP tie introduced by the `M=64 → M=256` prompt text update). `LFM3 --chat` `Ult-Pulse` is **5/5 `96/96` bit-exact** (only legacy `M=4` hits a 1-ULP tie on `json_repeat`).

---

## 4. Hostile Red-Team Audit Closure (v0.2.1)

A dedicated read-only Red-Team auditor reviewed all 9 v0.2.1 source/header/Lean areas. Every **CRITICAL**, **HIGH**, and **MEDIUM** finding was resolved prior to final build & benchmarking:

- **CRITICAL #1 (`prefill` / `prefill_m4` mid-stream fallback corruption):** Now marks `state_dirty_ = true` and returns `eos_id` instead of corrupting KV/conv state at `base0` when a failure occurs after chunk 0.
- **CRITICAL #2 (Silent no-op GQA for `head_dim ∈ {32, 96}`):** Both `launch_gqa_prefill_flash_f16_q8_1` and `launch_gqa_tree_f16_q8_1` now return `bool`, checked by callers; `prefill()` falls back to `prefill_m4()` when `hd ∉ {64, 128}`.
- **HIGH #3 (`step_batch` `Q6_K` argmax `H > 2048`):** Gated on `H <= 2048` with `launch_gemv_m4` + `launch_argmax_bf16_batch` fallback.
- **HIGH #4 (Bandit loss trap on `accepted_total == 2`):** Now triggers cooldown whenever `accepted_total <= 1 || inst_tp < tp_b1 * 0.96`.
- **HIGH #5 (Pageable stack `cudaMemcpyAsync` in `generate_spec_pulse`):** Switched to persistent `cudaHostAlloc` pinned staging (`h_tree_meta_`, `h_pos_pinned_`).
- **HIGH #6 (Silent zeros on `sm < 80`):** Added cached `is_ampere_or_newer()` returning `ULT_ERR_UNSUPPORTED` on pre-Ampere devices.
- **HIGH #7 (`--bench-prefill` timing asymmetry):** All 3 paths (`seq`, `M=4`, `TC-Chunk256`) now run 1 warmup + median of `reps`, report both `cos_m4` and `cos_tc`, and use honest `HIGH_COS_DIFF` labels when `tok_exact` is false.
- **HIGH #8 (Lean 4 proof alignment):** Updated `prefill_chunk256_covers`, double-buffered `38,400 B` SMEM bound (`prefill_tc_smem_fits_48k`), added `shortconv_chunk_ring_last_slot_eq`, and replaced vacuous `tree_verify_progress_bounds` with `valid_tree_child_chain_is_winning_path` (**131 theorems, 0 warnings, 0 custom axioms**).
- **MEDIUM #9–#16:** Fixed lookahead `h_start` off-by-one, burst cooldown decrement by `emitted_b`, commit `cudaStreamSynchronize` before `sv1`, `parent[p] = -1` init on unused tree slots, `uintptr_t & 3u` alignment check on packed BF16 stores, `state_dirty_` entry guards on speculative functions, all-rep parity tracking + `spec_pulse`/`sampled` JSON reporting in `ult_run.cpp`, and bounded strong-match bandit override (`consec_miss_ < 6`).
