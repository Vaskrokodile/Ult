# Overnight Breakthrough & Formal Verification Audit (`2026-12-19`)

> **Environment & Roofline Honesty Note:** All GPU timings below were collected live on a single consumer **NVIDIA GeForce RTX 3060 (`sm_86`, 28 SMs, 12.00 GiB VRAM)** on Windows WDDM with **CUDA 13.3 / MSVC 14.44 / C++20 / Lean 4.34.1**. An external user process (`E:\ichor`) remained active on the GPU during benchmarking, so every reported comparison uses **paired A/B measurements within the same run** alongside a live `ROOFLINE_STREAM_READ_64MB` reading (`326.05–329.33 GB/s`). Zero extrapolated, synthetic, or hidden numbers are reported.

---

## Executive Summary

Across Rounds 0–5, `ult` achieved five verified systems-engineering milestones — every kernel **audited with `cuobjdump --dump-resource-usage` (`100% STACK:0, LOCAL:0`)**, **formally backed by Lean 4.34.1 (55 theorems, `0 sorry`, `0 admit`, `0 native_decide`, `0 custom axioms`)**, and **hardened through three rounds of hostile Red-Team auditing (`PASS: 0 CRITICAL, 0 HIGH, 0 MEDIUM`)**:

1. **Round 0 — Offline Lean 4.34.1 Verification Suite (`formal/`, `scripts/verify_lean_proofs.py`):**
   - 5 modules, **55 theorems** verified offline with strictly 1 serialized `lean.exe` process via lockfile and automated `#print axioms` check (`VerifyAll.lean`).
2. **Round 1 — Persistent Decode Megakernel v2 (`csrc/megakernel/persistent_decode.cu`):**
   - `16 KiB` static FP16x2 activation cache (`dim_k <= 8192`), zero dynamic weight-staging SMEM, direct coherent/streaming loads, template-split `IncludeQ4K` (`STACK:0, LOCAL:0`), `atom.global.acq_rel.gpu.add.u32` sense-reversing barrier (verified `200` odd-barrier replays).
   - **Verified `24L LFM3 H2048/I8K` paired A/B (`cos=1.0000000` vs 9-op `v1_ref`):** `20.21 ms` → **`11.45 ms`** (**`1.77×`** speedup).
   - **Verified `4L H512/I1024` (`cos=1.0000000`):** `102.40 us` → **`84.99 us`** (`cg`) / `87.04 us` (`sense`).
   - **Verified `4L` 500-iter vs 36-launch unfused:** `2774.87 us` → **`662.98 us`** (**`4.19×`** speedup).
3. **Round 2 — Zero-`cudart` Raw `sm_86` CUBIN Machine-Code Engine (`csrc/bin_engine/`):**
   - Hot kernels compiled straight to ELF SASS machine code (`ult_hot_sm86.cubin`, **`31,008 B`**, SHA256 `5a8bd73a3bf24bca...`), embedded into `.rdata` (`embed_cubin.py`), executed via dynamic Win32 `LoadLibraryA("nvcuda.dll")` with **zero `cudart64_*.dll` linkage and zero NVRTC**.
   - **Cold `cuModuleLoadDataEx`:** **`596.9 us`** (`0.60 ms`).
   - **`ult_cubin_w4a16_swiglu_bf16`:** `cos=0.9999987`, **`62.46 us` (`285.38 GB/s`, `87.5%` STREAM)**.
   - **`ult_cubin_w4a16_gemv_bf16`:** `cos=0.9999994`, **`36.86 us` (`242.33 GB/s`, `74.3%` STREAM)**.
   - **`ult_cubin_q4k_gemv_bf16` (full `0xFF` scale bits tested):** `cos=0.9999988`, **`52.22 us` (`180.71 GB/s`, `55.4%` STREAM)**.
4. **Round 3–4 — Pure Native C++20 Zero-Copy MMap GGUF CUDA-Graph Runner (`ult_run.exe`):**
   - Zero Python, zero NVRTC, Win32 mmap GGUF v2/v3 parser (overflow-safe `compute_tensor_bytes`, recursion cap `<= 16`, `n_tensors <= file_size/24`, arch-prefixed metadata keys).
   - Upgrades: 4-lanes-per-block `gemv_q4k_swiglu_kernel`, cross-layer fused `res_rmsnorm_f32w_q8_1`, 2-stage multi-block `argmax` (`32×256 -> 1×32`) with NaN sanitization, and zero-sync GPU-chained CUDA Graph replay.
   - **`LFM2-350M-Q4_K_M.gguf` (`264.7 MiB` VRAM, real coherent quiz/geography output):**
     - `tg128` (`ctx_fill=0`, **`128/128` exact bit-for-bit parity** `sync-step == zero-sync`): **`267.01 tok/s` median (`250.18–294.85`)** — **`+31.8%` faster than live `E:\llama.cpp\llama-bench.exe` (`202.53 ± 9.22 tok/s`)**, and **`+34.7%` vs Round 3 (`198.22 tok/s`)**.
     - `tg128` (`ctx_fill=512`, real autoregressive KV fill, **`128/128` exact parity**): **`158.23 tok/s` median (`155.43–176.15`)** (vs Round 3 `138.80 tok/s`).
   - **`LFM3-1.7B-Q4_K_M.gguf` (`1129.7 MiB` VRAM, real coherent prose; unsupported by local `llama-cli.exe`):**
     - `tg64` (`ctx_fill=0`, **`64/64` exact bit-for-bit parity**): **`59.12 tok/s` zero-sync** vs `58.94 tok/s` sync-step (peak `65.87 tok/s`).
5. **Round 4 Moonshots — Paired A/B Results (`experiments/round4_moonshots.json`, `round4_cpu_avx2.json`):**

| Benchmark | Baseline (Paired) | Round 4 Kernel | Speedup | Notes |
|---|---:|---:|---:|---|
| **`Q4_K 2048×2048` `M=4`** (`1×M=4` vs `4×M=1`) | `41.98 us` | **`25.60 us`** (`1.31 TFLOP/s`) | **`1.64×`** | Weight read 1× across 4 tokens |
| **`W4A16 SwiGLU 2048×2048` `M=4`** | `78.85 us` | **`53.25 us`** (`1.26 TFLOP/s`) | **`1.48×`** | Sequential gate→up (`STACK:0`) |
| **`W4A16 GEMV 2048×2048` `M=4`** | `50.18 us` | **`35.84 us`** (`0.94 TFLOP/s`) | **`1.40×`** | `8.3 KiB` SMEM, `REG:48` |
| **Fused `res_add+rmsnorm+q8_1` (`1×2048`)** | `12.29 us` | **`7.17 us`** | **`1.71×`** | Fair 3-op unfused baseline, distinct inputs |
| **L2 Persisting Cache Pin (`2 MiB` on `sm_86`)** | `14.34 us` | `15.36 us` | **`0.93×` (honest negative)** | `2 MiB` already fits RTX 3060's `3 MiB` L2; pinning adds overhead under contention |
| **CPU AVX2+FMA `Q4_K 2048×512`** (`cos=1.0`) | `584.2 us` (`1.02 GB/s`) | **`45.9 us` (`13.04 GB/s`, 8T pool)** | **`12.73×`** (`2.89×` vs 1T `132.5 us`) | Persistent pool fixes OS thread-spawn tax |
| **CPU AVX2+FMA `Q4_K 2048×2048`** (`cos=1.0`) | `2432.9 us` (`0.97 GB/s`) | **`161.9 us` (`14.64 GB/s`, 8T pool)** | **`15.03×`** (`3.38×` vs 1T `546.8 us`) | Runtime CPUID + OSXSAVE guarded |
| **CPU AVX2+FMA `W2_G128 2048×512`** (`cos=1.0`) | `471.3 us` (`0.64 GB/s`) | **`51.9 us` (`5.85 GB/s`, 8T pool)** | **`9.08×`** (`2.64×` vs 1T `137.0 us`) | Exact `maddubs_epi16` + `madd_epi16` |
| **CPU AVX2+FMA `W2_G128 2048×2048`** (`cos=1.0`) | `1913.6 us` (`0.62 GB/s`) | **`153.9 us` (`7.73 GB/s`, 8T pool)** | **`12.43×`** (`3.66×` vs 1T `562.6 us`) | RAM-resident MoE expert path |

*(Note: peak single-kernel AOT throughput in the same `round4_moonshots.json` run reached **`285.41 GB/s` (`87.1%` STREAM)** on `ult_w4a16_lop3_gate_up_swiglu 8192×2048` and **`31.78 TFLOP/s`** on `ult_moe_prefill_tc_q4_1 256×4096×4096`.)*

---

## Register / Stack Spill Audit (`cuobjdump --dump-resource-usage`)

| Binary | Kernels Audited | `STACK > 0` | `LOCAL > 0` | Status |
|---|---:|---:|---:|---|
| `build/bin/ult_kernels.dll` | **43** | **0** | **0** | **100% PASS** |
| `build/bin/ult_run.exe` | **12** | **0** | **0** | **100% PASS** |
| `build/bin/ult_hot_sm86.cubin` | **4** (`ptxas -v`) | **0** | **0** | **100% PASS** |

---

## Lean 4.34.1 Theorem Inventory (`55` Theorems, `0` Axioms)

Verified via `python scripts/verify_lean_proofs.py` (serialized 1 `lean.exe` process via lockfile, rejects `sorry`/`admit`/`native_decide`/`axiom`/`unsafe`/`implemented_by`/`extern`/`partial`):

| Module | Theorems | Key Formal Guarantees |
|---|---:|---|
| `Formal/BitExactMarlin.lean` | 9 | `lop3.b32<0xEA>` truth table, `kMask &&& kBias = 0`, low/hi lane unpack, IEEE FP16 decode directly from `fp16_exp`/`fp16_mant`, `(1024+q)-1032=q-8`, zero-point fold linearity |
| `Formal/QuantBijections.lean` | 8 | `BlockW2_G128` pre-scale identity & `{-3,-1,+1,+3}`, `Q4_K` 6-bit bounds + branchless `((x>>2)&0x30)==((x>>6)<<4)` equivalence, `Q5_K`/`Q6_K` exact bijections, 4-lane warp mapping bijection, `M=4` weight-reuse linearity |
| `Formal/MegakernelInvariants.lean` | 14 | Cooperative row-partition cover/disjointness, `dim_k<=8192 -> 16384 B` SMEM, ShortConv `L=7` bijection + explicit tap-6 read-before-write alias proof, sense-reversing `acq_rel` barrier publication & inductive `k`-epoch parity (redundant tautology removed) |
| `Formal/AttentionAndSpeculative.lean` | 10 | Split-KV `MaxSoftmaxPart` merge with explicit running max `m` & positive `2^Δ` shift (`den > 0`, comm), online-softmax rescale exactness (`s > 0`, `den ≠ 0`), QSA tail bounds/uniqueness/disjointness, lossless greedy `verifyDraft_exact_equivalence` & progress bounds |
| `Formal/CubinAbiAndBounds.lean` | 14 | `UltMegaOp` 64 B / 8 B-aligned ABI layout, `grid_ceil_covers`, `uint64_t` overflow-free `gguf_u64_mul_no_overflow` & subtraction-based `gguf_u64_span_safe`, `alignUp`, `cp.async` 16 B tile alignment, `M=4` bounds, AVX2 32-byte chunk coverage, L2 window clamping, associative 2-stage argmax |

---

## Hostile Red-Team Audit Trail (`2026-12-19`)

- **Pass 1 (`5428f5b0`) — FAIL (`6 CRITICAL, 11 HIGH, 15 MEDIUM, 10 LOW`):** Caught real bugs including:
  - Non-Q4_K FFN silently dropping `ffn_gate` + SwiGLU in `lfm_runner.cpp` (**FIXED:** added `silu_mul_bf16_kernel`).
  - Missing `acquire` on `atom_add_release_gpu_u32` in sense-reversing grid barrier (**FIXED:** upgraded to `atom.global.acq_rel.gpu.add.u32` + `#else __threadfence()`).
  - Coherency bug reading mutated activations/residuals via `ld.global.nc`/`__ldg` inside persistent megakernel (**FIXED:** coherent regular loads for mutable buffers).
  - `d_barrier_state` 1-word vs 2-word doc mismatch (**FIXED**).
  - `compute_tensor_bytes` overflow bypassing `gguf_span_safe` (**FIXED:** pre-multiply checks + `SIZE_MAX`).
  - `h_ops_fused` megakernel bench tape aliasing/double-residual/omitted norm (**FIXED:** non-aliasing ping-pong 7-op tape + live `cos=1.0000000` parity gate vs 9-op `v1_ref`).
  - Plus ALL 11 HIGH findings (`head_dim <= 128` & `n_kv` guards, argmax `0` default + NaN sanitization + embed `vocab_size` clamp, `__restrict__` removal on aliasing pointers, GGUF recursion depth `<= 16` & `n_tensors <= file_size/24`, strengthened Lean 4 theorems, runtime CPUID AVX2/FMA/OSXSAVE check + exception-safe persistent thread pool, `DriverEngine` `ready_`/cleanup/`CUresult`/error returns, `ult_bare_bench` full `0xFF` Q4_K scale bits & W4A16 parity, div-by-zero & null & `L <= 0` guards).
  - Preserved IEEE NaN propagation in `ult_rmsnorm_bf16` (`denom == 0.0f ? 0.0f : 1.0f / sqrtf(denom)`) verified by `rmsnorm_bf16_nan_propagation_and_validation`.
- **Pass 2 (`2c676675`) — FAIL (`0 CRITICAL, 2 HIGH, 5 MEDIUM, 7 LOW`):** Verified all 6 CRITICAL fixes; caught remaining:
  - **HIGH #1:** `residual_rmsnorm_q8_1_bf16_kernel` reading mutable in-place buffers via `load_bf16x8` (`.nc`/`__ldg`) (**FIXED:** added `load_bf16x8_coherent` in `q8_1.cuh`).
  - **HIGH #2:** `PersistentPool::parallel_for` missing exception safety (**FIXED:** added RAII `WaitGuard` + `std::exception_ptr` + aborting `next_task_`).
  - **MED #1–#5 & LOW #1:** trailing `__syncthreads()` in `NO_SYNC_AFTER` SMEM-caching ops, null/shape guards in `exec_q4k_*`/`exec_argmax_bf16_t`/`exec_shortconv_l7`/`exec_residual_add`, strict `barrier_mode ∈ {0,1}`, atomic `cached_grid_v1[16]`, `n_layers <= 256` cap, `n_embd % 256 == 0 && n_ff % 256 == 0`, removed redundant `sense_barrier_epoch_parity` tautology (**ALL FIXED**).
- **Pass 3 (`2c676675`) — `PASS (0 CRITICAL, 0 HIGH, 0 MEDIUM)`!** Only 5 minor non-blocking LOW/latent notes remain (e.g., `__ldg` on `x_q8` inside `vecdot_q4_k_q8_1` if a Q8_1-writing megakernel op is ever added; minor unchecked Driver API calls in `ult_bare_bench.cpp` SwiGLU/Q4_K paths).

---

## Full Test Matrix Summary

- `python scripts/verify_lean_proofs.py`: **5 modules, 55 theorems, 0 sorry, 0 admit, 0 native_decide, 0 custom axioms — PASS**
- `build/bin/ult_tests.exe`: **22 passed, 0 failed**
- `build/bin/ult_cpu_bench.exe`: **6/6 shapes `cos=1.000000000` — PASS**
- `build/bin/ult_bare_bench.exe`: **W4A16 SwiGLU `cos=0.9999987`, W4A16 GEMV `cos=0.9999994`, Q4_K `cos=0.9999988` (full `0xFF` scales) — PASS**
- `build/bin/ult_bench.exe`: **Megakernel `cos=1.0000000` (4L & 24L), all M=4 & fused benchmarks — PASS**
- `build/bin/ult_run.exe`: **`LFM2-350M` `128/128` exact parity (`ctx=0` & `ctx=512`), `LFM3-1.7B` `64/64` exact parity — PASS**
- `pytest python/ult/tests`: **10 passed**
- `pytest app/server/test_ult_server.py`: **9 passed**
- `cargo test` (`rust_polyinfer`): **10 passed, 0 failed**
