# Rounds A–E: Pure C++20 Full-Stack Rewrite, Fast Lean 4.34.1 Verification & CUDA/PTX Fusion Audit

**Status:** All verified live on `NVIDIA GeForce RTX 3060 (sm_86, 28 SMs, 12 GiB)` under real external GPU contention (`~100% util, 2.1–3.1 GiB, 58.7–61.8 W`; live STREAM ceilings logged per session). **ZERO** `sorry`, `admit`, `native_decide`, `bv_decide`, `axiom`, `unsafe`, `extern`, `partial`, `opaque`, or custom Lean axioms; **100% `STACK:0` & `LOCAL:0`** across every compiled CUDA binary.

## Summary of Rounds

| Round | Commit (`ult-desktop`) | Highlights | Verification |
|---|---|---|---|
| **A** | `07dcc93` | Fast incremental Lean 4.34.1 DAG verifier (`scripts/verify_lean_proofs.py`), `Formal.Common`, fixed real non-associativity bug in `FlashSoftmaxPart` | Cold `13.93s` / warm `1.10s`, 6 modules, 80 theorems, 0 custom axioms |
| **B** | `eb23460` | Planar 16B-aligned `Q6_K_SoA`, 1-op `__vsubss4`, `SmallK` `Q4_K` full-warp path, fused `QKV+Gate` GEMV, fused `Q4_K SwiGLU -> Q8_1`, fused `[PostNorm]+Res+RMSNorm+Q8_1`, coalesced `[L-1, H]` ShortConv ring buffer, precomputed `float2` RoPE LUTs (partial RoPE full-attn vs SWA base), Split-KV FP16 GQA with SWA & attn gate | `ult_tests` 23/23, `Q6_K_SoA` 0/1024 diff vs `Q6_K`, Lean 8 modules / 93 theorems |
| **C** | `fd9a037` | Pure C++20 zero-regex `BpeTokenizer`, `Utf8StreamDecoder`, deterministic `xoshiro256++` `Sampler`, `SuffixTrieMatcher` (2-entry `prev_end` ring), batched `M=4` prefill skipping LM head on `0..N-2`, lossless `M=4` suffix-trie speculative decode with O(1) ShortConv snapshot+replay rollback | `BPE_VS_HF` **7/7 (100.0% exact)**, `ult_runtime_tests` 13/13, prefill **4/4 EXACT**, spec parity **6/6 EXACT**, Lean 11 modules / 107 theorems |
| **D** | `4fbad4d` | Zero-Python `ult_bin2h.exe` (built-in FIPS 180-4 SHA-256) replacing Python in `CMakeLists.txt`; zero-dependency Winsock2 OpenAI HTTP/1.1 + SSE server `ult_serve.exe` with constant-time Bearer auth & ShortConv-safe prefix cache | `ult_bin2h` SHA-256 exact match (`4fc396787f14b9fd...`), `ult_server_tests` 13/13, `ult_bare_bench` PASS (`285.38 GB/s` W4A16 SwiGLU = 87.5% roofline), live HTTP/SSE PASS |
| **E** | *(this commit)* | Hostile Red-Team audit (**3 passes -> `PASS (0 CRIT / 0 HIGH / 0 MED)`**), hardened Lean verifier (Windows `CreateMutexW` + exact theorem-name set equality), full test matrix & dual-branch sync | Cold Lean `--rebuild-all` 12 modules / 112 theorems, 0 spills, `ult_tests` 23/23, `ult_runtime_tests` 13/13, `ult_server_tests` 13/13, `ult_cpu_bench` 6/6, `pytest` 19/19, `cargo test` 10/10 |

## Live Benchmarks (Sequential Paired A/B, External GPU Contention Present)

### 1. Round B — Decode Throughput (`experiments/round6_cuda_fusions.json`)
Contention: `nvidia-smi` `100% util, 2242 MiB, 58.67 W`; `ROOFLINE_STREAM_READ_64MB = 327.68 GB/s`, `ROOFLINE_STREAM_COPY_64MB = 133.07 GB/s`.

| Model | Context | Before | Round B | Gain | vs Live `llama.cpp` (`a01dff908`) | Parity |
|---|---|---:|---:|---:|---:|---|
| `LFM2-350M-Q4_K_M` | `ctx=0` | 282.34 tok/s | **320.00 tok/s** (peak 323.21) | **+13.3%** | **+49.8% (1.50×)** vs 213.56 ± 4.65 | 128/128 exact |
| `LFM2-350M-Q4_K_M` | `ctx=512` | 211.76 tok/s | **310.22 tok/s** (min 307.02) | **+46.5%** | — | 128/128 exact |
| `LFM2-350M-Q4_K_M` | `ctx=2048` | — | **271.38 tok/s** (min 266.96) | — | — | exact |
| `LFM3-1.7B-Q4_K_M` | `ctx=0` | 78.11 tok/s | **77.60 tok/s** (min 77.13) | flat (BW-bound) | **+16.2%** vs 66.79 ± 1.94 | 64/64 exact |
| `LFM3-1.7B-Q4_K_M` | `ctx=512` | — | **76.22 tok/s** (-1.8% vs ctx=0) | — | — | exact |

### 2. Round C — Batched `M=4` Prefill (`experiments/round7_cpp20_prefill_spec.json`)
Contention: `nvidia-smi` `100% util, 2157 MiB, 61.79 W, 1920 MHz SM / 7301 MHz mem`.

| Model | Prompt Len | Sequential (`B=1`) | Batched `M=4` (skip LM head) | Speedup | Next Token Match |
|---|---:|---:|---:|---:|---|
| `LFM2-350M-Q4_K_M` | `pp128` | 411.98 ms (310.69 tok/s) | **199.76 ms (640.77 tok/s)** | **2.06×** | `EXACT` (`779`) |
| `LFM2-350M-Q4_K_M` | `pp512` | 1683.72 ms (304.09 tok/s) | **775.91 ms (659.87 tok/s)** | **2.17×** | `EXACT` (`779`) |
| `LFM3-1.7B-Q4_K_M` | `pp128` | 1748.01 ms (73.23 tok/s) | **693.36 ms (184.61 tok/s)** | **2.52×** | `EXACT` (`302`) |
| `LFM3-1.7B-Q4_K_M` | `pp512` | 7037.56 ms (72.75 tok/s) | **2806.02 ms (182.47 tok/s)** | **2.51×** | `EXACT` (`10957`) |

### 3. Round C — Lossless `M=4` Suffix-Trie Speculative Decode (`n_gen=96`, `reps=3`)

| Model | Prompt Case | Chat | `B=1` Median | `--spec-suffix` Median | Speedup | Accepted / Proposed | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| `LFM2-350M-Q4_K_M` | `code_edit` | no | 311.01 tok/s | **377.13 tok/s** | **1.21×** | 39/42 (92.9%) | `EXACT` |
| `LFM2-350M-Q4_K_M` | `json_repeat` | no | 310.06 tok/s | **495.50 tok/s** | **1.60×** | 67/71 (94.4%) | `EXACT` |
| `LFM2-350M-Q4_K_M` | `open_prose` | no | 306.95 tok/s | 282.19 tok/s | **0.92×** *(slower — low repeat)* | 2/24 (8.3%) | `EXACT` |
| `LFM3-1.7B-Q4_K_M` | `code_edit` | yes | 74.46 tok/s | **98.18 tok/s** | **1.32×** | 41/51 (80.4%) | `EXACT` |
| `LFM3-1.7B-Q4_K_M` | `json_repeat` | yes | 74.77 tok/s | **117.22 tok/s** | **1.57×** | 56/60 (93.3%) | `EXACT` |
| `LFM3-1.7B-Q4_K_M` | `open_prose` | yes | 75.07 tok/s | **77.60 tok/s** | **1.03×** | 15/33 (45.5%) | `EXACT` |

> **Honest note:** Suffix-trie speculation shines on code edits, structured JSON, and templated replies; on novel zero-repeat prose (`LFM2 open_prose`), keep `--spec-suffix` off and use the zero-sync `B=1` CUDA Graph.

### 4. Round D — Native C++20 Winsock2 Server (`experiments/round8_cpp20_server.json`)
- **Zero-Python CUBIN build:** `ult_bin2h.exe` embeds `ult_hot_sm86.cubin` (`31,904 B`, SHA-256 `4fc396787f14b9fd...`), `ult_bare_bench.exe` passes with `326.05 GB/s` STREAM and `285.38 GB/s` (`87.5%`) W4A16 SwiGLU (`cos=0.9999987`).
- **Live loopback HTTP/SSE tests (`LFM2-350M-Q4_K_M`):** `/health`, `/v1/models`, `401` auth, `404`, `400` bad JSON, `413` oversized `Content-Length`, `/v1/completions` (JSON + SSE `[DONE]`), `/v1/chat/completions` (JSON + SSE `[DONE]`) all PASS.
- **ShortConv-safe prefix cache:** Turn 1 (`320` tokens cold prefill) = `481.85 ms` → Turn 2 (`326` tokens, `320` reused, `6`-token incremental tail) = **`12.67 ms`** (`38.04×` TTFT speedup post-fix; `42.46×` initial run). *Caveat: compares 320-token cold prefill against 6-token tail (`53.3×` fewer tokens prefilled).*

## Lean 4.34.1 Formal Verification (12 Modules, 112 Theorems)
- `Formal.Common`, `Formal.BitExactMarlin`, `Formal.QuantBijections`, `Formal.MegakernelInvariants`, `Formal.AttentionAndSpeculative`, `Formal.CubinAbiAndBounds`, `Formal.QuantVecdotEquiv`, `Formal.RopeLutAndRotation`, `Formal.BpeAndGgufSafety`, `Formal.PrefillGemmAndCausal`, `Formal.SpeculativeKvRollback`, `Formal.ServerAndPrefixCache`.
- Enforced by `scripts/verify_lean_proofs.py` with Windows `CreateMutexW` serialization (`max 1 lean.exe`), string-aware comment stripping, static forbidden-token scan, `-D warningAsError=true -D linter.unusedVariables=true`, and exact theorem-name set equality on `#print axioms`.

## Spill Audit (`cuobjdump --dump-resource-usage`)
- `ult_kernels.dll`: **54/54 `STACK:0`, 0 spills**
- `ult_run.exe`: **23/23 `STACK:0`, 0 spills**
- `ult_serve.exe`: **23/23 `STACK:0`, 0 spills**
- `ult_hot_sm86.cubin`: **4/4 `STACK:0`, 0 spills**
