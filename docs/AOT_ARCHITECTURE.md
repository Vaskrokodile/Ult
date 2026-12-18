# `ult` — Production AOT C++20 / CUDA 13.3 Architecture (`docs/AOT_ARCHITECTURE.md`)

> Technical architecture reference for `ult`'s Ahead-of-Time (AOT) compiled C++20 / CUDA 13.3 kernel library (`ult_kernels.dll`), unified C ABI (`include/ult/ult_c_api.h`), Ampere `sm_86` Cooperative Persistent Decode Megakernel, Direct-Quantized INT8 Tensor Core Prefill, `python/ult/` typed SDK, and zero-crate Rust FFI (`rust_polyinfer/src/ult_aot.rs`).

---

## 1. Design Philosophy & SOTA Inspirations

This refactor replaces ad-hoc inline-Python-string NVRTC spaghetti with a modular, compiler-verified AOT C++20/CUDA codebase inspired by:

| Production Reference | Pattern Adopted in `ult` AOT |
|---|---|
| **SGLang (`sgl-kernel`)** | Clean CMake/Ninja AOT build, strict compiler warnings (`/W4`, `-Wall -Wextra`), single exported C ABI shared library (`ult_kernels.dll` / `libult_kernels.so`), modular per-domain static libraries (`ult_core`, `ult_quant`, `ult_attn`, `ult_moe`, `ult_megakernel`). |
| **`llama.cpp` (`vecdotq.cuh` / `mmq.cuh`)** | Exact `vecdotq.cuh` inner loops (`__vsubss4` for `Q6_K`, `__vcmpne4`/`__vsub4` + pure int32 scale fold for `IQ2_S`), compile-time `static_assert(sizeof(...))` on every GGUF block struct, direct-quantized SMEM decode into INT8 Tensor Cores. |
| **Strata (`engine/src/`)** | Branchless `uint16_t` scale unpack for `Q4_K`/`Q5_K`, `isfinite()` NaN/+Inf/-Inf guards on every `Q8_1` quantizer, strict IEEE-754 math (zero global `--use_fast_math`). |
| **vLLM (Marlin)** | `lop3.b32 (0xEA)` + `0x64006400u` FP16x2 magic-bias W4A16 dequantization with exact `silu` and zero `atomicAdd` overhead. |
| **HazyResearch `Megakernels`** | Single-launch cooperative persistent decode megakernel (`cudaLaunchCooperativeKernel`, `2/SM` = `56` blocks on RTX 3060) with `2 × 16 KiB` ping-pong paged SMEM via `cp.async.cg.shared.global`, in-kernel instruction interpreter (`UltMegaOp`), and grid-wide `cooperative_groups::this_grid().sync()` barriers. |

---

## 2. Directory Layout & Build System

```
CMakeLists.txt                  # C++20 + CUDA 13.3, sm_86 SASS + PTX, /W4, ZERO --use_fast_math
CMakePresets.json               # Ninja Release/Debug presets
scripts/build_aot.ps1           # 1-command MSVC + NVCC + Ninja build + CTest runner

include/ult/
├── ult_c_api.h                 # Stable extern "C" ABI (versioned, 0 C++ name mangling)
├── core/
│   ├── ult_status.h            # Typed UltStatus error codes + ult_status_string()
│   ├── ult_types.h             # 11 static_assert-verified quant block structs + UltDeviceInfo (296B)
│   ├── ult_math.cuh            # Exact IEEE-754 silu, rsqrtf, safe f16/bf16, warp reductions
│   ├── ult_ptx.cuh             # Ampere sm_86 PTX: dp4a, lop3, cp.async.cg.L2::256B, mma.m16n8k32
│   └── test_harness.hpp        # Deterministic GPU/CPU oracle harness (cos, max_abs, median timing)
├── quant/
│   ├── q8_1.cuh                # NaN/Inf-safe BlockQ8_1 + pre-scaled BlockQ8_1_Pre quantizers
│   ├── ggml_vecdotq.cuh        # Q4_K, Q5_K, Q6_K, IQ2_S, W2_v3, Q4_1 M=8 INT8 TC headers
│   └── w4a16_lop3.cuh          # Marlin-style W4A16 LOP3 GEMV + Fused Gate+Up+SwiGLU
├── attn/
│   ├── gqa_splitk.cuh          # GQA-shared, Split-KV, uint4 LDG.E.128 INT8 dp4a + Quest-64
│   └── qsa_sparse.cuh          # Fixed QSA=2048/512 sparse attention (tail-preserving, 0 dupes)
├── moe/
│   ├── moe_dispatch.cuh        # 1-warp fused MoE split/reduce dispatch
│   └── moe_prefill_tc.cuh      # Direct-Quantized INT8 TC Prefill (W2_G128 & Q4_1, zero BF16 HBM)
└── megakernel/
    └── persistent_decode.cuh   # 64B UltMegaOp ABI + cooperative persistent decode launcher

csrc/
├── core/       (runtime.cu, c_api.cpp, runtime_internal.hpp)
├── quant/      (q8_1_quant.cu, ggml_gemv.cu, w4a16_lop3.cu)
├── attn/       (gqa_paged_splitk.cu, qsa_sparse_attn.cu)
├── moe/        (moe_dispatch_reduce.cu, moe_prefill_tc.cu)
├── megakernel/ (persistent_decode.cu)
└── tests/      (test_main.cpp, test_quant.cu, test_attn_moe.cu, test_megakernel.cu)

python/ult/
├── __init__.py                 # Public Python SDK exports
├── config.py                   # Zero hardcoded E:\ paths (ULT_MODELS_DIR, ULT_CACHE_DIR, ULT_LIB_PATH)
├── ops.py                      # Typed ctypes bindings to ult_kernels.dll + CUDAGraph compatibility
└── tests/test_aot_bindings.py  # End-to-end Python <-> C ABI + CUDAGraph parity tests

rust_polyinfer/src/
├── ult_aot.rs                  # Zero-crate Win32 LoadLibraryA bindings to ult_kernels.dll (296B ABI)
└── qwen4_bpe.rs                # Audited Unicode \p{L} + longest-first special-token Qwen4 BPE
```

---

## 3. Verified Kernel Measurements (RTX 3060 12 GB, `sm_86`, Zero `--use_fast_math`)

All measurements below are from `ctest --output-on-failure` (`build/bin/ult_tests.exe`) on NVIDIA GeForce RTX 3060 (`sm_86`, 28 SMs, ~305 GB/s practical GDDR6 roofline):

| Kernel / Module | Measured Performance | Parity vs FP32/FP64 Oracle | Key Property |
|---|---|---|---|
| **Quantize `BlockQ8_1`** (`q8_1_quant.cu`) | Bandwidth-bound | **`cos = 1.000000`** | Clamps `NaN` / `+Inf` / `-Inf` safely |
| **`Q5_K` Decode GEMV** (`ggml_gemv.cu`) | **`290.90–299.55 GB/s`** | **`cos >= 0.999999`** | Branchless `uint16_t` scale unpack (~98% roofline) |
| **`Q4_K` Decode GEMV** (`ggml_gemv.cu`) | **`240.79–294.19 GB/s`** | **`cos >= 0.999999`** | Branchless `uint16_t` scale unpack |
| **`Q6_K` Decode GEMV** (`ggml_gemv.cu`) | **`268.26–271.44 GB/s`** | **`cos >= 0.999999`** | 1-cycle `__vsubss4(w, 0x20202020)` |
| **`W2_v3` Cold-Expert GEMV** (`ggml_gemv.cu`) | **`243.12 GB/s`** | **`cos >= 0.999998`** | Pre-scaled SMEM `BlockQ8_1_Pre` |
| **`IQ2_S` Decode GEMV** (`ggml_gemv.cu`) | **`159.97 GB/s`** | **`cos >= 0.999998`** | `__vcmpne4`+`__vsub4` + pure int32 scale fold |
| **`W4A16 LOP3` Fused SwiGLU** (`w4a16_lop3.cu`) | **`206.33 GB/s`** | **`cos >= 0.999999`** | Marlin `lop3.b32`, exact `silu`, zero `atomicAdd` |
| **`Q4_1 M=8` INT8 TC** (`ggml_gemv.cu`) | **`160.06 GB/s`** | **`cos >= 0.999998`** | `mma.sync.m16n8k32` + non-multiple-of-64 `N` OOB canary PASS |
| **GQA-Shared Split-KV INT8 `dp4a`** (`gqa_paged_splitk.cu`) | **`1.25 ms` @ `131,072`** | **`cos = 0.9999969`** | All GQA heads share 1 KV read; saturates all 28 SMs |
| **Quest-64 `128K` Sparse Attn** (`gqa_paged_splitk.cu`) | **`0.227 ms` @ `131,072`** | **`6/6 (100%)` 3-needle recall** | Exact top-K super-page selection |
| **Fixed `QSA=2048/512` Sparse Attn** (`qsa_sparse_attn.cu`) | Sub-ms | **`cos = 0.9999984`** | `16/16` recent tail preserved, `0` duplicates |
| **MoE 1-Warp Split/Reduce** (`moe_dispatch_reduce.cu`) | Sub-10 µs | **`100%` exact** | Zero-atomic warp-level routing & accumulation |
| **Direct-Quantized INT8 TC Prefill** (`moe_prefill_tc.cu`) | **`20.32 TFLOP/s` (`W2_G128`)** · **`13.44 TFLOP/s` (`Q4_1`)** | **`cos = 0.9999986`** | Zero global BF16 weight expansion |
| **Persistent Cooperative Megakernel** (`persistent_decode.cu`) | **`214.70 µs`** vs `462.56 µs` unfused (**`2.15×`**) | **`cos = 1.00000000`, `max_abs = 0.0`** | 4-layer / 36 ops in **1 cooperative launch** (`56` blocks, `2×16 KiB` `cp.async` SMEM) |

---

## 4. Building & Running All Verification Suites

```powershell
# 1. Build AOT C++20/CUDA library (ult_kernels.dll) + run 19/19 CTest GPU/CPU oracle tests
.\scripts\build_aot.ps1

# 2. Python AOT ctypes bindings + CUDAGraph parity + Dashboard server tests (17/17)
python -m pytest -q python/ult/tests/ app/server/test_ult_server.py

# 3. Pure Rust AOT FFI + audited Qwen4 BPE unit tests (9/9)
cd rust_polyinfer; cargo test -q; cd ..

# 4. FlashFactor v3 training & unbiased Horvitz-Thompson backward tests (22/22)
python -u training/tests/test_flashfactor.py

# 5. Qwen4 QSA tail-fix & vecdotq kernel tests
python -u qwen4_moe/test_qsa_tail_fix.py
python -u qwen4_moe/test_vecdotq_upgrades.py
```

---

## 5. Spaghetti Elimination Summary

As part of the AOT transition, **146 dead prototype/wave scripts and stale JSON artifacts (`-56,396` lines)** were removed across `inference/`, `qwen4_moe/`, and `nanbeige_engine/` with **0 unresolved imports** across all remaining Python modules, and all hardcoded `E:\` paths were replaced by environment-configurable paths in `python/ult/config.py` (`ULT_MODELS_DIR`, `ULT_CACHE_DIR`, `ULT_LIB_PATH`, `ULT_TMP_DIR`).
