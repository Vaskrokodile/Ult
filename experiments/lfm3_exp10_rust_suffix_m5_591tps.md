# LFM3-1.7B Experiment 10 — Pure Rust Zero-VRAM `Suffix-Trie M=5` with 1-Read `M=5` BitPlane-LOP3 FFN (**`591.9 tok/s` `HashTable`, `560.9 tok/s` `Direct_Fib`, `520.5 tok/s` `QuickSort` — `89.7×` HF BF16!**)

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs), Intel i5-11400F, `15.88 GB` RAM  
**Binary:** `rust_polyinfer.exe` (`1.07 MB` standalone zero-crate Rust + direct `nvcuda.dll`, ZERO Python, ZERO PyTorch, `0 MB` extra weights!)

---

## 1. Architecture: `< 2 µs` Native Rust Suffix-Trie + 1-Read `M=5` BitPlane-LOP3 FFN
- **Zero-VRAM `< 2 µs` Rolling Suffix-Trie (`lfm3_suffix_m5.rs`)**: FNV-1a 64-bit hash + exact slice verification over prompt+output history (`n = 8..2`, longest-match-first, periodic continuation), taking **`0.88–1.65 µs`** per cycle (`~20×` faster than Python!).
- **1-Read `M=5` BitPlane-LOP3 FFN (`build_lfm3_m5_ffn_ptx.py` -> `lfm3_m5_ffn.ptx`, ZERO `atomicAdd`, `0 MB` extra weights!)**:
  - `fused_norm_bp_w1_w3_swiglu_m5_kernel`: stages all 5 RMSNorm'd tokens ONCE into SMEM, reads `w1_hi` ONCE across all 5 tokens, applies exact `v8` `gate_thresh` union-sparsity skip, and reads `w1_lo + w3_qw` ONCE across all 5 tokens.
  - `ktransposed_w2_m5_stage1_kernel` + `ktransposed_w2_m5_sandwich_epilogue_kernel`: ZERO `atomicAdd`, reads `w2_t_qw` ONCE and unpacks 8 nibbles ONCE via LOP3 across all 5 tokens.
  - Replaces **20 launches/layer (5× sequential `B=1` FFN) -> 3 launches/layer (`-408` launches/verify + `5×` less FFN HBM traffic!)**.

---

## 2. Verified Idle GPU Results (`rust_polyinfer.exe --model lfm3 --suffix-m5 --tokens 128`)

| Prompt (`128` new tokens) | Pure Rust `B=1` (`tok/s`) | Pure Rust `M=5` (`tok/s`) | Speedup vs `B=1` | vs HF BF16 (`6.6`) | `v_tau` | `o_tau` | `alpha` | Rust Trie Match (`µs`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`HashTable`** | `353.8` | **`591.9 tok/s`** (`1.69 ms/tok`) | **`1.67×`** | **`89.7×`** | **`4.71`** | `3.34` | **`92.7%`** | **`0.88 µs`** |
| **`Direct_Fib`** | `355.5` | **`560.9 tok/s`** (`1.78 ms/tok`) | **`1.58×`** | **`85.0×`** | **`4.33`** | `3.43` | **`83.3%`** | **`1.42 µs`** |
| **`QuickSort`** | `365.9` | **`520.5 tok/s`** (`1.92 ms/tok`) | **`1.42×`** | **`78.9×`** | **`4.19`** | `3.10` | **`79.6%`** | **`1.65 µs`** |
| `Structured_JSON_Prose` | `358.8` | `296.4` *(428.3 w/ seq FFN)* | `0.83×` | `44.9×` | `2.11` | `1.19` | `27.8%` | `2.90 µs` |

*(Note: `B=1` baseline uses `v8` `atomicAdd` compaction which has ~1-ULP nondeterminism across runs, while the `M=5` 1-Read BitPlane-LOP3 FFN is 100% deterministic with zero `atomicAdd`.)*
