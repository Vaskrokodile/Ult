# FlashFactor v3: Zero-Materialization Subspace, Full-Rank Monarch Manifold & Polar-Express

**FlashFactor** is a GPU-native PyTorch library (`flashfactor/`) combining zero-materialization subspace factorization, native full-rank Monarch tensor-core manifolds, cross-layer spectral coupling, Fisher null-space continual protection, and 3D batched Polar-Express orthogonalization.

Tested on an **NVIDIA GeForce RTX 3060 (12 GB)** (`PyTorch 2.6.0+cu124`, BF16 Tensor Cores + TF32), with **strictly matched learning rates (`1.2e-3`)**, **explicit actual parameter counts**, a **parameter-matched `22.49M` Dense baseline**, and **16-batch held-out validation loss**:

- **Drop-in `122.57M`-param dense-weight training (`FlashFactor-v2-Adam`)**: Keeps all `122.57M` dense weights while cutting peak VRAM by **37.5%** (`2184.7 MB` vs `3494.6 MB`), running **1.10x faster** than Dense AMP+AdamW (`16,612` vs `15,095 tok/s`) and **1.89x faster** than Standard GaLore (`8,803 tok/s`), with **1.3888** held-out val loss (vs `1.5978` Dense `122.6M`, `1.5248` Standard GaLore, `1.4285` LoRA).
- **Drop-in `122.57M`-param lowest-VRAM (`FF-v3-DirectBF16`)**: Lowest peak VRAM among `122.57M`-param methods (**2170.0 MB**, **37.9% saved**), **1.10x faster** than `122.6M` Dense (`16,617 tok/s`), with **1.5729** held-out val loss (trading loss quality vs `FlashFactor-v2-Adam` for native BF16 weights + 50% token-gated backward).
- **Structured `22.53M`-param Monarch (`FF-v3-Monarch-Polar` / `FF-v3-Monarch-Adam`)**: Replaces dense `nn.Linear` layers with `5.44x` fewer actual parameters (`22.53M` vs `122.57M` base) while preserving wide `d_model=1280` activations.
  - **vs same-width `122.57M` Dense**: **1.56x–1.63x faster** (`23,567–24,555` vs `15,095 tok/s`), **25.2% less VRAM** (`2613.4` vs `3494.6 MB`), and **1.2860–1.2913** val loss (vs `1.5978`).
  - **vs parameter-matched `22.49M` Dense (`d_model=512, d_ff=1728`)**: Monarch achieves **lower val loss** (**1.2860** vs **1.4672**) at equal parameter count (`22.53M` vs `22.49M`), **but** the narrow `22.49M` Dense baseline is **2.19x–2.28x faster** (`76.08` vs `166.81–173.80 ms/step`) and uses **57.1% less VRAM** (`1120.9` vs `2613.4 MB`) because Monarch retains `d_model=1280` activations and attention tensors.
- **Layer & SwiGLU MLP microbenchmarks (`SwiGLU-MLP-4096`, `4096 -> 11008 -> 4096`)**:
  - **Same-param (`135.27M`)**: `FlashFactor-v2-Adam` runs **2.11x faster** with **58.6% less VRAM** (`909.4` vs `2198.3 MB`); `FF-v3-DirectBF16` runs **2.00x faster** with **59.7% less VRAM** (`885.2 MB`).
  - **Structured Monarch (`11.60M` actual params = `11.66x` fewer params than `135.27M` Dense)**: `FF-v3-Monarch-Adam` runs **5.24x faster** (`14.063` vs `73.759 ms`) with **73.8% less VRAM** (`576.5 MB`); `FF-v3-Monarch-Polar` runs **3.91x faster** (`18.859 ms`) with **73.8% less VRAM**.

> **Benchmark Scope Disclosure:** `bench_transformer.py` evaluates short-horizon training (`240` steps, `~983K` tokens) on a **synthetic 256-vocabulary structured grammar, associative-recall, and modular-arithmetic corpus** (train seed `1337`, held-out val seed `9999` over 16 fixed batches). It is **not** a natural-language pretraining benchmark; in particular, at 240 steps and `LR=1.2e-3`, smaller/better-conditioned parameterizations converge faster than the `122.57M` dense model.

---

## Architecture & Modules Implemented

### Drop-In Dense Subspace Engine (`flashfactor/linear.py`, `optimizer.py`, `primitives.py`)
1. **Zero-Materialization Associative Backward (`weight.requires_grad = False`)**: Computes $R = (dY\,P)^\top X$ or $dY^\top(X Q)$ directly so full $d_{\text{out}} \times d_{\text{in}}$ gradients never touch HBM.
2. **Zero-SVD Warm-Started Block Krylov + Shifted Cholesky-QR2/3**: Implicit power iteration against $(X, dY)$ with Rayleigh–Ritz $r \times r$ `eigh` spectral sorting (`spectral_sort=True`).
3. **Length-Squared Importance Sampling**: On refresh steps (`refresh_sample_ratio < 1.0`), selects top-energy tokens by exact rank-1 Frobenius norm $\|dy_i\|_2 \|x_i\|_2$.
4. **Lazy-Merge Dual-Precision Subspace (`lazy_merge=True`)**: Stores base weights in BF16 and accumulates updates in an FP32 subspace delta $\Delta$, merging once per refresh while reusing $U = dY\,P$ and $H = X\,Q$ across forward/backward.
5. **DirectBF16 + Error-Feedback Carry + Token-Gated Backward (`direct_bf16=True`)**: Updates native BF16 weights directly via `addmm_` with an FP32 quantization-residual carry buffer, zero-sync 0D-scalar GPU clipping, and vectorized 3D cautious masking.

### Structured Manifold & Continual/MDL Modules (`flashfactor/monarch.py`, `moonshots.py`)
6. **Native Full-Rank Monarch Manifold (`MonarchFactorLinear`)**: Dense $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ is replaced by two batched 3D Tensor-Core blocks $w_1(b_1, n_1, b_2 c)$ and $w_2(b_2, b_1 c, n_2)$ with $b_1 b_2 c \ge \min(d_{\text{in}}, d_{\text{out}})$ (full matrix rank, substantially fewer parameters than dense). Includes closed-form Frobenius-optimal SVD projection `from_linear`.
7. **3D Batched Polar-Express + PolarAdam (`MonarchOptimizer(..., mode="polar_adam")`)**: Combines adaptive Adam second-moment scaling with **4-step minimax Polar Express** (`POLAR_EXPRESS_4_COEFFS`) executed in parallel across all Monarch blocks via 3D `torch.bmm`/`torch.baddbmm`.
8. **Cross-Layer 3D Global Spectral Bridge (`CrossLayerSpectralBridge`)**: Couples layers of identical shape through a shared global dictionary $(U, V)$ mixed via per-layer $(r_g, r_g)$ cores.
9. **Fisher Null-Space Continual Guard (`FisherNullSpaceGuard`)**: Calibrates per-layer top-$k$ activation cores via Cholesky-QR2 and projects Task B gradients into $(I - U U^\top)$—verified in Test 18 to cut Task A forgetting by **4.74x** (`1.6096` vs `0.3394`) while reducing Task B loss **33.7x** (`0.8504 -> 0.0252`).
10. **Variational Schatten-1 MDL Regularizer (`SpectralMDLRegularizer`)**: Penalizes $\frac{\lambda}{2}(\|W_1\|_F^2 + \|W_2\|_F^2)$ in $O(\mathrm{nnz})$ time with zero SVD.

---

## Verified RTX 3060 (12 GB) Benchmarks

### 1. Layer & SwiGLU MLP Microbenchmark (`bench_micro.py`, `bench_micro_results.json`)
Config: `rank=128`, `update_proj_gap=100`, BF16 Tensor Cores + FP32 Master Weights. Note that Monarch variants replace dense matrices with structured factorizations (`4.00x–11.66x` fewer actual parameters), whereas `FlashFactor-v2-Adam` and `FF-v3-DirectBF16` retain `1.00x` (full dense parameter count).

#### `Square-2048` (`2048 -> 2048`, `N=2048`)
| Method | Dense (M) | Actual (M) | Param Red | Steady (ms) | Refresh (ms) | Amort (ms) | vs Dense | Peak VRAM (MB) | VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 4.19 | 4.19 | 1.00x | 4.511 | 4.511 | 4.511 | 1.00x | 120.3 | 0.0% |
| Standard GaLore | 4.19 | 4.19 | 1.00x | 3.515 | 1134.722 | 14.827 | 0.30x | 163.8 | -36.2% |
| Full Muon (NS-5) | 4.19 | 4.19 | 1.00x | 17.570 | 17.570 | 17.570 | 0.26x | 136.2 | -13.3% |
| FlashFactor-v2-Adam | 4.19 | 4.19 | 1.00x | 5.410 | 14.204 | 5.498 | 0.82x | **78.9** | **34.4%** |
| FF-v3-DirectBF16 | 4.19 | 4.19 | 1.00x | 3.245 | 16.978 | 3.382 | 1.33x | 92.8 | 22.9% |
| FF-v3-Monarch-Adam | 4.19 | 1.05 | 4.00x | **2.855** | **2.855** | **2.855** | **1.58x** | 88.3 | 26.6% |
| FF-v3-Monarch-Polar | 4.19 | 1.05 | 4.00x | 3.842 | 3.842 | 3.842 | 1.17x | 84.3 | 29.9% |

#### `Square-4096` (`4096 -> 4096`, `N=2048`)
| Method | Dense (M) | Actual (M) | Param Red | Steady (ms) | Refresh (ms) | Amort (ms) | vs Dense | Peak VRAM (MB) | VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 16.78 | 16.78 | 1.00x | 13.683 | 13.683 | 13.683 | 1.00x | 368.3 | 0.0% |
| Standard GaLore | 16.78 | 16.78 | 1.00x | 11.720 | 9636.489 | 107.967 | 0.13x | 536.3 | -45.6% |
| Full Muon (NS-5) | 16.78 | 16.78 | 1.00x | 101.053 | 101.053 | 101.053 | 0.14x | 432.2 | -17.4% |
| FlashFactor-v2-Adam | 16.78 | 16.78 | 1.00x | 7.346 | 16.505 | 7.438 | 1.84x | 157.3 | 57.3% |
| FF-v3-DirectBF16 | 16.78 | 16.78 | 1.00x | 8.289 | 14.443 | 8.351 | 1.64x | 185.2 | 49.7% |
| FF-v3-Monarch-Adam | 16.78 | 2.10 | 8.00x | **3.205** | **3.205** | **3.205** | **4.27x** | 160.3 | 56.5% |
| FF-v3-Monarch-Polar | 16.78 | 2.10 | 8.00x | 4.160 | 4.160 | 4.160 | 3.29x | **152.3** | **58.7%** |

#### `SwiGLU-MLP-2048` (`2048 -> 5504 -> 2048`, `N=2048`)
| Method | Dense (M) | Actual (M) | Param Red | Steady (ms) | Refresh (ms) | Amort (ms) | vs Dense | Peak VRAM (MB) | VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 33.82 | 33.82 | 1.00x | 32.930 | 32.930 | 32.930 | 1.00x | 664.3 | 0.0% |
| Standard GaLore | 33.82 | 33.82 | 1.00x | 23.376 | 2823.222 | 51.374 | 0.64x | 560.5 | 15.6% |
| Full Muon (NS-5) | 33.82 | 33.82 | 1.00x | 120.455 | 120.455 | 120.455 | 0.27x | 532.2 | 19.9% |
| FlashFactor-v2-Adam | 33.82 | 33.82 | 1.00x | 20.373 | 56.667 | 20.736 | 1.59x | 295.3 | 55.5% |
| FF-v3-DirectBF16 | 33.82 | 33.82 | 1.00x | 20.869 | 47.625 | 21.137 | 1.56x | 298.6 | 55.0% |
| FF-v3-Monarch-Adam | 33.82 | 5.80 | 5.83x | **9.853** | **9.853** | **9.853** | **3.34x** | **270.3** | **59.3%** |
| FF-v3-Monarch-Polar | 33.82 | 5.80 | 5.83x | 12.801 | 12.801 | 12.801 | 2.57x | **270.3** | **59.3%** |

#### `SwiGLU-MLP-4096` (`4096 -> 11008 -> 4096`, `N=1024`)
| Method | Dense (M) | Actual (M) | Param Red | Steady (ms) | Refresh (ms) | Amort (ms) | vs Dense | Peak VRAM (MB) | VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 135.27 | 135.27 | 1.00x | 73.759 | 73.759 | 73.759 | 1.00x | 2198.3 | 0.0% |
| Standard GaLore | 135.27 | 135.27 | 1.00x | 52.880 | 23657.225 | 288.924 | 0.26x | 2012.4 | 8.5% |
| Full Muon (NS-5) | 135.27 | 135.27 | 1.00x | 708.891 | 708.891 | 708.891 | 0.10x | 1940.2 | 11.7% |
| FlashFactor-v2-Adam | 135.27 | 135.27 | 1.00x | 34.706 | 65.332 | 35.012 | 2.11x | 909.4 | 58.6% |
| FF-v3-DirectBF16 | 135.27 | 135.27 | 1.00x | 36.673 | 63.833 | 36.945 | 2.00x | 885.2 | 59.7% |
| FF-v3-Monarch-Adam | 135.27 | 11.60 | 11.66x | **14.063** | **14.063** | **14.063** | **5.24x** | **576.5** | **73.8%** |
| FF-v3-Monarch-Polar | 135.27 | 11.60 | 11.66x | 18.859 | 18.859 | 18.859 | 3.91x | **576.5** | **73.8%** |

---

### 2. End-to-End Synthetic Transformer LM Benchmark (`bench_transformer.py`, `bench_results.json`)
Pre-LN RoPE + RMSNorm + SwiGLU (`6 layers, d_model=1280, n_heads=16, d_ff=3584` base; parameter-matched `22.5M` Dense uses `6 layers, d_model=512, n_heads=8, d_ff=1728`), `seq_len=256`, `batch_size=16`, `r=64`, `T=50`, `240` steps, **strictly matched LR `1.2e-3`** with cosine decay (including `other_lr` on embeddings/norms/LM head) across all 9 methods, evaluated on a **16-batch held-out validation split (`seed=9999`)** of the synthetic 256-vocab grammar/associative-recall/modular-arithmetic corpus.

| Method | Base (M) | Actual (M) | Trainable* (M) | ms/step | Speedup vs 122M | Throughput (tok/s) | Peak VRAM (MB) | VRAM Saved vs 122M | Held-Out Val Loss | Final Train Loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 122.57 | 122.57 | 122.57 | 271.35 | 1.00x | 15,095 | 3494.6 | 0.0% | 1.5978 | 1.5650 |
| **Dense AMP+AdamW (22.5M)** | **22.49** | **22.49** | **22.49** | **76.08** | **3.57x** | **53,837** | **1120.9** | **67.9%** | 1.4672 | 1.4222 |
| LoRA (`r=64`, LR `1.2e-3`) | 122.57 | 132.10 | 10.21 | 238.11 | 1.14x | 17,202 | 2225.3 | 36.3% | 1.4285 | 1.3786 |
| Standard GaLore | 122.57 | 122.57 | 122.57 | 465.27 | 0.58x | 8,803 | 2653.8 | 24.1% | 1.5248 | 1.4920 |
| **FlashFactor-v2-Adam** | 122.57 | 122.57 | 0.67* | 246.57 | 1.10x | 16,612 | 2184.7 | 37.5% | **1.3888** | 1.3469 |
| **FF-v3-DirectBF16** | 122.57 | 122.57 | 0.67* | 246.50 | 1.10x | 16,617 | **2170.0** | **37.9%** | 1.5729 | 1.5392 |
| **FF-v3-Monarch-Adam** | 122.57 | **22.53** | 22.53 | 166.81 | 1.63x | 24,555 | 2613.4 | 25.2% | 1.2913 | 1.2444 |
| **FF-v3-Monarch-Polar** | 122.57 | **22.53** | 22.53 | 173.80 | 1.56x | 23,567 | 2613.4 | 25.2% | **1.2860** | 1.2418 |
| **FF-v3-CrossLayerMon** | 122.57 | **23.49** | 23.49 | 200.10 | 1.36x | 20,470 | 2685.3 | 23.2% | 1.2898 | 1.2474 |

*\*For `FlashFactor-v2-Adam` and `FF-v3-DirectBF16`, `Trainable (autograd)` reports `requires_grad=True` parameters (`0.67M` embeddings/norms/LM head) because all `121.90M` `FlashFactorLinear` weights intentionally set `requires_grad=False` and are updated via zero-materialization projected gradients `_proj_grad`.*

---

## Quick Start

### Option A: Native Full-Rank Monarch + PolarAdam (22.5M Structured Params, Lowest Val Loss)
```python
import torch
from flashfactor import MonarchOptimizer, replace_linear_with_monarch

replace_linear_with_monarch(model, min_dim=512, compute_dtype=torch.bfloat16)
optimizer = MonarchOptimizer(model, lr=1.2e-3, mode="polar_adam")  # or mode="cautious_adam"

optimizer.zero_grad()
loss = model(x, y)
loss.backward()
optimizer.step()
```

### Option B: Drop-In Dense Weights (`FlashFactor-v2-Adam` / `FF-v3-DirectBF16` — Keeps Full 122.6M Dense Weights)
```python
import torch
from flashfactor import FlashFactorOptimizer, replace_linear_with_flashfactor

replace_linear_with_flashfactor(
    model, rank=64, compute_dtype=torch.bfloat16, lazy_merge=True,
    n_power_iters=2, spectral_sort=True, refresh_sample_ratio=0.5,
)
optimizer = FlashFactorOptimizer(model, lr=1.2e-3, mode="adam", cautious=True, update_proj_gap=50)
```

### Run Full Verification & Benchmarks
```powershell
python -u tests/test_flashfactor.py   # 21/21 math & numerical checks
python -u bench_micro.py              # Layer & SwiGLU MLP microbenchmark -> bench_micro_results.json
python -u bench_transformer.py        # Transformer LM benchmark -> bench_results.json
```
