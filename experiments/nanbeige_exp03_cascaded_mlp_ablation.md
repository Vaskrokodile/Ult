# Nanbeige4.3-3B — Experiment 03 (Wave 2 Ablation): BitPlane-Split Cascaded Asymmetric `Q4_1` MLP & SwiGLU Negative-Lobe Discovery

**Model:** [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`22L × 2 Loops = 44 Logical Layers`)  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `217 GB/s` WDDM)  
**Artifacts:** [`nanbeige_cascaded_kernels.py`](../nanbeige_engine/nanbeige_cascaded_kernels.py), [`test_nanbeige_cascaded.py`](../nanbeige_engine/test_nanbeige_cascaded.py), [`bench_nanbeige_wave3_cascaded.py`](../nanbeige_engine/bench_nanbeige_wave3_cascaded.py)

---

## 1. Hypothesis & Kernel Verification

We implemented a 2-bit MSB / 2-bit LSB BitPlane-Split Cascaded Asymmetric `Q4_1` MLP (`W1_hi 2b scout -> uniform warp early exit -> conditional W1_lo 2b refine + W3 + sparse transposed W2_T`) with zero net VRAM overhead (`drop_dense_gate=True, drop_dense_down=True`, `8.894 GiB` at `128K`).

- **Synthetic / Exactness Unit Test (`test_nanbeige_cascaded.py`)**:
  - At `tau = -100.0` (`100%` keep): `cos = 0.999999` vs dense `Q4_1` (bit-exact verification).
  - At `tau = 0.50` (`36.4%` keep): `152.58 µs` vs `205.72 µs` dense (`1.35×` faster MLP).

---

## 2. Full-Model Sweep (`44` Logical Layers, Full Exact `Q4_1` LM Head, `U=16` CUDAGraph)

| `(tau_loop0, tau_loop1)` | Real Keep % (`L0 / L1`) | Short `tok/s` (`ms/tok`) | `4K` `tok/s` | `cos` vs HF BF16 (`Prose/Code/Math`) | Raw Text Verdict |
|---|---:|---:|---:|---:|---|
| **`(-100, -100)` (Exact Check)** | `100.0% / 100.0%` | `51.20` (`19.53 ms`) | `44.42` | `0.949 / 0.901 / 0.924` | **PASS** (100% fluent, confirms exact kernel math) |
| `(0.00, 0.00)` | `30.6% / 38.9%` | **`76.97`** (`12.99 ms`) | `58.58` | `0.233 / 0.375 / 0.401` | **FAIL** (garbled multilingual collapse) |
| `(0.15, 0.00)` | `23.7% / 39.7%` | **`78.36`** (`12.76 ms`) | `60.60` | `0.120 / 0.643 / 0.358` | **FAIL** (garbled collapse) |
| `(0.25, 0.10)` | `19.9% / 34.8%` | **`80.62`** (`12.40 ms`) | `61.67` | `0.489 / 0.458 / 0.194` | **FAIL** (garbled collapse) |
| `(0.35, 0.15)` | `16.6% / 31.4%` | **`83.08`** (`12.04 ms`) | `63.39` | `-0.027 / 0.161 / 0.187` | **FAIL** (garbled collapse) |

---

## 3. Root Cause & Strategic Decision

1. **Why SwiGLU Gate Pruning Breaks on `Nanbeige4.3-3B`:** Unlike ReLU (`ReLU(g) = 0` for all `g <= 0`), `SiLU(g) = g * sigmoid(g)` has a non-trivial negative lobe reaching **`-0.278` at `g = -1.278`**. Pruning `61–77%` of neurons with `g < 0` across **44 recursive logical layers** causes exponential compounding drift (`cos` drops from `0.95` to `< 0.40`).
2. **Threshold Break-Even:** Because the sparse 2-stage MLP only outperforms our `302 GB/s` fused dense `Q4_1` SwiGLU kernel below `~42%` keep, retaining the negative SiLU lobe (`tau <= -1.5`, `keep > 75%`) is strictly slower than dense `Q4_1`.
3. **Conclusion:** We **reject** lossy MLP gate pruning for production decoding and pivot to **100% lossless (`EXACT=True`)** acceleration in Wave 3: **Ridge-Aligned `Loop-0 -> Loop-1` Bridge + Single-Pass `T=4` Cross-Loop Lockstep Tree**!
