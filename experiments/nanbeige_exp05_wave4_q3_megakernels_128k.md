# Nanbeige4.3-3B — Experiment 05 (Wave 4 Turbo): Hybrid `Q3_1` Group-64 (`3.50 bpw`) MLPs + Zero-Glue Fusions + `40pg` `128K` Quest (**`60.82 tok/s` Non-Speculative AT `128K` in `8.574 GiB` VRAM!**)

**Model:** [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`22L × 2 Loops = 44 Logical Layers`, `V = 166,144`, Full Exact `Q4_1` LM Head)  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `217–302 GB/s` WDDM)  
**Artifacts:** [`probe_q3_fidelity.py`](../nanbeige_engine/probe_q3_fidelity.py), [`nanbeige_wave4_kernels.py`](../nanbeige_engine/nanbeige_wave4_kernels.py), [`test_nanbeige_wave4_kernels.py`](../nanbeige_engine/test_nanbeige_wave4_kernels.py), [`engine_nanbeige.py`](../nanbeige_engine/engine_nanbeige.py), [`bench_nanbeige_wave4_turbo.py`](../nanbeige_engine/bench_nanbeige_wave4_turbo.py), [`wave4_turbo_results.json`](../nanbeige_engine/wave4_turbo_results.json)

---

## 1. Engineering Breakthroughs (`-2.62 ms/tok` at `128K`, `-319 MiB` VRAM)

1. **Hybrid 18L Asymmetric Group-64 `Q3_1` (`3.50 bpw`) + Edge `{0, 1, 20, 21}` `Q4_1` MLPs**:
   - Fidelity gate (`probe_q3_fidelity.py`) showed keeping the 4 loop-boundary layers `{0, 1, 20, 21}` at `Q4_1` while packing the middle 18 layers `{2..19}` into 2-bit lower + 1-bit MSB `Q3_1` Group-64 (`28 bytes / 64 weights = 3.50 bpw`, `-30%` MLP bytes!) jumps `Code` cosine from `0.502` (all-22L G64) to **`0.861`** (`Prose = 0.908`, `Math = 0.905`) with 100% fluent text!
   - `q3_1_g64_fused_gate_up_swiglu_q8_1`: **`136.81 -> 105.39 µs` (`1.30×`)** | `q3_1_g64_gemv_add_res`: **`75.19 -> 60.19 µs` (`1.25×`)** (`cos = 0.999998`), saving **`-1.67 ms/tok`** across 36 hybrid logical layers AND **`-319 MiB` VRAM** (`8.574 GiB` total at `128K`!).
2. **Zero-Glue Megakernel Fusions**:
   - `rmsnorm_q8_1_vec4` (`uint4` 128-bit vectorized BF16 loads): **`8.77 -> 2.70 µs` (`3.25×` faster, `-0.53 ms/tok` across 88 calls!)**, `max_abs = 0.000000`.
   - `rope_kv_int4_write_quest_quant_q_dpos` + `gqa6_int4_sparse_attn_q8_out_dpos`: fuses `quant_q_i8` into RoPE/KV write and fuses `quantize_x_q8_1` into Attention Combine, eliminating **88 kernel launches + 44 BF16 round-trips**!
3. **Tuned `40pg` (`top_p=32, sink=2, local=6 = 1,280 tok`) `128K` Cross-Loop Shared Quest**:
   - Verified `cos = 0.995402` vs `74pg` (`top_p=64`) at `128K` while nearly halving `128K` sparse attention latency!

---

## 2. Multi-Context `B=1` `U=16` CUDAGraph Sweep (`512 -> 131,072` / `128K`, 100% Non-Speculative)

| Context | HF Eager BF16 | Wave 1 (`Q4_1`, `74pg`) | **Wave 4 Turbo (`Hybrid Q3_1`, `40pg`, Zero-Glue)** | Gain vs Wave 1 | VRAM (`128K`) |
|---:|---:|---:|---:|---:|---:|
| Short (`Prose/Code/Math`) | `10.05–11.82` | `61.94–63.06` | **`68.64–69.55 tok/s`** (`14.38 ms`) | **`+10.3%`** (`6.8×` BF16!) | `8.574 GiB` |
| **`512`** | `12.56` | `61.32` | **`66.69 tok/s`** (`14.99 ms`) | **`+8.8%`** (`5.31×` BF16!) | `8.574 GiB` |
| **`4,096` (4K)** | `9.11` | `54.12` | **`62.95 tok/s`** (`15.89 ms`) | **`+16.3%`** (`6.91×` BF16!) | `8.574 GiB` |
| **`16,384` (16K)** | **OOM** | `53.51` | **`63.12 tok/s`** (`15.84 ms`) | **`+18.0%`** | `8.574 GiB` |
| **`32,768` (32K)** | **OOM** | `53.83` | **`62.43 tok/s`** (`16.02 ms`) | **`+16.0%`** | `8.574 GiB` |
| **`65,536` (64K)** | **OOM** | `53.27` | **`61.07 tok/s`** (`16.37 ms`) | **`+14.6%`** | `8.574 GiB` |
| **`131,072` (128K)** | **OOM** | `52.45` | **`60.82 tok/s`** (**`16.44 ms`**) | **`+16.0%`** (`15.6×` vs 8K!) | **`8.574 GiB`** |

---

## 3. Verbatim 64-Token Outputs (Wave 4 Turbo, Full Exact `Q4_1` LM Head, Zero Typos)

- **Prose (`68.64 tok/s`, `cos = 0.908327`):**
  > `We need answer. User asks "Explain how a hash table handles collisions:" likely general explanation. Need provide clear explanation. Could include definition, collision, handling methods (open addressing and closed/resizing), maybe mention common approaches. Need not overdo but desired oververbosity 5. Need answer likely educational. We`

- **Code (`68.78 tok/s`, `cos = 0.853360`):**
  > `We need answer likely user asks "Write a Python function to compute Fibonacci numbers:" Ambiguous. Need provide function. We need decide what exactly. Could provide multiple approaches maybe iterative and recursive? Since prompt minimal. We should clarify? We can write a Python function to compute Fibonacci numbers. Need likely answer with code and`

- **Math (`69.55 tok/s`, `cos = 0.904823`):**
  > `We need answer user asks "Prove that there are infinitely many prime numbers:" likely wants proof. Need provide clear proof. Could use Euclid-style: assume finite primes, construct composite, contradiction. Need be careful because "prove there are infinitely many prime numbers" standard. We can present several proofs maybe. Desired oververb`
