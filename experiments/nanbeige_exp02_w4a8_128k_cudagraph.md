# Nanbeige4.3-3B — Experiment 02 (Wave 1): Asymmetric `Q4_1` `__dp4a` + `128K` `INT4` KV + Cross-Loop Shared Quest + `U=16` Autonomous `CUDAGraph`

**Model:** [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`22L × 2 Loops = 44 Logical Layers`, `H=3072`, `I=10752`, `48Q/8KV`, `D=128`, `V=166,144`)  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `217 GB/s` WDDM) + Intel Core i5-11400F + 15.88 GB RAM  
**Artifacts:** [`nanbeige_kernels.py`](../nanbeige_engine/nanbeige_kernels.py), [`quant_nanbeige.py`](../nanbeige_engine/quant_nanbeige.py), [`engine_nanbeige.py`](../nanbeige_engine/engine_nanbeige.py), [`bench_nanbeige_wave1.py`](../nanbeige_engine/bench_nanbeige_wave1.py), [`wave1_results.json`](../nanbeige_engine/wave1_results.json)

---

## 1. Architecture & Memory Footprint (100% Resident in 12 GB VRAM @ `128K`)

- **Asymmetric Group-32 `Q4_1` Quantization (`quant_nanbeige.py`)**:
  - `min_cos = 0.99670` across all 22 physical layers + `lm_head` (`0.99697`) + `embed_tokens` (`0.99696`).
  - Total weights: **`2.427 GiB`** (`22L = 1.833 GiB`, `lm_head = 304.2 MiB`, `embed_tokens = 304.2 MiB`).
- **`131,072` (`128K`) Native Group-32 `INT4` KV Cache (44 Logical Layers)**: `6.188 GiB` VRAM.
- **2-Stage Parallel Block-32 Quest `INT8` Page Indexer (`128` CTAs, `62.5 µs` @ `128K`)**:
  - **Cross-Loop Shared Quest (`share_quest_across_loops=True`)**: Reuses Loop 0's selected top-64 + 2 sink + 8 local pages in Loop 1, saving **`-168 MiB` VRAM** (`8.893 GiB` total vs `9.058 GiB`) and **`+3.20 tok/s` at `128K`** with identical `cos` and identical 64-token outputs!
- **Autonomous `U=16` GPU-Feedback `CUDAGraph`**: Executes 16 full 44-layer tokens per single `cuGraphLaunch` with **0.0 MB** graph pool VRAM delta and ZERO host-device syncs.

---

## 2. Diagnostic Discovery: Why Full Exact `Q4_1` LM Head (`0.998 ms/tok`) Beats `C2F-128` on `Nanbeige4.3-3B`

We initially tested our Rank-128 Stride-256 `C2F-128` LM Head (`80.7 µs`). While it achieved `55.30 tok/s` at `128K`, strict raw-text inspection caught garbled output (`"Infineity in the Prime Family Viewport of the Naturlasse..."`). Root-cause analysis revealed:
- `Nanbeige4.3-3B`'s untied `166,144 × 3,072` `lm_head.weight` has a **flat, high-rank singular value spectrum**: even with exact `z_cos = 1.000000`, Rank-128 Stage-1 scored the true top-1 token `2359` (exact logit `46.50`) at `3.25` (rank `372/649` in its block -> `true_in_cands=False`).
- Switching to **Full Exact `Q4_1` `__dp4a` LM Head (`use_c2f=False`)** evaluates all `166,144` tokens in **`0.998 ms/tok`**, saves **`12.75 MB` VRAM**, and restores **100% fluent, zero-typo reasoning output** across all prompts.

---

## 3. Multi-Context `B=1` Decode Sweep (`512 -> 131,072` / `128K`)

| Context | HF Eager BF16 | Wave 1 (`share_quest=False`, Full `Q4_1` LM) | Wave 1 (`share_quest=True`, Full `Q4_1` LM) | Speedup vs BF16 | VRAM (`share_quest=True`) |
|---:|---:|---:|---:|---:|---:|
| Short (`Prose/Code/Math`) | `10.05–11.82 tok/s` | **`63.60 tok/s`** (`15.72 ms`) | **`63.06 tok/s`** (`15.86 ms`) | **`5.3×–6.3×`** | `8.893 GiB` |
| **`512`** | `12.56 tok/s` (`79.60 ms`) | `61.28 tok/s` (`16.32 ms`) | **`61.32 tok/s`** (`16.31 ms`) | **`4.88×`** | `8.893 GiB` |
| **`4,096` (4K)** | `9.11 tok/s` (`109.81 ms`) | `51.93 tok/s` (`19.26 ms`) | **`54.12 tok/s`** (`18.48 ms`) | **`5.94×`** | `8.893 GiB` |
| **`8,192` (8K)** | `3.90 tok/s` (`256.63 ms`) | — | — | — | — |
| **`16,384` (16K)** | **OOM / Thrash** | `39.92 tok/s` (`25.05 ms`) | **`53.51 tok/s`** (`18.69 ms`) | **∞ (fits!)** | `8.893 GiB` |
| **`32,768` (32K)** | **OOM** | `51.33 tok/s` (`19.48 ms`) | **`53.83 tok/s`** (`18.58 ms`) | **∞ (fits!)** | `8.893 GiB` |
| **`65,536` (64K)** | **OOM** | `50.36 tok/s` (`19.86 ms`) | **`53.27 tok/s`** (`18.77 ms`) | **∞ (fits!)** | `8.893 GiB` |
| **`131,072` (128K)** | **OOM** | `49.25 tok/s` (`20.30 ms`) | **`52.45 tok/s`** (`19.06 ms`) | **∞ (`13.4×` vs 8K!)** | **`8.893 GiB`** |

---

## 4. Verbatim 64-Token Fidelity Audit (Full Exact `Q4_1` LM Head, `U=16` CUDAGraph)

- **Prose (`cos_vs_HF_BF16 = 0.956388`, `61.94 tok/s`, ZERO typos):**
  > `We need answer user asks: "Explain how a hash table handles collisions:" Need provide explanation likely covering collision handling methods in hash tables. Need be clear, maybe mention definition collision, strategies: open addressing (linear/quadratic/Fibonacci probing), closed addressing (separate chaining), maybe resizing, load factor, etc. Since`

- **Code (`cos_vs_HF_BF16 = 0.915599`, `63.06 tok/s`, ZERO typos):**
  > `We need answer likely provide Python function compute Fibonacci numbers. Need infer request: "Write a Python function to compute Fibonacci numbers:" Ambiguous. Need craft response with function(s). Could include iterative efficient, maybe nth Fibonacci. Need maybe explain. Since no specific constraints, provide robust function. We can present function to`

- **Math (`cos_vs_HF_BF16 = 0.939853`, `63.02 tok/s`, ZERO typos):**
  > `We need answer prove infinitely many primes. Need likely standard Euclid proof. User asks "Prove that there are infinitely many prime numbers:" We need provide proof. Could include multiple approaches? Desired oververbosity 5. Need be clear. We can present classic proof by contradiction using largest prime or constructed number. Need ensure rigorous`
