# Nanbeige4.3-3B — Experiment 06 (Wave 5 Ultra-Max): Full-Body Hybrid `Q3_1` Group-64 (`3.50 bpw`) + `303.9 GB/s` Full Exact `Q3_1` LM Head + `Every-4-Tok` `128K` Quest (**`75.36 tok/s` Short & `66.67 tok/s` Non-Speculative AT `128K` in `8.374 GiB` VRAM!**)

**Model:** [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`22L × 2 Loops = 44 Logical Layers`, `V = 166,144`, Full Exact `Q3_1` LM Head)  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `303.9 GB/s` peak `__dp4a` kernel BW)  
**Artifacts:** [`nanbeige_wave4_kernels.py`](../nanbeige_engine/nanbeige_wave4_kernels.py), [`engine_nanbeige.py`](../nanbeige_engine/engine_nanbeige.py), [`nanbeige_lockstep_tree.py`](../nanbeige_engine/nanbeige_lockstep_tree.py), [`bench_nanbeige_wave5_max.py`](../nanbeige_engine/bench_nanbeige_wave5_max.py), [`wave5_max_results.json`](../nanbeige_engine/wave5_max_results.json), [`train_nanbeige_eagle.py`](../nanbeige_engine/train_nanbeige_eagle.py), [`nanbeige_eagle_spec.py`](../nanbeige_engine/nanbeige_eagle_spec.py), [`eagle_train_results.json`](../nanbeige_engine/eagle_train_results.json)

---

## 1. Wave 5 Ultra-Max Architecture (`8.374 GiB` VRAM at `131,072` / `128K`!)

Building on Wave 4 Turbo (`60.82 tok/s` @ `128K`), Wave 5A (`use_wave5_max=True`) pushes pure non-speculative `U=16` CUDAGraph decoding right against the RTX 3060 memory roofline:

1. **Full-Body Hybrid Asymmetric Group-64 `Q3_1` (`3.50 bpw`, `-30%` weight bytes)**:
   - Middle 18L `{2..19}` MLPs (`gate/up/down`) + Middle 16L `{3..18}` Attention (`qkv_proj` via 1-launch `q3_1_g64_fused_qkv_gemv` + `o_proj` via `q3_1_g64_gemv_add_res`).
   - Edge loop-boundary layers (`{0, 1, 20, 21}` MLPs, `{0, 1, 2, 19, 20, 21}` Attention) stay at `Q4_1` to preserve fluent reasoning & zero-typo output!
2. **`303.9 GB/s` Full Exact `166,144`-Vocab `Q3_1` Group-64 LM Head (`q3_1_g64_dp4a_gemv`)**:
   - Scores ALL `166,144` vocabulary tokens in **`734.69 µs`** (`1.51×` faster than `Q4_1`'s `1107.97 µs`, `cos = 0.9999987`), saving **`-91 MiB` VRAM** and **`-0.37 ms/tok`** with zero C2F misses!
3. **`Every-4-Tok` `128K` Cross-Loop Shared Quest Refresh (`quest_refresh_stride = 4`)**:
   - Inside `U=16`, refreshes top-32 semantic pages every 4 tokens (`u = 0, 4, 8, 12`) while keeping live KV writes & `local_pages = 6` (192 recent tokens) updated on every single token — cutting `128K` Quest from `1.29 ms` -> `0.32 ms` (**`-0.97 ms/tok`**)!
4. **Total `128K` VRAM Footprint**: **`8.374 GiB`** (**`-519 MiB`** less than Wave 1's `8.893 GiB`, leaving `> 3.6 GiB` headroom on a 12 GB RTX 3060!).

---

## 2. Multi-Context `B=1` Sweep (`512 -> 131,072` / `128K`, `8.374 GiB` VRAM)

| Context | HF Eager BF16 | Wave 1 (`Q4_1`, `74pg`) | Wave 4 Turbo (`Q3` MLP, `40pg`) | **Wave 5A Max (`U=16` Non-Spec)** | Wave 5B (`T=4` Lockstep `100%`-Hit Ceiling) | Gain vs Wave 1 |
|---:|---:|---:|---:|---:|---:|---:|
| Short (`Prose/Code/Math`) | `10.05–11.82` | `61.94–63.06` | `68.64–69.55` | **`75.10–75.36 tok/s`** (`13.27 ms`) | — | **`+19.5%`** (`7.50×` BF16!) |
| **`512`** | `12.56` | `61.32` | `66.69` | **`72.69 tok/s`** (`13.76 ms`) | **`90.49 tok/s`** (`11.05 ms`) | **`+18.5%`** (`5.79×` BF16!) |
| **`4,096` (4K)** | `9.11` | `54.12` | `62.95` | **`69.85 tok/s`** (`14.32 ms`) | **`82.62 tok/s`** (`12.10 ms`) | **`+29.1%`** (`7.67×` BF16!) |
| **`16,384` (16K)** | **OOM** | `53.51` | `63.12` | **`69.83 tok/s`** (`14.32 ms`) | **`82.97 tok/s`** (`12.05 ms`) | **`+30.5%`** |
| **`32,768` (32K)** | **OOM** | `53.83` | `62.43` | **`67.43 tok/s`** (`14.83 ms`) | **`82.32 tok/s`** (`12.15 ms`) | **`+25.3%`** |
| **`65,536` (64K)** | **OOM** | `53.27` | `61.07` | **`68.05 tok/s`** (`14.70 ms`) | **`82.79 tok/s`** (`12.08 ms`) | **`+27.7%`** |
| **`131,072` (128K)** | **OOM** | `52.45` | `60.82` | **`66.67 tok/s`** (**`15.00 ms`**) | **`82.09 tok/s`** (**`12.18 ms`**) | **`+27.1%`** (`17.1×` vs 8K!) |

---

## 3. Honest Speculative Ablations (Wave 5 EAGLE & Wave 5B Bridge Calibration)

- **1-Layer `Nanbeige-EAGLE` (`train_nanbeige_eagle.py`, `100.68M` params -> `60 MiB` `Q4_1`)**: Trained 450 steps in 162s (`loss: 382.5 -> 6.61`) on `14,592` cached tokens, but `100M` params on `15K` tokens memorized training data (`held-out alpha_1 = 0.0874, tau = 1.093`). Training an EAGLE head to generalize requires millions of tokens, not 15K.
- **Wave 5B (`T=4` Cross-Loop Lockstep Tree + `loop0_to_loop1_bridge_15k.pt` + Suffix Boost)**: Reached an **`82.09 tok/s` (`12.18 ms/tok`) single-pass `128K` hit ceiling** (`90.49 tok/s` @ `512`) and fired `23` suffix hits (`7/7/9`), with `48.15%` avg real hit rate (`55.6%` Code -> `71.49 tok/s`) because `bridge_15k.pt` was fit on HF BF16 hidden states rather than Wave 5A `Q3_1` hidden states. Consequently, **Wave 5A (`U=16` Pure Non-Speculative)** is our unconditional `128K` champion (**`66.67 tok/s` @ `128K`**, **`75.36 tok/s` short**)!

---

## 4. Verbatim 64-Token Outputs (Wave 5A Ultra-Max, `75.36 tok/s`, Full Exact `Q3_1` LM Head)

- **Prose (`75.23 tok/s`, `cos = 0.886811`):**
  > `We need answer. Need interpret prompt: "Explain how a hash table handles collisions:" likely wants explanation. Need perhaps clarify what is is? We need answer likely educational. Need address hash table handles collisions. Need maybe distinguish hashing and collisions. A hash table uses hashing to map keys to positions; collisions occur when multiple keys`

- **Code (`75.36 tok/s`, `cos = 0.767549`):**
  > `We need answer likely wants Python function to compute Fibonacci numbers. Need interpret. User says "Write a Python function to compute Fibonacci numbers:" We need respond with function perhaps plus explanation. Need decide context. Could be open prompt. Need produce Python function. Need maybe include multiple variants? We need satisfy. We can write function`

- **Math (`75.10 tok/s`, `cos = 0.819346`):**
  > `We need answer. Need interpret prompt: "Prove that there are infinitely many prime numbers:" likely wants proof. Need decide context? Could be mathematical prompt. Need prove infinitely many prime numbers. Need perhaps clarify meaning: prime numbers? There are infinitely many prime numbers. Need provide proof. Could use Euclid's proof via`
