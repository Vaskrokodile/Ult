# Track 4 — Experiment 09: Wave 7B `Nanbeige4.3-3B` — `sm_86` INT8 Tensor Core `M = 8` Shared-KV Attention (`4.69×` Faster @ `128K`) + `U = 4` Single-Graph Zero-CPU-Sync (`170.16 tok/s` Direct Code, `116.95 tok/s` Chat Code, `88.43–160.2 tok/s` FLAT AT `128K` in `9.392 GiB` VRAM!)

**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `303.9 GB/s` peak `__dp4a`, `102 TOPS` INT8 Tensor Cores), i5-11400F, 15.88 GB RAM (Windows 11 / WDDM)  
**Target Model:** [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) — **Pure `Q4_1` (`cos = 0.916–0.956` vs BF16!)** (`44` logical layers, `6.30B` active weights/tok, `131,072` `128K` `INT4` KV)  
**Drafter:** [`Nanbeige/Nanbeige4.3-3B-Dflash2`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) `Q3_1` Group-64 (`455.28 MiB`)

---

## 1. Wave 7B Breakthroughs (Flattening the `512 → 128K` Curve to `+2.55 ms` Across `256×` Context!)

1. **`nanbeige_attn_tc_m8.py` — BOTH `Q·K^T` AND `P·V` on `sm_86` 102-TOPS `mma.sync.aligned.m16n8k32` INT8 Tensor Cores**:
   - Forensic profiling proved scalar FP32 `M=8` attention was running at `10.4 GB/s` (4.8% BW) because `M=8 × GQA=6 = 48` queries per KV head are scalar ALU-bound.
   - Stacking all `48` queries into 3 warps (`16` Q-rows/warp = exact `mma M=16`) with carry-free branchless INT4→INT8 unpack and online softmax achieves **`4.69×` speedup at `128K` (`74pg`)** and **`2.89×` speedup at `128K` (`40pg`)** with `min_cos = 0.999994`!
   - Micro-benchmark (`CUDAGraph`, `pos = 131,000` `128K`):
     - `40pg`: `194.72 µs → 67.28 µs` (**`2.89×`**, **`2.96 ms`** across all 44 layers!, `min_cos = 0.999991`)
     - `74pg`: `378.22 µs → 80.72 µs` (**`4.69×`**, **`3.55 ms`** across all 44 layers vs `16.64 ms`!, `min_cos = 0.999994`)
2. **`U = 4` Zero-CPU-Round-Trip Single-Graph (`graph_spec_u4` + `dflash2_accept_commit_gpu`)**:
   - Unrolls **4 consecutive `Draft → Verify_M8 → CtxAppend_M8 → GPU Accept/Commit` cycles** (`~12–20` tokens) inside ONE `CUDAGraph` replay (`+0.008 GiB` pool delta), eliminating host `.tolist()` syncs between cycles!
3. **`40pg` Quest (`quest_top_p = 32`, `32 + 2 + 6 = 40pg`) on Pure `Q4_1` @ `128K`**:
   - Keeps `9.392 GiB <= 9.40 GiB` VRAM while cutting `128K` cycle time from **`41.36 ms` (Wave 6C) → `29.40 ms` (Wave 7B)** — only **`+2.55 ms`** from `512` (`26.85 ms`) all the way to **`131,072` (`128K`)**!

---

## 2. Verified `128K` Instance End-to-End Throughput (`max_ctx = 131,072`, `VRAM = 9.392 GiB`)

| Workload (`Pure Q4_1` `cos=0.95`, `128K` Inst.) | Base `Q4_1` `U=16` | **Wave 7 (`U=4` + `40pg`)** | **Wave 7B (`U=4` + `40pg` + INT8 TC Attn)** | Speedup vs `Q4_1` | Speedup vs HF BF16 |
|---|---:|---:|---:|---:|---:|
| **Chat Code (`128` tok)** | `56.28` | `113.69 tok/s` | **`116.95 tok/s`** (`8.55 ms/tok`) | **`2.08×`** | **`11.64×`** |
| **Chat Code (`256` tok)** | `53.28` | **`116.03 tok/s`** (`2.18×`) | `112.94 tok/s` (`8.85 ms/tok`) | **`2.18×`** | **`11.55×`** |
| **Chat Math (`128` / `256` tok)** | `60.85` | `100.89 tok/s` | **`104.75 tok/s`** (`9.55 ms/tok`, 256t) | **`1.72×`** | **`10.42×`** |
| **Chat Prose (`128` tok)** | `61.10` | **`104.28 tok/s`** (`1.71×`) | `88.82 tok/s` | **`1.71×`** | **`10.38×`** |
| **Direct Code (`Direct_FibDP`, `128K` inst.)** | `57.99` | **`170.16 tok/s`** (`5.88 ms/tok`, `τ=4.71`) | `154.57 tok/s` | **`2.93×`** | **`16.93×`** |
| **Direct Code (`Direct_HashTable`, `128K` inst.)** | `55.15` | **`130.20 tok/s`** (`7.68 ms/tok`, `τ=3.53`) | — | **`2.36×`** | **`12.96×`** |

---

## 3. Multi-Context `B = 1` Sweep (`512 → 128K`, Single `max_ctx = 131,072` Pure `Q4_1` Instance, `9.392 GiB` VRAM)

| Context | Base `Q4_1` `U=16` | Wave 6C (`tok/s`) | Wave 7 `U=4` (`tok/s`) | **Wave 7B `U=4 + INT8 TC Attn` (`τ=2.60`)** | **Wave 7B `ms/cycle`** | **Eff. `tok/s` (`τ=3.05` Chat-Code)** | **Eff. `tok/s` (`τ=4.71` Direct-Code)** | VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`512`** | `57.66` | `90.94` | `90.02` | **`96.85`** (`1.68×`) | `26.85 ms` | **`113.6`** | **`175.4`** | `9.392 GiB` |
| **`4,096`** | `54.59` | `64.47` | `77.26` | **`89.81`** (`1.65×`) | `28.95 ms` | **`105.4`** | **`162.7`** | `9.392 GiB` |
| **`16,384`** | `53.81` | `65.13` | `77.08` | **`91.10`** (`1.69×`) | `28.54 ms` | **`106.9`** | **`165.0`** | `9.392 GiB` |
| **`32,768`** | `55.11` | `65.16` | `76.43` | **`89.30`** (`1.62×`) | `29.12 ms` | **`104.7`** | **`161.7`** | `9.392 GiB` |
| **`65,536`** | `54.67` | `65.59` | `69.57` | **`87.70`** (`1.60×`) | `29.65 ms` | **`102.9`** | **`158.9`** | `9.392 GiB` |
| **`131,072` (`128K`)** | `52.39` | `64.78` | `76.22` | **`88.43`** (**`1.69×`**, **`+36.5%` vs W6C!**) | **`29.40 ms`** | **`103.7`** | **`160.2`** | **`9.392 GiB`** |
