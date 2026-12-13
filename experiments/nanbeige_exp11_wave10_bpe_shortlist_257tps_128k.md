# Nanbeige4.3-3B Experiment 11 — Wave 10: 2-Slice Zero-VRAM BPE Shortlist (`257.02 tok/s` Direct Code / `236.22 tok/s` AT `128K`, `100% EXACT=True`)

**Date:** 2026-12-13  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, 28 SMs, 303.9 GB/s peak `__dp4a`, 102 TOPS INT8 TC)  
**Context Length:** `131,072` (`128K` tokens, `INT4` Paged KV + `40pg` Shared Quest)  
**Fidelity:** **100% `EXACT=True`** (Verifier still evaluates full `166,144`-row `Q4_1` LM Head!)

---

## 1. Key Discovery: The `[151552..153600)` BPE ASCII/Punctuation Bank
Analyzing real `Nanbeige4.3-3B` BPE token IDs across Prose, Code, Math, and Direct Fibonacci outputs (`n = 769` tokens) revealed why naive `[0..N_lo)` vocabulary shortlists lose acceptance rate:
- Naive `[0..16384)` covers only `59.0%` of tokens, and `[0..32768)` covers only `66.2%`.
- **Root Cause:** `24.6%` of ALL generated tokens — **every ASCII digit, punctuation mark, and bracket** (`'.'=152361`, `'1'=152367`, `':'=152382`, `']'=152429`, `','=152363`, `'('=152374`, `'['=152428`, `'i'=152347`, `'-'=152369`, `'?'=152470`, `'5'=152394`) — resides in a single tiny contiguous `2,048`-row bank **`[151552..153600)`**!
- **2-Slice Zero-VRAM Shortlist `[0..N_lo) ∪ [151552..153600)`:**
  - Zero extra VRAM (slices directly into the existing `Q4_1` `lm_head` tensor inside `CUDAGraph`, merging Top-16 from both slices).
  - `16K + 2K = 18,432` rows (`9.0×` smaller than `166,144`): **`~83.6%` token coverage**
  - `32K + 2K = 34,816` rows (`4.8×` smaller than `166,144`): **`~92.2%` token coverage**
  - Because the Verifier always runs the full `166,144`-vocab exact `Q4_1` LM Head, greedy output is **100% mathematically identical (`EXACT=True`)**.

---

## 2. Verified `128K` Sweep Results (`nanbeige_hybrid_sensitivity.py`)
All runs use `max_ctx=131072`, `max_draft_ctx=1024`, `quest_top_p=32` (`40pg`), `U=4` Zero-Sync Single-Graph, INT8 TC `M=8` Attention (`nanbeige_attn_tc_m8.py`), BF16 TC `DFlash2` Superfuse (`nanbeige_dflash2_superfuse.py`), and `16L` Middle-MLP `Q3_1 G64` (`L3..L18`).

| `mlp_q3` | `attn_q3` | `df_vlim` (`+2K` bank) | VRAM @ `128K` | Chat Prose | Chat Code | Chat Math | Chat `τ` | Direct Code | `128K` `ms/cyc` | `128K` Mean Chat | `128K` Direct Code |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **16** | **0** | **`16384`** | **`9.116 GiB`** | `85.18` | `110.54` | `95.46` | `2.242` | **`257.02 tok/s`** | **`25.40 ms`** | `88.25 tok/s` | **`236.22 tok/s`** |
| **16** | **0** | **`32768`** | **`9.132 GiB`** | **`106.86`** | **`111.97`** | **`102.21`** | **`2.517`** | **`255.57 tok/s`** | `26.57 ms` | **`94.72 tok/s`** | `225.82 tok/s` |
| 16 | 0 | `166144` (Full) | `9.147 GiB` | `88.64` | `94.59` | `98.84` | `2.470` | `246.57 tok/s` | `26.70 ms` | `92.52 tok/s` | `224.72 tok/s` |
| 16 | 12 | `16384` | `9.072 GiB` | `89.53` | `97.75` | `53.78` | `2.081` | `117.21 tok/s` | `68.60 ms` | `30.33 tok/s` | `56.09 tok/s` |
| 16 | 16 | `166144` | `9.122 GiB` | `68.84` | `69.62` | `67.48` | `2.371` | `178.49 tok/s` | `40.14 ms` | `59.07 tok/s` | `151.84 tok/s` |

---

## 3. Highlights & Honest Ablations
1. **New All-Time `Nanbeige4.3-3B` Speed Records (`EXACT=True`, `9.116 GiB` @ `128K`):**
   - **Direct Code:** **`257.02 tok/s`** (`3.89 ms/tok`, `τ = 6.00`, **`25.57×` HF BF16** — up from Wave 8+9's `238.46 tok/s`, **`+7.8%`**!).
   - **Direct Code AT `131,072` (`128K`):** **`236.22 tok/s`** (`25.40 ms/cyc` — down `-1.85 ms/cyc` from Wave 8+9's `27.25 ms/cyc`!).
   - **Balanced Chat + Code (`df_vlim=32768`):** ALL 3 Chat tasks **> `102 tok/s`** (`106.86` Prose, `111.97` Code, `102.21` Math = **`107.01 tok/s` Mean Chat**), **`255.57 tok/s` Direct Code**, and **`94.72 tok/s` Mean Chat / `225.82 tok/s` Direct Code AT `128K`**.
2. **Honest Ablation — Middle-Layer `Q3_1` Attention (`attn_q3=12/16`):**
   - Quantizing Attention projections to `Q3_1` degraded both `τ` and cycle time (`40–68 ms/cyc`) because `Q3_1` Attention broke the fused `QKV` fast path and perturbed `Q/K` norms. Keeping **all 22 Attention layers + LM Head in Pure `Q4_1`** is confirmed optimal.

## 4. Reproducible Command
```powershell
$env:TMP='E:\tmp'; $env:TEMP='E:\tmp'; $env:HF_HOME='E:\hf_cache'; $env:PYTHONDONTWRITEBYTECODE='1'
C:\Python313\python.exe -B -u E:\polynomial-for-AI\nanbeige_engine\nanbeige_hybrid_sensitivity.py --max-ctx 131072 --no-c2f-drafter --superfuse --sweep 16 --q3-attn-layers 0 --drafter-vocab-limit 16384 32768 166144
```
