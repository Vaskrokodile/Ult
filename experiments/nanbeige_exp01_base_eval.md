# Nanbeige4.3-3B — Experiment 01 (Wave 0): Official HuggingFace Eager BF16 Baseline & Loop-0 vs Loop-1 Anatomy

**Model:** [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)  
**Architecture:** Looped Transformer (`num_loops = 2`, `num_hidden_layers = 22` physical layers -> **44 logical layers**, `skip_loop_final_norm = false`, `H = 3072`, `I = 10752`, `48Q / 8KV` GQA `6:1`, `D = 128`, `V = 166,144` untied, `rope_theta = 120,000,000`, `max_position_embeddings = 524,288`).  
**Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, `217 GB/s` WDDM) + Intel Core i5-11400F + 15.88 GB RAM.  
**Artifact:** [`nanbeige_engine/eval_base_nanbeige.py`](../nanbeige_engine/eval_base_nanbeige.py), [`nanbeige_engine/base_eval_nanbeige.json`](../nanbeige_engine/base_eval_nanbeige.json).

---

## 1. Official HF Eager BF16 Decode Speed & Context Scaling Ceiling

Model load: **41.31 s**, `7.768 GB` VRAM (`BF16`, 201 tensors across 2 shards).

| Context | Engine | `tok/s` | `ms/tok` | Peak VRAM | Notes |
|---:|---|---:|---:|---:|---|
| Short (`Prose`) | HF Eager BF16 | `11.82` | `84.60` | `7.852 GB` | 64-tok greedy |
| Short (`Code`) | HF Eager BF16 | `10.05` | `99.49` | `7.852 GB` | 64-tok greedy |
| Short (`Math`) | HF Eager BF16 | `11.05` | `90.50` | `7.852 GB` | 64-tok greedy |
| **`512`** | HF Eager BF16 | **`12.56`** | `79.60` | `7.905 GB` | Chunked prefill + 8-tok decode |
| **`4,096` (4K)** | HF Eager BF16 | **`9.11`** | `109.81` | `8.483 GB` | Linear KV bandwidth drop |
| **`8,192` (8K)** | HF Eager BF16 | **`3.90`** | `256.63` | `9.173 GB` | Near 12 GB WDDM ceiling |
| **`16,384` (16K)** | HF Eager BF16 | **OOM / Thrash** | `> 30,000` | `> 10.5 GB` | Windows WDDM VRAM eviction (cannot reach 16K–128K in BF16) |

**Takeaway:** Official HF Eager BF16 collapses to **`3.90 tok/s` at `8K`** and **cannot run at `16K`–`128K`** on an RTX 3060 12 GB because `7.77 GB` BF16 weights + 44 logical layers of BF16 KV cache blow past the 12 GB WDDM ceiling.

---

## 2. Critical Scientific Discovery: Loop-0 vs Loop-1 Representation Anatomy

Before deploying speculative / early-exit optimizations on this `num_loops = 2` architecture, we profiled exact agreement between `lm_head(norm(h_loop0))` and `lm_head(norm(h_loop1))` across `119` tokens:

| Metric | Measured Value | Architectural Implication |
|---|---:|---|
| `loop0_vs_loop1_top1_match_pct` | **`16.81%`** | Loop 0 is NOT trained with an auxiliary LM head loss! |
| `loop0_top5_contains_loop1_top1_pct` | **`31.93%`** | Relevant token signal exists in Loop 0, but rotated/shifted |
| `mean_cos(h_loop0, h_loop1)` | **`0.25183`** | Loop 0 lives in a distinct latent feature subspace vs `lm_head` |
| High-Confidence Coverage (`p >= 0.80 / 0.90 / 0.95 / 0.98`) | **`0.00%`** | Raw Loop-0 early-exit is invalid; motivates a **Ridge-Aligned `W_align` Loop-0 -> Loop-1 Bridge** + **`T=4` Top-3 Cross-Loop Lockstep Tree**! |

---

## 3. Verbatim Gold BF16 Reference Outputs (64 Tokens Greedy)

Gold reference hidden states (`h_Prose`, `h_Code`, `h_Math`) and token IDs were saved to `E:\models\Nanbeige4.3-3B\base_ref_tensors.pt` for strict Wave 1–4 cosine & parity verification. Note that `Nanbeige4.3-3B` is a reasoning model and emits concise internal planning tokens before its final answer:

- **Prose (`Explain how a hash table handles collisions:`):**
  > `We need answer. Need explain how hash table handles collisions. Need likely general. Need maybe mention definition, collision, resolution strategies: open addressing (linear probing, quadratic probing, double hashing), separate chaining, maybe resizing/rehashing. Explain tradeoffs. User asks "Explain how a hash table handles collisions:" broad. Need`

- **Code (`Write a Python function to compute Fibonacci numbers:`):**
  > `We need answer user asks "Write a Python function to compute Fibonacci numbers:" Ambiguous. Need provide function. We need likely explain. Need decide scope. Could provide multiple approaches? Desired oververbosity 5. Need answer concise but useful. Since prompt simple, likely wants code. We can include function computing Fibonacci`

- **Math (`Prove that there are infinitely many prime numbers:`):**
  > `We need answer user asks "Prove that there are infinitely many prime numbers:" likely wants proof. Need provide rigorous proof. Could present Euclid's proof. Need maybe mention variants. Since prompt simple. Need answer with proof. Desired oververbosity 5. We can give concise but complete. Need be careful: "`
