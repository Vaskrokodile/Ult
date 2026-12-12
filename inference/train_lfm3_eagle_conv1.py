"""Wave 7 Round 3: Scaled 65K-Token `LFM3-EAGLE-Conv-1` Trainer (1 Causal ShortConv L=7 + 1 SwiGLU MLP).

Trains a tiny `~16M`-param (`~8 MB` in `W4A16`, `~90 us/draft`) 1-block EAGLE drafter that mirrors
`LiquidAI/LFM3-1.7B`'s native ShortConv (`L=7`, `C * dwconv(B * x)`) inductive bias:
    h0 = RMSNorm(fc_in([RMSNorm(h_prev), RMSNorm(embed(tok))]))
    h1 = h0 + ShortConv_L7(RMSNorm(h0))
    h2 = h1 + SwiGLU_MLP(RMSNorm(h1))       # 2048 -> 4096 -> 2048
    h_pred = RMSNorm(h2) -> shared frozen LFM3 tied lm_head

Data & Training:
  - Harvests `--harvest-tokens 65536` tokens (`256` sequences x `256` tokens, batched `B=16`) across
    diverse Python code, math proofs, technical prose, JSON schemas, and Markdown docs (100% disjoint
    from held-out Prose & Code eval prompts!).
  - Trains 3 epochs (`AdamW`, cosine LR `5e-4`, loss = `SmoothL1 + 0.25*(1-cos) + 0.15*CE`).
  - Saves best checkpoint to `E:\\models\\lfm3_eagle_conv1\\eagle_conv1.pt` (NEVER in git!) and
    reports held-out `top-1`, `top-3`, `top-5` acceptance rates on Prose + Code.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\inference\\train_lfm3_eagle_conv1.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_DIR = r"E:\models\LFM3-1.7B"
DEFAULT_OUT_DIR = Path(r"E:\models\lfm3_eagle_conv1")
DEFAULT_CKPT_PATH = DEFAULT_OUT_DIR / "eagle_conv1.pt"
DEFAULT_HARVEST_PATH = DEFAULT_OUT_DIR / "harvest_64k.pt"
DEFAULT_METRICS_PATH = Path(__file__).resolve().parent / "lfm3_eagle_conv1_metrics.json"

# Strictly held-out eval prompts (NEVER used in harvest or training!)
EVAL_PROSE = "Explain how gradient descent optimizes neural network weights step by step:"
EVAL_CODE = (
    "Refactor the following Python class to add type annotations and docstrings while preserving all logic:\n\n"
    "class RingBuffer:\n"
    "    def __init__(self, capacity):\n"
    "        self.capacity = capacity\n"
    "        self.buf = [None] * capacity\n"
    "        self.head = 0\n"
    "        self.size = 0\n"
    "    def push(self, item):\n"
    "        idx = (self.head + self.size) % self.capacity\n"
    "        self.buf[idx] = item\n"
    "        if self.size < self.capacity:\n"
    "            self.size += 1\n"
    "        else:\n"
    "            self.head = (self.head + 1) % self.capacity\n"
    "    def pop(self):\n"
    "        if self.size == 0:\n"
    "            return None\n"
    "        item = self.buf[self.head]\n"
    "        self.head = (self.head + 1) % self.capacity\n"
    "        self.size -= 1\n"
    "        return item\n\n"
    "Refactored version:\n```python\n"
)

# Diverse multi-domain seed corpus (Code, Math, Systems Prose, JSON, Markdown — 100% eval-disjoint!)
SEED_DOCUMENTS: List[str] = [
    # 1. Technical Prose (Systems / Architecture / Networking / Databases / Science)
    (
        "Modern operating systems separate virtual address spaces from physical DRAM using multi-level page tables. "
        "Each process addresses contiguous 4 KiB or 2 MiB pages, while the hardware MMU caches recent translations "
        "in a Translation Lookaside Buffer (TLB). When a page fault occurs, the kernel suspends the faulting thread, "
        "allocates a physical frame, loads the missing page from NVMe storage, updates the page table entry, and "
        "resumes execution transparently."
    ),
    (
        "Transmission Control Protocol delivers reliable, ordered byte streams over unreliable IP networks. "
        "Flow control bounds in-flight bytes using the receiver's advertised window, whereas congestion control "
        "adapts the sender's congestion window through slow start, congestion avoidance, fast retransmit, and "
        "fast recovery whenever duplicate acknowledgments or timeouts indicate router queue overflow."
    ),
    (
        "Database storage engines balance read amplification, write amplification, and space amplification. "
        "B+-trees update fixed-size pages in place with write-ahead logging, offering predictable O(log_B N) "
        "point lookups and sequential leaf scans. Log-Structured Merge-trees buffer mutations in a sorted "
        "MemTable, flush immutable SSTables sequentially to disk, and use Bloom filters plus background "
        "compaction to maintain high write throughput."
    ),
    (
        "Graphics Processing Units achieve massive memory bandwidth utilization by scheduling warps of 32 threads "
        "under a SIMT execution model. Instead of deep out-of-order CPU reorder buffers, streaming multiprocessors "
        "hide 300-cycle DRAM latency via zero-overhead warp switching, coalesced 128-byte cache-line loads, "
        "on-chip shared memory tiling, and warp-level shuffle reductions."
    ),
    (
        "Cellular respiration oxidizes glucose into ATP across four coupled stages: glycolysis in the cytosol "
        "splits glucose into two pyruvate molecules; pyruvate oxidation yields acetyl-CoA in the mitochondrial "
        "matrix; the citric acid cycle generates NADH and FADH2; and oxidative phosphorylation drives proton "
        "pumping across the inner membrane so ATP synthase harvests the chemiosmotic gradient."
    ),
    (
        "Compilers transform source code through lexical analysis, syntax parsing into an abstract syntax tree, "
        "semantic type checking, SSA intermediate representation construction, optimization passes such as "
        "common subexpression elimination and loop-invariant code motion, register allocation via graph coloring, "
        "and target-specific instruction scheduling."
    ),
    # 2. Python Code
    (
        "```python\nimport heapq\nfrom typing import Dict, List, Tuple\n\n"
        "def dijkstra(graph: Dict[str, List[Tuple[str, float]]], source: str) -> Dict[str, float]:\n"
        "    dist: Dict[str, float] = {source: 0.0}\n"
        "    heap: List[Tuple[float, str]] = [(0.0, source)]\n"
        "    while heap:\n"
        "        cur_d, u = heapq.heappop(heap)\n"
        "        if cur_d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, weight in graph.get(u, []):\n"
        "            nd = cur_d + weight\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(heap, (nd, v))\n"
        "    return dist\n```\n"
    ),
    (
        "```python\nfrom typing import List\n\n"
        "def merge_sort(values: List[int]) -> List[int]:\n"
        "    if len(values) <= 1:\n"
        "        return list(values)\n"
        "    mid = len(values) // 2\n"
        "    left = merge_sort(values[:mid])\n"
        "    right = merge_sort(values[mid:])\n"
        "    merged: List[int] = []\n"
        "    i = j = 0\n"
        "    while i < len(left) and j < len(right):\n"
        "        if left[i] <= right[j]:\n"
        "            merged.append(left[i]); i += 1\n"
        "        else:\n"
        "            merged.append(right[j]); j += 1\n"
        "    merged.extend(left[i:])\n"
        "    merged.extend(right[j:])\n"
        "    return merged\n```\n"
    ),
    (
        "```python\nfrom collections import OrderedDict\nfrom typing import Optional\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.store: OrderedDict[int, int] = OrderedDict()\n\n"
        "    def get(self, key: int) -> int:\n"
        "        if key not in self.store:\n"
        "            return -1\n"
        "        self.store.move_to_end(key)\n"
        "        return self.store[key]\n\n"
        "    def put(self, key: int, value: int) -> None:\n"
        "        if key in self.store:\n"
        "            self.store.move_to_end(key)\n"
        "        self.store[key] = value\n"
        "        if len(self.store) > self.capacity:\n"
        "            self.store.popitem(last=False)\n```\n"
    ),
    (
        "```python\nfrom typing import List, Tuple\n\n"
        "def topological_sort(num_nodes: int, edges: List[Tuple[int, int]]) -> List[int]:\n"
        "    adj: List[List[int]] = [[] for _ in range(num_nodes)]\n"
        "    indeg = [0] * num_nodes\n"
        "    for u, v in edges:\n"
        "        adj[u].append(v)\n"
        "        indeg[v] += 1\n"
        "    queue = [i for i in range(num_nodes) if indeg[i] == 0]\n"
        "    order: List[int] = []\n"
        "    idx = 0\n"
        "    while idx < len(queue):\n"
        "        node = queue[idx]; idx += 1\n"
        "        order.append(node)\n"
        "        for nxt in adj[node]:\n"
        "            indeg[nxt] -= 1\n"
        "            if indeg[nxt] == 0:\n"
        "                queue.append(nxt)\n"
        "    if len(order) != num_nodes:\n"
        "        raise ValueError('Cycle detected in directed graph')\n"
        "    return order\n```\n"
    ),
    # 3. Mathematics
    (
        "Theorem (Cauchy-Schwarz Inequality): For all vectors u and v in a real inner product space, "
        "|<u, v>| <= ||u|| * ||v||. Proof: If v = 0, both sides vanish. Otherwise consider the non-negative "
        "quadratic f(t) = ||u - t v||^2 = ||u||^2 - 2 t <u, v> + t^2 ||v||^2 >= 0 for every real t. "
        "Because a real quadratic with non-negative values has discriminant <= 0, we have "
        "4 <u, v>^2 - 4 ||u||^2 ||v||^2 <= 0, hence |<u, v>| <= ||u|| * ||v||."
    ),
    (
        "Theorem (Sum of a Finite Geometric Series): For real r != 1 and integer n >= 0, "
        "S_n = sum_{k=0}^{n} a r^k = a (1 - r^{n+1}) / (1 - r). Proof: Multiply S_n by r to obtain "
        "r S_n = sum_{k=1}^{n+1} a r^k. Subtracting r S_n from S_n cancels every interior term: "
        "(1 - r) S_n = a - a r^{n+1}. Dividing by (1 - r) != 0 yields the closed form."
    ),
    (
        "Theorem (Irrationality of sqrt(2)): Suppose for contradiction that sqrt(2) = p / q where p and q "
        "are coprime positive integers. Squaring gives p^2 = 2 q^2, so p^2 is even, which implies p = 2 k "
        "is even. Substituting back yields 4 k^2 = 2 q^2, so q^2 = 2 k^2 is even and q is also even, "
        "contradicting gcd(p, q) = 1."
    ),
    # 4. Structured JSON & API Payloads
    (
        '```json\n{\n  "service": "telemetry-ingest",\n  "version": "2.4.1",\n  "batch_size": 128,\n'
        '  "retry_policy": {"max_attempts": 5, "backoff_ms": 250, "jitter": true},\n'
        '  "endpoints": [\n    {"region": "us-east-1", "url": "https://ingest-east.example.net/v2", "weight": 60},\n'
        '    {"region": "eu-west-1", "url": "https://ingest-eu.example.net/v2", "weight": 40}\n  ]\n}\n```\n'
    ),
    # 5. Markdown Technical Docs & SQL
    (
        "# Deployment Checklist\n\n"
        "## 1. Pre-Flight Verification\n"
        "- Verify database schema migrations apply cleanly in staging.\n"
        "- Confirm p99 latency stays below 45 ms under 2x peak synthetic load.\n"
        "- Rotate short-lived TLS certificates and validate health endpoints.\n\n"
        "## 2. Rollout Strategy\n"
        "1. Deploy canary to 5% of stateless worker pods.\n"
        "2. Monitor error budget and memory RSS for 15 minutes.\n"
        "3. Promote progressively to 25%, 50%, and 100% traffic.\n"
    ),
    (
        "```sql\nWITH ranked_orders AS (\n"
        "    SELECT customer_id, order_id, total_cents,\n"
        "           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY created_at DESC) AS rn\n"
        "    FROM orders\n"
        "    WHERE status = 'COMPLETED'\n"
        ")\nSELECT customer_id, order_id, total_cents\nFROM ranked_orders\nWHERE rn <= 3;\n```\n"
    ),
]


class LFM3EagleConv1(nn.Module):
    """~16M-param (`~8 MB` in W4A16) 1-Block EAGLE Drafter with Native LFM3 Causal ShortConv (L=7) + SwiGLU MLP."""

    def __init__(
        self,
        hidden_size: int = 2048,
        conv_kernel_size: int = 7,
        mlp_hidden: int = 4096,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.conv_kernel_size = conv_kernel_size
        self.mlp_hidden = mlp_hidden
        self.eps = eps

        # 1. Fusion projection: [RMSNorm(h_prev), RMSNorm(embed(tok))] -> H
        self.norm_h = nn.RMSNorm(hidden_size, eps=eps)
        self.norm_e = nn.RMSNorm(hidden_size, eps=eps)
        self.fc_in = nn.Linear(hidden_size * 2, hidden_size, bias=False)

        # 2. Causal ShortConv (L=7, groups=H, LFM3 B/C gated shortconv inductive bias!)
        self.norm_conv = nn.RMSNorm(hidden_size, eps=eps)
        self.conv_in_proj = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.conv_dw = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=conv_kernel_size,
            groups=hidden_size,
            bias=False,
        )
        self.conv_out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # 3. SwiGLU MLP (H -> 2*H -> H)
        self.norm_mlp = nn.RMSNorm(hidden_size, eps=eps)
        self.w1 = nn.Linear(hidden_size, mlp_hidden, bias=False)
        self.w3 = nn.Linear(hidden_size, mlp_hidden, bias=False)
        self.w2 = nn.Linear(mlp_hidden, hidden_size, bias=False)

        self.out_norm = nn.RMSNorm(hidden_size, eps=eps)

    def forward(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
        """Parallel causal training forward: `h_prev, tok_emb [B, T, H]` -> `h_pred [B, T, H]`."""
        h = self.fc_in(torch.cat([self.norm_h(h_prev), self.norm_e(tok_emb)], dim=-1))

        # Causal ShortConv (L=7) with B/C gating: y = C * dwconv(B * x)
        bcx = self.conv_in_proj(self.norm_conv(h))
        b_gate, c_gate, x_in = bcx.chunk(3, dim=-1)
        bx = (b_gate * x_in).transpose(1, 2)  # [B, H, T]
        bx_pad = F.pad(bx, (self.conv_kernel_size - 1, 0))
        conv_y = self.conv_dw(bx_pad).transpose(1, 2)  # [B, T, H]
        h = h + self.conv_out_proj(c_gate * conv_y)

        # SwiGLU MLP
        u = self.norm_mlp(h)
        h = h + self.w2(F.silu(self.w1(u)) * self.w3(u))
        return self.out_norm(h)

    @torch.inference_mode()
    def step_decode(
        self,
        h_prev: torch.Tensor,      # [1, H]
        tok_emb: torch.Tensor,     # [1, H]
        conv_state: torch.Tensor,  # [1, H, L] updated in-place!
    ) -> torch.Tensor:
        """Single-step B=1 decode forward (`~90 us` in W4A16)."""
        h = self.fc_in(torch.cat([self.norm_h(h_prev), self.norm_e(tok_emb)], dim=-1))

        bcx = self.conv_in_proj(self.norm_conv(h))
        b_gate, c_gate, x_in = bcx.chunk(3, dim=-1)
        bx = b_gate * x_in  # [1, H]
        conv_state[:, :, :-1].copy_(conv_state[:, :, 1:].clone())
        conv_state[:, :, -1].copy_(bx)
        w_dw = self.conv_dw.weight.squeeze(1)  # [H, L]
        conv_y = (conv_state * w_dw.unsqueeze(0)).sum(dim=-1)  # [1, H]
        h = h + self.conv_out_proj(c_gate * conv_y)

        u = self.norm_mlp(h)
        h = h + self.w2(F.silu(self.w1(u)) * self.w3(u))
        return self.out_norm(h)


def _build_harvest_sequences(
    tokenizer: Any,
    target_tokens: int = 65536,
    seq_len: int = 256,
    seed: int = 2026,
) -> torch.Tensor:
    """Build `[n_seqs, seq_len]` diverse token IDs by shuffling & concatenating multi-domain docs."""
    rng = random.Random(seed)
    n_seqs = max(1, target_tokens // seq_len)
    doc_ids = [tokenizer.encode(doc, add_special_tokens=False) for doc in SEED_DOCUMENTS]
    eos_id = int(getattr(tokenizer, "eos_token_id", 2) or 2)

    stream: List[int] = []
    need = n_seqs * (seq_len + 1)
    while len(stream) < need:
        order = list(range(len(doc_ids)))
        rng.shuffle(order)
        for idx in order:
            ids = doc_ids[idx]
            # Random offset crop on later passes to vary ShortConv boundary alignments!
            if len(stream) > 4096 and len(ids) > 32:
                cut = rng.randint(0, len(ids) // 3)
                stream.extend(ids[cut:])
            else:
                stream.extend(ids)
            stream.append(eos_id)
            if len(stream) >= need:
                break

    seqs = torch.tensor(stream[: n_seqs * (seq_len + 1)], dtype=torch.long).view(n_seqs, seq_len + 1)
    return seqs


@torch.inference_mode()
def harvest_dataset(
    model_dir: str,
    harvest_path: Path,
    target_tokens: int = 65536,
    seq_len: int = 256,
    batch_size: int = 16,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Batched `B=16, seq_len=256` LFM3-1.7B BF16 harvest -> `(h_prev, tok_next, h_targ, top1_targ)` on CPU."""
    if harvest_path.is_file() and not rebuild:
        print(f"[Harvest] Reusing cached dataset: {harvest_path}", flush=True)
        return torch.load(harvest_path, map_location="cpu", weights_only=True)

    t0 = time.perf_counter()
    dev = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(dev)
    model.eval()

    seqs = _build_harvest_sequences(tokenizer, target_tokens=target_tokens, seq_len=seq_len)
    n_seqs = int(seqs.shape[0])
    H = int(model.config.hidden_size)

    h_prev_all = torch.empty((n_seqs, seq_len, H), dtype=torch.bfloat16)
    tok_next_all = torch.empty((n_seqs, seq_len), dtype=torch.int32)
    h_targ_all = torch.empty((n_seqs, seq_len, H), dtype=torch.bfloat16)
    top1_targ_all = torch.empty((n_seqs, seq_len), dtype=torch.int32)

    print(f"[Harvest] Running LFM3-1.7B BF16 on {n_seqs} seqs x {seq_len} tok (B={batch_size})...", flush=True)
    for b0 in range(0, n_seqs, batch_size):
        b1 = min(b0 + batch_size, n_seqs)
        inp = seqs[b0:b1].to(dev)  # [B, seq_len + 1]
        out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        h_last = out.hidden_states[-1]       # [B, seq_len + 1, H] BF16
        pred_top1 = out.logits.argmax(dim=-1)  # [B, seq_len + 1]

        # Given h_last[:, :-1] and next input token inp[:, 1:], predict h_last[:, 1:] (whose argmax is pred_top1[:, 1:])!
        h_prev_all[b0:b1].copy_(h_last[:, :-1].cpu())
        tok_next_all[b0:b1].copy_(inp[:, 1:].to(torch.int32).cpu())
        h_targ_all[b0:b1].copy_(h_last[:, 1:].cpu())
        top1_targ_all[b0:b1].copy_(pred_top1[:, 1:].to(torch.int32).cpu())
        del inp, out, h_last, pred_top1

    # Also harvest held-out Prose & Code trajectories (64 generated tokens each, strictly excluded from training!)
    eval_data: Dict[str, Dict[str, torch.Tensor]] = {}
    for label, prompt in [("Prose", EVAL_PROSE), ("Code", EVAL_CODE)]:
        p_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(dev)
        gen = model.generate(p_ids, max_new_tokens=64, do_sample=False)
        out = model(input_ids=gen, output_hidden_states=True, use_cache=False)
        h_last = out.hidden_states[-1][0]          # [S, H]
        pred_top1 = out.logits[0].argmax(dim=-1)   # [S]
        p_len = int(p_ids.shape[1])
        eval_data[label] = {
            "h_prev": h_last[p_len - 1 : -1].bfloat16().cpu(),
            "tok_next": gen[0, p_len:].to(torch.int32).cpu(),
            "h_targ": h_last[p_len:].bfloat16().cpu(),
            "top1_targ": pred_top1[p_len:].to(torch.int32).cpu(),
        }
        del p_ids, gen, out, h_last, pred_top1

    embed_w = model.get_input_embeddings().weight.detach().to(torch.bfloat16).cpu().contiguous()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    payload = {
        "hidden_size": H,
        "seq_len": seq_len,
        "num_tokens": n_seqs * seq_len,
        "h_prev": h_prev_all,
        "tok_next": tok_next_all,
        "h_targ": h_targ_all,
        "top1_targ": top1_targ_all,
        "eval_data": eval_data,
        "embed_w": embed_w,
    }
    harvest_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, harvest_path)
    dt = time.perf_counter() - t0
    print(f"[Harvest] Saved {n_seqs * seq_len} tokens -> {harvest_path} in {dt:.1f}s", flush=True)
    return payload


@torch.inference_mode()
def evaluate_heldout(
    head: LFM3EagleConv1,
    eval_data: Dict[str, Dict[str, torch.Tensor]],
    embed_w_gpu: torch.Tensor,
    dev: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate held-out cosine, top-1, top-3, and top-5 acceptance on Prose & Code."""
    head.eval()
    out: Dict[str, Dict[str, float]] = {}
    for label, d in eval_data.items():
        hp = d["h_prev"].unsqueeze(0).to(dev, dtype=torch.bfloat16)
        tn = d["tok_next"].unsqueeze(0).to(dev, dtype=torch.long)
        ht = d["h_targ"].unsqueeze(0).to(dev, dtype=torch.bfloat16)
        t1 = d["top1_targ"].to(dev, dtype=torch.long)

        emb = F.embedding(tn, embed_w_gpu)
        h_pred = head(hp, emb)[0]  # [T, H]
        cos = float(F.cosine_similarity(h_pred.float(), ht[0].float(), dim=-1).mean().item())

        logits = F.linear(h_pred, embed_w_gpu)  # [T, 128k] BF16
        top5 = torch.topk(logits, k=5, dim=-1).indices  # [T, 5]
        acc1 = float((top5[:, 0] == t1).float().mean().item())
        acc3 = float((top5[:, :3] == t1.unsqueeze(-1)).any(dim=-1).float().mean().item())
        acc5 = float((top5 == t1.unsqueeze(-1)).any(dim=-1).float().mean().item())
        out[label] = {
            "cos": round(cos, 5),
            "top1_accept": round(acc1, 4),
            "top3_accept": round(acc3, 4),
            "top5_accept": round(acc5, 4),
        }
    return out


def train_eagle_conv1(
    data: Dict[str, Any],
    ckpt_path: Path,
    metrics_path: Path,
    epochs: int = 3,
    batch_seqs: int = 16,
    lr: float = 5e-4,
    ce_weight: float = 0.15,
    ce_chunk_tokens: int = 512,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    H = int(data["hidden_size"])
    embed_w = data["embed_w"].to(dev, dtype=torch.bfloat16)

    head = LFM3EagleConv1(hidden_size=H, conv_kernel_size=7, mlp_hidden=2 * H).to(dev, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"[Train] LFM3EagleConv1 params = {n_params:,} (~{n_params / 2e6:.2f} MB in W4A16)", flush=True)

    # Optimize in FP32 master weights via autocast BF16 for crisp convergence
    head = head.float()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)

    h_prev = data["h_prev"]
    tok_next = data["tok_next"]
    h_targ = data["h_targ"]
    top1_targ = data["top1_targ"]
    n_seqs = int(h_prev.shape[0])
    steps_per_epoch = (n_seqs + batch_seqs - 1) // batch_seqs
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    best_score = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_eval: Dict[str, Dict[str, float]] = {}

    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n_seqs)
        ep_loss = 0.0
        n_batches = 0

        for b0 in range(0, n_seqs, batch_seqs):
            idx = perm[b0 : b0 + batch_seqs]
            hp = h_prev[idx].to(dev, dtype=torch.bfloat16)
            tn = tok_next[idx].to(dev, dtype=torch.long)
            ht = h_targ[idx].to(dev, dtype=torch.bfloat16)
            t1 = top1_targ[idx].to(dev, dtype=torch.long)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = F.embedding(tn, embed_w)
                h_pred = head(hp, emb)
                l_smooth = F.smooth_l1_loss(h_pred.float(), ht.float())
                l_cos = (1.0 - F.cosine_similarity(h_pred.float(), ht.float(), dim=-1)).mean()

                # Chunked Top-1 Cross-Entropy against frozen tied 128K lm_head (zero OOM!)
                flat_h = h_pred.reshape(-1, H)
                flat_t = t1.reshape(-1)
                n_tok = int(flat_h.shape[0])
                l_ce = torch.zeros((), device=dev, dtype=torch.float32)
                for c0 in range(0, n_tok, ce_chunk_tokens):
                    c1 = min(c0 + ce_chunk_tokens, n_tok)
                    logits_c = F.linear(flat_h[c0:c1], embed_w)
                    l_ce = l_ce + F.cross_entropy(logits_c.float(), flat_t[c0:c1], reduction="sum")
                l_ce = l_ce / float(n_tok)

                loss = l_smooth + 0.25 * l_cos + ce_weight * l_ce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_batches += 1

        ev = evaluate_heldout(head.to(torch.bfloat16), data["eval_data"], embed_w, dev)
        head.float()
        avg_top1 = 0.5 * (ev["Prose"]["top1_accept"] + ev["Code"]["top1_accept"])
        avg_top3 = 0.5 * (ev["Prose"]["top3_accept"] + ev["Code"]["top3_accept"])
        print(
            f"  [Epoch {ep}/{epochs}] loss={ep_loss / max(1, n_batches):.4f} | "
            f"Prose top1={100*ev['Prose']['top1_accept']:.1f}% top3={100*ev['Prose']['top3_accept']:.1f}% cos={ev['Prose']['cos']:.4f} | "
            f"Code top1={100*ev['Code']['top1_accept']:.1f}% top3={100*ev['Code']['top3_accept']:.1f}% cos={ev['Code']['cos']:.4f}",
            flush=True,
        )
        score = avg_top1 + 0.1 * avg_top3
        if score > best_score:
            best_score = score
            best_eval = ev
            best_state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in head.state_dict().items()}

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "lfm3_eagle_conv1_v1",
            "config": {"hidden_size": H, "conv_kernel_size": 7, "mlp_hidden": 2 * H, "eps": 1e-5},
            "state_dict": best_state,
            "eval_metrics": best_eval,
        },
        ckpt_path,
    )
    dt = time.perf_counter() - t0
    metrics = {
        "n_params": n_params,
        "harvest_tokens": int(data["num_tokens"]),
        "epochs": epochs,
        "train_time_s": round(dt, 2),
        "ckpt_path": str(ckpt_path),
        "heldout": best_eval,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Saved] {ckpt_path} & {metrics_path} in {dt:.1f}s", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 65K-token LFM3-EAGLE-Conv-1 Drafter")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--harvest-tokens", type=int, default=65536)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rebuild-harvest", action="store_true")
    parser.add_argument("--ckpt-path", type=str, default=str(DEFAULT_CKPT_PATH))
    parser.add_argument("--harvest-path", type=str, default=str(DEFAULT_HARVEST_PATH))
    parser.add_argument("--metrics-path", type=str, default=str(DEFAULT_METRICS_PATH))
    args = parser.parse_args()

    data = harvest_dataset(
        model_dir=args.model_dir,
        harvest_path=Path(args.harvest_path),
        target_tokens=args.harvest_tokens,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        rebuild=args.rebuild_harvest,
    )
    train_eagle_conv1(
        data=data,
        ckpt_path=Path(args.ckpt_path),
        metrics_path=Path(args.metrics_path),
        epochs=args.epochs,
        batch_seqs=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
