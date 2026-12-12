"""Track 4 Wave 5: `Nanbeige-EAGLE` 1-Layer Ultra-Fast Draft Head Trainer +
Top-16,384 Hot-Vocab Head Packer + Bonus Stage-3 KL-Distilled `W_align` Bridge.

Three self-contained stages (all cached on E:, zero writes to C:, < 8.5 GB peak VRAM):
  Stage 1: Build/load `E:\\models\\Nanbeige4.3-3B\\eagle_calib_16k.pt` (~12K-16K tokens via
           256-tok parallel HF prefill + 16x64 self-generated reasoning decode tokens,
           100% disjoint from Prose/Code/Math eval prompts) + Frequency-Ranked Top-16,384
           Hot-Vocab ID table (`hot16k_ids [16384]`).
  Stage 2: Train 1-layer slim `NanbeigeEagleHead` (~94M params -> ~56 MB in Q4_1!) with
           multi-step unrolled (k=1,2,3) SmoothL1 + Cosine + Top-8 Sparse KL loss,
           quantize to Asymmetric Group-32 Q4_1, pack `hot16k` Q4_1 LM head (30 MiB),
           evaluate held-out `alpha_1, alpha_2, alpha_3, tau` on Prose/Code/Math, and
           save `E:\\models\\Nanbeige4.3-3B\\nanbeige_eagle_q4_1.pt` +
           `E:\\polynomial-for-AI\\nanbeige_engine\\eagle_train_results.json`.
  Stage 3: (Bonus ~30s) KL-distill `W_align` (`Loop-0 -> Loop-1`, 5.91 MB Q4_1) from
           `loop0_to_loop1_bridge.pt` for 150 AdamW steps and save
           `E:\\models\\Nanbeige4.3-3B\\loop0_to_loop1_bridge_kl.pt`.

CLI:
  C:\\Python313\\python.exe -B -u E:\\polynomial-for-AI\\nanbeige_engine\\train_nanbeige_eagle.py
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from quant_nanbeige import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    DEFAULT_OUT_PATH as DEFAULT_Q4_CKPT_PATH,
    _SafetensorsReader,
    dequantize_q4_1,
    quantize_q4_1,
)

DEFAULT_CALIB_PATH = r"E:\models\Nanbeige4.3-3B\eagle_calib_16k.pt"
DEFAULT_EAGLE_OUT_PATH = r"E:\models\Nanbeige4.3-3B\nanbeige_eagle_q4_1.pt"
DEFAULT_BRIDGE_IN_PATH = r"E:\models\Nanbeige4.3-3B\loop0_to_loop1_bridge.pt"
DEFAULT_BRIDGE_KL_OUT_PATH = r"E:\models\Nanbeige4.3-3B\loop0_to_loop1_bridge_kl.pt"
DEFAULT_JSON_OUT_PATH = os.path.join(_THIS_DIR, "eagle_train_results.json")

# 3 Held-Out Eval Prompts (NEVER included in calibration or training!)
EVAL_PROMPTS: List[Tuple[str, str]] = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Math", "Prove that there are infinitely many prime numbers:"),
]

# 16 Reasoning Prompts for Self-Generated Decode Cadence (100% disjoint from EVAL_PROMPTS!)
REASONING_PROMPTS: List[str] = [
    "Explain why virtual memory paging improves process isolation and memory utilization:",
    "Describe how TCP congestion control uses AIMD to share network bandwidth fairly:",
    "Write a Python function to implement Dijkstra's shortest path algorithm using heapq:",
    "Write a Python class for an O(1) LRU cache using a doubly linked list and dictionary:",
    "Derive the closed-form formula for the sum of the first n squares:",
    "Prove by induction that 2^n > n for every positive integer n:",
    "Compare B-trees and LSM-trees for read-heavy versus write-heavy database workloads:",
    "Explain how public-key cryptography enables verifiable digital signatures:",
    "Write a Python implementation of iterative merge sort with type annotations:",
    "Explain the spectral theorem for real symmetric matrices and orthogonal diagonalization:",
    "Summarize the biochemical stages of cellular respiration from glycolysis to ATP synthase:",
    "Explain how Bayes' theorem resolves the base rate fallacy in diagnostic screening:",
    "Write a SQL query using window functions to rank top earners per department:",
    "Explain how GPU warp scheduling hides global memory latency via occupancy:",
    "Prove that the square root of 2 is irrational using parity:",
    "Explain how a garbage collector uses tri-color marking to avoid stop-the-world pauses:",
]

# Rich Calibration Passages (Prose, Python Code, Math, Systems, Algorithms — 100% eval-disjoint!)
CALIB_DOCUMENTS: List[str] = [
    """Operating systems use virtual memory to decouple a process's logical address space from physical DRAM.
Each process sees a contiguous virtual address space divided into fixed-size pages, typically 4 KiB or 2 MiB.
The memory management unit (MMU) translates virtual page numbers into physical frame numbers using multi-level
page tables stored in main memory. Because walking a four-level page table on every load or store would be
prohibitively slow, CPUs cache recent translations inside a hardware Translation Lookaside Buffer (TLB).
On a TLB miss, hardware page walkers traverse the page table hierarchy; if the page is not resident in RAM,
a page fault trap transfers control to the kernel, which fetches the page from swap or memory-mapped storage.""",

    """Transmission Control Protocol (TCP) provides reliable, ordered, byte-stream delivery over unreliable IP packets.
Flow control prevents a fast sender from overwhelming a slow receiver's socket buffer by advertising a receive
window (rwnd) in every acknowledgment header. Congestion control protects intermediate network routers from
queue overflow by maintaining a congestion window (cwnd). During slow start, cwnd doubles every round-trip time
until it reaches ssthresh, after which congestion avoidance increases cwnd linearly by roughly one maximum
segment size per RTT. When triple duplicate ACKs signal packet loss, fast retransmit resends the missing segment
and fast recovery halves cwnd rather than dropping all the way back to one segment.""",

    """```python
import heapq
from typing import Dict, List, Tuple

def dijkstra(graph: Dict[str, List[Tuple[str, float]]], start: str) -> Dict[str, float]:
    \"\"\"Compute shortest-path distances from `start` in a non-negative weighted graph.\"\"\"
    dist: Dict[str, float] = {start: 0.0}
    pq: List[Tuple[float, str]] = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist
```
Dijkstra's algorithm runs in O((V + E) log V) time with a binary heap and relies on the invariant that
popping the minimum-distance frontier vertex finalizes its shortest path when all edge weights are non-negative.""",

    """```python
from typing import Optional

class _Node:
    __slots__ = ("key", "val", "prev", "next")
    def __init__(self, key: int = 0, val: int = 0) -> None:
        self.key = key
        self.val = val
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None

class LRUCache:
    def __init__(self, capacity: int) -> None:
        self.cap = capacity
        self.map: dict[int, _Node] = {}
        self.head = _Node()
        self.tail = _Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: _Node) -> None:
        p, n = node.prev, node.next
        assert p is not None and n is not None
        p.next, n.prev = n, p

    def _insert_front(self, node: _Node) -> None:
        nxt = self.head.next
        assert nxt is not None
        node.prev, node.next = self.head, nxt
        self.head.next = nxt.prev = node

    def get(self, key: int) -> int:
        node = self.map.get(key)
        if node is None:
            return -1
        self._remove(node)
        self._insert_front(node)
        return node.val

    def put(self, key: int, value: int) -> None:
        if key in self.map:
            self._remove(self.map[key])
        node = _Node(key, value)
        self.map[key] = node
        self._insert_front(node)
        if len(self.map) > self.cap:
            lru = self.tail.prev
            assert lru is not None and lru is not self.head
            self._remove(lru)
            del self.map[lru.key]
```""",

    """Theorem (Cauchy-Schwarz Inequality): For all vectors u, v in a real inner product space,
|<u, v>| <= ||u|| * ||v||, with equality if and only if u and v are linearly dependent.
Proof: If v = 0, both sides are zero. Otherwise, consider the non-negative quadratic function
f(t) = ||u - t v||^2 = ||u||^2 - 2 t <u, v> + t^2 ||v||^2 >= 0 for all real t.
Because a real quadratic a t^2 + b t + c >= 0 has non-positive discriminant b^2 - 4 a c <= 0,
we obtain 4 <u, v>^2 - 4 ||u||^2 ||v||^2 <= 0, hence <u, v>^2 <= ||u||^2 ||v||^2.
Taking square roots yields |<u, v>| <= ||u|| * ||v||. Equality holds iff f(t) = 0 for some t,
which means u = t v.""",

    """Theorem (Sum of a Finite Geometric Series): For any real r != 1 and integer n >= 0,
S_n = sum_{k=0}^{n} a r^k = a (1 - r^{n+1}) / (1 - r).
Proof: Multiply S_n by r to get r S_n = sum_{k=0}^{n} a r^{k+1} = sum_{k=1}^{n+1} a r^k.
Subtracting r S_n from S_n telescopes every interior term from k=1 to k=n:
(1 - r) S_n = a - a r^{n+1} = a (1 - r^{n+1}).
Dividing by (1 - r) != 0 completes the derivation. When |r| < 1, letting n -> infinity gives
the convergent infinite series sum_{k=0}^{infty} a r^k = a / (1 - r).""",

    """Database storage engines typically choose between B+-trees and Log-Structured Merge-trees (LSM-trees).
A B+-tree maintains balanced sorted pages of fixed size (e.g., 16 KiB) with in-place updates protected by a
write-ahead log (WAL). Point lookups require O(log_B N) page reads and range scans follow leaf pointers
sequentially, making B+-trees ideal for read-heavy OLTP workloads. By contrast, an LSM-tree buffers writes
in an in-memory sorted structure (MemTable), flushes immutable Sorted String Tables (SSTables) sequentially
to disk, and merges overlapping levels via background compaction. Sequential writes yield very high ingestion
throughput, while Bloom filters minimize unnecessary SSTable probes during reads.""",

    """```python
from typing import List

def merge_sort(arr: List[int]) -> List[int]:
    if len(arr) <= 1:
        return arr[:]
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    out: List[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out

def binary_search(nums: List[int], target: int) -> int:
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
```""",

    """Cellular respiration converts chemical energy stored in glucose into adenosine triphosphate (ATP)
through four coordinated pathways. First, glycolysis in the cytosol splits one six-carbon glucose molecule
into two three-carbon pyruvate molecules, netting 2 ATP and 2 NADH. Next, pyruvate oxidation inside the
mitochondrial matrix converts pyruvate into acetyl-CoA, releasing CO2 and generating additional NADH.
Third, the citric acid cycle (Krebs cycle) oxidizes acetyl-CoA completely to CO2 while reducing NAD+ and FAD
into NADH and FADH2. Finally, oxidative phosphorylation drives electrons down the inner mitochondrial
membrane transport chain to pump protons across the cristae; ATP synthase harnesses this chemiosmotic
gradient to synthesize roughly 26 to 28 ATP molecules per glucose.""",

    """Modern GPU architectures achieve high throughput by executing thousands of lightweight threads grouped
into warps of 32 lanes under a SIMT (Single Instruction, Multiple Threads) execution model. Rather than
relying on large out-of-order instruction windows and deep private caches like CPUs, streaming multiprocessors
(SMs) hide 300-500 cycle DRAM latency through zero-overhead warp context switching. Coalescing contiguous
128-byte memory transactions across the 32 lanes of a warp ensures maximum GDDR6 bus utilization, while
on-chip shared memory (SRAM) and warp-level shuffle intrinsics enable fast collaborative reductions without
touching global memory.""",

    """```sql
WITH ranked_salaries AS (
    SELECT
        department_id,
        employee_name,
        salary,
        DENSE_RANK() OVER (
            PARTITION BY department_id
            ORDER BY salary DESC
        ) AS salary_rank
    FROM employees
    WHERE active = TRUE
)
SELECT department_id, employee_name, salary
FROM ranked_salaries
WHERE salary_rank <= 3
ORDER BY department_id ASC, salary DESC;
```
Using DENSE_RANK() preserves ties cleanly without skipping ranks, and indexing `(department_id, salary DESC)`
allows the query planner to avoid a full sort on large tables.""",

    """Public-key cryptography relies on trapdoor one-way functions where encryption or signature verification
is fast with the public key, while decryption or signing requires the secret private key. To create a digital
signature for a message m, the signer first computes a collision-resistant cryptographic hash H(m) such as
SHA-256, then signs the digest with their private key (using RSA-PSS, ECDSA, or Ed25519). Any recipient can
verify both authenticity and integrity by checking the signature against H(m) and the signer's public key,
bound to an identity via a X.509 certificate chain.""",

    """Theorem (Central Limit Theorem): Let X_1, X_2, ..., X_n be independent and identically distributed
random variables with finite mean mu and finite non-zero variance sigma^2. Define the standardized sample
mean Z_n = (X_bar_n - mu) / (sigma / sqrt(n)). As n -> infinity, the cumulative distribution function of Z_n
converges pointwise to the standard normal CDF Phi(z). Consequently, sums and averages of many independent
microscopic fluctuations exhibit bell-shaped Gaussian statistics regardless of the underlying distribution's
skewness or discreteness, provided the second moment exists.""",

    """```python
from typing import Dict, List, Set

def topological_sort(num_nodes: int, edges: List[tuple[int, int]]) -> List[int]:
    \"\"\"Kahn's algorithm for topological ordering of a directed acyclic graph.\"\"\"
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    indeg = [0] * num_nodes
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    queue = [i for i in range(num_nodes) if indeg[i] == 0]
    order: List[int] = []
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(order) != num_nodes:
        raise ValueError("Graph contains a cycle")
    return order
```""",

    """In macroeconomics, central banks conduct monetary policy primarily by steering short-term nominal
interest rates through open-market operations and interest paid on bank reserves. Raising the policy rate
increases borrowing costs for households and firms, cooling aggregate demand and anchoring inflation
expectations at the cost of slower short-run output growth. Conversely, lowering rates stimulates investment
and consumption during recessions, though near the zero lower bound central banks often supplement rate cuts
with forward guidance and quantitative easing.""",

    """The Spectral Theorem states that every real symmetric n x n matrix A = A^T is orthogonally
diagonalizable: there exists an orthogonal matrix Q (Q^T Q = I) and a real diagonal matrix Lambda such that
A = Q Lambda Q^T. First, every eigenvalue of a real symmetric matrix is real, because for A v = lambda v,
lambda ||v||^2 = v^* A v = (A v)^* v = conj(lambda) ||v||^2. Second, eigenvectors corresponding to distinct
eigenvalues are automatically orthogonal: lambda_1 <v_1, v_2> = <A v_1, v_2> = <v_1, A v_2> = lambda_2 <v_1, v_2>,
forcing <v_1, v_2> = 0 whenever lambda_1 != lambda_2.""",
]


def _format_nanbeige_prompt(tokenizer: Any, user_text: str) -> List[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=True,
                add_generation_prompt=True,
            )
            if isinstance(ids, list) and len(ids) > 0:
                return [int(x) for x in ids]
        except Exception:
            pass
    return [int(x) for x in tokenizer.encode(user_text, add_special_tokens=True)]


def _rotate_half_neox(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def _apply_rope_neox(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: [B, n_q, S, D], k: [B, n_kv, S, D], cos/sin: [1, 1, S, D]
    return (q * cos + _rotate_half_neox(q) * sin), (k * cos + _rotate_half_neox(k) * sin)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class NanbeigeEagleHead(nn.Module):
    """1-Layer Slim EAGLE Draft Head for Nanbeige4.3-3B (~94M params -> ~56 MB in Q4_1!)."""

    def __init__(
        self,
        hidden_size: int = 3072,
        num_attention_heads: int = 48,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 4096,
        rope_theta: float = 120_000_000.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_head_q = num_attention_heads
        self.n_head_kv = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.rope_theta = rope_theta
        self.eps = eps

        self.norm_h = RMSNorm(hidden_size, eps=eps)
        self.fc_fuse = nn.Linear(2 * hidden_size, hidden_size, bias=False)

        self.input_layernorm = RMSNorm(hidden_size, eps=eps)
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)

        self.post_attn_layernorm = RMSNorm(hidden_size, eps=eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        self.final_norm = RMSNorm(hidden_size, eps=eps)

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def init_from_nanbeige_layer21(self, model_dir: str) -> None:
        """Warm-start attention & norms from layer 21 + top-4096 L2-norm MLP neurons for instant convergence."""
        reader = _SafetensorsReader(model_dir)
        p = "model.layers.21"
        self.input_layernorm.weight.copy_(reader.get_tensor(f"{p}.input_layernorm.weight").float())
        self.post_attn_layernorm.weight.copy_(reader.get_tensor(f"{p}.post_attention_layernorm.weight").float())
        self.final_norm.weight.copy_(reader.get_tensor("model.norm.weight").float())

        self.q_proj.weight.copy_(reader.get_tensor(f"{p}.self_attn.q_proj.weight").float())
        self.k_proj.weight.copy_(reader.get_tensor(f"{p}.self_attn.k_proj.weight").float())
        self.v_proj.weight.copy_(reader.get_tensor(f"{p}.self_attn.v_proj.weight").float())
        self.o_proj.weight.copy_(reader.get_tensor(f"{p}.self_attn.o_proj.weight").float())

        # Select top-4096 highest-norm MLP neurons from layer 21's 10,752-wide MLP
        wg = reader.get_tensor(f"{p}.mlp.gate_proj.weight").float()
        wu = reader.get_tensor(f"{p}.mlp.up_proj.weight").float()
        wd = reader.get_tensor(f"{p}.mlp.down_proj.weight").float()
        scores = wg.norm(dim=1) * wu.norm(dim=1) * wd.norm(dim=0)
        top_idx = torch.topk(scores, k=self.intermediate_size, dim=0).indices.sort().values
        self.gate_proj.weight.copy_(wg[top_idx])
        self.up_proj.weight.copy_(wu[top_idx])
        self.down_proj.weight.copy_(wd[:, top_idx])

        # Initialize fc_fuse near [0.5 * I, 0.5 * I] so step-0 starts well-conditioned!
        nn.init.normal_(self.fc_fuse.weight, mean=0.0, std=0.01)
        eye = torch.eye(self.hidden_size, device=self.fc_fuse.weight.device, dtype=self.fc_fuse.weight.dtype)
        self.fc_fuse.weight[:, : self.hidden_size].add_(0.5 * eye)
        self.fc_fuse.weight[:, self.hidden_size :].add_(0.5 * eye)
        reader.close()

    def _rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)  # [S, D]
        cos = emb.cos().to(dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, S, D]
        sin = emb.sin().to(dtype).unsqueeze(0).unsqueeze(0)
        return cos, sin

    def forward(
        self,
        h_prev: torch.Tensor,
        tok_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Causal parallel forward: `h_prev, tok_emb` `[B, S, 3072]` -> predicted `h_next` `[B, S, 3072]`."""
        B, S, H = h_prev.shape
        x = self.fc_fuse(torch.cat([self.norm_h(h_prev), tok_emb], dim=-1))

        # Self-Attention (GQA 48Q / 8KV, D=128, NeoX RoPE)
        xn = self.input_layernorm(x)
        q = self.q_proj(xn).view(B, S, self.n_head_q, self.head_dim).transpose(1, 2)
        k = self.k_proj(xn).view(B, S, self.n_head_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(xn).view(B, S, self.n_head_kv, self.head_dim).transpose(1, 2)

        cos, sin = self._rope_cos_sin(S, x.device, q.dtype)
        q, k = _apply_rope_neox(q, k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.n_head_q * self.head_dim)
        x = x + self.o_proj(attn_out)

        # Slim SwiGLU MLP (I=4096)
        mn = self.post_attn_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(mn)) * self.up_proj(mn))
        return self.final_norm(x)


# =============================================================================
# Stage 1: Fast Parallel Calibration Dataset + Hot-16,384 Vocab Table
# =============================================================================

@torch.no_grad()
def _capture_hf_sequence(
    model: Any,
    input_ids_1d: torch.Tensor,
    dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 1 parallel HF forward (`use_cache=False`) capturing `(h0, h1, top8_ids, top8_logits)` on CPU."""
    captured: List[torch.Tensor] = []

    def _norm_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        captured.append(out.detach())

    handle = model.model.norm.register_forward_hook(_norm_hook)
    try:
        inp = input_ids_1d.unsqueeze(0).to(dev)
        _ = model.model(input_ids=inp, use_cache=False)
    finally:
        handle.remove()

    assert len(captured) >= 2, f"Expected >=2 calls to model.model.norm (Loop 0 & Loop 1), got {len(captured)}"
    h0 = captured[0][0]  # [S, 3072] BF16 GPU
    h1 = captured[-1][0]  # [S, 3072] BF16 GPU

    # Sub-chunked lm_head -> Top-8 sparse targets (peak VRAM < 25 MB!)
    S = int(h1.shape[0])
    top8_ids = torch.empty((S, 8), dtype=torch.int32)
    top8_logits = torch.empty((S, 8), dtype=torch.float16)
    for s0 in range(0, S, 64):
        s1 = min(s0 + 64, S)
        logits_c = model.lm_head(h1[s0:s1])
        vals, ids = torch.topk(logits_c.float(), k=8, dim=-1)
        top8_ids[s0:s1].copy_(ids.to(torch.int32).cpu())
        top8_logits[s0:s1].copy_(vals.to(torch.float16).cpu())
        del logits_c, vals, ids

    return h0.to(torch.bfloat16).cpu(), h1.to(torch.bfloat16).cpu(), top8_ids, top8_logits


@torch.no_grad()
def build_or_load_calibration_dataset(
    model_dir: str = DEFAULT_MODEL_DIR,
    calib_path: str = DEFAULT_CALIB_PATH,
    seq_len: int = 256,
    target_chunks: int = 60,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Stage 1: Collect ~15,000-16,000 parallel prefill + self-generated reasoning tokens + eval trajectories."""
    if os.path.isfile(calib_path) and not rebuild:
        print(f"[Stage 1] Reusing cached calibration dataset: {calib_path}", flush=True)
        return torch.load(calib_path, map_location="cpu", weights_only=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print(f"[Stage 1] Loading HF BF16 {model_dir} for fast parallel calibration...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()

    # 1. Tokenize static calibration corpus into fixed `seq_len=256` chunks
    token_stream: List[int] = []
    eos_id = int(getattr(tokenizer, "eos_token_id", 166101))
    # Repeat with slight prompt framing variations to reach ~14K diverse tokens if needed
    framings = [
        "{doc}",
        "### Technical Reference\n{doc}",
        "User: Please provide a detailed explanation.\nAssistant: {doc}",
        "Notes and formal analysis:\n{doc}",
    ]
    for fr in framings:
        for doc in CALIB_DOCUMENTS:
            ids = tokenizer.encode(fr.format(doc=doc), add_special_tokens=False)
            token_stream.extend(ids)
            token_stream.append(eos_id)
        if len(token_stream) >= target_chunks * seq_len:
            break

    chunks_ids: List[torch.Tensor] = []
    for off in range(0, len(token_stream) - seq_len + 1, seq_len):
        chunks_ids.append(torch.tensor(token_stream[off : off + seq_len], dtype=torch.long))
        if len(chunks_ids) >= target_chunks:
            break

    # 2. Collect ~1,000 real self-generated reasoning decode tokens (16 prompts x 64 tokens!)
    print(f"[Stage 1] Generating 16x64 self-generated reasoning sequences...", flush=True)
    gen_seqs: List[torch.Tensor] = []
    for rtxt in REASONING_PROMPTS:
        p_ids = _format_nanbeige_prompt(tokenizer, rtxt)
        inp = torch.tensor([p_ids], device=dev, dtype=torch.long)
        out = model.generate(
            inp,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
            pad_token_id=eos_id,
        )
        gen_seqs.append(out[0].cpu())

    # Pack generated reasoning sequences into `seq_len=256` chunks too!
    gen_stream: List[int] = []
    for gseq in gen_seqs:
        gen_stream.extend(gseq.tolist())
        gen_stream.append(eos_id)
    for off in range(0, len(gen_stream) - seq_len + 1, seq_len):
        chunks_ids.append(torch.tensor(gen_stream[off : off + seq_len], dtype=torch.long))

    print(f"[Stage 1] Running parallel 256-tok prefill over {len(chunks_ids)} chunks ({len(chunks_ids) * seq_len:,} tokens)...", flush=True)
    all_ids, all_h0, all_h1, all_t8_ids, all_t8_log = [], [], [], [], []
    for ci, ids_1d in enumerate(chunks_ids):
        h0, h1, t8_ids, t8_log = _capture_hf_sequence(model, ids_1d, dev)
        all_ids.append(ids_1d.to(torch.int32))
        all_h0.append(h0)
        all_h1.append(h1)
        all_t8_ids.append(t8_ids)
        all_t8_log.append(t8_log)
        if (ci + 1) % 16 == 0 or (ci + 1) == len(chunks_ids):
            print(f"  Captured {ci + 1}/{len(chunks_ids)} chunks", flush=True)

    # 3. Collect 3 Held-Out Eval Trajectories (Prose, Code, Math x 64 greedy tokens)
    print("[Stage 1] Collecting 3 held-out eval trajectories (Prose/Code/Math x 64 tokens)...", flush=True)
    eval_trajs: List[Dict[str, Any]] = []
    for name, ptxt in EVAL_PROMPTS:
        p_ids = _format_nanbeige_prompt(tokenizer, ptxt)
        inp = torch.tensor([p_ids], device=dev, dtype=torch.long)
        out = model.generate(
            inp,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
            pad_token_id=eos_id,
        )
        full_seq = out[0].cpu()
        h0, h1, t8_ids, t8_log = _capture_hf_sequence(model, full_seq, dev)
        eval_trajs.append({
            "name": name,
            "prompt_len": len(p_ids),
            "input_ids": full_seq.to(torch.int32),
            "h_loop0": h0,
            "h_loop1": h1,
            "target_top8_ids": t8_ids,
            "target_top8_logits": t8_log,
        })

    # 4. Build Frequency-Ranked Top-16,384 Hot-Vocab ID table (`hot16k_ids [16384] int32`)
    vocab_size = int(model.config.vocab_size)
    freq: Counter[int] = Counter()
    for t_ids in all_ids:
        freq.update(t_ids.tolist())
    for t8 in all_t8_ids:
        freq.update(t8[:, 0].tolist())
        freq.update(t8[:, 1].tolist())

    hot_list: List[int] = [tid for tid, _ in freq.most_common(16384)]
    hot_set = set(hot_list)
    if len(hot_list) < 16384:
        # Backfill with printable ASCII / common English / Python BPE tokens sorted by ID
        vocab = tokenizer.get_vocab()
        ascii_cands = []
        for tok_str, tid in vocab.items():
            if tid not in hot_set and 0 <= tid < vocab_size:
                if all(32 <= ord(ch) < 127 for ch in tok_str.replace("\u2581", " ").replace("\u0120", " ")):
                    ascii_cands.append(tid)
        ascii_cands.sort()
        for tid in ascii_cands:
            if len(hot_list) >= 16384:
                break
            hot_list.append(tid)
            hot_set.add(tid)
        for tid in range(vocab_size):
            if len(hot_list) >= 16384:
                break
            if tid not in hot_set:
                hot_list.append(tid)
                hot_set.add(tid)
    hot16k_ids = torch.tensor(hot_list[:16384], dtype=torch.int32)

    # Check hot16k coverage on held-out eval decode targets
    ev_cov_hits = 0
    ev_cov_tot = 0
    for tr in eval_trajs:
        pl = tr["prompt_len"]
        tgts = tr["target_top8_ids"][pl - 1 : -1, 0].tolist()
        ev_cov_tot += len(tgts)
        ev_cov_hits += sum(1 for t in tgts if t in hot_set)
    print(f"[Stage 1] Hot-16,384 coverage on held-out Prose/Code/Math: {ev_cov_hits}/{ev_cov_tot} ({100.0 * ev_cov_hits / max(1, ev_cov_tot):.2f}%)", flush=True)

    payload: Dict[str, Any] = {
        "seq_len": seq_len,
        "input_ids": torch.stack(all_ids, dim=0),               # [M, S] int32
        "h_loop0": torch.stack(all_h0, dim=0),                  # [M, S, 3072] bf16
        "h_loop1": torch.stack(all_h1, dim=0),                  # [M, S, 3072] bf16
        "target_top8_ids": torch.stack(all_t8_ids, dim=0),      # [M, S, 8] int32
        "target_top8_logits": torch.stack(all_t8_log, dim=0),   # [M, S, 8] fp16
        "hot16k_ids": hot16k_ids,                               # [16384] int32
        "eval_trajs": eval_trajs,
        "hot16k_eval_coverage_pct": round(100.0 * ev_cov_hits / max(1, ev_cov_tot), 2),
    }

    os.makedirs(os.path.dirname(calib_path), exist_ok=True)
    torch.save(payload, calib_path)
    print(f"[Stage 1] Saved {calib_path} in {time.perf_counter() - t0:.1f}s. Freeing HF model...", flush=True)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return payload


# =============================================================================
# Stage 2: Train 1-Layer Slim `Nanbeige-EAGLE` Draft Head (Multi-Step k=1,2,3)
# =============================================================================

@torch.no_grad()
def _lookup_q4_rows(
    w_q4: torch.Tensor,
    w_sc: torch.Tensor,
    w_mn: torch.Tensor,
    ids: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    flat = ids.reshape(-1).long()
    deq = dequantize_q4_1(w_q4[flat], w_sc[flat], w_mn[flat], out_dtype=out_dtype)
    return deq.view(*ids.shape, -1)


@torch.no_grad()
def evaluate_eagle_heldout(
    head: NanbeigeEagleHead,
    eval_trajs: Sequence[Dict[str, Any]],
    emb_q4: torch.Tensor, emb_sc: torch.Tensor, emb_mn: torch.Tensor,
    lm_q4: torch.Tensor, lm_sc: torch.Tensor, lm_mn: torch.Tensor,
    hot16k_ids: torch.Tensor,
    dev: torch.device,
) -> Dict[str, Any]:
    """Evaluate 3-step autoregressive drafting (alpha_1, alpha_2, alpha_3, tau) on Prose/Code/Math."""
    head.eval()
    hot_ids_gpu = hot16k_ids.to(dev).long()
    W_hot_f32 = dequantize_q4_1(lm_q4[hot_ids_gpu], lm_sc[hot_ids_gpu], lm_mn[hot_ids_gpu], out_dtype=torch.float32)

    hits_full = [0, 0, 0]
    hits_hot = [0, 0, 0]
    totals = [0, 0, 0]

    for tr in eval_trajs:
        pl = int(tr["prompt_len"])
        ids = tr["input_ids"].to(dev)           # [L]
        h1_true = tr["h_loop1"].to(dev)         # [L, 3072] bf16
        tgt_top1 = tr["target_top8_ids"][:, 0].to(dev)  # [L] target next-token at each pos

        # Evaluate at every decode starting position p = pl-1 .. L-4
        L = int(ids.shape[0])
        # Precompute prefix embeddings
        all_emb = _lookup_q4_rows(emb_q4, emb_sc, emb_mn, ids, out_dtype=torch.bfloat16)  # [L, 3072]

        for p in range(pl - 1, L - 4):
            # Ground-truth next 3 tokens starting after position p
            gt = [int(tgt_top1[p].item()), int(tgt_top1[p + 1].item()), int(tgt_top1[p + 2].item())]

            # Autoregressive 3-step rollout using context window up to p
            win_start = max(0, p - 120)
            h_ctx = h1_true[win_start : p + 1].unsqueeze(0)  # [1, W, 3072]
            tok_ctx_emb = all_emb[win_start + 1 : p + 2].unsqueeze(0)  # [1, W, 3072] (shifted by +1)

            cur_h_seq = h_ctx
            cur_e_seq = tok_ctx_emb
            matched_hot_prefix = True
            matched_full_prefix = True

            for k in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_pred_seq = head(cur_h_seq, cur_e_seq)
                h_last = h_pred_seq[0, -1].float()  # [3072]

                # Hot-16K argmax
                logits_hot = W_hot_f32 @ h_last
                pred_hot = int(hot16k_ids[int(logits_hot.argmax().item())].item())

                # Full Q4_1 argmax (chunked)
                best_v, best_id = -1e38, 0
                V = int(lm_q4.shape[0])
                for r0 in range(0, V, 16384):
                    r1 = min(r0 + 16384, V)
                    wc = dequantize_q4_1(lm_q4[r0:r1], lm_sc[r0:r1], lm_mn[r0:r1], out_dtype=torch.float32)
                    lc = wc @ h_last
                    mv, mi = lc.max(dim=0)
                    if float(mv.item()) > best_v:
                        best_v = float(mv.item())
                        best_id = r0 + int(mi.item())

                totals[k] += 1
                if matched_full_prefix and best_id == gt[k]:
                    hits_full[k] += 1
                else:
                    matched_full_prefix = False

                if matched_hot_prefix and pred_hot == gt[k]:
                    hits_hot[k] += 1
                else:
                    matched_hot_prefix = False

                # Append predicted hidden + predicted token embedding for next draft step
                next_e = _lookup_q4_rows(emb_q4, emb_sc, emb_mn, torch.tensor([pred_hot], device=dev), out_dtype=torch.bfloat16)
                cur_h_seq = torch.cat([cur_h_seq, h_last.to(torch.bfloat16).view(1, 1, -1)], dim=1)
                cur_e_seq = torch.cat([cur_e_seq, next_e.view(1, 1, -1)], dim=1)

    a_full = [hits_full[k] / max(1, totals[k]) for k in range(3)]
    a_hot = [hits_hot[k] / max(1, totals[k]) for k in range(3)]
    # Note: hits_*[k] already counts exact prefix match up to step k+1, so tau = 1 + sum(a[k])!
    tau_full = 1.0 + sum(a_full)
    tau_hot = 1.0 + sum(a_hot)
    return {
        "full_lm": {
            "alpha_prefix_1": round(a_full[0], 4),
            "alpha_prefix_2": round(a_full[1], 4),
            "alpha_prefix_3": round(a_full[2], 4),
            "expected_tau": round(tau_full, 3),
        },
        "hot16k_lm": {
            "alpha_prefix_1": round(a_hot[0], 4),
            "alpha_prefix_2": round(a_hot[1], 4),
            "alpha_prefix_3": round(a_hot[2], 4),
            "expected_tau": round(tau_hot, 3),
        },
        "n_eval_positions": totals[0],
    }


def train_eagle_stage2(
    calib: Dict[str, Any],
    model_dir: str,
    q4_ckpt_path: str,
    out_path: str,
    steps: int = 450,
    batch_size: int = 4,
    chunk_len: int = 128,
    lr: float = 3e-4,
) -> Dict[str, Any]:
    """Stage 2: Train 1-layer slim NanbeigeEagleHead with multi-step unrolled (k=1,2,3) loss."""
    t0 = time.perf_counter()
    dev = torch.device("cuda")

    print(f"[Stage 2] Loading Q4_1 embed_tokens & lm_head from {q4_ckpt_path}...", flush=True)
    ckpt = torch.load(q4_ckpt_path, map_location="cpu", weights_only=True)
    emb_q4 = ckpt["embed_tokens_q4"]["q4"].to(dev)
    emb_sc = ckpt["embed_tokens_q4"]["sc"].to(dev)
    emb_mn = ckpt["embed_tokens_q4"]["mn"].to(dev)
    lm_q4 = ckpt["lm_head"]["q4"].to(dev)
    lm_sc = ckpt["lm_head"]["sc"].to(dev)
    lm_mn = ckpt["lm_head"]["mn"].to(dev)
    del ckpt
    gc.collect()

    head = NanbeigeEagleHead().to(dev)
    head.init_from_nanbeige_layer21(model_dir)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"[Stage 2] Initialized NanbeigeEagleHead ({n_params / 1e6:.2f}M params) from layer 21", flush=True)

    # Slice 256-tok calibration chunks into 128-tok training windows
    ids_all = calib["input_ids"]           # [M, 256]
    h1_all = calib["h_loop1"]              # [M, 256, 3072]
    t8_ids_all = calib["target_top8_ids"]  # [M, 256, 8]
    t8_log_all = calib["target_top8_logits"]  # [M, 256, 8]

    M_orig, S_orig = ids_all.shape
    n_sub = S_orig // chunk_len
    ids_w = ids_all[:, : n_sub * chunk_len].reshape(M_orig * n_sub, chunk_len)
    h1_w = h1_all[:, : n_sub * chunk_len].reshape(M_orig * n_sub, chunk_len, -1)
    t8i_w = t8_ids_all[:, : n_sub * chunk_len].reshape(M_orig * n_sub, chunk_len, 8)
    t8l_w = t8_log_all[:, : n_sub * chunk_len].reshape(M_orig * n_sub, chunk_len, 8)
    N_win = int(ids_w.shape[0])

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    head.train()
    step_weights = (1.0, 0.7, 0.5)
    loss_hist: List[float] = []

    for step in range(1, steps + 1):
        b_idx = torch.randint(0, N_win, (batch_size,))
        b_ids = ids_w[b_idx].to(dev)          # [B, 128]
        b_h1 = h1_w[b_idx].to(dev)            # [B, 128, 3072] bf16
        b_t8i = t8i_w[b_idx].to(dev)          # [B, 128, 8] int32
        b_t8l = t8l_w[b_idx].to(dev).float()  # [B, 128, 8] fp32

        with torch.no_grad():
            b_emb = _lookup_q4_rows(emb_q4, emb_sc, emb_mn, b_ids, out_dtype=torch.bfloat16)

        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=dev, dtype=torch.float32)

        h_cur = b_h1[:, :-1]  # [B, 127, 3072]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for k in range(3):
                # Predict target at offset k+1 using tok_emb at offset k+1
                e_in = b_emb[:, k + 1 : chunk_len]     # [B, 127-k, 3072]
                h_in = h_cur[:, : chunk_len - 1 - k]   # [B, 127-k, 3072]
                h_tgt = b_h1[:, k + 1 : chunk_len]     # [B, 127-k, 3072]
                t8i_k = b_t8i[:, k + 1 : chunk_len]    # [B, 127-k, 8]
                t8l_k = b_t8l[:, k + 1 : chunk_len]    # [B, 127-k, 8]

                h_pred = head(h_in, e_in)              # [B, 127-k, 3072]
                l_smooth = F.smooth_l1_loss(h_pred.float(), h_tgt.float())
                l_cos = (1.0 - F.cosine_similarity(h_pred.float(), h_tgt.float(), dim=-1)).mean()

                # Exact Top-8 Sparse KL (zero full-vocab OOM!)
                with torch.no_grad():
                    w_t8 = _lookup_q4_rows(lm_q4, lm_sc, lm_mn, t8i_k, out_dtype=torch.float32)  # [B, S_k, 8, 3072]
                pred_t8_logits = (h_pred.float().unsqueeze(-2) * w_t8).sum(dim=-1)  # [B, S_k, 8]
                l_kl = F.kl_div(
                    F.log_softmax(pred_t8_logits, dim=-1),
                    F.softmax(t8l_k, dim=-1),
                    reduction="batchmean",
                )
                total_loss = total_loss + step_weights[k] * (l_smooth + 0.5 * l_cos + 0.25 * l_kl)
                h_cur = h_pred

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

        lv = float(total_loss.item())
        loss_hist.append(lv)
        if step % 50 == 0 or step == 1 or step == steps:
            print(f"  [EAGLE step {step:3d}/{steps}] loss={lv:.4f} | lr={sched.get_last_lr()[0]:.2e}", flush=True)

    # Evaluate on held-out Prose/Code/Math trajectories
    print("[Stage 2] Evaluating held-out 3-step acceptance rates on Prose/Code/Math...", flush=True)
    eval_metrics = evaluate_eagle_heldout(
        head, calib["eval_trajs"], emb_q4, emb_sc, emb_mn, lm_q4, lm_sc, lm_mn, calib["hot16k_ids"], dev
    )
    print(f"  Held-out Full LM:   {eval_metrics['full_lm']}", flush=True)
    print(f"  Held-out Hot-16K:   {eval_metrics['hot16k_lm']}", flush=True)

    # Quantize trained NanbeigeEagleHead to Q4_1 + pack Hot-16K Q4_1 LM head!
    head.eval()
    with torch.no_grad():
        qkv_w = torch.cat([head.q_proj.weight, head.k_proj.weight, head.v_proj.weight], dim=0)
        q4_dict: Dict[str, Any] = {
            "format": "nanbeige_eagle_q4_1_v1",
            "config": {
                "hidden_size": head.hidden_size,
                "num_attention_heads": head.n_head_q,
                "num_key_value_heads": head.n_head_kv,
                "head_dim": head.head_dim,
                "intermediate_size": head.intermediate_size,
                "rope_theta": head.rope_theta,
                "eps": head.eps,
            },
            "norm_h": head.norm_h.weight.to(torch.bfloat16).cpu().contiguous(),
            "input_layernorm": head.input_layernorm.weight.to(torch.bfloat16).cpu().contiguous(),
            "post_attn_layernorm": head.post_attn_layernorm.weight.to(torch.bfloat16).cpu().contiguous(),
            "final_norm": head.final_norm.weight.to(torch.bfloat16).cpu().contiguous(),
        }
        mat_specs = [
            ("fc_fuse", head.fc_fuse.weight),
            ("qkv_proj", qkv_w),
            ("o_proj", head.o_proj.weight),
            ("gate_proj", head.gate_proj.weight),
            ("up_proj", head.up_proj.weight),
            ("down_proj", head.down_proj.weight),
        ]
        head_bytes = 0
        for name, w in mat_specs:
            q4, sc, mn = quantize_q4_1(w)
            q4_dict[f"{name}.q4"] = q4.cpu()
            q4_dict[f"{name}.sc"] = sc.cpu()
            q4_dict[f"{name}.mn"] = mn.cpu()
            head_bytes += q4.nbytes + sc.nbytes + mn.nbytes

        hot_ids = calib["hot16k_ids"].long().to(dev)
        q4_dict["hot16k_ids"] = calib["hot16k_ids"].cpu().contiguous()
        q4_dict["hot16k_lm.q4"] = lm_q4[hot_ids].cpu().contiguous()
        q4_dict["hot16k_lm.sc"] = lm_sc[hot_ids].cpu().contiguous()
        q4_dict["hot16k_lm.mn"] = lm_mn[hot_ids].cpu().contiguous()
        hot_bytes = q4_dict["hot16k_lm.q4"].nbytes + q4_dict["hot16k_lm.sc"].nbytes + q4_dict["hot16k_lm.mn"].nbytes
        q4_dict["eval_metrics"] = eval_metrics

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(q4_dict, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[Stage 2] Saved {out_path} in {dt:.1f}s | Draft Q4_1={head_bytes / (1024**2):.2f} MiB | "
        f"Hot16K LM={hot_bytes / (1024**2):.2f} MiB",
        flush=True,
    )
    return {
        "train_steps": steps,
        "final_loss": round(loss_hist[-1], 4),
        "draft_q4_1_mib": round(head_bytes / (1024 ** 2), 2),
        "hot16k_lm_mib": round(hot_bytes / (1024 ** 2), 2),
        "elapsed_s": round(dt, 2),
        "eval_metrics": eval_metrics,
    }


# =============================================================================
# Stage 3 (Bonus ~30s): KL-Distill `W_align` (`Loop-0 -> Loop-1`, 5.91 MB)
# =============================================================================

def distill_bridge_stage3(
    calib: Dict[str, Any],
    q4_ckpt_path: str,
    bridge_in_path: str = DEFAULT_BRIDGE_IN_PATH,
    bridge_out_path: str = DEFAULT_BRIDGE_KL_OUT_PATH,
    steps: int = 150,
    batch_tokens: int = 512,
    lr: float = 1e-3,
) -> Dict[str, Any]:
    """Stage 3: KL-distill Ridge `W_align` (5.91 MB) on Top-8 sparse logits for 150 AdamW steps."""
    t0 = time.perf_counter()
    dev = torch.device("cuda")

    ckpt = torch.load(q4_ckpt_path, map_location="cpu", weights_only=True)
    lm_q4 = ckpt["lm_head"]["q4"].to(dev)
    lm_sc = ckpt["lm_head"]["sc"].to(dev)
    lm_mn = ckpt["lm_head"]["mn"].to(dev)
    final_norm_w = ckpt["norm"].to(dev, dtype=torch.float32)
    del ckpt

    if os.path.isfile(bridge_in_path):
        b_ckpt = torch.load(bridge_in_path, map_location="cpu", weights_only=True)
        W_init = b_ckpt["W_align_fp16"].float()
        b_init = b_ckpt["b_align"].float()
        use_final_norm = bool(b_ckpt.get("use_final_norm", False))
        print(f"[Stage 3] Warm-starting W_align from {bridge_in_path} (use_final_norm={use_final_norm})", flush=True)
    else:
        W_init = torch.eye(3072, dtype=torch.float32)
        b_init = torch.zeros(3072, dtype=torch.float32)
        use_final_norm = False
        print("[Stage 3] Bridge file not found; initializing W_align from identity", flush=True)

    W_param = nn.Parameter(W_init.to(dev))
    b_param = nn.Parameter(b_init.to(dev))
    opt = torch.optim.AdamW([W_param, b_param], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    H0_flat = calib["h_loop0"].reshape(-1, 3072)           # [N, 3072] bf16 CPU
    H1_flat = calib["h_loop1"].reshape(-1, 3072)           # [N, 3072] bf16 CPU
    t8i_flat = calib["target_top8_ids"].reshape(-1, 8)     # [N, 8] int32 CPU
    t8l_flat = calib["target_top8_logits"].reshape(-1, 8)  # [N, 8] fp16 CPU
    N_tok = int(H0_flat.shape[0])

    for step in range(1, steps + 1):
        idx = torch.randint(0, N_tok, (batch_tokens,))
        h0 = H0_flat[idx].to(dev, dtype=torch.float32)
        h1 = H1_flat[idx].to(dev, dtype=torch.float32)
        t8i = t8i_flat[idx].to(dev)
        t8l = t8l_flat[idx].to(dev, dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        h_pred = h0 @ W_param.T + b_param.unsqueeze(0)
        if use_final_norm:
            h_pred = F.rms_norm(h_pred, (3072,), final_norm_w, 1e-5)

        with torch.no_grad():
            w_t8 = _lookup_q4_rows(lm_q4, lm_sc, lm_mn, t8i, out_dtype=torch.float32)
        pred_t8 = (h_pred.unsqueeze(-2) * w_t8).sum(dim=-1)
        l_kl = F.kl_div(F.log_softmax(pred_t8, dim=-1), F.softmax(t8l, dim=-1), reduction="batchmean")
        l_cos = (1.0 - F.cosine_similarity(h_pred, h1, dim=-1)).mean()
        loss = l_kl + 0.5 * l_cos
        loss.backward()
        torch.nn.utils.clip_grad_norm_([W_param, b_param], 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == 1 or step == steps:
            print(f"  [Bridge KL step {step:3d}/{steps}] loss={loss.item():.4f} (kl={l_kl.item():.4f}, cos={1.0 - l_cos.item():.5f})", flush=True)

    # Held-out top-1 / top-3 / top-5 on Prose/Code/Math
    with torch.no_grad():
        w_q4, w_sc, w_mn = quantize_q4_1(W_param.detach())
        W_q4_deq = dequantize_q4_1(w_q4, w_sc, w_mn, out_dtype=torch.float32)

        top1 = top3 = top5 = tot = 0
        cos_sum = 0.0
        for tr in calib["eval_trajs"]:
            pl = int(tr["prompt_len"])
            h0_ev = tr["h_loop0"][pl - 1 : -1].to(dev, dtype=torch.float32)
            h1_ev = tr["h_loop1"][pl - 1 : -1].to(dev, dtype=torch.float32)
            tgts = tr["target_top8_ids"][pl - 1 : -1, 0].tolist()
            hp_ev = h0_ev @ W_q4_deq.T + b_param.detach().unsqueeze(0)
            if use_final_norm:
                hp_ev = F.rms_norm(hp_ev, (3072,), final_norm_w, 1e-5)
            cos_sum += float(F.cosine_similarity(hp_ev, h1_ev, dim=-1).sum().item())

            # Full exact Q4_1 lm_head top-5 per token
            V = int(lm_q4.shape[0])
            for i, tgt in enumerate(tgts):
                hv = hp_ev[i]
                best_vals = torch.full((5,), -1e38, device=dev)
                best_ids = torch.zeros((5,), device=dev, dtype=torch.long)
                for r0 in range(0, V, 16384):
                    r1 = min(r0 + 16384, V)
                    wc = dequantize_q4_1(lm_q4[r0:r1], lm_sc[r0:r1], lm_mn[r0:r1], out_dtype=torch.float32)
                    lc = wc @ hv
                    cv, ci = torch.topk(lc, k=5, dim=0)
                    comb_v = torch.cat([best_vals, cv], dim=0)
                    comb_i = torch.cat([best_ids, ci + r0], dim=0)
                    bv, bi = torch.topk(comb_v, k=5, dim=0)
                    best_vals = bv
                    best_ids = comb_i[bi]
                ids5 = best_ids.tolist()
                if ids5[0] == tgt:
                    top1 += 1
                if tgt in ids5[:3]:
                    top3 += 1
                if tgt in ids5:
                    top5 += 1
                tot += 1

        metrics = {
            "cos": round(cos_sum / max(1, tot), 5),
            "top1": round(100.0 * top1 / max(1, tot), 2),
            "top3": round(100.0 * top3 / max(1, tot), 2),
            "top5": round(100.0 * top5 / max(1, tot), 2),
            "n_tokens": tot,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print(f"  [Stage 3 Held-Out Q4_1 Bridge KL] cos={metrics['cos']:.5f} | top1={metrics['top1']:.2f}% | top3={metrics['top3']:.2f}% | top5={metrics['top5']:.2f}%", flush=True)

        os.makedirs(os.path.dirname(bridge_out_path), exist_ok=True)
        torch.save(
            {
                "W_align_q4": w_q4.cpu().contiguous(),
                "W_align_sc": w_sc.cpu().contiguous(),
                "W_align_mn": w_mn.cpu().contiguous(),
                "W_align_fp16": W_param.detach().to(torch.float16).cpu().contiguous(),
                "b_align": b_param.detach().cpu().contiguous(),
                "use_final_norm": use_final_norm,
                "metrics": metrics,
            },
            bridge_out_path,
        )
        print(f"[Stage 3] Saved {bridge_out_path}", flush=True)
        return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Nanbeige-EAGLE 1-Layer Draft Head + KL Bridge")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--q4-ckpt", default=DEFAULT_Q4_CKPT_PATH)
    parser.add_argument("--calib-path", default=DEFAULT_CALIB_PATH)
    parser.add_argument("--eagle-out", default=DEFAULT_EAGLE_OUT_PATH)
    parser.add_argument("--bridge-in", default=DEFAULT_BRIDGE_IN_PATH)
    parser.add_argument("--bridge-out", default=DEFAULT_BRIDGE_KL_OUT_PATH)
    parser.add_argument("--json-out", default=DEFAULT_JSON_OUT_PATH)
    parser.add_argument("--rebuild-calib", action="store_true")
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--bridge-steps", type=int, default=150)
    parser.add_argument("--skip-bridge", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    calib = build_or_load_calibration_dataset(
        model_dir=args.model_dir,
        calib_path=args.calib_path,
        rebuild=args.rebuild_calib,
    )
    eagle_res = train_eagle_stage2(
        calib=calib,
        model_dir=args.model_dir,
        q4_ckpt_path=args.q4_ckpt,
        out_path=args.eagle_out,
        steps=args.steps,
    )
    bridge_res: Optional[Dict[str, Any]] = None
    if not args.skip_bridge:
        bridge_res = distill_bridge_stage3(
            calib=calib,
            q4_ckpt_path=args.q4_ckpt,
            bridge_in_path=args.bridge_in,
            bridge_out_path=args.bridge_out,
            steps=args.bridge_steps,
        )

    summary = {
        "hot16k_eval_coverage_pct": calib.get("hot16k_eval_coverage_pct"),
        "calib_tokens": int(calib["input_ids"].numel()),
        "eagle_stage2": eagle_res,
        "bridge_kl_stage3": bridge_res,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[ALL DONE] Saved summary -> {args.json_out} ({summary['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
