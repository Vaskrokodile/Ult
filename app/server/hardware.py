"""Real hardware detection and physics-grounded Orchestrator capacity calculator for `ult`."""

from __future__ import annotations

import math
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    import psutil  # type: ignore
except Exception:
    psutil = None

try:
    import torch  # type: ignore
except Exception:
    torch = None


# Known NVIDIA GPU memory bandwidth (GB/s) and L2 cache (MB) lookup table.
_GPU_SPECS: List[Tuple[str, float, float]] = [
    ("B200", 8000.0, 128.0),
    ("H200", 4800.0, 50.0),
    ("H100", 3350.0, 50.0),
    ("A100", 2039.0, 40.0),
    ("L40S", 864.0, 96.0),
    ("L40", 864.0, 96.0),
    ("RTX 5090", 1792.0, 96.0),
    ("RTX 5080", 960.0, 64.0),
    ("RTX 5070 Ti", 896.0, 48.0),
    ("RTX 5070", 672.0, 48.0),
    ("RTX 4090", 1008.0, 72.0),
    ("RTX 4080 SUPER", 736.0, 64.0),
    ("RTX 4080", 717.0, 64.0),
    ("RTX 4070 Ti SUPER", 672.0, 48.0),
    ("RTX 4070 Ti", 504.0, 48.0),
    ("RTX 4070 SUPER", 504.0, 48.0),
    ("RTX 4070", 504.0, 36.0),
    ("RTX 4060 Ti", 288.0, 32.0),
    ("RTX 4060", 272.0, 24.0),
    ("RTX 3090 Ti", 1008.0, 6.0),
    ("RTX 3090", 936.0, 6.0),
    ("RTX 3080 Ti", 912.0, 6.0),
    ("RTX 3080", 760.0, 5.0),
    ("RTX 3070 Ti", 608.0, 4.0),
    ("RTX 3070", 448.0, 4.0),
    ("RTX 3060 Ti", 448.0, 4.0),
    ("RTX 3060", 360.0, 3.0),
]


def _lookup_gpu_bw_l2(name: str, vram_gb: float) -> Tuple[float, float]:
    upper = name.upper()
    for key, bw, l2 in _GPU_SPECS:
        if key.upper() in upper:
            return bw, l2
    if vram_gb >= 70:
        return 2000.0, 40.0
    if vram_gb >= 22:
        return 950.0, 48.0
    if vram_gb >= 15:
        return 600.0, 32.0
    return 360.0, 4.0


@dataclass
class GPUInfo:
    index: int
    name: str
    sm_arch: str
    vram_total_gb: float
    vram_used_gb: float
    vram_free_gb: float
    est_bandwidth_gbs: float
    l2_cache_mb: float
    sm_count: int = 0


@dataclass
class HardwareProfile:
    os_name: str
    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    ram_used_gb: float
    gpus: List[GPUInfo] = field(default_factory=list)
    wsl_available: bool = False
    wsl_distros: List[str] = field(default_factory=list)
    wsl_default_distro: Optional[str] = None
    wsl_cuda_available: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "os_name": self.os_name,
            "cpu_cores": self.cpu_cores,
            "ram_total_gb": round(self.ram_total_gb, 2),
            "ram_available_gb": round(self.ram_available_gb, 2),
            "ram_used_gb": round(self.ram_used_gb, 2),
            "gpus": [asdict(g) for g in self.gpus],
            "primary_gpu": asdict(self.gpus[0]) if self.gpus else None,
            "wsl_available": self.wsl_available,
            "wsl_distros": self.wsl_distros,
            "wsl_default_distro": self.wsl_default_distro,
            "wsl_cuda_available": self.wsl_cuda_available,
        }


def _detect_gpus_nvidia_smi() -> List[GPUInfo]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.check_output(
            [
                smi,
                "--query-gpu=index,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    gpus: List[GPUInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            tot = float(parts[2]) / 1024.0
            used = float(parts[3]) / 1024.0
            free = float(parts[4]) / 1024.0
        except Exception:
            continue
        bw, l2 = _lookup_gpu_bw_l2(name, tot)
        gpus.append(
            GPUInfo(
                index=idx,
                name=name,
                sm_arch="sm_86",
                vram_total_gb=round(tot, 2),
                vram_used_gb=round(used, 2),
                vram_free_gb=round(free, 2),
                est_bandwidth_gbs=bw,
                l2_cache_mb=l2,
            )
        )
    return gpus


def _detect_wsl() -> Tuple[bool, List[str], Optional[str], bool]:
    if platform.system().lower() != "windows":
        return False, [], None, False
    wsl = shutil.which("wsl")
    if not wsl:
        return False, [], None, False
    try:
        raw = subprocess.check_output([wsl, "--list", "--quiet"], timeout=3, stderr=subprocess.DEVNULL)
        # wsl --list prints UTF-16LE on Windows
        text = raw.decode("utf-16-le", errors="ignore").replace("\x00", "")
        distros = [line.strip() for line in text.splitlines() if line.strip()]
    except Exception:
        return False, [], None, False
    if not distros:
        return False, [], None, False
    default_distro = next((d for d in distros if "ubuntu" in d.lower()), distros[0])
    cuda_ok = False
    try:
        res = subprocess.run(
            [wsl, "-d", default_distro, "--", "nvidia-smi", "-L"],
            capture_output=True,
            timeout=4,
        )
        cuda_ok = res.returncode == 0 and b"GPU" in res.stdout
    except Exception:
        cuda_ok = False
    return True, distros, default_distro, cuda_ok


def detect_hardware(check_wsl: bool = True) -> HardwareProfile:
    os_name = platform.system()
    cpu_cores = os.cpu_count() or 4
    if psutil is not None:
        vm = psutil.virtual_memory()
        ram_total = vm.total / (1024**3)
        ram_avail = vm.available / (1024**3)
        ram_used = (vm.total - vm.available) / (1024**3)
    else:
        ram_total, ram_avail, ram_used = 16.0, 8.0, 8.0

    gpus: List[GPUInfo] = []
    smi_gpus = _detect_gpus_nvidia_smi()
    if torch is not None and torch.cuda.is_available():
        count = torch.cuda.device_count()
        for i in range(count):
            props = torch.cuda.get_device_properties(i)
            tot = props.total_memory / (1024**3)
            sm_arch = f"sm_{props.major}{props.minor}"
            l2_mb = round(getattr(props, "L2_cache_size", 0) / (1024**2), 1)
            bw, fallback_l2 = _lookup_gpu_bw_l2(props.name, tot)
            if l2_mb <= 0:
                l2_mb = fallback_l2
            used = 0.0
            free = tot
            if i < len(smi_gpus):
                used = smi_gpus[i].vram_used_gb
                free = smi_gpus[i].vram_free_gb
            else:
                try:
                    free_b, total_b = torch.cuda.mem_get_info(i)
                    free = free_b / (1024**3)
                    used = (total_b - free_b) / (1024**3)
                except Exception:
                    pass
            gpus.append(
                GPUInfo(
                    index=i,
                    name=props.name,
                    sm_arch=sm_arch,
                    vram_total_gb=round(tot, 2),
                    vram_used_gb=round(used, 2),
                    vram_free_gb=round(free, 2),
                    est_bandwidth_gbs=bw,
                    l2_cache_mb=l2_mb,
                    sm_count=int(getattr(props, "multi_processor_count", 0)),
                )
            )
    elif smi_gpus:
        gpus = smi_gpus

    wsl_avail, wsl_distros, wsl_default, wsl_cuda = _detect_wsl() if check_wsl else (False, [], None, False)

    return HardwareProfile(
        os_name=os_name,
        cpu_cores=cpu_cores,
        ram_total_gb=round(ram_total, 2),
        ram_available_gb=round(ram_avail, 2),
        ram_used_gb=round(ram_used, 2),
        gpus=gpus,
        wsl_available=wsl_avail,
        wsl_distros=wsl_distros,
        wsl_default_distro=wsl_default,
        wsl_cuda_available=wsl_cuda,
    )


@dataclass
class ModelCapacityEstimate:
    model_id: str
    display_name: str
    quant: str
    context_window: int
    backend: str
    weight_vram_gb: float
    kv_budget_gb: float
    kv_per_subagent_gb: float
    max_concurrent_subagents: int
    recommended_subagents: int
    est_tps_single: float
    est_tps_per_agent_rec: float
    est_tps_per_agent_max: float
    est_aggregate_tps_max: float
    reasoning_levels: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _kv_bytes_factor(kv_cache_dtype: str) -> float:
    dt = (kv_cache_dtype or "auto").lower()
    if "int4" in dt or "q4" in dt:
        return 0.5625  # 4-bit + G32 scale/zp
    if "fp8" in dt or "int8" in dt or "q8" in dt:
        return 1.0
    return 2.0  # FP16 / BF16


def compute_orchestrator_capacity(
    hw: HardwareProfile,
    loaded_models: List[Dict[str, Any]],
    vllm_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute exact per-model concurrent subagent counts, context, and tok/s from live hardware + config."""
    cfg = vllm_config or {}
    gpu_mem_util = float(cfg.get("gpu_memory_utilization", 0.88))
    kv_dtype = str(cfg.get("kv_cache_dtype", "fp8"))
    max_num_seqs = int(cfg.get("max_num_seqs", 64))
    prefix_caching = bool(cfg.get("enable_prefix_caching", True))

    primary = hw.gpus[0] if hw.gpus else None
    vram_total = primary.vram_total_gb if primary else 0.0
    bw_gbs = primary.est_bandwidth_gbs if primary else 50.0
    bw_scale = max(0.25, bw_gbs / 360.0)  # Calibrated to RTX 3060 = 360 GB/s

    kv_elem_bytes = _kv_bytes_factor(kv_dtype)
    # Prefix caching shares system prompt + workspace context (~25% effective KV savings across parallel subagents)
    prefix_factor = 0.78 if prefix_caching else 1.0

    estimates: List[ModelCapacityEstimate] = []
    total_max_subagents = 0

    for m in loaded_models:
        model_id = str(m.get("id", "unknown"))
        display_name = str(m.get("name", model_id))
        quant = str(m.get("quant", "W4A8"))
        ctx = int(m.get("context_window", 32768))
        backend = str(m.get("backend", "vllm"))
        weight_vram = float(m.get("vram_gb", 2.0))
        n_attn_layers = int(m.get("n_attn_layers", 24))
        n_kv_heads = int(m.get("n_kv_heads", 4))
        head_dim = int(m.get("head_dim", 128))
        base_b1_tps_3060 = float(m.get("base_b1_tps_3060", 120.0))
        reasoning_levels = list(m.get("reasoning", {}).get("levels", []))

        # Exact KV bytes per token: 2 (K+V) * attn_layers * kv_heads * head_dim * elem_bytes
        kv_bytes_per_tok = 2.0 * n_attn_layers * n_kv_heads * head_dim * kv_elem_bytes * prefix_factor
        kv_per_agent_gb = (ctx * kv_bytes_per_tok) / (1024.0**3)

        cuda_overhead_gb = 0.75 if vram_total <= 16.0 else 1.25
        usable_vram = max(0.0, vram_total * gpu_mem_util - cuda_overhead_gb)
        kv_budget_gb = max(0.0, usable_vram - weight_vram)

        if vram_total <= 0 or kv_per_agent_gb <= 0:
            max_sub = 1
        elif kv_budget_gb < kv_per_agent_gb * 0.5:
            # Tight fit — allow 1 serialized subagent if weights fit
            max_sub = 1 if usable_vram >= weight_vram * 0.85 else 0
        else:
            raw_slots = int(math.floor(kv_budget_gb / kv_per_agent_gb))
            max_sub = max(1, min(max_num_seqs, raw_slots))

        # Single-stream decode speed scaled by GPU memory bandwidth
        tps_single = round(base_b1_tps_3060 * bw_scale, 1)

        # Continuous-batching throughput model:
        # Weight reads are amortized across concurrent subagents, while KV reads scale linearly with batch size.
        def _est_per_agent(n: int) -> float:
            if n <= 1:
                return tps_single
            # Effective per-user slowdown from shared memory bandwidth + KV traffic
            kv_ratio = min(0.85, (kv_per_agent_gb / max(weight_vram, 0.5)) * 0.35)
            # Weight amortization gives sublinear latency growth: lat(n) ~ lat(1) * (1 + (n-1) * (0.14 + kv_ratio))
            lat_mult = 1.0 + (n - 1) * (0.14 + kv_ratio)
            return round(max(4.0, tps_single / lat_mult), 1)

        rec_sub = max(1, min(max_sub, max(2, int(round(max_sub * 0.6))))) if max_sub > 1 else max_sub
        tps_rec = _est_per_agent(rec_sub) if rec_sub > 0 else 0.0
        tps_max = _est_per_agent(max_sub) if max_sub > 0 else 0.0
        agg_max = round(tps_max * max_sub, 1) if max_sub > 0 else 0.0

        total_max_subagents = max(total_max_subagents, max_sub)
        estimates.append(
            ModelCapacityEstimate(
                model_id=model_id,
                display_name=display_name,
                quant=quant,
                context_window=ctx,
                backend=backend,
                weight_vram_gb=round(weight_vram, 2),
                kv_budget_gb=round(kv_budget_gb, 2),
                kv_per_subagent_gb=round(kv_per_agent_gb, 3),
                max_concurrent_subagents=max_sub,
                recommended_subagents=rec_sub,
                est_tps_single=tps_single,
                est_tps_per_agent_rec=tps_rec,
                est_tps_per_agent_max=tps_max,
                est_aggregate_tps_max=agg_max,
                reasoning_levels=reasoning_levels,
            )
        )

    return {
        "hardware_summary": (
            f"{primary.name} ({primary.vram_total_gb:.1f} GiB VRAM, {primary.est_bandwidth_gbs:.0f} GB/s, {primary.sm_arch})"
            if primary
            else f"CPU-only ({hw.cpu_cores} cores)"
        ),
        "ram_summary": f"{hw.ram_total_gb:.1f} GiB RAM ({hw.ram_available_gb:.1f} GiB free)",
        "gpu_memory_utilization": gpu_mem_util,
        "kv_cache_dtype": kv_dtype,
        "enable_prefix_caching": prefix_caching,
        "max_total_concurrent_subagents": total_max_subagents,
        "models": [e.to_dict() for e in estimates],
    }


def format_orchestrator_banner(
    hw: HardwareProfile,
    capacity: Dict[str, Any],
    vllm_endpoint: str,
) -> str:
    """Generate the automatic /orchestrator activation message posted in chat."""
    max_total = int(capacity.get("max_total_concurrent_subagents", 0))
    models = capacity.get("models", [])

    lines = [
        f"### Orchestrator Mode Enabled — `/goal` Loop Active",
        "",
        f"Orchestrator mode is enabled. Based on your detected hardware and active configuration, you can run up to **{max_total} concurrent subagents** at the same time.",
        "",
        f"- **Hardware:** `{capacity.get('hardware_summary')}` · `{capacity.get('ram_summary')}`",
        f"- **Serving Backend:** `vLLM` (`{vllm_endpoint}`) · KV dtype: `{capacity.get('kv_cache_dtype')}` · Prefix caching: `{'ON' if capacity.get('enable_prefix_caching') else 'OFF'}`",
        f"- **Autonomous `/goal` Mode:** **ENABLED** (the coordinator will decompose objectives into a DAG, spawn parallel subagents on the shared Message Board, and iterate until every acceptance criterion passes).",
        "",
    ]

    if models:
        lines.append("| Loaded Model | Quant | Context | Max Subagents | Recommended | Speed / Subagent (Rec → Max) | Aggregate Speed |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for m in models:
            ctx_k = f"{m['context_window'] // 1024}K" if m["context_window"] >= 1024 else str(m["context_window"])
            lines.append(
                f"| `{m['display_name']}` | `{m['quant']}` | `{ctx_k}` | **{m['max_concurrent_subagents']}** | {m['recommended_subagents']} | "
                f"`{m['est_tps_per_agent_rec']} → {m['est_tps_per_agent_max']} tok/s` | **`{m['est_aggregate_tps_max']} tok/s`** |"
            )
    else:
        lines.append("> No models are currently loaded. Open **Parameters** to load a model into VRAM/RAM or start vLLM.")

    lines.append("")
    lines.append("Send any engineering objective below to launch the Coordinator, spawn parallel subagents, and watch them collaborate live on the **Shared Message Board**.")
    return "\n".join(lines)
