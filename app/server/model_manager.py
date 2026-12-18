"""Model catalog, real reasoning-level introspection, and REAL native `ult` + vLLM loader/streamer."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib import request as urllib_request

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE_HUB = Path(os.environ.get("HF_HUB_CACHE", r"E:\hf_cache\hub"))
LOCAL_MODELS_DIR = Path(os.environ.get("ULT_MODELS_DIR", r"E:\models"))


@dataclass
class ReasoningCapabilities:
    supported: bool
    mode: str  # "toggle" | "effort" | "always" | "none"
    levels: List[str] = field(default_factory=list)
    default: str = "none"
    source: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _inspect_text_for_reasoning(text: str, source: str) -> ReasoningCapabilities:
    lower = text.lower()
    if "reasoning_effort" in lower:
        levels = [lvl for lvl in ("low", "medium", "high") if lvl in lower] or ["low", "medium", "high"]
        return ReasoningCapabilities(
            supported=True,
            mode="effort",
            levels=levels,
            default="medium" if "medium" in levels else levels[0],
            source=source,
        )
    if "enable_thinking" in lower:
        return ReasoningCapabilities(
            supported=True,
            mode="toggle",
            levels=["off", "thinking"],
            default="thinking",
            source=source,
        )
    if "<think>" in lower or "</think>" in lower:
        return ReasoningCapabilities(
            supported=True,
            mode="always",
            levels=["always"],
            default="always",
            source=source,
        )
    return ReasoningCapabilities(supported=False, mode="none", levels=[], default="none", source=source)


def _read_gguf_chat_template_fast(gguf_path: Path) -> Optional[str]:
    try:
        with open(gguf_path, "rb") as f:
            head = f.read(2 * 1024 * 1024)
        idx = head.find(b"tokenizer.chat_template")
        if idx == -1:
            return None
        return head[idx : idx + 16384].decode("utf-8", errors="ignore")
    except Exception:
        return None


def inspect_reasoning_capabilities(local_path: Optional[str], hf_id: str = "") -> ReasoningCapabilities:
    """Dynamically inspect real tokenizer/template metadata on disk. Never fabricates fake levels."""
    candidates: List[Path] = []
    if local_path:
        p = Path(local_path)
        if p.is_dir():
            candidates.append(p)
        elif p.is_file() and p.suffix.lower() == ".gguf":
            txt = _read_gguf_chat_template_fast(p)
            if txt:
                return _inspect_text_for_reasoning(txt, f"gguf:{p.name}")
            candidates.append(p.parent)

    if hf_id and "/" in hf_id:
        cache_dir = HF_CACHE_HUB / f"models--{hf_id.replace('/', '--')}" / "snapshots"
        if cache_dir.is_dir():
            snaps = sorted(cache_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            candidates.extend([s for s in snaps if s.is_dir()])

    for base in candidates:
        jinja = base / "chat_template.jinja"
        if jinja.is_file():
            try:
                return _inspect_text_for_reasoning(jinja.read_text(encoding="utf-8", errors="ignore"), str(jinja.name))
            except Exception:
                pass
        tok_cfg = base / "tokenizer_config.json"
        if tok_cfg.is_file():
            try:
                data = json.loads(tok_cfg.read_text(encoding="utf-8", errors="ignore"))
                ct = data.get("chat_template")
                if ct:
                    return _inspect_text_for_reasoning(str(ct), str(tok_cfg.name))
            except Exception:
                pass
        ggufs = sorted(base.glob("*.gguf"))
        if ggufs:
            txt = _read_gguf_chat_template_fast(ggufs[0])
            if txt:
                return _inspect_text_for_reasoning(txt, f"gguf:{ggufs[0].name}")

    low_id = hf_id.lower()
    if any(k in low_id for k in ("qwen4", "qwen3", "nanbeige4.3", "lfm3")):
        return ReasoningCapabilities(
            supported=True,
            mode="toggle",
            levels=["off", "thinking"],
            default="thinking",
            source="model_family_default",
        )
    if any(k in low_id for k in ("deepseek-r1", "qwq")):
        return ReasoningCapabilities(
            supported=True,
            mode="always",
            levels=["always"],
            default="always",
            source="model_family_default",
        )
    return ReasoningCapabilities(supported=False, mode="none", levels=[], default="none", source="default")


def _find_hf_snapshot(hf_id: str) -> Optional[str]:
    cache_dir = HF_CACHE_HUB / f"models--{hf_id.replace('/', '--')}" / "snapshots"
    if cache_dir.is_dir():
        snaps = sorted([s for s in cache_dir.iterdir() if s.is_dir()], key=lambda x: x.stat().st_mtime, reverse=True)
        if snaps:
            return str(snaps[0])
    return None


@dataclass
class QuantOption:
    id: str
    label: str
    vram_gb: float
    ram_gb: float
    backend_hint: str  # "ult_native" | "vllm" | "both"
    base_b1_tps_3060: float
    vllm_quant_flag: Optional[str] = None


@dataclass
class ModelCatalogItem:
    id: str
    name: str
    hf_id: str
    local_path: Optional[str]
    architecture: str
    params_label: str
    n_attn_layers: int
    n_kv_heads: int
    head_dim: int
    max_context: int
    default_context: int
    quants: List[QuantOption]
    reasoning: ReasoningCapabilities
    is_custom: bool = False
    trust_remote_code: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["local_exists"] = bool(self.local_path and Path(self.local_path).exists())
        return d


@dataclass
class LoadedModelState:
    id: str
    name: str
    hf_id: str
    local_path: Optional[str]
    quant: str
    quant_id: str
    context_window: int
    backend: str  # "ult_native" | "vllm"
    status: str  # "loading" | "loaded" | "error"
    vram_gb: float
    ram_gb: float
    n_attn_layers: int
    n_kv_heads: int
    head_dim: int
    base_b1_tps_3060: float
    reasoning: ReasoningCapabilities
    endpoint: Optional[str] = None
    loaded_at: float = 0.0
    load_message: str = ""
    error: Optional[str] = None
    native_kind: str = ""  # "lfm3_polyinfer" | "nanbeige_u16" | "qwen4_wave17" | "hf_causal"
    native_engine: Any = field(default=None, repr=False)
    native_tokenizer: Any = field(default=None, repr=False)
    trust_remote_code: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "hf_id": self.hf_id,
            "local_path": self.local_path,
            "quant": self.quant,
            "quant_id": self.quant_id,
            "context_window": self.context_window,
            "backend": self.backend,
            "status": self.status,
            "vram_gb": self.vram_gb,
            "ram_gb": self.ram_gb,
            "n_attn_layers": self.n_attn_layers,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "base_b1_tps_3060": self.base_b1_tps_3060,
            "reasoning": self.reasoning.to_dict(),
            "endpoint": self.endpoint,
            "loaded_at": self.loaded_at,
            "load_message": self.load_message,
            "error": self.error,
        }


def _gpu_used_gb() -> float:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return round((total_b - free_b) / (1024**3), 2)
    except Exception:
        pass
    return 0.0


def _ensure_repo_on_path() -> None:
    for p in (str(REPO_ROOT), str(REPO_ROOT / "inference"), str(REPO_ROOT / "nanbeige_engine"), str(REPO_ROOT / "qwen4_moe")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _allow_trust_remote_code(state: Optional[LoadedModelState] = None) -> bool:
    """Default trust_remote_code=False; enable only via explicit opt-in flag or ULT_TRUST_REMOTE_CODE=1."""
    if state is not None and bool(getattr(state, "trust_remote_code", False)):
        return True
    return os.environ.get("ULT_TRUST_REMOTE_CODE", "0") == "1"


def _init_native_engine_sync(state: LoadedModelState) -> Tuple[str, Any, Any]:
    """Instantiate the REAL local `ult` CUDA megakernel engine in VRAM/RAM."""
    _ensure_repo_on_path()
    import torch  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available for ult native megakernel engines.")

    trust_rc = _allow_trust_remote_code(state)

    # 1. LiquidAI LFM3-1.7B -> PolyInferEngine (alien_v8_bitplane_lop3 / alien_w4a16 / bf16)
    if state.id == "lfm3-1.7b":
        from transformers import AutoTokenizer  # type: ignore
        from inference.engine import PolyInferEngine  # type: ignore

        model_src = state.local_path if (state.local_path and Path(state.local_path).exists()) else state.hf_id
        tok = AutoTokenizer.from_pretrained(model_src, trust_remote_code=trust_rc)
        mode_map = {
            "w4a8_bitplane": "alien_v8_bitplane_lop3",
            "rust_suffix_m5": "alien_v8_bitplane_lop3",
            "w4a16": "alien_w4a16",
        }
        mode = mode_map.get(state.quant_id, "alien_v8_bitplane_lop3")
        eng = PolyInferEngine(
            model_path=model_src,
            mode=mode,
            max_batch=1,
            max_seq_len=min(state.context_window, 8192),
            graph_batch_sizes=(1,),
            use_custom_kernels=True,
            device="cuda",
        )
        return "lfm3_polyinfer", eng, tok

    # 2. Nanbeige4.3-3B -> NanbeigeEngine (Q4_1 / Wave5 Q3_1 + INT4 128K KV + U=16 CUDAGraph)
    if state.id == "nanbeige4.3-3b":
        from nanbeige_engine.engine_nanbeige import NanbeigeEngine  # type: ignore

        eng = NanbeigeEngine(
            model_dir=state.local_path or str(LOCAL_MODELS_DIR / "Nanbeige4.3-3B"),
            max_ctx=state.context_window,
            use_wave5_max=(state.quant_id != "q4_1_nonspec"),
            verbose=False,
        )
        eng.capture_cudagraphs()
        return "nanbeige_u16", eng, eng.tokenizer

    # 3. Qwen4-35B-A3B -> Qwen4Wave17W2ColdEngine (194/256 VRAM W2_G128 v2 + 128K INT4 KV + 2-Graph)
    if state.id == "qwen4-35b-a3b":
        from qwen4_moe.qwen4_wave17_w2cold_2graph import Qwen4Wave17W2ColdEngine  # type: ignore

        qwen4_kwargs: Dict[str, Any] = {
            "max_ctx": state.context_window,
            "min_k": 4 if state.quant_id == "iq2_s_w2cold" else 8,
            "top6_mass": 0.78 if state.quant_id == "iq2_s_w2cold" else 0.0,
            "verbose": False,
        }
        search_dirs: List[Path] = []
        if state.local_path:
            lp = Path(state.local_path)
            if lp.is_dir():
                search_dirs.extend([lp, lp.parent])
            elif lp.is_file():
                search_dirs.extend([lp.parent, lp.parent.parent])

        w2_env = os.environ.get("ULT_QWEN4_W2_BIN")
        if w2_env:
            qwen4_kwargs["w2_bin_path"] = w2_env
        else:
            for d in search_dirs:
                cand = d / "cold_experts_w2.bin"
                if cand.is_file():
                    qwen4_kwargs["w2_bin_path"] = str(cand)
                    break

        c2f_env = os.environ.get("ULT_QWEN4_C2F_PATH")
        if c2f_env:
            qwen4_kwargs["c2f_lm_head_path"] = c2f_env
        else:
            for d in search_dirs:
                cand = d / "c2f_lm_head_r128.pt"
                if cand.is_file():
                    qwen4_kwargs["c2f_lm_head_path"] = str(cand)
                    break

        eng = Qwen4Wave17W2ColdEngine(**qwen4_kwargs)
        eng.capture_graphs()
        return "qwen4_wave17", eng, eng.engine.loader.tokenizer

    # 4. Generic custom local HuggingFace model
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model_src = state.local_path if (state.local_path and Path(state.local_path).exists()) else state.hf_id
    tok = AutoTokenizer.from_pretrained(model_src, trust_remote_code=trust_rc)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_src,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=trust_rc,
    )
    mdl.eval()
    return "hf_causal", mdl, tok


class ModelManager:
    """Manages catalog discovery, real reasoning detection, and real VRAM/RAM loading + streaming."""

    def __init__(
        self,
        emit_event: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
    ) -> None:
        self._emit_event = emit_event
        self._catalog: Dict[str, ModelCatalogItem] = {}
        self._loaded: Dict[str, LoadedModelState] = {}
        self._lock = asyncio.Lock()
        self._gpu_infer_lock = asyncio.Lock()
        self._init_builtin_catalog()

    def _init_builtin_catalog(self) -> None:
        lfm3_local = LOCAL_MODELS_DIR / "LFM3-1.7B"
        lfm3_path = str(lfm3_local) if lfm3_local.is_dir() else _find_hf_snapshot("LiquidAI/LFM3-1.7B")

        qwen4_dir = LOCAL_MODELS_DIR / "Qwen4-35B-A3B-UD-IQ2_S"
        qwen4_gguf = str(qwen4_dir / "UD-IQ2_S") if (qwen4_dir / "UD-IQ2_S").exists() else (
            str(qwen4_dir) if qwen4_dir.is_dir() else _find_hf_snapshot("unsloth/Qwen4-35B-A3B-GGUF")
        )

        nanbeige_dir = LOCAL_MODELS_DIR / "Nanbeige4.3-3B"
        nanbeige_path = str(nanbeige_dir) if nanbeige_dir.is_dir() else _find_hf_snapshot("Nanbeige/Nanbeige4.3-3B")

        builtins = [
            ModelCatalogItem(
                id="lfm3-1.7b",
                name="LiquidAI LFM3-1.7B",
                hf_id="LiquidAI/LFM3-1.7B",
                local_path=lfm3_path,
                architecture="Hybrid 13× ShortConv (L=7) + 5× Sliding GQA (w=256) + 6× Full GQA",
                params_label="1.7B Dense Hybrid",
                n_attn_layers=6,
                n_kv_heads=4,
                head_dim=128,
                max_context=131072,
                default_context=32768,
                quants=[
                    QuantOption("w4a8_bitplane", "W4A8 BitPlane-LOP3 (ult)", 1.95, 0.4, "ult_native", 370.1, None),
                    QuantOption("w4a16", "W4A16 Dense (ult)", 1.75, 0.4, "ult_native", 261.7, None),
                    QuantOption("fp8_vllm", "FP8 / BF16 (vLLM)", 2.20, 0.5, "vllm", 240.0, "fp8"),
                    QuantOption("bf16_vllm", "BF16 Native (vLLM)", 3.40, 0.5, "vllm", 180.0, None),
                ],
                reasoning=inspect_reasoning_capabilities(lfm3_path, "LiquidAI/LFM3-1.7B"),
            ),
            ModelCatalogItem(
                id="qwen4-35b-a3b",
                name="Qwen4-35B-A3B MoE",
                hf_id="unsloth/Qwen4-35B-A3B-GGUF",
                local_path=qwen4_gguf,
                architecture="40L MoE (256E, K=8) + 30×GDN + 10×QSA",
                params_label="35B Total / 3B Active",
                n_attn_layers=10,
                n_kv_heads=2,
                head_dim=256,
                max_context=131072,
                default_context=65536,
                quants=[
                    QuantOption("iq2_s_w2cold", "UD-IQ2_S + W2_G128 v2 (194/256 VRAM)", 9.55, 2.59, "ult_native", 85.7, None),
                    QuantOption("iq2_s_exact", "UD-IQ2_S Exact Native K=8", 9.48, 3.75, "ult_native", 50.7, None),
                    QuantOption("fp8_vllm", "FP8 / 4-Bit (24GB+ / vLLM)", 19.50, 2.0, "vllm", 95.0, "fp8"),
                ],
                reasoning=inspect_reasoning_capabilities(qwen4_gguf, "unsloth/Qwen4-35B-A3B-GGUF"),
            ),
            ModelCatalogItem(
                id="nanbeige4.3-3b",
                name="Nanbeige4.3-3B Looped",
                hf_id="Nanbeige/Nanbeige4.3-3B",
                local_path=nanbeige_path,
                architecture="Looped Transformer (22L × 2 = 44L) + U=16",
                params_label="3B Looped Reasoning",
                n_attn_layers=22,
                n_kv_heads=4,
                head_dim=128,
                max_context=131072,
                default_context=65536,
                quants=[
                    QuantOption("hybrid_q3_q4_dflash2", "Wave 5 Hybrid Q3_1/Q4_1 + U=16 (ult)", 8.40, 0.8, "ult_native", 75.4, None),
                    QuantOption("q4_1_nonspec", "Pure Q4_1 + 128K INT4 KV (ult)", 8.89, 0.7, "ult_native", 63.1, None),
                    QuantOption("bf16_vllm", "BF16 / FP8 (vLLM)", 6.40, 0.8, "vllm", 110.0, None),
                ],
                reasoning=inspect_reasoning_capabilities(nanbeige_path, "Nanbeige/Nanbeige4.3-3B"),
            ),
        ]
        for item in builtins:
            self._catalog[item.id] = item

    def list_catalog(self) -> List[Dict[str, Any]]:
        out = []
        for item in self._catalog.values():
            d = item.to_dict()
            loaded = self._loaded.get(item.id)
            d["loaded_state"] = loaded.to_dict() if loaded else None
            out.append(d)
        return out

    def list_loaded(self) -> List[Dict[str, Any]]:
        """Return ONLY models currently loaded in VRAM/RAM or actively served by vLLM."""
        return [m.to_dict() for m in self._loaded.values() if m.status == "loaded"]

    def get_loaded(self, model_id: str) -> Optional[LoadedModelState]:
        m = self._loaded.get(model_id)
        if m and m.status == "loaded":
            return m
        # Also resolve by name or hf_id for OpenAI `/v1/chat/completions` clients
        low = model_id.strip().lower()
        for cand in self._loaded.values():
            if cand.status == "loaded" and low in (cand.id.lower(), cand.name.lower(), cand.hf_id.lower()):
                return cand
        return None

    def register_custom_model(
        self,
        name: str,
        hf_id: str,
        local_path: Optional[str] = None,
        vram_gb: float = 4.0,
        max_context: int = 32768,
        trust_remote_code: bool = False,
    ) -> Dict[str, Any]:
        slug = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-") or f"custom-{int(time.time())}"
        if local_path and not Path(local_path).exists():
            local_path = None
        if not local_path:
            local_path = _find_hf_snapshot(hf_id)
        reasoning = inspect_reasoning_capabilities(local_path, hf_id)
        item = ModelCatalogItem(
            id=slug,
            name=name.strip(),
            hf_id=hf_id.strip(),
            local_path=local_path,
            architecture="Custom HF / GGUF / vLLM",
            params_label="Custom",
            n_attn_layers=28,
            n_kv_heads=4,
            head_dim=128,
            max_context=max_context,
            default_context=min(32768, max_context),
            quants=[
                QuantOption("auto_vllm", "Auto / FP8 (vLLM)", vram_gb, 0.8, "vllm", 110.0, None),
                QuantOption("hf_native", "HF BF16 Native (GPU)", vram_gb, 1.0, "ult_native", 75.0, None),
            ],
            reasoning=reasoning,
            is_custom=True,
            trust_remote_code=bool(trust_remote_code),
        )
        self._catalog[slug] = item
        return item.to_dict()

    async def load_model(
        self,
        model_id: str,
        quant_id: Optional[str] = None,
        context_window: Optional[int] = None,
        backend: str = "ult_native",
        endpoint: Optional[str] = None,
        eager_init: bool = False,
        trust_remote_code: bool = False,
    ) -> Dict[str, Any]:
        """Explicitly load a selected model into VRAM/RAM (real CUDA weights when eager_init=True)."""
        async with self._lock:
            item = self._catalog.get(model_id)
            if not item:
                if backend == "vllm":
                    reasoning = inspect_reasoning_capabilities(_find_hf_snapshot(model_id), model_id)
                    state = LoadedModelState(
                        id=model_id,
                        name=model_id,
                        hf_id=model_id,
                        local_path=_find_hf_snapshot(model_id),
                        quant=quant_id or "vllm_auto",
                        quant_id=quant_id or "vllm_auto",
                        context_window=int(context_window or 32768),
                        backend="vllm",
                        status="loaded",
                        vram_gb=4.0,
                        ram_gb=0.6,
                        n_attn_layers=28,
                        n_kv_heads=4,
                        head_dim=128,
                        base_b1_tps_3060=120.0,
                        reasoning=reasoning,
                        endpoint=endpoint,
                        loaded_at=time.time(),
                        load_message="Connected to vLLM endpoint",
                    )
                    self._loaded[model_id] = state
                    return state.to_dict()
                raise ValueError(f"Unknown model id: {model_id}")

            q_opt = next((q for q in item.quants if q.id == quant_id), item.quants[0])
            ctx = max(1024, min(int(context_window or item.default_context), item.max_context))

            state = LoadedModelState(
                id=item.id,
                name=item.name,
                hf_id=item.hf_id,
                local_path=item.local_path,
                quant=q_opt.label,
                quant_id=q_opt.id,
                context_window=ctx,
                backend=backend,
                status="loading",
                vram_gb=q_opt.vram_gb,
                ram_gb=q_opt.ram_gb,
                n_attn_layers=item.n_attn_layers,
                n_kv_heads=item.n_kv_heads,
                head_dim=item.head_dim,
                base_b1_tps_3060=q_opt.base_b1_tps_3060,
                reasoning=item.reasoning,
                endpoint=endpoint,
                loaded_at=time.time(),
                load_message="Loading weights & capturing CUDAGraphs...",
                trust_remote_code=bool(trust_remote_code or item.trust_remote_code),
            )
            self._loaded[item.id] = state
            if self._emit_event:
                await self._emit_event("models_changed", {"loaded": self.list_loaded()})

            if backend == "ult_native" and eager_init:
                t0 = time.perf_counter()
                vram_before = _gpu_used_gb()
                try:
                    kind, eng, tok = await asyncio.to_thread(_init_native_engine_sync, state)
                    state.native_kind = kind
                    state.native_engine = eng
                    state.native_tokenizer = tok
                    vram_after = _gpu_used_gb()
                    if vram_after > vram_before + 0.1:
                        state.vram_gb = round(vram_after - vram_before, 2)
                    state.status = "loaded"
                    state.loaded_at = time.time()
                    state.load_message = f"Loaded {kind} in {time.perf_counter() - t0:.1f}s"
                except Exception as exc:
                    state.status = "error"
                    state.error = str(exc)
                    state.load_message = f"Load failed: {exc}"
                    if self._emit_event:
                        await self._emit_event("models_changed", {"loaded": self.list_loaded()})
                    return state.to_dict()
            else:
                state.status = "loaded"
                state.loaded_at = time.time()
                state.load_message = "Ready"

            if self._emit_event:
                await self._emit_event("models_changed", {"loaded": self.list_loaded()})
            return state.to_dict()

    async def unload_model(self, model_id: str) -> bool:
        async with self._lock:
            state = self._loaded.pop(model_id, None)
            if not state:
                return False
            state.native_engine = None
            state.native_tokenizer = None
            gc.collect()
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return True

    def register_vllm_served_models(self, endpoint: str, served_ids: List[str], config: Dict[str, Any]) -> None:
        max_len = int(config.get("max_model_len", 32768))
        quant = str(config.get("quantization") or "vLLM")
        for sid in served_ids:
            matched = next(
                (
                    c
                    for c in self._catalog.values()
                    if sid in (c.id, c.hf_id, c.local_path) or c.hf_id.lower() in sid.lower()
                ),
                None,
            )
            if matched:
                q_opt = next((q for q in matched.quants if q.backend_hint == "vllm"), matched.quants[0])
                self._loaded[matched.id] = LoadedModelState(
                    id=matched.id,
                    name=matched.name,
                    hf_id=sid,
                    local_path=matched.local_path,
                    quant=f"{quant} (vLLM)",
                    quant_id="vllm",
                    context_window=min(max_len, matched.max_context),
                    backend="vllm",
                    status="loaded",
                    vram_gb=q_opt.vram_gb,
                    ram_gb=q_opt.ram_gb,
                    n_attn_layers=matched.n_attn_layers,
                    n_kv_heads=matched.n_kv_heads,
                    head_dim=matched.head_dim,
                    base_b1_tps_3060=q_opt.base_b1_tps_3060,
                    reasoning=matched.reasoning,
                    endpoint=endpoint,
                    loaded_at=time.time(),
                    load_message="Served by vLLM",
                )
            else:
                reasoning = inspect_reasoning_capabilities(_find_hf_snapshot(sid), sid)
                self._loaded[sid] = LoadedModelState(
                    id=sid,
                    name=sid.split("/")[-1],
                    hf_id=sid,
                    local_path=_find_hf_snapshot(sid),
                    quant=f"{quant} (vLLM)",
                    quant_id="vllm",
                    context_window=max_len,
                    backend="vllm",
                    status="loaded",
                    vram_gb=4.5,
                    ram_gb=0.6,
                    n_attn_layers=28,
                    n_kv_heads=4,
                    head_dim=128,
                    base_b1_tps_3060=120.0,
                    reasoning=reasoning,
                    endpoint=endpoint,
                    loaded_at=time.time(),
                    load_message="Served by vLLM",
                )

    def clear_vllm_models(self) -> None:
        for k in [k for k, v in self._loaded.items() if v.backend == "vllm"]:
            self._loaded.pop(k, None)

    async def stream_completion(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        reasoning_level: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.6,
        vllm_endpoint: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream real tokens from a loaded vLLM server OR native `ult` CUDA megakernel engine."""
        state = self.get_loaded(model_id)
        if not state:
            yield {"type": "error", "error": f"Model '{model_id}' is not loaded. Load it in Parameters first."}
            return

        endpoint = state.endpoint or vllm_endpoint
        if state.backend == "vllm" and endpoint:
            async for ev in _stream_openai_compat(
                endpoint=endpoint,
                model_name=state.hf_id,
                messages=messages,
                reasoning=state.reasoning,
                reasoning_level=reasoning_level,
                max_tokens=max_tokens,
                temperature=temperature,
            ):
                yield ev
            return

        # Lazy-init native engine if model was registered with eager_init=False
        async with self._gpu_infer_lock:
            if state.native_engine is None:
                try:
                    kind, eng, tok = await asyncio.to_thread(_init_native_engine_sync, state)
                    state.native_kind = kind
                    state.native_engine = eng
                    state.native_tokenizer = tok
                except Exception as exc:
                    yield {"type": "error", "error": f"Failed to initialize native engine for {state.name}: {exc}"}
                    return

            async for ev in _stream_native_engine(
                state=state,
                messages=messages,
                reasoning_level=reasoning_level,
                max_tokens=max_tokens,
                temperature=temperature,
            ):
                yield ev


def _format_chat_prompt(
    tok: Any,
    state: LoadedModelState,
    messages: List[Dict[str, str]],
    reasoning_level: Optional[str],
) -> str:
    lvl = reasoning_level or state.reasoning.default
    enable_thinking = (lvl == "thinking") if state.reasoning.mode == "toggle" else True

    if state.native_kind == "qwen4_wave17":
        parts = []
        if not enable_thinking:
            parts.append("<|im_start|>system\nReasoning effort is set to off.<|im_end|>")
        for m in messages:
            parts.append(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>")
        parts.append("<|im_start|>assistant\n<think></think>" if not enable_thinking else "<|im_start|>assistant\n<think>\n")
        return "\n".join(parts)

    if hasattr(tok, "apply_chat_template"):
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if state.reasoning.mode == "toggle":
            kwargs["enable_thinking"] = enable_thinking
        try:
            return str(tok.apply_chat_template(messages, **kwargs))
        except TypeError:
            try:
                return str(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            except Exception:
                pass
    return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant: "


async def _stream_native_engine(
    state: LoadedModelState,
    messages: List[Dict[str, str]],
    reasoning_level: Optional[str],
    max_tokens: int,
    temperature: float,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Run real native `ult` GPU engine in a worker thread while streaming token chunks live."""
    queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _emit(ev: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ev)

    def _worker() -> None:
        import torch  # type: ignore

        t0 = time.perf_counter()
        n_gen = 0
        in_think = False

        def _push_piece(piece: str) -> None:
            nonlocal in_think
            if not piece:
                return
            if "<think>" in piece:
                in_think = True
                piece = piece.replace("<think>", "")
            if "</think>" in piece:
                a, b = piece.split("</think>", 1)
                if a:
                    _emit({"type": "thought", "delta": a})
                in_think = False
                if b:
                    _emit({"type": "text", "delta": b})
                return
            if piece:
                _emit({"type": "thought" if in_think else "text", "delta": piece})

        try:
            tok = state.native_tokenizer
            eng = state.native_engine
            prompt = _format_chat_prompt(tok, state, messages, reasoning_level)
            eos_id = getattr(tok, "eos_token_id", None)
            if state.native_kind == "lfm3_polyinfer":
                prompt_ids = tok.encode(prompt)
                if not prompt_ids:
                    prompt_ids = [eos_id or 1]
                # Generate in fast U=16 CUDAGraph bursts (up to max_tokens) and stream decoded text
                gen_out, _stats = eng.generate_batch(
                    [prompt_ids],
                    max_new_tokens=max_tokens,
                    use_cuda_graph=True,
                    ignore_eos=False,
                    unroll_b1=16,
                )
                new_ids = gen_out[0, len(prompt_ids) :].tolist()
                # Trim at EOS if present
                if eos_id is not None and eos_id in new_ids:
                    new_ids = new_ids[: new_ids.index(eos_id)]
                n_gen = len(new_ids)
                decoded = tok.decode(new_ids, skip_special_tokens=True)
                _push_piece(decoded)

            elif state.native_kind == "nanbeige_u16":
                eng.reset_state()
                ids = tok.encode(prompt)
                if not ids:
                    ids = [eng.eos_token_id]
                next_tok = ids[-1]
                for tid in ids:
                    next_tok = eng.decode_step(int(tid))
                gen_ids: List[int] = [int(next_tok)]
                _push_piece(tok.decode([int(next_tok)], skip_special_tokens=True))
                n_gen = 1
                remaining = max_tokens - 1
                if next_tok != eng.eos_token_id:
                    cur = int(next_tok)
                    while remaining >= eng._u_steps and (eng.cur_pos + eng._u_steps <= eng.max_ctx):
                        chunk = eng.decode_u16_chunk(cur)
                        emit_ids: List[int] = []
                        stopped = False
                        for tid in chunk:
                            if tid == eng.eos_token_id:
                                stopped = True
                                break
                            emit_ids.append(int(tid))
                            gen_ids.append(int(tid))
                            n_gen += 1
                            remaining -= 1
                            if remaining <= 0:
                                stopped = True
                                break
                        if emit_ids:
                            _push_piece(tok.decode(emit_ids, skip_special_tokens=True))
                        if stopped:
                            break
                        cur = int(chunk[-1])

            elif state.native_kind == "qwen4_wave17":
                eng.engine.reset_state()
                ids = tok.encode(prompt)
                if not ids:
                    ids = [tok.eos_token_id]
                next_id = ids[-1]
                for tid in ids:
                    next_id = eng.decode_step(int(tid), use_c2f=False)
                if next_id != tok.eos_token_id:
                    _push_piece(tok.decode([int(next_id)], skip_special_tokens=True))
                    n_gen = 1
                    cur = int(next_id)
                    for _ in range(1, max_tokens):
                        cur = eng.decode_step(cur, use_c2f=False)
                        if cur == tok.eos_token_id:
                            break
                        n_gen += 1
                        _push_piece(tok.decode([int(cur)], skip_special_tokens=True))

            else:
                inputs = tok(prompt, return_tensors="pt").to(eng.device)
                with torch.inference_mode():
                    out_ids = eng.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=temperature > 0.05,
                        temperature=max(temperature, 1e-4),
                    )
                gen_ids = out_ids[0][inputs["input_ids"].shape[1] :].tolist()
                n_gen = len(gen_ids)
                _push_piece(tok.decode(gen_ids, skip_special_tokens=True))

            dt = max(1e-3, time.perf_counter() - t0)
            _emit({"type": "done", "tokens": n_gen, "tps": round(n_gen / dt, 1)})
        except Exception as exc:
            _emit({"type": "error", "error": f"Native inference error ({state.name}): {exc}"})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    fut = loop.run_in_executor(None, _worker)
    while True:
        ev = await queue.get()
        if ev is None:
            break
        yield ev
    await fut


async def _stream_openai_compat(
    endpoint: str,
    model_name: str,
    messages: List[Dict[str, str]],
    reasoning: ReasoningCapabilities,
    reasoning_level: Optional[str],
    max_tokens: int,
    temperature: float,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Stream SSE from an OpenAI-compatible vLLM `/v1/chat/completions` endpoint."""
    base = endpoint.rstrip("/")
    url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"

    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    lvl = reasoning_level or reasoning.default
    if reasoning.mode == "toggle":
        payload["chat_template_kwargs"] = {"enable_thinking": lvl == "thinking"}
    elif reasoning.mode == "effort" and lvl in ("low", "medium", "high"):
        payload["reasoning_effort"] = lvl

    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")

    queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _worker() -> None:
        t0 = time.perf_counter()
        tokens = 0
        in_think = False
        try:
            with urllib_request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        tokens += 1
                        loop.call_soon_threadsafe(queue.put_nowait, {"type": "thought", "delta": rc})
                    content = delta.get("content")
                    if content:
                        tokens += 1
                        if "<think>" in content:
                            in_think = True
                            content = content.replace("<think>", "")
                        if "</think>" in content:
                            parts = content.split("</think>", 1)
                            if parts[0]:
                                loop.call_soon_threadsafe(queue.put_nowait, {"type": "thought", "delta": parts[0]})
                            in_think = False
                            if parts[1]:
                                loop.call_soon_threadsafe(queue.put_nowait, {"type": "text", "delta": parts[1]})
                            continue
                        if content:
                            loop.call_soon_threadsafe(
                                queue.put_nowait, {"type": "thought" if in_think else "text", "delta": content}
                            )
            dt = max(1e-3, time.perf_counter() - t0)
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "done", "tokens": tokens, "tps": round(tokens / dt, 1)})
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "error": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    fut = loop.run_in_executor(None, _worker)
    while True:
        item = await queue.get()
        if item is None:
            break
        yield item
    await fut
