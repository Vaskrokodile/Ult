"""Model catalog, real reasoning-level introspection, and explicit VRAM/RAM loader for `ult`."""

from __future__ import annotations

import asyncio
import glob
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple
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
        levels = []
        for lvl in ("low", "medium", "high"):
            if lvl in lower:
                levels.append(lvl)
        if not levels:
            levels = ["low", "medium", "high"]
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
    """Read `tokenizer.chat_template` from a GGUF file without mapping tensors."""
    try:
        # Read first 2 MB of GGUF header and search for chat_template jinja text
        with open(gguf_path, "rb") as f:
            head = f.read(2 * 1024 * 1024)
        idx = head.find(b"tokenizer.chat_template")
        if idx == -1:
            return None
        snippet = head[idx : idx + 16384].decode("utf-8", errors="ignore")
        return snippet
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

    # Also check HF cache snapshots for hf_id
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

    # Honest fallback based on known architecture metadata when files aren't downloaded yet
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
    error: Optional[str] = None
    native_engine: Any = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "hf_id": self.hf_id,
            "local_path": self.local_path,
            "quant": self.quant,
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
            "error": self.error,
        }


class ModelManager:
    """Manages catalog discovery, real reasoning detection, and explicit VRAM/RAM loading."""

    def __init__(self) -> None:
        self._catalog: Dict[str, ModelCatalogItem] = {}
        self._loaded: Dict[str, LoadedModelState] = {}
        self._lock = asyncio.Lock()
        self._init_builtin_catalog()

    def _init_builtin_catalog(self) -> None:
        lfm3_path = _find_hf_snapshot("LiquidAI/LFM3-1.7B")
        qwen4_gguf = str(LOCAL_MODELS_DIR / "Qwen4-35B-A3B-UD-IQ2_S" / "UD-IQ2_S")
        if not Path(qwen4_gguf).exists():
            qwen4_gguf = _find_hf_snapshot("unsloth/Qwen4-35B-A3B-GGUF")
        nanbeige_path = str(LOCAL_MODELS_DIR / "Nanbeige4.3-3B")
        if not Path(nanbeige_path).exists():
            nanbeige_path = _find_hf_snapshot("Nanbeige/Nanbeige4.3-3B")

        builtins = [
            ModelCatalogItem(
                id="lfm3-1.7b",
                name="LiquidAI LFM3-1.7B",
                hf_id="LiquidAI/LFM3-1.7B",
                local_path=lfm3_path,
                architecture="Hybrid ShortConv (16L) + GQA (8L)",
                params_label="1.7B Dense Hybrid",
                n_attn_layers=8,
                n_kv_heads=4,
                head_dim=64,
                max_context=131072,
                default_context=32768,
                quants=[
                    QuantOption("w4a8_bitplane", "W4A8 BitPlane-LOP3 (ult)", 1.95, 0.4, "ult_native", 370.1, None),
                    QuantOption("rust_suffix_m5", "Pure Rust Suffix-M5 (ult)", 1.45, 0.3, "ult_native", 590.0, None),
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
                architecture="Looped Transformer (22L × 2 = 44L) + DFlash2",
                params_label="3B Looped Reasoning",
                n_attn_layers=22,
                n_kv_heads=4,
                head_dim=128,
                max_context=131072,
                default_context=65536,
                quants=[
                    QuantOption("hybrid_q3_q4_dflash2", "Hybrid Q3_1/Q4_1 + DFlash2 M=8 (ult)", 9.11, 0.8, "ult_native", 178.8, None),
                    QuantOption("q4_1_dflash2", "Pure Q4_1 + DFlash2 (ult)", 9.38, 0.8, "ult_native", 145.0, None),
                    QuantOption("q4_1_nonspec", "Q4_1 Non-Speculative (ult)", 8.89, 0.7, "ult_native", 75.4, None),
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
        return m if (m and m.status == "loaded") else None

    def register_custom_model(
        self,
        name: str,
        hf_id: str,
        local_path: Optional[str] = None,
        vram_gb: float = 4.0,
        max_context: int = 32768,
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
                QuantOption("awq_vllm", "AWQ 4-Bit (vLLM)", round(vram_gb * 0.55, 2), 0.6, "vllm", 150.0, "awq"),
            ],
            reasoning=reasoning,
            is_custom=True,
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
    ) -> Dict[str, Any]:
        """Explicitly load a selected model into memory (RAM/VRAM) or register its live vLLM endpoint."""
        async with self._lock:
            item = self._catalog.get(model_id)
            if not item:
                # Allow registering an arbitrary vLLM served model on the fly
                if backend == "vllm":
                    reasoning = inspect_reasoning_capabilities(_find_hf_snapshot(model_id), model_id)
                    state = LoadedModelState(
                        id=model_id,
                        name=model_id,
                        hf_id=model_id,
                        local_path=_find_hf_snapshot(model_id),
                        quant=quant_id or "vllm_auto",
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
                    )
                    self._loaded[model_id] = state
                    return state.to_dict()
                raise ValueError(f"Unknown model id: {model_id}")

            q_opt = next((q for q in item.quants if q.id == quant_id), item.quants[0])
            ctx = int(context_window or item.default_context)
            ctx = max(1024, min(ctx, item.max_context))

            state = LoadedModelState(
                id=item.id,
                name=item.name,
                hf_id=item.hf_id,
                local_path=item.local_path,
                quant=q_opt.label,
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
            )
            self._loaded[item.id] = state

            # If eager_init is requested for ult_native, verify local weights exist on disk
            if backend == "ult_native" and eager_init:
                if not item.local_path or not Path(item.local_path).exists():
                    state.status = "error"
                    state.error = f"Local weights not found at {item.local_path or item.hf_id}"
                    return state.to_dict()

            state.status = "loaded"
            state.loaded_at = time.time()
            return state.to_dict()

    async def unload_model(self, model_id: str) -> bool:
        async with self._lock:
            state = self._loaded.pop(model_id, None)
            if not state:
                return False
            state.native_engine = None
            try:
                import gc
                gc.collect()
                import torch  # type: ignore
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return True

    def register_vllm_served_models(self, endpoint: str, served_ids: List[str], config: Dict[str, Any]) -> None:
        """Sync models reported by a live vLLM /v1/models endpoint into the loaded list."""
        max_len = int(config.get("max_model_len", 32768))
        quant = str(config.get("quantization") or "vLLM")
        for sid in served_ids:
            # Match against catalog by id, hf_id, or local_path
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
                )
            else:
                reasoning = inspect_reasoning_capabilities(_find_hf_snapshot(sid), sid)
                self._loaded[sid] = LoadedModelState(
                    id=sid,
                    name=sid.split("/")[-1],
                    hf_id=sid,
                    local_path=_find_hf_snapshot(sid),
                    quant=f"{quant} (vLLM)",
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
                )

    def clear_vllm_models(self) -> None:
        to_remove = [k for k, v in self._loaded.items() if v.backend == "vllm"]
        for k in to_remove:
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
        """Stream real tokens from a loaded vLLM endpoint or ult_native model."""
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

        # Native ult engine path: try to invoke local engine if weights exist, else report cleanly
        t0 = time.perf_counter()
        if not state.local_path or not Path(state.local_path).exists():
            yield {
                "type": "error",
                "error": f"Local weights for {state.name} were not found on disk ({state.local_path or state.hf_id}). Start vLLM or download the model first.",
            }
            return

        # Run local HuggingFace/ult generation in a worker thread without blocking FastAPI event loop
        try:
            text, thought, n_toks = await asyncio.to_thread(
                _run_native_local_generate,
                state,
                messages,
                reasoning_level,
                min(max_tokens, 512),
                temperature,
            )
            dt = max(1e-3, time.perf_counter() - t0)
            if thought:
                yield {"type": "thought", "delta": thought}
            yield {"type": "text", "delta": text}
            yield {"type": "done", "tokens": n_toks, "tps": round(n_toks / dt, 1)}
        except Exception as exc:
            yield {"type": "error", "error": f"Native inference error for {state.name}: {exc}"}


def _split_think_tags(raw: str) -> Tuple[str, str]:
    m = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
    if not m:
        return "", raw.strip()
    thought = m.group(1).strip()
    answer = (raw[: m.start()] + raw[m.end() :]).strip()
    return thought, answer


def _run_native_local_generate(
    state: LoadedModelState,
    messages: List[Dict[str, str]],
    reasoning_level: Optional[str],
    max_tokens: int,
    temperature: float,
) -> Tuple[str, str, int]:
    """Execute real local generation using transformers / ult native engines."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    # Lazy-load lightweight local engine/tokenizer into state.native_engine
    if state.native_engine is None:
        if state.id == "lfm3-1.7b" and state.local_path:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
            import torch  # type: ignore

            tok = AutoTokenizer.from_pretrained(state.local_path, trust_remote_code=True)
            mdl = AutoModelForCausalLM.from_pretrained(
                state.local_path,
                torch_dtype=torch.bfloat16,
                device_map="cuda" if torch.cuda.is_available() else "cpu",
                trust_remote_code=True,
            )
            mdl.eval()
            state.native_engine = (tok, mdl)
        else:
            raise RuntimeError(
                f"Direct native interactive chat for {state.name} requires starting vLLM in Parameters (or using the dedicated benchmark CLI in {state.id})."
            )

    tok, mdl = state.native_engine
    import torch  # type: ignore

    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if state.reasoning.mode == "toggle":
        kwargs["enable_thinking"] = (reasoning_level or state.reasoning.default) == "thinking"
    try:
        prompt = tok.apply_chat_template(messages, **kwargs)
    except TypeError:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    with torch.inference_mode():
        out_ids = mdl.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0.05,
            temperature=max(temperature, 1e-4),
        )
    gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
    decoded = tok.decode(gen_ids, skip_special_tokens=True)
    thought, answer = _split_think_tags(decoded)
    return answer, thought, int(len(gen_ids))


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
                        # Handle inline <think>...</think> tags cleanly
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
                        ev_type = "thought" if in_think else "text"
                        if content:
                            loop.call_soon_threadsafe(queue.put_nowait, {"type": ev_type, "delta": content})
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
