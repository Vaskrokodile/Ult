"""Unified FastAPI + WebSocket backend for `ult` (Localhost Dashboard, Desktop App & OpenAI API Gateway).

Serves:
- Hardware detection & orchestrator capacity calculator (`/api/hardware`, `/api/orchestrator/capacity`)
- Model catalog, real reasoning introspection & REAL native `ult` / vLLM loader (`/api/models/*`)
- Automatic vLLM installer & lifecycle manager (`/api/vllm/*`)
- OpenAI-compatible API Gateway (`/v1/models`, `/v1/chat/completions`, `/v1/completions`) with Bearer API Key auth & RPM rate limiting
- API Key Management (`/api/keys/*`)
- Real streaming chat + Full Agentic Coding Harness (`/ws/chat` with `agent_mode`)
- Rebuilt `/orchestrator` + `/goal` + Shared Message Board (`/api/orchestrator/*`, `/ws/orchestrator`)
- Sandboxed workspace git/fs/terminal + Kanban Board state (`/api/state`, `/api/tasks/*`, `/api/git/*`, `/api/harness/*`)
- Static SPA bundle (`app/dist/`) at `/` so `python app/server/ult_server.py` works out of the box!
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from server.api_keys import ApiKeyManager  # noqa: E402
from server.hardware import compute_orchestrator_capacity, detect_hardware  # noqa: E402
from server.model_manager import ModelManager  # noqa: E402
from server.orchestrator import OrchestratorEngine, OrchestratorTask  # noqa: E402
from server.vllm_manager import VllmManager  # noqa: E402


WORKSPACE_ROOT = Path(os.environ.get("ULT_WORKSPACE", str(REPO_ROOT))).resolve()
DIST_DIR = APP_DIR / "dist"
ALLOW_LAN_V1 = os.environ.get("ULT_ALLOW_LAN", "0") == "1"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _safe_ws_path(rel_path: str) -> Path:
    target = (WORKSPACE_ROOT / rel_path).resolve()
    if target != WORKSPACE_ROOT and WORKSPACE_ROOT not in target.parents:
        raise HTTPException(status_code=403, detail="Path traversal blocked")
    return target


class EventHub:
    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, event_type: str, data: Dict[str, Any]) -> None:
        payload = json.dumps({"type": event_type, "data": data})
        dead: List[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)


event_hub = EventHub()
orch_hub = EventHub()

STORE: Dict[str, Any] = {
    "tasks": [],
    "threads": [],
    "artifacts": [],
    "usage": {
        "total_turns": 0,
        "total_tokens": 0,
        "subagents_spawned": 0,
        "commits_created": 0,
    },
}


async def _broadcast_all(event_type: str, data: Dict[str, Any]) -> None:
    await event_hub.broadcast(event_type, data)
    await orch_hub.broadcast(event_type, data)


async def _sync_orchestrator_task_to_board(ot: OrchestratorTask) -> None:
    col_map = {
        "queued": "working",
        "working": "working",
        "in_review": "in_review",
        "needs_you": "needs_you",
        "done": "ready_to_merge",
        "failed": "needs_you",
    }
    tone_map = {
        "queued": "progress",
        "working": "progress",
        "in_review": "warning",
        "needs_you": "danger",
        "done": "success",
        "failed": "danger",
    }
    card = {
        "id": f"orch-{ot.id}",
        "project_id": "ult",
        "column": col_map.get(ot.status, "working"),
        "source": "subagent",
        "title": f"[{ot.handle}] {ot.title}",
        "description": ot.summary or ot.description,
        "branch": "ult-desktop",
        "subagent_id": ot.handle,
        "model": ot.model_id,
        "status_label": ot.status.upper(),
        "status_tone": tone_map.get(ot.status, "progress"),
        "created_at": ot.created_at,
        "updated_at": ot.updated_at,
    }
    existing = next((i for i, t in enumerate(STORE["tasks"]) if t["id"] == card["id"]), None)
    if existing is not None:
        STORE["tasks"][existing] = card
    else:
        STORE["tasks"].insert(0, card)
        STORE["usage"]["subagents_spawned"] += 1
    await event_hub.broadcast("state_sync", STORE)


api_key_manager = ApiKeyManager()
model_manager = ModelManager(emit_event=event_hub.broadcast)
vllm_manager = VllmManager(emit_event=event_hub.broadcast)
orchestrator = OrchestratorEngine(
    workspace_root=WORKSPACE_ROOT,
    model_manager=model_manager,
    broadcast=_broadcast_all,
    sync_board_task=_sync_orchestrator_task_to_board,
)

ALLOWED_ORIGINS = [
    "http://127.0.0.1:8765",
    "http://localhost:8765",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "tauri://localhost",
    "https://tauri.localhost",
]
_ALLOWED_ORIGINS_SET = frozenset(ALLOWED_ORIGINS)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "testclient", "localhost"})
_PROXY_HEADERS = ("x-forwarded-for", "cf-connecting-ip", "forwarded", "x-real-ip")

app = FastAPI(title="ult Local Inference, Harness & OpenAI Gateway", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-ULT-Token"],
)


def _is_allowed_origin(origin: Optional[str]) -> bool:
    if not origin:
        return True
    return origin.rstrip("/") in _ALLOWED_ORIGINS_SET


@app.middleware("http")
async def loopback_only_middleware(request: Request, call_next):
    """Enforce loopback-only & same-origin access on internal `/api/*` routes; `/v1/*` uses Bearer API key auth."""
    path = request.url.path
    if path.startswith("/api/"):
        origin = request.headers.get("origin")
        if not _is_allowed_origin(origin):
            return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)
        if path != "/api/health":
            host = request.client.host if request.client else ""
            if host not in _LOOPBACK_HOSTS:
                return JSONResponse({"detail": "Loopback access only"}, status_code=403)
            for hdr in _PROXY_HEADERS:
                if hdr in request.headers:
                    return JSONResponse({"detail": "Proxied access forbidden"}, status_code=403)
    elif path.startswith("/v1/") and not ALLOW_LAN_V1:
        host = request.client.host if request.client else ""
        if host not in _LOOPBACK_HOSTS:
            return JSONResponse(
                {"error": {"message": "Loopback access only (set ULT_ALLOW_LAN=1 to expose /v1 on LAN)", "type": "access_denied"}},
                status_code=403,
            )
    return await call_next(request)


# ---- Pydantic Request Models ----


class LoadModelReq(BaseModel):
    model_id: str
    quant_id: Optional[str] = None
    context_window: Optional[int] = Field(default=None, ge=1024, le=262144)
    backend: str = "ult_native"
    endpoint: Optional[str] = None
    eager_init: bool = False
    trust_remote_code: bool = False


class CustomModelReq(BaseModel):
    name: str
    hf_id: str
    local_path: Optional[str] = None
    vram_gb: float = 4.0
    max_context: int = 32768
    trust_remote_code: bool = False


class VllmConfigPatch(BaseModel):
    enabled: Optional[bool] = None
    mode: Optional[str] = None
    endpoint: Optional[str] = None
    port: Optional[int] = None
    model: Optional[str] = None
    quantization: Optional[str] = None
    max_model_len: Optional[int] = None
    gpu_memory_utilization: Optional[float] = None
    kv_cache_dtype: Optional[str] = None
    enable_prefix_caching: Optional[bool] = None
    max_num_seqs: Optional[int] = None
    wsl_distro: Optional[str] = None
    extra_args: Optional[str] = None


class CreateApiKeyReq(BaseModel):
    name: str = "External Harness"
    allowed_models: List[str] = Field(default_factory=list)
    rate_limit_rpm: int = Field(default=60, ge=1, le=10000)


class ApiKeySettingsReq(BaseModel):
    require_auth: bool


class OrchestratorRunReq(BaseModel):
    goal: str
    coordinator_model_id: Optional[str] = None
    max_rounds: int = 6


class OrchestratorMessageReq(BaseModel):
    content: str
    channel: str = "#all"
    mentions: List[str] = Field(default_factory=list)


class TaskCreateReq(BaseModel):
    title: str
    description: str = ""
    branch: str = "ult-desktop"
    column: str = "working"
    model: str = ""


class TaskMoveReq(BaseModel):
    column: str


class TerminalReq(BaseModel):
    command: str


# ---- Core Health & Hardware ----


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {"ok": True, "service": "ult", "workspace": str(WORKSPACE_ROOT)}


@app.get("/api/hardware")
async def get_hardware() -> Dict[str, Any]:
    hw = await asyncio.to_thread(detect_hardware, True)
    return hw.to_dict()


# ---- Models & Real Reasoning Levels ----


@app.get("/api/models/catalog")
async def get_model_catalog() -> Dict[str, Any]:
    return {"models": model_manager.list_catalog()}


@app.get("/api/models/loaded")
async def get_loaded_models() -> Dict[str, Any]:
    return {"models": model_manager.list_loaded()}


@app.post("/api/models/custom")
async def add_custom_model(req: CustomModelReq) -> Dict[str, Any]:
    item = model_manager.register_custom_model(
        name=req.name,
        hf_id=req.hf_id,
        local_path=req.local_path,
        vram_gb=req.vram_gb,
        max_context=req.max_context,
        trust_remote_code=req.trust_remote_code,
    )
    return {"ok": True, "model": item}


@app.post("/api/models/load")
async def load_model(req: LoadModelReq) -> Dict[str, Any]:
    try:
        state = await model_manager.load_model(
            model_id=req.model_id,
            quant_id=req.quant_id,
            context_window=req.context_window,
            backend=req.backend,
            endpoint=req.endpoint,
            eager_init=req.eager_init,
            trust_remote_code=req.trust_remote_code,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if state.get("status") == "error":
        return JSONResponse({"ok": False, "error": state.get("error"), "model": state}, status_code=500)
    await event_hub.broadcast("models_changed", {"loaded": model_manager.list_loaded()})
    return {"ok": True, "model": state}


@app.post("/api/models/{model_id}/unload")
async def unload_model(model_id: str) -> Dict[str, Any]:
    removed = await model_manager.unload_model(model_id)
    await event_hub.broadcast("models_changed", {"loaded": model_manager.list_loaded()})
    return {"ok": removed}


# ---- API Key Management (Loopback Only) ----


@app.get("/api/keys")
async def list_api_keys(request: Request) -> Dict[str, Any]:
    port = int(os.environ.get("ULT_PORT", "8765"))
    base_url = f"http://127.0.0.1:{port}/v1"
    return {
        "ok": True,
        "base_url": base_url,
        "require_auth": api_key_manager.require_auth,
        "allow_lan": ALLOW_LAN_V1,
        "loaded_models": [m["id"] for m in model_manager.list_loaded()],
        "keys": api_key_manager.list_keys(),
    }


@app.post("/api/keys")
async def create_api_key(req: CreateApiKeyReq) -> Dict[str, Any]:
    raw_key, record = api_key_manager.create_key(
        name=req.name,
        allowed_models=req.allowed_models,
        rate_limit_rpm=req.rate_limit_rpm,
    )
    return {"ok": True, "api_key": raw_key, "record": record}


@app.post("/api/keys/{key_id}/revoke")
async def revoke_api_key(key_id: str) -> Dict[str, Any]:
    ok = api_key_manager.revoke_key(key_id)
    if not ok:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"ok": True}


@app.delete("/api/keys/{key_id}")
async def delete_api_key(key_id: str) -> Dict[str, Any]:
    ok = api_key_manager.delete_key(key_id)
    if not ok:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"ok": True}


@app.post("/api/keys/settings")
async def update_api_key_settings(req: ApiKeySettingsReq) -> Dict[str, Any]:
    val = api_key_manager.set_require_auth(req.require_auth)
    return {"ok": True, "require_auth": val}


# ---- OpenAI-Compatible API Gateway (`/v1/*`) ----


def _openai_error(status_code: int, message: str, err_type: str = "invalid_request_error") -> JSONResponse:
    headers = {"Retry-After": "60"} if status_code == 429 else {}
    return JSONResponse(
        {"error": {"message": message, "type": err_type, "code": status_code}},
        status_code=status_code,
        headers=headers,
    )


@app.get("/v1/models")
async def openai_list_models(request: Request):
    ok, code, err, rec = api_key_manager.authenticate(request.headers.get("authorization"))
    if not ok:
        return _openai_error(code, err, "authentication_error" if code == 401 else "rate_limit_error")

    loaded = model_manager.list_loaded()
    if rec and rec.allowed_models:
        loaded = [m for m in loaded if m["id"] in rec.allowed_models or m["hf_id"] in rec.allowed_models]

    return {
        "object": "list",
        "data": [
            {
                "id": m["id"],
                "object": "model",
                "created": int(m.get("loaded_at") or time.time()),
                "owned_by": "ult",
                "root": m["hf_id"],
                "context_window": m["context_window"],
                "reasoning": m["reasoning"],
            }
            for m in loaded
        ],
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _openai_error(400, "Invalid JSON request body.")

    req_model = str(body.get("model") or "").strip()
    if not req_model:
        return _openai_error(400, "Field 'model' is required.")

    state = model_manager.get_loaded(req_model)
    resolved_id = state.id if state else req_model

    ok, code, err, _rec = api_key_manager.authenticate(
        request.headers.get("authorization"),
        requested_model=resolved_id,
    )
    if not ok:
        return _openai_error(code, err, "authentication_error" if code == 401 else "permission_error")

    if not state:
        return _openai_error(
            404,
            f"Model '{req_model}' is not currently loaded in ult. Load it in Parameters first.",
            "model_not_found",
        )

    raw_messages = body.get("messages") or []
    messages: List[Dict[str, str]] = []
    for m in raw_messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        messages.append({"role": role, "content": str(content)})

    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
    temperature = float(body.get("temperature", 0.6))
    stream = bool(body.get("stream", False))

    # Extract real reasoning preference from OpenAI `reasoning_effort` or `chat_template_kwargs.enable_thinking`
    reasoning_level: Optional[str] = None
    if "reasoning_effort" in body and body["reasoning_effort"]:
        reasoning_level = str(body["reasoning_effort"])
    elif isinstance(body.get("chat_template_kwargs"), dict) and "enable_thinking" in body["chat_template_kwargs"]:
        reasoning_level = "thinking" if body["chat_template_kwargs"]["enable_thinking"] else "off"

    endpoint = (
        vllm_manager.config.endpoint
        if vllm_manager.config.mode == "external"
        else f"http://127.0.0.1:{vllm_manager.config.port}"
    )
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())

    if stream:
        async def _sse_gen() -> AsyncGenerator[str, None]:
            STORE["usage"]["total_turns"] += 1
            first = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": state.id,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first)}\n\n"
            async for ev in model_manager.stream_completion(
                model_id=state.id,
                messages=messages,
                reasoning_level=reasoning_level,
                max_tokens=max_tokens,
                temperature=temperature,
                vllm_endpoint=endpoint,
            ):
                et = ev.get("type")
                if et == "thought":
                    chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.id,
                        "choices": [{"index": 0, "delta": {"reasoning_content": ev.get("delta", "")}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                elif et == "text":
                    chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.id,
                        "choices": [{"index": 0, "delta": {"content": ev.get("delta", "")}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                elif et == "done":
                    STORE["usage"]["total_tokens"] += int(ev.get("tokens", 0))
                    end_chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(end_chunk)}\n\n"
                elif et == "error":
                    err_chunk = {"error": {"message": ev.get("error", "Inference error"), "type": "server_error"}}
                    yield f"data: {json.dumps(err_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    # Non-streaming completion
    STORE["usage"]["total_turns"] += 1
    thoughts: List[str] = []
    texts: List[str] = []
    comp_tokens = 0
    async for ev in model_manager.stream_completion(
        model_id=state.id,
        messages=messages,
        reasoning_level=reasoning_level,
        max_tokens=max_tokens,
        temperature=temperature,
        vllm_endpoint=endpoint,
    ):
        if ev.get("type") == "thought":
            thoughts.append(str(ev.get("delta", "")))
        elif ev.get("type") == "text":
            texts.append(str(ev.get("delta", "")))
        elif ev.get("type") == "done":
            comp_tokens = int(ev.get("tokens", 0))
            STORE["usage"]["total_tokens"] += comp_tokens
        elif ev.get("type") == "error":
            return _openai_error(500, str(ev.get("error", "Inference error")), "server_error")

    msg_obj: Dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
    if thoughts:
        msg_obj["reasoning_content"] = "".join(thoughts)
    prompt_toks = max(1, sum(len(m["content"].split()) for m in messages))
    return {
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": state.id,
        "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_tokens,
            "total_tokens": prompt_toks + comp_tokens,
        },
    }


@app.post("/v1/completions")
async def openai_legacy_completions(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _openai_error(400, "Invalid JSON request body.")
    req_model = str(body.get("model") or "").strip()
    state = model_manager.get_loaded(req_model)
    ok, code, err, _rec = api_key_manager.authenticate(
        request.headers.get("authorization"),
        requested_model=state.id if state else req_model,
    )
    if not ok:
        return _openai_error(code, err, "authentication_error" if code == 401 else "permission_error")
    if not state:
        return _openai_error(404, f"Model '{req_model}' is not loaded.", "model_not_found")

    prompt = str(body.get("prompt") or "")
    max_tokens = int(body.get("max_tokens") or 512)
    temperature = float(body.get("temperature", 0.6))
    endpoint = (
        vllm_manager.config.endpoint
        if vllm_manager.config.mode == "external"
        else f"http://127.0.0.1:{vllm_manager.config.port}"
    )
    texts: List[str] = []
    comp_tokens = 0
    async for ev in model_manager.stream_completion(
        model_id=state.id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        vllm_endpoint=endpoint,
    ):
        if ev.get("type") == "text":
            texts.append(str(ev.get("delta", "")))
        elif ev.get("type") == "done":
            comp_tokens = int(ev.get("tokens", 0))
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:16]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": state.id,
        "choices": [{"text": "".join(texts), "index": 0, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": max(1, len(prompt.split())), "completion_tokens": comp_tokens, "total_tokens": max(1, len(prompt.split())) + comp_tokens},
    }


# ---- Automatic vLLM Setup & Lifecycle ----


@app.get("/api/vllm/status")
async def vllm_status() -> Dict[str, Any]:
    hw = await asyncio.to_thread(detect_hardware, True)
    status = await vllm_manager.get_status(hw)
    if status.get("healthy") and status.get("served_models"):
        model_manager.register_vllm_served_models(
            status["endpoint"], status["served_models"], status["config"]
        )
    return status


@app.post("/api/vllm/config")
async def vllm_update_config(patch: VllmConfigPatch) -> Dict[str, Any]:
    cfg = vllm_manager.update_config(patch.model_dump(exclude_none=True))
    return {"ok": True, "config": cfg}


@app.post("/api/vllm/setup")
async def vllm_setup() -> Dict[str, Any]:
    hw = await asyncio.to_thread(detect_hardware, True)
    return await vllm_manager.start_auto_setup(hw)


@app.post("/api/vllm/start")
async def vllm_start(patch: Optional[VllmConfigPatch] = None) -> Dict[str, Any]:
    hw = await asyncio.to_thread(detect_hardware, True)
    res = await vllm_manager.start_server(patch.model_dump(exclude_none=True) if patch else None, hw=hw)
    if res.get("ok") and res.get("served_models"):
        model_manager.register_vllm_served_models(
            res["endpoint"], res["served_models"], vllm_manager.config.to_dict()
        )
        await event_hub.broadcast("models_changed", {"loaded": model_manager.list_loaded()})
    return res


@app.post("/api/vllm/stop")
async def vllm_stop() -> Dict[str, Any]:
    res = await vllm_manager.stop_server()
    model_manager.clear_vllm_models()
    await event_hub.broadcast("models_changed", {"loaded": model_manager.list_loaded()})
    return res


# ---- Rebuilt Orchestrator & Capacity ----


@app.get("/api/orchestrator/status")
async def orch_status() -> Dict[str, Any]:
    return orchestrator.get_status()


@app.get("/api/orchestrator/capacity")
async def orch_capacity() -> Dict[str, Any]:
    hw = await asyncio.to_thread(detect_hardware, True)
    loaded = model_manager.list_loaded()
    preview_models = loaded if loaded else [
        {
            "id": c["id"],
            "name": c["name"],
            "quant": c["quants"][0]["label"],
            "context_window": c["default_context"],
            "backend": "vllm",
            "vram_gb": c["quants"][0]["vram_gb"],
            "n_attn_layers": c["n_attn_layers"],
            "n_kv_heads": c["n_kv_heads"],
            "head_dim": c["head_dim"],
            "base_b1_tps_3060": c["quants"][0]["base_b1_tps_3060"],
            "reasoning": c["reasoning"],
        }
        for c in model_manager.list_catalog()
    ]
    cap = compute_orchestrator_capacity(hw, preview_models, vllm_manager.config.to_dict())
    cap["is_preview"] = len(loaded) == 0
    return cap


@app.post("/api/orchestrator/enable")
async def orch_enable() -> Dict[str, Any]:
    hw = await asyncio.to_thread(detect_hardware, True)
    vst = await vllm_manager.get_status(hw)
    if vst.get("healthy") and vst.get("served_models"):
        model_manager.register_vllm_served_models(vst["endpoint"], vst["served_models"], vst["config"])
    return await orchestrator.enable(hw, vst)


@app.post("/api/orchestrator/disable")
async def orch_disable() -> Dict[str, Any]:
    return await orchestrator.disable()


@app.post("/api/orchestrator/run")
async def orch_run(req: OrchestratorRunReq) -> Dict[str, Any]:
    return await orchestrator.start_goal_session(
        goal_prompt=req.goal,
        coordinator_model_id=req.coordinator_model_id,
        max_rounds=req.max_rounds,
    )


@app.post("/api/orchestrator/stop")
async def orch_stop() -> Dict[str, Any]:
    return await orchestrator.stop_session()


@app.post("/api/orchestrator/message")
async def orch_message(req: OrchestratorMessageReq) -> Dict[str, Any]:
    return await orchestrator.post_human_message(
        content=req.content,
        channel=req.channel,
        mentions=req.mentions,
    )


# ---- Board State, Threads, Git & Sandboxed Workspace ----


@app.get("/api/state")
async def get_state() -> Dict[str, Any]:
    return {**STORE, "orchestrator": orchestrator.get_status()}


@app.post("/api/tasks")
async def create_task(req: TaskCreateReq) -> Dict[str, Any]:
    card = {
        "id": f"task-{uuid.uuid4().hex[:8]}",
        "project_id": "ult",
        "column": req.column,
        "source": "manual",
        "title": req.title,
        "description": req.description,
        "branch": req.branch,
        "model": req.model,
        "status_label": "OPEN",
        "status_tone": "progress",
        "created_at": _now_ms(),
        "updated_at": _now_ms(),
    }
    STORE["tasks"].insert(0, card)
    await event_hub.broadcast("state_sync", STORE)
    return {"ok": True, "task": card}


@app.post("/api/tasks/{task_id}/move")
async def move_task(task_id: str, req: TaskMoveReq) -> Dict[str, Any]:
    for t in STORE["tasks"]:
        if t["id"] == task_id:
            t["column"] = req.column
            t["updated_at"] = _now_ms()
            await event_hub.broadcast("state_sync", STORE)
            return {"ok": True, "task": t}
    raise HTTPException(status_code=404, detail="Task not found")


@app.post("/api/tasks/{task_id}/delete")
async def delete_task(task_id: str) -> Dict[str, Any]:
    STORE["tasks"] = [t for t in STORE["tasks"] if t["id"] != task_id]
    await event_hub.broadcast("state_sync", STORE)
    return {"ok": True}


@app.post("/api/threads/save")
async def save_thread(payload: Dict[str, Any]) -> Dict[str, Any]:
    tid = str(payload.get("id") or f"th-{uuid.uuid4().hex[:8]}")
    payload["id"] = tid
    payload["updated_at"] = _now_ms()
    idx = next((i for i, t in enumerate(STORE["threads"]) if t["id"] == tid), None)
    if idx is not None:
        STORE["threads"][idx] = payload
    else:
        STORE["threads"].insert(0, payload)
    return {"ok": True, "thread": payload}


@app.get("/api/git/status")
async def git_status() -> Dict[str, Any]:
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(WORKSPACE_ROOT),
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        short = subprocess.check_output(
            ["git", "status", "--short"],
            cwd=str(WORKSPACE_ROOT),
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        return {
            "ok": True,
            "cwd": str(WORKSPACE_ROOT),
            "repo": WORKSPACE_ROOT.name,
            "branch": branch,
            "dirty_count": len(short),
            "files": short[:50],
        }
    except Exception:
        return {"ok": False, "cwd": str(WORKSPACE_ROOT), "repo": WORKSPACE_ROOT.name, "branch": "main", "dirty_count": 0, "files": []}


@app.get("/api/harness/fs/list")
async def fs_list(path: str = ".") -> Dict[str, Any]:
    target = _safe_ws_path(path)
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="Not a directory")
    items = []
    for p in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        if p.name in (".git", "node_modules", "target", "__pycache__"):
            continue
        items.append({"name": p.name, "is_dir": p.is_dir(), "path": str(p.relative_to(WORKSPACE_ROOT)).replace("\\", "/")})
    return {"ok": True, "path": path, "entries": items[:200]}


@app.get("/api/harness/fs/read")
async def fs_read(path: str) -> Dict[str, Any]:
    target = _safe_ws_path(path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    content = target.read_text(encoding="utf-8", errors="replace")[:50000]
    return {"ok": True, "path": path, "content": content}


@app.post("/api/harness/terminal")
async def run_terminal(req: TerminalReq) -> Dict[str, Any]:
    if os.environ.get("ULT_ALLOW_TERMINAL", "0") != "1":
        raise HTTPException(
            status_code=403,
            detail="Terminal execution is disabled (set ULT_ALLOW_TERMINAL=1 to enable)",
        )
    return orchestrator._exec_workspace_tool("run_command", {"command": req.command})


# ---- WebSockets: Events, Orchestrator, and Agentic Streaming Chat ----


_AGENT_HARNESS_SYSTEM = (
    "You are a local autonomous coding agent running inside the `ult` harness.\n"
    "To inspect or edit the workspace, output a fenced ```tool JSON block:\n"
    "```tool\n"
    '{"tool": "list_files|read_file|search_code|write_file|edit_file|run_command", ...args}\n'
    "```\n"
    "Only emit a ```tool block when you actually need to inspect/modify files or run commands; otherwise answer directly."
)


def _extract_tool_block(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"```tool\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(1))
        if isinstance(parsed, dict) and "tool" in parsed:
            return parsed
    except Exception:
        pass
    return None


async def _enforce_ws_security(ws: WebSocket) -> bool:
    """Validate loopback client, reject proxy headers, and enforce loopback Origin allowlist."""
    host = ws.client.host if ws.client else ""
    if host not in _LOOPBACK_HOSTS:
        await ws.close(code=1008, reason="Loopback access only")
        return False
    for hdr in _PROXY_HEADERS:
        if hdr in ws.headers:
            await ws.close(code=1008, reason="Proxied access forbidden")
            return False
    origin = ws.headers.get("origin")
    if not _is_allowed_origin(origin):
        await ws.close(code=1008, reason="Cross-origin WebSocket blocked")
        return False
    return True


@app.websocket("/ws/events")
async def ws_events(ws: WebSocket) -> None:
    if not await _enforce_ws_security(ws):
        return
    await event_hub.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        event_hub.disconnect(ws)


@app.websocket("/ws/orchestrator")
async def ws_orchestrator(ws: WebSocket) -> None:
    if not await _enforce_ws_security(ws):
        return
    await orch_hub.connect(ws)
    try:
        await ws.send_text(json.dumps({"type": "orchestrator_state", "data": orchestrator.get_status()}))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        orch_hub.disconnect(ws)


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket) -> None:
    if not await _enforce_ws_security(ws):
        return
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_text()
            req = json.loads(raw)
            model_id = str(req.get("model_id", ""))
            messages = list(req.get("messages") or [])
            reasoning_level = req.get("reasoning_level")
            max_tokens = int(req.get("max_tokens", 1024))
            temperature = float(req.get("temperature", 0.6))
            agent_mode = bool(req.get("agent_mode", False))

            if agent_mode:
                messages = [{"role": "system", "content": _AGENT_HARNESS_SYSTEM}] + messages

            STORE["usage"]["total_turns"] += 1
            endpoint = (
                vllm_manager.config.endpoint
                if vllm_manager.config.mode == "external"
                else f"http://127.0.0.1:{vllm_manager.config.port}"
            )

            max_steps = 4 if agent_mode else 1
            total_tokens = 0
            last_tps = 0.0

            for step in range(max_steps):
                step_text: List[str] = []
                had_error = False
                async for ev in model_manager.stream_completion(
                    model_id=model_id,
                    messages=messages,
                    reasoning_level=reasoning_level,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    vllm_endpoint=endpoint,
                ):
                    et = ev.get("type")
                    if et == "text":
                        step_text.append(str(ev.get("delta", "")))
                        await ws.send_text(json.dumps(ev))
                    elif et == "thought":
                        await ws.send_text(json.dumps(ev))
                    elif et == "done":
                        total_tokens += int(ev.get("tokens", 0))
                        last_tps = float(ev.get("tps", 0.0))
                        STORE["usage"]["total_tokens"] += int(ev.get("tokens", 0))
                    elif et == "error":
                        had_error = True
                        await ws.send_text(json.dumps(ev))
                        break

                if had_error:
                    break

                full_reply = "".join(step_text)
                tool_req = _extract_tool_block(full_reply) if agent_mode else None
                if not tool_req or step == max_steps - 1:
                    await ws.send_text(json.dumps({"type": "done", "tokens": total_tokens, "tps": last_tps}))
                    break

                tname = str(tool_req.get("tool", ""))
                res = orchestrator._exec_workspace_tool(tname, tool_req)
                tc_ev = {
                    "type": "tool_call",
                    "tool": tname,
                    "args": {k: v for k, v in tool_req.items() if k != "tool"},
                    "ok": bool(res.get("ok", False)),
                    "result": json.dumps(res)[:2000],
                }
                await ws.send_text(json.dumps(tc_ev))
                messages.append({"role": "assistant", "content": full_reply})
                messages.append({"role": "user", "content": f"Tool `{tname}` result:\n{json.dumps(res)[:3000]}"})
    except WebSocketDisconnect:
        pass


# ---- Static SPA Mounting (app/dist/) ----

@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    if full_path.startswith(("api/", "ws/", "v1/")):
        raise HTTPException(status_code=404, detail="Not found")
    if DIST_DIR.is_dir():
        candidate = (DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and DIST_DIR in candidate.parents:
            return FileResponse(str(candidate))
        index = DIST_DIR / "index.html"
        if index.is_file():
            return FileResponse(str(index))
    return JSONResponse({"ok": True, "message": "Frontend not built yet. Run `npm run build` inside `app/`."})


def main() -> None:
    import uvicorn  # type: ignore

    port = int(os.environ.get("ULT_PORT", "8765"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
