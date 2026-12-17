"""Unified FastAPI + WebSocket backend for `ult` (Localhost Dashboard + Desktop App).

Serves:
- Hardware detection & orchestrator capacity calculator (`/api/hardware`, `/api/orchestrator/capacity`)
- Model catalog, real reasoning introspection & explicit VRAM/RAM loader (`/api/models/*`)
- Automatic vLLM installer & lifecycle manager (`/api/vllm/*`)
- Real streaming chat (`/ws/chat`)
- Rebuilt `/orchestrator` + `/goal` + Shared Message Board (`/api/orchestrator/*`, `/ws/orchestrator`)
- Sandboxed workspace git/fs/terminal + Kanban Board state (`/api/state`, `/api/tasks/*`, `/api/git/*`, `/api/harness/*`)
- Static SPA bundle (`app/dist/`) at `/` so `python app/server/ult_server.py` works out of the box!
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Support running as `python app/server/ult_server.py` or `uvicorn app.server.ult_server:app`
APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from server.hardware import compute_orchestrator_capacity, detect_hardware  # noqa: E402
from server.model_manager import ModelManager  # noqa: E402
from server.orchestrator import OrchestratorEngine, OrchestratorTask  # noqa: E402
from server.vllm_manager import VllmManager  # noqa: E402


WORKSPACE_ROOT = Path(os.environ.get("ULT_WORKSPACE", str(REPO_ROOT))).resolve()
DIST_DIR = APP_DIR / "dist"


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

# In-memory task/thread/artifact store synced with BoardView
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


model_manager = ModelManager()
vllm_manager = VllmManager(emit_event=event_hub.broadcast)
orchestrator = OrchestratorEngine(
    workspace_root=WORKSPACE_ROOT,
    model_manager=model_manager,
    broadcast=_broadcast_all,
    sync_board_task=_sync_orchestrator_task_to_board,
)

app = FastAPI(title="ult Local Inference & Orchestrator Server", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5177", "http://localhost:5177", "http://127.0.0.1:8765", "http://localhost:8765", "tauri://localhost", "http://tauri.localhost"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def loopback_only_middleware(request: Request, call_next):
    """Reject non-loopback or proxy-forwarded callers on all sensitive local API routes."""
    path = request.url.path
    if path.startswith("/api/") and path != "/api/health":
        host = request.client.host if request.client else ""
        if host not in ("127.0.0.1", "::1", "testclient", "localhost"):
            return JSONResponse({"detail": "Loopback access only"}, status_code=403)
        for hdr in ("x-forwarded-for", "cf-connecting-ip", "forwarded", "x-real-ip"):
            if hdr in request.headers:
                return JSONResponse({"detail": "Proxied access forbidden"}, status_code=403)
    return await call_next(request)


# ---- Pydantic Request Models ----


class LoadModelReq(BaseModel):
    model_id: str
    quant_id: Optional[str] = None
    context_window: Optional[int] = Field(default=None, ge=1024, le=262144)
    backend: str = "ult_native"
    endpoint: Optional[str] = None


class CustomModelReq(BaseModel):
    name: str
    hf_id: str
    local_path: Optional[str] = None
    vram_gb: float = 4.0
    max_context: int = 32768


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
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    await event_hub.broadcast("models_changed", {"loaded": model_manager.list_loaded()})
    return {"ok": True, "model": state}


@app.post("/api/models/{model_id}/unload")
async def unload_model(model_id: str) -> Dict[str, Any]:
    removed = await model_manager.unload_model(model_id)
    await event_hub.broadcast("models_changed", {"loaded": model_manager.list_loaded()})
    return {"ok": removed}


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
    # If nothing is loaded yet, preview capacity for all catalog defaults so Parameters page stays informative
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
    return {
        **STORE,
        "orchestrator": orchestrator.get_status(),
    }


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
    res = orchestrator._exec_workspace_tool("run_command", {"command": req.command})
    return res


# ---- WebSockets: Events, Orchestrator, and Streaming Chat ----


@app.websocket("/ws/events")
async def ws_events(ws: WebSocket) -> None:
    await event_hub.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        event_hub.disconnect(ws)


@app.websocket("/ws/orchestrator")
async def ws_orchestrator(ws: WebSocket) -> None:
    await orch_hub.connect(ws)
    try:
        await ws.send_text(json.dumps({"type": "orchestrator_state", "data": orchestrator.get_status()}))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        orch_hub.disconnect(ws)


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_text()
            req = json.loads(raw)
            model_id = str(req.get("model_id", ""))
            messages = req.get("messages") or []
            reasoning_level = req.get("reasoning_level")
            max_tokens = int(req.get("max_tokens", 1024))
            temperature = float(req.get("temperature", 0.6))

            STORE["usage"]["total_turns"] += 1
            endpoint = vllm_manager.config.endpoint if vllm_manager.config.mode == "external" else f"http://127.0.0.1:{vllm_manager.config.port}"
            async for ev in model_manager.stream_completion(
                model_id=model_id,
                messages=messages,
                reasoning_level=reasoning_level,
                max_tokens=max_tokens,
                temperature=temperature,
                vllm_endpoint=endpoint,
            ):
                if ev.get("type") == "done":
                    STORE["usage"]["total_tokens"] += int(ev.get("tokens", 0))
                await ws.send_text(json.dumps(ev))
    except WebSocketDisconnect:
        pass


# ---- Static SPA Mounting (app/dist/) ----

if DIST_DIR.is_dir():
    assets_dir = DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith(("api/", "ws/")):
            raise HTTPException(status_code=404, detail="Not found")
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
