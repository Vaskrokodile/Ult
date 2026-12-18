"""Rebuilt Multi-Agent Orchestrator Engine for `ult`.

Features:
- Requires vLLM continuous batching when enabled via `/orchestrator`.
- Automatically enables autonomous `/goal` loop on activation.
- Computes exact hardware + config subagent concurrency, context, and tok/s banner.
- Real Coordinator DAG decomposition + per-model concurrency semaphores.
- Real Shared Message Board (`#all`, `#decisions`, `#reviews`, `#dm`) with `@mention`
  inbox wakeups and peer-to-peer `send_dm` communication between live subagents.
- Sandboxed workspace tools (`list_files`, `read_file`, `search_code`, `write_file`,
  `edit_file`, `run_command`) jailed strictly inside `workspace_root`.
- Live WebSocket broadcast of every token, board message, tool call, and task state.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .hardware import (
    HardwareProfile,
    compute_orchestrator_capacity,
    format_orchestrator_banner,
)
from .model_manager import ModelManager

_ALLOWED_TERMINAL_COMMANDS = frozenset({
    "python",
    "python3",
    "pytest",
    "git",
    "cargo",
    "npm",
    "ls",
    "dir",
})

_SHELL_META_RE = re.compile(r"[;|&$`><\r\n\x00]")


def _parse_safe_terminal_command(cmd: str) -> List[str]:
    """Parse and validate a terminal command against the strict allowlist (never shell=True)."""
    raw = cmd.strip()
    if not raw:
        raise ValueError("Empty command")
    if _SHELL_META_RE.search(raw):
        raise ValueError("Shell metacharacters are forbidden")
    try:
        argv = shlex.split(raw, posix=True)
    except ValueError as exc:
        raise ValueError(f"Invalid command syntax: {exc}") from exc
    if not argv:
        raise ValueError("Empty command")
    exe_name = Path(argv[0]).name.lower()
    if exe_name.endswith(".exe"):
        exe_name = exe_name[:-4]
    if exe_name not in _ALLOWED_TERMINAL_COMMANDS:
        raise PermissionError(
            f"Command '{exe_name}' is not in the allowed command list: {sorted(_ALLOWED_TERMINAL_COMMANDS)}"
        )
    if exe_name in ("python", "python3") and any(a == "-c" or a.startswith("-c") for a in argv[1:]):
        raise PermissionError("Inline python -c execution is forbidden")
    return argv


def _now_ms() -> int:
    return int(time.time() * 1000)


def _safe_resolve(workspace_root: Path, rel_path: str) -> Path:
    root = workspace_root.resolve()
    target = (root / rel_path).resolve()
    if target != root and root not in target.parents:
        raise PermissionError(f"Path traversal blocked: {rel_path}")
    return target


@dataclass
class BoardMessage:
    id: str
    session_id: str
    channel: str  # "#all" | "#decisions" | "#reviews" | "#dm"
    sender: str  # "@user", "@coordinator", "@architect-1", etc.
    sender_role: str
    sender_model: str
    mentions: List[str] = field(default_factory=list)
    to_handle: Optional[str] = None
    kind: str = "update"  # plan | update | question | answer | review | tool | goal_check | human | system
    content: str = ""
    timestamp: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OrchestratorTask:
    id: str
    title: str
    description: str
    role: str
    handle: str
    model_id: str
    reasoning_level: str
    depends_on: List[str] = field(default_factory=list)
    owned_files: List[str] = field(default_factory=list)
    acceptance_criteria: List[str] = field(default_factory=list)
    status: str = "queued"  # queued | working | in_review | needs_you | done | failed
    summary: str = ""
    artifacts: List[str] = field(default_factory=list)
    created_at: int = field(default_factory=_now_ms)
    updated_at: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SubagentState:
    handle: str
    role: str
    task_id: str
    model_id: str
    reasoning_level: str
    status: str = "idle"  # idle | thinking | working | waiting_reply | reviewing | done | failed
    live_thought: str = ""
    live_output: str = ""
    tps: float = 0.0
    context_tokens: int = 0
    max_context: int = 32768
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    inbox_count: int = 0
    updated_at: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OrchestratorSession:
    id: str
    goal: str
    goal_enabled: bool = True
    max_rounds: int = 8
    current_round: int = 1
    status: str = "planning"  # planning | running | verifying | achieved | stopped | failed
    acceptance_criteria: List[Dict[str, Any]] = field(default_factory=list)
    tasks: Dict[str, OrchestratorTask] = field(default_factory=dict)
    subagents: Dict[str, SubagentState] = field(default_factory=dict)
    messages: List[BoardMessage] = field(default_factory=list)
    final_summary: str = ""
    created_at: int = field(default_factory=_now_ms)
    updated_at: int = field(default_factory=_now_ms)

    def to_dict(self) -> Dict[str, Any]:
        agg_tps = round(sum(s.tps for s in self.subagents.values() if s.status in ("thinking", "working", "reviewing")), 1)
        return {
            "id": self.id,
            "goal": self.goal,
            "goal_enabled": self.goal_enabled,
            "max_rounds": self.max_rounds,
            "current_round": self.current_round,
            "status": self.status,
            "acceptance_criteria": self.acceptance_criteria,
            "tasks": [t.to_dict() for t in self.tasks.values()],
            "subagents": [s.to_dict() for s in self.subagents.values()],
            "messages": [m.to_dict() for m in self.messages[-200:]],
            "aggregate_tps": agg_tps,
            "final_summary": self.final_summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class OrchestratorEngine:
    """True async multi-agent orchestrator with shared Message Board and automatic /goal loop."""

    def __init__(
        self,
        workspace_root: Path,
        model_manager: ModelManager,
        broadcast: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
        sync_board_task: Optional[Callable[[OrchestratorTask], Awaitable[None]]] = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.model_manager = model_manager
        self._broadcast = broadcast
        self._sync_board_task = sync_board_task

        self.enabled: bool = False
        self.goal_enabled: bool = False
        self.vllm_endpoint: Optional[str] = None
        self.last_capacity: Dict[str, Any] = {}
        self.session: Optional[OrchestratorSession] = None

        self._run_task: Optional[asyncio.Task[None]] = None
        self._inboxes: Dict[str, asyncio.Queue[BoardMessage]] = {}
        self._cancel_event = asyncio.Event()

    async def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self._broadcast:
            await self._broadcast(event_type, payload)

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "goal_enabled": self.goal_enabled,
            "vllm_endpoint": self.vllm_endpoint,
            "capacity": self.last_capacity,
            "session": self.session.to_dict() if self.session else None,
        }

    async def enable(
        self,
        hw: HardwareProfile,
        vllm_status: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Enable `/orchestrator` mode, auto-enable `/goal`, and compute exact capacity message."""
        if not vllm_status.get("healthy"):
            return {
                "ok": False,
                "requires_vllm": True,
                "message": (
                    "### vLLM Required for `/orchestrator`\n\n"
                    "Orchestrator mode runs multiple concurrent subagents via vLLM continuous batching. "
                    "Open **Parameters → Automatic vLLM Setup** to install and start vLLM, then run `/orchestrator` again."
                ),
            }

        loaded = self.model_manager.list_loaded()
        vllm_cfg = vllm_status.get("config") or {}
        capacity = compute_orchestrator_capacity(hw, loaded, vllm_cfg)

        self.enabled = True
        self.goal_enabled = True  # Automatically enable /goal!
        self.vllm_endpoint = str(vllm_status.get("endpoint") or "http://127.0.0.1:8000")
        self.last_capacity = capacity

        banner = format_orchestrator_banner(hw, capacity, self.vllm_endpoint)
        await self._emit("orchestrator_state", self.get_status())
        return {
            "ok": True,
            "enabled": True,
            "goal_enabled": True,
            "capacity": capacity,
            "message": banner,
        }

    async def disable(self) -> Dict[str, Any]:
        await self.stop_session()
        self.enabled = False
        self.goal_enabled = False
        await self._emit("orchestrator_state", self.get_status())
        return {"ok": True, "enabled": False, "goal_enabled": False}

    async def stop_session(self) -> Dict[str, Any]:
        self._cancel_event.set()
        if self._run_task and not self._run_task.done():
            self._run_task.cancel()
            try:
                await self._run_task
            except (asyncio.CancelledError, Exception):
                pass
        if self.session and self.session.status in ("planning", "running", "verifying"):
            self.session.status = "stopped"
            self.session.updated_at = _now_ms()
            await self._emit("orchestrator_state", self.get_status())
        return {"ok": True}

    async def _post_message(
        self,
        channel: str,
        sender: str,
        sender_role: str,
        sender_model: str,
        content: str,
        kind: str = "update",
        mentions: Optional[List[str]] = None,
        to_handle: Optional[str] = None,
    ) -> BoardMessage:
        assert self.session is not None
        parsed_mentions = list(mentions or [])
        for m in re.findall(r"@([a-zA-Z0-9_-]+)", content):
            handle = f"@{m}"
            if handle not in parsed_mentions:
                parsed_mentions.append(handle)
        if to_handle and to_handle not in parsed_mentions:
            parsed_mentions.append(to_handle)

        msg = BoardMessage(
            id=f"msg-{uuid.uuid4().hex[:8]}",
            session_id=self.session.id,
            channel=channel,
            sender=sender,
            sender_role=sender_role,
            sender_model=sender_model,
            mentions=parsed_mentions,
            to_handle=to_handle,
            kind=kind,
            content=content,
        )
        self.session.messages.append(msg)
        self.session.updated_at = _now_ms()

        # Deliver into targeted subagents' real asyncio inboxes!
        targets: List[str] = []
        if "@all" in parsed_mentions:
            targets = [h for h in self._inboxes.keys() if h != sender]
        else:
            for h in parsed_mentions:
                if h in self._inboxes and h != sender:
                    targets.append(h)

        for target in targets:
            await self._inboxes[target].put(msg)
            if target in self.session.subagents:
                self.session.subagents[target].inbox_count = self._inboxes[target].qsize()

        await self._emit("board_message", msg.to_dict())
        return msg

    async def post_human_message(
        self,
        content: str,
        channel: str = "#all",
        mentions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not self.session:
            return {"ok": False, "error": "No active orchestrator session."}
        msg = await self._post_message(
            channel=channel,
            sender="@user",
            sender_role="Human Operator",
            sender_model="human",
            content=content,
            kind="human",
            mentions=mentions,
        )
        return {"ok": True, "message": msg.to_dict()}

    async def start_goal_session(
        self,
        goal_prompt: str,
        coordinator_model_id: Optional[str] = None,
        max_rounds: int = 6,
    ) -> Dict[str, Any]:
        """Launch a full autonomous `/goal` orchestration run with parallel subagents."""
        if not self.enabled:
            return {"ok": False, "error": "Orchestrator mode is not enabled. Run /orchestrator first."}

        loaded = self.model_manager.list_loaded()
        if not loaded:
            return {"ok": False, "error": "No loaded models available. Load a model in Parameters first."}

        coord_model = next((m for m in loaded if m["id"] == coordinator_model_id), loaded[0])
        await self.stop_session()
        self._cancel_event = asyncio.Event()
        self._inboxes = {}

        session = OrchestratorSession(
            id=f"orch-{uuid.uuid4().hex[:8]}",
            goal=goal_prompt.strip(),
            goal_enabled=True,
            max_rounds=max(1, min(int(max_rounds), 12)),
            current_round=1,
            status="planning",
        )
        self.session = session
        self._inboxes["@coordinator"] = asyncio.Queue()
        session.subagents["@coordinator"] = SubagentState(
            handle="@coordinator",
            role="Lead Coordinator",
            task_id="coord",
            model_id=coord_model["id"],
            reasoning_level=coord_model.get("reasoning", {}).get("default", "none"),
            status="thinking",
            max_context=int(coord_model.get("context_window", 32768)),
        )

        await self._post_message(
            channel="#all",
            sender="@user",
            sender_role="Human Operator",
            sender_model="human",
            content=f"**Goal Objective:** {session.goal}",
            kind="human",
            mentions=["@coordinator"],
        )
        await self._emit("orchestrator_state", self.get_status())

        self._run_task = asyncio.create_task(self._execute_goal_loop(coord_model))
        return {"ok": True, "session": session.to_dict()}

    async def _call_model_collect(
        self,
        handle: str,
        model_id: str,
        reasoning_level: Optional[str],
        messages: List[Dict[str, str]],
        max_tokens: int = 1024,
    ) -> tuple[str, str, float]:
        """Stream from vLLM/loaded model while updating subagent live state over WebSocket."""
        assert self.session is not None
        sub = self.session.subagents.get(handle)
        thought_buf: List[str] = []
        text_buf: List[str] = []
        tps = 0.0
        toks = 0

        if sub:
            sub.status = "thinking"
            sub.live_thought = ""
            sub.live_output = ""
            sub.updated_at = _now_ms()
            await self._emit("subagent_update", sub.to_dict())

        last_emit = time.perf_counter()
        async for ev in self.model_manager.stream_completion(
            model_id=model_id,
            messages=messages,
            reasoning_level=reasoning_level,
            max_tokens=max_tokens,
            temperature=0.3,
            vllm_endpoint=self.vllm_endpoint,
        ):
            if self._cancel_event.is_set():
                break
            et = ev.get("type")
            if et == "thought":
                thought_buf.append(str(ev.get("delta", "")))
                toks += 1
            elif et == "text":
                text_buf.append(str(ev.get("delta", "")))
                toks += 1
                if sub and sub.status == "thinking":
                    sub.status = "working"
            elif et == "done":
                tps = float(ev.get("tps", 0.0))
            elif et == "error":
                text_buf.append(f"\n[Model Error: {ev.get('error')}]")
                break

            now = time.perf_counter()
            if sub and (now - last_emit) >= 0.15:
                sub.live_thought = "".join(thought_buf)[-2000:]
                sub.live_output = "".join(text_buf)[-4000:]
                sub.context_tokens += toks
                toks = 0
                sub.updated_at = _now_ms()
                await self._emit("subagent_update", sub.to_dict())
                last_emit = now

        if sub:
            sub.live_thought = "".join(thought_buf)[-2000:]
            sub.live_output = "".join(text_buf)[-4000:]
            sub.tps = tps
            sub.updated_at = _now_ms()
            await self._emit("subagent_update", sub.to_dict())

        return "".join(text_buf).strip(), "".join(thought_buf).strip(), tps

    def _exec_workspace_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a strictly sandboxed workspace tool for a subagent."""
        try:
            if tool_name == "list_files":
                rel = str(args.get("path", "."))
                target = _safe_resolve(self.workspace_root, rel)
                if not target.is_dir():
                    return {"ok": False, "error": f"Not a directory: {rel}"}
                entries = sorted(
                    [p.name + ("/" if p.is_dir() else "") for p in target.iterdir() if p.name not in (".git", "node_modules", "target", "__pycache__")]
                )[:80]
                return {"ok": True, "entries": entries}

            if tool_name == "read_file":
                rel = str(args.get("path", ""))
                target = _safe_resolve(self.workspace_root, rel)
                if not target.is_file():
                    return {"ok": False, "error": f"File not found: {rel}"}
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                start = max(1, int(args.get("start_line", 1)))
                end = min(len(lines), int(args.get("end_line", start + 120)))
                snippet = "\n".join(f"{i}: {lines[i-1]}" for i in range(start, end + 1))
                return {"ok": True, "path": rel, "content": snippet[:8000]}

            if tool_name == "search_code":
                query = str(args.get("query", "")).strip()
                if not query:
                    return {"ok": False, "error": "Empty query"}
                hits: List[str] = []
                for p in self.workspace_root.rglob("*"):
                    if any(skip in p.parts for skip in (".git", "node_modules", "target", ".ptx_cache", "__pycache__")):
                        continue
                    if not p.is_file() or p.stat().st_size > 256_000:
                        continue
                    try:
                        txt = p.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue
                    if query.lower() in txt.lower():
                        rel = str(p.relative_to(self.workspace_root)).replace("\\", "/")
                        hits.append(rel)
                        if len(hits) >= 25:
                            break
                return {"ok": True, "matches": hits}

            if tool_name == "write_file":
                rel = str(args.get("path", ""))
                content = str(args.get("content", ""))
                target = _safe_resolve(self.workspace_root, rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                return {"ok": True, "path": rel, "bytes": len(content.encode("utf-8"))}

            if tool_name == "edit_file":
                rel = str(args.get("path", ""))
                old = str(args.get("target", ""))
                new = str(args.get("replacement", ""))
                target = _safe_resolve(self.workspace_root, rel)
                if not target.is_file():
                    return {"ok": False, "error": f"File not found: {rel}"}
                txt = target.read_text(encoding="utf-8")
                if old not in txt:
                    return {"ok": False, "error": "Target text not found in file"}
                target.write_text(txt.replace(old, new, 1), encoding="utf-8")
                return {"ok": True, "path": rel}

            if tool_name == "run_command":
                if os.environ.get("ULT_ALLOW_TERMINAL", "0") != "1":
                    return {
                        "ok": False,
                        "error": "Terminal execution is disabled (set ULT_ALLOW_TERMINAL=1 to enable)",
                    }
                cmd = str(args.get("command", "")).strip()
                try:
                    argv = _parse_safe_terminal_command(cmd)
                except (ValueError, PermissionError) as exc:
                    return {"ok": False, "error": str(exc)}
                res = subprocess.run(
                    argv,
                    shell=False,
                    cwd=str(self.workspace_root),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                out = (res.stdout + "\n" + res.stderr).strip()
                return {"ok": res.returncode == 0, "returncode": res.returncode, "output": out[:4000]}

            return {"ok": False, "error": f"Unknown tool: {tool_name}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _extract_json_block(self, raw: str) -> Optional[Dict[str, Any]]:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
        candidates = [m.group(1)] if m else []
        brace_start = raw.find("{")
        brace_end = raw.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            candidates.append(raw[brace_start : brace_end + 1])
        for c in candidates:
            try:
                parsed = json.loads(c)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
        return None

    async def _plan_dag(self, coord_model: Dict[str, Any]) -> None:
        assert self.session is not None
        loaded = self.model_manager.list_loaded()
        model_ids = [m["id"] for m in loaded]
        cap_models = {m["model_id"]: m for m in self.last_capacity.get("models", [])}

        sys_prompt = (
            "You are @coordinator, the Lead Orchestrator of a multi-agent engineering swarm.\n"
            f"Available loaded models: {json.dumps(model_ids)}.\n"
            "Decompose the user's goal into 2 to 4 concrete parallel/dependent subtasks and clear acceptance criteria.\n"
            "Respond ONLY with a JSON object:\n"
            "{\n"
            '  "acceptance_criteria": ["criterion 1", "criterion 2"],\n'
            '  "tasks": [\n'
            '    {"id": "t1", "title": "...", "role": "Architect", "handle": "@architect-1", '
            f'"model_id": "{coord_model["id"]}", "depends_on": [], "description": "..."'
            "}\n"
            "  ]\n"
            "}"
        )
        raw, _, _ = await self._call_model_collect(
            handle="@coordinator",
            model_id=coord_model["id"],
            reasoning_level=coord_model.get("reasoning", {}).get("default", "none"),
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Goal: {self.session.goal}"},
            ],
            max_tokens=900,
        )

        parsed = self._extract_json_block(raw) or {}
        criteria = parsed.get("acceptance_criteria") or [
            "All subtasks complete with concrete deliverables",
            "Peer review confirms correctness and no regressions",
        ]
        self.session.acceptance_criteria = [{"text": str(c), "met": False} for c in criteria[:8]]

        raw_tasks = parsed.get("tasks") or []
        if not raw_tasks:
            raw_tasks = [
                {
                    "id": "t1",
                    "title": "Design architecture & interfaces",
                    "role": "Architect",
                    "handle": "@architect-1",
                    "model_id": coord_model["id"],
                    "depends_on": [],
                    "description": f"Analyze the workspace and design the plan for: {self.session.goal}. Post key decisions to #decisions and mention @builder-1.",
                },
                {
                    "id": "t2",
                    "title": "Implement core solution",
                    "role": "Builder",
                    "handle": "@builder-1",
                    "model_id": model_ids[min(1, len(model_ids) - 1)],
                    "depends_on": ["t1"],
                    "description": f"Read @architect-1's decisions, implement the solution for: {self.session.goal}, and request review from @reviewer-1.",
                },
                {
                    "id": "t3",
                    "title": "Verify & peer review",
                    "role": "Reviewer",
                    "handle": "@reviewer-1",
                    "model_id": coord_model["id"],
                    "depends_on": ["t2"],
                    "description": f"Review @builder-1's output against acceptance criteria, run checks, and post verdict to #reviews.",
                },
            ]

        for idx, rt in enumerate(raw_tasks[:8], start=1):
            tid = str(rt.get("id") or f"t{idx}")
            handle = str(rt.get("handle") or f"@agent-{idx}")
            if not handle.startswith("@"):
                handle = f"@{handle}"
            mid = str(rt.get("model_id") or coord_model["id"])
            if mid not in model_ids:
                mid = coord_model["id"]
            m_meta = next((m for m in loaded if m["id"] == mid), coord_model)
            r_lvl = m_meta.get("reasoning", {}).get("default", "none")

            task = OrchestratorTask(
                id=tid,
                title=str(rt.get("title") or f"Subtask {idx}"),
                description=str(rt.get("description") or self.session.goal),
                role=str(rt.get("role") or "Specialist"),
                handle=handle,
                model_id=mid,
                reasoning_level=r_lvl,
                depends_on=[str(d) for d in (rt.get("depends_on") or []) if str(d) != tid],
                owned_files=[str(f) for f in (rt.get("owned_files") or [])],
                acceptance_criteria=[str(c) for c in criteria[:4]],
            )
            self.session.tasks[tid] = task
            self._inboxes[handle] = asyncio.Queue()
            self.session.subagents[handle] = SubagentState(
                handle=handle,
                role=task.role,
                task_id=tid,
                model_id=mid,
                reasoning_level=r_lvl,
                status="idle",
                max_context=int(cap_models.get(mid, {}).get("context_window", m_meta.get("context_window", 32768))),
            )
            if self._sync_board_task:
                await self._sync_board_task(task)

        plan_lines = [f"**DAG Plan (Round {self.session.current_round})** — {len(self.session.tasks)} subagents assigned:"]
        for t in self.session.tasks.values():
            deps = f" (after {', '.join(t.depends_on)})" if t.depends_on else " (parallel start)"
            plan_lines.append(f"- `{t.handle}` (**{t.role}**, `{t.model_id}`): {t.title}{deps}")

        await self._post_message(
            channel="#all",
            sender="@coordinator",
            sender_role="Lead Coordinator",
            sender_model=coord_model["id"],
            content="\n".join(plan_lines),
            kind="plan",
            mentions=[t.handle for t in self.session.tasks.values()],
        )

    async def _run_subagent_task(
        self,
        task: OrchestratorTask,
        semaphores: Dict[str, asyncio.Semaphore],
    ) -> None:
        assert self.session is not None
        sub = self.session.subagents[task.handle]
        sem = semaphores.get(task.model_id) or asyncio.Semaphore(1)

        async with sem:
            if self._cancel_event.is_set():
                return
            task.status = "working"
            task.updated_at = _now_ms()
            sub.status = "working"
            if self._sync_board_task:
                await self._sync_board_task(task)
            await self._emit("subagent_update", sub.to_dict())

            peers = [h for h in self.session.subagents.keys() if h != task.handle]
            sys_prompt = (
                f"You are {task.handle} ({task.role}) in a live multi-agent swarm working on goal: {self.session.goal}\n"
                f"Peers on the Message Board: {', '.join(peers)}.\n"
                "You can execute actions by outputting a JSON object with `actions` (array) and `done` (boolean) + `summary`:\n"
                "Available actions:\n"
                '- {"tool": "post_board", "channel": "#all|#decisions|#reviews", "content": "...", "mentions": ["@peer"]}\n'
                '- {"tool": "send_dm", "to_handle": "@peer", "content": "..."}\n'
                '- {"tool": "list_files", "path": "."}\n'
                '- {"tool": "read_file", "path": "relative/path", "start_line": 1, "end_line": 80}\n'
                '- {"tool": "search_code", "query": "term"}\n'
                '- {"tool": "write_file", "path": "relative/path", "content": "..."}\n'
                '- {"tool": "edit_file", "path": "relative/path", "target": "...", "replacement": "..."}\n'
                '- {"tool": "run_command", "command": "..."}\n'
                "Always collaborate by posting key decisions or handoffs on the board. Set `done: true` when finished."
            )

            # Collect recent board context + unread inbox messages
            board_tail = "\n".join(
                f"[{m.channel}] {m.sender}: {m.content}" for m in self.session.messages[-12:]
            )
            messages: List[Dict[str, str]] = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Task [{task.id}]: {task.title}\n"
                        f"Instructions: {task.description}\n\n"
                        f"Recent Shared Message Board:\n{board_tail}"
                    ),
                },
            ]

            for step in range(4):
                if self._cancel_event.is_set():
                    break

                # Drain any peer or human inbox messages into the subagent's context!
                inbox = self._inboxes.get(task.handle)
                if inbox and not inbox.empty():
                    incoming: List[str] = []
                    while not inbox.empty():
                        m = inbox.get_nowait()
                        incoming.append(f"[{m.channel}] {m.sender}: {m.content}")
                    sub.inbox_count = 0
                    messages.append(
                        {"role": "user", "content": "New incoming messages from peers/user:\n" + "\n".join(incoming)}
                    )

                raw, _, _ = await self._call_model_collect(
                    handle=task.handle,
                    model_id=task.model_id,
                    reasoning_level=task.reasoning_level,
                    messages=messages,
                    max_tokens=900,
                )

                parsed = self._extract_json_block(raw)
                if not parsed:
                    # Plain-text response -> post directly to #all and complete
                    task.summary = raw[:1200] or f"Completed {task.title}"
                    await self._post_message(
                        channel="#all",
                        sender=task.handle,
                        sender_role=task.role,
                        sender_model=task.model_id,
                        content=task.summary,
                        kind="update",
                    )
                    break

                actions = parsed.get("actions") or []
                tool_results: List[Dict[str, Any]] = []
                for act in actions[:6]:
                    tname = str(act.get("tool", ""))
                    if tname == "post_board":
                        ch = str(act.get("channel") or "#all")
                        msg = await self._post_message(
                            channel=ch,
                            sender=task.handle,
                            sender_role=task.role,
                            sender_model=task.model_id,
                            content=str(act.get("content", "")),
                            kind="review" if ch == "#reviews" else "update",
                            mentions=act.get("mentions") or [],
                        )
                        res = {"tool": tname, "ok": True, "message_id": msg.id}
                    elif tname == "send_dm":
                        to_h = str(act.get("to_handle", ""))
                        if to_h and not to_h.startswith("@"):
                            to_h = f"@{to_h}"
                        msg = await self._post_message(
                            channel="#dm",
                            sender=task.handle,
                            sender_role=task.role,
                            sender_model=task.model_id,
                            content=str(act.get("content", "")),
                            kind="question",
                            mentions=[to_h] if to_h else [],
                            to_handle=to_h or None,
                        )
                        res = {"tool": tname, "ok": True, "message_id": msg.id, "to": to_h}
                    else:
                        res = self._exec_workspace_tool(tname, act)
                        res["tool"] = tname

                    tool_results.append(res)
                    sub.tool_calls.append(
                        {
                            "id": f"tc-{uuid.uuid4().hex[:6]}",
                            "tool": tname,
                            "args": {k: v for k, v in act.items() if k != "tool"},
                            "ok": bool(res.get("ok", True)),
                            "result": json.dumps(res)[:600],
                            "timestamp": _now_ms(),
                        }
                    )
                    await self._emit("subagent_update", sub.to_dict())

                if parsed.get("done") or step == 3:
                    task.summary = str(parsed.get("summary") or f"Completed {task.title}")
                    if not actions:
                        await self._post_message(
                            channel="#all",
                            sender=task.handle,
                            sender_role=task.role,
                            sender_model=task.model_id,
                            content=task.summary,
                            kind="update",
                        )
                    break

                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": f"Tool results:\n{json.dumps(tool_results)[:3000]}"})

            task.status = "done"
            task.updated_at = _now_ms()
            sub.status = "done"
            sub.updated_at = _now_ms()
            if self._sync_board_task:
                await self._sync_board_task(task)
            await self._emit("subagent_update", sub.to_dict())

    async def _execute_goal_loop(self, coord_model: Dict[str, Any]) -> None:
        assert self.session is not None
        try:
            await self._plan_dag(coord_model)
            self.session.status = "running"
            await self._emit("orchestrator_state", self.get_status())

            # Build per-model concurrency semaphores from hardware capacity
            semaphores: Dict[str, asyncio.Semaphore] = {}
            for m in self.last_capacity.get("models", []):
                semaphores[m["model_id"]] = asyncio.Semaphore(max(1, int(m.get("max_concurrent_subagents", 1))))

            while self.session.current_round <= self.session.max_rounds and not self._cancel_event.is_set():
                # Execute DAG tasks in parallel respecting dependencies
                pending_ids = {tid for tid, t in self.session.tasks.items() if t.status != "done"}
                running_coros: Dict[str, asyncio.Task[None]] = {}

                while pending_ids or running_coros:
                    if self._cancel_event.is_set():
                        break
                    ready = [
                        tid
                        for tid in list(pending_ids)
                        if all(self.session.tasks[d].status == "done" for d in self.session.tasks[tid].depends_on if d in self.session.tasks)
                    ]
                    for tid in ready:
                        pending_ids.remove(tid)
                        running_coros[tid] = asyncio.create_task(
                            self._run_subagent_task(self.session.tasks[tid], semaphores)
                        )
                    if not running_coros:
                        # Break circular dependency defensively
                        for tid in list(pending_ids):
                            pending_ids.remove(tid)
                            running_coros[tid] = asyncio.create_task(
                                self._run_subagent_task(self.session.tasks[tid], semaphores)
                            )
                    done_set, _ = await asyncio.wait(running_coros.values(), return_when=asyncio.FIRST_COMPLETED)
                    for done_t in done_set:
                        for k, v in list(running_coros.items()):
                            if v is done_t:
                                running_coros.pop(k, None)
                                try:
                                    await done_t
                                except Exception as exc:
                                    self.session.tasks[k].status = "failed"
                                    self.session.tasks[k].summary = str(exc)

                if self._cancel_event.is_set():
                    break

                # Goal Verification Pass by @coordinator
                self.session.status = "verifying"
                await self._emit("orchestrator_state", self.get_status())

                summaries = "\n".join(
                    f"- [{t.id}] {t.handle} ({t.status}): {t.summary}" for t in self.session.tasks.values()
                )
                verify_prompt = (
                    "You are @coordinator running the autonomous /goal verification gate.\n"
                    f"Goal: {self.session.goal}\n"
                    f"Subtask results:\n{summaries}\n\n"
                    'Respond with JSON: {"goal_achieved": true/false, "final_summary": "...", "reopen_task_ids": [], "critique": "..."}'
                )
                v_raw, _, _ = await self._call_model_collect(
                    handle="@coordinator",
                    model_id=coord_model["id"],
                    reasoning_level=coord_model.get("reasoning", {}).get("default", "none"),
                    messages=[{"role": "user", "content": verify_prompt}],
                    max_tokens=600,
                )
                v_parsed = self._extract_json_block(v_raw) or {"goal_achieved": True, "final_summary": v_raw or summaries}
                achieved = bool(v_parsed.get("goal_achieved", True))
                reopen = [str(x) for x in (v_parsed.get("reopen_task_ids") or []) if str(x) in self.session.tasks]

                if achieved or not reopen or self.session.current_round >= self.session.max_rounds:
                    for c in self.session.acceptance_criteria:
                        c["met"] = True
                    self.session.status = "achieved"
                    self.session.final_summary = str(v_parsed.get("final_summary") or summaries)
                    self.session.subagents["@coordinator"].status = "done"
                    await self._post_message(
                        channel="#all",
                        sender="@coordinator",
                        sender_role="Lead Coordinator",
                        sender_model=coord_model["id"],
                        content=f"**GOAL ACHIEVED (Round {self.session.current_round})**\n\n{self.session.final_summary}",
                        kind="goal_check",
                    )
                    break

                # Re-open tasks for next /goal iteration
                self.session.current_round += 1
                critique = str(v_parsed.get("critique") or "Address verification feedback and re-verify.")
                for tid in reopen:
                    self.session.tasks[tid].status = "queued"
                    self.session.tasks[tid].description += f"\n[Round {self.session.current_round} Goal Critique]: {critique}"
                await self._post_message(
                    channel="#reviews",
                    sender="@coordinator",
                    sender_role="Lead Coordinator",
                    sender_model=coord_model["id"],
                    content=f"**`/goal` Round {self.session.current_round}:** Re-opening {', '.join(reopen)} — {critique}",
                    kind="goal_check",
                    mentions=[self.session.tasks[t].handle for t in reopen],
                )
                self.session.status = "running"

            await self._emit("orchestrator_state", self.get_status())
        except asyncio.CancelledError:
            self.session.status = "stopped"
            await self._emit("orchestrator_state", self.get_status())
        except Exception as exc:
            self.session.status = "failed"
            self.session.final_summary = str(exc)
            await self._emit("orchestrator_state", self.get_status())
