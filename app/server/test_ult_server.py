"""Automated unit & end-to-end integration tests for `ult` backend + rebuilt `/orchestrator`."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from server.hardware import GPUInfo, HardwareProfile, compute_orchestrator_capacity, detect_hardware  # noqa: E402
from server.model_manager import inspect_reasoning_capabilities  # noqa: E402
from server.ult_server import app, model_manager, orchestrator, vllm_manager  # noqa: E402


class _MockVllmHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible mock vLLM server for testing real `/orchestrator` + `/goal` loops."""

    call_count = 0

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            body = json.dumps({"object": "list", "data": [{"id": "LiquidAI/LFM3-1.7B", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8", errors="ignore")
        req = json.loads(raw) if raw else {}
        msgs = req.get("messages") or []
        prompt_text = "\n".join(str(m.get("content", "")) for m in msgs)
        _MockVllmHandler.call_count += 1

        if "Lead Orchestrator" in prompt_text:
            reply = json.dumps(
                {
                    "acceptance_criteria": ["Architecture posted to #decisions", "Verification complete"],
                    "tasks": [
                        {
                            "id": "t1",
                            "title": "Design spec",
                            "role": "Architect",
                            "handle": "@architect-1",
                            "model_id": "lfm3-1.7b",
                            "depends_on": [],
                            "description": "List files and post spec to #decisions mentioning @builder-1",
                        },
                        {
                            "id": "t2",
                            "title": "Implement & review",
                            "role": "Builder",
                            "handle": "@builder-1",
                            "model_id": "lfm3-1.7b",
                            "depends_on": ["t1"],
                            "description": "Read board, send DM to @architect-1, complete task",
                        },
                    ],
                }
            )
        elif "verification gate" in prompt_text.lower():
            reply = json.dumps(
                {
                    "goal_achieved": True,
                    "final_summary": "Both @architect-1 and @builder-1 collaborated on the Message Board and completed all criteria.",
                    "reopen_task_ids": [],
                }
            )
        elif "You are @architect-1" in prompt_text:
            reply = json.dumps(
                {
                    "actions": [
                        {"tool": "list_files", "path": "."},
                        {
                            "tool": "post_board",
                            "channel": "#decisions",
                            "content": "Spec ready for @builder-1",
                            "mentions": ["@builder-1"],
                        },
                    ],
                    "done": True,
                    "summary": "Posted design spec to #decisions and notified @builder-1.",
                }
            )
        else:
            reply = json.dumps(
                {
                    "actions": [
                        {
                            "tool": "send_dm",
                            "to_handle": "@architect-1",
                            "content": "Received spec, implementation complete!",
                        }
                    ],
                    "done": True,
                    "summary": "Implemented solution and confirmed via DM to @architect-1.",
                }
            )

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunk = {"choices": [{"delta": {"content": reply}}]}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture(scope="module")
def mock_vllm_url():
    srv = HTTPServer(("127.0.0.1", 0), _MockVllmHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()


def test_hardware_detection():
    hw = detect_hardware(check_wsl=False)
    assert hw.cpu_cores >= 1
    assert hw.ram_total_gb > 0
    d = hw.to_dict()
    assert "gpus" in d and "ram_total_gb" in d


def test_real_reasoning_introspection_on_disk():
    # LFM3-1.7B has real enable_thinking in chat_template.jinja
    cap_lfm3 = inspect_reasoning_capabilities(None, "LiquidAI/LFM3-1.7B")
    assert cap_lfm3.supported is True
    assert cap_lfm3.mode == "toggle"
    assert cap_lfm3.levels == ["off", "thinking"]

    # Non-thinking unknown model defaults honestly to none
    cap_plain = inspect_reasoning_capabilities(None, "org/plain-base-model")
    assert cap_plain.supported is False
    assert cap_plain.levels == []


def test_capacity_calculator_scales_across_gpus():
    sample_model = {
        "id": "lfm3-1.7b",
        "name": "LFM3-1.7B",
        "quant": "W4A8",
        "context_window": 32768,
        "backend": "vllm",
        "vram_gb": 2.0,
        "n_attn_layers": 8,
        "n_kv_heads": 4,
        "head_dim": 64,
        "base_b1_tps_3060": 240.0,
        "reasoning": {"levels": ["off", "thinking"]},
    }
    hw_3060 = HardwareProfile(
        os_name="Windows",
        cpu_cores=12,
        ram_total_gb=16.0,
        ram_available_gb=10.0,
        ram_used_gb=6.0,
        gpus=[GPUInfo(0, "RTX 3060", "sm_86", 12.0, 1.0, 11.0, 360.0, 3.0)],
    )
    hw_a100 = HardwareProfile(
        os_name="Linux",
        cpu_cores=32,
        ram_total_gb=128.0,
        ram_available_gb=100.0,
        ram_used_gb=28.0,
        gpus=[GPUInfo(0, "A100 80GB", "sm_80", 80.0, 1.0, 79.0, 2039.0, 40.0)],
    )
    c3060 = compute_orchestrator_capacity(hw_3060, [sample_model], {"gpu_memory_utilization": 0.88, "kv_cache_dtype": "fp8"})
    ca100 = compute_orchestrator_capacity(hw_a100, [sample_model], {"gpu_memory_utilization": 0.88, "kv_cache_dtype": "fp8"})
    assert c3060["max_total_concurrent_subagents"] >= 1
    assert ca100["max_total_concurrent_subagents"] >= c3060["max_total_concurrent_subagents"]
    assert ca100["models"][0]["est_tps_single"] > c3060["models"][0]["est_tps_single"]


def test_loaded_only_model_selector_and_security():
    client = TestClient(app)

    # Starts with 0 loaded models
    r0 = client.get("/api/models/loaded")
    assert r0.status_code == 200
    assert r0.json()["models"] == []

    # Load one model explicitly -> appears in /api/models/loaded with real reasoning
    r_load = client.post("/api/models/load", json={"model_id": "lfm3-1.7b", "context_window": 32768})
    assert r_load.status_code == 200
    loaded = client.get("/api/models/loaded").json()["models"]
    assert len(loaded) == 1
    assert loaded[0]["id"] == "lfm3-1.7b"
    assert loaded[0]["reasoning"]["levels"] == ["off", "thinking"]

    # Unload -> disappears from /api/models/loaded
    client.post("/api/models/lfm3-1.7b/unload")
    assert client.get("/api/models/loaded").json()["models"] == []

    # Security: path traversal blocked
    r_trav = client.get("/api/harness/fs/read", params={"path": "../../Windows/System32/drivers/etc/hosts"})
    assert r_trav.status_code == 403

    # Security: proxied headers rejected
    r_prox = client.get("/api/hardware", headers={"X-Forwarded-For": "8.8.8.8"})
    assert r_prox.status_code == 403


def test_full_orchestrator_goal_and_message_board_e2e(mock_vllm_url):
    with TestClient(app) as client:
        # Point vLLM manager to our local mock vLLM endpoint
        r_cfg = client.post("/api/vllm/start", json={"mode": "external", "endpoint": mock_vllm_url})
        assert r_cfg.status_code == 200
        assert r_cfg.json()["ok"] is True

        # Enable /orchestrator -> auto-enables /goal and returns hardware capacity banner
        r_en = client.post("/api/orchestrator/enable")
        assert r_en.status_code == 200
        data = r_en.json()
        assert data["ok"] is True
        assert data["enabled"] is True
        assert data["goal_enabled"] is True
        assert "concurrent subagents" in data["message"].lower()

        # Launch a /goal session and wait for @coordinator + @architect-1 + @builder-1 to finish
        r_run = client.post("/api/orchestrator/run", json={"goal": "Verify multi-agent board collaboration"})
        assert r_run.status_code == 200
        assert r_run.json()["ok"] is True

        deadline = time.time() + 10.0
        final_status = None
        while time.time() < deadline:
            st = client.get("/api/orchestrator/status").json()
            sess = st.get("session")
            if sess and sess["status"] in ("achieved", "failed", "stopped"):
                final_status = sess
                break
            time.sleep(0.15)

        assert final_status is not None
        assert final_status["status"] == "achieved"
        channels = {m["channel"] for m in final_status["messages"]}
        assert "#all" in channels
        assert "#decisions" in channels
        assert "#dm" in channels
        assert any(m["to_handle"] == "@architect-1" for m in final_status["messages"])

        # Human interjection on the Shared Message Board
        r_hum = client.post("/api/orchestrator/message", json={"content": "@all great work!", "channel": "#all"})
        assert r_hum.status_code == 200 and r_hum.json()["ok"] is True

        # Cleanup
        client.post("/api/orchestrator/disable")
        client.post("/api/vllm/stop")


def test_openai_gateway_keys_auth_streaming_and_rate_limit(mock_vllm_url):
    from server.ult_server import api_key_manager

    with TestClient(app) as client:
        # Ensure auth is required
        client.post("/api/keys/settings", json={"require_auth": True})

        # Connect mock vLLM so lfm3-1.7b is loaded & streamable
        r_start = client.post("/api/vllm/start", json={"mode": "external", "endpoint": mock_vllm_url})
        assert r_start.status_code == 200 and r_start.json()["ok"] is True

        # 1. Missing Bearer key -> 401
        r_noauth = client.get("/v1/models")
        assert r_noauth.status_code == 401

        # 2. Generate key (rate limit 2 rpm, scoped to lfm3-1.7b)
        r_new = client.post(
            "/api/keys",
            json={"name": "PyTest Harness", "allowed_models": ["lfm3-1.7b"], "rate_limit_rpm": 3},
        )
        assert r_new.status_code == 200
        raw_key = r_new.json()["api_key"]
        key_id = r_new.json()["record"]["id"]
        assert raw_key.startswith("sk-ult-")

        # Verify plaintext key is NOT stored on disk (SHA-256 hash only)
        if api_key_manager.store_path.is_file():
            disk_txt = api_key_manager.store_path.read_text(encoding="utf-8")
            assert raw_key not in disk_txt

        auth_hdr = {"Authorization": f"Bearer {raw_key}"}

        # 3. GET /v1/models with valid key -> 200 and exposes lfm3-1.7b
        r_mod = client.get("/v1/models", headers=auth_hdr)
        assert r_mod.status_code == 200
        ids = [m["id"] for m in r_mod.json()["data"]]
        assert "lfm3-1.7b" in ids

        # 4. POST /v1/chat/completions (non-streaming) -> 200 OpenAI format
        r_chat = client.post(
            "/v1/chat/completions",
            headers=auth_hdr,
            json={"model": "lfm3-1.7b", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert r_chat.status_code == 200
        body = r_chat.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"]

        # 5. POST /v1/chat/completions (streaming SSE) -> 200 with [DONE]
        r_sse = client.post(
            "/v1/chat/completions",
            headers=auth_hdr,
            json={"model": "lfm3-1.7b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert r_sse.status_code == 200
        assert "chat.completion.chunk" in r_sse.text
        assert "data: [DONE]" in r_sse.text

        # 6. 4th request within 60s -> 429 rate limited!
        r_429 = client.get("/v1/models", headers=auth_hdr)
        assert r_429.status_code == 429

        # 7. Revoke key -> 401
        client.post(f"/api/keys/{key_id}/revoke")
        r_rev = client.get("/v1/models", headers=auth_hdr)
        assert r_rev.status_code == 401

        # Cleanup
        client.delete(f"/api/keys/{key_id}")
        client.post("/api/vllm/stop")


def test_cors_origin_and_websocket_security(monkeypatch):
    """CRITICAL-1: Cross-origin requests & WebSockets are rejected; terminal is gated & injection-proof."""
    from starlette.websockets import WebSocketDisconnect

    client = TestClient(app)

    # 1. Cross-origin POST /api/harness/terminal -> 403
    r_evil_term = client.post(
        "/api/harness/terminal",
        json={"command": "git status"},
        headers={"Origin": "https://evil.example"},
    )
    assert r_evil_term.status_code == 403
    assert r_evil_term.headers.get("access-control-allow-origin") != "*"
    assert r_evil_term.headers.get("access-control-allow-origin") != "https://evil.example"

    # 2. Cross-origin GET /api/keys -> 403
    r_evil_keys = client.get("/api/keys", headers={"Origin": "https://evil.example"})
    assert r_evil_keys.status_code == 403

    # 3. Cross-origin WebSocket /ws/chat -> rejected before accept
    with pytest.raises((WebSocketDisconnect, Exception)):
        with client.websocket_connect("/ws/chat", headers={"Origin": "https://evil.example"}):
            pass

    # 4. Allowed loopback Origin on /ws/chat -> accepted
    with client.websocket_connect("/ws/chat", headers={"Origin": "http://127.0.0.1:8765"}) as ws:
        assert ws is not None

    # 5. Terminal endpoint disabled by default (even from loopback)
    monkeypatch.delenv("ULT_ALLOW_TERMINAL", raising=False)
    r_disabled = client.post(
        "/api/harness/terminal",
        json={"command": "git --version"},
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert r_disabled.status_code == 403

    # 6. When ULT_ALLOW_TERMINAL=1, shell metacharacters & disallowed commands are blocked
    monkeypatch.setenv("ULT_ALLOW_TERMINAL", "1")
    r_inject = client.post(
        "/api/harness/terminal",
        json={"command": "git status; touch /tmp/pwned"},
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert r_inject.status_code == 200
    assert r_inject.json()["ok"] is False

    r_bypass = client.post(
        "/api/harness/terminal",
        json={"command": "powershell -EncodedCommand ZQBjAGgAbwAgADIA"},
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert r_bypass.status_code == 200
    assert r_bypass.json()["ok"] is False

    r_py_c = client.post(
        "/api/harness/terminal",
        json={"command": 'python -c "print(123)"'},
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert r_py_c.status_code == 200
    assert r_py_c.json()["ok"] is False

    # Safe allowlisted command executes with shell=False
    r_ok = client.post(
        "/api/harness/terminal",
        json={"command": "python --version"},
        headers={"Origin": "http://127.0.0.1:8765"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["ok"] is True
    assert "python" in r_ok.json()["output"].lower()


def test_vllm_manager_blocks_command_injection():
    """CRITICAL-2: vllm_manager rejects shell metacharacters and never interpolates user input into bash -lc."""
    from server.vllm_manager import VllmManager

    mgr = VllmManager()

    # 1. Injection in model name
    mgr.update_config({"model": "foo; touch /tmp/pwned"})
    with pytest.raises(ValueError):
        mgr._build_serve_command("linux_native", None)
    with pytest.raises(ValueError):
        mgr._build_serve_command("windows_wsl2", "Ubuntu-24.04")

    # 2. Single-quote escape payload in model name
    mgr.update_config({"model": "'; id; #"})
    with pytest.raises(ValueError):
        mgr._build_serve_command("windows_wsl2", "Ubuntu-24.04")

    # 3. Injection in quantization
    mgr.update_config({"model": "LiquidAI/LFM3-1.7B", "quantization": "fp8; touch /tmp/pwned"})
    with pytest.raises(ValueError):
        mgr._build_serve_command("linux_native", None)

    # 4. Injection in kv_cache_dtype
    mgr.update_config({"quantization": "", "kv_cache_dtype": "fp8 && id"})
    with pytest.raises(ValueError):
        mgr._build_serve_command("linux_native", None)

    # 5. Injection in extra_args
    mgr.update_config({"kv_cache_dtype": "fp8", "extra_args": "--dtype float16; touch /tmp/pwned"})
    with pytest.raises(ValueError):
        mgr._build_serve_command("linux_native", None)

    # 6. Clean config produces safe argv with ZERO bash -lc interpolation
    mgr.update_config({"model": "LiquidAI/LFM3-1.7B", "quantization": "fp8", "kv_cache_dtype": "fp8", "extra_args": "--dtype bfloat16"})
    cmd_linux = mgr._build_serve_command("linux_native", None)
    assert cmd_linux[0] != "bash"
    assert "serve" in cmd_linux
    assert "LiquidAI/LFM3-1.7B" in cmd_linux
    assert "--dtype" in cmd_linux and "bfloat16" in cmd_linux

    cmd_wsl = mgr._build_serve_command("windows_wsl2", "Ubuntu-24.04")
    assert cmd_wsl[:4] == ["wsl", "-d", "Ubuntu-24.04", "--"]
    # The bash -lc script must NOT contain the model name directly (passed via "$@" positional args)
    bash_idx = cmd_wsl.index("-lc")
    script = cmd_wsl[bash_idx + 1]
    assert "LiquidAI/LFM3-1.7B" not in script
    assert '"$@"' in script
    assert "LiquidAI/LFM3-1.7B" in cmd_wsl[bash_idx + 3 :]


def test_model_manager_trust_remote_code_and_qwen4_loader(monkeypatch, tmp_path):
    """HIGH-3 & HIGH-7: trust_remote_code defaults False; Qwen4 calls capture_graphs() & respects local_path."""
    import types
    from server.model_manager import LoadedModelState, ReasoningCapabilities, _allow_trust_remote_code, _init_native_engine_sync

    # HIGH-7: default False, opt-in via env or state flag
    monkeypatch.delenv("ULT_TRUST_REMOTE_CODE", raising=False)
    st = LoadedModelState(
        id="qwen4-35b-a3b",
        name="Qwen4",
        hf_id="unsloth/Qwen4-35B-A3B-GGUF",
        local_path=str(tmp_path),
        quant="UD-IQ2_S",
        quant_id="iq2_s_w2cold",
        context_window=65536,
        backend="ult_native",
        status="loading",
        vram_gb=9.5,
        ram_gb=2.5,
        n_attn_layers=10,
        n_kv_heads=2,
        head_dim=256,
        base_b1_tps_3060=85.7,
        reasoning=ReasoningCapabilities(True, "toggle", ["off", "thinking"], "thinking", "test"),
    )
    assert _allow_trust_remote_code(st) is False
    st.trust_remote_code = True
    assert _allow_trust_remote_code(st) is True
    st.trust_remote_code = False
    monkeypatch.setenv("ULT_TRUST_REMOTE_CODE", "1")
    assert _allow_trust_remote_code(st) is True
    monkeypatch.delenv("ULT_TRUST_REMOTE_CODE", raising=False)

    # HIGH-3: Qwen4 calls capture_graphs() and resolves w2_bin_path / c2f_lm_head_path from state.local_path
    w2_file = tmp_path / "cold_experts_w2.bin"
    c2f_file = tmp_path / "c2f_lm_head_r128.pt"
    w2_file.write_bytes(b"mock")
    c2f_file.write_bytes(b"mock")

    captured: dict = {}

    class _FakeQwen4Engine:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs
            captured["capture_graphs_called"] = False
            self.engine = types.SimpleNamespace(loader=types.SimpleNamespace(tokenizer="fake_tok"))

        def capture_graphs(self, capture_c2f: bool = True):
            captured["capture_graphs_called"] = True

    fake_mod = types.ModuleType("qwen4_moe.qwen4_wave17_w2cold_2graph")
    fake_mod.Qwen4Wave17W2ColdEngine = _FakeQwen4Engine
    fake_pkg = types.ModuleType("qwen4_moe")
    fake_pkg.qwen4_wave17_w2cold_2graph = fake_mod
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen4_moe", fake_pkg)
    monkeypatch.setitem(sys.modules, "qwen4_moe.qwen4_wave17_w2cold_2graph", fake_mod)

    kind, eng, tok = _init_native_engine_sync(st)
    assert kind == "qwen4_wave17"
    assert tok == "fake_tok"
    assert captured["capture_graphs_called"] is True
    assert captured["kwargs"]["w2_bin_path"] == str(w2_file)
    assert captured["kwargs"]["c2f_lm_head_path"] == str(c2f_file)
