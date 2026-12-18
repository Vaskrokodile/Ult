"""Full automatic vLLM installer, configurator, and process lifecycle manager for `ult`.

Supports:
1. Linux native (`uv`/`python3 -m venv` -> `.venv-vllm` -> `vllm serve`)
2. Windows via WSL2 CUDA passthrough (`wsl -d <distro> -- ...` -> `~/ult-vllm-venv` -> `vllm serve --host 0.0.0.0`)
3. External / remote vLLM endpoint (`http://127.0.0.1:8000` or remote GPU pod URL)
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional
from urllib import request as urllib_request

from .hardware import HardwareProfile, detect_hardware

REPO_ROOT = Path(__file__).resolve().parents[2]
LINUX_VENV_DIR = REPO_ROOT / ".venv-vllm"
WSL_VENV_PATH = "$HOME/ult-vllm-venv"

_SHELL_META_RE = re.compile(r"[;|&$`><\r\n\x00]")
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9_./:\\ -]+$")
_SAFE_DISTRO_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ALLOWED_QUANTIZATIONS = frozenset({
    "",
    "fp8",
    "awq",
    "gptq",
    "bitsandbytes",
    "marlin",
    "gptq_marlin",
    "awq_marlin",
    "fp8_e4m3",
    "compressed-tensors",
    "experts_int8",
    "gguf",
})
_ALLOWED_KV_CACHE_DTYPES = frozenset({"auto", "fp8", "fp8_e5m2", "fp8_e4m3"})


def _win_to_wsl_path(win_path: str) -> str:
    """Convert `E:\\models\\foo` -> `/mnt/e/models/foo` for WSL2 vLLM commands."""
    p = win_path.strip()
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:].replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{rest}"
    return p


@dataclass
class VllmConfig:
    enabled: bool = False
    mode: str = "auto"  # "auto" | "external"
    endpoint: str = "http://127.0.0.1:8000"
    port: int = 8000
    model: str = "LiquidAI/LFM3-1.7B"
    quantization: str = ""  # "", "fp8", "awq", "gptq", "bitsandbytes"
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.88
    kv_cache_dtype: str = "fp8"  # "auto" | "fp8"
    enable_prefix_caching: bool = True
    max_num_seqs: int = 32
    trust_remote_code: bool = False
    wsl_distro: Optional[str] = None
    extra_args: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VllmManager:
    """Manages automated vLLM installation, startup, health checks, and live log streaming."""

    def __init__(
        self,
        emit_event: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
    ) -> None:
        self._emit_event = emit_event
        self.config = VllmConfig()
        self._logs: Deque[str] = deque(maxlen=400)
        self._install_task: Optional[asyncio.Task[None]] = None
        self._installing: bool = False
        self._install_ok: Optional[bool] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._vllm_version: Optional[str] = None
        self._installed: bool = False
        self._served_models: List[str] = []
        self._healthy: bool = False
        self._last_error: Optional[str] = None

    async def _log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        entry = f"[{ts}] {line.rstrip()}"
        self._logs.append(entry)
        if self._emit_event:
            await self._emit_event("vllm_log", {"line": entry})

    def _detect_platform_mode(self, hw: HardwareProfile) -> str:
        if self.config.mode == "external":
            return "external_endpoint"
        if platform.system().lower() == "linux":
            return "linux_native"
        if platform.system().lower() == "windows":
            if hw.wsl_available:
                return "windows_wsl2"
            return "windows_no_wsl"
        return "external_endpoint"

    def _probe_installed_sync(self, platform_mode: str, distro: Optional[str]) -> tuple[bool, Optional[str]]:
        try:
            if platform_mode == "linux_native":
                py = LINUX_VENV_DIR / "bin" / "python"
                exe = str(py) if py.exists() else shutil.which("python3") or "python3"
                res = subprocess.run(
                    [exe, "-c", "import vllm; print(vllm.__version__)"],
                    capture_output=True,
                    text=True,
                    timeout=6,
                )
                if res.returncode == 0 and res.stdout.strip():
                    return True, res.stdout.strip().splitlines()[-1]
            elif platform_mode == "windows_wsl2" and distro:
                if not _SAFE_DISTRO_RE.fullmatch(distro):
                    return False, None
                res = subprocess.run(
                    [
                        "wsl",
                        "-d",
                        distro,
                        "--",
                        "bash",
                        "-lc",
                        f"if [ -x {WSL_VENV_PATH}/bin/python ]; then {WSL_VENV_PATH}/bin/python -c 'import vllm; print(vllm.__version__)'; else python3 -c 'import vllm; print(vllm.__version__)'; fi",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                if res.returncode == 0 and res.stdout.strip():
                    return True, res.stdout.strip().splitlines()[-1]
        except Exception:
            pass
        return False, None

    def _probe_endpoint_sync(self, endpoint: str) -> tuple[bool, List[str]]:
        base = endpoint.rstrip("/")
        url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
        try:
            with urllib_request.urlopen(url, timeout=2.5) as resp:
                if resp.status != 200:
                    return False, []
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                models = [str(m.get("id")) for m in data.get("data", []) if m.get("id")]
                return True, models
        except Exception:
            return False, []

    async def get_status(self, hw: Optional[HardwareProfile] = None, probe_install: bool = False) -> Dict[str, Any]:
        hw = hw or detect_hardware(check_wsl=True)
        pmode = self._detect_platform_mode(hw)
        distro = self.config.wsl_distro or hw.wsl_default_distro

        if probe_install or (not self._installed and pmode in ("linux_native", "windows_wsl2")):
            inst, ver = await asyncio.to_thread(self._probe_installed_sync, pmode, distro)
            self._installed = inst
            self._vllm_version = ver

        endpoint = (
            self.config.endpoint
            if self.config.mode == "external"
            else f"http://127.0.0.1:{self.config.port}"
        )
        healthy, served = await asyncio.to_thread(self._probe_endpoint_sync, endpoint)
        self._healthy = healthy
        self._served_models = served

        running = bool(
            (self._proc is not None and self._proc.returncode is None) or healthy
        )

        return {
            "platform_mode": pmode,
            "wsl_distro": distro,
            "wsl_cuda_available": hw.wsl_cuda_available,
            "installed": self._installed,
            "vllm_version": self._vllm_version,
            "installing": self._installing,
            "install_ok": self._install_ok,
            "running": running,
            "healthy": healthy,
            "endpoint": endpoint,
            "served_models": served,
            "last_error": self._last_error,
            "config": self.config.to_dict(),
            "recent_logs": list(self._logs)[-80:],
        }

    def update_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        for k, v in patch.items():
            if hasattr(self.config, k) and v is not None:
                cur = getattr(self.config, k)
                if isinstance(cur, bool):
                    setattr(self.config, k, bool(v))
                elif isinstance(cur, int):
                    setattr(self.config, k, int(v))
                elif isinstance(cur, float):
                    setattr(self.config, k, float(v))
                else:
                    setattr(self.config, k, str(v))
        return self.config.to_dict()

    async def start_auto_setup(self, hw: Optional[HardwareProfile] = None) -> Dict[str, Any]:
        """Kick off real asynchronous vLLM installation (Linux native or Windows WSL2)."""
        if self._installing:
            return {"ok": True, "status": "already_installing"}

        hw = hw or detect_hardware(check_wsl=True)
        pmode = self._detect_platform_mode(hw)
        distro = self.config.wsl_distro or hw.wsl_default_distro

        if pmode == "windows_no_wsl":
            msg = (
                "vLLM requires Linux/CUDA. On Windows, install WSL2 Ubuntu first "
                "(`wsl --install -d Ubuntu-24.04`), then click Auto-Install vLLM again, "
                "or connect an External vLLM Endpoint URL."
            )
            self._last_error = msg
            await self._log(f"ERROR: {msg}")
            return {"ok": False, "error": msg}

        self._installing = True
        self._install_ok = None
        self._last_error = None
        self._install_task = asyncio.create_task(self._run_setup_job(pmode, distro))
        return {"ok": True, "status": "started", "platform_mode": pmode, "wsl_distro": distro}

    async def _run_setup_job(self, pmode: str, distro: Optional[str]) -> None:
        try:
            await self._log(f"Starting automated vLLM setup (mode={pmode}, distro={distro or 'native'})...")
            if pmode == "linux_native":
                cmd = [
                    "bash",
                    "-lc",
                    (
                        f"set -e; "
                        f"if command -v uv >/dev/null 2>&1; then "
                        f"  uv venv '{LINUX_VENV_DIR}' --python 3.12 || uv venv '{LINUX_VENV_DIR}'; "
                        f"  uv pip install --python '{LINUX_VENV_DIR}/bin/python' -U vllm huggingface_hub; "
                        f"else "
                        f"  python3 -m venv '{LINUX_VENV_DIR}'; "
                        f"  '{LINUX_VENV_DIR}/bin/pip' install -U pip vllm huggingface_hub; "
                        f"fi; "
                        f"'{LINUX_VENV_DIR}/bin/python' -c 'import vllm; print(\"vLLM ready:\", vllm.__version__)'"
                    ),
                ]
            else:
                assert distro is not None
                if not _SAFE_DISTRO_RE.fullmatch(distro):
                    raise ValueError(f"Invalid WSL distro name: {distro!r}")
                cmd = [
                    "wsl",
                    "-d",
                    distro,
                    "--",
                    "bash",
                    "-lc",
                    (
                        "set -e; "
                        "nvidia-smi -L || echo '[warn] nvidia-smi not visible inside WSL2'; "
                        f"if command -v uv >/dev/null 2>&1; then "
                        f"  uv venv {WSL_VENV_PATH} --python 3.12 || uv venv {WSL_VENV_PATH}; "
                        f"  uv pip install --python {WSL_VENV_PATH}/bin/python -U vllm huggingface_hub; "
                        f"else "
                        f"  python3 -m venv {WSL_VENV_PATH}; "
                        f"  {WSL_VENV_PATH}/bin/pip install -U pip vllm huggingface_hub; "
                        f"fi; "
                        f"{WSL_VENV_PATH}/bin/python -c 'import vllm; print(\"vLLM ready:\", vllm.__version__)'"
                    ),
                ]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                await self._log(raw.decode("utf-8", errors="replace"))
            rc = await proc.wait()
            if rc == 0:
                self._installed = True
                self._install_ok = True
                inst, ver = await asyncio.to_thread(self._probe_installed_sync, pmode, distro)
                self._vllm_version = ver
                await self._log(f"SUCCESS: vLLM setup complete (version={ver or 'installed'}).")
            else:
                self._install_ok = False
                self._last_error = f"vLLM installer exited with code {rc}"
                await self._log(f"ERROR: {self._last_error}")
        except Exception as exc:
            self._install_ok = False
            self._last_error = str(exc)
            await self._log(f"ERROR: {exc}")
        finally:
            self._installing = False
            if self._emit_event:
                await self._emit_event("vllm_status_changed", {"installed": self._installed, "ok": self._install_ok})

    def _build_serve_command(self, pmode: str, distro: Optional[str]) -> List[str]:
        """Validate all vLLM launch arguments and construct an injection-proof argv list."""
        model_arg = self.config.model.strip()
        if not model_arg or model_arg.startswith("-"):
            raise ValueError(f"Invalid model identifier: {model_arg!r}")
        if _SHELL_META_RE.search(model_arg) or not _SAFE_MODEL_RE.fullmatch(model_arg):
            raise ValueError(f"Unsafe characters in model identifier: {model_arg!r}")
        if pmode == "windows_wsl2" and (":\\" in model_arg or ":/" in model_arg):
            model_arg = _win_to_wsl_path(model_arg)

        port = int(self.config.port)
        if not (1 <= port <= 65535):
            raise ValueError(f"Invalid port: {port}")
        max_model_len = int(self.config.max_model_len)
        if not (128 <= max_model_len <= 1048576):
            raise ValueError(f"Invalid max_model_len: {max_model_len}")
        gpu_util = float(self.config.gpu_memory_utilization)
        if not (0.05 <= gpu_util <= 1.0):
            raise ValueError(f"Invalid gpu_memory_utilization: {gpu_util}")
        max_num_seqs = int(self.config.max_num_seqs)
        if not (1 <= max_num_seqs <= 1024):
            raise ValueError(f"Invalid max_num_seqs: {max_num_seqs}")

        quant = self.config.quantization.strip().lower()
        if quant not in _ALLOWED_QUANTIZATIONS:
            raise ValueError(f"Unsupported or unsafe quantization value: {self.config.quantization!r}")

        kv_dtype = self.config.kv_cache_dtype.strip().lower()
        if kv_dtype not in _ALLOWED_KV_CACHE_DTYPES:
            raise ValueError(f"Unsupported or unsafe kv_cache_dtype value: {self.config.kv_cache_dtype!r}")

        vllm_argv: List[str] = [
            "serve",
            model_arg,
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            f"{gpu_util:.2f}",
            "--max-num-seqs",
            str(max_num_seqs),
        ]
        if quant:
            vllm_argv.extend(["--quantization", quant])
        if kv_dtype and kv_dtype != "auto":
            vllm_argv.extend(["--kv-cache-dtype", kv_dtype])
        if self.config.enable_prefix_caching:
            vllm_argv.append("--enable-prefix-caching")
        if self.config.trust_remote_code or os.environ.get("ULT_TRUST_REMOTE_CODE", "0") == "1":
            vllm_argv.append("--trust-remote-code")

        raw_extra = self.config.extra_args.strip()
        if raw_extra:
            if _SHELL_META_RE.search(raw_extra):
                raise ValueError("Shell metacharacters are forbidden in extra_args")
            try:
                extra_tokens = shlex.split(raw_extra, posix=True)
            except ValueError as exc:
                raise ValueError(f"Invalid extra_args syntax: {exc}") from exc
            for tok in extra_tokens:
                if _SHELL_META_RE.search(tok):
                    raise ValueError(f"Unsafe token in extra_args: {tok!r}")
            vllm_argv.extend(extra_tokens)

        if pmode == "linux_native":
            venv_bin = LINUX_VENV_DIR / "bin" / "vllm"
            vllm_bin = str(venv_bin) if venv_bin.exists() else (shutil.which("vllm") or "vllm")
            return [vllm_bin, *vllm_argv]

        if not distro or not _SAFE_DISTRO_RE.fullmatch(distro):
            raise ValueError(f"Invalid WSL distro name: {distro!r}")

        # Pass all vLLM args as positional parameters ("$@") — NEVER interpolate into bash -lc!
        hf_home_wsl = os.environ.get("ULT_WSL_HF_HOME", "").strip()
        if hf_home_wsl:
            if _SHELL_META_RE.search(hf_home_wsl):
                raise ValueError("Unsafe characters in ULT_WSL_HF_HOME")
            wsl_script = f'export HF_HOME={shlex.quote(hf_home_wsl)}; exec "$HOME/ult-vllm-venv/bin/vllm" "$@"'
        else:
            wsl_script = 'exec "$HOME/ult-vllm-venv/bin/vllm" "$@"'
        return ["wsl", "-d", distro, "--", "bash", "-lc", wsl_script, "--", *vllm_argv]

    async def start_server(
        self,
        override_config: Optional[Dict[str, Any]] = None,
        hw: Optional[HardwareProfile] = None,
    ) -> Dict[str, Any]:
        """Start `vllm serve` using configured parameters (or connect to external endpoint)."""
        if override_config:
            self.update_config(override_config)
        self.config.enabled = True
        hw = hw or detect_hardware(check_wsl=True)
        pmode = self._detect_platform_mode(hw)
        distro = self.config.wsl_distro or hw.wsl_default_distro

        if pmode == "external_endpoint":
            healthy, served = await asyncio.to_thread(self._probe_endpoint_sync, self.config.endpoint)
            self._healthy = healthy
            self._served_models = served
            if not healthy:
                self._last_error = f"External vLLM endpoint unreachable: {self.config.endpoint}"
                return {"ok": False, "error": self._last_error}
            await self._log(f"Connected to external vLLM endpoint {self.config.endpoint} (models={served})")
            return {"ok": True, "endpoint": self.config.endpoint, "served_models": served}

        if pmode == "windows_no_wsl":
            return {
                "ok": False,
                "error": "WSL2 is not installed. Install WSL2 Ubuntu or configure an External vLLM Endpoint.",
            }

        await self.stop_server()
        self._last_error = None

        try:
            cmd = self._build_serve_command(pmode, distro)
        except ValueError as exc:
            self._last_error = str(exc)
            await self._log(f"ERROR validating vLLM launch config: {exc}")
            return {"ok": False, "error": str(exc)}

        await self._log(
            f"Launching vLLM: model={self.config.model.strip()} port={self.config.port} ctx={self.config.max_model_len}"
        )

        try:
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            asyncio.create_task(self._pump_proc_logs(self._proc))
        except Exception as exc:
            self._last_error = str(exc)
            await self._log(f"ERROR launching vLLM: {exc}")
            return {"ok": False, "error": str(exc)}

        return {
            "ok": True,
            "status": "starting",
            "endpoint": f"http://127.0.0.1:{self.config.port}",
        }

    async def _pump_proc_logs(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                await self._log(raw.decode("utf-8", errors="replace"))
        except Exception:
            pass
        rc = await proc.wait()
        await self._log(f"vLLM process exited (code={rc}).")
        if self._emit_event:
            await self._emit_event("vllm_status_changed", {"running": False, "returncode": rc})

    async def stop_server(self) -> Dict[str, Any]:
        if self._proc is not None and self._proc.returncode is None:
            try:
                self._proc.terminate()
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    self._proc.kill()
            except Exception:
                pass
            await self._log("Stopped managed vLLM server.")
        self._proc = None
        self._healthy = False
        self._served_models = []
        return {"ok": True}
