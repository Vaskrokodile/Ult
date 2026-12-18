"""Environment-driven runtime & path configuration for the ULT Python SDK.

All paths are resolved from environment variables with portable platform defaults —
zero hardcoded drive letters or machine-specific directories.
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _repo_root() -> Path:
    """Return the repository root inferred from this file's location."""
    # python/ult/config.py -> parents[2] is repo root
    return Path(__file__).resolve().parents[2]


def _default_lib_name() -> str:
    if sys.platform == "win32":
        return "ult_kernels.dll"
    if sys.platform == "darwin":
        return "libult_kernels.dylib"
    return "libult_kernels.so"


def resolve_lib_path(explicit: Optional[str | Path] = None) -> Path:
    """Resolve the AOT-compiled `ult_kernels` shared library path.

    Resolution order:
    1. Explicit argument
    2. ``ULT_LIB_PATH`` environment variable
    3. Standard CMake build output locations relative to the repo root
    """
    if explicit is not None:
        return Path(explicit).expanduser().resolve()

    env_path = os.environ.get("ULT_LIB_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()

    lib_name = _default_lib_name()
    root = _repo_root()
    candidates = [
        root / "build" / "bin" / lib_name,
        root / "build" / "bin" / "Release" / lib_name,
        root / "build" / "Release" / lib_name,
        root / "build" / lib_name,
        Path(__file__).resolve().parent / lib_name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _default_models_dir() -> Path:
    env_dir = os.environ.get("ULT_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "ult" / "models"


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("ULT_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    hf_cache = os.environ.get("HF_HUB_CACHE")
    if hf_cache:
        return Path(hf_cache).expanduser()
    return Path.home() / ".cache" / "ult"


def _default_tmp_dir() -> Path:
    env_dir = os.environ.get("ULT_TMP_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path(tempfile.gettempdir()) / "ult"


@dataclass(frozen=True)
class UltConfig:
    """Immutable runtime configuration for ULT."""

    models_dir: Path
    cache_dir: Path
    lib_path: Path
    tmp_dir: Path
    repo_root: Path

    @classmethod
    def from_env(cls) -> "UltConfig":
        return cls(
            models_dir=_default_models_dir(),
            cache_dir=_default_cache_dir(),
            lib_path=resolve_lib_path(),
            tmp_dir=_default_tmp_dir(),
            repo_root=_repo_root(),
        )


def get_config() -> UltConfig:
    """Build a fresh :class:`UltConfig` from the current process environment."""
    return UltConfig.from_env()


def resolve_model_path(model_name_or_path: str | Path, config: Optional[UltConfig] = None) -> Path:
    """Resolve a model directory/file either directly or relative to ``ULT_MODELS_DIR``."""
    p = Path(model_name_or_path).expanduser()
    if p.exists():
        return p.resolve()
    cfg = config if config is not None else get_config()
    candidate = cfg.models_dir / model_name_or_path
    return candidate
