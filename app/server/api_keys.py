"""Secure OpenAI-compatible API key manager & sliding-window RPM rate limiter for `ult`.

Keys are generated with `secrets.token_urlsafe(32)`, prefixed with `sk-ult-`,
and stored ONLY as SHA-256 hashes (never plaintext) in `.ult_api_keys.json`.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

KEYS_FILE = Path(__file__).resolve().parent / ".ult_api_keys.json"


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _mask_key(raw_key: str) -> str:
    if len(raw_key) <= 16:
        return raw_key[:6] + "..."
    return f"{raw_key[:12]}...{raw_key[-4:]}"


@dataclass
class ApiKeyRecord:
    id: str
    name: str
    prefix: str
    key_hash: str
    allowed_models: List[str] = field(default_factory=list)  # [] => all loaded models
    rate_limit_rpm: int = 60
    created_at: int = field(default_factory=lambda: int(time.time() * 1000))
    last_used_at: Optional[int] = None
    request_count: int = 0
    revoked: bool = False

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "prefix": self.prefix,
            "allowed_models": self.allowed_models,
            "rate_limit_rpm": self.rate_limit_rpm,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "request_count": self.request_count,
            "revoked": self.revoked,
        }


class ApiKeyManager:
    """Manages Bearer API keys (`sk-ult-...`), model scoping, and per-key RPM rate limiting."""

    def __init__(self, store_path: Path = KEYS_FILE) -> None:
        self.store_path = store_path
        self.require_auth: bool = True
        self._keys: Dict[str, ApiKeyRecord] = {}
        self._hash_index: Dict[str, str] = {}
        self._rate_windows: Dict[str, Deque[float]] = {}
        self._load()

    def _load(self) -> None:
        if not self.store_path.is_file():
            return
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            self.require_auth = bool(data.get("require_auth", True))
            for item in data.get("keys", []):
                rec = ApiKeyRecord(
                    id=str(item["id"]),
                    name=str(item["name"]),
                    prefix=str(item["prefix"]),
                    key_hash=str(item["key_hash"]),
                    allowed_models=list(item.get("allowed_models") or []),
                    rate_limit_rpm=int(item.get("rate_limit_rpm", 60)),
                    created_at=int(item.get("created_at", int(time.time() * 1000))),
                    last_used_at=item.get("last_used_at"),
                    request_count=int(item.get("request_count", 0)),
                    revoked=bool(item.get("revoked", False)),
                )
                self._keys[rec.id] = rec
                self._hash_index[rec.key_hash] = rec.id
        except Exception:
            pass

    def _save(self) -> None:
        payload = {
            "require_auth": self.require_auth,
            "keys": [asdict(r) for r in self._keys.values()],
        }
        try:
            self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def list_keys(self) -> List[Dict[str, Any]]:
        return [r.to_public_dict() for r in sorted(self._keys.values(), key=lambda x: x.created_at, reverse=True)]

    def set_require_auth(self, require_auth: bool) -> bool:
        self.require_auth = bool(require_auth)
        self._save()
        return self.require_auth

    def create_key(
        self,
        name: str,
        allowed_models: Optional[List[str]] = None,
        rate_limit_rpm: int = 60,
    ) -> Tuple[str, Dict[str, Any]]:
        raw_key = f"sk-ult-{secrets.token_urlsafe(32)}"
        key_hash = _hash_key(raw_key)
        rec = ApiKeyRecord(
            id=f"key-{uuid.uuid4().hex[:8]}",
            name=(name or "External Harness").strip()[:64],
            prefix=_mask_key(raw_key),
            key_hash=key_hash,
            allowed_models=[m.strip() for m in (allowed_models or []) if m.strip()],
            rate_limit_rpm=max(1, min(int(rate_limit_rpm), 10000)),
        )
        self._keys[rec.id] = rec
        self._hash_index[rec.key_hash] = rec.id
        self._save()
        return raw_key, rec.to_public_dict()

    def revoke_key(self, key_id: str) -> bool:
        rec = self._keys.get(key_id)
        if not rec:
            return False
        rec.revoked = True
        self._save()
        return True

    def delete_key(self, key_id: str) -> bool:
        rec = self._keys.pop(key_id, None)
        if not rec:
            return False
        self._hash_index.pop(rec.key_hash, None)
        self._rate_windows.pop(key_id, None)
        self._save()
        return True

    def authenticate(
        self,
        authorization_header: Optional[str],
        requested_model: Optional[str] = None,
    ) -> Tuple[bool, int, str, Optional[ApiKeyRecord]]:
        """Validate Bearer token, revocation, allowed models, and sliding-window RPM limit.

        Returns `(ok, http_status, error_message, record)`.
        """
        if not self.require_auth:
            return True, 200, "", None

        if not authorization_header:
            return False, 401, "Missing Authorization header. Expected: Authorization: Bearer sk-ult-...", None

        parts = authorization_header.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False, 401, "Invalid Authorization header format. Expected: Bearer <api_key>", None

        raw_key = parts[1].strip()
        key_id = self._hash_index.get(_hash_key(raw_key))
        if not key_id or key_id not in self._keys:
            return False, 401, "Invalid API key.", None

        rec = self._keys[key_id]
        if rec.revoked:
            return False, 401, "API key has been revoked.", None

        # Sliding 60-second rate limit check
        now = time.monotonic()
        win = self._rate_windows.setdefault(rec.id, deque())
        while win and (now - win[0]) > 60.0:
            win.popleft()
        if len(win) >= rec.rate_limit_rpm:
            return False, 429, f"Rate limit exceeded ({rec.rate_limit_rpm} req/min).", rec
        win.append(now)

        if requested_model and rec.allowed_models:
            if requested_model not in rec.allowed_models:
                return False, 403, f"API key is not authorized for model '{requested_model}'.", rec

        rec.request_count += 1
        rec.last_used_at = int(time.time() * 1000)
        self._save()
        return True, 200, "", rec
