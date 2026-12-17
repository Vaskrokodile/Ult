#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ULT_WORKSPACE="$ROOT"
export ULT_PORT="${ULT_PORT:-8765}"

BIN="$ROOT/app/src-tauri/target/release/ult"
if [ -x "$BIN" ]; then
  exec "$BIN"
fi

echo "[ult] Starting localhost dashboard at http://127.0.0.1:$ULT_PORT"
exec python3 -u "$ROOT/app/server/ult_server.py"
