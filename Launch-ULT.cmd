@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "ULT_WORKSPACE=%ROOT%"
set "ULT_PORT=8765"

set "BIN=%ROOT%\app\src-tauri\target\release\ult.exe"
if exist "%BIN%" (
  echo [ult] Launching native desktop app...
  start "" "%BIN%"
  exit /b 0
)

echo [ult] Native Tauri binary not built yet — launching localhost web dashboard at http://127.0.0.1:%ULT_PORT%
echo [ult] (To build native desktop app: cd app && npm install && npm run build && cd src-tauri && cargo build --release)
start "" http://127.0.0.1:%ULT_PORT%
python -u "%ROOT%\app\server\ult_server.py"
endlocal
