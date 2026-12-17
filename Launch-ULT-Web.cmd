@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "ULT_WORKSPACE=%ROOT%"
set "ULT_PORT=8765"

echo [ult] Starting local inference & orchestrator server on http://127.0.0.1:%ULT_PORT% ...
start "" http://127.0.0.1:%ULT_PORT%
python -u "%ROOT%\app\server\ult_server.py"
endlocal
