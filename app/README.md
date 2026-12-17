# `ult` — Localhost Dashboard, Desktop App & Multi-Agent Orchestrator

Stripped, purpose-built fork of OpenRSI focused 100% on **local inference**, **automatic vLLM provisioning**, **loaded-model-only selection with real detected reasoning levels**, and a **rebuilt `/orchestrator` multi-agent swarm** with automatic `/goal` looping and a real Shared Message Board.

*(All Intelligence Factory, Post-Training, and Antigravity ACP integrations have been removed.)*

---

## Quickstart (Localhost Web Dashboard — Zero Rust Compile Required)

```bash
# 1. Install Python backend deps
pip install -r app/server/requirements.txt

# 2. Build frontend bundle (once)
cd app && npm install && npm run build && cd ..

# 3. Launch localhost dashboard at http://127.0.0.1:8765
python -u app/server/ult_server.py
# Or on Windows: double-click Launch-ULT-Web.cmd
```

## Quickstart (Native Desktop App via Tauri 2)

```bash
cd app
npm install && npm run build
cd src-tauri && cargo build --release
```
Then launch `Launch-ULT.cmd` (Windows) or `./launch-ult.sh` (Linux/macOS).

---

## Key Features

1. **Parameters Page:**
   - Live GPU VRAM, bandwidth, compute arch (`sm_XY`), host RAM, and WSL2/Linux telemetry.
   - Explicit **Load into Memory / Unload** per model (`LiquidAI/LFM3-1.7B`, `Qwen4-35B-A3B`, `Nanbeige4.3-3B`, + custom HF/GGUF models) with quantization and context window (`4K`–`128K`) controls.
   - **Automatic vLLM Setup:** One-click automated installer (Linux native or Windows WSL2 CUDA passthrough) with live streaming logs, `Start`/`Stop`, and external vLLM endpoint support.
2. **Loaded-Models-Only Selector + Real Reasoning Levels:**
   - Only models explicitly loaded in VRAM/RAM or served by vLLM appear in Workspace.
   - Dynamically inspects `chat_template.jinja` / `tokenizer_config.json` / GGUF headers to expose **only** the reasoning levels that actually exist (`Off / Thinking`, `Low / Medium / High`, `Always`, or hidden).
3. **Rebuilt `/orchestrator` Mode:**
   - Typing `/orchestrator` verifies vLLM, **automatically enables `/goal`**, and posts an automatic hardware-and-config calculated message showing the exact **max concurrent subagents, context window, and `tok/s`** for each loaded model.
   - Decomposes objectives into a dependency DAG, runs parallel subagents within hardware concurrency limits, provides a real **Shared Message Board (`#all`, `#decisions`, `#reviews`, `#dm`)** with `@mention` inbox wakeups, peer-to-peer DMs, sandboxed workspace tools, and automatic `/goal` verification rounds.
