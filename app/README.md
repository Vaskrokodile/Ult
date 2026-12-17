# `ult` — Localhost Dashboard, Desktop App, Multi-Agent Orchestrator & OpenAI API Gateway

Stripped, purpose-built fork of OpenRSI redesigned with a `pingdotgg/t3code`-inspired **Liquid-Glass + Navy ASCII Black Hole** UI, focused 100% on **local GPU inference**, **automatic vLLM provisioning**, **loaded-model-only selection with real detected reasoning levels**, a **rebuilt `/orchestrator` multi-agent swarm**, and an **OpenAI-compatible `/v1` API Gateway**.

*(All Intelligence Factory, Post-Training, and Antigravity ACP integrations have been completely removed.)*

---

## Quickstart — Localhost Web Dashboard (Instant, Zero Rust Build Required)

```bash
# 1. Install Python backend dependencies
pip install -r app/server/requirements.txt

# 2. Build frontend bundle (once)
cd app && npm install && npm run build && cd ..

# 3. Launch localhost dashboard at http://127.0.0.1:8765
python -u app/server/ult_server.py
# Or on Windows: double-click Launch-ULT-Web.cmd
```

## Quickstart — Native Desktop App (Tauri 2)

```bash
cd app
npm install && npm run build
cd src-tauri && cargo build --release
```
Then launch `Launch-ULT.cmd` (Windows) or `./launch-ult.sh` (Linux/macOS).

---

## Complete Feature Suite

1. **Workspace Coding-Agent Harness (`WorkspaceView.tsx` + `T3Composer.tsx` + `ReasoningOrb.tsx`):**
   - Multi-thread collapsible liquid-glass sidebar with galaxy blue-purple bottom bloom and Dark/Light toggle.
   - **Loaded-Models-Only Selector + Real Reasoning Levels:** Dynamically reads `chat_template.jinja` / `tokenizer_config.json` / GGUF headers to show **only** real supported reasoning levels (`Off / Thinking`, `Low / Medium / High`, `Always`, or hidden).
   - **Animated Reasoning Orb + Step Breakdown:** Live orbital thinking indicator with elapsed timer and structured step-by-step timeline of reasoning + executed workspace tools.
   - **Agent Mode (`Agent` / `Chat` toggle):** Sandboxed workspace tools (`list_files`, `read_file`, `search_code`, `write_file`, `edit_file`, `run_command`) + collapsible bottom Terminal drawer + slide-over right `Files` & `Orchestrator` panel.
2. **Parameters & Compute Studio (`ParametersView.tsx`):**
   - Radial SVG gauges for live **GPU VRAM** and **Host RAM**, active silicon specs (`sm_arch`, bandwidth, L2), and vLLM environment detection.
   - Explicit **Load into Memory / Unload** for all 3 native `ult` CUDA megakernel engines (`LFM3-1.7B` `PolyInferEngine`, `Qwen4-35B-A3B` `Qwen4Wave17W2ColdEngine`, `Nanbeige4.3-3B` `NanbeigeEngine`) + custom HF/GGUF models, with quantization and interactive `4K`–`128K` context pills.
   - **Automatic vLLM Setup:** One-click automated installer for Linux native or Windows WSL2 CUDA passthrough with live streaming log console, `Launch` / `Stop`, and external vLLM endpoint URL support.
3. **Rebuilt `/orchestrator` + Auto `/goal` + Shared Message Board (`orchestrator.py` + `T3RightPanel.tsx`):**
   - Typing `/orchestrator` verifies vLLM, **automatically enables `/goal`**, and posts a hardware-and-config calculated capacity table (max concurrent subagents, context window, per-agent & aggregate `tok/s`).
   - Coordinator DAG decomposition, per-model concurrency semaphores, real **Shared Message Board (`#all`, `#decisions`, `#reviews`, `#dm`)** with `@mention` inbox wakeups, peer-to-peer DMs, human interjection, and automatic `/goal` verification loops.
4. **Kanban Task Board (`BoardView.tsx`):**
   - 4 hairline-separated columns (`Working`, `Needs you`, `In review`, `Ready to merge`) with liquid-glass task cards synced live to Orchestrator DAG tasks, `+ Task` creation, one-click emerald `Merge`, and `Archived sessions` tracking.
5. **OpenAI-Compatible `/v1` API Gateway & API Keys Panel (`api_keys.py` + `ApiGatewayView.tsx`):**
   - Exposes `GET /v1/models`, `POST /v1/chat/completions` (`stream: true` SSE & `stream: false`, with `reasoning_content`), and `POST /v1/completions` at `http://127.0.0.1:8765/v1`.
   - Cryptographic `sk-ult-...` Bearer keys stored **only as SHA-256 hashes** on disk (`.ult_api_keys.json`, gitignored), per-key Allowed Models scoping, sliding-window RPM rate limiter (`429`), Revoke/Delete, copy-ready **cURL / Python `openai` SDK / Cursor & Cline** snippets, and a built-in Live Gateway Tester.

---

## Verification

```bash
# Backend, Orchestrator, Security & OpenAI Gateway test suite (6/6)
python -m pytest -v app/server/test_ult_server.py

# Frontend TypeScript + Vite production build
cd app && npm run build

# Tauri 2 native desktop shell check
cd app/src-tauri && cargo check
```
