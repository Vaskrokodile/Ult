import { useEffect, useRef, useState } from 'react';
import {
  Brain,
  ChevronLeft,
  FileCode2,
  Folder,
  FolderOpen,
  Network,
  Play,
  SlidersHorizontal,
  Terminal,
  Wrench,
  Zap,
} from 'lucide-react';
import { ultApi, WS_BASE } from '../lib/api';
import type {
  LoadedModelDTO,
  OrchestratorStatusDTO,
  ThreadTurn,
  ViewMode,
  WorkspaceToolCallDTO,
} from '../types';
import { CommandChatbox } from './CommandChatbox';
import { OrchestratorPanel } from './OrchestratorPanel';
import { RichMarkdown } from './RichMarkdown';

interface WorkspaceViewProps {
  loadedModels: LoadedModelDTO[];
  orchestrator: OrchestratorStatusDTO;
  onNavigate: (view: ViewMode) => void;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function WorkspaceView({
  loadedModels,
  orchestrator,
  onNavigate,
  onRefreshAll,
  onToast,
}: WorkspaceViewProps) {
  const [turns, setTurns] = useState<ThreadTurn[]>([
    {
      id: 'welcome',
      role: 'system',
      text:
        '### Welcome to `ult` — Full Local Coding Harness\n\n' +
        '1. Open **Parameters** to load local models (`LFM3-1.7B`, `Qwen4-35B-A3B`, `Nanbeige4.3-3B`) into VRAM/RAM or auto-install **vLLM**.\n' +
        '2. **Agent Harness ON** lets your local model inspect files, edit code, and run sandboxed terminal commands directly in this workspace.\n' +
        '3. Type **`/orchestrator`** once vLLM is running to launch parallel multi-agent swarms + **`/goal`** + the live **Shared Message Board**.\n' +
        '4. Open **API Keys** to expose your loaded local models as an OpenAI-compatible `/v1` endpoint for Cursor, Cline, or OpenCode.',
      runStatus: 'complete',
      timestamp: Date.now(),
    },
  ]);

  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [reasoningLevel, setReasoningLevel] = useState<string>('thinking');
  const [agentMode, setAgentMode] = useState<boolean>(true);
  const [composer, setComposer] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [showOrchPane, setShowOrchPane] = useState(false);

  // Left Workspace Explorer & Integrated Terminal
  const [showExplorer, setShowExplorer] = useState(true);
  const [cwdPath, setCwdPath] = useState('.');
  const [fsEntries, setFsEntries] = useState<Array<{ name: string; is_dir: boolean; path: string }>>([]);
  const [previewFile, setPreviewFile] = useState<{ path: string; content: string } | null>(null);
  const [termCmd, setTermCmd] = useState('');
  const [termOut, setTermOut] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    ultApi
      .listFiles(cwdPath)
      .then((res) => setFsEntries(res.entries))
      .catch(() => {});
  }, [cwdPath]);

  useEffect(() => {
    if (loadedModels.length === 0) {
      setSelectedModelId('');
      return;
    }
    const stillLoaded = loadedModels.find((m) => m.id === selectedModelId);
    const next = stillLoaded ?? loadedModels[0];
    setSelectedModelId(next.id);
    if (next.reasoning?.supported) {
      setReasoningLevel((prev) =>
        next.reasoning.levels.includes(prev) ? prev : next.reasoning.default
      );
    } else {
      setReasoningLevel('none');
    }
  }, [loadedModels, selectedModelId]);

  useEffect(() => {
    if (orchestrator.enabled) {
      setShowOrchPane(true);
    }
  }, [orchestrator.enabled]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' });
  }, [turns]);

  const appendTurn = (turn: ThreadTurn) => setTurns((prev) => [...prev, turn]);

  const handleStopStreaming = () => {
    wsRef.current?.close();
    wsRef.current = null;
    setIsStreaming(false);
  };

  const handleOpenFile = async (relPath: string) => {
    try {
      const res = await ultApi.readFile(relPath);
      setPreviewFile({ path: res.path, content: res.content });
    } catch (e) {
      onToast(`Cannot read file: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const handleRunTerm = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!termCmd.trim()) return;
    try {
      const res = await ultApi.runTerminal(termCmd.trim());
      setTermOut(res.output || res.error || `(exit ${res.returncode ?? 0})`);
    } catch (err) {
      setTermOut(String(err));
    }
  };

  const handleSubmit = async (rawPrompt: string) => {
    const prompt = rawPrompt.trim();
    if (!prompt) return;
    setComposer('');

    if (prompt === '/parameters') {
      onNavigate('parameters');
      return;
    }
    if (prompt === '/clear') {
      setTurns([]);
      return;
    }
    if (prompt === '/stop') {
      handleStopStreaming();
      await ultApi.stopOrchestrator();
      onToast('Stopped active stream / orchestrator goal');
      return;
    }
    if (prompt === '/checks') {
      appendTurn({ id: `u-${Date.now()}`, role: 'user', text: prompt, timestamp: Date.now() });
      const res = await ultApi.runTerminal('git status --short');
      appendTurn({
        id: `a-${Date.now()}`,
        role: 'assistant',
        text: `\`\`\`\n${res.output || '(clean working tree)'}\n\`\`\``,
        runStatus: 'complete',
        timestamp: Date.now(),
      });
      return;
    }
    if (prompt.toLowerCase() === '/orchestrator off') {
      appendTurn({ id: `u-${Date.now()}`, role: 'user', text: prompt, timestamp: Date.now() });
      await ultApi.disableOrchestrator();
      setShowOrchPane(false);
      await onRefreshAll();
      appendTurn({
        id: `a-${Date.now()}`,
        role: 'assistant',
        text: 'Orchestrator mode and `/goal` loop have been disabled.',
        runStatus: 'complete',
        timestamp: Date.now(),
      });
      return;
    }
    if (prompt.toLowerCase() === '/orchestrator' || prompt.toLowerCase().startsWith('/orchestrator ')) {
      appendTurn({ id: `u-${Date.now()}`, role: 'user', text: prompt, timestamp: Date.now() });
      try {
        const res = await ultApi.enableOrchestrator();
        await onRefreshAll();
        if (!res.ok) {
          appendTurn({
            id: `a-${Date.now()}`,
            role: 'assistant',
            text: res.message,
            requiresVllmAction: Boolean(res.requires_vllm),
            runStatus: 'complete',
            timestamp: Date.now(),
          });
          return;
        }
        setShowOrchPane(true);
        appendTurn({
          id: `a-${Date.now()}`,
          role: 'assistant',
          text: res.message,
          runStatus: 'complete',
          timestamp: Date.now(),
        });
        const inlineGoal = prompt.slice('/orchestrator'.length).trim();
        if (inlineGoal) {
          await ultApi.runOrchestratorGoal({
            goal: inlineGoal,
            coordinator_model_id: selectedModelId || undefined,
          });
        }
      } catch (e) {
        appendTurn({
          id: `a-${Date.now()}`,
          role: 'assistant',
          text: `Failed to enable orchestrator: ${e instanceof Error ? e.message : String(e)}`,
          runStatus: 'error',
          timestamp: Date.now(),
        });
      }
      return;
    }

    if (orchestrator.enabled) {
      appendTurn({ id: `u-${Date.now()}`, role: 'user', text: prompt, timestamp: Date.now() });
      const res = await ultApi.runOrchestratorGoal({
        goal: prompt,
        coordinator_model_id: selectedModelId || undefined,
      });
      if (!res.ok) {
        appendTurn({
          id: `a-${Date.now()}`,
          role: 'assistant',
          text: res.error || 'Could not start orchestrator goal.',
          runStatus: 'error',
          timestamp: Date.now(),
        });
      } else {
        setShowOrchPane(true);
        appendTurn({
          id: `a-${Date.now()}`,
          role: 'assistant',
          text: `Launched autonomous **\`/goal\`** swarm for: *"${prompt}"*. Watch the live Subagent Roster & Shared Message Board on the right.`,
          runStatus: 'complete',
          timestamp: Date.now(),
        });
      }
      return;
    }

    if (!selectedModelId) {
      appendTurn({
        id: `a-${Date.now()}`,
        role: 'assistant',
        text: 'No model is currently loaded. Open **Parameters** to load a model into VRAM/RAM or start vLLM.',
        requiresVllmAction: true,
        runStatus: 'complete',
        timestamp: Date.now(),
      });
      return;
    }

    const userTurn: ThreadTurn = {
      id: `u-${Date.now()}`,
      role: 'user',
      text: prompt,
      timestamp: Date.now(),
    };
    const assistantId = `a-${Date.now() + 1}`;
    const assistantTurn: ThreadTurn = {
      id: assistantId,
      role: 'assistant',
      text: '',
      thought: '',
      toolCalls: [],
      modelId: selectedModelId,
      reasoningLevel,
      runStatus: 'running',
      timestamp: Date.now(),
    };

    const historyMessages = [
      ...turns
        .filter((t) => t.role === 'user' || t.role === 'assistant')
        .slice(-12)
        .map((t) => ({ role: t.role, content: t.text })),
      { role: 'user', content: prompt },
    ];

    setTurns((prev) => [...prev, userTurn, assistantTurn]);
    setIsStreaming(true);

    const ws = new WebSocket(`${WS_BASE}/ws/chat`);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          model_id: selectedModelId,
          messages: historyMessages,
          reasoning_level: reasoningLevel,
          max_tokens: 1024,
          agent_mode: agentMode,
        })
      );
    };

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as {
          type: string;
          delta?: string;
          tokens?: number;
          tps?: number;
          error?: string;
          tool?: string;
          args?: Record<string, unknown>;
          ok?: boolean;
          result?: string;
        };
        if (msg.type === 'thought' && msg.delta) {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === assistantId ? { ...t, thought: (t.thought || '') + msg.delta } : t
            )
          );
        } else if (msg.type === 'text' && msg.delta) {
          setTurns((prev) =>
            prev.map((t) => (t.id === assistantId ? { ...t, text: t.text + msg.delta } : t))
          );
        } else if (msg.type === 'tool_call' && msg.tool) {
          const tc: WorkspaceToolCallDTO = {
            tool: msg.tool,
            args: msg.args || {},
            ok: Boolean(msg.ok),
            result: msg.result || '',
          };
          setTurns((prev) =>
            prev.map((t) =>
              t.id === assistantId ? { ...t, toolCalls: [...(t.toolCalls || []), tc] } : t
            )
          );
        } else if (msg.type === 'done') {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === assistantId
                ? { ...t, runStatus: 'complete', tokens: msg.tokens, tps: msg.tps }
                : t
            )
          );
          setIsStreaming(false);
          ws.close();
        } else if (msg.type === 'error') {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === assistantId
                ? { ...t, text: msg.error || 'Inference error', runStatus: 'error' }
                : t
            )
          );
          setIsStreaming(false);
          ws.close();
        }
      } catch {
        // ignore parse errors
      }
    };

    ws.onerror = () => {
      setTurns((prev) =>
        prev.map((t) =>
          t.id === assistantId
            ? { ...t, text: 'WebSocket connection to ult backend failed.', runStatus: 'error' }
            : t
        )
      );
      setIsStreaming(false);
    };
  };

  return (
    <div className="ult-workspace-shell">
      {/* Left Workspace File Explorer + Quick Terminal */}
      {showExplorer && (
        <aside
          style={{
            width: 260,
            borderRight: '1px solid var(--b-border)',
            background: '#08080B',
            display: 'flex',
            flexDirection: 'column',
            minHeight: 0,
            flexShrink: 0,
          }}
        >
          <div
            style={{
              padding: '8px 12px',
              borderBottom: '1px solid var(--b-border)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              fontSize: 12,
              fontWeight: 600,
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <FolderOpen size={13} style={{ color: 'var(--indigo-400)' }} />
              <span>Workspace Files</span>
            </span>
            {cwdPath !== '.' && (
              <button
                type="button"
                className="ult-btn"
                style={{ height: 22, padding: '0 6px', fontSize: 11 }}
                onClick={() => {
                  const parts = cwdPath.split('/').filter(Boolean);
                  parts.pop();
                  setCwdPath(parts.length ? parts.join('/') : '.');
                }}
              >
                <ChevronLeft size={11} />
                <span>Up</span>
              </button>
            )}
          </div>

          <div style={{ flex: 1, overflowY: 'auto', padding: 6, display: 'flex', flexDirection: 'column', gap: 2 }}>
            {fsEntries.map((ent) => (
              <button
                key={ent.path}
                type="button"
                className="ult-agent-card"
                style={{
                  flexDirection: 'row',
                  alignItems: 'center',
                  gap: 7,
                  padding: '5px 8px',
                  fontSize: 12,
                  fontFamily: 'var(--font-mono)',
                }}
                onClick={() => {
                  if (ent.is_dir) {
                    setCwdPath(ent.path);
                  } else {
                    void handleOpenFile(ent.path);
                  }
                }}
              >
                {ent.is_dir ? (
                  <Folder size={12} style={{ color: 'var(--indigo-400)', flexShrink: 0 }} />
                ) : (
                  <FileCode2 size={12} style={{ color: 'var(--b-text-muted)', flexShrink: 0 }} />
                )}
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{ent.name}</span>
              </button>
            ))}
          </div>

          {previewFile && (
            <div style={{ borderTop: '1px solid var(--b-border)', padding: 8, maxHeight: 200, display: 'flex', flexDirection: 'column', gap: 4 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11, fontFamily: 'var(--font-mono)' }}>
                <span style={{ color: 'var(--indigo-300)', overflow: 'hidden', textOverflow: 'ellipsis' }}>{previewFile.path}</span>
                <button type="button" className="ult-btn" style={{ height: 20, padding: '0 5px', fontSize: 10 }} onClick={() => setPreviewFile(null)}>
                  ×
                </button>
              </div>
              <pre className="ult-log-box" style={{ maxHeight: 140, margin: 0, fontSize: 10.5 }}>
                {previewFile.content.slice(0, 3000)}
              </pre>
            </div>
          )}

          <form
            onSubmit={handleRunTerm}
            style={{ borderTop: '1px solid var(--b-border)', padding: 8, display: 'flex', flexDirection: 'column', gap: 6 }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, color: 'var(--b-text-muted)' }}>
              <Terminal size={11} />
              <span>Workspace Shell</span>
            </div>
            <div style={{ display: 'flex', gap: 4 }}>
              <input
                className="ult-input"
                style={{ flex: 1, fontSize: 11.5, padding: '5px 7px' }}
                value={termCmd}
                onChange={(e) => setTermCmd(e.target.value)}
                placeholder="git status --short"
              />
              <button type="submit" className="ult-btn" style={{ height: 28, padding: '0 8px' }}>
                <Play size={11} />
              </button>
            </div>
            {termOut && (
              <pre className="ult-log-box" style={{ maxHeight: 100, margin: 0, fontSize: 10.5 }}>
                {termOut}
              </pre>
            )}
          </form>
        </aside>
      )}

      {/* Center Chat & Coding Harness Stream */}
      <div className="ult-chat-pane">
        <div
          style={{
            padding: '8px 18px',
            borderBottom: '1px solid var(--b-border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <button
              type="button"
              className="ult-btn"
              style={{ height: 26, fontSize: 11.5 }}
              onClick={() => setShowExplorer((v) => !v)}
            >
              <FolderOpen size={12} />
              <span>{showExplorer ? 'Hide Files' : 'Files'}</span>
            </button>
            <span style={{ fontSize: 12.5, fontWeight: 600 }}>
              {orchestrator.enabled ? 'Orchestrator Command Chat (/goal ON)' : 'Local Agent Workspace'}
            </span>
          </div>
          <button
            type="button"
            className="ult-btn"
            style={{ height: 26, fontSize: 11.5 }}
            onClick={() => setShowOrchPane((v) => !v)}
          >
            <Network size={12} />
            <span>{showOrchPane ? 'Hide Board Panel' : 'Show Orchestrator Board'}</span>
          </button>
        </div>

        <div ref={scrollRef} className="ult-chat-messages">
          {turns.map((turn) => (
            <div key={turn.id} className={`ult-msg-row ${turn.role === 'user' ? 'is-user' : ''}`}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: 'var(--b-text-muted)' }}>
                <span style={{ fontWeight: 600, color: turn.role === 'user' ? 'var(--indigo-300)' : 'var(--b-text-soft)' }}>
                  {turn.role === 'user' ? 'You' : turn.modelId || 'ult'}
                </span>
                {turn.reasoningLevel && turn.reasoningLevel !== 'none' && (
                  <span className="ult-pill" style={{ fontSize: 10 }}>
                    <Brain size={10} />
                    <span>{turn.reasoningLevel}</span>
                  </span>
                )}
                {turn.tps ? (
                  <span className="ult-pill green" style={{ fontSize: 10, fontFamily: 'var(--font-mono)' }}>
                    <Zap size={10} />
                    <span>{turn.tps} tok/s</span>
                  </span>
                ) : null}
              </div>

              {turn.thought && (
                <details open={turn.runStatus === 'running'}>
                  <summary style={{ cursor: 'pointer', fontSize: 11.5, color: 'var(--indigo-300)', marginBottom: 4 }}>
                    Reasoning Trace
                  </summary>
                  <div className="ult-think-box">{turn.thought}</div>
                </details>
              )}

              {turn.toolCalls && turn.toolCalls.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginBottom: 4 }}>
                  {turn.toolCalls.map((tc, i) => (
                    <details key={i} className="ult-board-msg">
                      <summary style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 6, fontSize: 11.5, fontFamily: 'var(--font-mono)' }}>
                        <Wrench size={11} style={{ color: 'var(--indigo-400)' }} />
                        <span>{tc.tool}</span>
                        <span className={`ult-pill ${tc.ok ? 'green' : 'red'}`} style={{ fontSize: 9.5 }}>
                          {tc.ok ? 'OK' : 'ERR'}
                        </span>
                      </summary>
                      <pre className="ult-log-box" style={{ maxHeight: 120, marginTop: 6 }}>
                        {tc.result}
                      </pre>
                    </details>
                  ))}
                </div>
              )}

              <div className="ult-msg-bubble">
                <RichMarkdown content={turn.text || (turn.runStatus === 'running' ? '_Generating..._' : '')} />
                {turn.requiresVllmAction && (
                  <div style={{ marginTop: 10 }}>
                    <button
                      type="button"
                      className="ult-btn ult-btn-primary"
                      onClick={() => onNavigate('parameters')}
                    >
                      <SlidersHorizontal size={12} />
                      <span>Open Parameters &amp; Setup vLLM</span>
                    </button>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        <CommandChatbox
          loadedModels={loadedModels}
          selectedModelId={selectedModelId}
          onSelectModel={(id) => {
            setSelectedModelId(id);
            const m = loadedModels.find((x) => x.id === id);
            if (m?.reasoning?.supported) {
              setReasoningLevel(m.reasoning.default);
            } else {
              setReasoningLevel('none');
            }
          }}
          reasoningLevel={reasoningLevel}
          onSelectReasoning={setReasoningLevel}
          value={composer}
          onChangeValue={setComposer}
          onSubmit={handleSubmit}
          onOpenParameters={() => onNavigate('parameters')}
          isStreaming={isStreaming}
          onStopStreaming={handleStopStreaming}
          orchestratorEnabled={orchestrator.enabled}
          agentMode={agentMode}
          onToggleAgentMode={() => setAgentMode((v) => !v)}
        />
      </div>

      {showOrchPane && (
        <OrchestratorPanel
          status={orchestrator}
          onStopGoal={async () => {
            await ultApi.stopOrchestrator();
            await onRefreshAll();
            onToast('Stopped active /goal orchestration');
          }}
          onToast={onToast}
        />
      )}
    </div>
  );
}
