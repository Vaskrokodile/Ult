import { useEffect, useRef, useState } from 'react';
import {
  ChevronRight,
  FolderOpen,
  GitBranch,
  Network,
  PanelLeftOpen,
  Play,
  SlidersHorizontal,
  Terminal,
  Wrench,
  X,
} from 'lucide-react';
import { ultApi, WS_BASE } from '../lib/api';
import type {
  GitStatusDTO,
  HardwareProfileDTO,
  LoadedModelDTO,
  OrchestratorStatusDTO,
  ThreadTurn,
  ViewMode,
  VllmStatusDTO,
  WorkspaceThreadDTO,
  WorkspaceToolCallDTO,
} from '../types';
import { RichMarkdown } from './RichMarkdown';
import { T3Composer } from './T3Composer';
import { T3RightPanel } from './T3RightPanel';

interface WorkspaceViewProps {
  thread: WorkspaceThreadDTO;
  onUpdateThread: (updater: (prev: WorkspaceThreadDTO) => WorkspaceThreadDTO) => void;
  sidebarCollapsed: boolean;
  onExpandSidebar: () => void;
  loadedModels: LoadedModelDTO[];
  hardware: HardwareProfileDTO | null;
  gitStatus: GitStatusDTO | null;
  vllmStatus: VllmStatusDTO | null;
  orchestrator: OrchestratorStatusDTO;
  onNavigate: (view: ViewMode) => void;
  onRefreshAll: () => Promise<void>;
  onToast: (msg: string) => void;
}

export function WorkspaceView({
  thread,
  onUpdateThread,
  sidebarCollapsed,
  onExpandSidebar,
  loadedModels,
  hardware,
  gitStatus,
  vllmStatus,
  orchestrator,
  onNavigate,
  onRefreshAll,
  onToast,
}: WorkspaceViewProps) {
  const [selectedModelId, setSelectedModelId] = useState<string>(thread.model_id || '');
  const [reasoningLevel, setReasoningLevel] = useState<string>(thread.reasoning_level || 'thinking');
  const [agentMode, setAgentMode] = useState<boolean>(true);
  const [composer, setComposer] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);

  // Right slide-over panel & bottom terminal drawer (t3code style)
  const [rightPanelOpen, setRightPanelOpen] = useState(false);
  const [rightTab, setRightTab] = useState<'orchestrator' | 'files'>('orchestrator');
  const [terminalOpen, setTerminalOpen] = useState(false);
  const [termCmd, setTermCmd] = useState('');
  const [termLog, setTermLog] = useState<string[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const timelineRef = useRef<HTMLDivElement | null>(null);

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
      setRightTab('orchestrator');
      setRightPanelOpen(true);
    }
  }, [orchestrator.enabled]);

  useEffect(() => {
    timelineRef.current?.scrollTo({ top: timelineRef.current.scrollHeight, behavior: 'smooth' });
  }, [thread.turns]);

  const appendTurn = (turn: ThreadTurn) => {
    onUpdateThread((prev) => ({
      ...prev,
      title:
        prev.turns.length === 0 && turn.role === 'user'
          ? turn.text.slice(0, 48)
          : prev.title,
      turns: [...prev.turns, turn],
      updated_at: Date.now(),
    }));
  };

  const patchTurn = (turnId: string, fn: (t: ThreadTurn) => ThreadTurn) => {
    onUpdateThread((prev) => ({
      ...prev,
      turns: prev.turns.map((t) => (t.id === turnId ? fn(t) : t)),
      updated_at: Date.now(),
    }));
  };

  const handleStopStreaming = () => {
    wsRef.current?.close();
    wsRef.current = null;
    setIsStreaming(false);
  };

  const runShell = async (e: React.FormEvent) => {
    e.preventDefault();
    const cmd = termCmd.trim();
    if (!cmd) return;
    setTermCmd('');
    setTermLog((p) => [...p.slice(-60), `$ ${cmd}`]);
    try {
      const res = await ultApi.runTerminal(cmd);
      setTermLog((p) => [...p.slice(-60), res.output || res.error || `(exit ${res.returncode ?? 0})`]);
    } catch (err) {
      setTermLog((p) => [...p.slice(-60), String(err)]);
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
      onUpdateThread((prev) => ({ ...prev, turns: [], title: 'New thread', updated_at: Date.now() }));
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
      await onRefreshAll();
      appendTurn({
        id: `a-${Date.now()}`,
        role: 'assistant',
        text: 'Orchestrator mode and `/goal` loop disabled.',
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
        setRightTab('orchestrator');
        setRightPanelOpen(true);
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
        setRightTab('orchestrator');
        setRightPanelOpen(true);
        appendTurn({
          id: `a-${Date.now()}`,
          role: 'assistant',
          text: `Launched autonomous **\`/goal\`** swarm for: *"${prompt}"*. Live collaboration is streaming in the Orchestrator panel.`,
          runStatus: 'complete',
          timestamp: Date.now(),
        });
      }
      return;
    }

    if (!selectedModelId) {
      appendTurn({ id: `u-${Date.now()}`, role: 'user', text: prompt, timestamp: Date.now() });
      appendTurn({
        id: `a-${Date.now()}`,
        role: 'assistant',
        text: 'No model is currently loaded in memory. Open **Parameters** to load a local model or start vLLM.',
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
      ...thread.turns
        .filter((t) => t.role === 'user' || t.role === 'assistant')
        .slice(-12)
        .map((t) => ({ role: t.role, content: t.text })),
      { role: 'user', content: prompt },
    ];

    onUpdateThread((prev) => ({
      ...prev,
      title: prev.turns.length === 0 ? prompt.slice(0, 48) : prev.title,
      turns: [...prev.turns, userTurn, assistantTurn],
      updated_at: Date.now(),
    }));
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
          patchTurn(assistantId, (t) => ({ ...t, thought: (t.thought || '') + msg.delta }));
        } else if (msg.type === 'text' && msg.delta) {
          patchTurn(assistantId, (t) => ({ ...t, text: t.text + msg.delta }));
        } else if (msg.type === 'tool_call' && msg.tool) {
          const tc: WorkspaceToolCallDTO = {
            tool: msg.tool,
            args: msg.args || {},
            ok: Boolean(msg.ok),
            result: msg.result || '',
          };
          patchTurn(assistantId, (t) => ({ ...t, toolCalls: [...(t.toolCalls || []), tc] }));
        } else if (msg.type === 'done') {
          patchTurn(assistantId, (t) => ({ ...t, runStatus: 'complete', tokens: msg.tokens, tps: msg.tps }));
          setIsStreaming(false);
          ws.close();
        } else if (msg.type === 'error') {
          patchTurn(assistantId, (t) => ({ ...t, text: msg.error || 'Inference error', runStatus: 'error' }));
          setIsStreaming(false);
          ws.close();
        }
      } catch {
        // ignore
      }
    };

    ws.onerror = () => {
      patchTurn(assistantId, (t) => ({
        ...t,
        text: 'WebSocket connection to ult server failed.',
        runStatus: 'error',
      }));
      setIsStreaming(false);
    };
  };

  const gpu = hardware?.primary_gpu;
  const ctxLeft = `Local · ${gitStatus?.branch || 'ult-desktop'} · ${vllmStatus?.healthy ? 'vLLM Ready' : 'Native Engine'}`;
  const ctxRight = gpu ? `${gpu.name.replace('NVIDIA GeForce ', '')} · ${gpu.vram_total_gb.toFixed(0)} GiB` : 'Local CPU';

  const composerElement = (
    <T3Composer
      loadedModels={loadedModels}
      selectedModelId={selectedModelId}
      onSelectModel={(id) => {
        setSelectedModelId(id);
        const m = loadedModels.find((x) => x.id === id);
        setReasoningLevel(m?.reasoning?.supported ? m.reasoning.default : 'none');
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
      contextLeftLabel={ctxLeft}
      contextRightLabel={ctxRight}
    />
  );

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
      {/* Minimal T3 Code Floating Topbar */}
      <header className="t3-topbar">
        <div className="t3-breadcrumb">
          {sidebarCollapsed && (
            <button type="button" className="t3-icon-btn" title="Expand sidebar" onClick={onExpandSidebar}>
              <PanelLeftOpen size={15} />
            </button>
          )}
          <span style={{ color: 'var(--fg-muted)' }}>{gitStatus?.repo || 'polynomial-for-AI'}</span>
          <span style={{ color: 'var(--fg-subtle)' }}>/</span>
          <span style={{ fontWeight: 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {thread.title || 'New thread'}
          </span>
          <span className="t3-branch-chip">
            <GitBranch size={11} />
            <span>{gitStatus?.branch || 'ult-desktop'}</span>
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <button
            type="button"
            className={`t3-icon-btn ${terminalOpen ? 'active' : ''}`}
            title="Toggle terminal drawer"
            onClick={() => setTerminalOpen((v) => !v)}
          >
            <Terminal size={15} />
          </button>

          <button
            type="button"
            className={`t3-icon-btn ${rightPanelOpen && rightTab === 'files' ? 'active' : ''}`}
            title="Toggle workspace files"
            onClick={() => {
              if (rightPanelOpen && rightTab === 'files') {
                setRightPanelOpen(false);
              } else {
                setRightTab('files');
                setRightPanelOpen(true);
              }
            }}
          >
            <FolderOpen size={15} />
          </button>

          <button
            type="button"
            className={`t3-icon-btn ${rightPanelOpen && rightTab === 'orchestrator' ? 'active' : ''}`}
            title="Toggle Orchestrator & Shared Message Board"
            onClick={() => {
              if (rightPanelOpen && rightTab === 'orchestrator') {
                setRightPanelOpen(false);
              } else {
                setRightTab('orchestrator');
                setRightPanelOpen(true);
              }
            }}
            style={{ position: 'relative' }}
          >
            <Network size={15} />
            {orchestrator.enabled && (
              <span
                className="t3-dot"
                style={{
                  position: 'absolute',
                  top: 4,
                  right: 4,
                  width: 6,
                  height: 6,
                  background: 'var(--green)',
                }}
              />
            )}
          </button>
        </div>
      </header>

      {/* Main Split: Center Chat + Optional Right Panel */}
      <div className="t3-workspace-body">
        <div className="t3-chat-column">
          {thread.turns.length === 0 ? (
            /* Signature T3 Code Draft Hero */
            <div className="t3-draft-hero">
              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 8 }}>
                <span className="t3-pill">
                  <span>{gitStatus?.repo || 'polynomial-for-AI'}</span>
                  <span>·</span>
                  <span style={{ fontFamily: 'var(--font-mono)' }}>{gitStatus?.branch || 'ult-desktop'}</span>
                </span>
                <h1 className="t3-draft-title">What are we building?</h1>
              </div>

              {composerElement}

              <div className="t3-quick-chips">
                <button type="button" className="t3-quick-chip" onClick={() => void handleSubmit('/orchestrator')}>
                  /orchestrator swarm
                </button>
                <button type="button" className="t3-quick-chip" onClick={() => onNavigate('parameters')}>
                  Load local models &amp; vLLM
                </button>
                <button type="button" className="t3-quick-chip" onClick={() => onNavigate('api')}>
                  Generate OpenAI API key
                </button>
              </div>
            </div>
          ) : (
            /* Active Chat Timeline + Docked Floating Composer */
            <>
              <div ref={timelineRef} className="t3-timeline">
                <div className="t3-timeline-inner">
                  {thread.turns.map((turn) =>
                    turn.role === 'user' ? (
                      <div key={turn.id} className="t3-turn-user">
                        {turn.text}
                      </div>
                    ) : (
                      <div key={turn.id} className="t3-turn-assistant">
                        {turn.thought && (
                          <details className="t3-trace-details" open={turn.runStatus === 'running'}>
                            <summary>
                              <ChevronRight size={12} />
                              <span>Thought</span>
                            </summary>
                            <div className="t3-trace-body">{turn.thought}</div>
                          </details>
                        )}

                        {turn.toolCalls && turn.toolCalls.length > 0 && (
                          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                            {turn.toolCalls.map((tc, i) => (
                              <details key={i} className="t3-tool-row">
                                <summary>
                                  <span
                                    className="t3-dot"
                                    style={{ background: tc.ok ? 'var(--green)' : 'var(--red)' }}
                                  />
                                  <Wrench size={12} />
                                  <span>{tc.tool}</span>
                                </summary>
                                <pre className="t3-log" style={{ marginTop: 8, maxHeight: 140 }}>
                                  {tc.result}
                                </pre>
                              </details>
                            ))}
                          </div>
                        )}

                        <div className="t3-assistant-prose">
                          <RichMarkdown content={turn.text || (turn.runStatus === 'running' ? '_Thinking..._' : '')} />
                        </div>

                        {turn.requiresVllmAction && (
                          <div style={{ marginTop: 4 }}>
                            <button
                              type="button"
                              className="t3-btn t3-btn-primary"
                              onClick={() => onNavigate('parameters')}
                            >
                              <SlidersHorizontal size={13} />
                              <span>Open Parameters</span>
                            </button>
                          </div>
                        )}

                        {(turn.modelId || turn.tps) && (
                          <div className="t3-assistant-meta">
                            {turn.modelId && <span>{turn.modelId}</span>}
                            {turn.reasoningLevel && turn.reasoningLevel !== 'none' && (
                              <span>{turn.reasoningLevel}</span>
                            )}
                            {turn.tps ? <span>{turn.tps} tok/s</span> : null}
                          </div>
                        )}
                      </div>
                    )
                  )}
                </div>
              </div>

              <div className="t3-composer-dock">{composerElement}</div>
            </>
          )}

          {/* Collapsible T3 Code Bottom Terminal Drawer */}
          {terminalOpen && (
            <div className="t3-terminal-drawer">
              <div
                style={{
                  height: 34,
                  padding: '0 12px',
                  borderBottom: '1px solid var(--border)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  fontSize: 11.5,
                  fontFamily: 'var(--font-mono)',
                  color: 'var(--fg-muted)',
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <Terminal size={12} />
                  <span>Terminal — {gitStatus?.cwd || 'workspace'}</span>
                </span>
                <button type="button" className="t3-icon-btn" style={{ width: 22, height: 22 }} onClick={() => setTerminalOpen(false)}>
                  <X size={12} />
                </button>
              </div>
              <div style={{ flex: 1, overflowY: 'auto', padding: '8px 12px', fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--fg-soft)', whiteSpace: 'pre-wrap' }}>
                {termLog.length === 0 ? 'Run any workspace command below...' : termLog.join('\n')}
              </div>
              <form
                onSubmit={runShell}
                style={{ padding: '6px 10px', borderTop: '1px solid var(--border)', display: 'flex', gap: 6 }}
              >
                <input
                  className="t3-input"
                  style={{ height: 30, fontFamily: 'var(--font-mono)', fontSize: 12 }}
                  value={termCmd}
                  onChange={(e) => setTermCmd(e.target.value)}
                  placeholder="git status --short"
                />
                <button type="submit" className="t3-btn" style={{ height: 30 }}>
                  <Play size={11} />
                  <span>Run</span>
                </button>
              </form>
            </div>
          )}
        </div>

        {/* Right Slide-Over Panel */}
        {rightPanelOpen && (
          <T3RightPanel
            tab={rightTab}
            onTabChange={setRightTab}
            onClose={() => setRightPanelOpen(false)}
            orchestrator={orchestrator}
            onStopGoal={async () => {
              await ultApi.stopOrchestrator();
              await onRefreshAll();
              onToast('Stopped active /goal orchestration');
            }}
            onToast={onToast}
          />
        )}
      </div>
    </div>
  );
}
