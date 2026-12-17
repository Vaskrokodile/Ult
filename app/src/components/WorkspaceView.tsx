import { useEffect, useRef, useState } from 'react';
import { Brain, Network, SlidersHorizontal, Zap } from 'lucide-react';
import { ultApi, WS_BASE } from '../lib/api';
import type {
  LoadedModelDTO,
  OrchestratorStatusDTO,
  ThreadTurn,
  ViewMode,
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
        '### Welcome to `ult`\n\n' +
        '1. Open **Parameters** to load local models into VRAM/RAM or launch **vLLM** automatically.\n' +
        '2. Only loaded models appear in the selector below, paired with their real reasoning levels.\n' +
        '3. Type **`/orchestrator`** once vLLM is running to enable multi-agent orchestration, auto-enable **`/goal`**, and see your hardware-calculated subagent concurrency & `tok/s` table.',
      runStatus: 'complete',
      timestamp: Date.now(),
    },
  ]);

  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [reasoningLevel, setReasoningLevel] = useState<string>('thinking');
  const [composer, setComposer] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [showOrchPane, setShowOrchPane] = useState(false);

  const wsRef = useRef<WebSocket | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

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

  const handleSubmit = async (rawPrompt: string) => {
    const prompt = rawPrompt.trim();
    if (!prompt) return;
    setComposer('');

    // Handle slash commands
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

    // If Orchestrator mode is active, launch a real /goal multi-agent swarm session!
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

    // Standard single-model chat against a loaded model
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
      <div className="ult-chat-pane">
        <div
          style={{
            padding: '8px 18px',
            borderBottom: '1px solid var(--b-border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <span style={{ fontSize: 12.5, fontWeight: 600 }}>
            {orchestrator.enabled ? 'Orchestrator Command Chat (/goal ON)' : 'Local Model Workspace'}
          </span>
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
