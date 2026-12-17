import { useEffect, useRef, useState } from 'react';
import {
  ArrowUp,
  Brain,
  ChevronDown,
  Cpu,
  SlidersHorizontal,
  Square,
  Wrench,
} from 'lucide-react';
import type { LoadedModelDTO } from '../types';

export interface CommandChatboxProps {
  loadedModels: LoadedModelDTO[];
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
  reasoningLevel: string;
  onSelectReasoning: (level: string) => void;
  value: string;
  onChangeValue: (next: string) => void;
  onSubmit: (prompt: string) => void;
  onOpenParameters: () => void;
  isStreaming?: boolean;
  onStopStreaming?: () => void;
  orchestratorEnabled?: boolean;
  agentMode?: boolean;
  onToggleAgentMode?: () => void;
}

const SLASH_COMMANDS = [
  { cmd: '/orchestrator', desc: 'Enable Orchestrator mode + auto /goal + hardware subagent capacity report' },
  { cmd: '/orchestrator off', desc: 'Disable Orchestrator mode and stop active swarm' },
  { cmd: '/stop', desc: 'Stop current generation or active /goal swarm' },
  { cmd: '/parameters', desc: 'Open Parameters to load models, configure quants/context, or setup vLLM' },
  { cmd: '/clear', desc: 'Clear current conversation thread' },
  { cmd: '/checks', desc: 'Run quick git status check in workspace' },
];

export function CommandChatbox({
  loadedModels,
  selectedModelId,
  onSelectModel,
  reasoningLevel,
  onSelectReasoning,
  value,
  onChangeValue,
  onSubmit,
  onOpenParameters,
  isStreaming = false,
  onStopStreaming,
  orchestratorEnabled = false,
  agentMode = true,
  onToggleAgentMode,
}: CommandChatboxProps) {
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [reasonMenuOpen, setReasonMenuOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeModel = loadedModels.find((m) => m.id === selectedModelId) ?? loadedModels[0] ?? null;
  const realReasoningLevels = activeModel?.reasoning?.supported ? activeModel.reasoning.levels : [];

  useEffect(() => {
    const onPointerDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setModelMenuOpen(false);
        setReasonMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setModelMenuOpen(false);
        setReasonMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [value]);

  const showSlash = value.startsWith('/');
  const filteredSlash = SLASH_COMMANDS.filter((c) => c.cmd.toLowerCase().includes(value.toLowerCase().trim()));

  const submitNow = () => {
    const trimmed = value.trim();
    if (!trimmed) return;
    onSubmit(trimmed);
  };

  return (
    <div ref={wrapRef} style={{ padding: '12px 18px 16px', borderTop: '1px solid var(--b-border)', position: 'relative' }}>
      {showSlash && filteredSlash.length > 0 && (
        <div
          style={{
            position: 'absolute',
            left: 18,
            right: 18,
            bottom: 'calc(100% - 4px)',
            background: '#111116',
            border: '1px solid var(--b-border-card)',
            borderRadius: 8,
            padding: 6,
            zIndex: 30,
            display: 'flex',
            flexDirection: 'column',
            gap: 2,
          }}
        >
          {filteredSlash.map((item) => (
            <button
              key={item.cmd}
              type="button"
              className="ult-agent-card"
              style={{ flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', padding: '7px 10px' }}
              onClick={() => {
                onChangeValue(item.cmd);
                textareaRef.current?.focus();
              }}
            >
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--indigo-300)' }}>{item.cmd}</span>
              <span className="ult-muted" style={{ fontSize: 11.5 }}>{item.desc}</span>
            </button>
          ))}
        </div>
      )}

      <div
        style={{
          background: 'var(--w-composer)',
          border: '1px solid var(--b-border-card)',
          borderRadius: 10,
          padding: '10px 12px',
          display: 'flex',
          flexDirection: 'column',
          gap: 8,
        }}
      >
        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          onChange={(e) => onChangeValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              submitNow();
            }
          }}
          placeholder={
            orchestratorEnabled
              ? 'Orchestrator + /goal ACTIVE — send an objective for the swarm, or /orchestrator off...'
              : 'Ask a loaded model, or type /orchestrator to launch multi-agent swarm mode...'
          }
          style={{
            width: '100%',
            background: 'transparent',
            border: 'none',
            outline: 'none',
            resize: 'none',
            color: 'var(--b-text)',
            fontSize: 13.5,
            lineHeight: 1.5,
            fontFamily: 'var(--font-sans)',
          }}
        />

        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            {/* Loaded-Models-Only Selector */}
            <div style={{ position: 'relative' }}>
              {loadedModels.length === 0 ? (
                <button type="button" className="ult-btn" style={{ height: 28, fontSize: 12 }} onClick={onOpenParameters}>
                  <SlidersHorizontal size={12} />
                  <span>No models loaded — Open Parameters</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="ult-btn"
                  style={{ height: 28, fontSize: 12 }}
                  onClick={() => {
                    setModelMenuOpen((v) => !v);
                    setReasonMenuOpen(false);
                  }}
                >
                  <Cpu size={12} style={{ color: 'var(--indigo-400)' }} />
                  <span>{activeModel?.name ?? 'Select model'}</span>
                  <span className="ult-muted" style={{ fontSize: 11 }}>
                    ({activeModel ? `${activeModel.context_window / 1024}K` : ''})
                  </span>
                  <ChevronDown size={11} />
                </button>
              )}

              {modelMenuOpen && loadedModels.length > 0 && (
                <div
                  style={{
                    position: 'absolute',
                    left: 0,
                    bottom: 'calc(100% + 6px)',
                    minWidth: 280,
                    background: '#111116',
                    border: '1px solid var(--b-border-card)',
                    borderRadius: 8,
                    padding: 6,
                    zIndex: 40,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 4,
                  }}
                >
                  {loadedModels.map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      className={`ult-agent-card ${m.id === activeModel?.id ? 'active' : ''}`}
                      onClick={() => {
                        onSelectModel(m.id);
                        setModelMenuOpen(false);
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span style={{ fontWeight: 600, fontSize: 12 }}>{m.name}</span>
                        <span className="ult-pill green" style={{ fontSize: 10 }}>{m.backend}</span>
                      </div>
                      <span className="ult-muted" style={{ fontSize: 11, fontFamily: 'var(--font-mono)' }}>
                        {m.quant} · {m.context_window / 1024}K ctx
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Real Reasoning Level Selector — ONLY shown with levels that truly exist on the model */}
            {activeModel && realReasoningLevels.length > 0 && (
              <div style={{ position: 'relative' }}>
                <button
                  type="button"
                  className="ult-btn"
                  style={{ height: 28, fontSize: 12 }}
                  disabled={activeModel.reasoning.mode === 'always'}
                  onClick={() => {
                    setReasonMenuOpen((v) => !v);
                    setModelMenuOpen(false);
                  }}
                  title={`Detected from ${activeModel.reasoning.source}`}
                >
                  <Brain size={12} style={{ color: 'var(--indigo-400)' }} />
                  <span>
                    Reasoning: <strong>{reasoningLevel || activeModel.reasoning.default}</strong>
                  </span>
                  {activeModel.reasoning.mode !== 'always' && <ChevronDown size={11} />}
                </button>

                {reasonMenuOpen && (
                  <div
                    style={{
                      position: 'absolute',
                      left: 0,
                      bottom: 'calc(100% + 6px)',
                      minWidth: 180,
                      background: '#111116',
                      border: '1px solid var(--b-border-card)',
                      borderRadius: 8,
                      padding: 6,
                      zIndex: 40,
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 4,
                    }}
                  >
                    {realReasoningLevels.map((lvl) => (
                      <button
                        key={lvl}
                        type="button"
                        className={`ult-agent-card ${lvl === reasoningLevel ? 'active' : ''}`}
                        onClick={() => {
                          onSelectReasoning(lvl);
                          setReasonMenuOpen(false);
                        }}
                      >
                        <span style={{ fontWeight: 600, fontSize: 12, textTransform: 'capitalize' }}>{lvl}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            {onToggleAgentMode && !orchestratorEnabled && (
              <button
                type="button"
                className={`ult-btn ${agentMode ? 'ult-btn-primary' : ''}`}
                style={{ height: 28, fontSize: 11.5 }}
                onClick={onToggleAgentMode}
                title="Enable workspace file & terminal tool calls for local models"
              >
                <Wrench size={11} />
                <span>{agentMode ? 'Agent Harness ON' : 'Direct Chat'}</span>
              </button>
            )}
            {isStreaming && onStopStreaming ? (
              <button type="button" className="ult-btn ult-btn-danger" style={{ height: 30 }} onClick={onStopStreaming}>
                <Square size={12} />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="button"
                className="ult-btn ult-btn-primary"
                style={{ height: 30, padding: '0 12px' }}
                disabled={!value.trim()}
                onClick={submitNow}
              >
                <ArrowUp size={13} />
                <span>Send</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
