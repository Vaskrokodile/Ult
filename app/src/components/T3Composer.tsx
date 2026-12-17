import { useEffect, useRef, useState } from 'react';
import {
  ArrowUp,
  Brain,
  ChevronDown,
  Cpu,
  Network,
  SlidersHorizontal,
  Square,
  Wrench,
} from 'lucide-react';
import type { LoadedModelDTO } from '../types';

export interface T3ComposerProps {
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
  agentMode: boolean;
  onToggleAgentMode: () => void;
  contextLeftLabel: string;
  contextRightLabel: string;
}

const SLASH_COMMANDS = [
  { cmd: '/orchestrator', desc: 'Enable multi-agent swarm + /goal + capacity table' },
  { cmd: '/orchestrator off', desc: 'Disable orchestrator mode' },
  { cmd: '/stop', desc: 'Stop generation or active /goal swarm' },
  { cmd: '/parameters', desc: 'Configure local models, quants, context & vLLM' },
  { cmd: '/clear', desc: 'Clear messages in this thread' },
  { cmd: '/checks', desc: 'Run git status in workspace' },
];

export function T3Composer({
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
  agentMode,
  onToggleAgentMode,
  contextLeftLabel,
  contextRightLabel,
}: T3ComposerProps) {
  const [pickerOpen, setPickerOpen] = useState(false);
  const shellRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeModel = loadedModels.find((m) => m.id === selectedModelId) ?? loadedModels[0] ?? null;
  const realLevels = activeModel?.reasoning?.supported ? activeModel.reasoning.levels : [];

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (shellRef.current && !shellRef.current.contains(e.target as Node)) {
        setPickerOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPickerOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, []);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  const showSlash = value.startsWith('/');
  const filteredSlash = SLASH_COMMANDS.filter((c) =>
    c.cmd.toLowerCase().includes(value.toLowerCase().trim())
  );

  const submitNow = () => {
    const trimmed = value.trim();
    if (!trimmed) return;
    onSubmit(trimmed);
  };

  return (
    <div ref={shellRef} className="t3-composer-shell">
      {/* Slash Command Menu */}
      {showSlash && filteredSlash.length > 0 && (
        <div className="t3-popover" style={{ right: 0, display: 'flex', flexDirection: 'column', gap: 2 }}>
          {filteredSlash.map((item) => (
            <button
              key={item.cmd}
              type="button"
              className="t3-thread-row"
              onClick={() => {
                onChangeValue(item.cmd);
                textareaRef.current?.focus();
              }}
            >
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--fg)' }}>{item.cmd}</span>
              <span style={{ fontSize: 11.5, color: 'var(--fg-muted)' }}>{item.desc}</span>
            </button>
          ))}
        </div>
      )}

      {/* Unified T3 Code Model + Real Reasoning Popover */}
      {pickerOpen && loadedModels.length > 0 && (
        <div
          className="t3-popover"
          style={{
            display: 'grid',
            gridTemplateColumns: realLevels.length > 0 ? '250px 150px' : '260px',
            gap: 8,
            padding: 8,
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            <div style={{ padding: '4px 8px', fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--fg-subtle)', textTransform: 'uppercase' }}>
              Loaded Models
            </div>
            {loadedModels.map((m) => (
              <button
                key={m.id}
                type="button"
                className={`t3-thread-row ${m.id === activeModel?.id ? 'active' : ''}`}
                onClick={() => {
                  onSelectModel(m.id);
                  if (!m.reasoning?.supported) setPickerOpen(false);
                }}
              >
                <div style={{ display: 'flex', flexDirection: 'column', minWidth: 0 }}>
                  <span style={{ fontSize: 12.5 }}>{m.name}</span>
                  <span style={{ fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--fg-subtle)' }}>
                    {m.backend} · {m.context_window / 1024}K
                  </span>
                </div>
              </button>
            ))}
          </div>

          {activeModel && realLevels.length > 0 && (
            <div style={{ borderLeft: '1px solid var(--border)', paddingLeft: 8, display: 'flex', flexDirection: 'column', gap: 2 }}>
              <div style={{ padding: '4px 8px', fontSize: 10.5, fontFamily: 'var(--font-mono)', color: 'var(--fg-subtle)', textTransform: 'uppercase' }}>
                Reasoning
              </div>
              {realLevels.map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  disabled={activeModel.reasoning.mode === 'always'}
                  className={`t3-thread-row ${lvl === reasoningLevel ? 'active' : ''}`}
                  onClick={() => {
                    onSelectReasoning(lvl);
                    setPickerOpen(false);
                  }}
                >
                  <span style={{ textTransform: 'capitalize', fontSize: 12.5 }}>{lvl}</span>
                </button>
              ))}
              <div style={{ marginTop: 'auto', padding: '6px 8px 2px', fontSize: 10, color: 'var(--fg-subtle)', fontFamily: 'var(--font-mono)' }}>
                {activeModel.reasoning.source}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Composer Surface Host */}
      <div className="t3-composer-host">
        <textarea
          ref={textareaRef}
          rows={1}
          className="t3-composer-textarea"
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
              ? 'Describe a goal for the multi-agent swarm (or /orchestrator off)...'
              : 'Ask anything, or type /orchestrator...'
          }
        />

        <div className="t3-composer-footer">
          <div className="t3-composer-left">
            {loadedModels.length === 0 ? (
              <button type="button" className="t3-ghost-pill" onClick={onOpenParameters}>
                <SlidersHorizontal size={13} />
                <span>Load a model in Parameters</span>
              </button>
            ) : (
              <button
                type="button"
                className={`t3-ghost-pill ${pickerOpen ? 'open' : ''}`}
                onClick={() => setPickerOpen((v) => !v)}
              >
                <Cpu size={13} />
                <span style={{ color: 'var(--fg)', fontWeight: 500 }}>{activeModel?.name}</span>
                {realLevels.length > 0 && (
                  <>
                    <span style={{ opacity: 0.35 }}>·</span>
                    <Brain size={12} />
                    <span style={{ textTransform: 'capitalize' }}>
                      {reasoningLevel || activeModel?.reasoning.default}
                    </span>
                  </>
                )}
                <ChevronDown size={12} />
              </button>
            )}

            {orchestratorEnabled ? (
              <span className="t3-pill green">
                <Network size={11} />
                <span>Orchestrator · /goal</span>
              </span>
            ) : (
              <button
                type="button"
                className={`t3-ghost-pill ${agentMode ? 'active' : ''}`}
                onClick={onToggleAgentMode}
                title="Toggle local workspace file & shell tools"
              >
                <Wrench size={12} />
                <span>{agentMode ? 'Agent' : 'Chat'}</span>
              </button>
            )}
          </div>

          <div>
            {isStreaming && onStopStreaming ? (
              <button
                type="button"
                className="t3-send-modern stop"
                aria-label="Stop"
                onClick={onStopStreaming}
              >
                <Square size={12} fill="currentColor" />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="button"
                className="t3-send-modern"
                aria-label="Send"
                disabled={!value.trim()}
                onClick={submitNow}
              >
                <span>Send</span>
                <ArrowUp size={14} strokeWidth={2.4} />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* T3 Code Context Strip under composer */}
      <div className="t3-context-strip">
        <span>{contextLeftLabel}</span>
        <span>{contextRightLabel}</span>
      </div>
    </div>
  );
}
